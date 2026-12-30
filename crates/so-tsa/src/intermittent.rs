//! Intermittent demand forecasting (`CrostonClassic`, `CrostonSba`, `Tsb`, `Adida`,
//! `Imapa`) and complex-seasonal state-space forecasting (`AutoCes`, `Tbats`).
//!
//! Intermittent primitives match `statsforecast` exact indexing, front-trimming,
//! `[0.1, 0.3]` SES optimization box, and non-negative prediction interval bounds.
//! [`AutoCes`] implements Svetunkov, Kourentzes & Ord (2022) Complex Exponential
//! Smoothing with Golub–Pereyra variable projection and exact Jury/spectral stability.
//! [`Tbats`] implements De Livera, Hyndman & Snyder (2011) Box–Cox + trigonometric
//! Fourier multi-seasonal + damped trend + ARMA innovation state-space forecasting
//! with exact bias-adjusted Box–Cox back-transformation.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use so_core::{
    ConfigBuilder, Predictable, SoError, SoResult, validate_finite_slice, validate_positive,
};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, col_ref_from_slice, dot, mat_vec_mul, mat_vec_mul_into,
    real_eigenvalues,
};
use so_optim::{NelderMeadConfig, ScalarObjective, brent_min, nelder_mead};
use so_special::{NeumaierSum, boxcox, norm_ppf};

use crate::arima::{
    AutoArima, AutoArimaConfig, AutoArimaCriterion, ForecastResult, ar_to_unconstrained,
    unconstrained_to_ar, unconstrained_to_ma,
};
use crate::utils::{HALF_LN_2PI, info_criteria, serde_mat, validate_series};

// ============================================================================
// Intermittent Demand Primitives (CrostonClassic, CrostonSba, Tsb, Adida, Imapa)
// ============================================================================

/// Fitted intermittent demand model returned by [`CrostonClassic`], [`CrostonSba`],
/// [`Tsb`], [`Adida`], and [`Imapa`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntermittentFit {
    /// Canonical model label (e.g. `"CrostonClassic"`, `"CrostonSba"`, `"TSB"`, `"ADIDA"`, `"IMAPA"`).
    pub model_name: String,
    /// Constant $h$-step-ahead demand rate forecast $\hat{y}_{T+h|T} \ge 0$.
    pub point_forecast: f64,
    /// In-sample one-step-ahead fitted demand rates (length `n_obs`).
    pub fitted: Vec<f64>,
    /// In-sample residuals $y_t - \hat{y}_t$ (length `n_obs`).
    pub residuals: Vec<f64>,
    /// Estimated residual standard deviation $\hat{\sigma} \ge 0$.
    pub sigma: f64,
    /// Demand-size smoothing parameter $\alpha_d$.
    pub alpha_demand: f64,
    /// Demand-interval or probability smoothing parameter $\alpha_p / \alpha_q$, if applicable.
    pub alpha_interval: Option<f64>,
    /// Optimal temporal aggregation level $k$ (or $K_{\max}$ for IMAPA), if applicable.
    pub aggregation_level: Option<usize>,
    /// Number of observed periods $T$.
    pub n_obs: usize,
    /// Number of strictly positive demand periods $M$.
    pub n_nonzero: usize,
}

impl IntermittentFit {
    /// Produce $h$-step-ahead forecasts with lower prediction bounds clamped at `0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `steps == 0` or `alpha` is outside `(0, 1)`.
    pub fn forecast(&self, steps: usize, alpha: f64) -> SoResult<ForecastResult> {
        if steps == 0 {
            return Err(SoError::InvalidInput(
                "IntermittentFit::forecast requires steps >= 1".to_owned(),
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "IntermittentFit::forecast alpha must be in (0, 1), got {alpha}"
            )));
        }
        let z = norm_ppf(1.0 - 0.5 * alpha);
        let mut mean = Vec::with_capacity(steps);
        let mut std_errors = Vec::with_capacity(steps);
        let mut lower = Vec::with_capacity(steps);
        let mut upper = Vec::with_capacity(steps);
        for h in 1..=steps {
            let se = self.sigma * (h as f64).sqrt();
            mean.push(self.point_forecast);
            std_errors.push(se);
            lower.push((self.point_forecast - z * se).max(0.0));
            upper.push(self.point_forecast + z * se);
        }
        Ok(ForecastResult {
            mean,
            std_errors,
            lower,
            upper,
            alpha,
        })
    }
}

impl Predictable<usize> for IntermittentFit {
    type Output = ForecastResult;

    fn predict(&self, input: &usize) -> SoResult<Self::Output> {
        self.forecast(*input, 0.05)
    }
}

fn validate_non_negative_series(name: &str, y: &[f64]) -> SoResult<()> {
    validate_series(name, y, 2)?;
    for (idx, &v) in y.iter().enumerate() {
        if v < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "{name}: negative demand {v} at index {idx}"
            )));
        }
    }
    Ok(())
}

fn validate_smoothing(name: &str, alpha: f64) -> SoResult<()> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "{name} must lie in (0, 1), got {alpha}"
        )));
    }
    Ok(())
}

/// Extract positive demands `z_k = y[t_k]`, inter-demand intervals `q_1 = t_1 + 1`,
/// `q_k = t_k - t_{k-1}`, and nonzero indices `t_k`.
fn extract_demands_and_intervals(y: &[f64]) -> (Vec<usize>, Vec<f64>, Vec<f64>) {
    let mut idxs = Vec::new();
    let mut sizes = Vec::new();
    let mut intervals = Vec::new();
    let mut prev_pos: usize = 0;
    for (t, &yt) in y.iter().enumerate() {
        if yt > 0.0 {
            let pos = t + 1;
            idxs.push(t);
            sizes.push(yt);
            intervals.push((pos - prev_pos) as f64);
            prev_pos = pos;
        }
    }
    (idxs, sizes, intervals)
}

/// Simple Exponential Smoothing recursion returning `(terminal_level, levels_after_each_step)`.
fn ses_recursion(x: &[f64], alpha: f64) -> (f64, Vec<f64>) {
    let mut levels = Vec::with_capacity(x.len());
    let mut level = x[0];
    levels.push(level);
    for &xk in &x[1..] {
        level = alpha * xk + (1.0 - alpha) * level;
        levels.push(level);
    }
    (level, levels)
}

/// SSE of 1-step-ahead SES predictions over `x[1..]`.
fn ses_sse(x: &[f64], alpha: f64) -> f64 {
    let mut level = x[0];
    let mut sse = NeumaierSum::new();
    for &xk in &x[1..] {
        let err = xk - level;
        sse.add(err * err);
        level = alpha * xk + (1.0 - alpha) * level;
    }
    sse.sum()
}

/// Optimize SES smoothing parameter over `statsforecast` exact box `[0.1, 0.3]`.
fn optimized_ses_forecast(x: &[f64]) -> SoResult<(f64, f64)> {
    if x.len() <= 1 {
        return Ok((0.1, x.first().copied().unwrap_or(0.0)));
    }
    let (alpha_hat, _) = brent_min(|a| ses_sse(x, a), 0.1, 0.3, 1e-9, 200)?;
    let (level, _) = ses_recursion(x, alpha_hat);
    Ok((alpha_hat, level))
}

fn zero_intermittent_fit(
    model_name: &str,
    n_obs: usize,
    alpha_demand: f64,
    alpha_interval: Option<f64>,
    aggregation_level: Option<usize>,
) -> IntermittentFit {
    IntermittentFit {
        model_name: model_name.to_owned(),
        point_forecast: 0.0,
        fitted: vec![0.0; n_obs],
        residuals: vec![0.0; n_obs],
        sigma: 0.0,
        alpha_demand,
        alpha_interval,
        aggregation_level,
        n_obs,
        n_nonzero: 0,
    }
}

fn rms_sigma(residuals: &[f64], start_idx: usize) -> f64 {
    let slice = if start_idx < residuals.len() {
        &residuals[start_idx..]
    } else {
        residuals
    };
    if slice.is_empty() {
        return 0.0;
    }
    let mut ss = NeumaierSum::new();
    for &r in slice {
        ss.add(r * r);
    }
    (ss.sum() / (slice.len() as f64)).sqrt()
}

fn fit_croston_impl(
    model_name: &str,
    y: &[f64],
    alpha: f64,
    debias: f64,
) -> SoResult<IntermittentFit> {
    validate_non_negative_series(model_name, y)?;
    validate_smoothing("alpha", alpha)?;

    let t_len = y.len();
    let (idxs, sizes, intervals) = extract_demands_and_intervals(y);
    if sizes.is_empty() {
        return Ok(zero_intermittent_fit(
            model_name,
            t_len,
            alpha,
            Some(alpha),
            None,
        ));
    }

    let (lz_last, lz) = ses_recursion(&sizes, alpha);
    let (lq_last, lq) = ses_recursion(&intervals, alpha);
    let point_forecast = (debias * lz_last / lq_last).max(0.0);

    let mut fitted = vec![0.0_f64; t_len];
    let init_rate = (debias * sizes[0] / intervals[0]).max(0.0);
    let first_t = idxs[0];
    for slot in fitted.iter_mut().take(first_t + 1) {
        *slot = init_rate;
    }
    let mut k = 0usize;
    for (offset, slot) in fitted.iter_mut().skip(first_t + 1).enumerate() {
        let t = first_t + 1 + offset;
        let rate = (debias * lz[k] / lq[k]).max(0.0);
        *slot = rate;
        if k + 1 < idxs.len() && t == idxs[k + 1] {
            k += 1;
        }
    }
    let residuals: Vec<f64> = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yt, &yh)| yt - yh)
        .collect();
    let sigma = rms_sigma(&residuals, (first_t + 1).min(t_len.saturating_sub(1)));

    Ok(IntermittentFit {
        model_name: model_name.to_owned(),
        point_forecast,
        fitted,
        residuals,
        sigma,
        alpha_demand: alpha,
        alpha_interval: Some(alpha),
        aggregation_level: None,
        n_obs: t_len,
        n_nonzero: sizes.len(),
    })
}

/// Classical Croston (1972) intermittent demand forecaster.
#[derive(Debug, Clone, Copy, Default)]
pub struct CrostonClassic;

impl CrostonClassic {
    /// Fit Croston Classic with explicit smoothing parameter `alpha` in `(0, 1)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`],
    /// or [`SoError::InvalidInput`] on negative demand or invalid `alpha`.
    pub fn fit(y: &[f64], alpha: f64) -> SoResult<IntermittentFit> {
        fit_croston_impl("CrostonClassic", y, alpha, 1.0)
    }

    /// Fit Croston Classic with default smoothing parameter `alpha = 0.1`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::fit`].
    pub fn fit_default(y: &[f64]) -> SoResult<IntermittentFit> {
        Self::fit(y, 0.1)
    }
}

/// Syntetos–Boylan Approximation (SBA, 2001) bias-corrected Croston forecaster.
#[derive(Debug, Clone, Copy, Default)]
pub struct CrostonSba;

impl CrostonSba {
    /// Fit Croston SBA with smoothing parameter `alpha` in `(0, 1)` and exact
    /// debiasing factor `1 - alpha / 2`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`],
    /// or [`SoError::InvalidInput`] on negative demand or invalid `alpha`.
    pub fn fit(y: &[f64], alpha: f64) -> SoResult<IntermittentFit> {
        fit_croston_impl("CrostonSba", y, alpha, 1.0 - 0.5 * alpha)
    }

    /// Fit Croston SBA with default smoothing parameter `alpha = 0.1`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::fit`].
    pub fn fit_default(y: &[f64]) -> SoResult<IntermittentFit> {
        Self::fit(y, 0.1)
    }
}

/// Teunter–Syntetos–Babai (TSB, 2011) demand-probability intermittent forecaster.
#[derive(Debug, Clone, Copy, Default)]
pub struct Tsb;

impl Tsb {
    /// Fit TSB with demand-size smoothing `alpha_d` and demand-probability smoothing `alpha_p`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`],
    /// or [`SoError::InvalidInput`] on negative demand or invalid smoothing parameters.
    pub fn fit(y: &[f64], alpha_d: f64, alpha_p: f64) -> SoResult<IntermittentFit> {
        validate_non_negative_series("Tsb", y)?;
        validate_smoothing("alpha_d", alpha_d)?;
        validate_smoothing("alpha_p", alpha_p)?;

        let t_len = y.len();
        let (_, sizes, _) = extract_demands_and_intervals(y);
        if sizes.is_empty() {
            return Ok(zero_intermittent_fit(
                "TSB",
                t_len,
                alpha_d,
                Some(alpha_p),
                None,
            ));
        }

        let yp: Vec<f64> = y
            .iter()
            .map(|&yt| if yt > 0.0 { 1.0 } else { 0.0 })
            .collect();
        let (p_last, p_levels) = ses_recursion(&yp, alpha_p);
        let (d_last, d_levels) = ses_recursion(&sizes, alpha_d);
        let point_forecast = (p_last * d_last).max(0.0);

        let mut fitted = Vec::with_capacity(t_len);
        let mut residuals = Vec::with_capacity(t_len);
        let mut k_idx = 0usize;
        let mut cur_d = sizes[0];
        for (t, &yt) in y.iter().enumerate() {
            let p_pred = if t == 0 { yp[0] } else { p_levels[t - 1] };
            let y_hat = p_pred * cur_d;
            fitted.push(y_hat);
            residuals.push(yt - y_hat);
            if yt > 0.0 {
                cur_d = d_levels[k_idx];
                k_idx += 1;
            }
        }
        let sigma = rms_sigma(&residuals, 0);

        Ok(IntermittentFit {
            model_name: "TSB".to_owned(),
            point_forecast,
            fitted,
            residuals,
            sigma,
            alpha_demand: alpha_d,
            alpha_interval: Some(alpha_p),
            aggregation_level: None,
            n_obs: t_len,
            n_nonzero: sizes.len(),
        })
    }

    /// Fit TSB with default smoothing parameters `(alpha_d, alpha_p) = (0.1, 0.1)`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::fit`].
    pub fn fit_default(y: &[f64]) -> SoResult<IntermittentFit> {
        Self::fit(y, 0.1, 0.1)
    }
}

/// Aggregate `y` into non-overlapping buckets of width `k`, front-trimming the oldest
/// `T mod k` observations so the newest observations are preserved.
fn aggregate_front_trim(y: &[f64], k: usize) -> Vec<f64> {
    let rem = y.len() % k;
    let cut = &y[rem..];
    let n_buckets = cut.len() / k;
    let mut sums = Vec::with_capacity(n_buckets);
    for b in 0..n_buckets {
        let mut acc = NeumaierSum::new();
        for j in 0..k {
            acc.add(cut[b * k + j]);
        }
        sums.push(acc.sum());
    }
    sums
}

/// Aggregate–Disaggregate Intermittent Demand Approach (ADIDA, Nikolopoulos et al. 2011).
#[derive(Debug, Clone, Copy, Default)]
pub struct Adida;

impl Adida {
    /// Fit ADIDA using optimal aggregation bin width `round_ties_even(mean(intervals))`
    /// and optimized SES over `[0.1, 0.3]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`],
    /// or [`SoError::InvalidInput`] on negative demand.
    pub fn fit(y: &[f64]) -> SoResult<IntermittentFit> {
        validate_non_negative_series("Adida", y)?;
        let t_len = y.len();
        let (_, sizes, intervals) = extract_demands_and_intervals(y);
        if sizes.is_empty() {
            return Ok(zero_intermittent_fit("ADIDA", t_len, 0.1, None, Some(1)));
        }

        let mean_q = NeumaierSum::from_slice(&intervals).sum() / (intervals.len() as f64);
        let k = (mean_q.round_ties_even() as usize).clamp(1, t_len);
        let buckets = aggregate_front_trim(y, k);
        let (alpha_hat, s_hat) = optimized_ses_forecast(&buckets)?;
        let point_forecast = (s_hat / (k as f64)).max(0.0);

        // In-sample fitted disaggregated levels.
        let (_, bucket_levels) = ses_recursion(&buckets, alpha_hat);
        let rem = t_len % k;
        let mut fitted = vec![buckets[0] / (k as f64); t_len];
        for (b, &lvl) in bucket_levels.iter().enumerate() {
            let pred_bucket = if b == 0 {
                buckets[0]
            } else {
                bucket_levels[b - 1]
            };
            let rate = pred_bucket / (k as f64);
            let start = rem + b * k;
            let end = (start + k).min(t_len);
            for slot in &mut fitted[start..end] {
                *slot = rate;
            }
            let _ = lvl;
        }
        let residuals: Vec<f64> = y
            .iter()
            .zip(fitted.iter())
            .map(|(&yt, &yh)| yt - yh)
            .collect();
        let sigma = rms_sigma(&residuals, rem);

        Ok(IntermittentFit {
            model_name: "ADIDA".to_owned(),
            point_forecast,
            fitted,
            residuals,
            sigma,
            alpha_demand: alpha_hat,
            alpha_interval: None,
            aggregation_level: Some(k),
            n_obs: t_len,
            n_nonzero: sizes.len(),
        })
    }
}

/// Intermittent Multiple Aggregation Prediction Algorithm (IMAPA, Syntetos–Babai–Gardner 2015).
#[derive(Debug, Clone, Copy, Default)]
pub struct Imapa;

impl Imapa {
    /// Fit IMAPA averaging disaggregated optimized-SES forecasts over all temporal
    /// aggregation levels $k = 1, \dots, K_{\max}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`],
    /// or [`SoError::InvalidInput`] on negative demand.
    pub fn fit(y: &[f64]) -> SoResult<IntermittentFit> {
        validate_non_negative_series("Imapa", y)?;
        let t_len = y.len();
        let (_, sizes, intervals) = extract_demands_and_intervals(y);
        if sizes.is_empty() {
            return Ok(zero_intermittent_fit("IMAPA", t_len, 0.1, None, Some(1)));
        }

        let mean_q = NeumaierSum::from_slice(&intervals).sum() / (intervals.len() as f64);
        let k_max = (mean_q.round_ties_even() as usize).clamp(1, t_len);
        let mut fc_sum = NeumaierSum::new();
        let mut alpha_sum = NeumaierSum::new();
        let mut fitted_acc = vec![0.0_f64; t_len];

        for k in 1..=k_max {
            let buckets = aggregate_front_trim(y, k);
            let (alpha_k, s_hat) = optimized_ses_forecast(&buckets)?;
            fc_sum.add(s_hat / (k as f64));
            alpha_sum.add(alpha_k);

            let (_, bucket_levels) = ses_recursion(&buckets, alpha_k);
            let rem = t_len % k;
            let first_rate = buckets[0] / (k as f64);
            for slot in fitted_acc.iter_mut().take(rem) {
                *slot += first_rate;
            }
            for b in 0..bucket_levels.len() {
                let pred = if b == 0 {
                    buckets[0]
                } else {
                    bucket_levels[b - 1]
                };
                let rate = pred / (k as f64);
                let start = rem + b * k;
                let end = (start + k).min(t_len);
                for slot in &mut fitted_acc[start..end] {
                    *slot += rate;
                }
            }
        }

        let inv_k = 1.0 / (k_max as f64);
        let point_forecast = (fc_sum.sum() * inv_k).max(0.0);
        let fitted: Vec<f64> = fitted_acc.into_iter().map(|v| v * inv_k).collect();
        let residuals: Vec<f64> = y
            .iter()
            .zip(fitted.iter())
            .map(|(&yt, &yh)| yt - yh)
            .collect();
        let sigma = rms_sigma(&residuals, 0);

        Ok(IntermittentFit {
            model_name: "IMAPA".to_owned(),
            point_forecast,
            fitted,
            residuals,
            sigma,
            alpha_demand: alpha_sum.sum() * inv_k,
            alpha_interval: None,
            aggregation_level: Some(k_max),
            n_obs: t_len,
            n_nonzero: sizes.len(),
        })
    }
}

// ============================================================================
// Shared Innovation SSOE Helpers (Golub–Pereyra Variable Projection + Forecast)
// ============================================================================

struct SsoeEval {
    v0: Vec<f64>,
    terminal_state: Vec<f64>,
    fitted: Vec<f64>,
    residuals: Vec<f64>,
    sigma2: f64,
}

/// Check discount matrix stability $\rho(F - g w^\top) < 1 - \text{margin}$ via `so_linalg::real_eigenvalues`.
fn discount_matrix_is_stable(
    f_mat: MatRef<'_, f64>,
    g: &[f64],
    w: &[f64],
    margin: f64,
) -> SoResult<bool> {
    let d = f_mat.nrows();
    let d_mat = Mat::from_fn(d, d, |i, j| f_mat[(i, j)] - g[i] * w[j]);
    let eigs = real_eigenvalues(d_mat.as_ref())?;
    let limit = 1.0 - margin;
    for z in eigs {
        let mod_sq = z.re * z.re + z.im * z.im;
        if !mod_sq.is_finite() || mod_sq >= limit * limit {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Golub–Pereyra variable projection for SSOE models
/// $y_t = w^\top v_{t-1} + \varepsilon_t$, $v_t = F v_{t-1} + g \varepsilon_t$,
/// optimizing the first `n_free_init` coordinates of $v_0$ via equilibrated QR least squares
/// (remaining coordinates fixed at `0.0`, e.g., ARMA states in TBATS).
fn ssoe_variable_projection(
    y: &[f64],
    f_mat: MatRef<'_, f64>,
    g: &[f64],
    w: &[f64],
    n_free_init: usize,
) -> SoResult<SsoeEval> {
    let t_len = y.len();
    let dim = f_mat.nrows();
    let d_mat = Mat::from_fn(dim, dim, |i, j| f_mat[(i, j)] - g[i] * w[j]);
    let dt_mat = Mat::from_fn(dim, dim, |i, j| d_mat[(j, i)]);

    let mut u = vec![0.0_f64; dim];
    let mut u_next = vec![0.0_f64; dim];
    let mut h_row = w.to_vec();
    let mut h_next = vec![0.0_f64; dim];

    let mut r0 = vec![0.0_f64; t_len];
    let mut h_mat = Mat::<f64>::zeros(t_len, n_free_init);

    for (t, &yt) in y.iter().enumerate() {
        let wu = dot(w, &u)?;
        let rt = yt - wu;
        if !rt.is_finite() {
            return Err(SoError::NumericalInstability(
                "SSOE variable projection encountered non-finite residual".to_owned(),
            ));
        }
        r0[t] = rt;
        for c in 0..n_free_init {
            if !h_row[c].is_finite() {
                return Err(SoError::NumericalInstability(
                    "SSOE variable projection encountered non-finite sensitivity".to_owned(),
                ));
            }
            h_mat[(t, c)] = h_row[c];
        }

        // u_{t+1} = D u_t + g y_t
        mat_vec_mul_into(d_mat.as_ref(), &u, &mut u_next)?;
        for i in 0..dim {
            u_next[i] += g[i] * yt;
        }
        std::mem::swap(&mut u, &mut u_next);

        // h_{t+1} = D^T h_t
        mat_vec_mul_into(dt_mat.as_ref(), &h_row, &mut h_next)?;
        std::mem::swap(&mut h_row, &mut h_next);
    }

    let mut v0 = vec![0.0_f64; dim];
    if n_free_init > 0 {
        let qr = ColPivQrSolver::factor_equilibrated(h_mat.as_ref())?;
        let sol = qr.solve_ls(col_ref_from_slice(&r0))?;
        for c in 0..n_free_init {
            let val = sol[c];
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(
                    "SSOE variable projection produced non-finite initial state".to_owned(),
                ));
            }
            v0[c] = val;
        }
    }

    // Exact forward pass from v0 for fitted values, residuals, and terminal state.
    let mut state = v0.clone();
    let mut next_state = vec![0.0_f64; dim];
    let mut fitted = Vec::with_capacity(t_len);
    let mut residuals = Vec::with_capacity(t_len);
    let mut sse = NeumaierSum::new();

    for &yt in y {
        let y_hat = dot(w, &state)?;
        let eps = yt - y_hat;
        if !eps.is_finite() {
            return Err(SoError::NumericalInstability(
                "SSOE forward pass produced non-finite innovation".to_owned(),
            ));
        }
        fitted.push(y_hat);
        residuals.push(eps);
        sse.add(eps * eps);

        mat_vec_mul_into(f_mat, &state, &mut next_state)?;
        for i in 0..dim {
            next_state[i] += g[i] * eps;
        }
        std::mem::swap(&mut state, &mut next_state);
    }

    let sigma2 = (sse.sum() / (t_len as f64)).max(1e-12);
    Ok(SsoeEval {
        v0,
        terminal_state: state,
        fitted,
        residuals,
        sigma2,
    })
}

/// Exact SSOE multi-step means and variances:
/// $\hat{\mu}_h = w^\top F^{h-1} v_T$,
/// $v_h = \hat{\sigma}^2 (1 + \sum_{j=1}^{h-1} (w^\top F^{j-1} g)^2)$.
fn ssoe_forecast_moments(
    f_mat: MatRef<'_, f64>,
    g: &[f64],
    w: &[f64],
    terminal_state: &[f64],
    sigma2: f64,
    steps: usize,
) -> SoResult<(Vec<f64>, Vec<f64>)> {
    let mut state = terminal_state.to_vec();
    let mut fg = g.to_vec();
    let mut means = Vec::with_capacity(steps);
    let mut vars = Vec::with_capacity(steps);
    let mut cum_psi_sq = 0.0_f64;

    for h in 0..steps {
        let mu = dot(w, &state)?;
        means.push(mu);
        vars.push((sigma2 * (1.0 + cum_psi_sq)).max(0.0));

        if h + 1 < steps {
            let psi_j = dot(w, &fg)?;
            cum_psi_sq += psi_j * psi_j;
            state = mat_vec_mul(f_mat, &state)?;
            fg = mat_vec_mul(f_mat, &fg)?;
        }
    }
    Ok((means, vars))
}

// ============================================================================
// AutoCes (Svetunkov, Kourentzes & Ord 2022 Complex Exponential Smoothing)
// ============================================================================

/// Seasonal structure for [`AutoCes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CesSeasonality {
    /// Non-seasonal CES (`N`).
    None,
    /// Simple lag-$m$ complex seasonal CES (`S`).
    Simple,
    /// Non-seasonal complex trend + real additive seasonal (`P`).
    Partial,
    /// Non-seasonal complex trend + complex seasonal (`F`).
    Full,
}

/// Configuration for [`AutoCes::fit`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoCesConfig {
    /// Seasonal period $m$ (`<= 1` restricts selection to [`CesSeasonality::None`]).
    pub period: usize,
    /// Optional fixed seasonality (`None` selects automatically by AICc).
    pub seasonality: Option<CesSeasonality>,
    /// Maximum optimizer iterations per candidate (default `200`).
    pub max_iter: usize,
}

impl Default for AutoCesConfig {
    fn default() -> Self {
        Self {
            period: 1,
            seasonality: None,
            max_iter: 200,
        }
    }
}

impl AutoCesConfig {
    /// Create a fluent [`AutoCesConfigBuilder`].
    #[must_use]
    pub fn builder() -> AutoCesConfigBuilder {
        AutoCesConfigBuilder::default()
    }
}

/// Fluent builder for [`AutoCesConfig`].
#[derive(Debug, Clone, Default)]
pub struct AutoCesConfigBuilder {
    period: Option<usize>,
    seasonality: Option<CesSeasonality>,
    max_iter: Option<usize>,
}

impl AutoCesConfigBuilder {
    /// Set seasonal period $m$.
    #[must_use]
    pub fn with_period(mut self, period: usize) -> Self {
        self.period = Some(period);
        self
    }

    /// Pin a specific [`CesSeasonality`] instead of AICc auto-selection.
    #[must_use]
    pub fn with_seasonality(mut self, seasonality: CesSeasonality) -> Self {
        self.seasonality = Some(seasonality);
        self
    }

    /// Set maximum optimizer iterations per candidate.
    #[must_use]
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = Some(max_iter);
        self
    }
}

impl ConfigBuilder for AutoCesConfigBuilder {
    type Config = AutoCesConfig;

    fn build(self) -> SoResult<Self::Config> {
        let period = self.period.unwrap_or(1);
        let max_iter = self.max_iter.unwrap_or(200);
        if max_iter == 0 {
            return Err(SoError::InvalidInput(
                "AutoCesConfig::max_iter must be >= 1".to_owned(),
            ));
        }
        if let Some(s) = self.seasonality
            && s != CesSeasonality::None
            && period < 2
        {
            return Err(SoError::InvalidInput(format!(
                "AutoCesConfig: seasonal CES ({s:?}) requires period >= 2, got {period}"
            )));
        }
        Ok(AutoCesConfig {
            period,
            seasonality: self.seasonality,
            max_iter,
        })
    }
}

/// Fitted Complex Exponential Smoothing model returned by [`AutoCes::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoCesFit {
    /// Selected CES seasonal variant.
    pub seasonality: CesSeasonality,
    /// Seasonal period $m$ (`1` when non-seasonal).
    pub period: usize,
    /// Complex smoothing real component $\alpha_0$.
    pub alpha_0: f64,
    /// Complex smoothing imaginary component $\alpha_1$.
    pub alpha_1: f64,
    /// Seasonal smoothing parameter $\beta$ (`Partial`) or $\beta_0$ (`Full`).
    pub beta_0: Option<f64>,
    /// Seasonal imaginary smoothing parameter $\beta_1$ (`Full`).
    pub beta_1: Option<f64>,
    /// Estimated innovation variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Concentrated Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Small-sample corrected AICc.
    pub aicc: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// In-sample one-step fitted values.
    pub fitted: Vec<f64>,
    /// In-sample one-step innovations.
    pub residuals: Vec<f64>,
    /// Number of observations $T$.
    pub n_obs: usize,
    #[serde(with = "serde_mat")]
    f_mat: Mat<f64>,
    g_vec: Vec<f64>,
    w_vec: Vec<f64>,
    terminal_state: Vec<f64>,
}

impl AutoCesFit {
    /// Forecast `steps` periods ahead with symmetric Gaussian intervals at level `1 - alpha`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `steps == 0` or `alpha` is outside `(0, 1)`.
    pub fn forecast(&self, steps: usize, alpha: f64) -> SoResult<ForecastResult> {
        if steps == 0 {
            return Err(SoError::InvalidInput(
                "AutoCesFit::forecast requires steps >= 1".to_owned(),
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "AutoCesFit::forecast alpha must be in (0, 1), got {alpha}"
            )));
        }
        let (mean, vars) = ssoe_forecast_moments(
            self.f_mat.as_ref(),
            &self.g_vec,
            &self.w_vec,
            &self.terminal_state,
            self.sigma2,
            steps,
        )?;
        let z = norm_ppf(1.0 - 0.5 * alpha);
        let std_errors: Vec<f64> = vars.iter().map(|&v| v.sqrt()).collect();
        let lower: Vec<f64> = mean
            .iter()
            .zip(std_errors.iter())
            .map(|(&m, &s)| m - z * s)
            .collect();
        let upper: Vec<f64> = mean
            .iter()
            .zip(std_errors.iter())
            .map(|(&m, &s)| m + z * s)
            .collect();
        Ok(ForecastResult {
            mean,
            std_errors,
            lower,
            upper,
            alpha,
        })
    }
}

impl Predictable<usize> for AutoCesFit {
    type Output = ForecastResult;

    fn predict(&self, input: &usize) -> SoResult<Self::Output> {
        self.forecast(*input, 0.05)
    }
}

/// Exact 3 Jury circle inequalities for $\rho(D_{\text{CES}}(\alpha_0, \alpha_1)) < 1$.
fn ces_jury_stable(a0: f64, a1: f64) -> bool {
    let eps = 1e-4;
    let c1 = (a0 - 1.5) * (a0 - 1.5) + (a1 - 0.5) * (a1 - 0.5) < 1.5 - eps;
    let c2 = (a0 - 0.5) * (a0 - 0.5) + (a1 - 1.0) * (a1 - 1.0) > 0.25 + eps;
    let c3 = a0 * a0 - 5.0 * a0 + a1 * a1 + 5.0 > eps;
    c1 && c2 && c3
}

fn build_ces_ssoe(
    seasonality: CesSeasonality,
    period: usize,
    params: &[f64],
) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let a0 = params[0];
    let a1 = params[1];
    match seasonality {
        CesSeasonality::None => {
            let mut f = Mat::<f64>::zeros(2, 2);
            f[(0, 0)] = 1.0;
            f[(0, 1)] = -(1.0 - a1);
            f[(1, 0)] = 1.0;
            f[(1, 1)] = 1.0 - a0;
            let g = vec![a0 - a1, a0 + a1];
            let w = vec![1.0, 0.0];
            (f, g, w)
        }
        CesSeasonality::Simple => {
            let dim = 2 * period;
            let mut f = Mat::<f64>::zeros(dim, dim);
            let last = 2 * (period - 1);
            f[(0, last)] = 1.0;
            f[(0, last + 1)] = -(1.0 - a1);
            f[(1, last)] = 1.0;
            f[(1, last + 1)] = 1.0 - a0;
            for r in 2..dim {
                f[(r, r - 2)] = 1.0;
            }
            let mut g = vec![0.0_f64; dim];
            g[0] = a0 - a1;
            g[1] = a0 + a1;
            let mut w = vec![0.0_f64; dim];
            w[last] = 1.0;
            (f, g, w)
        }
        CesSeasonality::Partial => {
            let beta = params[2];
            let dim = 2 + period;
            let mut f = Mat::<f64>::zeros(dim, dim);
            f[(0, 0)] = 1.0;
            f[(0, 1)] = -(1.0 - a1);
            f[(1, 0)] = 1.0;
            f[(1, 1)] = 1.0 - a0;
            f[(2, dim - 1)] = 1.0;
            for r in 3..dim {
                f[(r, r - 1)] = 1.0;
            }
            let mut g = vec![0.0_f64; dim];
            g[0] = a0 - a1;
            g[1] = a0 + a1;
            g[2] = beta;
            let mut w = vec![0.0_f64; dim];
            w[0] = 1.0;
            w[dim - 1] = 1.0;
            (f, g, w)
        }
        CesSeasonality::Full => {
            let b0 = params[2];
            let b1 = params[3];
            let dim = 2 + 2 * period;
            let mut f = Mat::<f64>::zeros(dim, dim);
            f[(0, 0)] = 1.0;
            f[(0, 1)] = -(1.0 - a1);
            f[(1, 0)] = 1.0;
            f[(1, 1)] = 1.0 - a0;
            let last_s = 2 + 2 * (period - 1);
            f[(2, last_s)] = 1.0;
            f[(2, last_s + 1)] = -(1.0 - b1);
            f[(3, last_s)] = 1.0;
            f[(3, last_s + 1)] = 1.0 - b0;
            for r in 4..dim {
                f[(r, r - 2)] = 1.0;
            }
            let mut g = vec![0.0_f64; dim];
            g[0] = a0 - a1;
            g[1] = a0 + a1;
            g[2] = b0 - b1;
            g[3] = b0 + b1;
            let mut w = vec![0.0_f64; dim];
            w[0] = 1.0;
            w[last_s] = 1.0;
            (f, g, w)
        }
    }
}

fn ces_param_count(seasonality: CesSeasonality, period: usize) -> usize {
    match seasonality {
        CesSeasonality::None => 5,
        CesSeasonality::Simple => 2 * period + 3,
        CesSeasonality::Partial => period + 6,
        CesSeasonality::Full => 2 * period + 7,
    }
}

struct CesObjective<'a> {
    y: &'a [f64],
    seasonality: CesSeasonality,
    period: usize,
}

impl ScalarObjective for CesObjective<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        let a0 = x[0];
        let a1 = x[1];
        if !(0.01..=2.99).contains(&a0) || !(0.01..=1.99).contains(&a1) {
            return Ok(1e12);
        }
        match self.seasonality {
            CesSeasonality::None | CesSeasonality::Simple => {
                if !ces_jury_stable(a0, a1) {
                    return Ok(1e12);
                }
            }
            CesSeasonality::Partial => {
                let beta = x[2];
                if !(0.0..=2.0).contains(&beta) {
                    return Ok(1e12);
                }
            }
            CesSeasonality::Full => {
                let b0 = x[2];
                let b1 = x[3];
                if !(0.01..=2.99).contains(&b0) || !(0.01..=1.99).contains(&b1) {
                    return Ok(1e12);
                }
            }
        }
        let (f_mat, g_vec, w_vec) = build_ces_ssoe(self.seasonality, self.period, x);
        if matches!(
            self.seasonality,
            CesSeasonality::Partial | CesSeasonality::Full
        ) && !discount_matrix_is_stable(f_mat.as_ref(), &g_vec, &w_vec, 1e-4)?
        {
            return Ok(1e12);
        }
        match ssoe_variable_projection(self.y, f_mat.as_ref(), &g_vec, &w_vec, f_mat.nrows()) {
            Ok(eval) => Ok(eval.sigma2.ln()),
            Err(_) => Ok(1e12),
        }
    }
}

fn fit_ces_candidate(
    y: &[f64],
    seasonality: CesSeasonality,
    period: usize,
    max_iter: usize,
) -> SoResult<AutoCesFit> {
    let k_param = ces_param_count(seasonality, period);
    let obj = CesObjective {
        y,
        seasonality,
        period,
    };
    let nm_cfg = NelderMeadConfig {
        max_iter: Some(max_iter),
        f_tol: 1e-8,
        x_tol: 1e-6,
        initial_step: 0.15,
        adaptive: true,
    };
    let base_starts = [(1.3, 1.0), (1.1, 0.9), (0.9, 1.0)];
    let mut best_params: Option<Vec<f64>> = None;
    let mut best_val = f64::INFINITY;

    for &(s0, s1) in &base_starts {
        let start = match seasonality {
            CesSeasonality::None | CesSeasonality::Simple => vec![s0, s1],
            CesSeasonality::Partial => vec![s0, s1, 0.1],
            CesSeasonality::Full => vec![s0, s1, 1.3, 1.0],
        };
        if let Ok(res) = nelder_mead(&obj, &start, &nm_cfg)
            && res.value < best_val
            && res.value < 1e11
        {
            best_val = res.value;
            best_params = Some(res.x);
        }
    }

    let params = best_params.unwrap_or_else(|| match seasonality {
        CesSeasonality::None | CesSeasonality::Simple => vec![1.3, 1.0],
        CesSeasonality::Partial => vec![1.3, 1.0, 0.1],
        CesSeasonality::Full => vec![1.3, 1.0, 1.3, 1.0],
    });
    let (f_mat, g_vec, w_vec) = build_ces_ssoe(seasonality, period, &params);
    let eval = ssoe_variable_projection(y, f_mat.as_ref(), &g_vec, &w_vec, f_mat.nrows())?;
    let t_len = y.len();
    let log_lik = -(t_len as f64) * (HALF_LN_2PI + 0.5 + 0.5 * eval.sigma2.ln());
    let (aic, aicc, bic) = info_criteria(log_lik, k_param, t_len);
    let _ = &eval.v0;

    let (beta_0, beta_1) = match seasonality {
        CesSeasonality::None | CesSeasonality::Simple => (None, None),
        CesSeasonality::Partial => (Some(params[2]), None),
        CesSeasonality::Full => (Some(params[2]), Some(params[3])),
    };

    Ok(AutoCesFit {
        seasonality,
        period: if seasonality == CesSeasonality::None {
            1
        } else {
            period
        },
        alpha_0: params[0],
        alpha_1: params[1],
        beta_0,
        beta_1,
        sigma2: eval.sigma2,
        log_likelihood: log_lik,
        aic,
        aicc,
        bic,
        fitted: eval.fitted,
        residuals: eval.residuals,
        n_obs: t_len,
        f_mat,
        g_vec,
        w_vec,
        terminal_state: eval.terminal_state,
    })
}

/// Automatic Complex Exponential Smoothing (`AutoCes`, Svetunkov, Kourentzes & Ord 2022).
#[derive(Debug, Clone, Copy, Default)]
pub struct AutoCes;

impl AutoCes {
    /// Fit CES, automatically selecting among `{None}` (if `period <= 1`) or
    /// `{None, Simple, Partial, Full}` (if `period >= 2`) by AICc unless pinned in `config`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`],
    /// or [`SoError::InvalidInput`] on invalid configuration or too-short series.
    pub fn fit(y: &[f64], config: &AutoCesConfig) -> SoResult<AutoCesFit> {
        validate_series("AutoCes", y, 4)?;
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "AutoCesConfig::max_iter must be >= 1".to_owned(),
            ));
        }

        let candidates: Vec<CesSeasonality> = if let Some(s) = config.seasonality {
            if s != CesSeasonality::None && config.period < 2 {
                return Err(SoError::InvalidInput(format!(
                    "AutoCes: seasonal variant {s:?} requires period >= 2, got {}",
                    config.period
                )));
            }
            vec![s]
        } else if config.period <= 1 {
            vec![CesSeasonality::None]
        } else {
            let mut list = vec![CesSeasonality::None];
            for cand in [
                CesSeasonality::Simple,
                CesSeasonality::Partial,
                CesSeasonality::Full,
            ] {
                if y.len() > ces_param_count(cand, config.period) + 1 {
                    list.push(cand);
                }
            }
            list
        };

        let mut best: Option<AutoCesFit> = None;
        for cand in candidates {
            if let Ok(fit) = fit_ces_candidate(y, cand, config.period.max(1), config.max_iter) {
                let is_better = match &best {
                    None => true,
                    Some(prev) => fit.aicc < prev.aicc,
                };
                if is_better {
                    best = Some(fit);
                }
            }
        }
        best.ok_or_else(|| SoError::ConvergenceFailure {
            algorithm: "AutoCes".to_owned(),
            iterations: config.max_iter,
            detail: "no stable CES candidate converged".to_owned(),
        })
    }
}

// ============================================================================
// Tbats (De Livera, Hyndman & Snyder 2011)
// ============================================================================

/// Configuration for [`Tbats::fit`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TbatsConfig {
    /// Seasonal periods $\{m_1, \dots, m_J\}$ (each $\ge 2$; empty disables seasonality).
    pub seasonal_periods: Vec<usize>,
    /// Optional fixed Box–Cox flag (`None` compares off vs on when $\min_t y_t > 0$).
    pub use_box_cox: Option<bool>,
    /// Optional fixed trend flag (`None` compares off vs on).
    pub use_trend: Option<bool>,
    /// Optional fixed damped-trend flag (`None` compares undamped vs damped when trend is on).
    pub use_damped_trend: Option<bool>,
    /// Attempt ARMA error modeling on innovations via `AutoArima` (default `true`).
    pub use_arma_errors: bool,
    /// Apply DHS (2011) second-order Box–Cox bias adjustment to point forecasts (default `true`).
    pub bias_adjust: bool,
    /// Upper cap on Fourier harmonics $k_r$ per seasonal period (default `12`).
    pub max_harmonics: usize,
    /// Maximum optimizer iterations per candidate (default `150`).
    pub max_iter: usize,
}

impl Default for TbatsConfig {
    fn default() -> Self {
        Self {
            seasonal_periods: Vec::new(),
            use_box_cox: None,
            use_trend: None,
            use_damped_trend: None,
            use_arma_errors: true,
            bias_adjust: true,
            max_harmonics: 12,
            max_iter: 150,
        }
    }
}

impl TbatsConfig {
    /// Create a fluent [`TbatsConfigBuilder`].
    #[must_use]
    pub fn builder() -> TbatsConfigBuilder {
        TbatsConfigBuilder::default()
    }
}

/// Fluent builder for [`TbatsConfig`].
#[derive(Debug, Clone, Default)]
pub struct TbatsConfigBuilder {
    seasonal_periods: Vec<usize>,
    use_box_cox: Option<bool>,
    use_trend: Option<bool>,
    use_damped_trend: Option<bool>,
    use_arma_errors: Option<bool>,
    bias_adjust: Option<bool>,
    max_harmonics: Option<usize>,
    max_iter: Option<usize>,
}

impl TbatsConfigBuilder {
    /// Set seasonal periods $\{m_1, \dots, m_J\}$.
    #[must_use]
    pub fn with_seasonal_periods(mut self, periods: Vec<usize>) -> Self {
        self.seasonal_periods = periods;
        self
    }

    /// Force Box–Cox transformation on or off.
    #[must_use]
    pub fn with_box_cox(mut self, enabled: bool) -> Self {
        self.use_box_cox = Some(enabled);
        self
    }

    /// Force trend component on or off.
    #[must_use]
    pub fn with_trend(mut self, enabled: bool) -> Self {
        self.use_trend = Some(enabled);
        self
    }

    /// Force damped trend on or off.
    #[must_use]
    pub fn with_damped_trend(mut self, enabled: bool) -> Self {
        self.use_damped_trend = Some(enabled);
        self
    }

    /// Enable or disable ARMA error modeling.
    #[must_use]
    pub fn with_arma_errors(mut self, enabled: bool) -> Self {
        self.use_arma_errors = Some(enabled);
        self
    }

    /// Enable or disable Box–Cox bias adjustment on point forecasts.
    #[must_use]
    pub fn with_bias_adjust(mut self, enabled: bool) -> Self {
        self.bias_adjust = Some(enabled);
        self
    }

    /// Set maximum harmonics per seasonal period.
    #[must_use]
    pub fn with_max_harmonics(mut self, max_harmonics: usize) -> Self {
        self.max_harmonics = Some(max_harmonics);
        self
    }

    /// Set maximum optimizer iterations.
    #[must_use]
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = Some(max_iter);
        self
    }
}

impl ConfigBuilder for TbatsConfigBuilder {
    type Config = TbatsConfig;

    fn build(self) -> SoResult<Self::Config> {
        for &m in &self.seasonal_periods {
            if m < 2 {
                return Err(SoError::InvalidInput(format!(
                    "TbatsConfig: every seasonal period must be >= 2, got {m}"
                )));
            }
        }
        let max_harmonics = self.max_harmonics.unwrap_or(12);
        let max_iter = self.max_iter.unwrap_or(150);
        if max_harmonics == 0 {
            return Err(SoError::InvalidInput(
                "TbatsConfig::max_harmonics must be >= 1".to_owned(),
            ));
        }
        if max_iter == 0 {
            return Err(SoError::InvalidInput(
                "TbatsConfig::max_iter must be >= 1".to_owned(),
            ));
        }
        Ok(TbatsConfig {
            seasonal_periods: self.seasonal_periods,
            use_box_cox: self.use_box_cox,
            use_trend: self.use_trend,
            use_damped_trend: self.use_damped_trend,
            use_arma_errors: self.use_arma_errors.unwrap_or(true),
            bias_adjust: self.bias_adjust.unwrap_or(true),
            max_harmonics,
            max_iter,
        })
    }
}

/// Fitted TBATS model returned by [`Tbats::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TbatsFit {
    /// Seasonal periods $\{m_1, \dots, m_J\}$.
    pub seasonal_periods: Vec<usize>,
    /// Selected Fourier harmonic counts $\{k_1, \dots, k_J\}$.
    pub harmonics: Vec<usize>,
    /// Estimated Box–Cox parameter $\omega$ (`None` if disabled).
    pub box_cox_lambda: Option<f64>,
    /// Whether a trend state is active.
    pub use_trend: bool,
    /// Whether trend damping is active.
    pub use_damped_trend: bool,
    /// Level smoothing $\alpha$.
    pub alpha: f64,
    /// Trend smoothing $\beta$, if active.
    pub beta: Option<f64>,
    /// Trend damping $\phi \in [0.8, 1.0]$, if active.
    pub phi: Option<f64>,
    /// Seasonal smoothing parameters $\gamma_1^{(r)}$ per period.
    pub gamma_1: Vec<f64>,
    /// Seasonal conjugate smoothing parameters $\gamma_2^{(r)}$ per period.
    pub gamma_2: Vec<f64>,
    /// Stationary ARMA error AR coefficients $\boldsymbol{\varphi}$.
    pub ar_coefs: Vec<f64>,
    /// Invertible ARMA error MA coefficients $\boldsymbol{\theta}$.
    pub ma_coefs: Vec<f64>,
    /// Transformed-scale innovation variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Original-scale log-likelihood (including Box–Cox Jacobian when active).
    pub log_likelihood: f64,
    /// Original-scale Akaike Information Criterion.
    pub aic: f64,
    /// Small-sample corrected AICc.
    pub aicc: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Original-scale in-sample fitted values.
    pub fitted: Vec<f64>,
    /// Transformed-scale one-step innovations $\varepsilon_t$.
    pub residuals: Vec<f64>,
    /// Number of observations $T$.
    pub n_obs: usize,
    /// Whether Box–Cox back-transformation applies second-order bias adjustment.
    pub bias_adjust: bool,
    #[serde(with = "serde_mat")]
    f_mat: Mat<f64>,
    g_vec: Vec<f64>,
    w_vec: Vec<f64>,
    terminal_state: Vec<f64>,
}

fn inv_boxcox_point(u: f64, omega: f64) -> f64 {
    if omega.abs() < 1e-12 {
        u.exp()
    } else {
        let base = (omega * u + 1.0).max(1e-12);
        base.powf(1.0 / omega)
    }
}

fn inv_boxcox_bias_adjusted(mu: f64, var: f64, omega: f64) -> f64 {
    if omega.abs() < 1e-12 {
        mu.exp() * (1.0 + 0.5 * var)
    } else {
        let base = (omega * mu + 1.0).max(1e-12);
        let adj = 1.0 + (var * (1.0 - omega)) / (2.0 * base * base);
        base.powf(1.0 / omega) * adj.max(0.0)
    }
}

impl TbatsFit {
    /// Forecast `steps` periods ahead on the original observation scale.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `steps == 0` or `alpha` is outside `(0, 1)`.
    pub fn forecast(&self, steps: usize, alpha: f64) -> SoResult<ForecastResult> {
        if steps == 0 {
            return Err(SoError::InvalidInput(
                "TbatsFit::forecast requires steps >= 1".to_owned(),
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "TbatsFit::forecast alpha must be in (0, 1), got {alpha}"
            )));
        }
        let (mu_t, var_t) = ssoe_forecast_moments(
            self.f_mat.as_ref(),
            &self.g_vec,
            &self.w_vec,
            &self.terminal_state,
            self.sigma2,
            steps,
        )?;
        let z = norm_ppf(1.0 - 0.5 * alpha);
        let mut mean = Vec::with_capacity(steps);
        let mut std_errors = Vec::with_capacity(steps);
        let mut lower = Vec::with_capacity(steps);
        let mut upper = Vec::with_capacity(steps);

        for (&mu, &var) in mu_t.iter().zip(var_t.iter()) {
            let sd = var.sqrt();
            if let Some(omega) = self.box_cox_lambda {
                let m = if self.bias_adjust {
                    inv_boxcox_bias_adjusted(mu, var, omega)
                } else {
                    inv_boxcox_point(mu, omega)
                };
                let lo = inv_boxcox_point(mu - z * sd, omega);
                let hi = inv_boxcox_point(mu + z * sd, omega);
                mean.push(m);
                lower.push(lo);
                upper.push(hi);
                std_errors.push(((hi - lo) / (2.0 * z)).max(0.0));
            } else {
                mean.push(mu);
                std_errors.push(sd);
                lower.push(mu - z * sd);
                upper.push(mu + z * sd);
            }
        }
        Ok(ForecastResult {
            mean,
            std_errors,
            lower,
            upper,
            alpha,
        })
    }
}

impl Predictable<usize> for TbatsFit {
    type Output = ForecastResult;

    fn predict(&self, input: &usize) -> SoResult<Self::Output> {
        self.forecast(*input, 0.05)
    }
}

/// Local profile Box–Cox log-likelihood using `so_special::boxcox` (zero `so-stats` dependency).
fn profile_boxcox_llf(y: &[f64], lmbda: f64) -> f64 {
    let n = y.len() as f64;
    let mut sum_z = NeumaierSum::new();
    let mut sum_log = NeumaierSum::new();
    let mut zs = Vec::with_capacity(y.len());
    for &yt in y {
        let z = boxcox(yt, lmbda);
        if !z.is_finite() {
            return f64::NEG_INFINITY;
        }
        zs.push(z);
        sum_z.add(z);
        sum_log.add(yt.ln());
    }
    let mean_z = sum_z.sum() / n;
    let mut ss = NeumaierSum::new();
    for &z in &zs {
        let d = z - mean_z;
        ss.add(d * d);
    }
    let var_z = (ss.sum() / n).max(1e-15);
    -0.5 * n * var_z.ln() + (lmbda - 1.0) * sum_log.sum()
}

/// Select per-period Fourier harmonic counts $k_r \in 1..=\min(\lfloor m_r/2 \rfloor, \text{max\_harmonics})$
/// via sequential OLS AIC screening.
fn select_tbats_harmonics(
    y: &[f64],
    periods: &[usize],
    max_harmonics: usize,
) -> SoResult<Vec<usize>> {
    let n = y.len();
    let mut chosen = Vec::with_capacity(periods.len());
    let mut residual = y.to_vec();

    for &m in periods {
        let k_cap = (m / 2).min(max_harmonics).max(1);
        let mut best_k = 1usize;
        let mut best_aic = f64::INFINITY;
        let mut best_resid = residual.clone();

        for k in 1..=k_cap {
            let mut cols: Vec<Vec<f64>> = Vec::new();
            cols.push(vec![1.0; n]);
            for j in 1..=k {
                let is_nyquist = m.is_multiple_of(2) && 2 * j == m;
                let omega = 2.0 * PI * (j as f64) / (m as f64);
                let mut c_col = Vec::with_capacity(n);
                let mut s_col = Vec::with_capacity(n);
                for t in 0..n {
                    let ang = omega * (t as f64);
                    c_col.push(ang.cos());
                    if !is_nyquist {
                        s_col.push(ang.sin());
                    }
                }
                cols.push(c_col);
                if !is_nyquist {
                    cols.push(s_col);
                }
            }
            let p_cols = cols.len();
            if p_cols + 2 >= n {
                break;
            }
            let x_mat = Mat::from_fn(n, p_cols, |t, c| cols[c][t]);
            let qr = ColPivQrSolver::factor_equilibrated(x_mat.as_ref())?;
            let beta = qr.solve_ls(col_ref_from_slice(&residual))?;
            let mut sse = NeumaierSum::new();
            let mut cur_resid = Vec::with_capacity(n);
            for t in 0..n {
                let mut pred = 0.0;
                for c in 0..p_cols {
                    pred += cols[c][t] * beta[c];
                }
                let e = residual[t] - pred;
                cur_resid.push(e);
                sse.add(e * e);
            }
            let sigma2 = (sse.sum() / (n as f64)).max(1e-12);
            let ll = -(n as f64) * (HALF_LN_2PI + 0.5 + 0.5 * sigma2.ln());
            let (aic, _, _) = info_criteria(ll, p_cols + 1, n);
            if aic < best_aic {
                best_aic = aic;
                best_k = k;
                best_resid = cur_resid;
            }
        }
        chosen.push(best_k);
        residual = best_resid;
    }
    Ok(chosen)
}

#[derive(Clone)]
struct TbatsLayout {
    periods: Vec<usize>,
    harmonics: Vec<usize>,
    use_trend: bool,
    use_damped: bool,
    p: usize,
    q: usize,
    m0: usize,
    n_nyquist: usize,
}

impl TbatsLayout {
    fn new(
        periods: &[usize],
        harmonics: &[usize],
        use_trend: bool,
        use_damped: bool,
        p: usize,
        q: usize,
    ) -> Self {
        let mut m0 = if use_trend { 2 } else { 1 };
        let mut n_nyquist = 0usize;
        for (&m, &k) in periods.iter().zip(harmonics.iter()) {
            for j in 1..=k {
                if m.is_multiple_of(2) && 2 * j == m {
                    m0 += 1;
                    n_nyquist += 1;
                } else {
                    m0 += 2;
                }
            }
        }
        Self {
            periods: periods.to_vec(),
            harmonics: harmonics.to_vec(),
            use_trend,
            use_damped,
            p,
            q,
            m0,
            n_nyquist,
        }
    }

    fn build_ssoe(&self, params: &TbatsParams) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
        let alpha = params.alpha;
        let beta = params.beta;
        let phi = params.phi;
        let gamma_1 = &params.gamma_1;
        let gamma_2 = &params.gamma_2;
        let ar = &params.ar;
        let ma = &params.ma;
        let m0 = self.m0;
        let p = self.p;
        let q = self.q;
        let dim = m0 + p + q;

        let mut f = Mat::<f64>::zeros(dim, dim);
        let mut g = vec![0.0_f64; dim];
        let mut w = vec![0.0_f64; dim];

        // Level & optional trend block.
        w[0] = 1.0;
        g[0] = alpha;
        f[(0, 0)] = 1.0;
        let mut offset = 1usize;
        if self.use_trend {
            let damp = if self.use_damped { phi } else { 1.0 };
            w[1] = damp;
            g[1] = beta;
            f[(0, 1)] = damp;
            f[(1, 1)] = damp;
            offset = 2;
        }

        // Trigonometric seasonal blocks (DHS 2011 Eq. 5 & 7: w_j = [cos, sin] or [-1] at Nyquist
        // so D_j = F_j - g_j w_j^T has exact det(D_j) = 1 - gamma_1 < 1 for all gamma_1 in (0, 1)).
        for (r, (&m, &k)) in self.periods.iter().zip(self.harmonics.iter()).enumerate() {
            let g1 = gamma_1[r];
            let g2 = gamma_2[r];
            for j in 1..=k {
                if m.is_multiple_of(2) && 2 * j == m {
                    w[offset] = -1.0;
                    g[offset] = g1;
                    f[(offset, offset)] = -1.0;
                    offset += 1;
                } else {
                    let lam = 2.0 * PI * (j as f64) / (m as f64);
                    let c = lam.cos();
                    let s = lam.sin();
                    w[offset] = c;
                    w[offset + 1] = s;
                    g[offset] = g1;
                    g[offset + 1] = g2;
                    f[(offset, offset)] = c;
                    f[(offset, offset + 1)] = s;
                    f[(offset + 1, offset)] = -s;
                    f[(offset + 1, offset + 1)] = c;
                    offset += 2;
                }
            }
        }

        // ARMA blocks (d_t and eps_t companion shifts).
        for (i, &phi_i) in ar.iter().enumerate() {
            w[m0 + i] = phi_i;
            for r in 0..m0 {
                f[(r, m0 + i)] = g[r] * phi_i;
            }
            f[(m0, m0 + i)] = phi_i;
        }
        for (j, &theta_j) in ma.iter().enumerate() {
            w[m0 + p + j] = theta_j;
            for r in 0..m0 {
                f[(r, m0 + p + j)] = g[r] * theta_j;
            }
            if p > 0 {
                f[(m0, m0 + p + j)] = theta_j;
            }
        }
        if p > 0 {
            g[m0] = 1.0;
            for i in 1..p {
                f[(m0 + i, m0 + i - 1)] = 1.0;
            }
        }
        if q > 0 {
            g[m0 + p] = 1.0;
            for j in 1..q {
                f[(m0 + p + j, m0 + p + j - 1)] = 1.0;
            }
        }

        (f, g, w)
    }

    fn total_params(&self, use_box_cox: bool) -> usize {
        let j_seas = self.periods.len();
        let bc_k = usize::from(use_box_cox);
        let trend_k = if self.use_trend {
            1 + usize::from(self.use_damped)
        } else {
            0
        };
        let seas_k = (2 * j_seas).saturating_sub(self.n_nyquist);
        self.m0 + 1 + bc_k + 1 + trend_k + seas_k + self.p + self.q
    }
}

struct TbatsObjective<'a> {
    y_orig: &'a [f64],
    sum_log_y: f64,
    layout: &'a TbatsLayout,
    use_box_cox: bool,
}

struct TbatsParams {
    omega: Option<f64>,
    alpha: f64,
    beta: f64,
    phi: f64,
    gamma_1: Vec<f64>,
    gamma_2: Vec<f64>,
    ar: Vec<f64>,
    ma: Vec<f64>,
}

struct TbatsFullEval {
    ll: f64,
    eval: SsoeEval,
    f_mat: Mat<f64>,
    g_vec: Vec<f64>,
    w_vec: Vec<f64>,
}

impl TbatsObjective<'_> {
    fn unpack(&self, x: &[f64]) -> TbatsParams {
        let mut idx = 0usize;
        let omega = if self.use_box_cox {
            let v = x[idx];
            idx += 1;
            Some(v)
        } else {
            None
        };
        let alpha = x[idx];
        idx += 1;
        let beta = if self.layout.use_trend {
            let v = x[idx];
            idx += 1;
            v
        } else {
            0.0
        };
        let phi = if self.layout.use_trend && self.layout.use_damped {
            let v = x[idx];
            idx += 1;
            v
        } else {
            1.0
        };
        let j_seas = self.layout.periods.len();
        let mut gamma_1 = Vec::with_capacity(j_seas);
        let mut gamma_2 = Vec::with_capacity(j_seas);
        for _ in 0..j_seas {
            gamma_1.push(x[idx]);
            gamma_2.push(x[idx + 1]);
            idx += 2;
        }
        let ar = unconstrained_to_ar(&x[idx..idx + self.layout.p]);
        idx += self.layout.p;
        let ma = unconstrained_to_ma(&x[idx..idx + self.layout.q]);
        TbatsParams {
            omega,
            alpha,
            beta,
            phi,
            gamma_1,
            gamma_2,
            ar,
            ma,
        }
    }

    fn evaluate_full(&self, x: &[f64]) -> SoResult<TbatsFullEval> {
        let p = self.unpack(x);
        if let Some(w) = p.omega
            && !(-0.1..=1.5).contains(&w)
        {
            return Err(SoError::InvalidInput("box-cox out of bounds".to_owned()));
        }
        if !(1e-4..=1.5).contains(&p.alpha) {
            return Err(SoError::InvalidInput("alpha out of bounds".to_owned()));
        }
        if self.layout.use_trend && !(-0.5..=1.0).contains(&p.beta) {
            return Err(SoError::InvalidInput("beta out of bounds".to_owned()));
        }
        if self.layout.use_trend && self.layout.use_damped && !(0.8..=1.0).contains(&p.phi) {
            return Err(SoError::InvalidInput("phi out of bounds".to_owned()));
        }
        for (&a, &b) in p.gamma_1.iter().zip(p.gamma_2.iter()) {
            if !(-0.5..=0.5).contains(&a) || !(-0.5..=0.5).contains(&b) {
                return Err(SoError::InvalidInput("gamma out of bounds".to_owned()));
            }
        }
        let (f_mat, g_vec, w_vec) = self.layout.build_ssoe(&p);
        if !discount_matrix_is_stable(f_mat.as_ref(), &g_vec, &w_vec, 1e-7)? {
            return Err(SoError::NumericalInstability("unstable TBATS".to_owned()));
        }

        let y_work: Vec<f64> = if let Some(w) = p.omega {
            self.y_orig.iter().map(|&v| boxcox(v, w)).collect()
        } else {
            self.y_orig.to_vec()
        };
        let eval =
            ssoe_variable_projection(&y_work, f_mat.as_ref(), &g_vec, &w_vec, self.layout.m0)?;
        let n = self.y_orig.len() as f64;
        let jac = p.omega.map_or(0.0, |w| (w - 1.0) * self.sum_log_y);
        let ll = -n * (HALF_LN_2PI + 0.5 + 0.5 * eval.sigma2.ln()) + jac;
        Ok(TbatsFullEval {
            ll,
            eval,
            f_mat,
            g_vec,
            w_vec,
        })
    }
}

impl ScalarObjective for TbatsObjective<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        match self.evaluate_full(x) {
            Ok(full) if full.ll.is_finite() => Ok(-full.ll),
            _ => Ok(1e12),
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "TBATS candidate fitting passes explicit model structure flags and initial parameter vectors"
)]
fn fit_tbats_candidate(
    y: &[f64],
    sum_log_y: f64,
    periods: &[usize],
    harmonics: &[usize],
    use_box_cox: bool,
    init_lambda: Option<f64>,
    use_trend: bool,
    use_damped: bool,
    init_ar: &[f64],
    init_ma: &[f64],
    bias_adjust: bool,
    max_iter: usize,
) -> SoResult<TbatsFit> {
    let layout = TbatsLayout::new(
        periods,
        harmonics,
        use_trend,
        use_damped,
        init_ar.len(),
        init_ma.len(),
    );
    let obj = TbatsObjective {
        y_orig: y,
        sum_log_y,
        layout: &layout,
        use_box_cox,
    };

    let mut x0 = Vec::new();
    if use_box_cox {
        x0.push(init_lambda.unwrap_or(0.5).clamp(0.0, 1.0));
    }
    x0.push(0.09);
    if use_trend {
        x0.push(0.02);
        if use_damped {
            x0.push(0.95);
        }
    }
    for _ in periods {
        x0.push(0.005);
        x0.push(0.001);
    }
    x0.extend(ar_to_unconstrained(init_ar));
    let neg_ma: Vec<f64> = init_ma.iter().map(|&v| -v).collect();
    x0.extend(ar_to_unconstrained(&neg_ma));

    let nm_cfg = NelderMeadConfig {
        max_iter: Some(max_iter),
        f_tol: 1e-6,
        x_tol: 1e-5,
        initial_step: 0.05,
        adaptive: true,
    };
    let best_x = match nelder_mead(&obj, &x0, &nm_cfg) {
        Ok(res) if res.value < 1e11 => res.x,
        _ => x0,
    };
    let full = obj.evaluate_full(&best_x)?;
    let p_opt = obj.unpack(&best_x);

    let k_params = layout.total_params(use_box_cox);
    let (aic, aicc, bic) = info_criteria(full.ll, k_params, y.len());
    let fitted: Vec<f64> = if let Some(w) = p_opt.omega {
        full.eval
            .fitted
            .iter()
            .map(|&mu| {
                if bias_adjust {
                    inv_boxcox_bias_adjusted(mu, full.eval.sigma2, w)
                } else {
                    inv_boxcox_point(mu, w)
                }
            })
            .collect()
    } else {
        full.eval.fitted
    };
    let _ = &full.eval.v0;

    Ok(TbatsFit {
        seasonal_periods: periods.to_vec(),
        harmonics: harmonics.to_vec(),
        box_cox_lambda: p_opt.omega,
        use_trend,
        use_damped_trend: use_trend && use_damped,
        alpha: p_opt.alpha,
        beta: use_trend.then_some(p_opt.beta),
        phi: (use_trend && use_damped).then_some(p_opt.phi),
        gamma_1: p_opt.gamma_1,
        gamma_2: p_opt.gamma_2,
        ar_coefs: p_opt.ar,
        ma_coefs: p_opt.ma,
        sigma2: full.eval.sigma2,
        log_likelihood: full.ll,
        aic,
        aicc,
        bic,
        fitted,
        residuals: full.eval.residuals,
        n_obs: y.len(),
        bias_adjust,
        f_mat: full.f_mat,
        g_vec: full.g_vec,
        w_vec: full.w_vec,
        terminal_state: full.eval.terminal_state,
    })
}

/// Trigonometric seasonality, Box–Cox transformation, ARMA errors, Trend and Seasonal
/// components model (`Tbats`, De Livera, Hyndman & Snyder 2011).
#[derive(Debug, Clone, Copy, Default)]
pub struct Tbats;

impl Tbats {
    /// Fit TBATS with automatic Fourier harmonic selection, Box–Cox / trend / damping
    /// AIC comparison, and optional ARMA innovation polishing.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`],
    /// [`SoError::InvalidInput`], or [`SoError::ConvergenceFailure`].
    pub fn fit(y: &[f64], config: &TbatsConfig) -> SoResult<TbatsFit> {
        validate_series("Tbats", y, 6)?;
        validate_finite_slice("Tbats", y)?;
        for &m in &config.seasonal_periods {
            if m < 2 {
                return Err(SoError::InvalidInput(format!(
                    "Tbats: seasonal period must be >= 2, got {m}"
                )));
            }
        }
        if config.max_harmonics == 0 || config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "TbatsConfig: max_harmonics and max_iter must be >= 1".to_owned(),
            ));
        }

        let strictly_positive = y.iter().all(|&v| v > 0.0);
        if config.use_box_cox == Some(true) && !strictly_positive {
            return Err(SoError::InvalidInput(
                "Tbats: use_box_cox=true requires strictly positive observations".to_owned(),
            ));
        }
        let sum_log_y = if strictly_positive {
            let mut acc = NeumaierSum::new();
            for &yt in y {
                acc.add(yt.ln());
            }
            acc.sum()
        } else {
            0.0
        };
        let init_lambda = if strictly_positive {
            brent_min(|l| -profile_boxcox_llf(y, l), 0.0, 1.0, 1e-6, 100)
                .map(|(l, _)| l)
                .ok()
        } else {
            None
        };

        let harmonics = if config.seasonal_periods.is_empty() {
            Vec::new()
        } else {
            select_tbats_harmonics(y, &config.seasonal_periods, config.max_harmonics)?
        };

        let bc_choices: Vec<bool> = match config.use_box_cox {
            Some(v) => vec![v],
            None if strictly_positive => vec![false, true],
            None => vec![false],
        };
        let trend_choices: Vec<(bool, bool)> = match (config.use_trend, config.use_damped_trend) {
            (Some(false), _) => vec![(false, false)],
            (Some(true), Some(d)) => vec![(true, d)],
            (Some(true), None) => vec![(true, false), (true, true)],
            (None, Some(true)) => vec![(false, false), (true, true)],
            (None, Some(false)) => vec![(false, false), (true, false)],
            (None, None) => vec![(false, false), (true, false), (true, true)],
        };

        let mut best: Option<TbatsFit> = None;
        for &bc in &bc_choices {
            for &(tr, damp) in &trend_choices {
                if let Ok(fit) = fit_tbats_candidate(
                    y,
                    sum_log_y,
                    &config.seasonal_periods,
                    &harmonics,
                    bc,
                    init_lambda,
                    tr,
                    damp,
                    &[],
                    &[],
                    config.bias_adjust,
                    config.max_iter,
                ) {
                    let is_better = match &best {
                        None => true,
                        Some(prev) => fit.aic < prev.aic,
                    };
                    if is_better {
                        best = Some(fit);
                    }
                }
            }
        }

        let mut best_fit = best.ok_or_else(|| SoError::ConvergenceFailure {
            algorithm: "Tbats".to_owned(),
            iterations: config.max_iter,
            detail: "no stable TBATS candidate converged".to_owned(),
        })?;

        // Optional ARMA innovation modeling retained strictly iff joint TBATS AIC improves.
        if config.use_arma_errors && y.len() >= 20 {
            let arma_cfg = AutoArimaConfig {
                max_p: 3,
                max_d: 0,
                max_q: 3,
                d: Some(0),
                period: 0,
                max_sp: 0,
                max_sd: 0,
                max_sq: 0,
                sd: Some(0),
                criterion: AutoArimaCriterion::Aic,
                max_models: 16,
            };
            if let Ok(arma_fit) = AutoArima::fit(&best_fit.residuals, &arma_cfg)
                && (!arma_fit.ar_coefs.is_empty() || !arma_fit.ma_coefs.is_empty())
                && let Ok(arma_tbats) = fit_tbats_candidate(
                    y,
                    sum_log_y,
                    &config.seasonal_periods,
                    &harmonics,
                    best_fit.box_cox_lambda.is_some(),
                    best_fit.box_cox_lambda,
                    best_fit.use_trend,
                    best_fit.use_damped_trend,
                    &arma_fit.ar_coefs,
                    &arma_fit.ma_coefs,
                    config.bias_adjust,
                    config.max_iter,
                )
                && arma_tbats.aic < best_fit.aic
            {
                best_fit = arma_tbats;
            }
        }

        Ok(best_fit)
    }
}

/// Seasonal naive forecaster $\hat{y}_{T+h|T} = y_{T + ((h-1) \bmod m) - m}$ with exact
/// seasonal random-walk forecast error standard errors $\hat{\sigma}_s \sqrt{\lfloor (h-1)/m \rfloor + 1}$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `period == 0`, `steps == 0`, or `alpha` is outside `(0, 1)`,
/// [`SoError::InsufficientObservations`] if `y.len() <= period`, or [`SoError::NonFiniteInput`].
pub fn seasonal_naive_forecast(
    y: &[f64],
    period: usize,
    steps: usize,
    alpha: f64,
) -> SoResult<ForecastResult> {
    if period == 0 {
        return Err(SoError::InvalidInput(
            "seasonal_naive_forecast requires period >= 1".to_owned(),
        ));
    }
    if steps == 0 {
        return Err(SoError::InvalidInput(
            "seasonal_naive_forecast requires steps >= 1".to_owned(),
        ));
    }
    validate_positive("alpha", alpha)?;
    if alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "seasonal_naive_forecast alpha must be in (0, 1), got {alpha}"
        )));
    }
    validate_series("seasonal_naive_forecast", y, period + 1)?;

    let t_len = y.len();
    let mut ss = NeumaierSum::new();
    for t in period..t_len {
        let d = y[t] - y[t - period];
        ss.add(d * d);
    }
    let sigma_s = (ss.sum() / ((t_len - period) as f64)).sqrt();
    let z = norm_ppf(1.0 - 0.5 * alpha);

    let mut mean = Vec::with_capacity(steps);
    let mut std_errors = Vec::with_capacity(steps);
    let mut lower = Vec::with_capacity(steps);
    let mut upper = Vec::with_capacity(steps);

    for h in 1..=steps {
        let src = t_len - period + ((h - 1) % period);
        let k_cycles = ((h - 1) / period) + 1;
        let m = y[src];
        let se = sigma_s * (k_cycles as f64).sqrt();
        mean.push(m);
        std_errors.push(se);
        lower.push(m - z * se);
        upper.push(m + z * se);
    }

    Ok(ForecastResult {
        mean,
        std_errors,
        lower,
        upper,
        alpha,
    })
}
