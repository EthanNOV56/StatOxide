//! Exact state-space ARIMA / SARIMAX estimation (Harvey–Gardner Kalman MLE with
//! Jones 1980 / Monahan 1984 unconstrained PACF stationarity & invertibility transforms),
//! Hyndman–Khandakar stepwise Auto-ARIMA, innovation state-space ETS (Exponential
//! Smoothing / Holt–Winters), and the Hyndman–Billah Theta forecasting model.

use std::cell::RefCell;
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult};
use so_linalg::{
    ColPivQrSolver, ColRef, Mat, MatRef, Par, accurate_mean_and_residuals, axpy,
    cholesky_packed_lower_in_place, col_ref_from_slice, dot, inf_norm, l2_norm, mat_vec_mul,
    outer_product, packed_lower_len, solve_discrete_lyapunov, trsv_packed_lower_in_place,
    trsv_packed_lower_t_in_place, validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, FiniteDiffObjective, LbfgsConfig, NelderMeadConfig, OptimConfig,
    ScalarObjective, TwiceDiffObjective, brent_min, minimize_lbfgs, minimize_lbfgs_b, nelder_mead,
};
use so_reg::OlsModel;
use so_special::{NeumaierSum, norm_ppf, norm_sf};

use crate::decomp::{DecomposeKind, StlConfig, classical_decompose, stl_decompose};
use crate::statespace::{StateInit, StateSpaceSpec, TimeVector};
use crate::tests_ts::{KpssTrend, kpss_test};
use crate::utils::{
    HALF_LN_2PI, exact_pow2_scale, info_criteria, invert_symmetric_safe, mean_slice, serde_mat,
    validate_series, variance_slice,
};

/// Non-seasonal ARIMA order $(p, d, q)$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ArimaOrder {
    /// Autoregressive order $p$.
    pub p: usize,
    /// Non-seasonal differencing order $d$.
    pub d: usize,
    /// Moving-average order $q$.
    pub q: usize,
}

impl ArimaOrder {
    /// Construct `(p, d, q)`.
    #[must_use]
    pub const fn new(p: usize, d: usize, q: usize) -> Self {
        Self { p, d, q }
    }
}

/// Seasonal SARIMA order $(P, D, Q, s)$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SeasonalOrder {
    /// Seasonal AR order $P$.
    pub p: usize,
    /// Seasonal differencing order $D$.
    pub d: usize,
    /// Seasonal MA order $Q$.
    pub q: usize,
    /// Seasonal period $s$ (`0` or `1` disables seasonality).
    pub period: usize,
}

impl SeasonalOrder {
    /// Non-seasonal specification `(0, 0, 0, 0)`.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            p: 0,
            d: 0,
            q: 0,
            period: 0,
        }
    }

    /// Construct seasonal order `(P, D, Q, s)`.
    #[must_use]
    pub const fn new(p: usize, d: usize, q: usize, period: usize) -> Self {
        Self { p, d, q, period }
    }

    #[must_use]
    fn is_active(self) -> bool {
        self.period > 1 && (self.p > 0 || self.d > 0 || self.q > 0)
    }
}

/// Configuration for [`ArimaModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArimaConfig {
    /// Include an intercept/drift term on the differenced series.
    /// When `None`, defaults to `true` if `d + D == 0` and `false` otherwise.
    pub include_constant: Option<bool>,
    /// Enforce stationarity & invertibility via Jones–Monahan PACF transform (default `true`).
    pub enforce_stationarity: bool,
    /// Maximum L-BFGS iterations (default `250`).
    pub max_iter: usize,
    /// Compute finite-difference observed Hessian standard errors at MLE (default `true`).
    pub compute_se: bool,
}

impl Default for ArimaConfig {
    fn default() -> Self {
        Self {
            include_constant: None,
            enforce_stationarity: true,
            max_iter: 250,
            compute_se: true,
        }
    }
}

/// Multi-step forecast result with symmetric Gaussian prediction intervals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForecastResult {
    /// Point forecasts $\hat{y}_{T+1|T}, \dots, \hat{y}_{T+h|T}$.
    pub mean: Vec<f64>,
    /// Forecast standard errors $\sqrt{\operatorname{Var}(y_{T+k} - \hat{y}_{T+k|T})}$.
    pub std_errors: Vec<f64>,
    /// Lower prediction interval bounds at nominal level `1 - alpha`.
    pub lower: Vec<f64>,
    /// Upper prediction interval bounds at nominal level `1 - alpha`.
    pub upper: Vec<f64>,
    /// Significance level `alpha` (e.g., `0.05` for 95% intervals).
    pub alpha: f64,
}

/// Fitted ARIMA / SARIMAX model returned by [`ArimaModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArimaFit {
    /// Non-seasonal `(p, d, q)` order.
    pub order: ArimaOrder,
    /// Seasonal `(P, D, Q, s)` order.
    pub seasonal: SeasonalOrder,
    /// Whether an intercept/drift term was included on the differenced series.
    pub has_constant: bool,
    /// Estimated intercept/drift on the differenced series (if `has_constant`).
    pub constant: Option<f64>,
    /// Estimated exogenous regression coefficients $\hat{\beta}$ (empty if no `exog`).
    pub exog_coefs: Vec<f64>,
    /// Non-seasonal AR coefficients $\hat{\phi}_1, \dots, \hat{\phi}_p$.
    pub ar_coefs: Vec<f64>,
    /// Non-seasonal MA coefficients $\hat{\theta}_1, \dots, \hat{\theta}_q$.
    pub ma_coefs: Vec<f64>,
    /// Seasonal AR coefficients $\hat{\Phi}_1, \dots, \hat{\Phi}_P$.
    pub sar_coefs: Vec<f64>,
    /// Seasonal MA coefficients $\hat{\Theta}_1, \dots, \hat{\Theta}_Q$.
    pub sma_coefs: Vec<f64>,
    /// Estimated innovation variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Parameter names aligned with `params`, `std_errors`, `z_values`, `p_values`.
    pub param_names: Vec<String>,
    /// Flattened natural parameter vector `[const?, exog..., ar..., ma..., sar..., sma..., sigma2]`.
    pub params: Vec<f64>,
    /// Observed-Hessian MLE standard errors.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided normal p-values.
    pub p_values: Vec<f64>,
    /// Observed parameter covariance matrix.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Exact Harvey–Gardner Kalman log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Small-sample corrected AICc.
    pub aicc: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Effective number of differenced observations.
    pub n_obs: usize,
    /// One-step-ahead prediction residuals on the differenced series.
    pub residuals: Vec<f64>,
    /// Standardized Kalman innovations $v_t / \sqrt{\hat{\sigma}^2 f_t}$.
    pub standardized_residuals: Vec<f64>,
    /// Whether optimization converged cleanly.
    pub converged: bool,
    /// Terminal Harvey–Gardner predicted state $a_{T|T-1}$ for exact multi-step forecasting.
    terminal_state: Vec<f64>,
    /// Undifferenced regression-adjusted series $u_t = y_t - X_t \hat{\beta}$ retained for exact undifferencing.
    u_history: Vec<f64>,
}

// ============================================================================
// Jones (1980) / Monahan (1984) Exact PACF Stationarity & Invertibility Bijection
// ============================================================================

const PACF_MARGIN: f64 = 0.995;

/// Map unconstrained real vector `u` to strictly stationary AR coefficients $\phi_1, \dots, \phi_p$
/// via Monahan's mapping $r_k = \text{margin} \cdot u_k / \sqrt{1 + u_k^2}$ and Levinson–Durbin recursion.
pub(crate) fn unconstrained_to_ar(u: &[f64]) -> Vec<f64> {
    let p = u.len();
    if p == 0 {
        return Vec::new();
    }
    let mut a = vec![0.0_f64; p];
    let mut next = vec![0.0_f64; p];
    for k in 0..p {
        let uk = u[k];
        let rk = PACF_MARGIN * uk / (1.0 + uk * uk).sqrt();
        next[k] = rk;
        for j in 0..k {
            next[j] = a[j] - rk * a[k - 1 - j];
        }
        a[..=k].copy_from_slice(&next[..=k]);
    }
    a
}

/// Map unconstrained real vector `u` to strictly invertible MA coefficients $\theta_1, \dots, \theta_q$
/// for $1 + \theta_1 L + \dots + \theta_q L^q$.
pub(crate) fn unconstrained_to_ma(u: &[f64]) -> Vec<f64> {
    unconstrained_to_ar(u).into_iter().map(|v| -v).collect()
}

/// Inverse Jones–Monahan transform mapping stationary AR coefficients back to unconstrained space.
pub(crate) fn ar_to_unconstrained(phi: &[f64]) -> Vec<f64> {
    let p = phi.len();
    if p == 0 {
        return Vec::new();
    }
    let mut a = phi.to_vec();
    let mut prev = vec![0.0_f64; p];
    let mut r = vec![0.0_f64; p];
    for k in (0..p).rev() {
        let rk = a[k].clamp(-0.98, 0.98);
        r[k] = rk;
        let denom = (1.0 - rk * rk).max(1e-6);
        for j in 0..k {
            prev[j] = (a[j] + rk * a[k - 1 - j]) / denom;
        }
        a[..k].copy_from_slice(&prev[..k]);
    }
    r.into_iter()
        .map(|rk| {
            let s = (rk / PACF_MARGIN).clamp(-0.999, 0.999);
            s / (1.0 - s * s).sqrt()
        })
        .collect()
}

/// Inverse transform for invertible MA coefficients $\theta_1, \dots, \theta_q$.
fn ma_to_unconstrained(theta: &[f64]) -> Vec<f64> {
    let neg: Vec<f64> = theta.iter().map(|&v| -v).collect();
    ar_to_unconstrained(&neg)
}

/// Multiply two lag polynomials represented as coefficient slices `[c_0, c_1, ...]`.
fn poly_mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; a.len() + b.len() - 1];
    for (i, &ai) in a.iter().enumerate() {
        if ai != 0.0 {
            for (j, &bj) in b.iter().enumerate() {
                out[i + j] += ai * bj;
            }
        }
    }
    out
}

/// Expand multiplicative AR polynomial $(1 - \sum \phi_i L^i)(1 - \sum \Phi_j L^{j s}) = 1 - \sum \phi_{\text{tot}, k} L^k$.
fn expand_ar_poly(ar: &[f64], sar: &[f64], period: usize) -> Vec<f64> {
    let mut p_ns = Vec::with_capacity(ar.len() + 1);
    p_ns.push(1.0);
    for &c in ar {
        p_ns.push(-c);
    }
    let prod = if !sar.is_empty() && period > 1 {
        let mut p_s = vec![0.0_f64; sar.len() * period + 1];
        p_s[0] = 1.0;
        for (j, &c) in sar.iter().enumerate() {
            p_s[(j + 1) * period] = -c;
        }
        poly_mul(&p_ns, &p_s)
    } else {
        p_ns
    };
    prod.into_iter().skip(1).map(|c| -c).collect()
}

/// Expand multiplicative MA polynomial $(1 + \sum \theta_i L^i)(1 + \sum \Theta_j L^{j s}) = 1 + \sum \theta_{\text{tot}, k} L^k$.
fn expand_ma_poly(ma: &[f64], sma: &[f64], period: usize) -> Vec<f64> {
    let mut q_ns = Vec::with_capacity(ma.len() + 1);
    q_ns.push(1.0);
    q_ns.extend_from_slice(ma);
    let prod = if !sma.is_empty() && period > 1 {
        let mut q_s = vec![0.0_f64; sma.len() * period + 1];
        q_s[0] = 1.0;
        for (j, &c) in sma.iter().enumerate() {
            q_s[(j + 1) * period] = c;
        }
        poly_mul(&q_ns, &q_s)
    } else {
        q_ns
    };
    prod.into_iter().skip(1).collect()
}

/// Apply $\Delta^d \Delta_s^D$ differencing to a 1D series.
fn difference_series(y: &[f64], d: usize, sd: usize, period: usize) -> Vec<f64> {
    let mut cur = y.to_vec();
    for _ in 0..sd {
        if period > 1 && cur.len() > period {
            cur = (period..cur.len())
                .map(|t| cur[t] - cur[t - period])
                .collect();
        }
    }
    for _ in 0..d {
        if cur.len() > 1 {
            cur = cur.windows(2).map(|w| w[1] - w[0]).collect();
        }
    }
    cur
}

/// Undifference forecast sequence `w_fc` of $\Delta^d \Delta_s^D u_{T+1..T+h}$ using
/// original series history `u_hist`.
fn undifference_forecast(
    u_hist: &[f64],
    w_fc: &[f64],
    d: usize,
    sd: usize,
    period: usize,
) -> Vec<f64> {
    // Build intermediate differenced history levels in forward order:
    // level 0 = u_hist, after `sd` seasonal diffs, then `d` regular diffs.
    let mut stages: Vec<Vec<f64>> = Vec::with_capacity(sd + d + 1);
    stages.push(u_hist.to_vec());
    for _ in 0..sd {
        let prev = &stages[stages.len() - 1];
        let next: Vec<f64> = (period..prev.len())
            .map(|t| prev[t] - prev[t - period])
            .collect();
        stages.push(next);
    }
    for _ in 0..d {
        let prev = &stages[stages.len() - 1];
        let next: Vec<f64> = prev.windows(2).map(|w| w[1] - w[0]).collect();
        stages.push(next);
    }

    // Invert regular differences first (LIFO), then seasonal differences.
    let mut cur_fc = w_fc.to_vec();
    for step in (0..d).rev() {
        let hist = &stages[sd + step];
        let mut last = hist[hist.len() - 1];
        let mut integrated = Vec::with_capacity(cur_fc.len());
        for &dw in &cur_fc {
            last += dw;
            integrated.push(last);
        }
        cur_fc = integrated;
    }
    for step in (0..sd).rev() {
        let hist = &stages[step];
        let mut buf = hist[hist.len().saturating_sub(period)..].to_vec();
        let mut integrated = Vec::with_capacity(cur_fc.len());
        for &dw in &cur_fc {
            let base = buf[buf.len() - period];
            let val = base + dw;
            buf.push(val);
            integrated.push(val);
        }
        cur_fc = integrated;
    }
    cur_fc
}

/// Output of the specialized $O(r^2)$ Harvey–Gardner scalar ARMA Kalman filter.
struct ArmaKalmanEval {
    log_lik: f64,
    sigma2: f64,
    residuals: Vec<f64>,
    std_residuals: Vec<f64>,
    terminal_state: Vec<f64>,
}

/// Evaluate exact Harvey–Gardner concentrated (or fixed-`sigma2`) Kalman log-likelihood
/// for a zero-mean stationary ARMA process `z` with expanded AR `phi` and MA `theta`.
fn arma_kalman_eval(
    z: &[f64],
    phi: &[f64],
    theta: &[f64],
    fixed_sigma2: Option<f64>,
) -> SoResult<ArmaKalmanEval> {
    let n = z.len();
    let nf = n as f64;
    let r = phi.len().max(theta.len() + 1);

    // Pure white noise case (p* = 0, q* = 0).
    if phi.is_empty() && theta.is_empty() {
        let mut sse = NeumaierSum::new();
        for &zi in z {
            sse.add(zi * zi);
        }
        let s2 = fixed_sigma2.unwrap_or_else(|| (sse.sum() / nf).max(1e-12));
        if s2 <= 0.0 || !s2.is_finite() {
            return Err(SoError::NumericalInstability(
                "non-positive innovation variance in ARMA".to_owned(),
            ));
        }
        let ll = -nf * HALF_LN_2PI - 0.5 * nf * s2.ln() - 0.5 * sse.sum() / s2;
        let inv_s = 1.0 / s2.sqrt();
        let std_res = z.iter().map(|&v| v * inv_s).collect();
        return Ok(ArmaKalmanEval {
            log_lik: ll,
            sigma2: s2,
            residuals: z.to_vec(),
            std_residuals: std_res,
            terminal_state: Vec::new(),
        });
    }

    // Build Harvey-Gardner T (r x r) and R (r x 1) for Lyapunov stationary P_0.
    let mut phi_pad = vec![0.0_f64; r];
    for (i, &c) in phi.iter().enumerate() {
        phi_pad[i] = c;
    }
    let mut r_vec = vec![0.0_f64; r];
    r_vec[0] = 1.0;
    for (i, &c) in theta.iter().enumerate() {
        r_vec[i + 1] = c;
    }

    let mut t_mat = Mat::<f64>::zeros(r, r);
    for (i, &c) in phi_pad.iter().enumerate() {
        t_mat[(i, 0)] = c;
    }
    for i in 0..(r - 1) {
        t_mat[(i, i + 1)] = 1.0;
    }
    let r_col = col_ref_from_slice(&r_vec);
    let rqr = outer_product(r_col, r_col)?;

    let p0 = match solve_discrete_lyapunov(t_mat.as_ref(), rqr.as_ref()) {
        Ok(m) => m,
        Err(_) => {
            // Near-unit-root fallback so optimizer can smoothly move back inside stationary region.
            let mut fallback = Mat::<f64>::zeros(r, r);
            for i in 0..r {
                fallback[(i, i)] = 10.0;
            }
            fallback
        }
    };

    // Flatten symmetric r x r covariance P into a contiguous row-major Vec for O(r^2) zero-alloc updates.
    let mut p_cur = vec![0.0_f64; r * r];
    for i in 0..r {
        for j in 0..r {
            p_cur[i * r + j] = p0[(i, j)];
        }
    }
    let mut p_next = vec![0.0_f64; r * r];
    let mut a = vec![0.0_f64; r];
    let mut a_next = vec![0.0_f64; r];
    let mut k_gain = vec![0.0_f64; r];

    let mut residuals = Vec::with_capacity(n);
    let mut f_vals = Vec::with_capacity(n);
    let mut sum_log_f = NeumaierSum::new();
    let mut sum_v2_over_f = NeumaierSum::new();

    for &zt in z {
        let v = zt - a[0];
        let f = p_cur[0];
        if !f.is_finite() || f <= 1e-14 {
            return Err(SoError::NumericalInstability(
                "non-positive innovation variance f_t in ARMA Kalman filter".to_owned(),
            ));
        }
        residuals.push(v);
        f_vals.push(f);
        sum_log_f.add(f.ln());
        sum_v2_over_f.add(v * v / f);

        // m_i = (T P)_{i, 0} = phi_pad[i] * P_{0,0} + P_{i+1, 0}
        for i in 0..r {
            let p_next_row0 = if i + 1 < r { p_cur[(i + 1) * r] } else { 0.0 };
            k_gain[i] = (phi_pad[i] * f + p_next_row0) / f;
        }

        // a_next[i] = phi_pad[i] * a[0] + a[i+1] + k_gain[i] * v
        let a0 = a[0];
        for i in 0..r {
            let a_shift = if i + 1 < r { a[i + 1] } else { 0.0 };
            a_next[i] = phi_pad[i] * a0 + a_shift + k_gain[i] * v;
        }
        a.copy_from_slice(&a_next);

        // P_next = T P T^T - f k k^T + R R^T (exploiting T sparsity in O(r^2))
        for i in 0..r {
            let pi = phi_pad[i];
            let ri = r_vec[i];
            let ki = k_gain[i];
            let p_i1_0 = if i + 1 < r { p_cur[(i + 1) * r] } else { 0.0 };
            for j in i..r {
                let pj = phi_pad[j];
                let p_0_j1 = if j + 1 < r { p_cur[j + 1] } else { 0.0 };
                let p_i1_j1 = if i + 1 < r && j + 1 < r {
                    p_cur[(i + 1) * r + (j + 1)]
                } else {
                    0.0
                };
                let tpt = pi * pj * f + pi * p_0_j1 + pj * p_i1_0 + p_i1_j1;
                let val = tpt - f * ki * k_gain[j] + ri * r_vec[j];
                p_next[i * r + j] = val;
                p_next[j * r + i] = val;
            }
        }
        p_cur.copy_from_slice(&p_next);
    }

    let quad = sum_v2_over_f.sum();
    let s2 = fixed_sigma2.unwrap_or_else(|| (quad / nf).max(1e-12));
    if !s2.is_finite() || s2 <= 0.0 {
        return Err(SoError::NumericalInstability(
            "non-finite ARMA innovation variance".to_owned(),
        ));
    }
    let ll = -nf * HALF_LN_2PI - 0.5 * nf * s2.ln() - 0.5 * sum_log_f.sum() - 0.5 * quad / s2;
    let std_residuals: Vec<f64> = residuals
        .iter()
        .zip(f_vals.iter())
        .map(|(&v, &ft)| v / (s2 * ft).sqrt())
        .collect();

    Ok(ArmaKalmanEval {
        log_lik: ll,
        sigma2: s2,
        residuals,
        std_residuals,
        terminal_state: a,
    })
}

/// Fitted two-stage Hannan–Rissanen (1982) $\text{ARMA}(p, q)$ model returned by
/// [`hannan_rissanen_arma`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HannanRissanenFit {
    /// Autoregressive coefficients $\hat{\phi}_1, \dots, \hat{\phi}_p$.
    pub ar: Vec<f64>,
    /// Moving-average coefficients $\hat{\theta}_1, \dots, \hat{\theta}_q$.
    pub ma: Vec<f64>,
    /// Implied intercept $\hat{c} = \bar{y}\bigl(1 - \sum_{i=1}^p \hat{\phi}_i\bigr)$.
    pub intercept: f64,
    /// Innovation variance $\hat{\sigma}^2 = \frac{1}{n - \max(p, q)}\sum_{t=\max(p, q)}^{n-1} \hat{\varepsilon}_t^2$.
    pub sigma2: f64,
    /// Centered causal ARMA recursion innovations $\hat{\varepsilon}_0, \dots, \hat{\varepsilon}_{n-1}$.
    pub residuals: Vec<f64>,
}

/// Internal Schur–Cohn / step-down Levinson–Durbin check with explicit root-margin `margin`.
fn is_ar_stationary_with_margin(phi: &[f64], margin: f64) -> bool {
    if phi.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let mut deg = phi.len();
    while deg > 0 && phi[deg - 1] == 0.0 {
        deg -= 1;
    }
    if deg == 0 {
        return true;
    }

    // Explicit real unit-root guards at z = +1 and z = -1 for Phi(z) = 1 - sum_{k=1}^deg phi_k z^k.
    let mut sum_pos = 0.0_f64;
    let mut sum_neg = 0.0_f64;
    for (j, &c) in phi.iter().enumerate().take(deg) {
        sum_pos += c;
        if j % 2 == 0 {
            sum_neg -= c;
        } else {
            sum_neg += c;
        }
    }
    if 1.0 - sum_pos <= margin || 1.0 - sum_neg <= margin {
        return false;
    }

    // Stack fast path for deg <= 32 (zero heap allocation); heap fallback for higher orders.
    let step_down = |a: &mut [f64], prev: &mut [f64]| -> bool {
        let limit = 1.0 - margin;
        for k in (0..deg).rev() {
            let rk = a[k];
            if !rk.is_finite() || rk.abs() >= limit {
                return false;
            }
            let denom = 1.0 - rk * rk;
            if denom <= 0.0 || !denom.is_finite() {
                return false;
            }
            for j in 0..k {
                prev[j] = (a[j] + rk * a[k - 1 - j]) / denom;
            }
            a[..k].copy_from_slice(&prev[..k]);
        }
        true
    };

    if deg <= 32 {
        let mut a = [0.0_f64; 32];
        let mut prev = [0.0_f64; 32];
        a[..deg].copy_from_slice(&phi[..deg]);
        step_down(&mut a[..deg], &mut prev[..deg])
    } else {
        let mut a = phi[..deg].to_vec();
        let mut prev = vec![0.0_f64; deg];
        step_down(&mut a, &mut prev)
    }
}

/// Schur–Cohn / step-down Levinson–Durbin stationarity criterion for an AR($p$) lag polynomial
/// $\Phi(z) = 1 - \sum_{k=1}^{p} \phi_k z^k$.
///
/// Returns `true` if and only if all entries of `phi` are finite and every root of $\Phi(z) = 0$
/// lies strictly outside the closed unit disk $|z| > 1$ (including explicit boundary guards at
/// $z = \pm 1$ and trailing-zero degree trimming).
///
/// To check invertibility of a moving-average polynomial $\Theta(z) = 1 + \sum_{k=1}^q \theta_k z^k$,
/// pass negated coefficients `[-theta_1, ..., -theta_q]`.
#[must_use]
pub fn is_ar_stationary(phi: &[f64]) -> bool {
    let mut deg = phi.len();
    while deg > 0 && phi[deg - 1] == 0.0 {
        deg -= 1;
    }
    let margin = (deg as f64) * f64::EPSILON;
    is_ar_stationary_with_margin(phi, margin)
}

/// Radially contract AR coefficients `phi_k -> r^k * phi_k` via bisection until all reflection
/// coefficients satisfy strict Schur–Cohn margin `1e-6`.
fn damp_ar_to_stationary(phi: &mut [f64]) {
    const TARGET_MARGIN: f64 = 1e-6;
    if phi.is_empty() || is_ar_stationary_with_margin(phi, TARGET_MARGIN) {
        return;
    }
    let orig = phi.to_vec();
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        let mut r_pow = mid;
        for (dst, &src) in phi.iter_mut().zip(orig.iter()) {
            *dst = src * r_pow;
            r_pow *= mid;
        }
        if is_ar_stationary_with_margin(phi, TARGET_MARGIN) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut r_pow = lo;
    for (dst, &src) in phi.iter_mut().zip(orig.iter()) {
        *dst = src * r_pow;
        r_pow *= lo;
    }
}

/// Radially contract MA coefficients `theta_k -> r^k * theta_k` so `1 + sum theta_k z^k`
/// is strictly invertible.
fn damp_ma_to_invertible(theta: &mut [f64]) {
    if theta.is_empty() {
        return;
    }
    let mut neg: Vec<f64> = theta.iter().map(|&v| -v).collect();
    damp_ar_to_stationary(&mut neg);
    for (dst, &src) in theta.iter_mut().zip(neg.iter()) {
        *dst = -src;
    }
}

/// Fast sequential QR least-squares solve for centered Hannan–Rissanen stages (zero `OlsModel`
/// diagnostic overhead).
fn qr_ls_seq(x: MatRef<'_, f64>, y: &[f64]) -> SoResult<Vec<f64>> {
    let qr = ColPivQrSolver::factor_with_par(x, None, Par::Seq)?;
    let sol = qr.solve_ls(ColRef::from_slice(y))?;
    Ok((0..x.ncols()).map(|j| sol[j]).collect())
}

/// Minimum sample size required by two-stage Hannan–Rissanen ARMA(`p`, `q`):
/// - `p == 0 && q == 0`: `2`
/// - `q == 0` (pure AR): `p + 2`
/// - `q > 0`: `3 * (p + q + 4)`, guaranteeing $m \ge p + q + 4 > p + q$ and $n_2 \ge p + q + 8$.
#[inline]
const fn hannan_rissanen_min_obs(p: usize, q: usize) -> usize {
    if p == 0 && q == 0 {
        2
    } else if q == 0 {
        p + 2
    } else {
        3 * (p + q + 4)
    }
}

/// Shared centered two-stage Hannan–Rissanen core for both public [`hannan_rissanen_arma`] and
/// internal [`ArimaModel::fit`] warm-start initialization.
fn hannan_rissanen_centered(
    z: &[f64],
    p: usize,
    q: usize,
    enforce_stability: bool,
) -> SoResult<(Vec<f64>, Vec<f64>)> {
    let n = z.len();
    if p == 0 && q == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let required = hannan_rissanen_min_obs(p, q);
    if n < required {
        return Err(SoError::InsufficientObservations {
            context: if q == 0 {
                "hannan_rissanen_arma (pure AR)".to_owned()
            } else {
                "hannan_rissanen_arma (two-stage ARMA)".to_owned()
            },
            required,
            actual: n,
        });
    }

    if q == 0 {
        let n_ar = n - p;
        let x_ar = Mat::from_fn(n_ar, p, |row, col| z[p + row - 1 - col]);
        let mut ar = qr_ls_seq(x_ar.as_ref(), &z[p..])?;
        if enforce_stability {
            damp_ar_to_stationary(&mut ar);
        }
        return Ok((ar, Vec::new()));
    }

    // Since n >= 3 * (p + q + 4), n / 3 >= p + q + 4 > p + q and n2 = n - m - max(p, q) >= p + q + 8.
    let m = (p + q + 4)
        .max((n as f64).ln().ceil() as usize + p + q)
        .min(n / 3);
    let start = p.max(q);

    // Stage 1: Long AR(m) regression via sequential pivoted QR to estimate proxy innovations e_hat.
    let n_m = n - m;
    let y_m = &z[m..];
    let x_m = Mat::from_fn(n_m, m, |row, col| z[m + row - 1 - col]);
    let ar_long = qr_ls_seq(x_m.as_ref(), y_m)?;
    let pred_long = mat_vec_mul(x_m.as_ref(), &ar_long)?;
    let e_hat: Vec<f64> = y_m
        .iter()
        .zip(pred_long.iter())
        .map(|(&y, &p)| y - p)
        .collect();

    // Stage 2: Sequential pivoted QR of z_t on lagged (z_{t-1..t-p}, e_hat_{t-1..t-q}).
    let n2 = n_m - start;
    let y2 = &y_m[start..];
    let x2 = Mat::from_fn(n2, p + q, |row, col| {
        let idx = start + row;
        if col < p {
            y_m[idx - 1 - col]
        } else {
            e_hat[idx - 1 - (col - p)]
        }
    });
    let coef2 = qr_ls_seq(x2.as_ref(), y2)?;
    let mut ar = coef2[..p].to_vec();
    let mut ma = coef2[p..(p + q)].to_vec();
    if enforce_stability {
        damp_ar_to_stationary(&mut ar);
        damp_ma_to_invertible(&mut ma);
    }
    Ok((ar, ma))
}

/// Fast two-stage Hannan–Rissanen (1982) $\text{ARMA}(p, q)$ estimator using sequential pivoted
/// QR without nonlinear Kalman MLE overhead.
///
/// 1. Validates monotone minimum sample length (`2` for `(0, 0)`, `p + 2` for `q == 0`,
///    `3 * (p + q + 4)` for `q > 0`), centers `y` via two-part compensated centering
///    (`accurate_mean_and_residuals`), and equilibrates $z$ by an exact power of two so AR/MA
///    estimates are shift- and scale-invariant across $[10^{-100}, 10^{+100}]$ and large offsets.
/// 2. Fits a Stage-1 long $\text{AR}(m)$ regression ($m = \min(\max(p + q + 4, \lceil\ln n\rceil + p + q), \lfloor n / 3\rfloor)$)
///    to construct proxy innovations $\hat{e}_t$, then fits Stage-2 least squares of $z_t$ on
///    $(z_{t-1}, \dots, z_{t-p}, \hat{e}_{t-1}, \dots, \hat{e}_{t-q})$ (or direct $p$-lag OLS when
///    $q = 0$).
/// 3. When `enforce_stability == true`, radially contracts non-stationary AR or non-invertible MA
///    polynomials via Schur–Cohn bisection to guarantee strict stationarity and invertibility.
/// 4. Evaluates causal ARMA residuals $\hat{\varepsilon}_t$, implied intercept
///    $\bar{y}(1 - \sum_i \hat{\phi}_i)$, and $\hat{\sigma}^2$ over $t \ge \max(p, q)$.
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if `y` contains non-finite values,
/// [`SoError::InsufficientObservations`] if `y` is too short for the requested `(p, q)` order,
/// or [`SoError::NumericalInstability`] if an undamped non-invertible MA recursion diverges or
/// `sigma2` / `intercept` / `residuals` overflow `f64`.
pub fn hannan_rissanen_arma(
    y: &[f64],
    p: usize,
    q: usize,
    enforce_stability: bool,
) -> SoResult<HannanRissanenFit> {
    validate_series("hannan_rissanen_arma", y, 2)?;
    let n = y.len();
    let required = hannan_rissanen_min_obs(p, q);
    if n < required {
        return Err(SoError::InsufficientObservations {
            context: if q == 0 {
                "hannan_rissanen_arma (pure AR)".to_owned()
            } else {
                "hannan_rissanen_arma (two-stage ARMA)".to_owned()
            },
            required,
            actual: n,
        });
    }

    let mut min_y = y[0];
    let mut max_y = y[0];
    for &v in &y[1..] {
        if v < min_y {
            min_y = v;
        }
        if v > max_y {
            max_y = v;
        }
    }
    if min_y == max_y {
        return Ok(HannanRissanenFit {
            ar: vec![0.0_f64; p],
            ma: vec![0.0_f64; q],
            intercept: min_y,
            sigma2: 0.0,
            residuals: vec![0.0_f64; n],
        });
    }

    let parts = accurate_mean_and_residuals(y)?;
    let max_abs_z = inf_norm(&parts.residuals);
    if max_abs_z == 0.0 {
        return Ok(HannanRissanenFit {
            ar: vec![0.0_f64; p],
            ma: vec![0.0_f64; q],
            intercept: parts.mean,
            sigma2: 0.0,
            residuals: vec![0.0_f64; n],
        });
    }
    let scale = exact_pow2_scale(max_abs_z);

    if p == 0 && q == 0 {
        let mut sse_scaled = NeumaierSum::new();
        for &r in &parts.residuals {
            let rs = r / scale;
            sse_scaled.add(rs * rs);
        }
        let sigma2 = ((sse_scaled.sum() / (n as f64)) * scale) * scale;
        if !sigma2.is_finite() || !parts.mean.is_finite() {
            return Err(SoError::NumericalInstability(
                "hannan_rissanen_arma: variance or intercept overflowed f64 range".to_owned(),
            ));
        }
        return Ok(HannanRissanenFit {
            ar: Vec::new(),
            ma: Vec::new(),
            intercept: parts.mean,
            sigma2,
            residuals: parts.residuals,
        });
    }

    let z_scaled: Vec<f64> = parts.residuals.iter().map(|&v| v / scale).collect();
    let (ar, ma) = hannan_rissanen_centered(&z_scaled, p, q, enforce_stability)?;

    let mut eps_scaled = vec![0.0_f64; n];
    let mut residuals = vec![0.0_f64; n];
    for t in 0..n {
        let mut pred = 0.0_f64;
        let p_lim = p.min(t);
        for i in 0..p_lim {
            pred += ar[i] * z_scaled[t - 1 - i];
        }
        let q_lim = q.min(t);
        for j in 0..q_lim {
            pred += ma[j] * eps_scaled[t - 1 - j];
        }
        let eps_s = z_scaled[t] - pred;
        let eps = eps_s * scale;
        if !eps_s.is_finite() || !eps.is_finite() {
            return Err(SoError::NumericalInstability(
                "hannan_rissanen_arma: MA residual recursion diverged or overflowed (try enforce_stability = true)"
                    .to_owned(),
            ));
        }
        eps_scaled[t] = eps_s;
        residuals[t] = eps;
    }

    let one_minus_ar = 1.0 - ar.iter().sum::<f64>();
    let intercept = parts.mean * one_minus_ar + parts.mean_lo * one_minus_ar;
    let start_var = p.max(q);
    let mut sse_scaled = NeumaierSum::new();
    for &e in &eps_scaled[start_var..] {
        sse_scaled.add(e * e);
    }
    let sigma2 = ((sse_scaled.sum() / ((n - start_var) as f64)) * scale) * scale;
    if !sigma2.is_finite() || !intercept.is_finite() {
        return Err(SoError::NumericalInstability(
            "hannan_rissanen_arma: variance or intercept overflowed f64 range".to_owned(),
        ));
    }

    Ok(HannanRissanenFit {
        ar,
        ma,
        intercept,
        sigma2,
        residuals,
    })
}

/// Hannan–Rissanen warm start for non-seasonal AR($p$) and MA($q$), sharing
/// [`hannan_rissanen_centered`] with [`hannan_rissanen_arma`].
fn hannan_rissanen_init(z: &[f64], p: usize, q: usize) -> (Vec<f64>, Vec<f64>) {
    hannan_rissanen_centered(z, p, q, true).unwrap_or_else(|_| (vec![0.0; p], vec![0.0; q]))
}

/// ARIMA / SARIMAX estimator using exact Harvey–Gardner Kalman MLE and Jones–Monahan
/// stationarity/invertibility parameterization.
#[derive(Debug, Clone, Copy, Default)]
pub struct ArimaModel;

impl ArimaModel {
    /// Fit an `ARIMA(p, d, q)` or `SARIMAX(p, d, q)(P, D, Q, s)` model with optional
    /// exogenous regressor matrix `exog` (`T x k`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, non-finite inputs, or insufficient observations.
    pub fn fit(
        y: &[f64],
        order: ArimaOrder,
        seasonal: SeasonalOrder,
        exog: Option<MatRef<'_, f64>>,
        config: &ArimaConfig,
    ) -> SoResult<ArimaFit> {
        validate_series("ArimaModel::fit y", y, 4)?;
        let n_orig = y.len();
        let k_exog = if let Some(x) = exog {
            validate_finite_mat("ArimaModel::fit exog", x)?;
            if x.nrows() != n_orig {
                return Err(SoError::DimensionMismatch {
                    context: "ArimaModel::fit exog rows".to_owned(),
                    expected: n_orig,
                    actual: x.nrows(),
                });
            }
            x.ncols()
        } else {
            0
        };

        let s_active = seasonal.is_active();
        let sp = if s_active { seasonal.p } else { 0 };
        let sd = if s_active { seasonal.d } else { 0 };
        let sq = if s_active { seasonal.q } else { 0 };
        let s_per = if s_active { seasonal.period } else { 0 };

        let diff_loss = order.d + sd * s_per;
        if n_orig <= diff_loss + order.p + order.q + sp + sq + k_exog + 3 {
            return Err(SoError::InsufficientObservations {
                context: "ArimaModel::fit after differencing".to_owned(),
                required: diff_loss + order.p + order.q + sp + sq + k_exog + 4,
                actual: n_orig,
            });
        }

        let w_raw = difference_series(y, order.d, sd, s_per);
        let n_obs = w_raw.len();

        let raw_sd_w = variance_slice(&w_raw, 1).sqrt();
        let raw_max_w = inf_norm(&w_raw);
        let scale_w = if raw_sd_w.is_finite() && raw_sd_w > 0.0 {
            exact_pow2_scale(raw_sd_w)
        } else if raw_max_w.is_finite() && raw_max_w > 0.0 {
            exact_pow2_scale(raw_max_w)
        } else {
            1.0
        };
        let inv_scale_w = 1.0 / scale_w;
        let w: Vec<f64> = w_raw.iter().map(|&v| v * inv_scale_w).collect();

        let mut exog_scales = vec![1.0_f64; k_exog];
        let exog_diff: Option<Mat<f64>> = exog.map(|x| {
            let mut cols = Vec::with_capacity(k_exog);
            let inv_sqrt_n = 1.0 / (n_obs as f64).sqrt();
            for (j, s_slot) in exog_scales.iter_mut().enumerate() {
                let col_vec: Vec<f64> = (0..n_orig).map(|i| x[(i, j)]).collect();
                let diff_col = difference_series(&col_vec, order.d, sd, s_per);
                let rms = l2_norm(&diff_col) * inv_sqrt_n;
                *s_slot = exact_pow2_scale(rms);
                cols.push(diff_col);
            }
            Mat::from_fn(n_obs, k_exog, |row, col| cols[col][row] / exog_scales[col])
        });

        let has_constant = config.include_constant.unwrap_or(order.d + sd == 0);
        let n_const = usize::from(has_constant);

        // Initial regression estimates for constant & exog.
        let (const_init, exog_init, z_init) = if n_const + k_exog > 0 {
            let reg_x = Mat::from_fn(n_obs, n_const + k_exog, |row, col| {
                if has_constant && col == 0 {
                    1.0
                } else {
                    let e_col = col - n_const;
                    exog_diff.as_ref().map_or(0.0, |m| m[(row, e_col)])
                }
            });
            match OlsModel::fit(reg_x.as_ref(), &w, None) {
                Ok(fit) => {
                    let c0 = if has_constant {
                        Some(fit.coefficients[0])
                    } else {
                        None
                    };
                    let b0 = fit.coefficients[n_const..].to_vec();
                    (c0, b0, fit.residuals)
                }
                Err(_) => {
                    let c0 = if has_constant {
                        Some(mean_slice(&w))
                    } else {
                        None
                    };
                    let z0: Vec<f64> = w.iter().map(|&v| v - c0.unwrap_or(0.0)).collect();
                    (c0, vec![0.0; k_exog], z0)
                }
            }
        } else {
            (None, Vec::new(), w.clone())
        };

        let (ar_raw, ma_raw) = hannan_rissanen_init(&z_init, order.p, order.q);
        let sar_raw = vec![0.0; sp];
        let sma_raw = vec![0.0; sq];

        // Pack unconstrained optimization vector: [const?, exog..., u_ar..., u_ma..., u_sar..., u_sma...]
        let mut x0 = Vec::with_capacity(n_const + k_exog + order.p + order.q + sp + sq);
        if let Some(c0) = const_init {
            x0.push(c0);
        }
        x0.extend_from_slice(&exog_init);
        if config.enforce_stationarity {
            x0.extend(ar_to_unconstrained(&ar_raw));
            x0.extend(ma_to_unconstrained(&ma_raw));
            x0.extend(ar_to_unconstrained(&sar_raw));
            x0.extend(ma_to_unconstrained(&sma_raw));
        } else {
            x0.extend_from_slice(&ar_raw);
            x0.extend_from_slice(&ma_raw);
            x0.extend_from_slice(&sar_raw);
            x0.extend_from_slice(&sma_raw);
        }

        let unpack_params = |vec: &[f64], transformed: bool| {
            let mut pos = 0usize;
            let c_val = if has_constant {
                let v = vec[pos];
                pos += 1;
                Some(v)
            } else {
                None
            };
            let b_val = vec[pos..(pos + k_exog)].to_vec();
            pos += k_exog;
            let ar_s = &vec[pos..(pos + order.p)];
            pos += order.p;
            let ma_s = &vec[pos..(pos + order.q)];
            pos += order.q;
            let sar_s = &vec[pos..(pos + sp)];
            pos += sp;
            let sma_s = &vec[pos..(pos + sq)];

            let (ar, ma, sar, sma) = if transformed {
                (
                    unconstrained_to_ar(ar_s),
                    unconstrained_to_ma(ma_s),
                    unconstrained_to_ar(sar_s),
                    unconstrained_to_ma(sma_s),
                )
            } else {
                (ar_s.to_vec(), ma_s.to_vec(), sar_s.to_vec(), sma_s.to_vec())
            };
            (c_val, b_val, ar, ma, sar, sma)
        };

        let compute_z = |c_val: Option<f64>, b_val: &[f64]| -> SoResult<Vec<f64>> {
            let c0 = c_val.unwrap_or(0.0);
            if let Some(ref xm) = exog_diff
                && !b_val.is_empty()
            {
                let mut z = mat_vec_mul(xm.as_ref(), b_val)?;
                for (slot, &wt) in z.iter_mut().zip(w.iter()) {
                    *slot = wt - (c0 + *slot);
                }
                Ok(z)
            } else {
                Ok(w.iter().map(|&wt| wt - c0).collect())
            }
        };

        let (x_opt, converged) = if x0.is_empty() {
            (Vec::new(), true)
        } else {
            struct ArimaObj<'a> {
                w: &'a [f64],
                exog_diff: Option<MatRef<'a, f64>>,
                has_constant: bool,
                k_exog: usize,
                p: usize,
                q: usize,
                sp: usize,
                sq: usize,
                s_per: usize,
                enforce: bool,
            }

            impl ScalarObjective for ArimaObj<'_> {
                fn value(&self, x: &[f64]) -> SoResult<f64> {
                    let mut pos = 0usize;
                    let c0 = if self.has_constant {
                        let v = x[pos];
                        pos += 1;
                        v
                    } else {
                        0.0
                    };
                    let b = &x[pos..(pos + self.k_exog)];
                    pos += self.k_exog;
                    let ar_s = &x[pos..(pos + self.p)];
                    pos += self.p;
                    let ma_s = &x[pos..(pos + self.q)];
                    pos += self.q;
                    let sar_s = &x[pos..(pos + self.sp)];
                    pos += self.sp;
                    let sma_s = &x[pos..(pos + self.sq)];

                    let (ar, ma, sar, sma) = if self.enforce {
                        (
                            unconstrained_to_ar(ar_s),
                            unconstrained_to_ma(ma_s),
                            unconstrained_to_ar(sar_s),
                            unconstrained_to_ma(sma_s),
                        )
                    } else {
                        (ar_s.to_vec(), ma_s.to_vec(), sar_s.to_vec(), sma_s.to_vec())
                    };

                    let phi_tot = expand_ar_poly(&ar, &sar, self.s_per);
                    let theta_tot = expand_ma_poly(&ma, &sma, self.s_per);

                    let z = if let Some(xm) = self.exog_diff
                        && !b.is_empty()
                    {
                        let mut xb = mat_vec_mul(xm, b)?;
                        for (slot, &wt) in xb.iter_mut().zip(self.w.iter()) {
                            *slot = wt - (c0 + *slot);
                        }
                        xb
                    } else {
                        self.w.iter().map(|&wt| wt - c0).collect()
                    };

                    match arma_kalman_eval(&z, &phi_tot, &theta_tot, None) {
                        Ok(ev) if ev.log_lik.is_finite() => Ok(-ev.log_lik),
                        _ => Ok(1e30),
                    }
                }
            }

            let obj = ArimaObj {
                w: &w,
                exog_diff: exog_diff.as_ref().map(Mat::as_ref),
                has_constant,
                k_exog,
                p: order.p,
                q: order.q,
                sp,
                sq,
                s_per,
                enforce: config.enforce_stationarity,
            };
            let fd = FiniteDiffObjective::new(&obj);
            let lbfgs_cfg = LbfgsConfig {
                optim: OptimConfig {
                    max_iter: config.max_iter.max(20),
                    grad_tol: 1e-6,
                    f_tol: 1e-11,
                    x_tol: 1e-11,
                },
                ..LbfgsConfig::default()
            };

            let res_lbfgs = minimize_lbfgs(&fd, &x0, &lbfgs_cfg);
            match res_lbfgs {
                Ok(res) if res.converged => (res.x, true),
                Ok(res) => {
                    // Polish with Nelder-Mead if L-BFGS hit line-search stall near boundary.
                    let nm_cfg = NelderMeadConfig {
                        max_iter: Some(300 * x0.len().max(1)),
                        f_tol: 1e-9,
                        x_tol: 1e-8,
                        initial_step: 0.03,
                        adaptive: true,
                    };
                    if let Ok(nm) = nelder_mead(&obj, &res.x, &nm_cfg)
                        && nm.value < res.value
                    {
                        (nm.x, nm.converged)
                    } else {
                        (res.x, res.converged)
                    }
                }
                Err(_) => {
                    let nm_cfg = NelderMeadConfig::default();
                    let nm = nelder_mead(&obj, &x0, &nm_cfg)?;
                    (nm.x, nm.converged)
                }
            }
        };

        let (constant, exog_coefs, ar_coefs, ma_coefs, sar_coefs, sma_coefs) =
            unpack_params(&x_opt, config.enforce_stationarity);
        let phi_tot = expand_ar_poly(&ar_coefs, &sar_coefs, s_per);
        let theta_tot = expand_ma_poly(&ma_coefs, &sma_coefs, s_per);
        let z_hat = compute_z(constant, &exog_coefs)?;
        let eval = arma_kalman_eval(&z_hat, &phi_tot, &theta_tot, None)?;

        // Assemble scaled parameter vector, names, and exact unscaling multipliers.
        let mut param_names = Vec::new();
        let mut params_scaled = Vec::new();
        let mut param_scales = Vec::new();
        if let Some(c_val) = constant {
            param_names.push("const".to_owned());
            params_scaled.push(c_val);
            param_scales.push(scale_w);
        }
        for (j, &b) in exog_coefs.iter().enumerate() {
            param_names.push(format!("x{}", j + 1));
            params_scaled.push(b);
            param_scales.push(scale_w / exog_scales[j]);
        }
        for (i, &v) in ar_coefs.iter().enumerate() {
            param_names.push(format!("ar.L{}", i + 1));
            params_scaled.push(v);
            param_scales.push(1.0);
        }
        for (i, &v) in ma_coefs.iter().enumerate() {
            param_names.push(format!("ma.L{}", i + 1));
            params_scaled.push(v);
            param_scales.push(1.0);
        }
        for (i, &v) in sar_coefs.iter().enumerate() {
            param_names.push(format!("ar.S.L{}", (i + 1) * s_per));
            params_scaled.push(v);
            param_scales.push(1.0);
        }
        for (i, &v) in sma_coefs.iter().enumerate() {
            param_names.push(format!("ma.S.L{}", (i + 1) * s_per));
            params_scaled.push(v);
            param_scales.push(1.0);
        }
        param_names.push("sigma2".to_owned());
        params_scaled.push(eval.sigma2);
        param_scales.push(scale_w * scale_w);

        let n_params = params_scaled.len();
        let vcov_scaled = if config.compute_se {
            struct FullNll<'a> {
                w: &'a [f64],
                exog_diff: Option<MatRef<'a, f64>>,
                has_constant: bool,
                k_exog: usize,
                p: usize,
                q: usize,
                sp: usize,
                sq: usize,
                s_per: usize,
            }
            impl ScalarObjective for FullNll<'_> {
                fn value(&self, nat: &[f64]) -> SoResult<f64> {
                    let mut pos = 0usize;
                    let c0 = if self.has_constant {
                        let v = nat[pos];
                        pos += 1;
                        v
                    } else {
                        0.0
                    };
                    let b = &nat[pos..(pos + self.k_exog)];
                    pos += self.k_exog;
                    let ar = &nat[pos..(pos + self.p)];
                    pos += self.p;
                    let ma = &nat[pos..(pos + self.q)];
                    pos += self.q;
                    let sar = &nat[pos..(pos + self.sp)];
                    pos += self.sp;
                    let sma = &nat[pos..(pos + self.sq)];
                    pos += self.sq;
                    let s2 = nat[pos];
                    if s2 <= 1e-12 {
                        return Ok(1e30);
                    }
                    let phi = expand_ar_poly(ar, sar, self.s_per);
                    let theta = expand_ma_poly(ma, sma, self.s_per);
                    let z = if let Some(xm) = self.exog_diff
                        && !b.is_empty()
                    {
                        let mut xb = mat_vec_mul(xm, b)?;
                        for (slot, &wt) in xb.iter_mut().zip(self.w.iter()) {
                            *slot = wt - (c0 + *slot);
                        }
                        xb
                    } else {
                        self.w.iter().map(|&wt| wt - c0).collect()
                    };
                    match arma_kalman_eval(&z, &phi, &theta, Some(s2)) {
                        Ok(ev) if ev.log_lik.is_finite() => Ok(-ev.log_lik),
                        _ => Ok(1e30),
                    }
                }
            }
            let nll = FullNll {
                w: &w,
                exog_diff: exog_diff.as_ref().map(Mat::as_ref),
                has_constant,
                k_exog,
                p: order.p,
                q: order.q,
                sp,
                sq,
                s_per,
            };
            let fd_h = FiniteDiffObjective::new(&nll);
            if let Ok(hess) = fd_h.hessian(&params_scaled) {
                invert_symmetric_safe(hess.as_ref())
                    .unwrap_or_else(|_| Mat::<f64>::zeros(n_params, n_params))
            } else {
                Mat::<f64>::zeros(n_params, n_params)
            }
        } else {
            Mat::<f64>::zeros(n_params, n_params)
        };

        let params: Vec<f64> = params_scaled
            .iter()
            .zip(param_scales.iter())
            .map(|(&v, &s)| v * s)
            .collect();
        let vcov = Mat::from_fn(n_params, n_params, |i, j| {
            vcov_scaled[(i, j)] * param_scales[i] * param_scales[j]
        });
        let constant_nat = constant.map(|c| c * scale_w);
        let exog_coefs_nat: Vec<f64> = exog_coefs
            .iter()
            .zip(exog_scales.iter())
            .map(|(&b, &sx)| b * scale_w / sx)
            .collect();
        let sigma2_nat = eval.sigma2 * scale_w * scale_w;
        let residuals_nat: Vec<f64> = eval.residuals.iter().map(|&r| r * scale_w).collect();
        let log_likelihood = eval.log_lik - (n_obs as f64) * scale_w.ln();

        let mut std_errors = Vec::with_capacity(n_params);
        let mut z_values = Vec::with_capacity(n_params);
        let mut p_values = Vec::with_capacity(n_params);
        for (i, &val) in params.iter().enumerate() {
            let se = vcov[(i, i)].max(0.0).sqrt();
            let zv = if se > 0.0 && (val / se).is_finite() {
                val / se
            } else {
                0.0
            };
            let pv = if se > 0.0 && (val / se).is_finite() {
                2.0 * norm_sf(zv.abs())
            } else {
                1.0
            };
            std_errors.push(se);
            z_values.push(zv);
            p_values.push(pv);
        }

        // Build undifferenced u_t = y_t - X_t beta for forecasting.
        let mut u_history = Vec::with_capacity(n_orig);
        for (t, &yt) in y.iter().enumerate() {
            let mut xb = 0.0;
            if let Some(xm) = exog {
                for (j, &bj) in exog_coefs_nat.iter().enumerate() {
                    xb += xm[(t, j)] * bj;
                }
            }
            u_history.push(yt - xb);
        }

        let (aic, aicc, bic) = info_criteria(log_likelihood, n_params, n_obs);

        Ok(ArimaFit {
            order,
            seasonal: SeasonalOrder {
                p: sp,
                d: sd,
                q: sq,
                period: s_per,
            },
            has_constant,
            constant: constant_nat,
            exog_coefs: exog_coefs_nat,
            ar_coefs,
            ma_coefs,
            sar_coefs,
            sma_coefs,
            sigma2: sigma2_nat,
            param_names,
            params,
            std_errors,
            z_values,
            p_values,
            vcov,
            log_likelihood,
            aic,
            aicc,
            bic,
            n_obs,
            residuals: residuals_nat,
            standardized_residuals: eval.std_residuals,
            converged,
            terminal_state: eval
                .terminal_state
                .into_iter()
                .map(|v| v * scale_w)
                .collect(),
            u_history,
        })
    }
}

impl ArimaFit {
    /// Export the stationary differenced ARMA component as a [`StateSpaceSpec`] usable
    /// directly with [`crate::statespace::kalman_filter`] and [`crate::statespace::kalman_smoother`].
    #[must_use]
    pub fn to_state_space_spec(&self) -> StateSpaceSpec {
        let phi = expand_ar_poly(&self.ar_coefs, &self.sar_coefs, self.seasonal.period);
        let theta = expand_ma_poly(&self.ma_coefs, &self.sma_coefs, self.seasonal.period);
        let r = phi.len().max(theta.len() + 1).max(1);

        let mut z = Mat::<f64>::zeros(1, r);
        z[(0, 0)] = 1.0;

        let mut t_mat = Mat::<f64>::zeros(r, r);
        for (i, &c) in phi.iter().enumerate() {
            t_mat[(i, 0)] = c;
        }
        for i in 0..(r - 1) {
            t_mat[(i, i + 1)] = 1.0;
        }

        let mut r_mat = Mat::<f64>::zeros(r, 1);
        r_mat[(0, 0)] = 1.0;
        for (i, &c) in theta.iter().enumerate() {
            r_mat[(i + 1, 0)] = c;
        }

        let mut q_mat = Mat::<f64>::zeros(1, 1);
        q_mat[(0, 0)] = self.sigma2;
        let h_mat = Mat::<f64>::zeros(1, 1);

        StateSpaceSpec::time_invariant(z, t_mat, r_mat, q_mat, h_mat, StateInit::Stationary)
            .with_obs_intercept(TimeVector::constant(vec![self.constant.unwrap_or(0.0)]))
    }

    /// Generate exact $h$-step-ahead forecasts and symmetric `(1 - alpha)` prediction intervals.
    ///
    /// If the model was fit with exogenous regressors, `exog_future` must be supplied with
    /// shape `steps x k_exog`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `steps == 0`, `alpha` is outside `(0, 1)`, or `exog_future`
    /// is missing or has incompatible shape.
    pub fn forecast(
        &self,
        steps: usize,
        exog_future: Option<MatRef<'_, f64>>,
        alpha: f64,
    ) -> SoResult<ForecastResult> {
        if steps == 0 {
            return Err(SoError::InvalidInput(
                "ArimaFit::forecast requires steps >= 1".to_owned(),
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "ArimaFit::forecast requires alpha in (0, 1), got {alpha}"
            )));
        }
        let k_exog = self.exog_coefs.len();
        if k_exog > 0 {
            let xf = exog_future.ok_or_else(|| {
                SoError::InvalidInput(
                    "ArimaFit::forecast requires exog_future for a SARIMAX model".to_owned(),
                )
            })?;
            validate_finite_mat("exog_future", xf)?;
            if xf.nrows() != steps || xf.ncols() != k_exog {
                return Err(SoError::DimensionMismatch {
                    context: "ArimaFit::forecast exog_future".to_owned(),
                    expected: steps * k_exog,
                    actual: xf.nrows() * xf.ncols(),
                });
            }
        }

        let phi = expand_ar_poly(&self.ar_coefs, &self.sar_coefs, self.seasonal.period);
        let theta = expand_ma_poly(&self.ma_coefs, &self.sma_coefs, self.seasonal.period);
        let r = self.terminal_state.len();
        let c0 = self.constant.unwrap_or(0.0);

        // Forecast differenced stationary series w_{T+1..T+h} via terminal Harvey-Gardner state.
        let mut w_fc = Vec::with_capacity(steps);
        if r == 0 {
            w_fc.resize(steps, c0);
        } else {
            let mut phi_pad = vec![0.0_f64; r];
            for (i, &c) in phi.iter().enumerate() {
                phi_pad[i] = c;
            }
            let mut a = self.terminal_state.clone();
            let mut a_next = vec![0.0_f64; r];
            for _ in 0..steps {
                w_fc.push(c0 + a[0]);
                let a0 = a[0];
                for i in 0..r {
                    let a_shift = if i + 1 < r { a[i + 1] } else { 0.0 };
                    a_next[i] = phi_pad[i] * a0 + a_shift;
                }
                a.copy_from_slice(&a_next);
            }
        }

        // Integrate back through Delta^d Delta_s^D to u_{T+1..T+h}, then add X_{T+h} beta.
        let u_fc = undifference_forecast(
            &self.u_history,
            &w_fc,
            self.order.d,
            self.seasonal.d,
            self.seasonal.period,
        );
        let mean = if k_exog > 0
            && let Some(xf) = exog_future
        {
            let mut xb = mat_vec_mul(xf, &self.exog_coefs)?;
            axpy(1.0, &u_fc, &mut xb)?;
            xb
        } else {
            u_fc
        };

        // Exact integrated MA(inf) weights Psi_0..Psi_{steps-1} for forecast error variance.
        let mut ar_int_poly = Vec::with_capacity(phi.len() + 1);
        ar_int_poly.push(1.0);
        for &c in &phi {
            ar_int_poly.push(-c);
        }
        for _ in 0..self.order.d {
            ar_int_poly = poly_mul(&ar_int_poly, &[1.0, -1.0]);
        }
        if self.seasonal.period > 1 {
            let mut s_diff = vec![0.0_f64; self.seasonal.period + 1];
            s_diff[0] = 1.0;
            s_diff[self.seasonal.period] = -1.0;
            for _ in 0..self.seasonal.d {
                ar_int_poly = poly_mul(&ar_int_poly, &s_diff);
            }
        }
        let alpha_int: Vec<f64> = ar_int_poly.into_iter().skip(1).map(|c| -c).collect();

        let mut psi = vec![0.0_f64; steps];
        psi[0] = 1.0;
        for j in 1..steps {
            let mut val = if j <= theta.len() { theta[j - 1] } else { 0.0 };
            let limit = j.min(alpha_int.len());
            for i in 1..=limit {
                val += alpha_int[i - 1] * psi[j - i];
            }
            psi[j] = val;
        }

        let z_crit = norm_ppf(1.0 - 0.5 * alpha);
        let mut std_errors = Vec::with_capacity(steps);
        let mut lower = Vec::with_capacity(steps);
        let mut upper = Vec::with_capacity(steps);
        let mut cum_psi2 = 0.0_f64;
        for (h, &mh) in mean.iter().enumerate() {
            cum_psi2 += psi[h] * psi[h];
            let se = (self.sigma2 * cum_psi2).sqrt();
            std_errors.push(se);
            lower.push(mh - z_crit * se);
            upper.push(mh + z_crit * se);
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

// ============================================================================
// Hyndman–Khandakar Stepwise Auto-ARIMA
// ============================================================================

/// Information criterion used to rank candidate models in [`AutoArima`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoArimaCriterion {
    /// Small-sample corrected AICc (Hyndman–Khandakar default).
    #[default]
    Aicc,
    /// Akaike Information Criterion.
    Aic,
    /// Bayesian Information Criterion.
    Bic,
}

/// Configuration for [`AutoArima::fit`] (Hyndman & Khandakar 2008 stepwise search).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoArimaConfig {
    /// Maximum non-seasonal AR order $p$ (default `5`).
    pub max_p: usize,
    /// Maximum non-seasonal differencing order $d$ (default `2`).
    pub max_d: usize,
    /// Maximum non-seasonal MA order $q$ (default `5`).
    pub max_q: usize,
    /// Optional fixed differencing order $d$ (`None` selects via KPSS test).
    pub d: Option<usize>,
    /// Seasonal period (`0` or `1` for non-seasonal).
    pub period: usize,
    /// Maximum seasonal AR order $P$ (default `2`).
    pub max_sp: usize,
    /// Maximum seasonal differencing order $D$ (default `1`).
    pub max_sd: usize,
    /// Maximum seasonal MA order $Q$ (default `2`).
    pub max_sq: usize,
    /// Optional fixed seasonal differencing order $D$ (`None` selects via STL seasonal strength).
    pub sd: Option<usize>,
    /// Model selection criterion (default `Aicc`).
    pub criterion: AutoArimaCriterion,
    /// Maximum candidate models evaluated during stepwise search (default `40`).
    pub max_models: usize,
}

impl Default for AutoArimaConfig {
    fn default() -> Self {
        Self {
            max_p: 5,
            max_d: 2,
            max_q: 5,
            d: None,
            period: 0,
            max_sp: 2,
            max_sd: 1,
            max_sq: 2,
            sd: None,
            criterion: AutoArimaCriterion::Aicc,
            max_models: 40,
        }
    }
}

/// Automatic ARIMA / SARIMA order selector implementing Hyndman & Khandakar (2008).
#[derive(Debug, Clone, Copy, Default)]
pub struct AutoArima;

impl AutoArima {
    /// Automatically select `(p, d, q)(P, D, Q, s)` via KPSS differencing, STL seasonal
    /// strength differencing, and Hyndman–Khandakar stepwise AICc/AIC/BIC search.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `y` is too short, non-finite, or no candidate model can be fit.
    pub fn fit(y: &[f64], config: &AutoArimaConfig) -> SoResult<ArimaFit> {
        validate_series("AutoArima::fit", y, 10)?;
        let seasonal_on = config.period > 1 && y.len() >= 2 * config.period + 4;
        let period = if seasonal_on { config.period } else { 0 };

        // Step 1: Select seasonal differencing D via Wang-Smith-Hyndman STL seasonal strength > 0.64.
        let sd = if !seasonal_on {
            0
        } else if let Some(fixed_sd) = config.sd {
            fixed_sd.min(config.max_sd)
        } else {
            let mut chosen_sd = 0usize;
            let mut cur = y.to_vec();
            while chosen_sd < config.max_sd && cur.len() >= 2 * period + 2 {
                let stl_cfg = StlConfig::new(period);
                let strength = match stl_decompose(&cur, &stl_cfg) {
                    Ok(dec) => {
                        let var_r = variance_slice(&dec.resid, 1);
                        let sr: Vec<f64> = dec
                            .seasonal
                            .iter()
                            .zip(dec.resid.iter())
                            .map(|(&s, &r)| s + r)
                            .collect();
                        let var_sr = variance_slice(&sr, 1).max(1e-12);
                        (1.0 - var_r / var_sr).max(0.0)
                    }
                    Err(_) => 0.0,
                };
                if strength > 0.64 {
                    chosen_sd += 1;
                    cur = difference_series(&cur, 0, 1, period);
                } else {
                    break;
                }
            }
            chosen_sd
        };

        // Step 2: Select non-seasonal differencing d via repeated KPSS level stationarity test (alpha = 0.05).
        let d = if let Some(fixed_d) = config.d {
            fixed_d.min(config.max_d)
        } else {
            let mut chosen_d = 0usize;
            let mut cur = difference_series(y, 0, sd, period);
            while chosen_d < config.max_d && cur.len() >= 10 {
                let reject_stationary = match kpss_test(&cur, KpssTrend::Level, None) {
                    Ok(res) => res.statistic > res.critical_values.cv_5pct,
                    Err(_) => false,
                };
                if reject_stationary {
                    chosen_d += 1;
                    cur = difference_series(&cur, 1, 0, 0);
                } else {
                    break;
                }
            }
            chosen_d
        };

        struct StepwiseSearch<'a> {
            y: &'a [f64],
            d: usize,
            sd: usize,
            period: usize,
            seasonal_on: bool,
            config: &'a AutoArimaConfig,
            search_cfg: ArimaConfig,
            visited: BTreeSet<(usize, usize, usize, usize, bool)>,
            best_fit: Option<ArimaFit>,
            best_score: f64,
            n_tried: usize,
        }

        impl StepwiseSearch<'_> {
            fn try_candidate(
                &mut self,
                p: usize,
                q: usize,
                sp: usize,
                sq: usize,
                with_c: bool,
            ) -> bool {
                if p > self.config.max_p || q > self.config.max_q {
                    return false;
                }
                if self.seasonal_on && (sp > self.config.max_sp || sq > self.config.max_sq) {
                    return false;
                }
                if !self.seasonal_on && (sp > 0 || sq > 0) {
                    return false;
                }
                if self.n_tried >= self.config.max_models
                    || !self.visited.insert((p, q, sp, sq, with_c))
                {
                    return false;
                }
                self.n_tried += 1;
                let mut cfg = self.search_cfg.clone();
                cfg.include_constant = Some(with_c);
                let ord = ArimaOrder::new(p, self.d, q);
                let sord = SeasonalOrder::new(sp, self.sd, sq, self.period);
                if let Ok(fit) = ArimaModel::fit(self.y, ord, sord, None, &cfg) {
                    let sc = match self.config.criterion {
                        AutoArimaCriterion::Aicc => fit.aicc,
                        AutoArimaCriterion::Aic => fit.aic,
                        AutoArimaCriterion::Bic => fit.bic,
                    };
                    if sc.is_finite() && sc < self.best_score {
                        self.best_score = sc;
                        self.best_fit = Some(fit);
                        return true;
                    }
                }
                false
            }
        }

        let mut search = StepwiseSearch {
            y,
            d,
            sd,
            period,
            seasonal_on,
            config,
            search_cfg: ArimaConfig {
                include_constant: None,
                enforce_stationarity: true,
                max_iter: 120,
                compute_se: false,
            },
            visited: BTreeSet::new(),
            best_fit: None,
            best_score: f64::INFINITY,
            n_tried: 0,
        };

        // Step 3: Initial Hyndman–Khandakar seed models.
        let default_const = d + sd == 0;
        let sp_init = usize::from(seasonal_on && config.max_sp >= 1);
        let sq_init = usize::from(seasonal_on && config.max_sq >= 1);
        let seeds = [
            (2.min(config.max_p), 2.min(config.max_q), sp_init, sq_init),
            (0, 0, 0, 0),
            (1.min(config.max_p), 0, sp_init, 0),
            (0, 1.min(config.max_q), 0, sq_init),
        ];
        for (p, q, sp, sq) in seeds {
            search.try_candidate(p, q, sp, sq, default_const);
        }

        // Step 4: Stepwise local neighbor exploration until no strictly better neighbor exists.
        while search.n_tried < config.max_models {
            let Some((cp, cq, csp, csq, cc)) = search.best_fit.as_ref().map(|cur| {
                (
                    cur.order.p,
                    cur.order.q,
                    cur.seasonal.p,
                    cur.seasonal.q,
                    cur.has_constant,
                )
            }) else {
                break;
            };

            let mut neighbors: Vec<(usize, usize, usize, usize, bool)> = Vec::new();
            if cp > 0 {
                neighbors.push((cp - 1, cq, csp, csq, cc));
            }
            neighbors.push((cp + 1, cq, csp, csq, cc));
            if cq > 0 {
                neighbors.push((cp, cq - 1, csp, csq, cc));
            }
            neighbors.push((cp, cq + 1, csp, csq, cc));
            neighbors.push((cp + 1, cq + 1, csp, csq, cc));
            if cp > 0 && cq > 0 {
                neighbors.push((cp - 1, cq - 1, csp, csq, cc));
            }
            if cp > 0 {
                neighbors.push((cp - 1, cq + 1, csp, csq, cc));
            }
            if cq > 0 {
                neighbors.push((cp + 1, cq - 1, csp, csq, cc));
            }
            if seasonal_on {
                if csp > 0 {
                    neighbors.push((cp, cq, csp - 1, csq, cc));
                }
                neighbors.push((cp, cq, csp + 1, csq, cc));
                if csq > 0 {
                    neighbors.push((cp, cq, csp, csq - 1, cc));
                }
                neighbors.push((cp, cq, csp, csq + 1, cc));
            }
            neighbors.push((cp, cq, csp, csq, !cc));

            let mut improved = false;
            for (np, nq, nsp, nsq, nc) in neighbors {
                if search.try_candidate(np, nq, nsp, nsq, nc) {
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }

        let winner = search.best_fit.ok_or_else(|| SoError::ConvergenceFailure {
            algorithm: "AutoArima".to_owned(),
            iterations: search.n_tried,
            detail: "no candidate ARIMA model could be fitted".to_owned(),
        })?;

        // Re-fit winning order with full optimization budget and observed Hessian SEs.
        let final_cfg = ArimaConfig {
            include_constant: Some(winner.has_constant),
            enforce_stationarity: true,
            max_iter: 250,
            compute_se: true,
        };
        ArimaModel::fit(y, winner.order, winner.seasonal, None, &final_cfg)
    }
}

// ============================================================================
// ETS (Innovation State-Space Exponential Smoothing / Holt–Winters)
// ============================================================================

/// Error component of an innovation state-space [`EtsSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EtsError {
    /// Additive innovation $y_t = \mu_t + \varepsilon_t$.
    #[default]
    Additive,
    /// Multiplicative innovation $y_t = \mu_t (1 + \varepsilon_t)$ (requires $y_t > 0$).
    Multiplicative,
}

/// Trend component of an innovation state-space [`EtsSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EtsTrend {
    /// No trend (`N`).
    #[default]
    None,
    /// Additive linear trend (`A`).
    Additive,
    /// Damped additive trend with damping $\phi \in (0.8, 0.98)$ (`Ad`).
    AdditiveDamped,
}

/// Seasonal component of an innovation state-space [`EtsSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EtsSeasonal {
    /// No seasonality (`N`).
    #[default]
    None,
    /// Additive seasonality (`A`).
    Additive,
    /// Multiplicative seasonality (`M`, requires $y_t > 0$).
    Multiplicative,
}

/// Specification for [`EtsModel::fit`] (`ETS(Error, Trend, Seasonal)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EtsSpec {
    /// Error type (`A` or `M`).
    pub error: EtsError,
    /// Trend type (`N`, `A`, or `Ad`).
    pub trend: EtsTrend,
    /// Seasonal type (`N`, `A`, or `M`).
    pub seasonal: EtsSeasonal,
    /// Seasonal period $m \ge 2$ (required when `seasonal != None`).
    pub period: Option<usize>,
}

impl EtsSpec {
    /// Simple Exponential Smoothing: `ETS(A, N, N)`.
    #[must_use]
    pub const fn ann() -> Self {
        Self {
            error: EtsError::Additive,
            trend: EtsTrend::None,
            seasonal: EtsSeasonal::None,
            period: None,
        }
    }

    /// Holt's Linear Trend: `ETS(A, A, N)`.
    #[must_use]
    pub const fn aan() -> Self {
        Self {
            error: EtsError::Additive,
            trend: EtsTrend::Additive,
            seasonal: EtsSeasonal::None,
            period: None,
        }
    }

    /// Damped Holt Linear Trend: `ETS(A, Ad, N)`.
    #[must_use]
    pub const fn aadn() -> Self {
        Self {
            error: EtsError::Additive,
            trend: EtsTrend::AdditiveDamped,
            seasonal: EtsSeasonal::None,
            period: None,
        }
    }

    /// Additive Holt–Winters: `ETS(A, A, A)`.
    #[must_use]
    pub const fn aaa(period: usize) -> Self {
        Self {
            error: EtsError::Additive,
            trend: EtsTrend::Additive,
            seasonal: EtsSeasonal::Additive,
            period: Some(period),
        }
    }

    /// Multiplicative Holt–Winters: `ETS(M, A, M)`.
    #[must_use]
    pub const fn mam(period: usize) -> Self {
        Self {
            error: EtsError::Multiplicative,
            trend: EtsTrend::Additive,
            seasonal: EtsSeasonal::Multiplicative,
            period: Some(period),
        }
    }
}

/// Configuration for [`EtsModel::fit`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EtsConfig {
    /// Maximum L-BFGS-B iterations (default `250`).
    pub max_iter: usize,
}

impl Default for EtsConfig {
    fn default() -> Self {
        Self { max_iter: 250 }
    }
}

/// Fitted ETS innovation state-space model returned by [`EtsModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EtsFit {
    /// Model specification.
    pub spec: EtsSpec,
    /// Level smoothing parameter $\hat{\alpha} \in (0, 1)$.
    pub alpha: f64,
    /// Trend smoothing parameter $\hat{\beta}$ (if trend active).
    pub beta: Option<f64>,
    /// Seasonal smoothing parameter $\hat{\gamma}$ (if seasonal active).
    pub gamma: Option<f64>,
    /// Trend damping factor $\hat{\phi}$ (if `AdditiveDamped`).
    pub phi: Option<f64>,
    /// Estimated innovation variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Initial level $\ell_0$.
    pub init_level: f64,
    /// Initial trend slope $b_0$ (if trend active).
    pub init_trend: Option<f64>,
    /// Initial seasonal states $s_0, \dots, s_{m-1}$ (if seasonal active).
    pub init_seasonal: Option<Vec<f64>>,
    /// One-step-ahead in-sample fitted values $\hat{\mu}_t$.
    pub fitted: Vec<f64>,
    /// Innovation residuals $e_t$.
    pub residuals: Vec<f64>,
    /// Terminal level $\ell_T$.
    pub final_level: f64,
    /// Terminal trend slope $b_T$.
    pub final_trend: f64,
    /// Terminal seasonal cycle states (length `m`, ordered from next period forward).
    pub final_seasonal: Vec<f64>,
    /// Exact Gaussian profile log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Small-sample corrected AICc.
    pub aicc: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Number of observations.
    pub n_obs: usize,
}

struct EtsEvalOut {
    nll: f64,
    sigma2: f64,
    fitted: Vec<f64>,
    residuals: Vec<f64>,
    final_level: f64,
    final_trend: f64,
    final_seasonal: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
struct EtsDims {
    has_trend: bool,
    is_damped: bool,
    has_seas: bool,
    m: usize,
    /// Number of smoothing parameters (`alpha`, optional `u_beta`, `u_gamma`, `phi`).
    n_smooth: usize,
    /// Number of free initial-state parameters (`l0`, optional `b0`, `s0..s_{m-2}`).
    n_init: usize,
}

impl EtsDims {
    fn new(spec: EtsSpec, m: usize) -> Self {
        let has_trend = spec.trend != EtsTrend::None;
        let is_damped = spec.trend == EtsTrend::AdditiveDamped;
        let has_seas = spec.seasonal != EtsSeasonal::None;
        let n_smooth = 1 + usize::from(has_trend) + usize::from(has_seas) + usize::from(is_damped);
        let n_init = 1 + usize::from(has_trend) + if has_seas { m - 1 } else { 0 };
        Self {
            has_trend,
            is_damped,
            has_seas,
            m,
            n_smooth,
            n_init,
        }
    }

    #[inline]
    fn total_params(self) -> usize {
        self.n_smooth + self.n_init
    }
}

#[derive(Debug, Clone, Copy)]
struct EtsSmooth {
    alpha: f64,
    u_beta: f64,
    beta: f64,
    u_gamma: f64,
    gamma: f64,
    phi: f64,
}

/// Unpack box-constrained smoothing parameters `(alpha, u_beta, u_gamma, phi)` from the
/// prefix of `params`:
/// - `beta = alpha * u_beta` (`0 < beta < alpha`)
/// - `gamma = (1 - alpha) * u_gamma` (`0 < gamma < 1 - alpha`)
fn unpack_ets_smooth(dims: EtsDims, params: &[f64]) -> Option<EtsSmooth> {
    if params.len() < dims.n_smooth {
        return None;
    }
    let mut pos = 0usize;
    let alpha = params[pos];
    pos += 1;
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return None;
    }
    let (u_beta, beta) = if dims.has_trend {
        let u = params[pos];
        pos += 1;
        if !u.is_finite() {
            return None;
        }
        (u, alpha * u)
    } else {
        (0.0, 0.0)
    };
    let (u_gamma, gamma) = if dims.has_seas {
        let u = params[pos];
        pos += 1;
        if !u.is_finite() {
            return None;
        }
        (u, (1.0 - alpha) * u)
    } else {
        (0.0, 0.0)
    };
    let phi = if dims.is_damped {
        let v = params[pos];
        if !v.is_finite() {
            return None;
        }
        v
    } else {
        1.0
    };
    Some(EtsSmooth {
        alpha,
        u_beta,
        beta,
        u_gamma,
        gamma,
        phi,
    })
}

/// Reusable zero-allocation scratch workspace for full-space ETS forward + reverse-mode adjoint.
struct EtsFullScratch {
    seas: Vec<f64>,
    deltas: Vec<f64>,
    /// Stores `lt_bt` when `seasonal == Multiplicative`, or `mu` when `error == Multiplicative`.
    a_buf: Vec<f64>,
    /// Stores `s_prev` when `seasonal == Multiplicative`.
    s_buf: Vec<f64>,
    /// Stores `b_prev` when `is_damped`.
    b_buf: Vec<f64>,
    lam_s: Vec<f64>,
}

impl EtsFullScratch {
    fn new(n: usize, spec: EtsSpec, dims: EtsDims) -> Self {
        let is_mul_seas = spec.seasonal == EtsSeasonal::Multiplicative;
        let is_mul_err = spec.error == EtsError::Multiplicative;
        Self {
            seas: vec![0.0; if dims.has_seas { dims.m } else { 0 }],
            deltas: vec![0.0; n],
            a_buf: vec![0.0; if is_mul_seas || is_mul_err { n } else { 0 }],
            s_buf: vec![0.0; if is_mul_seas { n } else { 0 }],
            b_buf: vec![0.0; if dims.is_damped { n } else { 0 }],
            lam_s: vec![0.0; if dims.has_seas { dims.m } else { 0 }],
        }
    }
}

/// Zero-allocation ETS Gaussian profile NLL and exact reverse-mode adjoint gradient over
/// all parameters `(smoothing..., l0, b0?, s0..s_{m-2}?)` for any of the 18 [`EtsSpec`] models.
fn eval_ets_full_core(
    y: &[f64],
    spec: EtsSpec,
    dims: EtsDims,
    params: &[f64],
    scratch: &mut EtsFullScratch,
    grad_out: Option<&mut [f64]>,
) -> Option<f64> {
    let n = y.len();
    if params.len() != dims.total_params() {
        return None;
    }
    let sm = unpack_ets_smooth(dims, params)?;
    let (alpha, beta, gamma, phi) = (sm.alpha, sm.beta, sm.gamma, sm.phi);
    let m = dims.m;

    let mut pos = dims.n_smooth;
    let mut level = params[pos];
    pos += 1;
    let mut trend = if dims.has_trend {
        let v = params[pos];
        pos += 1;
        v
    } else {
        0.0
    };
    if !level.is_finite() || !trend.is_finite() {
        return None;
    }

    if dims.has_seas {
        let free = &params[pos..(pos + m - 1)];
        let sum: f64 = free.iter().sum();
        if !sum.is_finite() {
            return None;
        }
        scratch.seas[..(m - 1)].copy_from_slice(free);
        match spec.seasonal {
            EtsSeasonal::Additive => scratch.seas[m - 1] = -sum,
            EtsSeasonal::Multiplicative => {
                let last = (m as f64) - sum;
                if !last.is_finite() || last <= 1e-6 {
                    return None;
                }
                scratch.seas[m - 1] = last;
            }
            EtsSeasonal::None => {}
        }
    }

    let is_mul_err = spec.error == EtsError::Multiplicative;
    let record_trace = grad_out.is_some();
    let mut sse = NeumaierSum::new();
    let mut sum_log_mu = NeumaierSum::new();

    if spec.seasonal == EtsSeasonal::Multiplicative {
        let mut s_idx = 0usize;
        for (t, &yt) in y.iter().enumerate() {
            let b_prev = if dims.has_trend { trend } else { 0.0 };
            let s_prev = scratch.seas[s_idx];
            let lt_bt = level + phi * b_prev;
            let mu = lt_bt * s_prev;
            if !mu.is_finite() || (is_mul_err && mu <= 1e-9) {
                return None;
            }
            let add_err = yt - mu;
            let err = if is_mul_err { add_err / mu } else { add_err };
            sse.add(err * err);
            if is_mul_err {
                sum_log_mu.add(mu.ln());
            }
            if record_trace {
                scratch.deltas[t] = add_err;
                scratch.a_buf[t] = lt_bt;
                scratch.s_buf[t] = s_prev;
                if dims.is_damped {
                    scratch.b_buf[t] = b_prev;
                }
            }
            if s_prev.abs() <= 1e-12 || lt_bt.abs() <= 1e-12 {
                return None;
            }
            let q = add_err / s_prev;
            let r = add_err / lt_bt;
            level = lt_bt + alpha * q;
            if dims.has_trend {
                trend = phi * b_prev + beta * q;
            }
            let next_s = s_prev + gamma * r;
            if !next_s.is_finite() || next_s <= 1e-9 {
                return None;
            }
            scratch.seas[s_idx] = next_s;
            s_idx += 1;
            if s_idx == m {
                s_idx = 0;
            }
        }
    } else {
        let mut s_idx = 0usize;
        for (t, &yt) in y.iter().enumerate() {
            let b_prev = if dims.has_trend { trend } else { 0.0 };
            let s_prev = if dims.has_seas {
                scratch.seas[s_idx]
            } else {
                0.0
            };
            let lt_bt = level + phi * b_prev;
            let mu = if dims.has_seas { lt_bt + s_prev } else { lt_bt };
            if !mu.is_finite() || (is_mul_err && mu <= 1e-9) {
                return None;
            }
            let add_err = yt - mu;
            let err = if is_mul_err { add_err / mu } else { add_err };
            sse.add(err * err);
            if is_mul_err {
                sum_log_mu.add(mu.ln());
            }
            if record_trace {
                scratch.deltas[t] = add_err;
                if is_mul_err {
                    scratch.a_buf[t] = mu;
                }
                if dims.is_damped {
                    scratch.b_buf[t] = b_prev;
                }
            }
            level = lt_bt + alpha * add_err;
            if dims.has_trend {
                trend = phi * b_prev + beta * add_err;
            }
            if dims.has_seas {
                scratch.seas[s_idx] = s_prev + gamma * add_err;
                s_idx += 1;
                if s_idx == m {
                    s_idx = 0;
                }
            }
        }
    }

    let nf = n as f64;
    let sse_val = sse.sum();
    if !sse_val.is_finite() {
        return None;
    }
    let s2 = (sse_val / nf).max(1e-300);
    let mut nll = nf * HALF_LN_2PI + 0.5 * nf * (1.0 + s2.ln());
    if is_mul_err {
        nll += sum_log_mu.sum();
    }
    if !nll.is_finite() {
        return None;
    }

    if let Some(grad) = grad_out {
        if grad.len() != dims.total_params() {
            return None;
        }
        let w = if sse_val > nf * 1e-300 {
            nf / sse_val
        } else {
            0.0
        };
        let mut lam_l = 0.0_f64;
        let mut lam_b = 0.0_f64;
        if dims.has_seas {
            scratch.lam_s.fill(0.0);
        }
        let mut g_alpha = 0.0_f64;
        let mut g_beta = 0.0_f64;
        let mut g_gamma = 0.0_f64;
        let mut g_phi = 0.0_f64;

        let mut s_idx = if dims.has_seas { (n - 1) % m } else { 0 };
        if spec.seasonal == EtsSeasonal::Multiplicative {
            let one_m_alpha = 1.0 - alpha;
            let one_m_gamma = 1.0 - gamma;
            for t in (0..n).rev() {
                let yt = y[t];
                let dt = scratch.deltas[t];
                let at = scratch.a_buf[t];
                let st = scratch.s_buf[t];
                let mu = at * st;
                let mu_bar_dir = if is_mul_err {
                    let et = dt / mu;
                    (1.0 - w * et * (yt / mu)) / mu
                } else {
                    -w * dt
                };
                let ls_out = scratch.lam_s[s_idx];
                let inv_s = 1.0 / st;
                let inv_a = 1.0 / at;
                let qt = dt * inv_s;
                let rt = dt * inv_a;
                g_alpha += lam_l * qt;
                if dims.has_trend {
                    g_beta += lam_b * qt;
                }
                g_gamma += ls_out * rt;
                let a_bar =
                    one_m_alpha * lam_l - beta * lam_b - gamma * ls_out * (yt * inv_a * inv_a)
                        + mu_bar_dir * st;
                scratch.lam_s[s_idx] = one_m_gamma * ls_out
                    - (alpha * lam_l + beta * lam_b) * (yt * inv_s * inv_s)
                    + mu_bar_dir * at;
                lam_l = a_bar;
                if dims.has_trend {
                    let ab_sum = a_bar + lam_b;
                    if dims.is_damped {
                        g_phi += scratch.b_buf[t] * ab_sum;
                    }
                    lam_b = phi * ab_sum;
                }
                s_idx = if s_idx == 0 { m - 1 } else { s_idx - 1 };
            }
        } else {
            for t in (0..n).rev() {
                let dt = scratch.deltas[t];
                let mu_bar_dir = if is_mul_err {
                    let yt = y[t];
                    let mu = scratch.a_buf[t];
                    let et = dt / mu;
                    (1.0 - w * et * (yt / mu)) / mu
                } else {
                    -w * dt
                };
                let ls_out = if dims.has_seas {
                    scratch.lam_s[s_idx]
                } else {
                    0.0
                };
                g_alpha += lam_l * dt;
                if dims.has_trend {
                    g_beta += lam_b * dt;
                }
                if dims.has_seas {
                    g_gamma += ls_out * dt;
                }
                let delta_bar = alpha * lam_l + beta * lam_b + gamma * ls_out;
                let mu_bar = mu_bar_dir - delta_bar;
                let a_bar = lam_l + mu_bar;
                if dims.has_seas {
                    scratch.lam_s[s_idx] = ls_out + mu_bar;
                }
                lam_l = a_bar;
                if dims.has_trend {
                    let ab_sum = a_bar + lam_b;
                    if dims.is_damped {
                        g_phi += scratch.b_buf[t] * ab_sum;
                    }
                    lam_b = phi * ab_sum;
                }
                if dims.has_seas {
                    s_idx = if s_idx == 0 { m - 1 } else { s_idx - 1 };
                }
            }
        }

        let mut gpos = 0usize;
        let g_a_tot = g_alpha
            + if dims.has_trend {
                sm.u_beta * g_beta
            } else {
                0.0
            }
            - if dims.has_seas {
                sm.u_gamma * g_gamma
            } else {
                0.0
            };
        grad[gpos] = g_a_tot;
        gpos += 1;
        if dims.has_trend {
            grad[gpos] = alpha * g_beta;
            gpos += 1;
        }
        if dims.has_seas {
            grad[gpos] = (1.0 - alpha) * g_gamma;
            gpos += 1;
        }
        if dims.is_damped {
            grad[gpos] = g_phi;
            gpos += 1;
        }
        grad[gpos] = lam_l;
        gpos += 1;
        if dims.has_trend {
            grad[gpos] = lam_b;
            gpos += 1;
        }
        if dims.has_seas {
            let last_ls = scratch.lam_s[m - 1];
            for (dst, &ls_j) in grad[gpos..(gpos + m - 1)]
                .iter_mut()
                .zip(scratch.lam_s.iter().take(m - 1))
            {
                *dst = ls_j - last_ls;
            }
        }
        if !grad.iter().all(|v| v.is_finite()) {
            return None;
        }
    }

    Some(nll)
}

/// Reusable workspace for Golub–Pereyra variable-projection (exact profiled initial states)
/// on all 6 linear-state additive-error ETS models (`ANN`, `AAN`, `AAdN`, `ANA`, `AAA`, `AAdA`).
struct ProfiledEtsScratch {
    r: Vec<f64>,
    hl: Vec<f64>,
    hb: Vec<f64>,
    hs: Vec<f64>,
    s_r: Vec<f64>,
    s_l: Vec<f64>,
    s_b: Vec<f64>,
    s_s: Vec<f64>,
    p_l: Vec<f64>,
    p_b: Vec<f64>,
    p_r: Vec<f64>,
    a_seas: Vec<f64>,
    gram_full: Vec<f64>,
    gram_packed: Vec<f64>,
    rhs: Vec<f64>,
    col_scale: Vec<f64>,
    x0: Vec<f64>,
    deltas: Vec<f64>,
    b_buf: Vec<f64>,
    lam_s: Vec<f64>,
}

impl ProfiledEtsScratch {
    fn new(n: usize, dims: EtsDims) -> SoResult<Self> {
        let m_buf = if dims.has_seas { dims.m } else { 0 };
        let d = dims.n_init;
        let packed_len = packed_lower_len(d)?;
        Ok(Self {
            r: vec![0.0; n],
            hl: vec![0.0; n],
            hb: vec![0.0; if dims.has_trend { n } else { 0 }],
            hs: vec![0.0; if dims.has_seas { n } else { 0 }],
            s_r: vec![0.0; m_buf],
            s_l: vec![0.0; m_buf],
            s_b: vec![
                0.0;
                if dims.has_trend && dims.has_seas {
                    dims.m
                } else {
                    0
                }
            ],
            s_s: vec![0.0; m_buf],
            p_l: vec![0.0; m_buf],
            p_b: vec![
                0.0;
                if dims.has_trend && dims.has_seas {
                    dims.m
                } else {
                    0
                }
            ],
            p_r: vec![0.0; m_buf],
            a_seas: vec![0.0; m_buf * m_buf],
            gram_full: vec![0.0; d * d],
            gram_packed: vec![0.0; packed_len],
            rhs: vec![0.0; d],
            col_scale: vec![0.0; d],
            x0: vec![0.0; d],
            deltas: vec![0.0; n],
            b_buf: vec![0.0; if dims.is_damped { n } else { 0 }],
            lam_s: vec![0.0; m_buf],
        })
    }
}

/// Fused single-pass computation of the zero-initial-state data residual $r_t$ and unit
/// impulse responses $h_\ell[t], h_b[t], h_s[t]$ for linear-state additive ETS.
///
/// By cyclic shift invariance of the additive seasonal ring buffer, starting from $s_k = 1$
/// produces $0$ for $t < k$ and $h_s[t - k]$ for $t \ge k$, so a single scalar impulse
/// sequence $h_s$ represents all $m$ seasonal initial states.
fn fill_profiled_impulses(
    y: &[f64],
    dims: EtsDims,
    sm: EtsSmooth,
    scratch: &mut ProfiledEtsScratch,
) -> Option<()> {
    let (alpha, beta, gamma, phi) = (sm.alpha, sm.beta, sm.gamma, sm.phi);
    let m = dims.m;

    match (dims.has_trend, dims.has_seas) {
        (true, true) => {
            scratch.s_r.fill(0.0);
            scratch.s_l.fill(0.0);
            scratch.s_b.fill(0.0);
            scratch.s_s.fill(0.0);
            scratch.s_s[0] = 1.0;

            let (mut lr, mut br) = (0.0_f64, 0.0_f64);
            let (mut ll, mut bl) = (1.0_f64, 0.0_f64);
            let (mut lb, mut bb) = (0.0_f64, 1.0_f64);
            let (mut ls, mut bs) = (0.0_f64, 0.0_f64);
            let mut s_idx = 0usize;

            for (t, &yt) in y.iter().enumerate() {
                let ar = lr + phi * br;
                let er = yt - (ar + scratch.s_r[s_idx]);
                scratch.r[t] = er;
                lr = ar + alpha * er;
                br = phi * br + beta * er;
                scratch.s_r[s_idx] += gamma * er;

                let al = ll + phi * bl;
                let mul = al + scratch.s_l[s_idx];
                scratch.hl[t] = mul;
                ll = al - alpha * mul;
                bl = phi * bl - beta * mul;
                scratch.s_l[s_idx] -= gamma * mul;

                let ab = lb + phi * bb;
                let mub = ab + scratch.s_b[s_idx];
                scratch.hb[t] = mub;
                lb = ab - alpha * mub;
                bb = phi * bb - beta * mub;
                scratch.s_b[s_idx] -= gamma * mub;

                let as_ = ls + phi * bs;
                let mus = as_ + scratch.s_s[s_idx];
                scratch.hs[t] = mus;
                ls = as_ - alpha * mus;
                bs = phi * bs - beta * mus;
                scratch.s_s[s_idx] -= gamma * mus;

                s_idx += 1;
                if s_idx == m {
                    s_idx = 0;
                }
            }
            if !lr.is_finite()
                || !br.is_finite()
                || !ll.is_finite()
                || !bl.is_finite()
                || !lb.is_finite()
                || !bb.is_finite()
                || !ls.is_finite()
                || !bs.is_finite()
            {
                return None;
            }
        }
        (false, true) => {
            scratch.s_r.fill(0.0);
            scratch.s_l.fill(0.0);
            scratch.s_s.fill(0.0);
            scratch.s_s[0] = 1.0;

            let (mut lr, mut ll, mut ls) = (0.0_f64, 1.0_f64, 0.0_f64);
            let mut s_idx = 0usize;

            for (t, &yt) in y.iter().enumerate() {
                let er = yt - (lr + scratch.s_r[s_idx]);
                scratch.r[t] = er;
                lr += alpha * er;
                scratch.s_r[s_idx] += gamma * er;

                let mul = ll + scratch.s_l[s_idx];
                scratch.hl[t] = mul;
                ll -= alpha * mul;
                scratch.s_l[s_idx] -= gamma * mul;

                let mus = ls + scratch.s_s[s_idx];
                scratch.hs[t] = mus;
                ls -= alpha * mus;
                scratch.s_s[s_idx] -= gamma * mus;

                s_idx += 1;
                if s_idx == m {
                    s_idx = 0;
                }
            }
            if !lr.is_finite() || !ll.is_finite() || !ls.is_finite() {
                return None;
            }
        }
        (true, false) => {
            let (mut lr, mut br) = (0.0_f64, 0.0_f64);
            let (mut ll, mut bl) = (1.0_f64, 0.0_f64);
            let (mut lb, mut bb) = (0.0_f64, 1.0_f64);

            for (t, &yt) in y.iter().enumerate() {
                let ar = lr + phi * br;
                let er = yt - ar;
                scratch.r[t] = er;
                lr = ar + alpha * er;
                br = phi * br + beta * er;

                let al = ll + phi * bl;
                scratch.hl[t] = al;
                ll = al - alpha * al;
                bl = phi * bl - beta * al;

                let ab = lb + phi * bb;
                scratch.hb[t] = ab;
                lb = ab - alpha * ab;
                bb = phi * bb - beta * ab;
            }
            if !lr.is_finite()
                || !br.is_finite()
                || !ll.is_finite()
                || !bl.is_finite()
                || !lb.is_finite()
                || !bb.is_finite()
            {
                return None;
            }
        }
        (false, false) => {
            let (mut lr, mut ll) = (0.0_f64, 1.0_f64);
            let one_m_alpha = 1.0 - alpha;

            for (t, &yt) in y.iter().enumerate() {
                let er = yt - lr;
                scratch.r[t] = er;
                lr += alpha * er;

                scratch.hl[t] = ll;
                ll *= one_m_alpha;
            }
            if !lr.is_finite() || !ll.is_finite() {
                return None;
            }
        }
    }
    Some(())
}

/// Solve $\min_{x_0} \|r - Z x_0\|_2^2$ via $O(n m + d^3)$ equilibrated shift-invariant
/// Gram + packed Cholesky, falling back automatically to [`ColPivQrSolver::factor_equilibrated`]
/// whenever the scaled Cholesky pivot drops below $\varepsilon_{\text{mach}}^{1/4}$.
fn solve_profiled_x0(n: usize, dims: EtsDims, scratch: &mut ProfiledEtsScratch) -> Option<()> {
    let d = dims.n_init;
    let m = dims.m;

    if d == 1 {
        let g00 = dot(&scratch.hl, &scratch.hl).ok()?;
        let c0 = dot(&scratch.hl, &scratch.r).ok()?;
        if !g00.is_finite() || !c0.is_finite() {
            return None;
        }
        scratch.x0[0] = if g00 > 0.0 { c0 / g00 } else { 0.0 };
        return scratch.x0[0].is_finite().then_some(());
    }

    scratch.gram_full[0] = dot(&scratch.hl, &scratch.hl).ok()?;
    scratch.rhs[0] = dot(&scratch.hl, &scratch.r).ok()?;

    if dims.has_trend {
        let g01 = dot(&scratch.hl, &scratch.hb).ok()?;
        let g11 = dot(&scratch.hb, &scratch.hb).ok()?;
        scratch.gram_full[1] = g01;
        scratch.gram_full[d] = g01;
        scratch.gram_full[d + 1] = g11;
        scratch.rhs[1] = dot(&scratch.hb, &scratch.r).ok()?;
    }

    if dims.has_seas {
        for k in 0..m {
            let len = n - k;
            scratch.p_l[k] = dot(&scratch.hl[k..], &scratch.hs[..len]).ok()?;
            if dims.has_trend {
                scratch.p_b[k] = dot(&scratch.hb[k..], &scratch.hs[..len]).ok()?;
            }
            scratch.p_r[k] = dot(&scratch.r[k..], &scratch.hs[..len]).ok()?;
        }

        // Exact shift-invariant seasonal Gram block A[j, k] via pure backward addition
        // (zero subtraction cancellation, O(n m) total flops).
        let base_len = n - m + 1;
        for lag in 0..m {
            let mut acc = dot(&scratch.hs[lag..(lag + base_len)], &scratch.hs[..base_len]).ok()?;
            let j_max = m - 1 - lag;
            scratch.a_seas[j_max * m + (j_max + lag)] = acc;
            scratch.a_seas[(j_max + lag) * m + j_max] = acc;
            for j in (0..j_max).rev() {
                let u = n - 1 - (j + lag);
                acc += scratch.hs[u + lag] * scratch.hs[u];
                scratch.a_seas[j * m + (j + lag)] = acc;
                scratch.a_seas[(j + lag) * m + j] = acc;
            }
        }

        let c = if dims.has_trend { 2 } else { 1 };
        let last = m - 1;
        let a_ll = scratch.a_seas[last * m + last];
        for k in 0..(m - 1) {
            let row_k = c + k;
            let glk = scratch.p_l[k] - scratch.p_l[last];
            scratch.gram_full[row_k] = glk;
            scratch.gram_full[row_k * d] = glk;
            if dims.has_trend {
                let gbk = scratch.p_b[k] - scratch.p_b[last];
                scratch.gram_full[d + row_k] = gbk;
                scratch.gram_full[row_k * d + 1] = gbk;
            }
            scratch.rhs[row_k] = scratch.p_r[k] - scratch.p_r[last];
            let a_kl = scratch.a_seas[k * m + last];
            for j in 0..=k {
                let row_j = c + j;
                let val = scratch.a_seas[j * m + k] - scratch.a_seas[j * m + last] - a_kl + a_ll;
                scratch.gram_full[row_k * d + row_j] = val;
                scratch.gram_full[row_j * d + row_k] = val;
            }
        }
    }

    if !scratch.gram_full.iter().all(|v| v.is_finite())
        || !scratch.rhs.iter().all(|v| v.is_finite())
    {
        return None;
    }

    let qr_fallback_pivot = f64::EPSILON.sqrt().sqrt();
    let mut cholesky_ok = true;
    for (i, scale_slot) in scratch.col_scale.iter_mut().enumerate() {
        let dii = scratch.gram_full[i * d + i];
        if !dii.is_finite() || dii <= 0.0 {
            cholesky_ok = false;
            break;
        }
        *scale_slot = dii.sqrt();
    }

    if cholesky_ok {
        let mut p_idx = 0usize;
        for (i, &si) in scratch.col_scale.iter().enumerate() {
            let row_off = i * d;
            for (j, &sj) in scratch.col_scale.iter().take(i + 1).enumerate() {
                scratch.gram_packed[p_idx] = if i == j {
                    1.0
                } else {
                    scratch.gram_full[row_off + j] / (si * sj)
                };
                p_idx += 1;
            }
        }
        if cholesky_packed_lower_in_place(d, &mut scratch.gram_packed).is_ok() {
            let mut min_diag = f64::INFINITY;
            for i in 0..d {
                let diag_i = scratch.gram_packed[i * (i + 1) / 2 + i];
                if diag_i < min_diag {
                    min_diag = diag_i;
                }
            }
            if min_diag >= qr_fallback_pivot {
                for ((x_slot, &rhs_i), &si) in scratch
                    .x0
                    .iter_mut()
                    .zip(scratch.rhs.iter())
                    .zip(scratch.col_scale.iter())
                {
                    *x_slot = rhs_i / si;
                }
                if trsv_packed_lower_in_place(d, &scratch.gram_packed, &mut scratch.x0).is_ok()
                    && trsv_packed_lower_t_in_place(d, &scratch.gram_packed, &mut scratch.x0)
                        .is_ok()
                {
                    for (x_slot, &si) in scratch.x0.iter_mut().zip(scratch.col_scale.iter()) {
                        *x_slot /= si;
                    }
                } else {
                    cholesky_ok = false;
                }
            } else {
                cholesky_ok = false;
            }
        } else {
            cholesky_ok = false;
        }
    }

    if !cholesky_ok {
        let mut z_mat = Mat::<f64>::zeros(n, d);
        for (t, &v) in scratch.hl.iter().enumerate() {
            z_mat[(t, 0)] = v;
        }
        if dims.has_trend {
            for (t, &v) in scratch.hb.iter().enumerate() {
                z_mat[(t, 1)] = v;
            }
        }
        if dims.has_seas {
            let c = if dims.has_trend { 2 } else { 1 };
            let last = m - 1;
            for k in 0..(m - 1) {
                let col = c + k;
                for (u, &v) in scratch.hs[..(n - k)].iter().enumerate() {
                    z_mat[(k + u, col)] = v;
                }
                for (u, &v) in scratch.hs[..(n - last)].iter().enumerate() {
                    z_mat[(last + u, col)] -= v;
                }
            }
        }
        let qr = ColPivQrSolver::factor_equilibrated(z_mat.as_ref()).ok()?;
        let sol = qr.solve_ls(col_ref_from_slice(&scratch.r)).ok()?;
        scratch.x0.copy_from_slice(sol.as_slice());
    }

    scratch.x0.iter().all(|v| v.is_finite()).then_some(())
}

/// Evaluate exact profiled NLL $\tilde{f}(\theta) = \min_{x_0} \text{NLL}(\theta, x_0)$ and,
/// when `grad_out` is `Some`, its exact Golub–Pereyra / Envelope Theorem gradient
/// $\nabla_\theta \tilde{f}(\theta) = \nabla_\theta \text{NLL}(\theta, \hat{x}_0(\theta))$.
fn eval_profiled_additive_core(
    y: &[f64],
    dims: EtsDims,
    theta: &[f64],
    scratch: &mut ProfiledEtsScratch,
    grad_out: Option<&mut [f64]>,
) -> Option<f64> {
    let n = y.len();
    if theta.len() != dims.n_smooth {
        return None;
    }
    let sm = unpack_ets_smooth(dims, theta)?;
    fill_profiled_impulses(y, dims, sm, scratch)?;
    solve_profiled_x0(n, dims, scratch)?;

    let (alpha, beta, gamma, phi) = (sm.alpha, sm.beta, sm.gamma, sm.phi);
    let m = dims.m;
    let mut level = scratch.x0[0];
    let mut trend = if dims.has_trend { scratch.x0[1] } else { 0.0 };
    if dims.has_seas {
        let c = if dims.has_trend { 2 } else { 1 };
        let free = &scratch.x0[c..(c + m - 1)];
        let sum: f64 = free.iter().sum();
        scratch.s_r[..(m - 1)].copy_from_slice(free);
        scratch.s_r[m - 1] = -sum;
    }

    let record_trace = grad_out.is_some();
    let mut sse = NeumaierSum::new();
    let mut s_idx = 0usize;
    for (t, &yt) in y.iter().enumerate() {
        let b_prev = if dims.has_trend { trend } else { 0.0 };
        let s_prev = if dims.has_seas {
            scratch.s_r[s_idx]
        } else {
            0.0
        };
        let lt_bt = level + phi * b_prev;
        let mu = if dims.has_seas { lt_bt + s_prev } else { lt_bt };
        if !mu.is_finite() {
            return None;
        }
        let dt = yt - mu;
        sse.add(dt * dt);
        if record_trace {
            scratch.deltas[t] = dt;
            if dims.is_damped {
                scratch.b_buf[t] = b_prev;
            }
        }
        level = lt_bt + alpha * dt;
        if dims.has_trend {
            trend = phi * b_prev + beta * dt;
        }
        if dims.has_seas {
            scratch.s_r[s_idx] = s_prev + gamma * dt;
            s_idx += 1;
            if s_idx == m {
                s_idx = 0;
            }
        }
    }

    let nf = n as f64;
    let sse_val = sse.sum();
    if !sse_val.is_finite() {
        return None;
    }
    let s2 = (sse_val / nf).max(1e-300);
    let nll = nf * HALF_LN_2PI + 0.5 * nf * (1.0 + s2.ln());
    if !nll.is_finite() {
        return None;
    }

    if let Some(grad) = grad_out {
        if grad.len() != dims.n_smooth {
            return None;
        }
        let w = if sse_val > nf * 1e-300 {
            nf / sse_val
        } else {
            0.0
        };
        let mut lam_l = 0.0_f64;
        let mut lam_b = 0.0_f64;
        if dims.has_seas {
            scratch.lam_s.fill(0.0);
        }
        let mut g_alpha = 0.0_f64;
        let mut g_beta = 0.0_f64;
        let mut g_gamma = 0.0_f64;
        let mut g_phi = 0.0_f64;

        let mut s_idx = if dims.has_seas { (n - 1) % m } else { 0 };
        for t in (0..n).rev() {
            let dt = scratch.deltas[t];
            let ls_out = if dims.has_seas {
                scratch.lam_s[s_idx]
            } else {
                0.0
            };
            g_alpha += lam_l * dt;
            if dims.has_trend {
                g_beta += lam_b * dt;
            }
            if dims.has_seas {
                g_gamma += ls_out * dt;
            }
            let delta_bar = alpha * lam_l + beta * lam_b + gamma * ls_out;
            let mu_bar = -w * dt - delta_bar;
            let a_bar = lam_l + mu_bar;
            if dims.has_seas {
                scratch.lam_s[s_idx] = ls_out + mu_bar;
            }
            lam_l = a_bar;
            if dims.has_trend {
                let ab_sum = a_bar + lam_b;
                if dims.is_damped {
                    g_phi += scratch.b_buf[t] * ab_sum;
                }
                lam_b = phi * ab_sum;
            }
            if dims.has_seas {
                s_idx = if s_idx == 0 { m - 1 } else { s_idx - 1 };
            }
        }

        let mut gpos = 0usize;
        let g_a_tot = g_alpha
            + if dims.has_trend {
                sm.u_beta * g_beta
            } else {
                0.0
            }
            - if dims.has_seas {
                sm.u_gamma * g_gamma
            } else {
                0.0
            };
        grad[gpos] = g_a_tot;
        gpos += 1;
        if dims.has_trend {
            grad[gpos] = alpha * g_beta;
            gpos += 1;
        }
        if dims.has_seas {
            grad[gpos] = (1.0 - alpha) * g_gamma;
            gpos += 1;
        }
        if dims.is_damped {
            grad[gpos] = g_phi;
        }
        if !grad.iter().all(|v| v.is_finite()) {
            return None;
        }
    }

    Some(nll)
}

struct ProfiledEtsObj<'a> {
    y: &'a [f64],
    dims: EtsDims,
    scratch: RefCell<ProfiledEtsScratch>,
}

impl ProfiledEtsObj<'_> {
    fn reconstruct_full_params(&self, theta: &[f64]) -> Option<Vec<f64>> {
        let mut scratch = self.scratch.try_borrow_mut().ok()?;
        eval_profiled_additive_core(self.y, self.dims, theta, &mut scratch, None)?;
        let mut full = Vec::with_capacity(self.dims.total_params());
        full.extend_from_slice(theta);
        full.extend_from_slice(&scratch.x0);
        Some(full)
    }
}

impl ScalarObjective for ProfiledEtsObj<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        let mut scratch = self.scratch.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("ProfiledEtsObj scratch borrow conflict".to_owned())
        })?;
        eval_profiled_additive_core(self.y, self.dims, x, &mut scratch, None).ok_or_else(|| {
            SoError::NumericalInstability("ETS profiled evaluation outside valid domain".to_owned())
        })
    }
}

impl DiffObjective for ProfiledEtsObj<'_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        if grad.len() != x.len() {
            return Err(SoError::DimensionMismatch {
                context: "ProfiledEtsObj::value_and_grad".to_owned(),
                expected: x.len(),
                actual: grad.len(),
            });
        }
        let mut scratch = self.scratch.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("ProfiledEtsObj scratch borrow conflict".to_owned())
        })?;
        eval_profiled_additive_core(self.y, self.dims, x, &mut scratch, Some(grad)).ok_or_else(
            || {
                SoError::NumericalInstability(
                    "ETS profiled gradient outside valid domain".to_owned(),
                )
            },
        )
    }
}

struct FullEtsObj<'a> {
    y: &'a [f64],
    spec: EtsSpec,
    dims: EtsDims,
    scratch: RefCell<EtsFullScratch>,
}

impl ScalarObjective for FullEtsObj<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        let mut scratch = self.scratch.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("FullEtsObj scratch borrow conflict".to_owned())
        })?;
        eval_ets_full_core(self.y, self.spec, self.dims, x, &mut scratch, None).ok_or_else(|| {
            SoError::NumericalInstability("ETS evaluation outside valid state domain".to_owned())
        })
    }
}

impl DiffObjective for FullEtsObj<'_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        if grad.len() != x.len() {
            return Err(SoError::DimensionMismatch {
                context: "FullEtsObj::value_and_grad".to_owned(),
                expected: x.len(),
                actual: grad.len(),
            });
        }
        let mut scratch = self.scratch.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("FullEtsObj scratch borrow conflict".to_owned())
        })?;
        eval_ets_full_core(self.y, self.spec, self.dims, x, &mut scratch, Some(grad)).ok_or_else(
            || {
                SoError::NumericalInstability(
                    "ETS adjoint gradient outside valid state domain".to_owned(),
                )
            },
        )
    }
}

/// Final single-pass ETS evaluation populating in-sample fitted values, residuals, and terminal
/// states once optimization has converged.
fn eval_ets_final(y: &[f64], spec: EtsSpec, dims: EtsDims, params: &[f64]) -> Option<EtsEvalOut> {
    let n = y.len();
    if params.len() != dims.total_params() {
        return None;
    }
    let sm = unpack_ets_smooth(dims, params)?;
    let (alpha, beta, gamma, phi) = (sm.alpha, sm.beta, sm.gamma, sm.phi);
    let m = dims.m;

    let mut pos = dims.n_smooth;
    let mut level = params[pos];
    pos += 1;
    let mut trend = if dims.has_trend {
        let v = params[pos];
        pos += 1;
        v
    } else {
        0.0
    };
    if !level.is_finite() || !trend.is_finite() {
        return None;
    }

    let mut seas = if dims.has_seas {
        let mut s = Vec::with_capacity(m);
        let free = &params[pos..(pos + m - 1)];
        let sum: f64 = free.iter().sum();
        if !sum.is_finite() {
            return None;
        }
        s.extend_from_slice(free);
        match spec.seasonal {
            EtsSeasonal::Additive => s.push(-sum),
            EtsSeasonal::Multiplicative => {
                let last = (m as f64) - sum;
                if !last.is_finite() || last <= 1e-6 {
                    return None;
                }
                s.push(last);
            }
            EtsSeasonal::None => {}
        }
        s
    } else {
        Vec::new()
    };

    let is_mul_err = spec.error == EtsError::Multiplicative;
    let mut fitted = Vec::with_capacity(n);
    let mut residuals = Vec::with_capacity(n);
    let mut sse = NeumaierSum::new();
    let mut sum_log_mu = NeumaierSum::new();
    let mut s_idx = 0usize;

    for &yt in y {
        let b_prev = if dims.has_trend { trend } else { 0.0 };
        let s_prev = if dims.has_seas { seas[s_idx] } else { 0.0 };
        let lt_bt = level + phi * b_prev;
        let mu = match spec.seasonal {
            EtsSeasonal::None => lt_bt,
            EtsSeasonal::Additive => lt_bt + s_prev,
            EtsSeasonal::Multiplicative => lt_bt * s_prev,
        };
        if !mu.is_finite() || (is_mul_err && mu <= 1e-9) {
            return None;
        }

        let add_err = yt - mu;
        let err = if is_mul_err { add_err / mu } else { add_err };
        sse.add(err * err);
        if is_mul_err {
            sum_log_mu.add(mu.ln());
        }
        fitted.push(mu);
        residuals.push(err);

        match spec.seasonal {
            EtsSeasonal::Multiplicative => {
                if s_prev.abs() <= 1e-12 || lt_bt.abs() <= 1e-12 {
                    return None;
                }
                let q = add_err / s_prev;
                let r = add_err / lt_bt;
                level = lt_bt + alpha * q;
                if dims.has_trend {
                    trend = phi * b_prev + beta * q;
                }
                let next_s = s_prev + gamma * r;
                if !next_s.is_finite() || next_s <= 1e-9 {
                    return None;
                }
                seas[s_idx] = next_s;
            }
            EtsSeasonal::Additive => {
                level = lt_bt + alpha * add_err;
                if dims.has_trend {
                    trend = phi * b_prev + beta * add_err;
                }
                seas[s_idx] = s_prev + gamma * add_err;
            }
            EtsSeasonal::None => {
                level = lt_bt + alpha * add_err;
                if dims.has_trend {
                    trend = phi * b_prev + beta * add_err;
                }
            }
        }
        if dims.has_seas {
            s_idx += 1;
            if s_idx == m {
                s_idx = 0;
            }
        }
    }

    let nf = n as f64;
    let sse_val = sse.sum();
    if !sse_val.is_finite() {
        return None;
    }
    let s2 = (sse_val / nf).max(1e-300);
    let mut nll = nf * HALF_LN_2PI + 0.5 * nf * (1.0 + s2.ln());
    if is_mul_err {
        nll += sum_log_mu.sum();
    }
    if !nll.is_finite() {
        return None;
    }

    // Reorder terminal seasonal vector so index 0 corresponds to step h = 1 (i.e. t = n mod m).
    let final_seasonal = if dims.has_seas {
        (0..m).map(|h| seas[(n + h) % m]).collect()
    } else {
        Vec::new()
    };

    Some(EtsEvalOut {
        nll,
        sigma2: s2,
        fitted,
        residuals,
        final_level: level,
        final_trend: trend,
        final_seasonal,
    })
}

struct EtsFitContext {
    y_len: usize,
    spec: EtsSpec,
    dims: EtsDims,
    shift_y: f64,
    shift_y_lo: f64,
    scale_y: f64,
}

fn build_ets_fit_output(ctx: EtsFitContext, p_vec: &[f64], best: EtsEvalOut) -> EtsFit {
    let dims = ctx.dims;
    let scale_y = ctx.scale_y;
    let shift_y = ctx.shift_y;
    let shift_y_lo = ctx.shift_y_lo;

    let mut pos = 0usize;
    let alpha = p_vec[pos];
    pos += 1;
    let beta = if dims.has_trend {
        let u_beta = p_vec[pos];
        pos += 1;
        Some(alpha * u_beta)
    } else {
        None
    };
    let gamma = if dims.has_seas {
        let u_gamma = p_vec[pos];
        pos += 1;
        Some((1.0 - alpha) * u_gamma)
    } else {
        None
    };
    let phi = if dims.is_damped {
        let v = p_vec[pos];
        pos += 1;
        Some(v)
    } else {
        None
    };
    let init_level = (p_vec[pos] * scale_y + shift_y_lo) + shift_y;
    pos += 1;
    let init_trend = if dims.has_trend {
        let v = p_vec[pos] * scale_y;
        pos += 1;
        Some(v)
    } else {
        None
    };
    let init_seasonal = if dims.has_seas {
        let mut s = p_vec[pos..(pos + dims.m - 1)].to_vec();
        match ctx.spec.seasonal {
            EtsSeasonal::Additive => {
                s.push(-s.iter().sum::<f64>());
                for v in &mut s {
                    *v *= scale_y;
                }
            }
            EtsSeasonal::Multiplicative => s.push((dims.m as f64) - s.iter().sum::<f64>()),
            EtsSeasonal::None => {}
        }
        Some(s)
    } else {
        None
    };

    let sigma2 = match ctx.spec.error {
        EtsError::Additive => best.sigma2 * scale_y * scale_y,
        EtsError::Multiplicative => best.sigma2,
    };
    let fitted: Vec<f64> = best
        .fitted
        .iter()
        .map(|&v| (v * scale_y + shift_y_lo) + shift_y)
        .collect();
    let residuals: Vec<f64> = match ctx.spec.error {
        EtsError::Additive => best.residuals.iter().map(|&v| v * scale_y).collect(),
        EtsError::Multiplicative => best.residuals,
    };
    let final_level = (best.final_level * scale_y + shift_y_lo) + shift_y;
    let final_trend = best.final_trend * scale_y;
    let final_seasonal = match ctx.spec.seasonal {
        EtsSeasonal::Additive => best.final_seasonal.iter().map(|&v| v * scale_y).collect(),
        EtsSeasonal::Multiplicative | EtsSeasonal::None => best.final_seasonal,
    };

    let ll = -best.nll - (ctx.y_len as f64) * scale_y.ln();
    let k_params = p_vec.len() + 1;
    let (aic, aicc, bic) = info_criteria(ll, k_params, ctx.y_len);

    EtsFit {
        spec: ctx.spec,
        alpha,
        beta,
        gamma,
        phi,
        sigma2,
        init_level,
        init_trend,
        init_seasonal,
        fitted,
        residuals,
        final_level,
        final_trend,
        final_seasonal,
        log_likelihood: ll,
        aic,
        aicc,
        bic,
        n_obs: ctx.y_len,
    }
}

fn ets_smooth_bounds(dims: EtsDims) -> Vec<(Option<f64>, Option<f64>)> {
    let mut bounds_vec = Vec::with_capacity(dims.n_smooth);
    // alpha in [1e-4, 0.9999]
    bounds_vec.push((Some(1e-4), Some(0.9999)));
    // u_beta in [1e-5, 0.9999] where beta = alpha * u_beta
    if dims.has_trend {
        bounds_vec.push((Some(1e-5), Some(0.9999)));
    }
    // u_gamma in [1e-5, 0.9999] where gamma = (1 - alpha) * u_gamma
    if dims.has_seas {
        bounds_vec.push((Some(1e-5), Some(0.9999)));
    }
    // phi in [0.80, 0.98]
    if dims.is_damped {
        bounds_vec.push((Some(0.80), Some(0.98)));
    }
    bounds_vec
}

fn ets_lbfgs_config(config: &EtsConfig) -> LbfgsConfig {
    LbfgsConfig {
        optim: OptimConfig {
            max_iter: config.max_iter.max(20),
            grad_tol: 1e-6,
            f_tol: 1e-11,
            x_tol: 1e-11,
        },
        ..LbfgsConfig::default()
    }
}

/// Exact Golub–Pereyra profiled MLE for linear-state additive-error ETS (`ANN`, `AAN`, `AAdN`,
/// `ANA`, `AAA`, `AAdA`): reduces optimization to 1D–4D smoothing space with shift+scale
/// equilibration and exact Envelope Theorem adjoint gradients.
fn fit_ets_profiled_additive(
    y: &[f64],
    spec: EtsSpec,
    dims: EtsDims,
    config: &EtsConfig,
) -> SoResult<EtsFit> {
    // Exact mean centering + power-of-two equilibration for full shift & scale invariance.
    let parts = accurate_mean_and_residuals(y)?;
    let shift_y = parts.mean;
    let shift_y_lo = parts.mean_lo;
    let rms_y = l2_norm(&parts.residuals) / (y.len() as f64).sqrt();
    let scale_y = exact_pow2_scale(rms_y);
    let y_scaled: Vec<f64> = parts.residuals.iter().map(|&v| v / scale_y).collect();
    let y_opt: &[f64] = &y_scaled;

    let obj = ProfiledEtsObj {
        y: y_opt,
        dims,
        scratch: RefCell::new(ProfiledEtsScratch::new(y_opt.len(), dims)?),
    };
    let bounds = Bounds::new(ets_smooth_bounds(dims))?;
    let lbfgs_cfg = ets_lbfgs_config(config);

    let make_theta = |a: f64, ub: f64, ug: f64, ph: f64| -> Vec<f64> {
        let mut v = Vec::with_capacity(dims.n_smooth);
        v.push(a);
        if dims.has_trend {
            v.push(ub);
        }
        if dims.has_seas {
            v.push(ug);
        }
        if dims.is_damped {
            v.push(ph);
        }
        v
    };

    let mut candidates = vec![
        make_theta(0.005, 0.01, 0.01, 0.95),
        make_theta(0.1, 0.1, 0.1, 0.92),
        make_theta(0.2, 0.25, 0.125, 0.92),
        make_theta(0.55, 0.1, 0.1, 0.85),
    ];
    if dims.is_damped {
        candidates.push(make_theta(0.2, 0.25, 0.125, 0.97));
        candidates.push(make_theta(0.8, 0.05, 0.05, 0.85));
    } else if !dims.has_trend && !dims.has_seas {
        candidates.push(make_theta(0.85, 0.0, 0.0, 1.0));
    } else if dims.has_seas {
        candidates.push(make_theta(0.3, 0.1, 0.2, 0.92));
    }

    let mut scored: Vec<(f64, Vec<f64>)> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        if let Ok(nll) = obj.value(&cand)
            && nll.is_finite()
        {
            scored.push((nll, cand));
        }
    }
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut starts: Vec<Vec<f64>> = Vec::with_capacity(2);
    if let Some((_, first)) = scored.first() {
        starts.push(first.clone());
        for (_, cand) in scored.iter().skip(1) {
            let dist_sq: f64 = first
                .iter()
                .zip(cand.iter())
                .map(|(&a, &b)| {
                    let diff = a - b;
                    diff * diff
                })
                .sum();
            if dist_sq > 0.01 {
                starts.push(cand.clone());
                break;
            }
        }
    }

    let mut best: Option<(f64, Vec<f64>)> = scored.first().map(|(nll, th)| (*nll, th.clone()));
    for start in &starts {
        if let Ok(opt) = minimize_lbfgs_b(&obj, start, &bounds, &lbfgs_cfg)
            && opt.value.is_finite()
        {
            let replace = match &best {
                Some((cur_nll, _)) => opt.value < *cur_nll,
                None => true,
            };
            if replace {
                best = Some((opt.value, opt.x));
            }
        }
    }

    let (_, best_theta) = best.ok_or_else(|| {
        SoError::NumericalInstability(
            "EtsModel::fit failed to evaluate valid additive state recursion".to_owned(),
        )
    })?;
    let p_vec = obj.reconstruct_full_params(&best_theta).ok_or_else(|| {
        SoError::NumericalInstability(
            "EtsModel::fit failed to reconstruct optimal additive initial states".to_owned(),
        )
    })?;
    let eval_out = eval_ets_final(y_opt, spec, dims, &p_vec).ok_or_else(|| {
        SoError::NumericalInstability(
            "EtsModel::fit failed to evaluate final additive state trajectory".to_owned(),
        )
    })?;

    Ok(build_ets_fit_output(
        EtsFitContext {
            y_len: y.len(),
            spec,
            dims,
            shift_y,
            shift_y_lo,
            scale_y,
        },
        &p_vec,
        eval_out,
    ))
}

/// Exact full-space adjoint L-BFGS-B MLE for multiplicative-error or multiplicative-seasonal ETS.
fn fit_ets_full_adjoint(
    y: &[f64],
    spec: EtsSpec,
    dims: EtsDims,
    config: &EtsConfig,
) -> SoResult<EtsFit> {
    let m = dims.m;
    let rms_y = l2_norm(y) / (y.len() as f64).sqrt();
    let scale_y = exact_pow2_scale(rms_y);
    let y_scaled: Vec<f64> = y.iter().map(|&v| v / scale_y).collect();
    let y_opt: &[f64] = &y_scaled;

    // Heuristic initialization of (l0, b0, s0..s_{m-2}).
    let (l0_raw, b0_init, s0_raw) = if dims.has_seas {
        let dec_kind = match spec.seasonal {
            EtsSeasonal::Multiplicative => DecomposeKind::Multiplicative,
            _ => DecomposeKind::Additive,
        };
        let s_vec = if let Ok(dec) = classical_decompose(y_opt, m, dec_kind) {
            dec.seasonal[..m].to_vec()
        } else if dec_kind == DecomposeKind::Multiplicative {
            vec![1.0; m]
        } else {
            vec![0.0; m]
        };
        let first_mean = mean_slice(&y_opt[..m]);
        let second_mean = mean_slice(&y_opt[m..(2 * m)]);
        let b0 = (second_mean - first_mean) / (m as f64);
        (first_mean, b0, s_vec)
    } else {
        let k_init = y_opt.len().min(10);
        let x_lin = Mat::from_fn(
            k_init,
            2,
            |i, col| if col == 0 { 1.0 } else { (i + 1) as f64 },
        );
        match OlsModel::fit(x_lin.as_ref(), &y_opt[..k_init], None) {
            Ok(fit) => (fit.coefficients[0], fit.coefficients[1], Vec::new()),
            Err(_) => (y_opt[0], 0.0, Vec::new()),
        }
    };

    let l0_init = l0_raw.max(1e-4);
    let s0_init = if spec.seasonal == EtsSeasonal::Multiplicative {
        let mut sv: Vec<f64> = s0_raw
            .iter()
            .take(m)
            .map(|&v| {
                if v.is_finite() {
                    v.clamp(0.05, 10.0)
                } else {
                    1.0
                }
            })
            .collect();
        let sum: f64 = sv.iter().sum();
        if sum.is_finite() && sum > 0.0 {
            let factor = (m as f64) / sum;
            for v in &mut sv {
                *v *= factor;
            }
            let free_sum: f64 = sv[..(m - 1)].iter().sum();
            let last = (m as f64) - free_sum;
            if sv[..(m - 1)].iter().all(|&v| (1e-4..=10.0).contains(&v)) && last > 1e-4 {
                sv
            } else {
                vec![1.0; m]
            }
        } else {
            vec![1.0; m]
        }
    } else {
        s0_raw
    };

    let mut x0 = Vec::with_capacity(dims.total_params());
    let mut bounds_vec = ets_smooth_bounds(dims);
    x0.push(0.2);
    if dims.has_trend {
        x0.push(0.25);
    }
    if dims.has_seas {
        x0.push(0.125);
    }
    if dims.is_damped {
        x0.push(0.92);
    }
    x0.push(l0_init);
    bounds_vec.push((Some(1e-6), None));
    if dims.has_trend {
        x0.push(b0_init);
        bounds_vec.push((None, None));
    }
    if dims.has_seas {
        for &sv in s0_init.iter().take(m - 1) {
            if spec.seasonal == EtsSeasonal::Multiplicative {
                x0.push(sv);
                bounds_vec.push((Some(1e-4), Some(10.0)));
            } else {
                x0.push(sv);
                bounds_vec.push((None, None));
            }
        }
    }

    let obj = FullEtsObj {
        y: y_opt,
        spec,
        dims,
        scratch: RefCell::new(EtsFullScratch::new(y_opt.len(), spec, dims)),
    };
    let bounds = Bounds::new(bounds_vec)?;
    let lbfgs_cfg = ets_lbfgs_config(config);

    let mut candidates = vec![x0.clone()];
    let mut s_low_opt: Option<Vec<f64>> = None;
    if dims.has_trend || dims.has_seas {
        let mut s1 = x0.clone();
        s1[0] = 0.1;
        let mut idx = 1usize;
        if dims.has_trend {
            s1[idx] = 0.1;
            idx += 1;
        }
        if dims.has_seas {
            s1[idx] = 0.1;
        }
        candidates.push(s1);

        let mut s_low = x0.clone();
        s_low[0] = 0.005;
        let mut idx_low = 1usize;
        if dims.has_trend {
            s_low[idx_low] = 0.01;
            idx_low += 1;
        }
        if dims.has_seas {
            s_low[idx_low] = 0.01;
            idx_low += 1;
        }
        if dims.is_damped {
            idx_low += 1;
        }
        if !dims.has_seas {
            let x_full = Mat::from_fn(
                y_opt.len(),
                2,
                |i, col| if col == 0 { 1.0 } else { (i + 1) as f64 },
            );
            if let Ok(fit) = OlsModel::fit(x_full.as_ref(), y_opt, None) {
                s_low[idx_low] = fit.coefficients[0].max(1e-4);
                s_low[idx_low + 1] = fit.coefficients[1];
            }
        }
        s_low_opt = Some(s_low.clone());
        candidates.push(s_low);
    }
    if dims.has_seas {
        let mut s2 = x0.clone();
        s2[0] = 0.3;
        let mut idx = 1usize;
        if dims.has_trend {
            s2[idx] = 0.1;
            idx += 1;
        }
        s2[idx] = 0.2;
        candidates.push(s2);
    }

    let mut scored: Vec<(f64, Vec<f64>)> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        if let Ok(nll) = obj.value(&cand)
            && nll.is_finite()
        {
            scored.push((nll, cand));
        }
    }

    // Safe strictly positive fallback start if heuristic slope drove trial states non-positive.
    if scored.is_empty() {
        let mut safe = Vec::with_capacity(dims.total_params());
        safe.push(0.1);
        if dims.has_trend {
            safe.push(0.01);
        }
        if dims.has_seas {
            safe.push(0.01);
        }
        if dims.is_damped {
            safe.push(0.92);
        }
        safe.push(mean_slice(y_opt).max(1e-4));
        if dims.has_trend {
            safe.push(0.0);
        }
        if dims.has_seas {
            let fill = if spec.seasonal == EtsSeasonal::Multiplicative {
                1.0
            } else {
                0.0
            };
            for _ in 0..(m - 1) {
                safe.push(fill);
            }
        }
        if let Ok(nll) = obj.value(&safe)
            && nll.is_finite()
        {
            scored.push((nll, safe));
        }
    }
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));

    let smooth_dist_sq = |a: &[f64], b: &[f64]| -> f64 {
        a[..dims.n_smooth]
            .iter()
            .zip(b[..dims.n_smooth].iter())
            .map(|(&u, &v)| {
                let d = u - v;
                d * d
            })
            .sum()
    };

    let mut starts: Vec<Vec<f64>> = Vec::with_capacity(3);
    if let Some((_, first)) = scored.first() {
        starts.push(first.clone());
        for (_, cand) in scored.iter().skip(1) {
            if smooth_dist_sq(first, cand) > 0.01 {
                starts.push(cand.clone());
                break;
            }
        }
        if let Some(ref s_low) = s_low_opt
            && obj.value(s_low).is_ok()
            && starts.iter().all(|s| smooth_dist_sq(s, s_low) > 0.01)
        {
            starts.push(s_low.clone());
        }
    }

    let mut best: Option<(f64, Vec<f64>)> = scored.first().map(|(nll, p)| (*nll, p.clone()));
    for start in &starts {
        if let Ok(opt) = minimize_lbfgs_b(&obj, start, &bounds, &lbfgs_cfg)
            && opt.value.is_finite()
        {
            let replace = match &best {
                Some((cur_nll, _)) => opt.value < *cur_nll,
                None => true,
            };
            if replace {
                best = Some((opt.value, opt.x));
            }
        }
    }

    let (_, p_vec) = best.ok_or_else(|| {
        SoError::NumericalInstability(
            "EtsModel::fit failed to evaluate valid state recursion".to_owned(),
        )
    })?;
    let eval_out = eval_ets_final(y_opt, spec, dims, &p_vec).ok_or_else(|| {
        SoError::NumericalInstability(
            "EtsModel::fit failed to evaluate final state trajectory".to_owned(),
        )
    })?;

    Ok(build_ets_fit_output(
        EtsFitContext {
            y_len: y.len(),
            spec,
            dims,
            shift_y: 0.0,
            shift_y_lo: 0.0,
            scale_y,
        },
        &p_vec,
        eval_out,
    ))
}

/// Innovation state-space Exponential Smoothing (ETS / Holt–Winters) estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct EtsModel;

impl EtsModel {
    /// Fit an `ETS(Error, Trend, Seasonal)` model via exact Gaussian profile MLE (`minimize_lbfgs_b`).
    ///
    /// Linear-state additive-error models (`ANN`, `AAN`, `AAdN`, `ANA`, `AAA`, `AAdA`) use exact
    /// Golub–Pereyra variable projection (eliminating all initial states via linear least squares
    /// and optimizing only the 1–4 smoothing parameters with exact Envelope Theorem adjoint
    /// gradients); multiplicative models use exact single-pass reverse-mode adjoint gradients.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are non-finite, non-positive for multiplicative specs,
    /// `seasonal != None` without `period >= 2`, or `y` is too short.
    pub fn fit(y: &[f64], spec: EtsSpec, config: &EtsConfig) -> SoResult<EtsFit> {
        let has_seas = spec.seasonal != EtsSeasonal::None;
        let m = if has_seas {
            let p = spec.period.ok_or_else(|| {
                SoError::InvalidInput(
                    "EtsSpec with seasonal component requires period = Some(m >= 2)".to_owned(),
                )
            })?;
            if p < 2 {
                return Err(SoError::InvalidInput(format!(
                    "EtsSpec::period must be >= 2, got {p}"
                )));
            }
            p
        } else {
            1
        };
        let min_len = if has_seas { (2 * m).max(6) } else { 4 };
        validate_series("EtsModel::fit", y, min_len)?;

        if (spec.error == EtsError::Multiplicative || spec.seasonal == EtsSeasonal::Multiplicative)
            && y.iter().any(|&v| v <= 0.0)
        {
            return Err(SoError::InvalidInput(
                "multiplicative ETS requires strictly positive observations".to_owned(),
            ));
        }

        let dims = EtsDims::new(spec, m);
        if spec.error == EtsError::Additive && spec.seasonal != EtsSeasonal::Multiplicative {
            fit_ets_profiled_additive(y, spec, dims, config)
        } else {
            fit_ets_full_adjoint(y, spec, dims, config)
        }
    }
}

impl EtsFit {
    /// Generate multi-step-ahead point forecasts and prediction intervals for `steps` horizons.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `steps == 0` or `alpha` is outside `(0, 1)`.
    pub fn forecast(&self, steps: usize, alpha: f64) -> SoResult<ForecastResult> {
        if steps == 0 {
            return Err(SoError::InvalidInput(
                "EtsFit::forecast requires steps >= 1".to_owned(),
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "EtsFit::forecast requires alpha in (0, 1), got {alpha}"
            )));
        }

        let has_trend = self.spec.trend != EtsTrend::None;
        let has_seas = self.spec.seasonal != EtsSeasonal::None;
        let m = if has_seas {
            self.final_seasonal.len().max(1)
        } else {
            1
        };
        let phi = self.phi.unwrap_or(1.0);
        let beta = self.beta.unwrap_or(0.0);
        let gamma = self.gamma.unwrap_or(0.0);

        let mut mean = Vec::with_capacity(steps);
        let mut std_errors = Vec::with_capacity(steps);
        let mut lower = Vec::with_capacity(steps);
        let mut upper = Vec::with_capacity(steps);
        let z_crit = norm_ppf(1.0 - 0.5 * alpha);

        let mut phi_sum = 0.0_f64;
        let mut phi_pow = 1.0_f64;
        let mut cum_c2 = 0.0_f64;

        for h in 1..=steps {
            phi_pow *= phi;
            phi_sum += phi_pow;
            let base = if has_trend {
                self.final_level + phi_sum * self.final_trend
            } else {
                self.final_level
            };
            let s_val = if has_seas {
                self.final_seasonal[(h - 1) % m]
            } else {
                0.0
            };
            let mh = match self.spec.seasonal {
                EtsSeasonal::None => base,
                EtsSeasonal::Additive => base + s_val,
                EtsSeasonal::Multiplicative => base * s_val,
            };

            // Exact Hyndman et al. (2008) Ch. 6 Class-1 forecast variance weights c_j.
            let se = if self.spec.error == EtsError::Additive
                && self.spec.seasonal != EtsSeasonal::Multiplicative
            {
                if h > 1 {
                    let j = h - 1;
                    let d_j = if j.is_multiple_of(m) && has_seas {
                        1.0
                    } else {
                        0.0
                    };
                    let b_weight = if has_trend {
                        if (phi - 1.0).abs() < 1e-12 {
                            beta * (j as f64)
                        } else {
                            beta * phi * (1.0 - phi.powi(j as i32)) / (1.0 - phi)
                        }
                    } else {
                        0.0
                    };
                    let cj = self.alpha + b_weight + d_j * gamma;
                    cum_c2 += cj * cj;
                }
                (self.sigma2 * (1.0 + cum_c2)).sqrt()
            } else {
                // First-order multiplicative variance growth approximation.
                let step_var =
                    self.sigma2 * mh * mh * (1.0 + (h - 1) as f64 * self.alpha * self.alpha);
                step_var.max(0.0).sqrt()
            };

            mean.push(mh);
            std_errors.push(se);
            lower.push(mh - z_crit * se);
            upper.push(mh + z_crit * se);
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

// ============================================================================
// Theta Forecasting Model (Assimakopoulos & Nikolopoulos 2000; Hyndman & Billah 2003)
// ============================================================================

/// Fitted Theta model returned by [`ThetaModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThetaFit {
    /// Optimal Simple Exponential Smoothing parameter $\hat{\alpha} \in (0, 1)$.
    pub alpha: f64,
    /// Estimated linear drift slope $b_0$.
    pub b0: f64,
    /// Terminal SES level $\ell_n$.
    pub final_level: f64,
    /// Residual variance $\hat{\sigma}^2$ on deseasonalized scale.
    pub sigma2: f64,
    /// Seasonal period (`1` if non-seasonal).
    pub period: usize,
    /// Seasonal multiplicative/additive cycle indices (empty if non-seasonal).
    pub seasonal_cycle: Vec<f64>,
    /// Whether multiplicative seasonal adjustment was used.
    pub multiplicative_seasonal: bool,
    /// Sample size $n$.
    pub n_obs: usize,
}

/// Theta forecasting method (Hyndman & Billah 2003 exact SES-with-drift formulation,
/// matching `statsmodels.tsa.forecasting.theta.ThetaModel`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ThetaModel;

impl ThetaModel {
    /// Fit a Theta model to `y` with optional seasonal `period` (`period <= 1` disables seasonality).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `y` is non-finite or has fewer than 4 observations (or `< 2 * period`).
    pub fn fit(y: &[f64], period: usize) -> SoResult<ThetaFit> {
        let min_len = if period > 1 { (2 * period).max(6) } else { 4 };
        validate_series("ThetaModel::fit", y, min_len)?;
        let n = y.len();

        let (deseas, seasonal_cycle, mult_seas) = if period > 1 {
            let mult = y.iter().all(|&v| v > 0.0);
            let kind = if mult {
                DecomposeKind::Multiplicative
            } else {
                DecomposeKind::Additive
            };
            let dec = classical_decompose(y, period, kind)?;
            let cycle = dec.seasonal[..period].to_vec();
            let adj: Vec<f64> = y
                .iter()
                .enumerate()
                .map(|(t, &v)| {
                    if mult {
                        v / cycle[t % period]
                    } else {
                        v - cycle[t % period]
                    }
                })
                .collect();
            (adj, cycle, mult)
        } else {
            (y.to_vec(), Vec::new(), false)
        };

        // Estimate linear trend slope b0 via OLS of deseasonalized series on [1, t].
        let x_t = Mat::from_fn(n, 2, |t, col| if col == 0 { 1.0 } else { t as f64 });
        let lin_fit = OlsModel::fit(x_t.as_ref(), &deseas, None)?;
        let b0 = lin_fit.coefficients[1];

        // Optimize SES smoothing parameter alpha in (1e-4, 0.9999) via Brent 1D minimization.
        let ses_sse = |a: f64| -> f64 {
            let mut l = deseas[0];
            let mut sse = 0.0_f64;
            for &yt in deseas.iter().skip(1) {
                let err = yt - l;
                sse += err * err;
                l = a * yt + (1.0 - a) * l;
            }
            sse
        };
        let (alpha, best_sse) = brent_min(ses_sse, 1e-4, 0.9999, 1e-9, 200)?;

        let mut level = deseas[0];
        for &yt in deseas.iter().skip(1) {
            level = alpha * yt + (1.0 - alpha) * level;
        }
        let sigma2 = best_sse / ((n - 1).max(1) as f64);

        Ok(ThetaFit {
            alpha,
            b0,
            final_level: level,
            sigma2,
            period: period.max(1),
            seasonal_cycle,
            multiplicative_seasonal: mult_seas,
            n_obs: n,
        })
    }
}

impl ThetaFit {
    /// Generate $h$-step-ahead Theta forecasts and prediction intervals at level `1 - alpha`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `steps == 0` or `alpha` is outside `(0, 1)`.
    pub fn forecast(&self, steps: usize, alpha: f64) -> SoResult<ForecastResult> {
        if steps == 0 {
            return Err(SoError::InvalidInput(
                "ThetaFit::forecast requires steps >= 1".to_owned(),
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "ThetaFit::forecast requires alpha in (0, 1), got {alpha}"
            )));
        }

        let z_crit = norm_ppf(1.0 - 0.5 * alpha);
        let drift_const = (1.0 - (1.0 - self.alpha).powi(self.n_obs as i32)) / self.alpha;

        let mut mean = Vec::with_capacity(steps);
        let mut std_errors = Vec::with_capacity(steps);
        let mut lower = Vec::with_capacity(steps);
        let mut upper = Vec::with_capacity(steps);

        for h in 1..=steps {
            let hf = h as f64;
            let base = self.final_level + 0.5 * self.b0 * (hf - 1.0 + drift_const);
            let se_base = (self.sigma2 * (1.0 + (hf - 1.0) * self.alpha * self.alpha)).sqrt();

            let (mh, seh) = if self.period > 1 && !self.seasonal_cycle.is_empty() {
                let s = self.seasonal_cycle[(self.n_obs + h - 1) % self.period];
                if self.multiplicative_seasonal {
                    (base * s, se_base * s.abs())
                } else {
                    (base + s, se_base)
                }
            } else {
                (base, se_base)
            };

            mean.push(mh);
            std_errors.push(seh);
            lower.push(mh - z_crit * seh);
            upper.push(mh + z_crit * seh);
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

#[cfg(test)]
mod ets_tests {
    use std::f64::consts::PI;

    use so_core::SoRng;

    use super::*;

    /// Independent textbook Hyndman et al. (2008) Table 2.2 ETS Gaussian profile NLL.
    /// Shares zero recursion, shift-invariance, or adjoint helpers with the optimized solver.
    fn ref_ets_nll(y: &[f64], spec: EtsSpec, params: &[f64]) -> Option<f64> {
        let n = y.len();
        let has_trend = spec.trend != EtsTrend::None;
        let is_damped = spec.trend == EtsTrend::AdditiveDamped;
        let has_seas = spec.seasonal != EtsSeasonal::None;
        let m = if has_seas { spec.period? } else { 1 };

        let mut p = 0usize;
        let alpha = params[p];
        p += 1;
        let beta = if has_trend {
            let ub = params[p];
            p += 1;
            alpha * ub
        } else {
            0.0
        };
        let gamma = if has_seas {
            let ug = params[p];
            p += 1;
            (1.0 - alpha) * ug
        } else {
            0.0
        };
        let phi = if is_damped {
            let v = params[p];
            p += 1;
            v
        } else {
            1.0
        };
        let mut l = params[p];
        p += 1;
        let mut b = if has_trend {
            let v = params[p];
            p += 1;
            v
        } else {
            0.0
        };
        let mut s = if has_seas {
            let mut sv = params[p..(p + m - 1)].to_vec();
            let sum: f64 = sv.iter().sum();
            match spec.seasonal {
                EtsSeasonal::Additive => sv.push(-sum),
                EtsSeasonal::Multiplicative => {
                    let last = (m as f64) - sum;
                    if last <= 1e-6 {
                        return None;
                    }
                    sv.push(last);
                }
                EtsSeasonal::None => {}
            }
            sv
        } else {
            Vec::new()
        };

        let mut sse = 0.0_f64;
        let mut sum_log_mu = 0.0_f64;
        for (t, &yt) in y.iter().enumerate() {
            let lt_bt = l + phi * b;
            let st = if has_seas { s[t % m] } else { 0.0 };
            let mu = match spec.seasonal {
                EtsSeasonal::None => lt_bt,
                EtsSeasonal::Additive => lt_bt + st,
                EtsSeasonal::Multiplicative => lt_bt * st,
            };
            if !mu.is_finite() || (spec.error == EtsError::Multiplicative && mu <= 1e-9) {
                return None;
            }
            let diff = yt - mu;
            let err = match spec.error {
                EtsError::Additive => diff,
                EtsError::Multiplicative => diff / mu,
            };
            sse += err * err;
            if spec.error == EtsError::Multiplicative {
                sum_log_mu += mu.abs().ln();
            }
            match spec.seasonal {
                EtsSeasonal::Multiplicative => {
                    if st.abs() <= 1e-12 || lt_bt.abs() <= 1e-12 {
                        return None;
                    }
                    l = lt_bt + alpha * diff / st;
                    if has_trend {
                        b = phi * b + beta * diff / st;
                    }
                    let ns = st + gamma * diff / lt_bt;
                    if ns <= 1e-9 {
                        return None;
                    }
                    s[t % m] = ns;
                }
                EtsSeasonal::Additive => {
                    l = lt_bt + alpha * diff;
                    if has_trend {
                        b = phi * b + beta * diff;
                    }
                    s[t % m] = st + gamma * diff;
                }
                EtsSeasonal::None => {
                    l = lt_bt + alpha * diff;
                    if has_trend {
                        b = phi * b + beta * diff;
                    }
                }
            }
        }
        let nf = n as f64;
        let s2 = (sse / nf).max(1e-300);
        let mut nll = 0.5 * nf * ((2.0 * PI).ln() + 1.0 + s2.ln());
        if spec.error == EtsError::Multiplicative {
            nll += sum_log_mu;
        }
        nll.is_finite().then_some(nll)
    }

    /// Independent textbook ETS multi-step point forecast from raw `params`.
    fn ref_ets_forecast(
        y: &[f64],
        spec: EtsSpec,
        params: &[f64],
        steps: usize,
    ) -> Option<Vec<f64>> {
        let n = y.len();
        let has_trend = spec.trend != EtsTrend::None;
        let is_damped = spec.trend == EtsTrend::AdditiveDamped;
        let has_seas = spec.seasonal != EtsSeasonal::None;
        let m = if has_seas { spec.period? } else { 1 };

        let mut p = 0usize;
        let alpha = params[p];
        p += 1;
        let beta = if has_trend {
            let ub = params[p];
            p += 1;
            alpha * ub
        } else {
            0.0
        };
        let gamma = if has_seas {
            let ug = params[p];
            p += 1;
            (1.0 - alpha) * ug
        } else {
            0.0
        };
        let phi = if is_damped {
            let v = params[p];
            p += 1;
            v
        } else {
            1.0
        };
        let mut l = params[p];
        p += 1;
        let mut b = if has_trend {
            let v = params[p];
            p += 1;
            v
        } else {
            0.0
        };
        let mut s = if has_seas {
            let mut sv = params[p..(p + m - 1)].to_vec();
            let sum: f64 = sv.iter().sum();
            match spec.seasonal {
                EtsSeasonal::Additive => sv.push(-sum),
                EtsSeasonal::Multiplicative => sv.push((m as f64) - sum),
                EtsSeasonal::None => {}
            }
            sv
        } else {
            Vec::new()
        };

        for (t, &yt) in y.iter().enumerate() {
            let lt_bt = l + phi * b;
            let st = if has_seas { s[t % m] } else { 0.0 };
            let mu = match spec.seasonal {
                EtsSeasonal::None => lt_bt,
                EtsSeasonal::Additive => lt_bt + st,
                EtsSeasonal::Multiplicative => lt_bt * st,
            };
            let diff = yt - mu;
            match spec.seasonal {
                EtsSeasonal::Multiplicative => {
                    l = lt_bt + alpha * diff / st;
                    if has_trend {
                        b = phi * b + beta * diff / st;
                    }
                    s[t % m] = st + gamma * diff / lt_bt;
                }
                EtsSeasonal::Additive => {
                    l = lt_bt + alpha * diff;
                    if has_trend {
                        b = phi * b + beta * diff;
                    }
                    s[t % m] = st + gamma * diff;
                }
                EtsSeasonal::None => {
                    l = lt_bt + alpha * diff;
                    if has_trend {
                        b = phi * b + beta * diff;
                    }
                }
            }
        }

        let mut phi_sum = 0.0_f64;
        let mut phi_pow = 1.0_f64;
        let mut out = Vec::with_capacity(steps);
        for h in 0..steps {
            phi_pow *= phi;
            phi_sum += phi_pow;
            let base = if has_trend { l + phi_sum * b } else { l };
            let sh = if has_seas { s[(n + h) % m] } else { 0.0 };
            out.push(match spec.seasonal {
                EtsSeasonal::None => base,
                EtsSeasonal::Additive => base + sh,
                EtsSeasonal::Multiplicative => base * sh,
            });
        }
        Some(out)
    }

    /// Independent textbook profiled NLL for additive linear-state ETS built by explicitly
    /// running the naive state recursion per unit initial-state basis column and solving via QR.
    fn ref_profiled_additive_nll(y: &[f64], spec: EtsSpec, theta: &[f64]) -> f64 {
        let n = y.len();
        let has_trend = spec.trend != EtsTrend::None;
        let is_damped = spec.trend == EtsTrend::AdditiveDamped;
        let has_seas = spec.seasonal != EtsSeasonal::None;
        let m = if has_seas { spec.period.unwrap() } else { 1 };
        let d = 1 + usize::from(has_trend) + if has_seas { m - 1 } else { 0 };

        let mut idx = 0usize;
        let alpha = theta[idx];
        idx += 1;
        let beta = if has_trend {
            let ub = theta[idx];
            idx += 1;
            alpha * ub
        } else {
            0.0
        };
        let gamma = if has_seas {
            let ug = theta[idx];
            idx += 1;
            (1.0 - alpha) * ug
        } else {
            0.0
        };
        let phi = if is_damped { theta[idx] } else { 1.0 };

        let run_mu = |obs: &[f64], init: &[f64]| -> Vec<f64> {
            let mut l = init[0];
            let mut b = if has_trend { init[1] } else { 0.0 };
            let mut s = if has_seas {
                let c = 1 + usize::from(has_trend);
                let mut sv = init[c..(c + m - 1)].to_vec();
                sv.push(-sv.iter().sum::<f64>());
                sv
            } else {
                Vec::new()
            };
            let mut out = Vec::with_capacity(n);
            for (t, &yt) in obs.iter().enumerate() {
                let lt_bt = l + phi * b;
                let mu = if has_seas { lt_bt + s[t % m] } else { lt_bt };
                let err = yt - mu;
                out.push(mu);
                l = lt_bt + alpha * err;
                if has_trend {
                    b = phi * b + beta * err;
                }
                if has_seas {
                    s[t % m] += gamma * err;
                }
            }
            out
        };

        let zeros_y = vec![0.0; n];
        let zero_init = vec![0.0; d];
        let mu0 = run_mu(y, &zero_init);
        let r: Vec<f64> = y.iter().zip(mu0.iter()).map(|(&yi, &mi)| yi - mi).collect();

        let mut z = Mat::<f64>::zeros(n, d);
        for col in 0..d {
            let mut ej = vec![0.0; d];
            ej[col] = 1.0;
            let mu_col = run_mu(&zeros_y, &ej);
            for (t, &v) in mu_col.iter().enumerate() {
                z[(t, col)] = v;
            }
        }
        let qr = ColPivQrSolver::factor_equilibrated(z.as_ref()).unwrap();
        let x0 = qr.solve_ls(col_ref_from_slice(&r)).unwrap();
        let mut full = theta.to_vec();
        full.extend_from_slice(x0.as_slice());
        ref_ets_nll(y, spec, &full).unwrap()
    }

    fn make_positive_seasonal_series(n: usize, m: usize, seed: u64) -> Vec<f64> {
        let mut rng = SoRng::seed(seed);
        (0..n)
            .map(|t| {
                let tf = t as f64;
                (30.0 + 0.25 * tf) * (1.0 + 0.18 * (2.0 * PI * tf / (m as f64)).sin())
                    + 0.4 * rng.standard_normal()
            })
            .collect()
    }

    #[test]
    fn ets_exact_full_adjoint_gradient_matches_textbook_fd_all_18_specs() {
        let m = 4usize;
        let y = make_positive_seasonal_series(72, m, 2026);
        let fd_scale = f64::EPSILON.cbrt();

        for error in [EtsError::Additive, EtsError::Multiplicative] {
            for trend in [EtsTrend::None, EtsTrend::Additive, EtsTrend::AdditiveDamped] {
                for seasonal in [
                    EtsSeasonal::None,
                    EtsSeasonal::Additive,
                    EtsSeasonal::Multiplicative,
                ] {
                    let spec = EtsSpec {
                        error,
                        trend,
                        seasonal,
                        period: if seasonal == EtsSeasonal::None {
                            None
                        } else {
                            Some(m)
                        },
                    };
                    let dims = EtsDims::new(spec, if dims_has_seas(spec) { m } else { 1 });

                    let mut params = vec![0.23];
                    if dims.has_trend {
                        params.push(0.17);
                    }
                    if dims.has_seas {
                        params.push(0.31);
                    }
                    if dims.is_damped {
                        params.push(0.91);
                    }
                    params.push(28.5);
                    if dims.has_trend {
                        params.push(0.22);
                    }
                    match seasonal {
                        EtsSeasonal::Additive => params.extend_from_slice(&[-1.2, 0.7, 0.9]),
                        EtsSeasonal::Multiplicative => {
                            params.extend_from_slice(&[0.92, 1.08, 1.04]);
                        }
                        EtsSeasonal::None => {}
                    }

                    let mut scratch = EtsFullScratch::new(y.len(), spec, dims);
                    let mut grad_an = vec![0.0; params.len()];
                    let nll_an = eval_ets_full_core(
                        &y,
                        spec,
                        dims,
                        &params,
                        &mut scratch,
                        Some(&mut grad_an),
                    )
                    .unwrap();
                    let nll_ref = ref_ets_nll(&y, spec, &params).unwrap();
                    assert!(
                        (nll_an - nll_ref).abs() < 1e-11 * nll_ref.abs().max(1.0),
                        "NLL mismatch for {spec:?}: {nll_an} vs {nll_ref}"
                    );

                    for k in 0..params.len() {
                        let h = fd_scale * params[k].abs().max(1.0);
                        let mut p_hi = params.clone();
                        let mut p_lo = params.clone();
                        p_hi[k] += h;
                        p_lo[k] -= h;
                        let f_hi = ref_ets_nll(&y, spec, &p_hi).unwrap();
                        let f_lo = ref_ets_nll(&y, spec, &p_lo).unwrap();
                        let fd = (f_hi - f_lo) / (2.0 * h);
                        let rel = (grad_an[k] - fd).abs() / fd.abs().max(1.0);
                        assert!(
                            rel < 1e-7,
                            "Full adjoint grad mismatch for {spec:?} param {k}: analytic={}, fd={}, rel={rel:.3e}",
                            grad_an[k],
                            fd
                        );
                    }
                }
            }
        }
    }

    fn dims_has_seas(spec: EtsSpec) -> bool {
        spec.seasonal != EtsSeasonal::None
    }

    #[test]
    fn ets_profiled_envelope_gradient_matches_textbook_qr_fd_all_6_additive_specs() {
        let m = 4usize;
        let y = make_positive_seasonal_series(80, m, 31415);
        let fd_scale = f64::EPSILON.cbrt();

        for trend in [EtsTrend::None, EtsTrend::Additive, EtsTrend::AdditiveDamped] {
            for seasonal in [EtsSeasonal::None, EtsSeasonal::Additive] {
                let spec = EtsSpec {
                    error: EtsError::Additive,
                    trend,
                    seasonal,
                    period: if seasonal == EtsSeasonal::None {
                        None
                    } else {
                        Some(m)
                    },
                };
                let dims = EtsDims::new(spec, if dims_has_seas(spec) { m } else { 1 });

                let mut theta = vec![0.21];
                if dims.has_trend {
                    theta.push(0.18);
                }
                if dims.has_seas {
                    theta.push(0.14);
                }
                if dims.is_damped {
                    theta.push(0.91);
                }

                let mut scratch = ProfiledEtsScratch::new(y.len(), dims).unwrap();
                let mut grad_an = vec![0.0; theta.len()];
                let nll_an =
                    eval_profiled_additive_core(&y, dims, &theta, &mut scratch, Some(&mut grad_an))
                        .unwrap();
                let nll_ref = ref_profiled_additive_nll(&y, spec, &theta);
                assert!(
                    (nll_an - nll_ref).abs() < 1e-10 * nll_ref.abs().max(1.0),
                    "Profiled NLL mismatch for {spec:?}: {nll_an} vs {nll_ref}"
                );

                for k in 0..theta.len() {
                    let h = fd_scale * theta[k].abs().max(1.0);
                    let mut t_hi = theta.clone();
                    let mut t_lo = theta.clone();
                    t_hi[k] += h;
                    t_lo[k] -= h;
                    let f_hi = ref_profiled_additive_nll(&y, spec, &t_hi);
                    let f_lo = ref_profiled_additive_nll(&y, spec, &t_lo);
                    let fd = (f_hi - f_lo) / (2.0 * h);
                    let rel = (grad_an[k] - fd).abs() / fd.abs().max(1.0);
                    assert!(
                        rel < 1e-7,
                        "Profiled Envelope grad mismatch for {spec:?} param {k}: analytic={}, fd={}, rel={rel:.3e}",
                        grad_an[k],
                        fd
                    );
                }
            }
        }

        // Verify ill-conditioned / non-invertible AAA parameters trigger QR fallback cleanly
        // and still match the textbook QR-profiled NLL.
        let m12 = 12usize;
        let y12 = make_positive_seasonal_series(144, m12, 999);
        let spec_aaa = EtsSpec::aaa(m12);
        let dims_aaa = EtsDims::new(spec_aaa, m12);
        let mut scratch = ProfiledEtsScratch::new(y12.len(), dims_aaa).unwrap();
        let unstable_theta = [0.5, 0.5, 0.5];
        let nll_fast =
            eval_profiled_additive_core(&y12, dims_aaa, &unstable_theta, &mut scratch, None)
                .unwrap();
        let nll_ref = ref_profiled_additive_nll(&y12, spec_aaa, &unstable_theta);
        assert!(
            (nll_fast - nll_ref).abs() < 1e-8 * nll_ref.abs().max(1.0),
            "QR fallback mismatch: {nll_fast} vs {nll_ref}"
        );
    }

    #[test]
    fn ets_fast_fit_matches_or_beats_brute_force_fd_reference() {
        let m = 4usize;
        let y = make_positive_seasonal_series(64, m, 777);

        struct RefObj<'a> {
            y: &'a [f64],
            spec: EtsSpec,
        }
        impl ScalarObjective for RefObj<'_> {
            fn value(&self, x: &[f64]) -> SoResult<f64> {
                Ok(ref_ets_nll(self.y, self.spec, x).unwrap_or(1e30))
            }
        }

        let specs = [
            EtsSpec::ann(),
            EtsSpec::aan(),
            EtsSpec::aadn(),
            EtsSpec {
                error: EtsError::Additive,
                trend: EtsTrend::None,
                seasonal: EtsSeasonal::Additive,
                period: Some(m),
            },
            EtsSpec::aaa(m),
            EtsSpec {
                error: EtsError::Additive,
                trend: EtsTrend::AdditiveDamped,
                seasonal: EtsSeasonal::Additive,
                period: Some(m),
            },
            EtsSpec {
                error: EtsError::Multiplicative,
                trend: EtsTrend::None,
                seasonal: EtsSeasonal::None,
                period: None,
            },
            EtsSpec {
                error: EtsError::Multiplicative,
                trend: EtsTrend::Additive,
                seasonal: EtsSeasonal::None,
                period: None,
            },
            EtsSpec::mam(m),
        ];

        for spec in specs {
            let fit = EtsModel::fit(&y, spec, &EtsConfig::default()).unwrap();
            let dims = EtsDims::new(spec, if dims_has_seas(spec) { m } else { 1 });

            // Re-evaluate returned fit parameters with the independent textbook NLL.
            let mut fit_params = vec![fit.alpha];
            if dims.has_trend {
                fit_params.push(fit.beta.unwrap() / fit.alpha);
            }
            if dims.has_seas {
                fit_params.push(fit.gamma.unwrap() / (1.0 - fit.alpha));
            }
            if dims.is_damped {
                fit_params.push(fit.phi.unwrap());
            }
            fit_params.push(fit.init_level);
            if dims.has_trend {
                fit_params.push(fit.init_trend.unwrap());
            }
            if dims.has_seas {
                let s = fit.init_seasonal.as_ref().unwrap();
                fit_params.extend_from_slice(&s[..(m - 1)]);
            }
            let ll_ref_at_fit = -ref_ets_nll(&y, spec, &fit_params).unwrap();
            assert!(
                (fit.log_likelihood - ll_ref_at_fit).abs() < 1e-8 * ll_ref_at_fit.abs().max(1.0),
                "Returned ll mismatch vs textbook NLL for {spec:?}: {} vs {ll_ref_at_fit}",
                fit.log_likelihood
            );

            // Brute-force FD L-BFGS-B reference from heuristic start.
            let mut x0 = vec![0.2];
            let mut bnds = ets_smooth_bounds(dims);
            if dims.has_trend {
                x0.push(0.25);
            }
            if dims.has_seas {
                x0.push(0.125);
            }
            if dims.is_damped {
                x0.push(0.92);
            }
            x0.push(mean_slice(&y[..m.min(y.len())]));
            bnds.push(
                if spec.error == EtsError::Multiplicative
                    || spec.seasonal == EtsSeasonal::Multiplicative
                {
                    (Some(1e-6), None)
                } else {
                    (None, None)
                },
            );
            if dims.has_trend {
                x0.push(0.2);
                bnds.push((None, None));
            }
            if dims.has_seas {
                for _ in 0..(m - 1) {
                    if spec.seasonal == EtsSeasonal::Multiplicative {
                        x0.push(1.0);
                        bnds.push((Some(1e-4), Some(10.0)));
                    } else {
                        x0.push(0.0);
                        bnds.push((None, None));
                    }
                }
            }

            let ref_obj = RefObj { y: &y, spec };
            let fd = FiniteDiffObjective::new(&ref_obj);
            let bounds = Bounds::new(bnds).unwrap();
            let cfg = ets_lbfgs_config(&EtsConfig::default());
            if let Ok(brute) = minimize_lbfgs_b(&fd, &x0, &bounds, &cfg) {
                let brute_ll = -brute.value;
                assert!(
                    fit.log_likelihood >= brute_ll - 1e-3,
                    "Fast fit worse than brute FD for {spec:?}: fast={}, brute={brute_ll}",
                    fit.log_likelihood
                );
                if (fit.log_likelihood - brute_ll).abs() < 1e-2 {
                    let fc_fast = fit.forecast(4, 0.05).unwrap();
                    let fc_brute = ref_ets_forecast(&y, spec, &brute.x, 4).unwrap();
                    for (&a, &b) in fc_fast.mean.iter().zip(fc_brute.iter()) {
                        let rel = (a - b).abs() / b.abs().max(1.0);
                        assert!(
                            rel < 1e-2,
                            "Forecast mismatch vs brute FD for {spec:?}: fast={a}, brute={b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ets_scale_and_shift_equivariance() {
        let m = 4usize;
        let y = make_positive_seasonal_series(64, m, 4242);

        // Scale equivariance across 1e-140, 1e-6, 1e6, and 1e140 for AAA, AAdA, MAM.
        for spec in [
            EtsSpec::aaa(m),
            EtsSpec {
                error: EtsError::Additive,
                trend: EtsTrend::AdditiveDamped,
                seasonal: EtsSeasonal::Additive,
                period: Some(m),
            },
            EtsSpec::mam(m),
        ] {
            let base = EtsModel::fit(&y, spec, &EtsConfig::default()).unwrap();
            let base_fc = base.forecast(4, 0.05).unwrap();
            for scale in [1e-140_f64, 1e-6_f64, 1e6_f64, 1e140_f64] {
                let ys: Vec<f64> = y.iter().map(|&v| v * scale).collect();
                let scaled = EtsModel::fit(&ys, spec, &EtsConfig::default()).unwrap();
                let scaled_fc = scaled.forecast(4, 0.05).unwrap();

                let expected_ll = base.log_likelihood - (y.len() as f64) * scale.ln();
                assert!(
                    (scaled.log_likelihood - expected_ll).abs() < 1e-3,
                    "Scale={scale} ll mismatch for {spec:?}: {} vs {expected_ll}",
                    scaled.log_likelihood
                );
                assert!(
                    (scaled.alpha - base.alpha).abs() < 1e-3,
                    "Scale={scale} alpha mismatch for {spec:?}: {} vs {}",
                    scaled.alpha,
                    base.alpha
                );
                for (a, b) in scaled_fc.mean.iter().zip(base_fc.mean.iter()) {
                    let rel = (a / scale - b).abs() / b.abs().max(1.0);
                    assert!(
                        rel < 1e-3,
                        "Scale={scale} forecast mismatch for {spec:?}: {} vs {b}",
                        a / scale
                    );
                }
            }
        }

        // Shift equivariance (+1e6 and exact dyadic +2^48) for additive linear-state models.
        let shift = 1e6_f64;
        let y_shift: Vec<f64> = y.iter().map(|&v| v + shift).collect();
        let dyadic_shift = 2.0_f64.powi(48);
        let y_dyadic: Vec<f64> = y.iter().map(|&v| (v * 4.0).round() * 0.25).collect();
        let y_dyadic_shift: Vec<f64> = y_dyadic.iter().map(|&v| v + dyadic_shift).collect();
        for spec in [
            EtsSpec::ann(),
            EtsSpec::aan(),
            EtsSpec::aadn(),
            EtsSpec::aaa(m),
            EtsSpec {
                error: EtsError::Additive,
                trend: EtsTrend::AdditiveDamped,
                seasonal: EtsSeasonal::Additive,
                period: Some(m),
            },
        ] {
            let base = EtsModel::fit(&y, spec, &EtsConfig::default()).unwrap();
            let shifted = EtsModel::fit(&y_shift, spec, &EtsConfig::default()).unwrap();
            let base_fc = base.forecast(4, 0.05).unwrap();
            let shifted_fc = shifted.forecast(4, 0.05).unwrap();

            assert!(
                (shifted.log_likelihood - base.log_likelihood).abs() < 1e-4,
                "Shift ll mismatch for {spec:?}: {} vs {}",
                shifted.log_likelihood,
                base.log_likelihood
            );
            assert!((shifted.alpha - base.alpha).abs() < 1e-4);
            assert!(((shifted.init_level - shift) - base.init_level).abs() < 1e-2);
            for (&sf, &bf) in shifted_fc.mean.iter().zip(base_fc.mean.iter()) {
                assert!(
                    ((sf - shift) - bf).abs() < 1e-2,
                    "Shift forecast mismatch for {spec:?}: {} vs {bf}",
                    sf - shift
                );
            }

            let base_d = EtsModel::fit(&y_dyadic, spec, &EtsConfig::default()).unwrap();
            let shift_d = EtsModel::fit(&y_dyadic_shift, spec, &EtsConfig::default()).unwrap();
            let base_d_fc = base_d.forecast(4, 0.05).unwrap();
            let shift_d_fc = shift_d.forecast(4, 0.05).unwrap();
            assert!(
                (shift_d.log_likelihood - base_d.log_likelihood).abs() < 1e-10,
                "2^48 shift ll mismatch for {spec:?}: {} vs {}",
                shift_d.log_likelihood,
                base_d.log_likelihood
            );
            assert!((shift_d.alpha - base_d.alpha).abs() < 1e-10);
            assert!((shift_d.sigma2 - base_d.sigma2).abs() < 1e-10);
            assert!(((shift_d.init_level - dyadic_shift) - base_d.init_level).abs() <= 0.0625);
            for (&sf, &bf) in shift_d_fc.mean.iter().zip(base_d_fc.mean.iter()) {
                assert!(
                    ((sf - dyadic_shift) - bf).abs() <= 0.0625,
                    "2^48 shift forecast mismatch for {spec:?}: {} vs {bf}",
                    sf - dyadic_shift
                );
            }
        }
    }

    #[test]
    fn ets_adversarial_constant_short_and_error_handling() {
        // Constant positive and zero series.
        let y_const = vec![42.0; 48];
        for spec in [
            EtsSpec::ann(),
            EtsSpec::aan(),
            EtsSpec::aadn(),
            EtsSpec::aaa(4),
            EtsSpec {
                error: EtsError::Additive,
                trend: EtsTrend::AdditiveDamped,
                seasonal: EtsSeasonal::Additive,
                period: Some(4),
            },
            EtsSpec {
                error: EtsError::Multiplicative,
                trend: EtsTrend::None,
                seasonal: EtsSeasonal::None,
                period: None,
            },
            EtsSpec::mam(4),
        ] {
            let fit = EtsModel::fit(&y_const, spec, &EtsConfig::default()).unwrap();
            assert!(fit.log_likelihood.is_finite());
            let fc = fit.forecast(4, 0.05).unwrap();
            for &m_hat in &fc.mean {
                assert!(
                    (m_hat - 42.0).abs() < 1e-4,
                    "Constant forecast drift for {spec:?}: {m_hat}"
                );
            }
        }

        let y_zero = vec![0.0; 32];
        let zero_fit = EtsModel::fit(&y_zero, EtsSpec::aaa(4), &EtsConfig::default()).unwrap();
        assert!(zero_fit.log_likelihood.is_finite());
        assert!(zero_fit.residuals.iter().all(|&r| r.abs() < 1e-12));

        // Minimum-length short series.
        let y_short4 = [10.0, 12.0, 11.5, 13.0];
        for spec in [
            EtsSpec::ann(),
            EtsSpec::aan(),
            EtsSpec::aadn(),
            EtsSpec {
                error: EtsError::Multiplicative,
                trend: EtsTrend::None,
                seasonal: EtsSeasonal::None,
                period: None,
            },
        ] {
            let fit = EtsModel::fit(&y_short4, spec, &EtsConfig::default()).unwrap();
            assert!(fit.log_likelihood.is_finite());
            assert!(
                fit.forecast(2, 0.05)
                    .unwrap()
                    .mean
                    .iter()
                    .all(|v| v.is_finite())
            );
        }
        let y_short8 = [10.0, 14.0, 12.0, 8.0, 11.0, 15.0, 13.0, 9.0];
        for spec in [EtsSpec::aaa(4), EtsSpec::mam(4)] {
            let fit = EtsModel::fit(&y_short8, spec, &EtsConfig::default()).unwrap();
            assert!(fit.log_likelihood.is_finite());
            assert!(
                fit.forecast(4, 0.05)
                    .unwrap()
                    .mean
                    .iter()
                    .all(|v| v.is_finite())
            );
        }

        // Non-finite, non-positive multiplicative, short, and invalid-period errors.
        let mut y_nan = y_short8.to_vec();
        y_nan[3] = f64::NAN;
        assert!(matches!(
            EtsModel::fit(&y_nan, EtsSpec::ann(), &EtsConfig::default()),
            Err(SoError::NonFiniteInput { .. })
        ));
        let mut y_inf = y_short8.to_vec();
        y_inf[2] = f64::INFINITY;
        assert!(matches!(
            EtsModel::fit(&y_inf, EtsSpec::aaa(4), &EtsConfig::default()),
            Err(SoError::NonFiniteInput { .. })
        ));

        let y_nonpos = [5.0, 4.0, 0.0, 3.0, 6.0, 5.0, 2.0, 4.0];
        assert!(matches!(
            EtsModel::fit(&y_nonpos, EtsSpec::mam(4), &EtsConfig::default()),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            EtsModel::fit(
                &y_nonpos,
                EtsSpec {
                    error: EtsError::Multiplicative,
                    trend: EtsTrend::None,
                    seasonal: EtsSeasonal::None,
                    period: None,
                },
                &EtsConfig::default(),
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            EtsModel::fit(&[1.0, 2.0, 3.0], EtsSpec::ann(), &EtsConfig::default()),
            Err(SoError::InsufficientObservations { .. })
        ));
        assert!(matches!(
            EtsModel::fit(
                &y_short8,
                EtsSpec {
                    error: EtsError::Additive,
                    trend: EtsTrend::None,
                    seasonal: EtsSeasonal::Additive,
                    period: None,
                },
                &EtsConfig::default(),
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            EtsModel::fit(&y_short8, EtsSpec::aaa(1), &EtsConfig::default()),
            Err(SoError::InvalidInput(_))
        ));
    }
}
