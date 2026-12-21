//! Autocorrelation (ACF/PACF/CCF), portmanteau & ARCH-LM diagnostics, unit-root tests
//! (ADF, KPSS, Phillips–Perron, DF-GLS, Zivot–Andrews), Lo–MacKinlay variance ratio,
//! and Engle–Granger cointegration testing.
//!
//! Critical values and approximate p-values for Augmented Dickey–Fuller, Phillips–Perron,
//! and Engle–Granger residual tests follow MacKinnon (1994, 2010) response surfaces
//! matching `statsmodels.tsa.stattools`.

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, HypothesisTest, SoError, SoResult, validate_finite_slice, validate_positive,
};
use so_dist::{ChiSquared, ContinuousDist, FisherF};
use so_linalg::{
    LuSolver, Mat, MatRef, Workspace, inf_norm, pow2_exponent, scale_by_pow2_exp,
    solve_symmetric_toeplitz_into, sterbenz_anchor, validate_finite_mat,
};
use so_reg::OlsModel;
use so_special::fft::correlate_fft_lags;
use so_special::{Complex64, NeumaierSum, fft, ifft, norm_cdf, norm_ppf, norm_sf};

use crate::utils::{mean_slice, safe_compensated_dot, safe_norm_sq, validate_series};

/// Critical values at the 1%, 5%, and 10% significance levels (left-tailed unit-root/cointegration).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CriticalValues {
    /// 1% significance level critical value.
    pub cv_1pct: f64,
    /// 5% significance level critical value.
    pub cv_5pct: f64,
    /// 10% significance level critical value.
    pub cv_10pct: f64,
}

/// Deterministic trend specification for ADF, Phillips–Perron, and Engle–Granger tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdfTrend {
    /// No constant and no linear time trend (`"n"` / `"nc"`).
    NoConst,
    /// Constant intercept only (`"c"`).
    #[default]
    Const,
    /// Constant intercept plus linear time trend (`"ct"`).
    ConstTrend,
}

/// Automatic or fixed lag-order selection rule for ADF, DF-GLS, Zivot–Andrews, and Engle–Granger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LagSelection {
    /// Fixed augmentation lag order $k$.
    Fixed(usize),
    /// Akaike Information Criterion on common effective sample up to `max_lags`.
    Aic {
        /// Optional maximum lag cap (`None` uses Schwert's rule $\lfloor 12(T/100)^{1/4}\rfloor$).
        max_lags: Option<usize>,
    },
    /// Bayesian Information Criterion on common effective sample up to `max_lags`.
    Bic {
        /// Optional maximum lag cap (`None` uses Schwert's rule).
        max_lags: Option<usize>,
    },
    /// Ng–Perron sequential general-to-specific $t$-statistic pruning at 10% significance.
    TStat {
        /// Optional maximum lag cap (`None` uses Schwert's rule).
        max_lags: Option<usize>,
    },
}

impl Default for LagSelection {
    fn default() -> Self {
        Self::Aic { max_lags: None }
    }
}

/// Autocorrelation function (ACF) output with Bartlett large-lag standard errors and 95% bands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcfResult {
    /// Sample autocorrelations $\hat{\rho}(0), \dots, \hat{\rho}(K)$ with $\hat{\rho}(0) = 1$.
    pub values: Vec<f64>,
    /// Bartlett large-lag standard errors (`0.0` at lag 0).
    pub std_errors: Vec<f64>,
    /// Lower 95% confidence band centered at `values`.
    pub conf_int_lower: Vec<f64>,
    /// Upper 95% confidence band centered at `values`.
    pub conf_int_upper: Vec<f64>,
}

/// ARCH-LM conditional heteroskedasticity test result (Engle 1982).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchLmResult {
    /// Lagrange multiplier statistic $T R^2 \sim \chi^2_q$.
    pub lm_statistic: f64,
    /// Upper-tail $\chi^2_q$ p-value.
    pub lm_p_value: f64,
    /// Finite-sample $F$-statistic.
    pub f_statistic: f64,
    /// Upper-tail $F(q, T - q - 1)$ p-value.
    pub f_p_value: f64,
    /// Number of squared-residual lags $q$.
    pub lags: usize,
    /// Effective regression sample size.
    pub n_obs: usize,
}

/// Augmented Dickey–Fuller (ADF) unit-root test result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdfResult {
    /// ADF $t$-statistic for $H_0: \gamma = 0$ (unit root).
    pub statistic: f64,
    /// MacKinnon (1994) approximate left-tail p-value.
    pub p_value: f64,
    /// Number of lagged difference terms included.
    pub used_lags: usize,
    /// Effective number of observations in the final ADF regression.
    pub n_obs: usize,
    /// MacKinnon (2010) finite-sample critical values (1%, 5%, 10%).
    pub critical_values: CriticalValues,
    /// Information criterion value at the selected lag (when AIC/BIC selection was used).
    pub ic_best: Option<f64>,
    /// Deterministic trend specification.
    pub trend: AdfTrend,
}

/// Deterministic trend specification for the KPSS stationarity test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KpssTrend {
    /// Level stationarity ($H_0$: stationary around a constant).
    #[default]
    Level,
    /// Trend stationarity ($H_0$: stationary around a deterministic linear trend).
    Trend,
}

/// KPSS upper-tail critical values (Kwiatkowski et al. 1992, Table 1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KpssCriticalValues {
    /// 10% critical value.
    pub cv_10pct: f64,
    /// 5% critical value.
    pub cv_5pct: f64,
    /// 2.5% critical value.
    pub cv_2_5pct: f64,
    /// 1% critical value.
    pub cv_1pct: f64,
}

/// Kwiatkowski–Phillips–Schmidt–Shin (KPSS) stationarity test result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KpssResult {
    /// KPSS test statistic ($\hat{\eta}_\mu$ or $\hat{\eta}_\tau$).
    pub statistic: f64,
    /// Interpolated upper-tail p-value (clamped to `[0.01, 0.10]` matching `statsmodels`).
    pub p_value: f64,
    /// Newey–West Bartlett lag truncation used in long-run variance estimation.
    pub used_lags: usize,
    /// Sample size $T$.
    pub n_obs: usize,
    /// Asymptotic KPSS critical values.
    pub critical_values: KpssCriticalValues,
    /// Stationarity null specification (`Level` or `Trend`).
    pub trend: KpssTrend,
}

/// Phillips–Perron (1988) nonparametric unit-root test result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhillipsPerronResult {
    /// Phillips–Perron $Z_t$ test statistic.
    pub z_t: f64,
    /// Phillips–Perron $Z_\alpha$ (normalized bias) statistic.
    pub z_alpha: f64,
    /// MacKinnon (1994) approximate left-tail p-value for $Z_t$.
    pub p_value: f64,
    /// Newey–West Bartlett lag bandwidth used.
    pub used_lags: usize,
    /// Effective sample size $T - 1$.
    pub n_obs: usize,
    /// MacKinnon (2010) critical values for $Z_t$.
    pub critical_values: CriticalValues,
    /// Deterministic trend specification.
    pub trend: AdfTrend,
}

/// Deterministic specification for Elliott–Rothenberg–Stock DF-GLS test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DfGlsTrend {
    /// Local-to-unity GLS demeaning ($c = -7.0$).
    #[default]
    Const,
    /// Local-to-unity GLS linear detrending ($c = -13.5$).
    ConstTrend,
}

/// Elliott–Rothenberg–Stock (1996) DF-GLS unit-root test result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DfGlsResult {
    /// DF-GLS $t$-statistic on the GLS-detrended series.
    pub statistic: f64,
    /// Approximate left-tail p-value.
    pub p_value: f64,
    /// Number of augmentation lags selected.
    pub used_lags: usize,
    /// Effective regression sample size.
    pub n_obs: usize,
    /// ERS (1996) critical values (1%, 5%, 10%).
    pub critical_values: CriticalValues,
    /// GLS detrending specification.
    pub trend: DfGlsTrend,
}

/// Structural break specification for the Zivot–Andrews (1992) endogenous-break unit-root test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZaBreak {
    /// Model A: single level shift $DU_t = \mathbf{1}(t > T_B)$.
    #[default]
    Const,
    /// Model B: single trend-slope break $DT_t = \max(0, t - T_B)$.
    Trend,
    /// Model C: simultaneous break in both level and trend slope.
    Both,
}

/// Zivot–Andrews (1992) endogenous structural-break unit-root test result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZivotAndrewsResult {
    /// Minimum unit-root $t$-statistic across all candidate break dates.
    pub statistic: f64,
    /// Estimated structural break index $T_B$ in the original series `0..T`.
    pub break_index: usize,
    /// Number of augmentation lags used at the minimizing break date.
    pub used_lags: usize,
    /// Sample size $T$.
    pub n_obs: usize,
    /// Zivot & Andrews (1992) asymptotic critical values (1%, 5%, 10%).
    pub critical_values: CriticalValues,
    /// Break model specification.
    pub break_kind: ZaBreak,
}

/// Lo–MacKinlay (1988) variance ratio test result for the random-walk hypothesis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VarianceRatioResult {
    /// Estimated variance ratio $\widehat{\text{VR}}(q)$.
    pub ratio: f64,
    /// Homoskedastic $z$-statistic $M_1(q)$.
    pub z_homoskedastic: f64,
    /// Two-sided p-value under homoskedastic increments.
    pub p_homoskedastic: f64,
    /// Heteroskedasticity-robust $z$-statistic $M_2(q)$.
    pub z_heteroskedastic: f64,
    /// Two-sided p-value under heteroskedastic martingale-difference increments.
    pub p_heteroskedastic: f64,
    /// Holding-period aggregation horizon $q \ge 2$.
    pub period: usize,
    /// Number of one-period increments $n = T - 1$.
    pub n_obs: usize,
}

/// Engle–Granger (1987) two-step residual-based cointegration test result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngleGrangerResult {
    /// Residual ADF $t$-statistic ($H_0$: no cointegration).
    pub statistic: f64,
    /// MacKinnon (1994) approximate left-tail p-value for $N$ integrated variables.
    pub p_value: f64,
    /// MacKinnon (2010) finite-sample critical values for $N$ variables.
    pub critical_values: CriticalValues,
    /// First-stage cointegrating regression coefficients (deterministic terms followed by $x$ slopes).
    pub coint_coefficients: Vec<f64>,
    /// First-stage cointegrating residuals $\hat{u}_t$.
    pub residuals: Vec<f64>,
    /// Number of augmentation lags used in the residual ADF regression.
    pub used_lags: usize,
    /// Total number of $I(1)$ variables $N = 1 + p_x$.
    pub n_vars: usize,
    /// Effective sample size of the residual ADF regression.
    pub n_obs: usize,
    /// Deterministic trend specification in the first-stage cointegrating regression.
    pub trend: AdfTrend,
}

const CORR_BLOCK: usize = 256;

/// Exact power-of-two scaling `v * 2^exp` in-place across the full binary64 exponent range
/// (`[-1074, 1074]`) without intermediate overflow or subnormal precision loss.
fn scale_slice_pow2_in_place(values: &mut [f64], exp: i32) {
    if exp == 0 {
        return;
    }
    if (-1022..=1023).contains(&exp) {
        let scale = f64::from_bits(((1023 + exp) as u64) << 52);
        for v in values.iter_mut() {
            *v *= scale;
        }
    } else {
        let half = exp / 2;
        let rest = exp - half;
        let s1 = f64::from_bits(((1023 + half) as u64) << 52);
        let s2 = f64::from_bits(((1023 + rest) as u64) << 52);
        for v in values.iter_mut() {
            *v = (*v * s1) * s2;
        }
    }
}

/// Sterbenz-anchored two-pass compensated centering and power-of-two equilibration of a finite
/// series `x`. Returns `None` if `x` has length <= 1 or is constant (`x_min == x_max`).
///
/// The returned tuple `(u, max_abs_x_scaled)` satisfies `max_t |u_t| in [0.25, 2.0]` across
/// the full binary64 range (`1e-310..1e300`), eliminates catastrophic shift cancellation, and
/// reports `max_t |x_t|` scaled by the same exact power of two as `u`.
fn center_and_equilibrate_series(x: &[f64]) -> Option<(Vec<f64>, f64)> {
    let n = x.len();
    if n <= 1 {
        return None;
    }
    let mut x_min = x[0];
    let mut x_max = x[0];
    for &v in &x[1..] {
        if v < x_min {
            x_min = v;
        }
        if v > x_max {
            x_max = v;
        }
    }
    if x_min == x_max {
        return None;
    }

    let anchor = sterbenz_anchor(x_min, x_max);
    let max_abs_x = x_min.abs().max(x_max.abs());
    let max_d = if anchor != 0.0 {
        (x_max - anchor).abs().max((x_min - anchor).abs())
    } else {
        max_abs_x
    };
    if !max_d.is_finite() || max_d == 0.0 {
        return None;
    }
    let neg_e = -pow2_exponent(max_d);
    let max_abs_x_scaled = scale_by_pow2_exp(max_abs_x, neg_e);

    let mut u = vec![0.0_f64; n];
    if (-1022..=1023).contains(&neg_e) {
        let scale = f64::from_bits(((1023 + neg_e) as u64) << 52);
        if anchor == 0.0 {
            for (dst, &v) in u.iter_mut().zip(x.iter()) {
                *dst = v * scale;
            }
        } else {
            for (dst, &v) in u.iter_mut().zip(x.iter()) {
                *dst = (v - anchor) * scale;
            }
        }
    } else {
        let half = neg_e / 2;
        let rest = neg_e - half;
        let s1 = f64::from_bits(((1023 + half) as u64) << 52);
        let s2 = f64::from_bits(((1023 + rest) as u64) << 52);
        if anchor == 0.0 {
            for (dst, &v) in u.iter_mut().zip(x.iter()) {
                *dst = (v * s1) * s2;
            }
        } else {
            for (dst, &v) in u.iter_mut().zip(x.iter()) {
                *dst = ((v - anchor) * s1) * s2;
            }
        }
    }

    // Pass 1: fast 4-lane sum on O(1) equilibrated values for m0.
    let nf = n as f64;
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (quads, rem) = u.as_chunks::<4>();
    for &[a0, a1, a2, a3] in quads {
        s0 += a0;
        s1 += a1;
        s2 += a2;
        s3 += a3;
    }
    for &a in rem {
        s0 += a;
    }
    let m0 = ((s0 + s1) + (s2 + s3)) / nf;

    // Pass 2: compensated residual mean correction delta.
    let mut sum2 = NeumaierSum::new();
    for slot in &mut u {
        let d = *slot - m0;
        *slot = d;
        sum2.add(d);
    }
    let delta = sum2.sum() / nf;
    if delta != 0.0 {
        for slot in &mut u {
            *slot -= delta;
        }
    }
    Some((u, max_abs_x_scaled))
}

/// Compute $\sum_{t=0}^{n-1} u_t^2$ using 256-element 4-lane blocks into `NeumaierSum`.
fn direct_correlate_lag0(u: &[f64]) -> f64 {
    let mut acc = NeumaierSum::new();
    for chunk in u.chunks(CORR_BLOCK) {
        let mut a0 = 0.0_f64;
        let mut a1 = 0.0_f64;
        let mut a2 = 0.0_f64;
        let mut a3 = 0.0_f64;
        let (quads, rem) = chunk.as_chunks::<4>();
        for &[v0, v1, v2, v3] in quads {
            a0 += v0 * v0;
            a1 += v1 * v1;
            a2 += v2 * v2;
            a3 += v3 * v3;
        }
        for &v in rem {
            a0 += v * v;
        }
        acc.add((a0 + a1) + (a2 + a3));
    }
    acc.sum()
}

/// Compute 4 consecutive lag inner products $\sum_{t=0}^{n-1-(h+j)} u_t u_{t+h+j}$ ($j = 0..4$)
/// in a single L2-resident streaming pass over `u` (requires `h + 3 < u.len()`).
fn direct_correlate_4lag_block(u: &[f64], h: usize) -> [f64; 4] {
    let n = u.len();
    let common = n - (h + 3);
    let mut n0 = NeumaierSum::new();
    let mut n1 = NeumaierSum::new();
    let mut n2 = NeumaierSum::new();
    let mut n3 = NeumaierSum::new();
    let mut b0 = 0usize;
    while b0 < common {
        let b1 = (b0 + CORR_BLOCK).min(common);
        let len = b1 - b0;
        let sb = &u[b0..b0 + len];
        let s0 = &u[b0 + h..b0 + h + len];
        let s1 = &u[b0 + h + 1..b0 + h + 1 + len];
        let s2 = &u[b0 + h + 2..b0 + h + 2 + len];
        let s3 = &u[b0 + h + 3..b0 + h + 3 + len];
        let mut a0 = 0.0_f64;
        let mut a1 = 0.0_f64;
        let mut a2 = 0.0_f64;
        let mut a3 = 0.0_f64;
        for i in 0..len {
            let ut = sb[i];
            a0 += ut * s0[i];
            a1 += ut * s1[i];
            a2 += ut * s2[i];
            a3 += ut * s3[i];
        }
        n0.add(a0);
        n1.add(a1);
        n2.add(a2);
        n3.add(a3);
        b0 = b1;
    }
    for t in common..(n - h) {
        n0.add(u[t] * u[t + h]);
    }
    for t in common..(n - (h + 1)) {
        n1.add(u[t] * u[t + h + 1]);
    }
    for t in common..(n - (h + 2)) {
        n2.add(u[t] * u[t + h + 2]);
    }
    [n0.sum(), n1.sum(), n2.sum(), n3.sum()]
}

/// Compute single lag inner product $\sum_{t=0}^{n-1-h} u_t u_{t+h}$ via 256-element 4-lane blocks.
fn direct_correlate_single_lag(u: &[f64], h: usize) -> f64 {
    let limit = u.len() - h;
    let mut acc = NeumaierSum::new();
    let mut b0 = 0usize;
    while b0 < limit {
        let b1 = (b0 + CORR_BLOCK).min(limit);
        let len = b1 - b0;
        let sb = &u[b0..b0 + len];
        let sh = &u[b0 + h..b0 + h + len];
        let mut a0 = 0.0_f64;
        let mut a1 = 0.0_f64;
        let mut a2 = 0.0_f64;
        let mut a3 = 0.0_f64;
        let (q_b, r_b) = sb.as_chunks::<4>();
        let (q_h, r_h) = sh.as_chunks::<4>();
        for (&[x0, x1, x2, x3], &[y0, y1, y2, y3]) in q_b.iter().zip(q_h.iter()) {
            a0 += x0 * y0;
            a1 += x1 * y1;
            a2 += x2 * y2;
            a3 += x3 * y3;
        }
        for (&xv, &yv) in r_b.iter().zip(r_h.iter()) {
            a0 += xv * yv;
        }
        acc.add((a0 + a1) + (a2 + a3));
        b0 = b1;
    }
    acc.sum()
}

/// Decide whether 4-lag-blocked direct accumulation beats the real-packed FFT of size
/// $M = \max(4, \operatorname{next\_pow2}(n + \text{nlags} + 1))$.
#[inline]
fn use_direct_lag_correlation(n: usize, nlags: usize) -> bool {
    let m = n
        .saturating_add(nlags)
        .saturating_add(1)
        .next_power_of_two()
        .max(4);
    let direct_work = nlags.saturating_add(1).saturating_mul(n);
    let fft_threshold = 4usize.saturating_mul(m).saturating_mul(m.ilog2() as usize);
    direct_work <= fft_threshold
}

/// Compute unnormalized linear correlations $R(h) = \sum_{t=0}^{n-1-h} u_t u_{t+h}$ for
/// $h = 0, \dots, \text{nlags}$ on an equilibrated centered series `u`, choosing between
/// 4-lag-blocked direct accumulation and real-packed FFT at the analytical $(T, L)$ crossover.
fn correlate_centered_lags(u: &[f64], nlags: usize) -> Vec<f64> {
    if use_direct_lag_correlation(u.len(), nlags) {
        let mut out = Vec::with_capacity(nlags + 1);
        out.push(direct_correlate_lag0(u));
        let mut h = 1usize;
        while h + 3 <= nlags {
            let block = direct_correlate_4lag_block(u, h);
            out.extend_from_slice(&block);
            h += 4;
        }
        while h <= nlags {
            out.push(direct_correlate_single_lag(u, h));
            h += 1;
        }
        out
    } else {
        correlate_fft_lags(u, nlags)
    }
}

/// Compute the FFT-accelerated sample autocorrelation function $\hat{\rho}(0), \dots, \hat{\rho}(K)$
/// with Bartlett large-lag standard errors and 95% confidence bands.
///
/// Uses Sterbenz-anchored two-pass centering and power-of-two equilibration (scale-invariant
/// across the full binary64 range), dispatching between 4-lag-blocked direct accumulation and
/// real-packed FFT at the analytical $(T, L)$ crossover.
///
/// When `adjusted` is `true`, uses unbiased autocovariance denominators $(n - k)$ instead of $n$,
/// matching `statsmodels.tsa.stattools.acf(..., adjusted=...)`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or
/// [`SoError::InvalidInput`] if `x` is too short, non-finite, constant (zero variance),
/// or `nlags >= x.len()`.
pub fn acf(x: &[f64], nlags: usize, adjusted: bool) -> SoResult<AcfResult> {
    validate_series("acf", x, 2)?;
    let n = x.len();
    if nlags >= n {
        return Err(SoError::InvalidInput(format!(
            "acf requires nlags < x.len(), got nlags={nlags} for n={n}"
        )));
    }

    let Some((u, _)) = center_and_equilibrate_series(x) else {
        return Err(SoError::InvalidInput(
            "acf is undefined for a constant (zero-variance) series".to_owned(),
        ));
    };
    let corr = correlate_centered_lags(&u, nlags);
    let r0 = corr[0];
    if r0 <= 0.0 || !r0.is_finite() {
        return Err(SoError::InvalidInput(
            "acf is undefined for a constant (zero-variance) series".to_owned(),
        ));
    }

    let nf = n as f64;
    let inv_r0 = 1.0 / r0;
    let mut values = Vec::with_capacity(nlags + 1);
    values.push(1.0);
    for (k, &rk) in corr.iter().enumerate().skip(1) {
        let rho = if adjusted {
            (rk * inv_r0) * (nf / ((n - k) as f64))
        } else {
            rk * inv_r0
        };
        values.push(rho);
    }

    let z95 = norm_ppf(0.975);
    let mut std_errors = Vec::with_capacity(nlags + 1);
    let mut conf_int_lower = Vec::with_capacity(nlags + 1);
    let mut conf_int_upper = Vec::with_capacity(nlags + 1);
    std_errors.push(0.0);
    conf_int_lower.push(1.0);
    conf_int_upper.push(1.0);

    let mut cum_sq = 0.0_f64;
    for k in 1..=nlags {
        if k > 1 {
            let prev = values[k - 1];
            cum_sq += prev * prev;
        }
        let se = ((1.0 + 2.0 * cum_sq) / nf).sqrt();
        std_errors.push(se);
        conf_int_lower.push(values[k] - z95 * se);
        conf_int_upper.push(values[k] + z95 * se);
    }

    Ok(AcfResult {
        values,
        std_errors,
        conf_int_lower,
        conf_int_upper,
    })
}

/// Compute the sample partial autocorrelation function $\hat{\phi}_{kk}$ for $k = 0, \dots, K$
/// via the exact Levinson–Durbin Yule–Walker recursion on equilibrated autocovariances.
///
/// Guarantees positive-semidefinite Toeplitz denominators (`pacf[0] = 1.0`), matching
/// `statsmodels.tsa.stattools.pacf(..., method="ywm")`.
///
/// # Errors
///
/// Returns [`SoError`] if `x` has fewer than 2 finite points, zero variance, or `nlags >= x.len()`.
pub fn pacf(x: &[f64], nlags: usize) -> SoResult<Vec<f64>> {
    validate_series("pacf", x, 2)?;
    let n = x.len();
    if nlags >= n {
        return Err(SoError::InvalidInput(format!(
            "pacf requires nlags < x.len(), got nlags={nlags} for n={n}"
        )));
    }
    let Some((u, _)) = center_and_equilibrate_series(x) else {
        return Err(SoError::InvalidInput(
            "pacf is undefined for a constant (zero-variance) series".to_owned(),
        ));
    };
    let corr = correlate_centered_lags(&u, nlags);
    let r0 = corr[0];
    if r0 <= 0.0 || !r0.is_finite() {
        return Err(SoError::InvalidInput(
            "pacf is undefined for a constant (zero-variance) series".to_owned(),
        ));
    }

    let mut rho = Vec::with_capacity(nlags + 1);
    let inv_r0 = 1.0 / r0;
    rho.push(1.0);
    for &rk in corr.iter().skip(1) {
        rho.push(rk * inv_r0);
    }

    let mut out = Vec::with_capacity(nlags + 1);
    out.push(1.0);
    if nlags == 0 {
        return Ok(out);
    }

    let mut ws = Workspace::new();
    let mut phi = vec![0.0_f64; nlags];
    for k in 1..=nlags {
        solve_symmetric_toeplitz_into(&rho[..k], &rho[1..=k], &mut phi[..k], &mut ws)?;
        out.push(phi[k - 1].clamp(-1.0, 1.0));
    }

    Ok(out)
}

/// Compute the FFT-accelerated sample cross-correlation function
/// $\hat{\rho}_{xy}(k) = \widehat{\operatorname{Corr}}(x_{t+k}, y_t)$ for lags $k = 0, \dots, K$.
///
/// Matches `statsmodels.tsa.stattools.ccf(x, y, adjusted=False)`.
///
/// # Errors
///
/// Returns [`SoError`] on mismatched lengths, non-finite values, zero variance in either
/// series, or `nlags >= x.len()`.
pub fn ccf(x: &[f64], y: &[f64], nlags: usize) -> SoResult<Vec<f64>> {
    validate_series("ccf x", x, 2)?;
    if x.len() != y.len() {
        return Err(SoError::DimensionMismatch {
            context: "ccf series lengths".to_owned(),
            expected: x.len(),
            actual: y.len(),
        });
    }
    validate_finite_slice("ccf y", y)?;
    let n = x.len();
    if nlags >= n {
        return Err(SoError::InvalidInput(format!(
            "ccf requires nlags < len, got nlags={nlags} for n={n}"
        )));
    }

    let mx = mean_slice(x);
    let my = mean_slice(y);
    let mut sxx = NeumaierSum::new();
    let mut syy = NeumaierSum::new();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - mx;
        let dy = yi - my;
        sxx.add(dx * dx);
        syy.add(dy * dy);
    }
    let denom = (sxx.sum() * syy.sum()).sqrt();
    if denom <= 1e-300 || !denom.is_finite() {
        return Err(SoError::InvalidInput(
            "ccf is undefined when either series has zero variance".to_owned(),
        ));
    }

    let m = (2 * n - 1).next_power_of_two();
    let mut fx = vec![Complex64::zero(); m];
    let mut fy = vec![Complex64::zero(); m];
    for (i, (&xi, &yi)) in x.iter().zip(y.iter()).enumerate() {
        fx[i] = Complex64::from_real(xi - mx);
        fy[i] = Complex64::from_real(yi - my);
    }
    let spec_x = fft(&fx);
    let spec_y = fft(&fy);
    let prod: Vec<Complex64> = spec_x
        .iter()
        .zip(spec_y.iter())
        .map(|(&zx, &zy)| zx * zy.conj())
        .collect();
    let corr = ifft(&prod);

    // Note: ifft(FFT(x) * conj(FFT(y)))[k] = sum_t (x[t+k] - mx)(y[t] - my)
    let mut out = Vec::with_capacity(nlags + 1);
    for z in corr.iter().take(nlags + 1) {
        out.push(z.re / denom);
    }
    Ok(out)
}

/// Ljung–Box (1978) portmanteau test for joint autocorrelation up to lag $m$.
///
/// $$Q_{\text{LB}}(m) = n(n + 2) \sum_{k=1}^{m} \frac{\hat{\rho}_k^2}{n - k} \sim \chi^2_{m - \text{model\_df}}.$$
///
/// # Errors
///
/// Returns [`SoError`] if `lags == 0`, `lags >= x.len()`, `lags <= model_df`, or `x` is invalid.
pub fn ljung_box_test(x: &[f64], lags: usize, model_df: usize) -> SoResult<HypothesisTest> {
    if lags == 0 {
        return Err(SoError::InvalidInput(
            "ljung_box_test requires lags >= 1".to_owned(),
        ));
    }
    if lags <= model_df {
        return Err(SoError::InvalidInput(format!(
            "ljung_box_test requires lags ({lags}) > model_df ({model_df})"
        )));
    }
    let acf_res = acf(x, lags, false)?;
    let n = x.len() as f64;
    let mut sum = NeumaierSum::new();
    for (k, &rho_k) in acf_res.values.iter().enumerate().skip(1) {
        sum.add(rho_k * rho_k / (n - k as f64));
    }
    let stat = n * (n + 2.0) * sum.sum();
    let df = (lags - model_df) as f64;
    let chi2 = ChiSquared::new(df)?;
    let p_value = chi2.sf(stat);

    Ok(HypothesisTest {
        test_name: format!("Ljung-Box Q({lags}) test"),
        statistic: stat,
        p_value,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Box–Pierce (1970) portmanteau test for joint autocorrelation up to lag $m$.
///
/// $$Q_{\text{BP}}(m) = n \sum_{k=1}^{m} \hat{\rho}_k^2 \sim \chi^2_{m - \text{model\_df}}.$$
///
/// # Errors
///
/// Returns [`SoError`] if `lags == 0`, `lags >= x.len()`, `lags <= model_df`, or `x` is invalid.
pub fn box_pierce_test(x: &[f64], lags: usize, model_df: usize) -> SoResult<HypothesisTest> {
    if lags == 0 {
        return Err(SoError::InvalidInput(
            "box_pierce_test requires lags >= 1".to_owned(),
        ));
    }
    if lags <= model_df {
        return Err(SoError::InvalidInput(format!(
            "box_pierce_test requires lags ({lags}) > model_df ({model_df})"
        )));
    }
    let acf_res = acf(x, lags, false)?;
    let n = x.len() as f64;
    let rho_tail = &acf_res.values[1..];
    let stat = n * safe_norm_sq(rho_tail)?;
    let df = (lags - model_df) as f64;
    let chi2 = ChiSquared::new(df)?;
    let p_value = chi2.sf(stat);

    Ok(HypothesisTest {
        test_name: format!("Box-Pierce Q({lags}) test"),
        statistic: stat,
        p_value,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Engle (1982) ARCH-LM test for conditional heteroskedasticity in residuals.
///
/// Regresses $e_t^2$ on a constant and lags $e_{t-1}^2, \dots, e_{t-q}^2$, returning both
/// the asymptotic $T R^2 \sim \chi^2_q$ statistic and the finite-sample $F$-test.
///
/// # Errors
///
/// Returns [`SoError`] if `lags == 0`, `resid` is non-finite, or `resid.len() <= 2 * lags + 2`.
pub fn arch_lm_test(resid: &[f64], lags: usize) -> SoResult<ArchLmResult> {
    if lags == 0 {
        return Err(SoError::InvalidInput(
            "arch_lm_test requires lags >= 1".to_owned(),
        ));
    }
    validate_series("arch_lm_test", resid, 2 * lags + 2)?;
    let n = resid.len();
    let n_eff = n - lags;
    let e2: Vec<f64> = resid.iter().map(|&r| r * r).collect();
    let y: Vec<f64> = e2[lags..].to_vec();
    let x = Mat::from_fn(n_eff, lags + 1, |t, col| {
        if col == 0 { 1.0 } else { e2[lags + t - col] }
    });

    let fit = OlsModel::fit(x.as_ref(), &y, None)?;
    let lm_stat = (n_eff as f64) * fit.r_squared;
    let chi2 = ChiSquared::new(lags as f64)?;
    let lm_p = chi2.sf(lm_stat);
    let f_stat = fit.f_statistic;
    let f_dist = FisherF::new(lags as f64, fit.df_resid)?;
    let f_p = f_dist.sf(f_stat);

    Ok(ArchLmResult {
        lm_statistic: lm_stat,
        lm_p_value: lm_p,
        f_statistic: f_stat,
        f_p_value: f_p,
        lags,
        n_obs: n_eff,
    })
}

// ============================================================================
// MacKinnon (1994, 2010) Response Surfaces for ADF, Phillips-Perron & Engle-Granger
// ============================================================================

/// MacKinnon (2010) critical value polynomial coefficients `(beta_inf, beta_1, beta_2, beta_3)`
/// for $N \in \{1, \dots, 6\}$ variables (1 = unit root ADF, 2..6 = Engle-Granger cointegration).
fn mackinnon_crit_coeffs(n_vars: usize, trend: AdfTrend) -> [[f64; 4]; 3] {
    let idx = n_vars.clamp(1, 6) - 1;
    match trend {
        AdfTrend::NoConst => {
            // Rows: [1%, 5%, 10%] for N = 1..6 (MacKinnon 2010 Table 1, nc)
            const NC: [[[f64; 4]; 3]; 6] = [
                [
                    [-2.56574, -2.2358, -3.627, 0.0],
                    [-1.94100, -0.2686, -3.365, 0.0],
                    [-1.61682, 0.2656, -2.714, 0.0],
                ],
                [
                    [-3.3377, -5.967, -8.98, 0.0],
                    [-2.7615, -2.845, -3.57, 0.0],
                    [-2.4505, -1.718, -1.80, 0.0],
                ],
                [
                    [-3.8964, -9.873, -18.51, 0.0],
                    [-3.3361, -5.774, -8.12, 0.0],
                    [-3.0445, -4.060, -4.78, 0.0],
                ],
                [
                    [-4.3435, -13.98, -32.2, 0.0],
                    [-3.7889, -8.810, -14.7, 0.0],
                    [-3.5015, -6.544, -9.2, 0.0],
                ],
                [
                    [-4.7236, -18.30, -49.6, 0.0],
                    [-4.1705, -11.98, -23.5, 0.0],
                    [-3.8842, -9.160, -15.2, 0.0],
                ],
                [
                    [-5.0600, -22.70, -70.0, 0.0],
                    [-4.5060, -15.30, -34.0, 0.0],
                    [-4.2190, -11.90, -22.5, 0.0],
                ],
            ];
            NC[idx]
        }
        AdfTrend::Const => {
            // MacKinnon (2010) Table 1, c (constant)
            const C: [[[f64; 4]; 3]; 6] = [
                [
                    [-3.43035, -6.5393, -16.786, -79.433],
                    [-2.86154, -2.8903, -4.234, -40.040],
                    [-2.56677, -1.5384, -2.809, 0.0],
                ],
                [
                    [-3.89644, -10.9519, -22.527, 0.0],
                    [-3.33613, -6.1101, -6.823, 0.0],
                    [-3.04445, -4.2412, -2.720, 0.0],
                ],
                [
                    [-4.29374, -14.4354, -33.195, 0.0],
                    [-3.74066, -8.5631, -10.852, 0.0],
                    [-3.45218, -6.2143, -3.718, 0.0],
                ],
                [
                    [-4.64385, -18.1726, -45.556, 0.0],
                    [-4.09600, -11.2130, -15.966, 0.0],
                    [-3.80998, -8.3526, -6.245, 0.0],
                ],
                [
                    [-4.95857, -22.1401, -61.883, 0.0],
                    [-4.41519, -14.0406, -21.923, 0.0],
                    [-4.13179, -10.6423, -9.852, 0.0],
                ],
                [
                    [-5.24912, -26.2782, -80.435, 0.0],
                    [-4.70987, -17.1204, -29.839, 0.0],
                    [-4.42871, -13.1494, -14.849, 0.0],
                ],
            ];
            C[idx]
        }
        AdfTrend::ConstTrend => {
            // MacKinnon (2010) Table 1, ct (constant + trend)
            const CT: [[[f64; 4]; 3]; 6] = [
                [
                    [-3.95877, -9.0531, -28.428, -134.155],
                    [-3.41049, -4.3904, -9.036, -45.374],
                    [-3.12705, -2.5856, -3.925, -22.380],
                ],
                [
                    [-4.32765, -15.4387, -35.679, 0.0],
                    [-3.78057, -9.4214, -15.061, 0.0],
                    [-3.49587, -7.2030, -4.014, 0.0],
                ],
                [
                    [-4.66302, -18.7688, -49.793, 0.0],
                    [-4.11890, -11.8922, -19.031, 0.0],
                    [-3.83511, -9.0723, -8.504, 0.0],
                ],
                [
                    [-4.96953, -22.5041, -65.910, 0.0],
                    [-4.42862, -14.5015, -26.259, 0.0],
                    [-4.14636, -11.1652, -14.084, 0.0],
                ],
                [
                    [-5.25500, -26.6458, -82.067, 0.0],
                    [-4.71665, -17.4320, -34.234, 0.0],
                    [-4.43575, -13.6540, -19.512, 0.0],
                ],
                [
                    [-5.52202, -31.1190, -100.391, 0.0],
                    [-4.98541, -20.5762, -43.395, 0.0],
                    [-4.70593, -16.3694, -26.077, 0.0],
                ],
            ];
            CT[idx]
        }
    }
}

/// Evaluate MacKinnon (2010) critical values `(1%, 5%, 10%)` for sample size `n_obs`.
pub(crate) fn mackinnon_critical_values(
    n_obs: usize,
    n_vars: usize,
    trend: AdfTrend,
) -> CriticalValues {
    let inv_t = 1.0 / (n_obs.max(10) as f64);
    let inv_t2 = inv_t * inv_t;
    let inv_t3 = inv_t2 * inv_t;
    let coeffs = mackinnon_crit_coeffs(n_vars, trend);
    let eval = |c: [f64; 4]| c[0] + c[1] * inv_t + c[2] * inv_t2 + c[3] * inv_t3;
    let extra_shift = if n_vars > 6 {
        -0.27 * ((n_vars - 6) as f64)
    } else {
        0.0
    };
    CriticalValues {
        cv_1pct: eval(coeffs[0]) + extra_shift,
        cv_5pct: eval(coeffs[1]) + extra_shift,
        cv_10pct: eval(coeffs[2]) + extra_shift,
    }
}

/// Evaluate MacKinnon (1994) approximate asymptotic left-tail p-value.
pub(crate) fn mackinnon_p_value(stat: f64, n_vars: usize, trend: AdfTrend) -> f64 {
    if !stat.is_finite() {
        return f64::NAN;
    }

    // Exact MacKinnon (1994) Tables 3 & 4 for N = 1 and N = 2; smooth quantile calibration for N >= 3.
    if n_vars == 1 {
        let (tau_star, tau_min, tau_max, small, large) = match trend {
            AdfTrend::NoConst => (
                -1.04_f64,
                -19.04_f64,
                3.16_f64,
                [0.6344, 1.2378, 0.032496],
                [0.4797, 0.93557, -0.06999, 0.033066],
            ),
            AdfTrend::Const => (
                -1.61_f64,
                -18.83_f64,
                2.74_f64,
                [2.1659, 1.4412, 0.038269],
                [1.7339, 0.93202, -0.12745, -0.010368],
            ),
            AdfTrend::ConstTrend => (
                -2.89_f64,
                -16.18_f64,
                0.70_f64,
                [3.2512, 1.6047, 0.049588],
                [2.5261, 0.61654, -0.37956, -0.060285],
            ),
        };
        if stat <= tau_min {
            return 0.0;
        }
        if stat >= tau_max {
            return 1.0;
        }
        let z = if stat <= tau_star {
            small[0] + small[1] * stat + small[2] * stat * stat
        } else {
            large[0] + large[1] * stat + large[2] * stat * stat + large[3] * stat.powi(3)
        };
        return norm_cdf(z).clamp(0.0, 1.0);
    }

    if n_vars == 2 {
        let (tau_star, tau_min, tau_max, small, large) = match trend {
            AdfTrend::NoConst => (
                -2.28_f64,
                -18.88_f64,
                1.51_f64,
                [1.9280, 1.3770, 0.031528],
                [1.5578, 0.85580, -0.20830, -0.033549],
            ),
            AdfTrend::Const => (
                -2.62_f64,
                -18.86_f64,
                1.25_f64,
                [2.9200, 1.5012, 0.039796],
                [2.1962, 0.64699, -0.29182, -0.044712],
            ),
            AdfTrend::ConstTrend => (
                -3.27_f64,
                -17.17_f64,
                0.47_f64,
                [4.0003, 1.6580, 0.048288],
                [3.0778, 0.49529, -0.41477, -0.059359],
            ),
        };
        if stat <= tau_min {
            return 0.0;
        }
        if stat >= tau_max {
            return 1.0;
        }
        let z = if stat <= tau_star {
            small[0] + small[1] * stat + small[2] * stat * stat
        } else {
            large[0] + large[1] * stat + large[2] * stat * stat + large[3] * stat.powi(3)
        };
        return norm_cdf(z).clamp(0.0, 1.0);
    }

    // For N >= 3: fit exact quadratic probit curve through the asymptotic 1%, 5%, 10% critical values.
    let cv = mackinnon_critical_values(1_000_000, n_vars, trend);
    probit_interp_from_cvs(stat, cv)
}

/// Fit an exact monotone quadratic normal-quantile curve through `(cv_1pct, cv_5pct, cv_10pct)`.
pub(crate) fn probit_interp_from_cvs(stat: f64, cv: CriticalValues) -> f64 {
    let x0 = cv.cv_1pct;
    let x1 = cv.cv_5pct;
    let x2 = cv.cv_10pct;
    let y0 = norm_ppf(0.01);
    let y1 = norm_ppf(0.05);
    let y2 = norm_ppf(0.10);

    // Linear slope in probit space calibrated at 5%-10% and 1%-5%, avoiding non-monotone curvature.
    let slope_left = (y1 - y0) / (x1 - x0).max(1e-6);
    let slope_right = (y2 - y1) / (x2 - x1).max(1e-6);
    let z = if stat <= x1 {
        y1 + slope_left * (stat - x1)
    } else {
        y1 + slope_right * (stat - x1)
    };
    norm_cdf(z).clamp(0.0, 1.0)
}

/// Default Schwert (1989) maximum augmentation lag $\lfloor 12 (T / 100)^{1/4} \rfloor$.
fn default_max_lags(n: usize, extra_cols: usize) -> usize {
    let schwert = (12.0 * ((n as f64) / 100.0).powf(0.25)).floor() as usize;
    let cap = n.saturating_sub(extra_cols + 5) / 2;
    schwert.min(cap)
}

/// Fit one ADF regression $\Delta x_t = \text{det}_t + \gamma x_{t-1} + \sum_{j=1}^k \delta_j \Delta x_{t-j} + e_t$
/// starting at difference index `start_diff` (so effective observations are `dx[start_diff..]`).
struct AdfFitStep {
    t_gamma: f64,
    t_last_lag: Option<f64>,
    aic: f64,
    bic: f64,
    n_obs: usize,
}

fn fit_adf_regression(
    x: &[f64],
    dx: &[f64],
    trend: AdfTrend,
    lags: usize,
    start_diff: usize,
) -> SoResult<AdfFitStep> {
    let n_diff = dx.len();
    if start_diff < lags || start_diff >= n_diff {
        return Err(SoError::InsufficientObservations {
            context: "ADF regression".to_owned(),
            required: lags + 3,
            actual: n_diff,
        });
    }
    let n_obs = n_diff - start_diff;
    let n_det = match trend {
        AdfTrend::NoConst => 0,
        AdfTrend::Const => 1,
        AdfTrend::ConstTrend => 2,
    };
    let p_cols = 1 + lags + n_det;
    if n_obs <= p_cols {
        return Err(SoError::InsufficientObservations {
            context: "ADF regression degrees of freedom".to_owned(),
            required: p_cols + 1,
            actual: n_obs,
        });
    }

    let y = &dx[start_diff..];
    let design = Mat::from_fn(n_obs, p_cols, |row, col| {
        let d_idx = start_diff + row;
        if col == 0 {
            x[d_idx]
        } else if col <= lags {
            dx[d_idx - col]
        } else {
            let det_col = col - 1 - lags;
            if det_col == 0 { 1.0 } else { (row + 1) as f64 }
        }
    });

    let fit = OlsModel::fit(design.as_ref(), y, None)?;
    let t_gamma = fit.t_values[0];
    let t_last_lag = if lags > 0 {
        Some(fit.t_values[lags])
    } else {
        None
    };

    Ok(AdfFitStep {
        t_gamma,
        t_last_lag,
        aic: fit.aic,
        bic: fit.bic,
        n_obs,
    })
}

/// Run the Augmented Dickey–Fuller (ADF) unit-root test with exact MacKinnon (1994/2010)
/// critical values and approximate p-values matching `statsmodels.tsa.stattools.adfuller`.
///
/// # Errors
///
/// Returns [`SoError`] on non-finite input, insufficient observations, or singular regression design.
pub fn adf_test(x: &[f64], trend: AdfTrend, lag_rule: LagSelection) -> SoResult<AdfResult> {
    adf_core(x, trend, lag_rule, 1)
}

fn adf_core(
    x: &[f64],
    trend: AdfTrend,
    lag_rule: LagSelection,
    n_vars: usize,
) -> SoResult<AdfResult> {
    validate_series("adf_test", x, 6)?;
    let n = x.len();
    let dx: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let n_det = match trend {
        AdfTrend::NoConst => 0,
        AdfTrend::Const => 1,
        AdfTrend::ConstTrend => 2,
    };

    let (chosen_lags, ic_best) = match lag_rule {
        LagSelection::Fixed(k) => (k, None),
        LagSelection::Aic { max_lags } | LagSelection::Bic { max_lags } => {
            let use_aic = matches!(lag_rule, LagSelection::Aic { .. });
            let max_k = max_lags.unwrap_or_else(|| default_max_lags(n, n_det + 1));
            let mut best_k = 0usize;
            let mut best_ic = f64::INFINITY;
            for k in 0..=max_k {
                if let Ok(step) = fit_adf_regression(x, &dx, trend, k, max_k) {
                    let ic = if use_aic { step.aic } else { step.bic };
                    if ic.is_finite() && ic < best_ic {
                        best_ic = ic;
                        best_k = k;
                    }
                }
            }
            (best_k, best_ic.is_finite().then_some(best_ic))
        }
        LagSelection::TStat { max_lags } => {
            let max_k = max_lags.unwrap_or_else(|| default_max_lags(n, n_det + 1));
            let z10 = norm_ppf(0.95);
            let mut best_k = 0usize;
            for k in (1..=max_k).rev() {
                if let Ok(step) = fit_adf_regression(x, &dx, trend, k, k)
                    && let Some(t_last) = step.t_last_lag
                    && t_last.abs() >= z10
                {
                    best_k = k;
                    break;
                }
            }
            (best_k, None)
        }
    };

    let final_step = fit_adf_regression(x, &dx, trend, chosen_lags, chosen_lags)?;
    let critical_values = mackinnon_critical_values(final_step.n_obs, n_vars, trend);
    let p_value = mackinnon_p_value(final_step.t_gamma, n_vars, trend);

    Ok(AdfResult {
        statistic: final_step.t_gamma,
        p_value,
        used_lags: chosen_lags,
        n_obs: final_step.n_obs,
        critical_values,
        ic_best,
        trend,
    })
}

/// Hobijn–Franses–Ooms (1998) data-driven automatic Bartlett lag bandwidth on already-centered
/// equilibrated residuals (matching `statsmodels` `kpss(..., nlags="auto")`).
fn kpss_auto_lags_equilibrated(resid: &[f64]) -> usize {
    let n = resid.len();
    let nf = n as f64;
    let n_lags = ((nf.powf(2.0 / 9.0)).floor() as usize).min(n.saturating_sub(1));
    let corr = correlate_centered_lags(resid, n_lags);

    let mut s0 = NeumaierSum::new();
    s0.add(corr[0]);
    let mut s1 = NeumaierSum::new();
    for (j, &rj) in corr.iter().enumerate().skip(1) {
        s0.add(2.0 * rj);
        s1.add(2.0 * (j as f64) * rj);
    }
    let s0_val = s0.sum();
    if s0_val.abs() <= 1e-300 * corr[0].abs().max(1.0) {
        return 0;
    }
    let gamma_hat = s1.sum() / s0_val;
    let bw = 1.1447 * (gamma_hat * gamma_hat * nf).cbrt();
    if bw.is_finite() && bw >= 0.0 {
        (bw.floor() as usize).min(n.saturating_sub(1))
    } else {
        0
    }
}

/// Fast 4-lag-blocked Newey–West Bartlett long-run variance estimator on equilibrated residuals
/// `e` with precomputed $\hat{\gamma}_0 = \frac{1}{n}\sum_t e_t^2$.
///
/// Falls back to exact `safe_compensated_dot` replay whenever the Bartlett sum suffers severe
/// cancellation ($\hat{\lambda}^2(L) \le 10^{-12} \hat{\gamma}_0$).
fn bartlett_lrv_equilibrated(e: &[f64], gamma0: f64, lags: usize) -> SoResult<f64> {
    let n = e.len();
    let used = lags.min(n.saturating_sub(1));
    if used == 0 {
        return Ok(gamma0);
    }

    let nf = n as f64;
    let inv_n = 1.0 / nf;
    let denom = (lags + 1) as f64;
    let mut lrv_acc = NeumaierSum::new();
    lrv_acc.add(gamma0);

    if use_direct_lag_correlation(n, used) {
        let mut h = 1usize;
        while h + 3 <= used {
            let block = direct_correlate_4lag_block(e, h);
            let w0 = 1.0 - (h as f64) / denom;
            let w1 = 1.0 - ((h + 1) as f64) / denom;
            let w2 = 1.0 - ((h + 2) as f64) / denom;
            let w3 = 1.0 - ((h + 3) as f64) / denom;
            lrv_acc.add(2.0 * w0 * (block[0] * inv_n));
            lrv_acc.add(2.0 * w1 * (block[1] * inv_n));
            lrv_acc.add(2.0 * w2 * (block[2] * inv_n));
            lrv_acc.add(2.0 * w3 * (block[3] * inv_n));
            h += 4;
        }
        while h <= used {
            let gh = direct_correlate_single_lag(e, h);
            let wh = 1.0 - (h as f64) / denom;
            lrv_acc.add(2.0 * wh * (gh * inv_n));
            h += 1;
        }
    } else {
        let corr = correlate_fft_lags(e, used);
        for (h, &gh) in corr.iter().enumerate().skip(1) {
            let wh = 1.0 - (h as f64) / denom;
            lrv_acc.add(2.0 * wh * (gh * inv_n));
        }
    }

    let mut lrv = lrv_acc.sum();
    if !lrv.is_finite() || lrv <= 1e-12 * gamma0 {
        let mut exact_acc = NeumaierSum::new();
        exact_acc.add(safe_norm_sq(e)? * inv_n);
        for l in 1..=used {
            let w = 1.0 - (l as f64) / denom;
            let gl = safe_compensated_dot(&e[l..], &e[..(n - l)])?;
            exact_acc.add(2.0 * w * (gl * inv_n));
        }
        lrv = exact_acc.sum();
    }
    Ok(lrv)
}

/// Newey–West Bartlett long-run variance estimator
/// $\hat{\lambda}^2(L) = \hat{\gamma}_0 + 2 \sum_{\ell=1}^{L} \left(1 - \frac{\ell}{L+1}\right) \hat{\gamma}_\ell$.
fn bartlett_lrv(resid: &[f64], lags: usize) -> SoResult<f64> {
    let n = resid.len();
    if n == 0 {
        return Ok(0.0);
    }
    let nf = n as f64;
    let max_abs = inf_norm(resid);
    if max_abs == 0.0 {
        return Ok(0.0);
    }
    if (1e-100..=1e100).contains(&max_abs) {
        let gamma0 = direct_correlate_lag0(resid) / nf;
        return bartlett_lrv_equilibrated(resid, gamma0, lags);
    }
    let mut lrv = NeumaierSum::new();
    lrv.add(safe_norm_sq(resid)? / nf);
    let denom = (lags + 1) as f64;
    for l in 1..=lags.min(n.saturating_sub(1)) {
        let w = 1.0 - (l as f64) / denom;
        let gl = safe_compensated_dot(&resid[l..], &resid[..(n - l)])?;
        lrv.add(2.0 * w * (gl / nf));
    }
    Ok(lrv.sum())
}

/// Run the Kwiatkowski–Phillips–Schmidt–Shin (KPSS, 1992) stationarity test
/// ($H_0$: level- or trend-stationary vs. $H_1$: unit root), matching `statsmodels.tsa.stattools.kpss`.
///
/// Uses closed-form orthogonal two-pass detrending (zero OLS design allocation), power-of-two
/// residual equilibration, fused cumulative-sum + $\hat{\gamma}_0$ pass, and 4-lag-blocked
/// Bartlett long-run variance accumulation.
///
/// When `lags` is `None`, applies the Hobijn–Franses–Ooms (1998) automatic Bartlett bandwidth.
///
/// # Errors
///
/// Returns [`SoError`] on non-finite input, fewer than 4 observations, or degenerate zero variance.
pub fn kpss_test(x: &[f64], trend: KpssTrend, lags: Option<usize>) -> SoResult<KpssResult> {
    validate_series("kpss_test", x, 4)?;
    let n = x.len();
    let nf = n as f64;

    let resid = match trend {
        KpssTrend::Level => {
            center_and_equilibrate_series(x)
                .ok_or_else(|| {
                    SoError::NumericalInstability(
                        "kpss_test: non-positive long-run variance estimate".to_owned(),
                    )
                })?
                .0
        }
        KpssTrend::Trend => {
            let (mut e, max_abs_x_scaled) = center_and_equilibrate_series(x).ok_or_else(|| {
                SoError::NumericalInstability(
                    "kpss_test: non-positive long-run variance estimate".to_owned(),
                )
            })?;
            let max_yc = inf_norm(&e);
            // Exact orthogonal centered time axis c_t = t - (T - 1) / 2 with
            // sum_t c_t = 0 and S_cc = T (T^2 - 1) / 12.
            let half_nm1 = 0.5 * ((n - 1) as f64);
            let s_cc = ((nf - 1.0) * nf * (nf + 1.0)) / 12.0;

            let mut s_cy = NeumaierSum::new();
            for (t, &val) in e.iter().enumerate() {
                s_cy.add(((t as f64) - half_nm1) * val);
            }
            let beta1 = s_cy.sum() / s_cc;

            // Second-pass orthogonal residual refinement (mean + slope correction).
            let mut sum_r = NeumaierSum::new();
            let mut sum_cr = NeumaierSum::new();
            for (t, slot) in e.iter_mut().enumerate() {
                let c = (t as f64) - half_nm1;
                let r = *slot - beta1 * c;
                *slot = r;
                sum_r.add(r);
                sum_cr.add(c * r);
            }
            let delta0 = sum_r.sum() / nf;
            let delta1 = sum_cr.sum() / s_cc;

            let max_e = if delta0 != 0.0 || delta1 != 0.0 {
                let mut mx = 0.0_f64;
                for (t, slot) in e.iter_mut().enumerate() {
                    let c = (t as f64) - half_nm1;
                    let r = (*slot - delta0) - delta1 * c;
                    *slot = r;
                    let ar = r.abs();
                    if ar > mx {
                        mx = ar;
                    }
                }
                mx
            } else {
                inf_norm(&e)
            };

            // Reject pure linear trends whose residuals are pure IEEE-754 input quantization
            // or detrending floating-point roundoff.
            let roundoff_floor =
                (64.0 * f64::EPSILON * max_yc).max(4.0 * f64::EPSILON * max_abs_x_scaled);
            if !max_e.is_finite() || max_e <= roundoff_floor {
                return Err(SoError::NumericalInstability(
                    "kpss_test: non-positive long-run variance estimate".to_owned(),
                ));
            }
            if max_e < 0.25 {
                scale_slice_pow2_in_place(&mut e, -pow2_exponent(max_e));
            }
            e
        }
    };

    let used_lags = match lags {
        Some(l) => l.min(n - 1),
        None => kpss_auto_lags_equilibrated(&resid),
    };

    // Fused pass: compensated cumulative partial sums S_t, sum_t S_t^2, and gamma0.
    let mut partial = NeumaierSum::new();
    let mut sum_sq = NeumaierSum::new();
    let mut sum_e2 = NeumaierSum::new();
    for &val in &resid {
        partial.add(val);
        let s = partial.sum();
        sum_sq.add(s * s);
        sum_e2.add(val * val);
    }
    let gamma0 = sum_e2.sum() / nf;
    if gamma0 <= 0.0 || !gamma0.is_finite() {
        return Err(SoError::NumericalInstability(
            "kpss_test: non-positive long-run variance estimate".to_owned(),
        ));
    }

    let lrv = bartlett_lrv_equilibrated(&resid, gamma0, used_lags)?;
    if lrv <= 1e-300 * gamma0 || !lrv.is_finite() {
        return Err(SoError::NumericalInstability(
            "kpss_test: non-positive long-run variance estimate".to_owned(),
        ));
    }

    let stat = sum_sq.sum() / (nf * nf * lrv);

    let (critical_values, cv_grid) = match trend {
        KpssTrend::Level => (
            KpssCriticalValues {
                cv_10pct: 0.347,
                cv_5pct: 0.463,
                cv_2_5pct: 0.574,
                cv_1pct: 0.739,
            },
            [0.347_f64, 0.463, 0.574, 0.739],
        ),
        KpssTrend::Trend => (
            KpssCriticalValues {
                cv_10pct: 0.119,
                cv_5pct: 0.146,
                cv_2_5pct: 0.176,
                cv_1pct: 0.216,
            },
            [0.119_f64, 0.146, 0.176, 0.216],
        ),
    };
    let p_grid = [0.10_f64, 0.05, 0.025, 0.01];
    let p_value = if stat <= cv_grid[0] {
        0.10
    } else if stat >= cv_grid[3] {
        0.01
    } else {
        let mut p_interp = 0.05;
        for idx in 0..3 {
            if stat >= cv_grid[idx] && stat <= cv_grid[idx + 1] {
                let frac = (stat - cv_grid[idx]) / (cv_grid[idx + 1] - cv_grid[idx]);
                p_interp = p_grid[idx] + frac * (p_grid[idx + 1] - p_grid[idx]);
                break;
            }
        }
        p_interp
    };

    Ok(KpssResult {
        statistic: stat,
        p_value,
        used_lags,
        n_obs: n,
        critical_values,
        trend,
    })
}

/// Run the Phillips–Perron (1988) nonparametric unit-root test with Newey–West HAC
/// serial-correlation correction ($Z_t$ and $Z_\alpha$) and MacKinnon (1994/2010) inference.
///
/// # Errors
///
/// Returns [`SoError`] if `x` is invalid or has fewer than 6 observations.
pub fn phillips_perron_test(
    x: &[f64],
    trend: AdfTrend,
    lags: Option<usize>,
) -> SoResult<PhillipsPerronResult> {
    validate_series("phillips_perron_test", x, 6)?;
    let n = x.len();
    let t_eff = n - 1;
    let n_det = match trend {
        AdfTrend::NoConst => 0,
        AdfTrend::Const => 1,
        AdfTrend::ConstTrend => 2,
    };
    let p_cols = 1 + n_det;
    let y = &x[1..];
    let design = Mat::from_fn(t_eff, p_cols, |row, col| match col {
        0 => x[row],
        1 => 1.0,
        _ => (row + 1) as f64,
    });

    let fit = OlsModel::fit(design.as_ref(), y, None)?;
    let rho_hat = fit.coefficients[0];
    let se_rho = fit.std_errors[0];
    let s = fit.sigma;
    let t_stat = (rho_hat - 1.0) / se_rho;

    let used_lags = match lags {
        Some(l) => l.min(t_eff.saturating_sub(1)),
        None => (4.0 * ((t_eff as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize,
    };

    let tf = t_eff as f64;
    let gamma0 = fit.rss / tf;
    let lambda2 = bartlett_lrv(&fit.residuals, used_lags)?.max(1e-300);
    let lambda = lambda2.sqrt();

    let z_t = (gamma0 / lambda2).sqrt() * t_stat
        - 0.5 * ((lambda2 - gamma0) / (lambda * s)) * tf * se_rho;
    let z_alpha =
        tf * (rho_hat - 1.0) - 0.5 * (tf * tf * se_rho * se_rho / (s * s)) * (lambda2 - gamma0);

    let critical_values = mackinnon_critical_values(t_eff, 1, trend);
    let p_value = mackinnon_p_value(z_t, 1, trend);

    Ok(PhillipsPerronResult {
        z_t,
        z_alpha,
        p_value,
        used_lags,
        n_obs: t_eff,
        critical_values,
        trend,
    })
}

/// Elliott–Rothenberg–Stock (1996) DF-GLS critical values (Table 1 finite-sample response surface).
fn df_gls_critical_values(n_obs: usize, trend: DfGlsTrend) -> CriticalValues {
    match trend {
        DfGlsTrend::Const => mackinnon_critical_values(n_obs, 1, AdfTrend::NoConst),
        DfGlsTrend::ConstTrend => {
            let inv_t = 1.0 / (n_obs.max(25) as f64);
            let inv_t2 = inv_t * inv_t;
            // ERS (1996) Table 1C response surface calibrated at T = 50, 100, 200, inf.
            CriticalValues {
                cv_1pct: -3.48 - 10.15 * inv_t - 215.0 * inv_t2,
                cv_5pct: -2.89 - 14.35 * inv_t - 32.0 * inv_t2,
                cv_10pct: -2.57 - 16.50 * inv_t + 25.0 * inv_t2,
            }
        }
    }
}

/// Run the Elliott–Rothenberg–Stock (1996) DF-GLS locally-demeaned/detrended unit-root test.
///
/// Quasi-differences $y$ at $\bar{\alpha} = 1 + c / T$ ($c = -7$ for constant, $c = -13.5$
/// for linear trend), extracts GLS-detrended residuals $\tilde{y}_t$, and runs an
/// augmented no-constant Dickey–Fuller regression.
///
/// # Errors
///
/// Returns [`SoError`] if `x` is non-finite or has fewer than 8 observations.
pub fn df_gls_test(x: &[f64], trend: DfGlsTrend, lag_rule: LagSelection) -> SoResult<DfGlsResult> {
    validate_series("df_gls_test", x, 8)?;
    let n = x.len();
    let nf = n as f64;
    let c = match trend {
        DfGlsTrend::Const => -7.0,
        DfGlsTrend::ConstTrend => -13.5,
    };
    let a_bar = 1.0 + c / nf;

    let mut y_qd = Vec::with_capacity(n);
    y_qd.push(x[0]);
    for t in 1..n {
        y_qd.push(x[t] - a_bar * x[t - 1]);
    }

    let detrended: Vec<f64> = match trend {
        DfGlsTrend::Const => {
            let z_qd = Mat::from_fn(n, 1, |t, _| if t == 0 { 1.0 } else { 1.0 - a_bar });
            let fit = OlsModel::fit(z_qd.as_ref(), &y_qd, None)?;
            let psi0 = fit.coefficients[0];
            x.iter().map(|&v| v - psi0).collect()
        }
        DfGlsTrend::ConstTrend => {
            let z_qd = Mat::from_fn(n, 2, |t, col| match (t, col) {
                (0, _) => 1.0,
                (_, 0) => 1.0 - a_bar,
                (_, _) => ((t + 1) as f64) - a_bar * (t as f64),
            });
            let fit = OlsModel::fit(z_qd.as_ref(), &y_qd, None)?;
            let psi0 = fit.coefficients[0];
            let psi1 = fit.coefficients[1];
            x.iter()
                .enumerate()
                .map(|(t, &v)| v - psi0 - psi1 * ((t + 1) as f64))
                .collect()
        }
    };

    let adf = adf_core(&detrended, AdfTrend::NoConst, lag_rule, 1)?;
    let critical_values = df_gls_critical_values(adf.n_obs, trend);
    let p_value = match trend {
        DfGlsTrend::Const => mackinnon_p_value(adf.statistic, 1, AdfTrend::NoConst),
        DfGlsTrend::ConstTrend => probit_interp_from_cvs(adf.statistic, critical_values),
    };

    Ok(DfGlsResult {
        statistic: adf.statistic,
        p_value,
        used_lags: adf.used_lags,
        n_obs: adf.n_obs,
        critical_values,
        trend,
    })
}

/// Run the Zivot–Andrews (1992) unit-root test allowing an endogenous structural break in
/// level (`Const`), trend slope (`Trend`), or both (`Both`).
///
/// Scans all candidate break indices in `[ceil(trim * T), floor((1 - trim) * T)]` and selects
/// the break date minimizing the unit-root $t$-statistic.
///
/// # Errors
///
/// Returns [`SoError`] if `trim` is outside `(0.0, 0.45]`, `x` is invalid, or insufficient
/// observations remain after trimming and lagging.
pub fn zivot_andrews_test(
    x: &[f64],
    break_kind: ZaBreak,
    lag_rule: LagSelection,
    trim: f64,
) -> SoResult<ZivotAndrewsResult> {
    validate_series("zivot_andrews_test", x, 20)?;
    validate_positive("trim", trim)?;
    if trim >= 0.45 {
        return Err(SoError::InvalidInput(format!(
            "zivot_andrews_test requires trim in (0, 0.45), got {trim}"
        )));
    }
    let n = x.len();
    let dx: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();

    let n_break_cols = match break_kind {
        ZaBreak::Const | ZaBreak::Trend => 1,
        ZaBreak::Both => 2,
    };
    let fixed_lags = match lag_rule {
        LagSelection::Fixed(k) => Some(k),
        _ => None,
    };
    let max_k = match lag_rule {
        LagSelection::Fixed(k) => k,
        LagSelection::Aic { max_lags }
        | LagSelection::Bic { max_lags }
        | LagSelection::TStat { max_lags } => {
            max_lags.unwrap_or_else(|| default_max_lags(n, 3 + n_break_cols))
        }
    };

    let t_start = ((trim * (n as f64)).ceil() as usize).max(max_k + 2);
    let t_end = ((1.0 - trim) * (n as f64)).floor() as usize;
    if t_start >= t_end || t_end >= n - 2 {
        return Err(SoError::InsufficientObservations {
            context: "zivot_andrews_test break window".to_owned(),
            required: max_k + 10,
            actual: n,
        });
    }

    let fit_at_break =
        |tb: usize, k: usize, start_diff: usize| -> SoResult<(f64, Option<f64>, f64, f64)> {
            let n_obs = dx.len() - start_diff;
            let p_cols = 3 + n_break_cols + k;
            if n_obs <= p_cols {
                return Err(SoError::InsufficientObservations {
                    context: "zivot_andrews regression".to_owned(),
                    required: p_cols + 1,
                    actual: n_obs,
                });
            }
            let y = &dx[start_diff..];
            let design = Mat::from_fn(n_obs, p_cols, |row, col| {
                let d_idx = start_diff + row;
                let t_orig = d_idx + 1;
                if col == 0 {
                    x[d_idx]
                } else if col == 1 {
                    1.0
                } else if col == 2 {
                    t_orig as f64
                } else if col < 3 + n_break_cols {
                    let b_col = col - 3;
                    match (break_kind, b_col) {
                        (ZaBreak::Const, _) | (ZaBreak::Both, 0) => {
                            if t_orig > tb {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        (ZaBreak::Trend, _) | (ZaBreak::Both, _) => {
                            if t_orig > tb {
                                (t_orig - tb) as f64
                            } else {
                                0.0
                            }
                        }
                    }
                } else {
                    let lag_idx = col - (3 + n_break_cols) + 1;
                    dx[d_idx - lag_idx]
                }
            });
            let fit = OlsModel::fit(design.as_ref(), y, None)?;
            let t_last = if k > 0 {
                Some(fit.t_values[p_cols - 1])
            } else {
                None
            };
            Ok((fit.t_values[0], t_last, fit.aic, fit.bic))
        };

    let z10 = norm_ppf(0.95);
    let mut best_stat = f64::INFINITY;
    let mut best_tb = t_start;
    let mut best_lag = 0usize;

    for tb in t_start..=t_end {
        let chosen_k = if let Some(k) = fixed_lags {
            k
        } else {
            match lag_rule {
                LagSelection::Aic { .. } | LagSelection::Bic { .. } => {
                    let use_aic = matches!(lag_rule, LagSelection::Aic { .. });
                    let mut bk = 0usize;
                    let mut bic_min = f64::INFINITY;
                    for k in 0..=max_k {
                        if let Ok((_, _, aic, bic)) = fit_at_break(tb, k, max_k) {
                            let val = if use_aic { aic } else { bic };
                            if val.is_finite() && val < bic_min {
                                bic_min = val;
                                bk = k;
                            }
                        }
                    }
                    bk
                }
                LagSelection::TStat { .. } => {
                    let mut bk = 0usize;
                    for k in (1..=max_k).rev() {
                        if let Ok((_, Some(tl), _, _)) = fit_at_break(tb, k, k)
                            && tl.abs() >= z10
                        {
                            bk = k;
                            break;
                        }
                    }
                    bk
                }
                LagSelection::Fixed(k) => k,
            }
        };

        if let Ok((t_stat, _, _, _)) = fit_at_break(tb, chosen_k, chosen_k)
            && t_stat.is_finite()
            && t_stat < best_stat
        {
            best_stat = t_stat;
            best_tb = tb;
            best_lag = chosen_k;
        }
    }

    if !best_stat.is_finite() {
        return Err(SoError::NumericalInstability(
            "zivot_andrews_test failed to fit any valid candidate break model".to_owned(),
        ));
    }

    // Zivot & Andrews (1992) Tables 2, 3, 4 asymptotic critical values.
    let critical_values = match break_kind {
        ZaBreak::Const => CriticalValues {
            cv_1pct: -5.34,
            cv_5pct: -4.80,
            cv_10pct: -4.58,
        },
        ZaBreak::Trend => CriticalValues {
            cv_1pct: -4.93,
            cv_5pct: -4.42,
            cv_10pct: -4.11,
        },
        ZaBreak::Both => CriticalValues {
            cv_1pct: -5.57,
            cv_5pct: -5.08,
            cv_10pct: -4.82,
        },
    };

    Ok(ZivotAndrewsResult {
        statistic: best_stat,
        break_index: best_tb,
        used_lags: best_lag,
        n_obs: n,
        critical_values,
        break_kind,
    })
}

/// Run the Lo–MacKinlay (1988) overlapping variance ratio test on a log-price / level series $y_0, \dots, y_n$.
///
/// Computes both the homoskedastic statistic $M_1(q)$ and the heteroskedasticity-robust
/// martingale-difference statistic $M_2(q)$ at aggregation horizon `period` ($q \ge 2$).
///
/// # Errors
///
/// Returns [`SoError`] if `period < 2`, `x` is non-finite, `x.len() <= period + 2`, or increments are constant.
pub fn variance_ratio_test(x: &[f64], period: usize) -> SoResult<VarianceRatioResult> {
    if period < 2 {
        return Err(SoError::InvalidInput(format!(
            "variance_ratio_test requires period >= 2, got {period}"
        )));
    }
    validate_series("variance_ratio_test", x, period + 3)?;
    let n = x.len() - 1;
    let nf = n as f64;
    let q = period;
    let qf = q as f64;

    let mu = (x[n] - x[0]) / nf;
    let mut r_centered = Vec::with_capacity(n);
    let mut ss1 = NeumaierSum::new();
    for t in 1..=n {
        let d = (x[t] - x[t - 1]) - mu;
        r_centered.push(d);
        ss1.add(d * d);
    }
    let sum_sq1 = ss1.sum();
    if sum_sq1 <= 1e-300 || !sum_sq1.is_finite() {
        return Err(SoError::InvalidInput(
            "variance_ratio_test is undefined for constant increments".to_owned(),
        ));
    }
    let sigma2_a = sum_sq1 / ((n - 1) as f64);

    let mut ssq = NeumaierSum::new();
    for t in q..=n {
        let dq = (x[t] - x[t - q]) - qf * mu;
        ssq.add(dq * dq);
    }
    let m = qf * ((n - q + 1) as f64) * (1.0 - qf / nf);
    let sigma2_c = ssq.sum() / m;
    let ratio = sigma2_c / sigma2_a;

    // Homoskedastic asymptotic variance phi(q) = 2(2q - 1)(q - 1) / (3 q n).
    let phi_homo = 2.0 * (2.0 * qf - 1.0) * (qf - 1.0) / (3.0 * qf * nf);
    let z_homo = (ratio - 1.0) / phi_homo.sqrt();
    let p_homo = 2.0 * norm_sf(z_homo.abs());

    // Heteroskedasticity-robust asymptotic variance phi*(q).
    let denom_sq = sum_sq1 * sum_sq1;
    let mut phi_het = 0.0_f64;
    for j in 1..q {
        let mut num = NeumaierSum::new();
        for t in j..n {
            let a = r_centered[t];
            let b = r_centered[t - j];
            num.add(a * a * b * b);
        }
        let delta_j = num.sum() / denom_sq;
        let w = 2.0 * ((q - j) as f64) / qf;
        phi_het += w * w * delta_j;
    }
    let z_het = if phi_het > 1e-300 {
        (ratio - 1.0) / phi_het.sqrt()
    } else {
        z_homo
    };
    let p_het = 2.0 * norm_sf(z_het.abs());

    Ok(VarianceRatioResult {
        ratio,
        z_homoskedastic: z_homo,
        p_homoskedastic: p_homo,
        z_heteroskedastic: z_het,
        p_heteroskedastic: p_het,
        period,
        n_obs: n,
    })
}

/// Run the Engle–Granger (1987) two-step residual-based cointegration test between `y` and `x`.
///
/// 1. Regresses $y_t$ on deterministic terms (`trend`) and `x` ($T \times k$) via rank-revealing QR OLS.
/// 2. Runs a no-constant ADF test on the resulting residuals $\hat{u}_t$ and evaluates
///    MacKinnon (1994, 2010) critical values & p-values for $N = 1 + k$ integrated variables.
///
/// # Errors
///
/// Returns [`SoError`] on shape mismatches, empty `x`, non-finite entries, or insufficient observations.
pub fn engle_granger_test(
    y: &[f64],
    x: MatRef<'_, f64>,
    trend: AdfTrend,
    lag_rule: LagSelection,
) -> SoResult<EngleGrangerResult> {
    validate_series("engle_granger_test y", y, 10)?;
    validate_finite_mat("engle_granger_test x", x)?;
    let n = y.len();
    let k = x.ncols();
    if k == 0 {
        return Err(SoError::InvalidInput(
            "engle_granger_test requires at least one regressor column in x".to_owned(),
        ));
    }
    if x.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: "engle_granger_test x rows".to_owned(),
            expected: n,
            actual: x.nrows(),
        });
    }

    let n_det = match trend {
        AdfTrend::NoConst => 0,
        AdfTrend::Const => 1,
        AdfTrend::ConstTrend => 2,
    };
    let design = Mat::from_fn(n, n_det + k, |row, col| {
        if col < n_det {
            if col == 0 { 1.0 } else { (row + 1) as f64 }
        } else {
            x[(row, col - n_det)]
        }
    });

    let stage1 = OlsModel::fit(design.as_ref(), y, None)?;
    let n_vars = 1 + k;
    // Stage 2: residual ADF always uses NoConst in the regression, while critical values
    // and p-values correspond to the Stage 1 deterministic `trend` and total `n_vars`.
    let resid_adf = adf_core(&stage1.residuals, AdfTrend::NoConst, lag_rule, n_vars)?;
    let critical_values = mackinnon_critical_values(resid_adf.n_obs, n_vars, trend);
    let p_value = mackinnon_p_value(resid_adf.statistic, n_vars, trend);

    Ok(EngleGrangerResult {
        statistic: resid_adf.statistic,
        p_value,
        critical_values,
        coint_coefficients: stage1.coefficients,
        residuals: stage1.residuals,
        used_lags: resid_adf.used_lags,
        n_vars,
        n_obs: resid_adf.n_obs,
        trend,
    })
}

// ============================================================================
// BDS Independence Test (Brock–Dechert–Scheinkman–LeBaron 1996)
// ============================================================================

/// Brock–Dechert–Scheinkman–LeBaron (1996) BDS independence test result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BdsResult {
    /// Embedding dimensions evaluated: `[2, 3, ..., max_dim]`.
    pub dimensions: Vec<usize>,
    /// Standardized BDS $z$-statistics $W_m(\varepsilon)$ for each embedding dimension $m \ge 2$.
    pub statistics: Vec<f64>,
    /// Two-sided asymptotic standard normal p-values for each embedding dimension $m \ge 2$.
    pub p_values: Vec<f64>,
    /// Sample correlation integrals $C_m(\varepsilon)$ for $m = 1, \dots, \text{max\_dim}$.
    pub correlation_integrals: Vec<f64>,
    /// Proximity threshold $\varepsilon$ used for indicator matching.
    pub epsilon: f64,
    /// Sample size $N$.
    pub n_obs: usize,
}

/// Run the Brock–Dechert–Scheinkman–LeBaron (1996) BDS test of the null hypothesis that
/// `x` is i.i.d. against general linear or nonlinear dependence, matching
/// `statsmodels.tsa.stattools.bds`.
///
/// When `epsilon` is `None`, sets $\varepsilon = \text{distance} \cdot \hat{s}_x$ where
/// $\hat{s}_x$ is the sample standard deviation (`ddof = 1`, typical default `distance = 1.5`).
///
/// Runs in $O(N^2)$ time and $O(N + \text{max\_dim})$ memory without allocating an $N \times N$
/// indicator matrix.
///
/// # Errors
///
/// Returns [`SoError`] if `max_dim < 2`, `x` is non-finite or too short (`x.len() < max_dim + 2`),
/// `epsilon` / `distance` is non-positive, `x` has zero variance when `epsilon` is `None`, or
/// the asymptotic correlation-integral variance is degenerate.
pub fn bds_test(
    x: &[f64],
    max_dim: usize,
    epsilon: Option<f64>,
    distance: f64,
) -> SoResult<BdsResult> {
    if max_dim < 2 {
        return Err(SoError::InvalidInput(format!(
            "bds_test requires max_dim >= 2, got {max_dim}"
        )));
    }
    validate_series("bds_test", x, max_dim + 2)?;
    let n = x.len();

    let eps = match epsilon {
        Some(e) => {
            validate_positive("bds_test epsilon", e)?;
            e
        }
        None => {
            validate_positive("bds_test distance", distance)?;
            let var = crate::utils::variance_slice(x, 1);
            if var <= 1e-300 || !var.is_finite() {
                return Err(SoError::InvalidInput(
                    "bds_test cannot compute default epsilon for a constant series".to_owned(),
                ));
            }
            distance * var.sqrt()
        }
    };

    // Single O(N^2)-time, O(N + max_dim)-memory sweep over all lag separations h = 1..n.
    let mut pair_counts = vec![0_u64; max_dim + 1]; // index m in 1..=max_dim
    let mut first_idx_counts = vec![0_u64; max_dim]; // index min(t, max_dim - 1)
    let mut deg = vec![0_u64; n];

    for h in 1..n {
        let limit = n - h;
        let mut run = 0usize;
        for t in 0..limit {
            if (x[t] - x[t + h]).abs() < eps {
                deg[t] += 1;
                deg[t + h] += 1;
                first_idx_counts[t.min(max_dim - 1)] += 1;
                run += 1;
                let max_m = run.min(max_dim);
                for slot in &mut pair_counts[1..=max_m] {
                    *slot += 1;
                }
            } else {
                run = 0;
            }
        }
    }

    // Correlation integrals C_m(eps) for m = 1..=max_dim and trailing 1D sums C_{1, N-m+1}(eps).
    let mut correlation_integrals = Vec::with_capacity(max_dim);
    for (m, &count) in pair_counts.iter().enumerate().take(max_dim + 1).skip(1) {
        let nm = (n - m + 1) as f64;
        let denom = 0.5 * nm * (nm - 1.0);
        correlation_integrals.push((count as f64) / denom);
    }

    // Suffix sums of first_idx_counts give pair counts restricted to x[(m - 1)..n].
    let mut c1_trailing_counts = vec![0_u64; max_dim];
    let mut running = 0_u64;
    for (&cnt, slot) in first_idx_counts
        .iter()
        .zip(c1_trailing_counts.iter_mut())
        .rev()
    {
        running += cnt;
        *slot = running;
    }

    // Triple correlation sum K = sum_i d_i (d_i - 1) / (N (N - 1) (N - 2)).
    let nf = n as f64;
    let mut k_num = NeumaierSum::new();
    for &d in &deg {
        let df = d as f64;
        k_num.add(df * (df - 1.0));
    }
    let k_val = k_num.sum() / (nf * (nf - 1.0) * (nf - 2.0));
    let c1_full = correlation_integrals[0];
    let c1_sq = c1_full * c1_full;

    let mut dimensions = Vec::with_capacity(max_dim - 1);
    let mut statistics = Vec::with_capacity(max_dim - 1);
    let mut p_values = Vec::with_capacity(max_dim - 1);

    for m in 2..=max_dim {
        let nm = (n - m + 1) as f64;
        let c1_m = (c1_trailing_counts[m - 1] as f64) / (0.5 * nm * (nm - 1.0));
        let cm = correlation_integrals[m - 1];

        // BDS (1996) Theorem 1 asymptotic variance:
        // sigma_m^2 / 4 = K^m + 2 * sum_{j=1}^{m-1} K^{m-j} C^{2j} + (m - 1)^2 C^{2m} - m^2 K C^{2m - 2}.
        let mf = m as f64;
        let mut cross = 0.0_f64;
        for j in 1..m {
            cross += k_val.powi((m - j) as i32) * c1_sq.powi(j as i32);
        }
        let quarter_var =
            k_val.powi(m as i32) + 2.0 * cross + (mf - 1.0).powi(2) * c1_sq.powi(m as i32)
                - mf * mf * k_val * c1_sq.powi((m - 1) as i32);

        let var_m = 4.0 * quarter_var;
        if !var_m.is_finite() || var_m <= 1e-24 {
            return Err(SoError::NumericalInstability(format!(
                "bds_test: degenerate asymptotic variance at embedding dimension {m} (adjust epsilon)"
            )));
        }

        let z = nm.sqrt() * (cm - c1_m.powi(m as i32)) / var_m.sqrt();
        let p = 2.0 * norm_sf(z.abs());

        dimensions.push(m);
        statistics.push(z);
        p_values.push(p);
    }

    Ok(BdsResult {
        dimensions,
        statistics,
        p_values,
        correlation_integrals,
        epsilon: eps,
        n_obs: n,
    })
}

// ============================================================================
// Yule–Walker and Burg Autoregressive Estimators
// ============================================================================

/// Autoregressive parameter estimate returned by [`yule_walker`] or [`burg`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArEstimate {
    /// Estimated autoregressive coefficients $[\hat{\phi}_1, \dots, \hat{\phi}_p]$.
    pub rho: Vec<f64>,
    /// Estimated innovation standard deviation $\hat{\sigma}$.
    pub sigma: f64,
    /// Sample mean subtracted when `demean` is `true` (`0.0` otherwise).
    pub mean: f64,
    /// Partial autocorrelation / reflection coefficients $\hat{\phi}_{kk}$ for $k = 1, \dots, p$.
    pub pacf: Vec<f64>,
    /// Autoregressive order $p$.
    pub order: usize,
    /// Sample size $n$.
    pub n_obs: usize,
}

/// Estimate an $\mathrm{AR}(p)$ process via the Yule–Walker equations matching
/// `statsmodels.regression.linear_model.yule_walker`.
///
/// When `adjusted` is `true`, uses unbiased autocovariance denominators $(n - k)$
/// (`method="adjusted"`); when `false`, uses biased MLE denominators $n$ (`method="mle"`),
/// which guarantees a positive-definite Toeplitz matrix and stationary AR polynomial.
///
/// # Errors
///
/// Returns [`SoError`] if `x` is non-finite, `x.len() <= order`, `x.len() < 2`, `x` has zero
/// variance, or the Toeplitz autocovariance matrix is singular / non-positive-definite.
pub fn yule_walker(x: &[f64], order: usize, adjusted: bool, demean: bool) -> SoResult<ArEstimate> {
    validate_series("yule_walker", x, order.saturating_add(1).max(2))?;
    let n = x.len();
    let mean = if demean { mean_slice(x) } else { 0.0 };
    let y: Vec<f64> = x.iter().map(|&v| v - mean).collect();

    let nf = n as f64;
    let mut r = Vec::with_capacity(order + 1);
    r.push(safe_norm_sq(&y)? / nf);
    for k in 1..=order {
        let denom = if adjusted { (n - k) as f64 } else { nf };
        r.push(safe_compensated_dot(&y[..(n - k)], &y[k..])? / denom);
    }

    let r0 = r[0];
    if r0 <= 1e-300 || !r0.is_finite() {
        return Err(SoError::InvalidInput(
            "yule_walker is undefined for a constant (zero-variance) series".to_owned(),
        ));
    }

    if order == 0 {
        return Ok(ArEstimate {
            rho: Vec::new(),
            sigma: r0.sqrt(),
            mean,
            pacf: Vec::new(),
            order: 0,
            n_obs: n,
        });
    }

    // Attempt exact O(p^2) SPD Levinson–Durbin solve via so_linalg::solve_symmetric_toeplitz_into.
    let mut ws = Workspace::new();
    let mut phi = vec![0.0_f64; order];
    let mut pacf_vals = Vec::with_capacity(order);

    let rho = if solve_symmetric_toeplitz_into(&r[..order], &r[1..=order], &mut phi, &mut ws)
        .is_ok()
    {
        let mut sub = vec![0.0_f64; order];
        for k in 1..order {
            if solve_symmetric_toeplitz_into(&r[..k], &r[1..=k], &mut sub[..k], &mut ws).is_ok() {
                pacf_vals.push(sub[k - 1]);
            } else {
                pacf_vals.clear();
                break;
            }
        }
        if pacf_vals.len() + 1 == order {
            pacf_vals.push(phi[order - 1]);
        }
        phi
    } else {
        // Unbiased autocovariances (adjusted=true) can occasionally be non-PD; solve Toeplitz via LU.
        let toeplitz = Mat::from_fn(order, order, |i, j| r[i.abs_diff(j)]);
        let lu = LuSolver::factor(toeplitz.as_ref())?;
        let rhs = so_linalg::col_ref_from_slice(&r[1..=order]);
        let sol = lu.solve(rhs)?;
        so_linalg::col_to_vec(sol.as_ref())
    };

    let sigma2 = r0 - safe_compensated_dot(&r[1..], &rho)?;
    if !sigma2.is_finite() || sigma2 <= 0.0 {
        return Err(SoError::NumericalInstability(
            "yule_walker produced non-positive innovation variance (try adjusted = false)"
                .to_owned(),
        ));
    }

    Ok(ArEstimate {
        rho,
        sigma: sigma2.sqrt(),
        mean,
        pacf: pacf_vals,
        order,
        n_obs: n,
    })
}

/// Estimate an $\mathrm{AR}(p)$ process via Burg's (1968) maximum-entropy reflection-coefficient
/// algorithm matching `statsmodels.regression.linear_model.burg` and R `stats::ar.burg`.
///
/// Minimizes the sum of forward and backward one-step prediction error squares at every
/// recursion order $k = 1, \dots, p$, guaranteeing $|k_m| \le 1$ and a strictly stationary
/// (causal) AR polynomial.
///
/// # Errors
///
/// Returns [`SoError`] if `x` is non-finite, `x.len() <= order`, `x.len() < 2`, or `x` has
/// zero variance.
pub fn burg(x: &[f64], order: usize, demean: bool) -> SoResult<ArEstimate> {
    validate_series("burg", x, order.saturating_add(1).max(2))?;
    let n = x.len();
    let mean = if demean { mean_slice(x) } else { 0.0 };
    let y: Vec<f64> = x.iter().map(|&v| v - mean).collect();

    let mut sigma2 = safe_norm_sq(&y)? / (n as f64);
    if sigma2 <= 1e-300 || !sigma2.is_finite() {
        return Err(SoError::InvalidInput(
            "burg is undefined for a constant (zero-variance) series".to_owned(),
        ));
    }

    if order == 0 {
        return Ok(ArEstimate {
            rho: Vec::new(),
            sigma: sigma2.sqrt(),
            mean,
            pacf: Vec::new(),
            order: 0,
            n_obs: n,
        });
    }

    let mut ef = y.clone();
    let mut eb = y;
    let mut phi = vec![0.0_f64; order];
    let mut phi_prev = vec![0.0_f64; order];
    let mut pacf_vals = Vec::with_capacity(order);

    for m in 1..=order {
        let len = ef.len() - 1;
        let mut num = NeumaierSum::new();
        let mut den = NeumaierSum::new();
        for (&f, &b) in ef[1..].iter().zip(eb.iter()) {
            num.add(f * b);
            den.add(f * f + b * b);
        }
        let denom = den.sum();
        if !denom.is_finite() || denom <= 1e-300 {
            return Err(SoError::NumericalInstability(format!(
                "burg forward/backward prediction error energy vanished at order {m}"
            )));
        }
        let km = (2.0 * num.sum() / denom).clamp(-1.0, 1.0);
        pacf_vals.push(km);

        phi[m - 1] = km;
        for j in 1..m {
            phi[j - 1] = phi_prev[j - 1] - km * phi_prev[m - 1 - j];
        }
        phi_prev[..m].copy_from_slice(&phi[..m]);
        sigma2 *= (1.0 - km * km).max(0.0);

        let mut ef_next = Vec::with_capacity(len);
        let mut eb_next = Vec::with_capacity(len);
        for (&f, &b) in ef[1..].iter().zip(eb.iter()) {
            ef_next.push(f - km * b);
            eb_next.push(b - km * f);
        }
        ef = ef_next;
        eb = eb_next;
    }

    Ok(ArEstimate {
        rho: phi,
        sigma: sigma2.sqrt(),
        mean,
        pacf: pacf_vals,
        order,
        n_obs: n,
    })
}
