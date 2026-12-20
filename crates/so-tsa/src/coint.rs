//! Cointegration testing and long-run cointegrating regression estimators:
//!
//! - [`andrews_bandwidth`]: Andrews (1991) AR(1) plug-in automatic HAC bandwidth selection
//!   for Bartlett, Parzen, and Quadratic Spectral kernels.
//! - [`phillips_ouliaris_test`]: Phillips & Ouliaris (1990) residual-based cointegration
//!   tests ($\hat{Z}_\alpha$ and $\hat{Z}_t$).
//! - [`fit_dols`]: Stock & Watson (1993) Dynamic OLS (DOLS) with leads and lags of $\Delta x_t$.
//! - [`fit_fmols`]: Phillips & Hansen (1990) Fully Modified OLS (FMOLS) with nonparametric
//!   endogeneity and second-order serial-correlation bias corrections.
//! - [`fit_ccr`]: Park (1992) Canonical Cointegrating Regression (CCR) via canonical
//!   data transformations.
//!
//! Designed for full statistical parity with `arch.unitroot.cointegration` and R `cointReg`.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, HacKernel, SoError, SoResult, validate_non_negative};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, accurate_mean_and_residuals, col_ref_from_slice, col_to_vec, dot,
    gram_xtx, l2_norm, mat_axpy_in_place, mat_mul, mat_mul_t, mat_scal_in_place, mat_vec_mul,
    validate_finite_mat,
};
use so_reg::OlsModel;
use so_special::{NeumaierSum, norm_ppf, norm_sf};

use crate::tests_ts::{
    AdfTrend, CriticalValues, mackinnon_critical_values, mackinnon_p_value, probit_interp_from_cvs,
};
use crate::utils::{
    invert_symmetric_safe, safe_compensated_dot, safe_compensated_gemv_into, safe_norm_sq,
    serde_mat, symmetrize, validate_series,
};

/// Phillips–Ouliaris (1990) residual-based cointegration test statistic variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoTestType {
    /// Normalized bias statistic $\hat{Z}_\alpha$.
    Za,
    /// Studentized $t$-type statistic $\hat{Z}_t$ (default).
    #[default]
    Zt,
}

/// Deterministic trend specification for cointegration tests and cointegrating regressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CointTrend {
    /// No deterministic terms (`"n"`).
    NoConst,
    /// Constant intercept only (`"c"`).
    #[default]
    Const,
    /// Constant intercept plus linear time trend (`"ct"`).
    ConstTrend,
}

impl CointTrend {
    #[inline]
    fn n_det(self) -> usize {
        match self {
            Self::NoConst => 0,
            Self::Const => 1,
            Self::ConstTrend => 2,
        }
    }

    #[inline]
    fn to_adf_trend(self) -> AdfTrend {
        match self {
            Self::NoConst => AdfTrend::NoConst,
            Self::Const => AdfTrend::Const,
            Self::ConstTrend => AdfTrend::ConstTrend,
        }
    }
}

/// Phillips–Ouliaris (1990) residual-based cointegration test result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhillipsOuliarisResult {
    /// Test statistic ($\hat{Z}_t$ or $\hat{Z}_\alpha$).
    pub statistic: f64,
    /// Approximate left-tail p-value.
    pub p_value: f64,
    /// Critical values at the 1%, 5%, and 10% significance levels.
    pub critical_values: CriticalValues,
    /// Statistic variant (`Za` or `Zt`).
    pub test_type: PoTestType,
    /// Deterministic trend specification in the first-stage cointegrating regression.
    pub trend: CointTrend,
    /// HAC kernel used for long-run variance estimation.
    pub kernel: HacKernel,
    /// HAC bandwidth used (either user-supplied or Andrews 1991 automatic).
    pub bandwidth: f64,
    /// First-stage OLS cointegrating regression coefficients (deterministic terms followed by $x$ slopes).
    pub coint_coefficients: Vec<f64>,
    /// First-stage cointegrating residuals $\hat{u}_t$.
    pub residuals: Vec<f64>,
    /// Total number of $I(1)$ variables $N = 1 + k$.
    pub n_vars: usize,
    /// Effective sample size $T - 1$ of the residual autoregression.
    pub n_obs: usize,
}

/// Configuration for cointegrating regression estimators ([`fit_dols`], [`fit_fmols`], [`fit_ccr`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CointRegConfig {
    /// Deterministic trend specification (`NoConst`, `Const`, or `ConstTrend`).
    pub trend: CointTrend,
    /// HAC kernel used for long-run variance / covariance estimation (default [`HacKernel::Bartlett`]).
    pub kernel: HacKernel,
    /// Optional explicit HAC bandwidth (`None` selects automatically via [`andrews_bandwidth`]).
    pub bandwidth: Option<f64>,
    /// Number of lags of $\Delta x_t$ in DOLS (`None` selects automatically; ignored by FMOLS/CCR).
    pub lags: Option<usize>,
    /// Number of leads of $\Delta x_t$ in DOLS (`None` mirrors `lags` or selects automatically; ignored by FMOLS/CCR).
    pub leads: Option<usize>,
    /// Apply finite-sample degrees-of-freedom scaling $n / (n - p)$ to covariance (default `false`).
    pub df_adjust: bool,
    /// Significance level $\alpha \in (0, 1)$ for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for CointRegConfig {
    fn default() -> Self {
        Self {
            trend: CointTrend::Const,
            kernel: HacKernel::Bartlett,
            bandwidth: None,
            lags: None,
            leads: None,
            df_adjust: false,
            alpha: 0.05,
        }
    }
}

impl CointRegConfig {
    fn validate(&self) -> SoResult<()> {
        if !self.alpha.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "CointRegConfig::alpha".to_owned(),
                index: 0,
            });
        }
        if self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "CointRegConfig::alpha must lie strictly in (0, 1), got {}",
                self.alpha
            )));
        }
        if let Some(bw) = self.bandwidth {
            validate_non_negative("CointRegConfig::bandwidth", bw)?;
        }
        Ok(())
    }
}

/// Fitted cointegrating regression result returned by [`fit_dols`], [`fit_fmols`], or [`fit_ccr`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CointRegFit {
    /// Estimator identifier (`"DOLS"`, `"FMOLS"`, or `"CCR"`).
    pub method: String,
    /// Estimated coefficients for deterministic terms followed by $I(1)$ cointegrating regressors.
    pub coefficients: Vec<f64>,
    /// Estimated cointegrating slope vector $\hat{\beta} \in \mathbb{R}^k$ on `x`.
    pub coint_vector: Vec<f64>,
    /// Estimated deterministic trend coefficients (length 0, 1, or 2 according to `trend`).
    pub det_coefficients: Vec<f64>,
    /// Asymptotic covariance matrix of `coefficients` ($(n_{\text{det}} + k) \times (n_{\text{det}} + k)$).
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Asymptotic standard errors of `coefficients`.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics $\hat{\theta}_j / \widehat{\mathrm{SE}}_j$.
    pub z_values: Vec<f64>,
    /// Two-sided asymptotic normal p-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals at level $1 - \alpha$ for `coefficients`.
    pub conf_int: Vec<ConfInt>,
    /// Cointegrating residuals $y_t - d_t^\top \hat{\gamma} - x_t^\top \hat{\beta}$ over the effective sample.
    pub residuals: Vec<f64>,
    /// Estimated conditional long-run residual variance ($\hat{\omega}_{11 \cdot 2}$ for FMOLS/CCR, $\hat{\omega}_{ee}$ for DOLS).
    pub long_run_variance: f64,
    /// HAC bandwidth used.
    pub bandwidth: f64,
    /// HAC kernel used.
    pub kernel: HacKernel,
    /// Deterministic trend specification.
    pub trend: CointTrend,
    /// Number of lags of $\Delta x_t$ used (`Some(p)` for DOLS, `None` for FMOLS/CCR).
    pub lags: Option<usize>,
    /// Number of leads of $\Delta x_t$ used (`Some(q)` for DOLS, `None` for FMOLS/CCR).
    pub leads: Option<usize>,
    /// Effective number of observations used in estimation.
    pub n_obs: usize,
    /// Number of $I(1)$ cointegrating regressors $k$.
    pub n_coint_vars: usize,
    /// Coefficient of determination $R^2$ of the cointegrating equation over the effective sample.
    pub r_squared: f64,
}

// ============================================================================
// Andrews (1991) Bandwidth & Long-Run Covariance Primitives
// ============================================================================

/// Evaluate HAC lag kernel weight $k(z)$ at normalized lag ratio $z = \ell / b \ge 0$.
fn hac_kernel_weight(kernel: HacKernel, z: f64) -> f64 {
    let az = z.abs();
    match kernel {
        HacKernel::Bartlett => {
            if az < 1.0 {
                1.0 - az
            } else {
                0.0
            }
        }
        HacKernel::Parzen => {
            if az <= 0.5 {
                1.0 - 6.0 * az * az + 6.0 * az * az * az
            } else if az <= 1.0 {
                let om = 1.0 - az;
                2.0 * om * om * om
            } else {
                0.0
            }
        }
        HacKernel::QuadraticSpectral => {
            if az <= 1e-12 {
                1.0
            } else {
                let x = 1.2 * PI * az;
                let term = x.sin() / x - x.cos();
                3.0 * term / (x * x)
            }
        }
    }
}

/// Compute the Andrews (1991) AR(1) plug-in optimal HAC bandwidth $b^*$ for a $T \times p$
/// residual or moment-score matrix `u` under the specified [`HacKernel`].
///
/// Uses univariate AR(1) approximating models across each column of `u` with equal weights,
/// matching Andrews (1991, Section 6) and `arch.covariance.kernel`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `u` has zero columns, [`SoError::InsufficientObservations`]
/// if `u.nrows() < 3`, or [`SoError::NonFiniteInput`] if `u` contains non-finite values.
pub fn andrews_bandwidth(u: MatRef<'_, f64>, kernel: HacKernel) -> SoResult<f64> {
    let n = u.nrows();
    let p = u.ncols();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "andrews_bandwidth requires at least one column".to_owned(),
        ));
    }
    if n < 3 {
        return Err(SoError::InsufficientObservations {
            context: "andrews_bandwidth".to_owned(),
            required: 3,
            actual: n,
        });
    }
    validate_finite_mat("andrews_bandwidth u", u)?;

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    let mut col_buf = Vec::new();
    let mut err_buf = vec![0.0_f64; n - 1];
    for j in 0..p {
        let col_view = u.col(j).map_err(so_linalg::map_error)?;
        let col_slice: &[f64] = if let Some(s) = col_view.try_as_col_major_slice() {
            s
        } else {
            col_buf.clear();
            col_buf.extend((0..n).map(|t| u[(t, j)]));
            &col_buf
        };
        let xx = safe_norm_sq(&col_slice[..(n - 1)])?;
        if xx <= 1e-24 {
            continue;
        }
        let s_xy = safe_compensated_dot(&col_slice[..(n - 1)], &col_slice[1..])?;
        let rho = (s_xy / xx).clamp(-0.97, 0.97);
        for (slot, (&curr, &prev)) in err_buf
            .iter_mut()
            .zip(col_slice[1..].iter().zip(col_slice[..(n - 1)].iter()))
        {
            *slot = curr - rho * prev;
        }
        let sigma2 = safe_norm_sq(&err_buf)? / ((n - 1) as f64);
        let sigma4 = sigma2 * sigma2;
        let om_rho = 1.0 - rho;
        let op_rho = 1.0 + rho;

        den += sigma4 / om_rho.powi(4);
        match kernel {
            HacKernel::Bartlett => {
                num += 4.0 * rho * rho * sigma4 / (om_rho.powi(6) * op_rho * op_rho);
            }
            HacKernel::Parzen | HacKernel::QuadraticSpectral => {
                num += 4.0 * rho * rho * sigma4 / om_rho.powi(8);
            }
        }
    }

    if den <= 0.0 || num <= 0.0 || !num.is_finite() || !den.is_finite() {
        return Ok(0.0);
    }

    let alpha = num / den;
    let nf = n as f64;
    let bw = match kernel {
        HacKernel::Bartlett => 1.1447 * (alpha * nf).cbrt(),
        HacKernel::Parzen => 2.6614 * (alpha * nf).powf(0.2),
        HacKernel::QuadraticSpectral => 1.3221 * (alpha * nf).powf(0.2),
    };
    if bw.is_finite() {
        Ok(bw.clamp(0.0, (n - 1) as f64))
    } else {
        Ok(0.0)
    }
}

/// Long-run covariance decomposition for a $T \times m$ stationary residual matrix $V$:
/// - `gamma0`: contemporaneous covariance $\hat{\Gamma}_0 = \frac{1}{T} V^\top V$
/// - `delta`: one-sided long-run covariance $\hat{\Delta} = \hat{\Gamma}_0 + \sum_{j \ge 1} k_j \hat{\Gamma}_j^\top$
///   where $\hat{\Gamma}_j = \frac{1}{T} \sum_{t=j}^{T-1} v_t v_{t-j}^\top$, so
///   $\hat{\Delta}_{ab} = \frac{1}{T}\sum_t v_{t,a} v_{t,b} + \sum_{j \ge 1} k_j \frac{1}{T}\sum_t v_{t-j, a} v_{t, b}$
/// - `omega`: symmetric two-sided long-run covariance $\hat{\Omega} = \hat{\Delta} + \hat{\Delta}^\top - \hat{\Gamma}_0$
struct LongRunCov {
    gamma0: Mat<f64>,
    delta: Mat<f64>,
    omega: Mat<f64>,
    bandwidth: f64,
}

fn compute_long_run_cov(
    v: MatRef<'_, f64>,
    kernel: HacKernel,
    bandwidth: Option<f64>,
) -> SoResult<LongRunCov> {
    let n = v.nrows();
    let m = v.ncols();
    let nf = n as f64;

    let bw = match bandwidth {
        Some(b) => {
            validate_non_negative("bandwidth", b)?;
            b.min((n - 1) as f64)
        }
        None => andrews_bandwidth(v, kernel)?,
    };

    let mut gamma0 = gram_xtx(v)?;
    mat_scal_in_place(1.0 / nf, gamma0.as_mut())?;
    symmetrize(&mut gamma0)?;

    let mut delta = gamma0.clone();
    let (max_lag, b_eff) = if bw <= 0.0 {
        (0usize, 1.0_f64)
    } else {
        match kernel {
            HacKernel::QuadraticSpectral => (n.saturating_sub(1), bw),
            HacKernel::Bartlett | HacKernel::Parzen => {
                let ml = (bw.floor() as usize).min(n.saturating_sub(1));
                (ml, (ml + 1) as f64)
            }
        }
    };

    let mut col_buf = Vec::new();
    let mut col_out = vec![0.0_f64; m];
    for lag in 1..=max_lag {
        let w = hac_kernel_weight(kernel, (lag as f64) / b_eff);
        if w.abs() <= 1e-15 {
            continue;
        }
        let scale = w / nf;
        let len = n - lag;
        let v_prev_t = v.subrows(0, len).map_err(so_linalg::map_error)?.transpose();
        let v_curr = v.subrows(lag, len).map_err(so_linalg::map_error)?;
        for b in 0..m {
            let col_b = v_curr.col(b).map_err(so_linalg::map_error)?;
            let col_slice: &[f64] = if let Some(s) = col_b.try_as_col_major_slice() {
                s
            } else {
                col_buf.clear();
                col_buf.extend((0..len).map(|s| v_curr[(s, b)]));
                &col_buf
            };
            // (Gamma_lag^T)_{a, b} = (1/T) sum_{t=lag}^{T-1} v_{t-lag, a} * v_{t, b}
            safe_compensated_gemv_into(0.0, &mut col_out, scale, v_prev_t, col_slice)?;
            for (a, &val) in col_out.iter().enumerate() {
                delta[(a, b)] += val;
            }
        }
    }

    let mut omega = delta.clone();
    mat_axpy_in_place(1.0, delta.as_ref().transpose(), omega.as_mut())?;
    mat_axpy_in_place(-1.0, gamma0.as_ref(), omega.as_mut())?;
    symmetrize(&mut omega)?;

    Ok(LongRunCov {
        gamma0,
        delta,
        omega,
        bandwidth: bw,
    })
}

// ============================================================================
// Phillips–Ouliaris (1990) Residual-Based Cointegration Test
// ============================================================================

/// Phillips & Ouliaris (1990) Tables Ia–Ic asymptotic critical values for $\hat{Z}_\alpha$
/// ($k = 1, \dots, 5$ stochastic $I(1)$ regressors, i.e., $N = 2, \dots, 6$ variables).
fn po_za_critical_values(n_vars: usize, trend: CointTrend) -> CriticalValues {
    let k = n_vars.saturating_sub(1).max(1);
    let idx = k.min(5) - 1;
    let table: [[f64; 3]; 5] = match trend {
        CointTrend::NoConst => [
            [-22.83, -15.64, -12.54],
            [-29.27, -21.48, -17.99],
            [-36.16, -27.85, -23.77],
            [-42.87, -33.48, -29.17],
            [-48.85, -39.09, -34.48],
        ],
        CointTrend::Const => [
            [-28.32, -20.49, -17.04],
            [-34.17, -26.09, -22.19],
            [-41.13, -32.06, -27.58],
            [-47.51, -37.15, -32.74],
            [-53.80, -43.22, -38.13],
        ],
        CointTrend::ConstTrend => [
            [-35.42, -27.09, -23.19],
            [-40.33, -31.61, -27.58],
            [-46.45, -36.57, -32.27],
            [-52.66, -42.45, -37.65],
            [-59.35, -47.97, -42.90],
        ],
    };
    let extra = if k > 5 { -6.0 * ((k - 5) as f64) } else { 0.0 };
    let row = table[idx];
    CriticalValues {
        cv_1pct: row[0] + extra,
        cv_5pct: row[1] + extra,
        cv_10pct: row[2] + extra,
    }
}

/// Validate `(y, x)` inputs shared by cointegration tests and estimators.
fn validate_coint_inputs(
    context: &str,
    y: &[f64],
    x: MatRef<'_, f64>,
    min_n: usize,
) -> SoResult<()> {
    validate_series(&format!("{context} y"), y, min_n)?;
    validate_finite_mat(&format!("{context} x"), x)?;
    if x.ncols() == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context} requires at least one regressor column in x"
        )));
    }
    if x.nrows() != y.len() {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} x rows"),
            expected: y.len(),
            actual: x.nrows(),
        });
    }
    Ok(())
}

/// Build the $[D, X]$ cointegrating regression design matrix for observations `row_start..row_end`.
fn build_coint_design(
    x: MatRef<'_, f64>,
    trend: CointTrend,
    row_start: usize,
    row_end: usize,
) -> Mat<f64> {
    let n_eff = row_end - row_start;
    let n_det = trend.n_det();
    let k = x.ncols();
    Mat::from_fn(n_eff, n_det + k, |i, col| {
        let t = row_start + i;
        if col < n_det {
            if col == 0 { 1.0 } else { (t + 1) as f64 }
        } else {
            x[(t, col - n_det)]
        }
    })
}

/// Run the Phillips–Ouliaris (1990) residual-based cointegration test ($\hat{Z}_\alpha$ or $\hat{Z}_t$)
/// for $H_0$: no cointegration between `y` and `x`, matching `arch.unitroot.cointegration.phillips_ouliaris`.
///
/// # Errors
///
/// Returns [`SoError`] on mismatched dimensions, empty `x`, non-finite inputs, negative bandwidth,
/// fewer than 10 observations, or degenerate zero residual variance.
pub fn phillips_ouliaris_test(
    y: &[f64],
    x: MatRef<'_, f64>,
    trend: CointTrend,
    test_type: PoTestType,
    kernel: HacKernel,
    bandwidth: Option<f64>,
) -> SoResult<PhillipsOuliarisResult> {
    validate_coint_inputs("phillips_ouliaris_test", y, x, 10)?;
    if let Some(bw) = bandwidth {
        validate_non_negative("phillips_ouliaris_test bandwidth", bw)?;
    }

    let n = y.len();
    let k = x.ncols();
    let n_vars = 1 + k;

    // Stage 1: Static cointegrating OLS regression.
    let design = build_coint_design(x, trend, 0, n);
    let stage1 = OlsModel::fit(design.as_ref(), y, None)?;
    let u = &stage1.residuals;

    // Stage 2: No-intercept AR(1) on first-stage residuals: u_t = alpha * u_{t-1} + k_t.
    let t_eff = n - 1;
    let tf = t_eff as f64;
    let u_lag_ss = safe_norm_sq(&u[..t_eff])?;
    if !u_lag_ss.is_finite() || u_lag_ss <= 1e-300 {
        return Err(SoError::NumericalInstability(
            "phillips_ouliaris_test: first-stage residuals have zero variance".to_owned(),
        ));
    }
    let alpha_hat = safe_compensated_dot(&u[..t_eff], &u[1..])? / u_lag_ss;
    let k_mat = Mat::from_fn(t_eff, 1, |i, _| u[i + 1] - alpha_hat * u[i]);

    let lrc = compute_long_run_cov(k_mat.as_ref(), kernel, bandwidth)?;
    let gamma0 = lrc.gamma0[(0, 0)];
    let lambda = lrc.delta[(0, 0)] - gamma0;
    let omega2 = lrc.omega[(0, 0)];
    if !omega2.is_finite() || omega2 <= 1e-300 {
        return Err(SoError::NumericalInstability(
            "phillips_ouliaris_test: non-positive long-run residual variance".to_owned(),
        ));
    }

    let alpha_star = alpha_hat - (tf * lambda) / u_lag_ss;
    let (statistic, critical_values, p_value) = match test_type {
        PoTestType::Za => {
            let z_alpha = tf * (alpha_star - 1.0);
            let cv = po_za_critical_values(n_vars, trend);
            let p = probit_interp_from_cvs(z_alpha, cv);
            (z_alpha, cv, p)
        }
        PoTestType::Zt => {
            let z_t = (alpha_star - 1.0) * (u_lag_ss / omega2).sqrt();
            let adf_trend = trend.to_adf_trend();
            let cv = mackinnon_critical_values(t_eff, n_vars, adf_trend);
            let p = mackinnon_p_value(z_t, n_vars, adf_trend);
            (z_t, cv, p)
        }
    };

    Ok(PhillipsOuliarisResult {
        statistic,
        p_value,
        critical_values,
        test_type,
        trend,
        kernel,
        bandwidth: lrc.bandwidth,
        coint_coefficients: stage1.coefficients,
        residuals: stage1.residuals,
        n_vars,
        n_obs: t_eff,
    })
}

// ============================================================================
// Cointegrating Regression Estimators: DOLS, FMOLS, CCR
// ============================================================================

/// Assemble standardized inference vectors and [`CointRegFit`] from point estimates,
/// asymptotic covariance, residuals, and metadata.
struct CointFitBuild {
    method: &'static str,
    coefficients: Vec<f64>,
    vcov: Mat<f64>,
    residuals: Vec<f64>,
    y_eff: Vec<f64>,
    long_run_variance: f64,
    bandwidth: f64,
    kernel: HacKernel,
    trend: CointTrend,
    lags: Option<usize>,
    leads: Option<usize>,
    n_coint_vars: usize,
    alpha: f64,
}

fn build_coint_reg_fit(input: CointFitBuild) -> SoResult<CointRegFit> {
    let p = input.coefficients.len();
    let n_obs = input.residuals.len();
    let n_det = input.trend.n_det();
    let z_crit = norm_ppf(1.0 - 0.5 * input.alpha);
    let level = 1.0 - input.alpha;

    let mut std_errors = Vec::with_capacity(p);
    let mut z_values = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    let mut conf_int = Vec::with_capacity(p);

    for (j, &coef) in input.coefficients.iter().enumerate() {
        let se = input.vcov[(j, j)].max(0.0).sqrt();
        let z = if se > 0.0 { coef / se } else { 0.0 };
        let pv = if se > 0.0 {
            2.0 * norm_sf(z.abs())
        } else {
            1.0
        };
        let half = z_crit * se;
        std_errors.push(se);
        z_values.push(z);
        p_values.push(pv);
        conf_int.push(ConfInt::new(coef - half, coef + half, level)?);
    }

    let rss_norm = l2_norm(&input.residuals);
    let tss_norm = if input.trend == CointTrend::NoConst {
        l2_norm(&input.y_eff)
    } else if input.y_eff.is_empty() {
        0.0
    } else {
        l2_norm(&accurate_mean_and_residuals(&input.y_eff)?.residuals)
    };
    let r_squared = if tss_norm > 0.0 {
        1.0 - (rss_norm / tss_norm).powi(2)
    } else {
        0.0
    };

    let det_coefficients = input.coefficients[..n_det].to_vec();
    let coint_vector = input.coefficients[n_det..].to_vec();

    Ok(CointRegFit {
        method: input.method.to_owned(),
        coefficients: input.coefficients,
        coint_vector,
        det_coefficients,
        vcov: input.vcov,
        std_errors,
        z_values,
        p_values,
        conf_int,
        residuals: input.residuals,
        long_run_variance: input.long_run_variance,
        bandwidth: input.bandwidth,
        kernel: input.kernel,
        trend: input.trend,
        lags: input.lags,
        leads: input.leads,
        n_obs,
        n_coint_vars: input.n_coint_vars,
        r_squared,
    })
}

/// Build the Stock–Watson DOLS augmented design matrix $[D, X, \Delta X_{t+q}, \dots, \Delta X_{t-p}]$
/// for rows `t_start..t_end` (where `t_start >= lags + 1` and `t_end <= T - leads`).
fn build_dols_matrix(
    x: MatRef<'_, f64>,
    dx: MatRef<'_, f64>,
    trend: CointTrend,
    lags: usize,
    leads: usize,
    t_start: usize,
    t_end: usize,
) -> Mat<f64> {
    let n_eff = t_end - t_start;
    let n_det = trend.n_det();
    let k = x.ncols();
    let n_shifts = lags + leads + 1;
    let p_total = n_det + k + n_shifts * k;

    Mat::from_fn(n_eff, p_total, |row, col| {
        let t = t_start + row;
        if col < n_det {
            if col == 0 { 1.0 } else { (t + 1) as f64 }
        } else if col < n_det + k {
            x[(t, col - n_det)]
        } else {
            let rem = col - (n_det + k);
            let shift_idx = rem / k;
            let var_idx = rem % k;
            // shift_idx = 0 => -leads (i.e. t + leads); shift_idx = leads + lags => +lags (i.e. t - lags)
            // Recall dx row `r` stores x[r + 1] - x[r], i.e., Delta x_{r + 1}.
            let t_dx = t + leads - shift_idx;
            dx[(t_dx - 1, var_idx)]
        }
    })
}

/// Fit Stock & Watson (1993) Dynamic OLS (DOLS) cointegrating regression:
///
/// $$y_t = d_t^\top \gamma + x_t^\top \beta + \sum_{j = -q}^{p} \Delta x_{t - j}^\top \delta_j + e_t$$
///
/// with HAC long-run residual variance inference matching `arch.unitroot.cointegration.DynamicOLS`.
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs, insufficient observations for the requested leads/lags,
/// or singular design matrix.
pub fn fit_dols(y: &[f64], x: MatRef<'_, f64>, config: &CointRegConfig) -> SoResult<CointRegFit> {
    config.validate()?;
    validate_coint_inputs("fit_dols", y, x, 10)?;

    let n = y.len();
    let k = x.ncols();
    let n_det = config.trend.n_det();
    let dx = Mat::from_fn(n - 1, k, |i, j| x[(i + 1, j)] - x[(i, j)]);

    let (lags, leads) = match (config.lags, config.leads) {
        (Some(p), Some(q)) => (p, q),
        (Some(p), None) => (p, p),
        (None, Some(q)) => (q, q),
        (None, None) => {
            // Automatic symmetric lag/lead selection via BIC on a common effective sample.
            let nw_cap = (4.0 * ((n as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize;
            let mut max_l = nw_cap;
            while max_l > 0 {
                let n_common = n.saturating_sub(1 + 2 * max_l);
                let p_cols = n_det + k + (2 * max_l + 1) * k;
                if n_common > p_cols + 4 {
                    break;
                }
                max_l -= 1;
            }
            let t_start_c = max_l + 1;
            let t_end_c = n - max_l;
            let y_common = &y[t_start_c..t_end_c];
            let mut best_l = 0usize;
            let mut best_bic = f64::INFINITY;
            for l in 0..=max_l {
                let w_try =
                    build_dols_matrix(x, dx.as_ref(), config.trend, l, l, t_start_c, t_end_c);
                if let Ok(fit_try) = OlsModel::fit(w_try.as_ref(), y_common, None)
                    && fit_try.bic.is_finite()
                    && fit_try.bic < best_bic
                {
                    best_bic = fit_try.bic;
                    best_l = l;
                }
            }
            (best_l, best_l)
        }
    };

    let p_coint = n_det + k;
    let p_total = p_coint + (lags + leads + 1) * k;
    let min_t = lags + leads + 1 + p_total + 1;
    if n < min_t {
        return Err(SoError::InsufficientObservations {
            context: "fit_dols".to_owned(),
            required: min_t,
            actual: n,
        });
    }

    let t_start = lags + 1;
    let t_end = n - leads;
    let n_eff = t_end - t_start;
    let y_eff = y[t_start..t_end].to_vec();
    let w_mat = build_dols_matrix(x, dx.as_ref(), config.trend, lags, leads, t_start, t_end);

    let qr = ColPivQrSolver::factor(w_mat.as_ref(), None)?;
    if !qr.is_full_rank() {
        return Err(SoError::SingularMatrix(
            "fit_dols design matrix is rank-deficient".to_owned(),
        ));
    }
    let theta_full = col_to_vec(qr.solve_ls(col_ref_from_slice(&y_eff))?.as_ref());
    let fitted_dols = mat_vec_mul(w_mat.as_ref(), &theta_full)?;
    let e_mat = Mat::from_fn(n_eff, 1, |i, _| y_eff[i] - fitted_dols[i]);

    let lrc = compute_long_run_cov(e_mat.as_ref(), config.kernel, config.bandwidth)?;
    let omega_ee = lrc.omega[(0, 0)];
    if !omega_ee.is_finite() || omega_ee < 0.0 {
        return Err(SoError::NumericalInstability(
            "fit_dols produced invalid long-run residual variance".to_owned(),
        ));
    }

    let wtw_inv = qr.xtx_pinv()?;
    let df_scale = if config.df_adjust {
        (n_eff as f64) / ((n_eff - p_total) as f64)
    } else {
        1.0
    };
    let cov_scale = omega_ee * df_scale;
    let mut vcov = Mat::from_fn(p_coint, p_coint, |i, j| cov_scale * wtw_inv[(i, j)]);
    symmetrize(&mut vcov)?;

    let coefficients = theta_full[..p_coint].to_vec();
    let coint_design = build_coint_design(x, config.trend, t_start, t_end);
    let fitted_coint = mat_vec_mul(coint_design.as_ref(), &coefficients)?;
    let residuals: Vec<f64> = y_eff
        .iter()
        .zip(fitted_coint.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();

    build_coint_reg_fit(CointFitBuild {
        method: "DOLS",
        coefficients,
        vcov,
        residuals,
        y_eff,
        long_run_variance: omega_ee,
        bandwidth: lrc.bandwidth,
        kernel: config.kernel,
        trend: config.trend,
        lags: Some(lags),
        leads: Some(leads),
        n_coint_vars: k,
        alpha: config.alpha,
    })
}

/// Shared first-stage OLS + residual innovation matrix $W = [u_1, u_2]$ and long-run covariance
/// components used by both [`fit_fmols`] and [`fit_ccr`].
struct FmolsCcrStage1 {
    u2: Mat<f64>,
    w_mat: Mat<f64>,
    beta_ols: Vec<f64>,
    lrc: LongRunCov,
    omega_12_inv22: Vec<f64>,
    omega_11_2: f64,
}

fn prepare_fmols_ccr_stage1(
    y: &[f64],
    x: MatRef<'_, f64>,
    config: &CointRegConfig,
) -> SoResult<FmolsCcrStage1> {
    let n = y.len();
    let k = x.ncols();
    let n_det = config.trend.n_det();
    let n_eff = n - 1;

    // Stage 1 static OLS over full sample 0..n.
    let z_full = build_coint_design(x, config.trend, 0, n);
    let stage1 = OlsModel::fit(z_full.as_ref(), y, None)?;
    let u1_full = &stage1.residuals;
    let beta_ols = stage1.coefficients[n_det..].to_vec();

    // First differences Delta x_t (for t = 1..n); demean when linear trend is present
    // (regressing Delta x_t on non-zero Delta d_t = 1 per Hansen 1992 / Phillips-Hansen 1990).
    let mut u2 = Mat::from_fn(n_eff, k, |i, j| x[(i + 1, j)] - x[(i, j)]);
    if config.trend == CointTrend::ConstTrend {
        let nf = n_eff as f64;
        for j in 0..k {
            let mut s = NeumaierSum::new();
            for i in 0..n_eff {
                s.add(u2[(i, j)]);
            }
            let mean_j = s.sum() / nf;
            for i in 0..n_eff {
                u2[(i, j)] -= mean_j;
            }
        }
    }

    // Joint innovation matrix W = [u_1t, u_2t'] for t = 1..n (shape n_eff x (1 + k)).
    let w_mat = Mat::from_fn(n_eff, 1 + k, |i, j| {
        if j == 0 {
            u1_full[i + 1]
        } else {
            u2[(i, j - 1)]
        }
    });

    let lrc = compute_long_run_cov(w_mat.as_ref(), config.kernel, config.bandwidth)?;
    let omega_22 = lrc
        .omega
        .as_ref()
        .submatrix(1, 1, k, k)
        .map_err(so_linalg::map_error)?;
    let omega_22_inv = invert_symmetric_safe(omega_22)?;
    let omega_21: Vec<f64> = (0..k).map(|i| lrc.omega[(i + 1, 0)]).collect();
    // omega_22^{-1} omega_21 == (omega_12 omega_22^{-1})^T since omega is symmetric.
    let omega_12_inv22 = mat_vec_mul(omega_22_inv.as_ref(), &omega_21)?;

    let quad = dot(&omega_21, &omega_12_inv22)?;
    let omega_11 = lrc.omega[(0, 0)];
    let raw_cond = omega_11 - quad;
    let omega_11_2 = if raw_cond > 0.0 {
        raw_cond
    } else if raw_cond > -1e-10 * omega_11.abs().max(1.0) {
        (omega_11.abs() * 1e-12).max(1e-300)
    } else {
        return Err(SoError::NumericalInstability(
            "long-run covariance Schur complement omega_{11.2} is negative".to_owned(),
        ));
    };

    Ok(FmolsCcrStage1 {
        u2,
        w_mat,
        beta_ols,
        lrc,
        omega_12_inv22,
        omega_11_2,
    })
}

/// Fit Phillips & Hansen (1990) Fully Modified OLS (FMOLS) cointegrating regression
/// with nonparametric endogeneity and second-order serial-correlation bias corrections,
/// matching `arch.unitroot.cointegration.FullyModifiedOLS` and R `cointReg::cointRegFM`.
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs, insufficient observations, or singular covariance/design matrices.
pub fn fit_fmols(y: &[f64], x: MatRef<'_, f64>, config: &CointRegConfig) -> SoResult<CointRegFit> {
    config.validate()?;
    let n_det = config.trend.n_det();
    let k = x.ncols();
    let p_coint = n_det + k;
    validate_coint_inputs("fit_fmols", y, x, (p_coint + 4).max(10))?;

    let n = y.len();
    let n_eff = n - 1;
    let st1 = prepare_fmols_ccr_stage1(y, x, config)?;

    // Endogeneity-corrected dependent variable: y_t^+ = y_t - omega_12 omega_22^{-1} u_{2t}.
    let y_adj = mat_vec_mul(st1.u2.as_ref(), &st1.omega_12_inv22)?;
    let y_plus: Vec<f64> = y[1..n]
        .iter()
        .zip(y_adj.iter())
        .map(|(&yi, &adj)| yi - adj)
        .collect();

    // Second-order serial-correlation bias vector:
    // delta_21^+ = delta_21 - delta_22 * omega_22^{-1} * omega_21.
    let delta_22 = st1
        .lrc
        .delta
        .as_ref()
        .submatrix(1, 1, k, k)
        .map_err(so_linalg::map_error)?;
    let d22_corr = mat_vec_mul(delta_22, &st1.omega_12_inv22)?;
    let mut bias_vec = vec![0.0_f64; p_coint];
    let nf = n_eff as f64;
    for (j, &corr_j) in d22_corr.iter().enumerate() {
        let delta_21_j = st1.lrc.delta[(j + 1, 0)];
        bias_vec[n_det + j] = nf * (delta_21_j - corr_j);
    }

    // Solve (Z^T Z) theta_FMOLS = Z^T y^+ - bias_vec via rank-revealing QR without squaring kappa(Z).
    let z_eff = build_coint_design(x, config.trend, 1, n);
    let qr = ColPivQrSolver::factor(z_eff.as_ref(), None)?;
    if !qr.is_full_rank() {
        return Err(SoError::SingularMatrix(
            "fit_fmols design matrix is rank-deficient".to_owned(),
        ));
    }
    let theta_yplus = col_to_vec(qr.solve_ls(col_ref_from_slice(&y_plus))?.as_ref());
    let ztz_inv = qr.xtx_pinv()?;
    let bias_shift = mat_vec_mul(ztz_inv.as_ref(), &bias_vec)?;

    let coefficients: Vec<f64> = theta_yplus
        .iter()
        .zip(bias_shift.iter())
        .map(|(&a, &b)| a - b)
        .collect();

    let df_scale = if config.df_adjust {
        nf / ((n_eff - p_coint) as f64)
    } else {
        1.0
    };
    let cov_scale = st1.omega_11_2 * df_scale;
    let mut vcov = ztz_inv;
    mat_scal_in_place(cov_scale, vcov.as_mut())?;
    symmetrize(&mut vcov)?;

    let y_eff = y[1..n].to_vec();
    let fitted = mat_vec_mul(z_eff.as_ref(), &coefficients)?;
    let residuals: Vec<f64> = y_eff
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();

    build_coint_reg_fit(CointFitBuild {
        method: "FMOLS",
        coefficients,
        vcov,
        residuals,
        y_eff,
        long_run_variance: st1.omega_11_2,
        bandwidth: st1.lrc.bandwidth,
        kernel: config.kernel,
        trend: config.trend,
        lags: None,
        leads: None,
        n_coint_vars: k,
        alpha: config.alpha,
    })
}

/// Fit Park (1992) Canonical Cointegrating Regression (CCR) via canonical transformations
/// of `(y, x)`, matching `arch.unitroot.cointegration.CanonicalCointegratingReg` and
/// R `cointReg::cointRegCCR`.
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs, insufficient observations, or singular covariance/design matrices.
pub fn fit_ccr(y: &[f64], x: MatRef<'_, f64>, config: &CointRegConfig) -> SoResult<CointRegFit> {
    config.validate()?;
    let n_det = config.trend.n_det();
    let k = x.ncols();
    let p_coint = n_det + k;
    validate_coint_inputs("fit_ccr", y, x, (p_coint + 4).max(10))?;

    let n = y.len();
    let n_eff = n - 1;
    let st1 = prepare_fmols_ccr_stage1(y, x, config)?;

    // Park (1992) canonical transformations:
    //   A = Delta_{2.} * Sigma^{-1}  (shape k x (1 + k))
    //   x_t^* = x_t - A * w_t
    //   y_t^* = y_t - (beta_OLS^T * A + [0, omega_12 omega_22^{-1}]) * w_t
    let sigma_inv = invert_symmetric_safe(st1.lrc.gamma0.as_ref())?;
    let delta_2 = st1
        .lrc
        .delta
        .as_ref()
        .submatrix(1, 0, k, 1 + k)
        .map_err(so_linalg::map_error)?;
    let a_mat = mat_mul(delta_2, sigma_inv.as_ref())?; // k x (1 + k)

    // Precompute row vector c_y = beta_OLS^T A + [0, omega_12 omega_22^{-1}] of length (1 + k).
    let mut c_y = mat_vec_mul(a_mat.as_ref().transpose(), &st1.beta_ols)?;
    for (c, adjustment) in c_y[1..].iter_mut().zip(&st1.omega_12_inv22) {
        *c += adjustment;
    }
    let mut z_star = Mat::zeros(n_eff, p_coint);
    for col in 0..n_det {
        for i in 0..n_eff {
            z_star[(i, col)] = if col == 0 { 1. } else { (i + 2) as f64 };
        }
    }
    let x_shift = mat_mul_t(st1.w_mat.as_ref(), a_mat.as_ref())?;
    for var in 0..k {
        for i in 0..n_eff {
            z_star[(i, n_det + var)] = x[(i + 1, var)] - x_shift[(i, var)];
        }
    }
    let mut y_star = mat_vec_mul(st1.w_mat.as_ref(), &c_y)?;
    for (i, value) in y_star.iter_mut().enumerate() {
        *value = y[i + 1] - *value;
    }

    // OLS of y^* on Z^* = [D, X^*].
    let qr = ColPivQrSolver::factor(z_star.as_ref(), None)?;
    if !qr.is_full_rank() {
        return Err(SoError::SingularMatrix(
            "fit_ccr transformed design matrix is rank-deficient".to_owned(),
        ));
    }
    let coefficients = col_to_vec(qr.solve_ls(col_ref_from_slice(&y_star))?.as_ref());
    let zszs_inv = qr.xtx_pinv()?;

    let nf = n_eff as f64;
    let df_scale = if config.df_adjust {
        nf / ((n_eff - p_coint) as f64)
    } else {
        1.0
    };
    let cov_scale = st1.omega_11_2 * df_scale;
    let mut vcov = Mat::from_fn(p_coint, p_coint, |i, j| cov_scale * zszs_inv[(i, j)]);
    symmetrize(&mut vcov)?;

    // Original-scale cointegrating residuals: y_t - [d_t, x_t] theta_CCR.
    let z_orig = build_coint_design(x, config.trend, 1, n);
    let y_eff = y[1..n].to_vec();
    let fitted = mat_vec_mul(z_orig.as_ref(), &coefficients)?;
    let residuals: Vec<f64> = y_eff
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();

    build_coint_reg_fit(CointFitBuild {
        method: "CCR",
        coefficients,
        vcov,
        residuals,
        y_eff,
        long_run_variance: st1.omega_11_2,
        bandwidth: st1.lrc.bandwidth,
        kernel: config.kernel,
        trend: config.trend,
        lags: None,
        leads: None,
        n_coint_vars: k,
        alpha: config.alpha,
    })
}
