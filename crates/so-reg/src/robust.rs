//! Robust linear regression: M-estimation IRLS (`RlmModel` with Huber, Tukey Biweight,
//! Andrews Wave, Hampel, Ramsay E norms and `statsmodels`-parity `H1`/`H2`/`H3` covariances),
//! high-breakdown 50% MM-estimation (`MmEstimator`), and nonparametric 1D Theil–Sen regression.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use so_core::{
    ConfInt, SoError, SoResult, SoRng, SummaryTable, validate_finite_slice, validate_positive,
};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, Par, ProductWorkspace, col_ref_from_slice,
    col_to_vec, exact_pow2_scale, gram_xtwx, gram_xtx, inf_norm, l2_norm, mat_mul, mat_mul_t,
    mat_scal_in_place, mat_vec_mul, mat_vec_mul_into, solve_lower_in_place,
    solve_lower_transpose_in_place, validate_finite_mat,
};
use so_special::{norm_cdf, norm_ppf, norm_sf};

use crate::utils::{
    CoefTableInput, build_summary_table, invert_symmetric_matrix, mad_zero_centered, median,
    norm_pdf, normal_inference, resolve_col_names, serde_mat, std_errors_from_vcov, symmetrize,
    validate_xy,
};

/// M-estimator influence ($\psi$) norm family for [`RlmModel`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "params", rename_all = "snake_case")]
pub enum RobustNorm {
    /// Huber's $T$ norm with tuning constant $t > 0$ (standard 95% Gaussian efficiency: `1.345`).
    HuberT(f64),
    /// Tukey's redescending bisquare / biweight norm with $c > 0$ (95% efficiency: `4.685`).
    TukeyBiweight(f64),
    /// Andrews' sine wave norm with $a > 0$ (default `1.339`).
    AndrewsWave(f64),
    /// Hampel's three-part redescending norm with $0 < a < b < c$ (default `2.0, 4.0, 8.0`).
    Hampel(f64, f64, f64),
    /// Ramsay's $E_a$ exponential norm with $a > 0$ (default `0.3`).
    RamsayE(f64),
}

impl Default for RobustNorm {
    fn default() -> Self {
        Self::HuberT(1.345)
    }
}

impl RobustNorm {
    /// Validate norm tuning constants.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid constants.
    pub fn validate(&self) -> SoResult<()> {
        match *self {
            Self::HuberT(t) => validate_positive("HuberT::t", t),
            Self::TukeyBiweight(c) => validate_positive("TukeyBiweight::c", c),
            Self::AndrewsWave(a) => validate_positive("AndrewsWave::a", a),
            Self::RamsayE(a) => validate_positive("RamsayE::a", a),
            Self::Hampel(a, b, c) => {
                validate_positive("Hampel::a", a)?;
                validate_positive("Hampel::b", b)?;
                validate_positive("Hampel::c", c)?;
                if !(a < b && b < c) {
                    return Err(SoError::InvalidInput(format!(
                        "Hampel norm requires 0 < a < b < c, got ({a}, {b}, {c})"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Influence function $\psi(z)$.
    #[must_use]
    pub fn psi(&self, z: f64) -> f64 {
        let az = z.abs();
        match *self {
            Self::HuberT(t) => {
                if az <= t {
                    z
                } else {
                    t.copysign(z)
                }
            }
            Self::TukeyBiweight(c) => {
                if az < c {
                    let u = z / c;
                    let om = 1.0 - u * u;
                    z * om * om
                } else {
                    0.0
                }
            }
            Self::AndrewsWave(a) => {
                if az < a * PI {
                    a * (z / a).sin()
                } else {
                    0.0
                }
            }
            Self::Hampel(a, b, c) => {
                if az <= a {
                    z
                } else if az <= b {
                    a.copysign(z)
                } else if az < c {
                    (a * (c - az) / (c - b)).copysign(z)
                } else {
                    0.0
                }
            }
            Self::RamsayE(a) => z * (-a * az).exp(),
        }
    }

    /// IRLS weight function $w(z) = \psi(z) / z$ with smooth limit $w(0) = 1$.
    #[must_use]
    pub fn weight(&self, z: f64) -> f64 {
        let az = z.abs();
        if az <= 1e-12 {
            return 1.0;
        }
        match *self {
            Self::HuberT(t) => {
                if az <= t {
                    1.0
                } else {
                    t / az
                }
            }
            Self::TukeyBiweight(c) => {
                if az < c {
                    let u = z / c;
                    let om = 1.0 - u * u;
                    om * om
                } else {
                    0.0
                }
            }
            Self::AndrewsWave(a) => {
                if az < a * PI {
                    let arg = z / a;
                    arg.sin() / arg
                } else {
                    0.0
                }
            }
            Self::Hampel(a, b, c) => {
                if az <= a {
                    1.0
                } else if az <= b {
                    a / az
                } else if az < c {
                    a * (c - az) / (az * (c - b))
                } else {
                    0.0
                }
            }
            Self::RamsayE(a) => (-a * az).exp(),
        }
    }

    /// Derivative of the influence function $\psi'(z)$.
    #[must_use]
    pub fn psi_deriv(&self, z: f64) -> f64 {
        let az = z.abs();
        match *self {
            Self::HuberT(t) => {
                if az <= t {
                    1.0
                } else {
                    0.0
                }
            }
            Self::TukeyBiweight(c) => {
                if az < c {
                    let u2 = (z / c).powi(2);
                    (1.0 - u2) * (1.0 - 5.0 * u2)
                } else {
                    0.0
                }
            }
            Self::AndrewsWave(a) => {
                if az < a * PI {
                    (z / a).cos()
                } else {
                    0.0
                }
            }
            Self::Hampel(a, b, c) => {
                if az <= a {
                    1.0
                } else if az <= b {
                    0.0
                } else if az < c {
                    -a / (c - b)
                } else {
                    0.0
                }
            }
            Self::RamsayE(a) => (1.0 - a * az) * (-a * az).exp(),
        }
    }
}

/// Residual scale estimator for [`RlmModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleEstimator {
    /// Gaussian-consistent median absolute deviation $\operatorname{median}|r_i| / \Phi^{-1}(0.75)$.
    #[default]
    Mad,
    /// Huber's Proposal 2 iterative scale estimator.
    HuberProposal2,
}

/// Asymptotic covariance estimator convention matching Huber (1981) and `statsmodels.RLM`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RlmCovType {
    /// Huber `H1`: $K^2 \hat{\lambda} (X^\top X)^{-1}$ (default in `statsmodels`).
    #[default]
    H1,
    /// Huber `H2`: $K \frac{\hat{\sigma}_\psi^2}{m} (X^\top \operatorname{diag}(\psi') X)^{-1}$.
    H2,
    /// Huber `H3`: $K^{-1} \hat{\sigma}_\psi^2 (X^\top \operatorname{diag}(\psi') X)^{-1} (X^\top X) (X^\top \operatorname{diag}(\psi') X)^{-1}$.
    H3,
}

/// Configuration for [`RlmModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RlmConfig {
    /// M-estimator influence norm (default `HuberT(1.345)`).
    pub norm: RobustNorm,
    /// Scale estimation method (default `Mad`).
    pub scale_estimator: ScaleEstimator,
    /// Covariance formula (`H1`, `H2`, or `H3`; default `H1`).
    pub cov_type: RlmCovType,
    /// Maximum IRLS iterations (default `100`).
    pub max_iter: usize,
    /// Relative step convergence tolerance (default `1e-8`).
    pub tol: f64,
    /// Update scale at every IRLS iteration (`true`) or hold fixed after initialization (`false`).
    pub update_scale: bool,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for RlmConfig {
    fn default() -> Self {
        Self {
            norm: RobustNorm::default(),
            scale_estimator: ScaleEstimator::Mad,
            cov_type: RlmCovType::H1,
            max_iter: 100,
            tol: 1e-8,
            update_scale: true,
            alpha: 0.05,
        }
    }
}

/// Fitted Robust Linear Model result returned by [`RlmModel`] and [`MmEstimator`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RlmFit {
    /// Active M-estimator norm.
    pub norm: RobustNorm,
    /// Covariance convention (`H1`/`H2`/`H3`).
    pub cov_type: RlmCovType,
    /// Estimated robust regression coefficients $\hat{\beta}$.
    pub coefficients: Vec<f64>,
    /// Asymptotic covariance matrix.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Parameter standard errors.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Final robust scale estimate $\hat{s}$.
    pub scale: f64,
    /// Final IRLS robustness weights $w_i \in [0, 1]$.
    pub weights: Vec<f64>,
    /// Fitted values $X \hat{\beta}$.
    pub fitted: Vec<f64>,
    /// Residuals $y - X \hat{\beta}$.
    pub residuals: Vec<f64>,
    /// Number of IRLS iterations executed.
    pub iterations: usize,
    /// Whether IRLS converged within tolerance.
    pub converged: bool,
    /// Number of observations.
    pub n_obs: usize,
    /// Predictor column names.
    pub col_names: Vec<String>,
}

impl RlmFit {
    /// Predict on a new design matrix $X_{\text{new}} \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_new.ncols() != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "RlmFit::predict columns".to_owned(),
                expected: self.coefficients.len(),
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        mat_vec_mul(x_new, &self.coefficients)
    }

    /// Format robust regression results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Norm".to_owned(), format!("{:?}", self.norm)),
            ("Cov Type".to_owned(), format!("{:?}", self.cov_type)),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Scale".to_owned(), format!("{:.4}", self.scale)),
            ("Iterations".to_owned(), format!("{}", self.iterations)),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            "Robust Linear Model (RLM) Results",
            metadata,
            &coefs,
            Vec::new(),
        )
    }
}

/// Huber Proposal 2 iterative scale estimator.
fn huber_proposal2_scale(resid: &[f64], df_resid: f64) -> SoResult<f64> {
    let k = 1.345_f64;
    // Exact E[psi_k(Z)^2] for Z ~ N(0, 1).
    let beta_h = (2.0 * norm_cdf(k) - 1.0) - 2.0 * k * norm_pdf(k) + 2.0 * k * k * norm_sf(k);
    let mut s = mad_zero_centered(resid)?.max(1e-12);
    let denom = df_resid.max(1.0) * beta_h;
    for _ in 0..50 {
        let sum_sq: f64 = resid
            .iter()
            .map(|&r| {
                let z = (r / s).clamp(-k, k);
                z * z
            })
            .sum();
        let s_next = s * (sum_sq / denom).sqrt();
        if !s_next.is_finite() || s_next <= 1e-12 {
            break;
        }
        let rel = (s_next - s).abs() / s;
        s = s_next;
        if rel <= 1e-10 {
            break;
        }
    }
    Ok(s)
}

fn estimate_scale(resid: &[f64], df_resid: f64, method: ScaleEstimator) -> SoResult<f64> {
    match method {
        ScaleEstimator::Mad => mad_zero_centered(resid),
        ScaleEstimator::HuberProposal2 => huber_proposal2_scale(resid, df_resid),
    }
}

/// Compute Huber `H1`, `H2`, or `H3` asymptotic covariance matrix matching `statsmodels.RLM`.
fn compute_rlm_vcov(
    x: MatRef<'_, f64>,
    resid: &[f64],
    scale: f64,
    scale_floor: f64,
    norm: RobustNorm,
    cov_type: RlmCovType,
) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;
    let pf = p as f64;
    let df_resid = (nf - pf).max(1.0);

    if scale <= scale_floor {
        return Ok(Mat::<f64>::zeros(p, p));
    }

    let mut psi_vals = Vec::with_capacity(n);
    let mut psi_derivs = Vec::with_capacity(n);
    for &r in resid {
        let z = r / scale;
        psi_vals.push(norm.psi(z));
        psi_derivs.push(norm.psi_deriv(z));
    }

    let m = psi_derivs.iter().sum::<f64>() / nf;
    let m_safe = if m.abs() > 1e-12 { m } else { 1e-12 };
    let var_psip = psi_derivs.iter().map(|&d| (d - m).powi(2)).sum::<f64>() / nf;
    let k_huber = 1.0 + (pf / nf) * (var_psip / (m_safe * m_safe));

    let psi_norm = l2_norm(&psi_vals);
    let psi_sq_mean = (psi_norm * psi_norm) / df_resid;
    let s2 = scale * scale;

    let xtx = gram_xtx(x)?;
    let xtx_inv = invert_symmetric_matrix(xtx.as_ref())?;

    let mut vcov = match cov_type {
        RlmCovType::H1 => {
            let factor = k_huber * k_huber * (psi_sq_mean / (m_safe * m_safe)) * s2;
            let mut out = xtx_inv;
            mat_scal_in_place(factor, out.as_mut())?;
            out
        }
        RlmCovType::H2 => {
            let x_w_x = gram_xtwx(x, &psi_derivs)?;
            let mut inv_xwx = invert_symmetric_matrix(x_w_x.as_ref())?;
            let factor = k_huber * (psi_sq_mean / m_safe) * s2;
            mat_scal_in_place(factor, inv_xwx.as_mut())?;
            inv_xwx
        }
        RlmCovType::H3 => {
            let x_w_x = gram_xtwx(x, &psi_derivs)?;
            let inv_xwx = invert_symmetric_matrix(x_w_x.as_ref())?;
            let tmp = mat_mul(inv_xwx.as_ref(), xtx.as_ref())?;
            let mut sand = mat_mul_t(tmp.as_ref(), inv_xwx.as_ref())?;
            let factor = (psi_sq_mean / k_huber) * s2;
            mat_scal_in_place(factor, sand.as_mut())?;
            sand
        }
    };
    symmetrize(&mut vcov)?;
    Ok(vcov)
}

/// Exact $\Phi^{-1}(0.75)$ used for Gaussian-consistent MAD scaling.
const NORM_Q75: f64 = 0.674_489_750_196_081_7;

/// Zero-allocation $O(n)$ Gaussian-consistent MAD around zero via linear-time order selection.
fn mad_zero_centered_into(resid: &[f64], abs_buf: &mut [f64]) -> f64 {
    let n = resid.len();
    if n == 0 {
        return 0.0;
    }
    for (dst, &r) in abs_buf.iter_mut().zip(resid.iter()) {
        *dst = r.abs();
    }
    let mid = n / 2;
    let (_, hi_ref, _) = abs_buf.select_nth_unstable_by(mid, f64::total_cmp);
    let hi = *hi_ref;
    let med = if n.is_multiple_of(2) {
        let mut lo = f64::NEG_INFINITY;
        for &v in &abs_buf[..mid] {
            if v > lo {
                lo = v;
            }
        }
        lo.midpoint(hi)
    } else {
        hi
    };
    med / NORM_Q75
}

/// Fast inline Tukey biweight weight $(1 - (z/c)^2)^2 \mathbf{1}_{|z| < c}$.
#[inline]
fn biweight_weight(z: f64, c: f64) -> f64 {
    let az = z.abs();
    if az < c {
        let u = az / c;
        let om = 1.0 - u * u;
        om * om
    } else {
        0.0
    }
}

/// Mean normalized Tukey biweight loss $\frac{1}{n}\sum_i \tilde{\rho}(r_i / (c_0 s))$.
#[inline]
fn mean_biweight_rho(resid: &[f64], scale: f64, c0: f64) -> f64 {
    let n = resid.len();
    if n == 0 || scale <= 0.0 || !scale.is_finite() {
        return 1.0;
    }
    let inv_cs = 1.0 / (c0 * scale);
    let mut sum = 0.0_f64;
    for &r in resid {
        let t = (r * inv_cs).abs();
        if t >= 1.0 {
            sum += 1.0;
        } else {
            let om = 1.0 - t * t;
            sum += 1.0 - om * om * om;
        }
    }
    sum / (n as f64)
}

/// Safeguarded Newton-Raphson solver for Rousseeuw–Yohai M-scale
/// $\frac{1}{n}\sum_i \tilde{\rho}(r_i / (c_0 s)) = 0.5$ with zero heap allocations.
fn compute_s_scale_fast(
    resid: &[f64],
    c0: f64,
    s_init: Option<f64>,
    hi_bound: Option<f64>,
    abs_buf: &mut [f64],
) -> f64 {
    let n = resid.len();
    if n == 0 {
        return 0.0;
    }
    // If at least half of residuals are exact zero, rho_bar(s) <= 0.5 for all s > 0 => s* = 0.
    let n_zero = resid.iter().filter(|&&r| r == 0.0).count();
    if 2 * n_zero >= n {
        return 0.0;
    }

    let mut s = s_init
        .filter(|&v| v.is_finite() && v > 0.0)
        .unwrap_or_else(|| mad_zero_centered_into(resid, abs_buf));
    if !s.is_finite() || s <= 0.0 {
        s = mad_zero_centered_into(resid, abs_buf);
        if !s.is_finite() || s <= 0.0 {
            return 0.0;
        }
    }

    let mut lo = 0.0_f64;
    let mut hi = hi_bound
        .filter(|&v| v.is_finite() && v > 0.0)
        .unwrap_or(f64::INFINITY);
    if hi.is_finite() && s >= hi {
        s = 0.9 * hi;
    }

    let nf = n as f64;
    let inv_c0 = 1.0 / c0;
    for _ in 0..30 {
        let inv_cs = inv_c0 / s;
        if !inv_cs.is_finite() {
            break;
        }
        let mut sum_rho = 0.0_f64;
        let mut sum_deriv = 0.0_f64;
        for &r in resid {
            let t = (r * inv_cs).abs();
            if t >= 1.0 {
                sum_rho += 1.0;
            } else {
                let t2 = t * t;
                let om = 1.0 - t2;
                let om2 = om * om;
                sum_rho += 1.0 - om2 * om;
                sum_deriv += t2 * om2;
            }
        }
        let mean_rho = sum_rho / nf;
        let g = mean_rho - 0.5;
        if g.abs() <= 1e-11 {
            break;
        }
        if g > 0.0 {
            lo = lo.max(s);
        } else {
            hi = hi.min(s);
        }

        let denom = (6.0 / nf) * sum_deriv;
        let mut s_next = if denom > 1e-15 {
            s + s * (g / denom)
        } else {
            s * (2.0 * mean_rho).sqrt()
        };
        if !s_next.is_finite() || s_next <= lo || s_next >= hi {
            s_next = if hi.is_finite() {
                lo.midpoint(hi)
            } else {
                let mult = s * (2.0 * mean_rho).sqrt();
                if mult.is_finite() && mult > lo {
                    mult
                } else {
                    2.0 * s
                }
            };
        }
        if (s_next - s).abs() <= 1e-10 * s {
            s = s_next;
            break;
        }
        s = s_next;
        if s <= 1e-300 {
            break;
        }
    }
    s
}

/// Workspace-reusing condition-guarded equilibrated Cholesky WLS solver with automatic
/// column-equilibrated [`ColPivQrSolver`] fallback on ill-conditioned, collinear, or
/// extreme-scaled designs.
struct WlsWorkspace {
    prod_ws: ProductWorkspace,
    xtwx: Mat<f64>,
    g_eq: Mat<f64>,
    inv_scale: Vec<f64>,
    wy: Vec<f64>,
    xtwy: Vec<f64>,
    rhs_eq: Vec<f64>,
    sol_eq: Vec<f64>,
    res_check: Vec<f64>,
    wx_fallback: Option<Mat<f64>>,
    wy_sqrt_fallback: Vec<f64>,
}

impl WlsWorkspace {
    fn new(n: usize, p: usize) -> Self {
        Self {
            prod_ws: ProductWorkspace::default(),
            xtwx: Mat::<f64>::zeros(p, p),
            g_eq: Mat::<f64>::zeros(p, p),
            inv_scale: vec![0.0_f64; p],
            wy: vec![0.0_f64; n],
            xtwy: vec![0.0_f64; p],
            rhs_eq: vec![0.0_f64; p],
            sol_eq: vec![0.0_f64; p],
            res_check: vec![0.0_f64; p],
            wx_fallback: None,
            wy_sqrt_fallback: Vec::new(),
        }
    }

    /// Solve $\min_\beta \sum_i w_i (y_i - x_i^\top \beta)^2$ into `beta_out`.
    ///
    /// Returns `Ok(true)` if solved (and full-rank when `require_full_rank == true`),
    /// or `Ok(false)` when `require_full_rank == true` and the weighted design is rank-deficient.
    fn solve_into(
        &mut self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: &[f64],
        beta_out: &mut [f64],
        require_full_rank: bool,
    ) -> SoResult<bool> {
        let n = x.nrows();
        let p = x.ncols();

        if p <= n && self.try_equilibrated_cholesky(x, y, weights, beta_out) {
            return Ok(true);
        }

        // Automatic column-equilibrated QR fallback on collinear, ill-conditioned, or extreme-scaled designs.
        let wx = self
            .wx_fallback
            .get_or_insert_with(|| Mat::<f64>::zeros(n, p));
        if self.wy_sqrt_fallback.len() != n {
            self.wy_sqrt_fallback.resize(n, 0.0);
        }
        for (i, (&wi, &yi)) in weights.iter().zip(y.iter()).enumerate() {
            let sw = wi.max(0.0).sqrt();
            self.wy_sqrt_fallback[i] = sw * yi;
            for j in 0..p {
                wx[(i, j)] = sw * x[(i, j)];
            }
        }
        let Ok(qr) = ColPivQrSolver::factor_equilibrated(wx.as_ref()) else {
            return Ok(false);
        };
        if require_full_rank && qr.rank() < p {
            return Ok(false);
        }
        let sol = qr.solve_ls(col_ref_from_slice(&self.wy_sqrt_fallback))?;
        beta_out.copy_from_slice(sol.as_slice());
        Ok(true)
    }

    fn try_equilibrated_cholesky(
        &mut self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: &[f64],
        beta_out: &mut [f64],
    ) -> bool {
        let p = x.ncols();
        if self
            .prod_ws
            .weighted_into(&mut self.xtwx, x, weights)
            .is_err()
        {
            return false;
        }
        for ((slot, &wi), &yi) in self.wy.iter_mut().zip(weights.iter()).zip(y.iter()) {
            *slot = wi * yi;
        }
        if mat_vec_mul_into(x.transpose(), &self.wy, &mut self.xtwy).is_err() {
            return false;
        }

        // Guard diagonal scales in [1e-200, 1e200] (corresponding to column norms in [1e-100, 1e100]).
        for j in 0..p {
            let diag = self.xtwx[(j, j)];
            if !diag.is_finite() || diag <= 1e-200 || diag >= 1e200 {
                return false;
            }
            let inv_s = 1.0 / diag.sqrt();
            if !inv_s.is_finite() {
                return false;
            }
            self.inv_scale[j] = inv_s;
        }

        // Form unit-diagonal equilibrated symmetric normal matrix G_eq.
        for i in 0..p {
            self.g_eq[(i, i)] = 1.0;
            let si = self.inv_scale[i];
            for j in (i + 1)..p {
                let val = self.xtwx[(i, j)].midpoint(self.xtwx[(j, i)]) * si * self.inv_scale[j];
                if !val.is_finite() {
                    return false;
                }
                self.g_eq[(i, j)] = val;
                self.g_eq[(j, i)] = val;
            }
        }

        let Ok(chol) = CholeskySolver::factor_with_par(self.g_eq.as_ref(), Par::Seq) else {
            return false;
        };
        let l = chol.lower_factor();
        let mut min_l = f64::INFINITY;
        let mut max_l = 0.0_f64;
        for j in 0..p {
            let d = l[(j, j)];
            if !d.is_finite() || d <= 0.0 {
                return false;
            }
            min_l = min_l.min(d);
            max_l = max_l.max(d);
        }
        // min_l / max_l > 1e-3 guards kappa(G_eq) <= 1e6.
        if max_l <= 0.0 || min_l <= 1e-3 * max_l {
            return false;
        }

        let mut rhs_inf = 0.0_f64;
        for (((&xy, &si), r_slot), s_slot) in self
            .xtwy
            .iter()
            .zip(self.inv_scale.iter())
            .zip(self.rhs_eq.iter_mut())
            .zip(self.sol_eq.iter_mut())
        {
            let r = xy * si;
            if !r.is_finite() {
                return false;
            }
            *r_slot = r;
            *s_slot = r;
            rhs_inf = rhs_inf.max(r.abs());
        }
        if solve_lower_in_place(l, &mut self.sol_eq).is_err()
            || solve_lower_transpose_in_place(l, &mut self.sol_eq).is_err()
        {
            return false;
        }

        // Residual guard: ||G_eq sol_eq - rhs_eq||_inf <= 1e-10 * max(||rhs_eq||_inf, 1e-30).
        if mat_vec_mul_into(self.g_eq.as_ref(), &self.sol_eq, &mut self.res_check).is_err() {
            return false;
        }
        let mut max_res = 0.0_f64;
        for (&rc, &re) in self.res_check.iter().zip(self.rhs_eq.iter()) {
            let d = (rc - re).abs();
            if !d.is_finite() {
                return false;
            }
            max_res = max_res.max(d);
        }
        if max_res > 1e-10 * rhs_inf.max(1e-30) {
            return false;
        }

        for ((dst, &se), &si) in beta_out
            .iter_mut()
            .zip(self.sol_eq.iter())
            .zip(self.inv_scale.iter())
        {
            let v = se * si;
            if !v.is_finite() {
                return false;
            }
            *dst = v;
        }
        true
    }
}

/// Layout-aware per-column maximum absolute entry scan on `x`.
fn compute_col_max_abs(x: MatRef<'_, f64>) -> Vec<f64> {
    let n = x.nrows();
    let p = x.ncols();
    let mut col_max = vec![0.0_f64; p];
    if let Some((src, cs)) = x.try_strided_col_major() {
        for (j, slot) in col_max.iter_mut().enumerate() {
            let mut m = 0.0_f64;
            let off = j * cs;
            for &v in &src[off..off + n] {
                let av = v.abs();
                if av > m {
                    m = av;
                }
            }
            *slot = m;
        }
    } else if let Some((src, rs)) = x.try_strided_row_major() {
        for i in 0..n {
            let row = &src[i * rs..i * rs + p];
            for (slot, &v) in col_max.iter_mut().zip(row.iter()) {
                let av = v.abs();
                if av > *slot {
                    *slot = av;
                }
            }
        }
    } else {
        for j in 0..p {
            let mut m = 0.0_f64;
            for i in 0..n {
                let av = x[(i, j)].abs();
                if av > m {
                    m = av;
                }
            }
            col_max[j] = m;
        }
    }
    col_max
}

/// Core IRLS M-estimation loop starting from an arbitrary initial `(beta_init, fixed_scale)`.
fn run_rlm_irls(
    x: MatRef<'_, f64>,
    y: &[f64],
    init: (Vec<f64>, f64),
    config: &RlmConfig,
    col_names: Vec<String>,
    wls_ws_opt: Option<&mut WlsWorkspace>,
) -> SoResult<RlmFit> {
    let (beta_init, scale_init) = init;
    let n = x.nrows();
    let p = x.ncols();
    let df_resid = ((n as f64) - (p as f64)).max(1.0);
    let y_max = inf_norm(y);
    let y_scale_floor = 1e-14 * y_max.max(1e-300);
    let x_max = compute_col_max_abs(x).into_iter().fold(0.0_f64, f64::max);
    let beta_floor = if x_max > 0.0 && y_max > 0.0 {
        let ratio = y_max / x_max;
        if ratio.is_finite() && ratio > 0.0 {
            1e-6 * ratio
        } else {
            1e-300
        }
    } else {
        1e-300
    };

    let mut owned_ws;
    let wls_ws = match wls_ws_opt {
        Some(ws) => ws,
        None => {
            owned_ws = WlsWorkspace::new(n, p);
            &mut owned_ws
        }
    };

    let mut beta = beta_init;
    let mut beta_new = vec![0.0_f64; p];
    let mut scale = scale_init;
    let mut fitted = mat_vec_mul(x, &beta)?;
    let mut residuals: Vec<f64> = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();
    let mut weights = vec![1.0_f64; n];
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..config.max_iter {
        iterations = iter + 1;
        if scale <= y_scale_floor {
            converged = true;
            break;
        }

        let inv_scale = 1.0 / scale;
        for (&ri, w_slot) in residuals.iter().zip(weights.iter_mut()) {
            *w_slot = config.norm.weight(ri * inv_scale).max(0.0);
        }

        if !wls_ws.solve_into(x, y, &weights, &mut beta_new, false)? {
            return Err(SoError::SingularMatrix(
                "run_rlm_irls: weighted least-squares step failed".to_owned(),
            ));
        }

        let step = beta_new
            .iter()
            .zip(beta.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        let beta_scale = inf_norm(&beta_new).max(beta_floor);

        beta.copy_from_slice(&beta_new);
        mat_vec_mul_into(x, &beta, &mut fitted)?;
        for ((r, &yi), &fi) in residuals.iter_mut().zip(y.iter()).zip(fitted.iter()) {
            *r = yi - fi;
        }
        if config.update_scale {
            scale = estimate_scale(&residuals, df_resid, config.scale_estimator)?;
        }

        if step <= config.tol * beta_scale {
            converged = true;
            break;
        }
    }

    if scale > y_scale_floor {
        let inv_scale = 1.0 / scale;
        for (&ri, w_slot) in residuals.iter().zip(weights.iter_mut()) {
            *w_slot = config.norm.weight(ri * inv_scale).max(0.0);
        }
    }

    let vcov = compute_rlm_vcov(
        x,
        &residuals,
        scale,
        y_scale_floor,
        config.norm,
        config.cov_type,
    )?;
    let std_errors = std_errors_from_vcov(vcov.as_ref());
    let (z_values, p_values, conf_int) = normal_inference(&beta, &std_errors, config.alpha)?;

    Ok(RlmFit {
        norm: config.norm,
        cov_type: config.cov_type,
        coefficients: beta,
        vcov,
        std_errors,
        z_values,
        p_values,
        conf_int,
        scale,
        weights,
        fitted,
        residuals,
        iterations,
        converged,
        n_obs: n,
        col_names,
    })
}

/// Robust Linear Model (M-estimation IRLS via `ColPivQrSolver`) matching `statsmodels.RLM`.
#[derive(Debug, Clone, Copy, Default)]
pub struct RlmModel;

impl RlmModel {
    /// Fit an M-estimator robust linear regression model.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs, norm constants, or configuration are invalid.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &RlmConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<RlmFit> {
        let (n, p) = validate_xy("RlmModel::fit", x, y)?;
        config.norm.validate()?;
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "RlmConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("RlmConfig::tol", config.tol)?;
        if n <= p {
            return Err(SoError::InsufficientObservations {
                context: "RlmModel::fit".to_owned(),
                required: p + 1,
                actual: n,
            });
        }
        let names = resolve_col_names(p, col_names)?;

        // OLS starting estimate + initial robust scale.
        let qr0 = ColPivQrSolver::factor(x, None)?;
        let beta0 = col_to_vec(qr0.solve_ls(col_ref_from_slice(y))?.as_ref());
        let fit0 = mat_vec_mul(x, &beta0)?;
        let resid0: Vec<f64> = y
            .iter()
            .zip(fit0.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();
        let df_resid = ((n as f64) - (p as f64)).max(1.0);
        let scale0 = estimate_scale(&resid0, df_resid, config.scale_estimator)?;

        run_rlm_irls(x, y, (beta0, scale0), config, names, None)
    }
}

/// High-breakdown (50% breakdown point, 95% Gaussian efficiency) Yohai (1987) MM-estimator:
/// deterministic Fast-S elemental-subsample initialization (Salibian-Barrera & Yohai 2006)
/// followed by fixed-scale Tukey Biweight M-step.
#[derive(Debug, Clone, Copy, Default)]
pub struct MmEstimator;

impl MmEstimator {
    /// Fit a high-breakdown MM-regression estimator with deterministic RNG `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are invalid or $n \le p$.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        seed: u64,
        col_names: Option<&[String]>,
    ) -> SoResult<RlmFit> {
        let (n, p) = validate_xy("MmEstimator::fit", x, y)?;
        if n <= p {
            return Err(SoError::InsufficientObservations {
                context: "MmEstimator::fit".to_owned(),
                required: p + 1,
                actual: n,
            });
        }
        let names = resolve_col_names(p, col_names)?;

        // Exact power-of-two equilibration ONLY on extreme scales outside [1e-100, 1e100],
        // keeping standard-scale calls 100% zero-copy while ensuring 1e-140 / 1e140 equivariance.
        let y_max = inf_norm(y);
        let s_y = if y_max > 0.0 && !(1e-100..=1e100).contains(&y_max) {
            exact_pow2_scale(y_max)
        } else {
            1.0
        };
        let col_max = compute_col_max_abs(x);
        let needs_x_scale = col_max
            .iter()
            .any(|&m| m > 0.0 && !(1e-100..=1e100).contains(&m));
        let x_scales: Vec<f64> = if needs_x_scale {
            col_max
                .iter()
                .map(|&m| {
                    if m > 0.0 && !(1e-100..=1e100).contains(&m) {
                        exact_pow2_scale(m)
                    } else {
                        1.0
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let x_scaled_owned = if needs_x_scale {
            Some(Mat::from_fn(n, p, |i, j| x[(i, j)] / x_scales[j]))
        } else {
            None
        };
        let x_work = x_scaled_owned.as_ref().map_or(x, Mat::as_ref);
        let y_scaled_owned = if s_y != 1.0 {
            Some(y.iter().map(|&yi| yi / s_y).collect::<Vec<f64>>())
        } else {
            None
        };
        let y_work: &[f64] = y_scaled_owned.as_deref().unwrap_or(y);

        // Stage 1: Deterministic Salibian-Barrera & Yohai (2006) Fast-S with c0 = 1.54764 (50% breakdown).
        const C0: f64 = 1.547_64;
        const TOP_K: usize = 5;
        let n_subsamples = 200usize;
        let mut rng = SoRng::seed(seed);

        let mut candidates: Vec<(f64, Vec<f64>)> = Vec::with_capacity(TOP_K + 1);
        let mut wls_ws = WlsWorkspace::new(n, p);
        let mut fit_buf = vec![0.0_f64; n];
        let mut res_buf = vec![0.0_f64; n];
        let mut weights_buf = vec![1.0_f64; n];
        let mut abs_buf = vec![0.0_f64; n];
        let mut beta_buf = vec![0.0_f64; p];
        let mut beta_next = vec![0.0_f64; p];
        let mut x_sub = Mat::<f64>::zeros(p, p);
        let mut y_sub = vec![0.0_f64; p];
        let mut pool: Vec<usize> = (0..n).collect();
        let mut swaps: Vec<(usize, usize)> = Vec::with_capacity(p);

        // Include OLS baseline candidate for clean datasets.
        if wls_ws.solve_into(x_work, y_work, &weights_buf, &mut beta_buf, false)? {
            mat_vec_mul_into(x_work, &beta_buf, &mut fit_buf)?;
            for ((r, &yi), &fi) in res_buf.iter_mut().zip(y_work.iter()).zip(fit_buf.iter()) {
                *r = yi - fi;
            }
            let s_ols = compute_s_scale_fast(&res_buf, C0, None, None, &mut abs_buf);
            if s_ols.is_finite() {
                candidates.push((s_ols, beta_buf.clone()));
            }
        }

        for _ in 0..n_subsamples {
            // Exact Fisher-Yates partial draw matching `sample_indices_without_replacement(n, p)`
            // with O(p) rollback and zero per-subsample allocation.
            swaps.clear();
            for i in 0..p {
                let j = i + rng.gen_range_usize(n - i)?;
                pool.swap(i, j);
                swaps.push((i, j));
            }
            for r in 0..p {
                let row_idx = pool[r];
                y_sub[r] = y_work[row_idx];
                for c in 0..p {
                    x_sub[(r, c)] = x_work[(row_idx, c)];
                }
            }
            for &(i, j) in swaps.iter().rev() {
                pool.swap(i, j);
            }

            let Ok(qr_sub) = ColPivQrSolver::factor_with_par(x_sub.as_ref(), None, Par::Seq) else {
                continue;
            };
            if qr_sub.rank() < p {
                continue;
            }
            let Ok(b_col) = qr_sub.solve_ls(col_ref_from_slice(&y_sub)) else {
                continue;
            };
            beta_buf.copy_from_slice(b_col.as_slice());

            // 2 Fast-S I-steps with 1-step multiplicative scale update (Eqs. 5-6).
            mat_vec_mul_into(x_work, &beta_buf, &mut fit_buf)?;
            for ((r, &yi), &fi) in res_buf.iter_mut().zip(y_work.iter()).zip(fit_buf.iter()) {
                *r = yi - fi;
            }
            let mut sc = mad_zero_centered_into(&res_buf, &mut abs_buf);
            if sc > 0.0 && sc.is_finite() {
                for _ in 0..2 {
                    let inv_sc = 1.0 / sc;
                    for (w_slot, &ri) in weights_buf.iter_mut().zip(res_buf.iter()) {
                        *w_slot = biweight_weight(ri * inv_sc, C0);
                    }
                    if !wls_ws.solve_into(x_work, y_work, &weights_buf, &mut beta_next, true)? {
                        break;
                    }
                    beta_buf.copy_from_slice(&beta_next);
                    mat_vec_mul_into(x_work, &beta_buf, &mut fit_buf)?;
                    for ((r, &yi), &fi) in res_buf.iter_mut().zip(y_work.iter()).zip(fit_buf.iter())
                    {
                        *r = yi - fi;
                    }
                    let mean_rho = mean_biweight_rho(&res_buf, sc, C0);
                    let factor = (2.0 * mean_rho).sqrt();
                    if !factor.is_finite() || factor <= 0.0 {
                        sc = 0.0;
                        break;
                    }
                    sc *= factor;
                    if sc <= 1e-300 {
                        break;
                    }
                }
            }

            // Exact monotonic O(n) candidate filter: s(r) < s_(K) iff rho_bar(s_(K)) < 0.5.
            let hi_bound = if candidates.len() >= TOP_K {
                let s_k = candidates[TOP_K - 1].0;
                if s_k <= 0.0 || mean_biweight_rho(&res_buf, s_k, C0) >= 0.5 {
                    continue;
                }
                Some(s_k)
            } else {
                None
            };

            let s_val = compute_s_scale_fast(
                &res_buf,
                C0,
                (sc > 0.0).then_some(sc),
                hi_bound,
                &mut abs_buf,
            );
            if s_val.is_finite() {
                candidates.push((s_val, beta_buf.clone()));
                candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
                if candidates.len() > TOP_K {
                    candidates.truncate(TOP_K);
                }
            }
        }

        if candidates.is_empty() {
            return Err(SoError::SingularMatrix(
                "MmEstimator::fit: failed to find a non-singular elemental subsample".to_owned(),
            ));
        }

        // Polish top 2 candidates to full S-convergence and retain the global minimum S-scale.
        let y_work_max = if s_y == 1.0 { y_max } else { y_max / s_y };
        let x_work_max = if needs_x_scale {
            col_max
                .iter()
                .zip(x_scales.iter())
                .fold(0.0_f64, |acc, (&m, &s)| acc.max(m / s))
        } else {
            col_max.iter().copied().fold(0.0_f64, f64::max)
        };
        let s_beta_floor = if x_work_max > 0.0 && y_work_max > 0.0 {
            let ratio = y_work_max / x_work_max;
            if ratio.is_finite() && ratio > 0.0 {
                1e-6 * ratio
            } else {
                1e-300
            }
        } else {
            1e-300
        };
        let mut best_scale = f64::INFINITY;
        let mut best_beta = Vec::new();
        for (init_scale, mut cand_beta) in candidates.into_iter().take(2) {
            let mut sc = init_scale;
            for _ in 0..30 {
                mat_vec_mul_into(x_work, &cand_beta, &mut fit_buf)?;
                for ((r, &yi), &fi) in res_buf.iter_mut().zip(y_work.iter()).zip(fit_buf.iter()) {
                    *r = yi - fi;
                }
                sc = compute_s_scale_fast(
                    &res_buf,
                    C0,
                    (sc > 0.0).then_some(sc),
                    None,
                    &mut abs_buf,
                );
                if sc <= 0.0 || !sc.is_finite() {
                    break;
                }
                let inv_sc = 1.0 / sc;
                for (w_slot, &ri) in weights_buf.iter_mut().zip(res_buf.iter()) {
                    *w_slot = biweight_weight(ri * inv_sc, C0);
                }
                if !wls_ws.solve_into(x_work, y_work, &weights_buf, &mut beta_next, true)? {
                    break;
                }
                let diff = beta_next
                    .iter()
                    .zip(cand_beta.iter())
                    .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
                let b_scale = inf_norm(&beta_next).max(s_beta_floor);
                cand_beta.copy_from_slice(&beta_next);
                if diff <= 1e-10 * b_scale {
                    mat_vec_mul_into(x_work, &cand_beta, &mut fit_buf)?;
                    for ((r, &yi), &fi) in res_buf.iter_mut().zip(y_work.iter()).zip(fit_buf.iter())
                    {
                        *r = yi - fi;
                    }
                    sc = compute_s_scale_fast(
                        &res_buf,
                        C0,
                        (sc > 0.0).then_some(sc),
                        None,
                        &mut abs_buf,
                    );
                    break;
                }
            }
            if sc.is_finite() && (best_beta.is_empty() || sc < best_scale) {
                best_scale = sc;
                best_beta = cand_beta;
            }
        }

        // Stage 2: High-efficiency Tukey Biweight (c1 = 4.685) M-step holding S-scale fixed.
        let m_cfg = RlmConfig {
            norm: RobustNorm::TukeyBiweight(4.685),
            scale_estimator: ScaleEstimator::Mad,
            cov_type: RlmCovType::H1,
            max_iter: 100,
            tol: 1e-10,
            update_scale: false,
            alpha: 0.05,
        };
        let mut fit = run_rlm_irls(
            x_work,
            y_work,
            (best_beta, best_scale),
            &m_cfg,
            names,
            Some(&mut wls_ws),
        )?;

        if s_y != 1.0 || needs_x_scale {
            let mut coef_scales = vec![s_y; p];
            if needs_x_scale {
                for (cs, &xs) in coef_scales.iter_mut().zip(x_scales.iter()) {
                    let ratio = s_y / xs;
                    if !ratio.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "MmEstimator::fit: unscaled coefficient scale overflowed finite f64"
                                .to_owned(),
                        ));
                    }
                    *cs = ratio;
                }
            }
            for (j, &fj) in coef_scales.iter().enumerate() {
                fit.coefficients[j] *= fj;
                fit.std_errors[j] *= fj;
                if !fit.coefficients[j].is_finite() || !fit.std_errors[j].is_finite() {
                    return Err(SoError::NumericalInstability(
                        "MmEstimator::fit: unscaled parameters overflowed finite f64".to_owned(),
                    ));
                }
            }
            for i in 0..p {
                let fi = coef_scales[i];
                for j in 0..p {
                    let v = (fit.vcov[(i, j)] * fi) * coef_scales[j];
                    if !v.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "MmEstimator::fit: unscaled covariance overflowed finite f64"
                                .to_owned(),
                        ));
                    }
                    fit.vcov[(i, j)] = v;
                }
            }
            fit.scale *= s_y;
            if !fit.scale.is_finite() {
                return Err(SoError::NumericalInstability(
                    "MmEstimator::fit: unscaled scale overflowed finite f64".to_owned(),
                ));
            }
            for f_val in &mut fit.fitted {
                *f_val *= s_y;
                if !f_val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "MmEstimator::fit: unscaled fitted values overflowed finite f64".to_owned(),
                    ));
                }
            }
            for r_val in &mut fit.residuals {
                *r_val *= s_y;
                if !r_val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "MmEstimator::fit: unscaled residuals overflowed finite f64".to_owned(),
                    ));
                }
            }
            let (z_vals, p_vals, conf_int) =
                normal_inference(&fit.coefficients, &fit.std_errors, m_cfg.alpha)?;
            fit.z_values = z_vals;
            fit.p_values = p_vals;
            fit.conf_int = conf_int;
        }

        Ok(fit)
    }
}

/// Result of nonparametric 1D Theil–Sen median-slope regression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TheilSenResult {
    /// Median pairwise slope $\hat{\beta}_1 = \operatorname{median}_{x_i \ne x_j} \frac{y_j - y_i}{x_j - x_i}$.
    pub slope: f64,
    /// Median intercept $\hat{\beta}_0 = \operatorname{median}_i (y_i - \hat{\beta}_1 x_i)$.
    pub intercept: f64,
    /// Sen (1968) nonparametric confidence interval for the slope.
    pub slope_conf_int: ConfInt,
    /// Number of valid non-vertical pairs evaluated.
    pub n_pairs: usize,
}

/// Exact 1D Theil–Sen (1950/1968) median pairwise slope estimator with Sen nonparametric CI.
///
/// Achieves a 29.3% breakdown point and requires no distributional assumptions on residuals.
///
/// # Errors
///
/// Returns [`SoError`] if slices differ in length, contain fewer than 2 points, are non-finite,
/// `alpha` is outside `(0, 1)`, or all `x` values are identical.
pub fn theil_sen_1d(x: &[f64], y: &[f64], alpha: f64) -> SoResult<TheilSenResult> {
    let n = x.len();
    if n != y.len() {
        return Err(SoError::DimensionMismatch {
            context: "theil_sen_1d y".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "theil_sen_1d".to_owned(),
            required: 2,
            actual: n,
        });
    }
    validate_finite_slice("x", x)?;
    validate_finite_slice("y", y)?;
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "theil_sen_1d requires alpha in (0, 1), got {alpha}"
        )));
    }

    let mut slopes = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = x[j] - x[i];
            if dx != 0.0 {
                slopes.push((y[j] - y[i]) / dx);
            }
        }
    }
    let n_pairs = slopes.len();
    if n_pairs == 0 {
        return Err(SoError::SingularMatrix(
            "theil_sen_1d: all x values are identical".to_owned(),
        ));
    }

    slopes.sort_by(f64::total_cmp);
    let slope = if n_pairs.is_multiple_of(2) {
        0.5 * (slopes[n_pairs / 2 - 1] + slopes[n_pairs / 2])
    } else {
        slopes[n_pairs / 2]
    };

    let intercepts: Vec<f64> = x
        .iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| yi - slope * xi)
        .collect();
    let intercept = median(&intercepts)?;

    // Sen (1968) Kendall-variance rank confidence interval for the slope.
    let nf = n as f64;
    let var_s = nf * (nf - 1.0) * (2.0 * nf + 5.0) / 18.0;
    let z = norm_ppf(1.0 - 0.5 * alpha);
    let c_alpha = z * var_s.sqrt();
    let m1 = (((n_pairs as f64) - c_alpha) * 0.5).floor().max(0.0) as usize;
    let m2 = (((n_pairs as f64) + c_alpha) * 0.5)
        .ceil()
        .min((n_pairs - 1) as f64) as usize;
    let lo = slopes[m1.min(n_pairs - 1)];
    let hi = slopes[m2.min(n_pairs - 1)];
    let slope_conf_int = ConfInt::new(lo.min(hi), lo.max(hi), 1.0 - alpha)?;

    Ok(TheilSenResult {
        slope,
        intercept,
        slope_conf_int,
        n_pairs,
    })
}
