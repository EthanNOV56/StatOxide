//! Robust linear regression: M-estimation IRLS (`RlmModel` with Huber, Tukey Biweight,
//! Andrews Wave, Hampel, Ramsay E norms and `statsmodels`-parity `H1`/`H2`/`H3` covariances),
//! high-breakdown 50% MM-estimation (`MmEstimator`), and nonparametric 1D Theil–Sen regression.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use so_core::{
    ConfInt, SoError, SoResult, SoRng, SummaryTable, validate_finite_slice, validate_positive,
};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, col_ref_from_slice, col_to_vec, gram_xtwx, gram_xtx, inf_norm,
    l2_norm, mat_mul, mat_mul_t, mat_scal_in_place, mat_vec_mul, validate_finite_mat,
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
    norm: RobustNorm,
    cov_type: RlmCovType,
) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;
    let pf = p as f64;
    let df_resid = (nf - pf).max(1.0);

    if scale <= 1e-15 {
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

/// Core IRLS M-estimation loop starting from an arbitrary initial `(beta_init, fixed_scale)`.
fn run_rlm_irls(
    x: MatRef<'_, f64>,
    y: &[f64],
    beta_init: Vec<f64>,
    scale_init: f64,
    config: &RlmConfig,
    col_names: Vec<String>,
) -> SoResult<RlmFit> {
    let n = x.nrows();
    let p = x.ncols();
    let df_resid = ((n as f64) - (p as f64)).max(1.0);

    let mut beta = beta_init;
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

    let mut wx = Mat::<f64>::zeros(n, p);
    let mut wy = vec![0.0_f64; n];

    for iter in 0..config.max_iter {
        iterations = iter + 1;
        if scale <= 1e-14 {
            converged = true;
            break;
        }

        for (i, (&ri, w_slot)) in residuals.iter().zip(weights.iter_mut()).enumerate() {
            let wi = config.norm.weight(ri / scale).max(0.0);
            *w_slot = wi;
            let sw = wi.sqrt();
            wy[i] = sw * y[i];
            for j in 0..p {
                wx[(i, j)] = sw * x[(i, j)];
            }
        }

        let qr = ColPivQrSolver::factor(wx.as_ref(), None)?;
        let beta_new = col_to_vec(qr.solve_ls(col_ref_from_slice(&wy))?.as_ref());

        let step = beta_new
            .iter()
            .zip(beta.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        let beta_scale = inf_norm(&beta_new).max(1.0);

        beta = beta_new;
        fitted = mat_vec_mul(x, &beta)?;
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

    if scale > 1e-14 {
        for (&ri, w_slot) in residuals.iter().zip(weights.iter_mut()) {
            *w_slot = config.norm.weight(ri / scale).max(0.0);
        }
    }

    let vcov = compute_rlm_vcov(x, &residuals, scale, config.norm, config.cov_type)?;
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

        run_rlm_irls(x, y, beta0, scale0, config, names)
    }
}

/// Normalized Tukey biweight $\tilde{\rho}(z; c_0) \in [0, 1]$ with $c_0 = 1.54764$ (50% breakdown).
#[inline]
fn biweight_rho_unit(z: f64, c0: f64) -> f64 {
    let az = z.abs();
    if az >= c0 {
        1.0
    } else {
        let u = z / c0;
        1.0 - (1.0 - u * u).powi(3)
    }
}

/// Compute Rousseeuw–Yohai M-scale $s$ solving $\frac{1}{n}\sum_i \tilde{\rho}(r_i / s; c_0) = 0.5$.
fn compute_s_scale(resid: &[f64], c0: f64) -> f64 {
    let n = resid.len();
    let mut s = mad_zero_centered(resid).unwrap_or(1.0);
    if s <= 1e-12 {
        return s;
    }
    let nf = n as f64;
    for _ in 0..40 {
        let mean_rho: f64 = resid
            .iter()
            .map(|&r| biweight_rho_unit(r / s, c0))
            .sum::<f64>()
            / nf;
        let factor = (mean_rho / 0.5).sqrt();
        if !factor.is_finite() || factor <= 0.0 {
            break;
        }
        let s_next = s * factor;
        if (s_next - s).abs() <= 1e-10 * s {
            s = s_next;
            break;
        }
        s = s_next;
    }
    s
}

/// High-breakdown (50% breakdown point, 95% Gaussian efficiency) Yohai (1987) MM-estimator:
/// deterministic Fast-S elemental-subsample initialization followed by fixed-scale Tukey Biweight M-step.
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

        // Stage 1: Deterministic Fast-S initial estimator with 50% breakdown constant c0 = 1.54764.
        const C0: f64 = 1.547_64;
        let s_norm = RobustNorm::TukeyBiweight(C0);
        let n_subsamples = 200usize;
        let mut rng = SoRng::seed(seed);

        let mut candidates: Vec<(f64, Vec<f64>)> = Vec::with_capacity(6);
        let mut wx = Mat::<f64>::zeros(n, p);
        let mut wy = vec![0.0_f64; n];

        // Also include OLS as one baseline candidate for clean datasets.
        if let Ok(qr0) = ColPivQrSolver::factor(x, None)
            && let Ok(b0) = qr0.solve_ls(col_ref_from_slice(y))
        {
            let bv = col_to_vec(b0.as_ref());
            let fit = mat_vec_mul(x, &bv)?;
            let res: Vec<f64> = y.iter().zip(fit.iter()).map(|(&a, &b)| a - b).collect();
            candidates.push((compute_s_scale(&res, C0), bv));
        }

        for _ in 0..n_subsamples {
            let idxs = rng.sample_indices_without_replacement(n, p)?;
            let x_sub = Mat::from_fn(p, p, |r, c| x[(idxs[r], c)]);
            let y_sub: Vec<f64> = idxs.iter().map(|&i| y[i]).collect();
            let Ok(qr_sub) = ColPivQrSolver::factor(x_sub.as_ref(), None) else {
                continue;
            };
            if qr_sub.rank() < p {
                continue;
            }
            let Ok(b_col) = qr_sub.solve_ls(col_ref_from_slice(&y_sub)) else {
                continue;
            };
            let mut beta = col_to_vec(b_col.as_ref());

            // 2 Fast-S I-steps (Salibian-Barrera & Yohai 2006).
            let mut fit = mat_vec_mul(x, &beta)?;
            let mut res: Vec<f64> = y.iter().zip(fit.iter()).map(|(&a, &b)| a - b).collect();
            let mut sc = mad_zero_centered(&res)?.max(1e-12);
            for _ in 0..2 {
                for (i, &ri) in res.iter().enumerate() {
                    let sw = s_norm.weight(ri / sc).max(0.0).sqrt();
                    wy[i] = sw * y[i];
                    for j in 0..p {
                        wx[(i, j)] = sw * x[(i, j)];
                    }
                }
                if let Ok(qri) = ColPivQrSolver::factor(wx.as_ref(), None)
                    && qri.rank() == p
                    && let Ok(bi) = qri.solve_ls(col_ref_from_slice(&wy))
                {
                    beta = col_to_vec(bi.as_ref());
                    fit = mat_vec_mul(x, &beta)?;
                    for ((r, &yi), &fi) in res.iter_mut().zip(y.iter()).zip(fit.iter()) {
                        *r = yi - fi;
                    }
                    sc = compute_s_scale(&res, C0).max(1e-12);
                }
            }
            let s_val = compute_s_scale(&res, C0);
            if s_val.is_finite() {
                candidates.push((s_val, beta));
                candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
                if candidates.len() > 5 {
                    candidates.truncate(5);
                }
            }
        }

        let (mut best_scale, mut best_beta) = candidates.into_iter().next().ok_or_else(|| {
            SoError::SingularMatrix(
                "MmEstimator::fit: failed to find a non-singular elemental subsample".to_owned(),
            )
        })?;

        // Refine S-estimate to convergence with C0.
        for _ in 0..30 {
            let fit = mat_vec_mul(x, &best_beta)?;
            let res: Vec<f64> = y.iter().zip(fit.iter()).map(|(&a, &b)| a - b).collect();
            let sc = compute_s_scale(&res, C0);
            if sc <= 1e-12 {
                best_scale = sc;
                break;
            }
            for (i, &ri) in res.iter().enumerate() {
                let sw = s_norm.weight(ri / sc).max(0.0).sqrt();
                wy[i] = sw * y[i];
                for j in 0..p {
                    wx[(i, j)] = sw * x[(i, j)];
                }
            }
            let Ok(qr_ref) = ColPivQrSolver::factor(wx.as_ref(), None) else {
                break;
            };
            if qr_ref.rank() < p {
                break;
            }
            let b_next = col_to_vec(qr_ref.solve_ls(col_ref_from_slice(&wy))?.as_ref());
            let diff = b_next
                .iter()
                .zip(best_beta.iter())
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
            best_beta = b_next;
            best_scale = sc;
            if diff <= 1e-9 {
                break;
            }
        }

        // Stage 2: High-efficiency Tukey Biweight (c1 = 4.685) M-step holding S-scale fixed.
        let m_cfg = RlmConfig {
            norm: RobustNorm::TukeyBiweight(4.685),
            scale_estimator: ScaleEstimator::Mad,
            cov_type: RlmCovType::H1,
            max_iter: 100,
            tol: 1e-9,
            update_scale: false,
            alpha: 0.05,
        };
        run_rlm_irls(x, y, best_beta, best_scale, &m_cfg, names)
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
