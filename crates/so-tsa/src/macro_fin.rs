//! Macroeconometric and financial time-series models, optimal block-length selection,
//! forecast comparison tests, Value-at-Risk / Expected Shortfall risk backtests, and
//! mixed-frequency monthly/quarterly Dynamic Factor nowcasting (`DynamicFactorMq`).
//!
//! - [`MidasModel`]: Mixed Data Sampling nonlinear least squares (`ExpAlmon`, `Beta`,
//!   `BetaZero`, `AlmonPoly`) with exact analytic Jacobians, Newey–West HAC standard errors,
//!   and native [`so_infer::EstimateVec`] integration.
//! - [`ArdlModel`]: Pesaran, Shin & Smith (2001) ARDL-ECM with exact Cases I–V bounds $F$/$t$
//!   critical value tables ($k \in 0..=10$) and deterministic finite-sample Monte Carlo p-values.
//! - [`politis_white_block_length`]: Politis–White (2004) + Patton–Politis–White (2009) optimal
//!   stationary and circular block lengths using `so_linalg::fft::autocovariance_rfft`.
//! - [`diebold_mariano_test`] (HLN small-sample correction) and [`clark_west_test`].
//! - [`var_kupiec_test`], [`var_christoffersen_test`], [`es_mcneil_frey_test`], and
//!   [`es_acerbi_szekely_test`].
//! - [`DynamicFactorMq`]: Mariano–Murasawa (2003) `\[1,2,3,2,1\]/3` loading constraint +
//!   Bańbura–Modugno (2014) ragged-edge EM-Kalman smoother.

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfigBuilder, Predictable, SoError, SoResult, SoRng, validate_finite_slice,
    validate_positive,
};
use so_infer::{Estimate, EstimateVec, Rows, StageIdentity};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, SvdSolver, SymEigSolver, axpy, col_ref_from_slice,
    dot, fft::autocovariance_rfft, ger_into, mat_axpy_in_place, mat_mul, mat_mul_t,
    mat_scal_in_place, mat_vec_mul, syr_into, validate_finite_mat,
};
use so_optim::{
    LeastSquaresObjective, LevenbergMarquardtConfig, OptimConfig, minimize_levenberg_marquardt,
};
use so_special::{NeumaierSum, gammaincc, logsumexp, nct_cdf, norm_sf, xlog1py, xlogy};

use crate::arima::AutoArimaCriterion;
use crate::statespace::{
    KalmanFilterResult, StateInit, StateSpaceForecast, StateSpaceSpec, TimeMatrix, kalman_smoother,
};
use crate::utils::{
    HALF_LN_2PI, equilibrated_ls_full_rank, info_criteria, invert_symmetric_safe, mat_sub,
    mean_slice, safe_quad_form, serde_mat, serde_vec_mat, symmetrize, validate_series,
};

// ============================================================================
// 1. MIDAS (Ghysels, Sinko & Valkanov 2007)
// ============================================================================

/// Parametric lag-weighting polynomial for [`MidasModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "weight", rename_all = "snake_case")]
pub enum MidasWeight {
    /// Exponential Almon lag polynomial of degree $Q \ge 1$:
    /// $\ell_k(\theta) = \sum_{r=1}^Q \theta_r k^r$ ($k = 1, \dots, K$).
    ExpAlmon {
        /// Polynomial degree $Q \ge 1$ (standard default `2`).
        degree: usize,
    },
    /// Two-parameter Beta lag polynomial ($\theta_1, \theta_2 > 0$).
    Beta,
    /// One-parameter zero-end Beta lag polynomial ($\theta_1 \equiv 1$, $\theta_2 \ge 1$).
    BetaZero,
    /// Linear Almon polynomial distributed lag (PDL) of degree $P \ge 0$.
    AlmonPoly {
        /// Polynomial degree $P \ge 0$.
        degree: usize,
    },
}

impl Default for MidasWeight {
    fn default() -> Self {
        Self::ExpAlmon { degree: 2 }
    }
}

/// Configuration for [`MidasModel::fit`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MidasConfig {
    /// Lag weighting scheme (default `ExpAlmon { degree: 2 }`).
    pub weight: MidasWeight,
    /// Include an intercept in the low-frequency design (default `true`).
    pub include_intercept: bool,
    /// Newey–West Bartlett lag truncation (`None` uses $\lfloor 4 (T/100)^{2/9} \rfloor$).
    pub hac_lags: Option<usize>,
    /// Maximum Levenberg–Marquardt iterations (default `250`).
    pub max_iter: usize,
}

impl Default for MidasConfig {
    fn default() -> Self {
        Self {
            weight: MidasWeight::default(),
            include_intercept: true,
            hac_lags: None,
            max_iter: 250,
        }
    }
}

impl MidasConfig {
    /// Create a fluent [`MidasConfigBuilder`].
    #[must_use]
    pub fn builder() -> MidasConfigBuilder {
        MidasConfigBuilder::default()
    }
}

/// Fluent builder for [`MidasConfig`].
#[derive(Debug, Clone, Default)]
pub struct MidasConfigBuilder {
    weight: Option<MidasWeight>,
    include_intercept: Option<bool>,
    hac_lags: Option<usize>,
    max_iter: Option<usize>,
}

impl MidasConfigBuilder {
    /// Set MIDAS weight specification.
    #[must_use]
    pub fn with_weight(mut self, weight: MidasWeight) -> Self {
        self.weight = Some(weight);
        self
    }

    /// Include or omit the low-frequency intercept.
    #[must_use]
    pub fn with_intercept(mut self, include: bool) -> Self {
        self.include_intercept = Some(include);
        self
    }

    /// Set explicit Newey–West HAC lag truncation.
    #[must_use]
    pub fn with_hac_lags(mut self, lags: usize) -> Self {
        self.hac_lags = Some(lags);
        self
    }

    /// Set maximum optimizer iterations.
    #[must_use]
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = Some(max_iter);
        self
    }
}

impl ConfigBuilder for MidasConfigBuilder {
    type Config = MidasConfig;

    fn build(self) -> SoResult<Self::Config> {
        let weight = self.weight.unwrap_or_default();
        if let MidasWeight::ExpAlmon { degree } = weight
            && degree == 0
        {
            return Err(SoError::InvalidInput(
                "MidasWeight::ExpAlmon requires degree >= 1".to_owned(),
            ));
        }
        let max_iter = self.max_iter.unwrap_or(250);
        if max_iter == 0 {
            return Err(SoError::InvalidInput(
                "MidasConfig::max_iter must be >= 1".to_owned(),
            ));
        }
        Ok(MidasConfig {
            weight,
            include_intercept: self.include_intercept.unwrap_or(true),
            hac_lags: self.hac_lags,
            max_iter,
        })
    }
}

/// Prediction input pair for [`MidasFit`] implementing [`Predictable`].
#[derive(Debug, Clone, Copy)]
pub struct MidasPredictInput<'a> {
    /// High-frequency lag matrix ($M \times K$).
    pub x_hf: MatRef<'a, f64>,
    /// Optional low-frequency exogenous matrix ($M \times d_{\text{exog}}$).
    pub z_lf: Option<MatRef<'a, f64>>,
}

/// Fitted MIDAS regression model returned by [`MidasModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MidasFit {
    /// Weight specification used during estimation.
    pub weight: MidasWeight,
    /// Whether an intercept was included.
    pub include_intercept: bool,
    /// Number of high-frequency lags $K$.
    pub k_lags: usize,
    /// Number of low-frequency exogenous regressors (excluding intercept).
    pub n_low_exog: usize,
    /// Low-frequency coefficients $\hat{\gamma}$ (intercept first if included).
    pub gamma: Vec<f64>,
    /// High-frequency slope multiplier $\hat{\beta}$.
    pub beta: f64,
    /// Natural-scale weight parameters $\hat{\theta}$ (or polynomial coefficients for `AlmonPoly`).
    pub theta: Vec<f64>,
    /// Normalized lag weights $\hat{w}_1, \dots, \hat{w}_K$ ($\sum_k \hat{w}_k = 1$ when $|\hat{\beta}| > 0$).
    pub weights: Vec<f64>,
    /// Canonical parameter names aligned with `params`, `std_errors`, `hac_std_errors`.
    pub param_names: Vec<String>,
    /// Full parameter vector $\hat{\psi}$.
    pub params: Vec<f64>,
    /// Homoskedastic Gauss–Newton standard errors.
    pub std_errors: Vec<f64>,
    /// Newey–West HAC standard errors.
    pub hac_std_errors: Vec<f64>,
    /// HAC $t$-statistics.
    pub t_values: Vec<f64>,
    /// Two-sided normal p-values based on HAC $t$-statistics.
    pub p_values: Vec<f64>,
    /// Homoskedastic covariance matrix $\hat{\sigma}^2 (J^\top J)^{-1}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Newey–West HAC sandwich covariance matrix $B \hat{\Omega}_{\text{NW}} B$.
    #[serde(with = "serde_mat")]
    pub hac_vcov: Mat<f64>,
    /// In-sample fitted values $\hat{y}_t$.
    pub fitted: Vec<f64>,
    /// In-sample residuals $\hat{\varepsilon}_t = y_t - \hat{y}_t$.
    pub residuals: Vec<f64>,
    /// Residual variance $\hat{\sigma}^2 = \text{RSS} / \max(T - p, 1)$.
    pub sigma2: f64,
    /// Coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Adjusted $R^2$.
    pub adj_r_squared: f64,
    /// Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Number of low-frequency observations $T$.
    pub n_obs: usize,
    /// Whether nonlinear estimation converged cleanly.
    pub converged: bool,
    /// Per-parameter scaled unit contributions $c_{t, j} = (B J_{t,:}^\top \hat{\varepsilon}_t)_j$.
    contributions: Vec<Vec<f64>>,
}

impl MidasFit {
    /// Predict low-frequency responses from new high-frequency lag matrix `x_hf` ($M \times K$)
    /// and optional low-frequency exogenous matrix `z_lf` ($M \times d_{\text{exog}}$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
    pub fn predict(
        &self,
        x_hf: MatRef<'_, f64>,
        z_lf: Option<MatRef<'_, f64>>,
    ) -> SoResult<Vec<f64>> {
        let m = x_hf.nrows();
        if m == 0 {
            return Err(SoError::InsufficientObservations {
                context: "MidasFit::predict".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if x_hf.ncols() != self.k_lags {
            return Err(SoError::DimensionMismatch {
                context: "MidasFit::predict x_hf columns".to_owned(),
                expected: self.k_lags,
                actual: x_hf.ncols(),
            });
        }
        validate_finite_mat("x_hf", x_hf)?;

        match (self.n_low_exog, z_lf) {
            (0, None) => {}
            (0, Some(z)) if z.ncols() == 0 => {}
            (d_req, Some(z)) => {
                if z.nrows() != m || z.ncols() != d_req {
                    return Err(SoError::DimensionMismatch {
                        context: "MidasFit::predict z_lf".to_owned(),
                        expected: m * d_req,
                        actual: z.nrows() * z.ncols(),
                    });
                }
                validate_finite_mat("z_lf", z)?;
            }
            (d_req, None) => {
                return Err(SoError::InvalidInput(format!(
                    "MidasFit::predict requires z_lf with {d_req} columns"
                )));
            }
        }

        let mut preds = Vec::with_capacity(m);
        for t in 0..m {
            let mut val = 0.0_f64;
            let mut g_idx = 0usize;
            if self.include_intercept {
                val += self.gamma[0];
                g_idx = 1;
            }
            if let Some(z) = z_lf {
                for j in 0..self.n_low_exog {
                    val += self.gamma[g_idx + j] * z[(t, j)];
                }
            }
            match self.weight {
                MidasWeight::AlmonPoly { degree } => {
                    let kf = self.k_lags as f64;
                    for p_deg in 0..=degree {
                        let mut feat = 0.0_f64;
                        for k in 0..self.k_lags {
                            let u = ((k + 1) as f64) / kf;
                            feat += u.powi(p_deg as i32) * x_hf[(t, k)];
                        }
                        val += self.theta[p_deg] * feat;
                    }
                }
                _ => {
                    let mut x_tilde = 0.0_f64;
                    for k in 0..self.k_lags {
                        x_tilde += self.weights[k] * x_hf[(t, k)];
                    }
                    val += self.beta * x_tilde;
                }
            }
            preds.push(val);
        }
        Ok(preds)
    }

    /// Export fitted MIDAS parameters as a composable [`EstimateVec`] aligned to `rows`,
    /// carrying exact per-observation scaled influence contributions $c_t = (J^\top J)^{-1} J_{t,:}^\top \hat{\varepsilon}_t$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `rows.len() != self.n_obs`, or propagates
    /// errors from [`Estimate::from_stage_contributions_two_part`] / [`EstimateVec::new`].
    pub fn to_estimate_vec(&self, rows: &Rows) -> SoResult<EstimateVec> {
        if rows.len() != self.n_obs {
            return Err(SoError::DimensionMismatch {
                context: "MidasFit::to_estimate_vec rows".to_owned(),
                expected: self.n_obs,
                actual: rows.len(),
            });
        }
        let stage = StageIdentity::new();
        let mut estimates = Vec::with_capacity(self.params.len());
        for j in 0..self.params.len() {
            let est = Estimate::from_stage_contributions_two_part(
                rows,
                &stage,
                "MidasModel",
                self.params[j],
                0.0,
                0.0,
                &self.contributions[j],
                self.param_names[j].clone(),
            )?;
            estimates.push(est);
        }
        EstimateVec::new(estimates)
    }
}

impl<'a> Predictable<MidasPredictInput<'a>> for MidasFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &MidasPredictInput<'a>) -> SoResult<Self::Output> {
        Self::predict(self, input.x_hf, input.z_lf)
    }
}

/// Evaluate softmax-normalized MIDAS weights $w_k(\theta)$ and their exact Jacobian
/// $\partial w_k / \partial \theta_r$ in natural parameter space (or unconstrained space
/// when `unconstrained == true`).
fn midas_weights_and_derivs(
    weight: MidasWeight,
    k_lags: usize,
    raw_theta: &[f64],
    unconstrained: bool,
) -> (Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
    let mut ell = vec![0.0_f64; k_lags];
    let n_th = raw_theta.len();
    let mut d_ell = vec![vec![0.0_f64; k_lags]; n_th];
    let mut nat_theta = raw_theta.to_vec();

    match weight {
        MidasWeight::ExpAlmon { degree } => {
            for k in 0..k_lags {
                let kf = (k + 1) as f64;
                let mut lp = 0.0_f64;
                let mut pow = kf;
                for r in 0..degree {
                    lp += raw_theta[r] * pow;
                    d_ell[r][k] = pow;
                    pow *= kf;
                }
                ell[k] = lp;
            }
        }
        MidasWeight::Beta => {
            let (t1, t2, scale1, scale2) = if unconstrained {
                let a = raw_theta[0].clamp(-10.0, 10.0).exp();
                let b = raw_theta[1].clamp(-10.0, 10.0).exp();
                nat_theta[0] = a;
                nat_theta[1] = b;
                (a, b, a, b)
            } else {
                (raw_theta[0], raw_theta[1], 1.0, 1.0)
            };
            let denom = (k_lags.saturating_sub(1)).max(1) as f64;
            for k in 0..k_lags {
                let u = ((k as f64) / denom).clamp(1e-6, 1.0 - 1e-6);
                let ln_u = u.ln();
                let ln_1mu = (1.0 - u).ln();
                ell[k] = (t1 - 1.0) * ln_u + (t2 - 1.0) * ln_1mu;
                d_ell[0][k] = scale1 * ln_u;
                d_ell[1][k] = scale2 * ln_1mu;
            }
        }
        MidasWeight::BetaZero => {
            // Mandatory #142 #4 guard: constrain theta_2 >= 1.0 and clamp u_k in [1e-6, 1 - 1e-6].
            let (t2, scale2) = if unconstrained {
                let e = raw_theta[0].clamp(-10.0, 10.0).exp();
                let v = 1.0 + e;
                nat_theta[0] = v;
                (v, e)
            } else {
                (raw_theta[0].max(1.0), 1.0)
            };
            let denom = (k_lags.saturating_sub(1)).max(1) as f64;
            for k in 0..k_lags {
                let u = ((k as f64) / denom).clamp(1e-6, 1.0 - 1e-6);
                let ln_1mu = (1.0 - u).ln();
                ell[k] = (t2 - 1.0) * ln_1mu;
                d_ell[0][k] = scale2 * ln_1mu;
            }
        }
        MidasWeight::AlmonPoly { .. } => {}
    }

    let lse = logsumexp(&ell);
    let weights: Vec<f64> = ell.iter().map(|&v| (v - lse).exp()).collect();
    let mut dw = vec![vec![0.0_f64; k_lags]; n_th];
    for r in 0..n_th {
        let mut avg = NeumaierSum::new();
        for k in 0..k_lags {
            avg.add(weights[k] * d_ell[r][k]);
        }
        let mean_dl = avg.sum();
        for k in 0..k_lags {
            dw[r][k] = weights[k] * (d_ell[r][k] - mean_dl);
        }
    }
    (weights, dw, nat_theta)
}

struct MidasNlsObjective<'a> {
    y: &'a [f64],
    x_hf: MatRef<'a, f64>,
    z_design: MatRef<'a, f64>,
    weight: MidasWeight,
}

impl LeastSquaresObjective for MidasNlsObjective<'_> {
    fn residual_len(&self) -> usize {
        self.y.len()
    }

    fn residuals(&self, x: &[f64], out: &mut [f64]) -> SoResult<()> {
        let t_len = self.y.len();
        let d = self.z_design.ncols();
        let k_lags = self.x_hf.ncols();
        let gamma = &x[..d];
        let beta = x[d];
        let raw_th = &x[(d + 1)..];
        let (w, _, _) = midas_weights_and_derivs(self.weight, k_lags, raw_th, true);

        for t in 0..t_len {
            let mut pred = 0.0_f64;
            for j in 0..d {
                pred += self.z_design[(t, j)] * gamma[j];
            }
            let mut x_tilde = 0.0_f64;
            for k in 0..k_lags {
                x_tilde += w[k] * self.x_hf[(t, k)];
            }
            pred += beta * x_tilde;
            out[t] = pred - self.y[t];
        }
        Ok(())
    }

    fn jacobian(&self, x: &[f64]) -> SoResult<Mat<f64>> {
        let t_len = self.y.len();
        let d = self.z_design.ncols();
        let k_lags = self.x_hf.ncols();
        let beta = x[d];
        let raw_th = &x[(d + 1)..];
        let n_th = raw_th.len();
        let (w, dw, _) = midas_weights_and_derivs(self.weight, k_lags, raw_th, true);

        let mut jac = Mat::<f64>::zeros(t_len, d + 1 + n_th);
        for t in 0..t_len {
            for j in 0..d {
                jac[(t, j)] = self.z_design[(t, j)];
            }
            let mut x_tilde = 0.0_f64;
            for k in 0..k_lags {
                x_tilde += w[k] * self.x_hf[(t, k)];
            }
            jac[(t, d)] = x_tilde;
            for r in 0..n_th {
                let mut dx = 0.0_f64;
                for k in 0..k_lags {
                    dx += dw[r][k] * self.x_hf[(t, k)];
                }
                jac[(t, d + 1 + r)] = beta * dx;
            }
        }
        Ok(jac)
    }
}

/// Compute Newey–West Bartlett HAC covariance and scaled unit contributions from
/// Jacobian `jac` ($T \times p$), bread inverse `bread` ($p \times p$), and residuals `resid` ($T$).
fn compute_hac_and_contributions(
    jac: MatRef<'_, f64>,
    bread: MatRef<'_, f64>,
    resid: &[f64],
    hac_lags: usize,
) -> SoResult<(Mat<f64>, Vec<Vec<f64>>)> {
    let t_len = jac.nrows();
    let p = jac.ncols();

    // Unit scores g_t = J_{t,:}^T * resid_t and contributions c_t = B * g_t.
    let mut scores = vec![vec![0.0_f64; p]; t_len];
    let mut contribs = vec![vec![0.0_f64; t_len]; p];
    for t in 0..t_len {
        let rt = resid[t];
        for j in 0..p {
            scores[t][j] = jac[(t, j)] * rt;
        }
        let ct = mat_vec_mul(bread, &scores[t])?;
        for j in 0..p {
            contribs[j][t] = ct[j];
        }
    }

    let mut omega = Mat::<f64>::zeros(p, p);
    for score in &scores {
        syr_into(1.0, omega.as_mut(), 1.0, score)?;
    }
    let max_lag = hac_lags.min(t_len.saturating_sub(1));
    for lag in 1..=max_lag {
        let w = 1.0 - (lag as f64) / ((max_lag + 1) as f64);
        for t in lag..t_len {
            for i in 0..p {
                for j in 0..p {
                    let cross =
                        scores[t][i] * scores[t - lag][j] + scores[t - lag][i] * scores[t][j];
                    omega[(i, j)] += w * cross;
                }
            }
        }
    }
    symmetrize(&mut omega)?;

    let b_om = mat_mul(bread, omega.as_ref())?;
    let mut hac_vcov = mat_mul_t(b_om.as_ref(), bread)?;
    symmetrize(&mut hac_vcov)?;

    Ok((hac_vcov, contribs))
}

/// Mixed Data Sampling (`MidasModel`, Ghysels, Sinko & Valkanov 2007).
#[derive(Debug, Clone, Copy, Default)]
pub struct MidasModel;

impl MidasModel {
    /// Fit a MIDAS regression $y_t = z_t^\top \gamma + \beta \sum_{k=1}^K w_k(\theta) x_{t, k} + \varepsilon_t$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
    /// [`SoError::InvalidInput`], [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`].
    pub fn fit(
        y: &[f64],
        x_hf: MatRef<'_, f64>,
        z_lf: Option<MatRef<'_, f64>>,
        config: &MidasConfig,
    ) -> SoResult<MidasFit> {
        let t_len = y.len();
        if t_len < 4 {
            return Err(SoError::InsufficientObservations {
                context: "MidasModel::fit".to_owned(),
                required: 4,
                actual: t_len,
            });
        }
        validate_finite_slice("MidasModel::y", y)?;
        if x_hf.nrows() != t_len {
            return Err(SoError::DimensionMismatch {
                context: "MidasModel::fit x_hf rows".to_owned(),
                expected: t_len,
                actual: x_hf.nrows(),
            });
        }
        let k_lags = x_hf.ncols();
        if k_lags == 0 {
            return Err(SoError::InvalidInput(
                "MidasModel::fit requires at least 1 high-frequency lag column".to_owned(),
            ));
        }
        validate_finite_mat("x_hf", x_hf)?;

        let n_low_exog = match z_lf {
            Some(z) => {
                if z.nrows() != t_len {
                    return Err(SoError::DimensionMismatch {
                        context: "MidasModel::fit z_lf rows".to_owned(),
                        expected: t_len,
                        actual: z.nrows(),
                    });
                }
                validate_finite_mat("z_lf", z)?;
                z.ncols()
            }
            None => 0,
        };
        let d_z = usize::from(config.include_intercept) + n_low_exog;
        let z_design = Mat::from_fn(t_len, d_z, |t, c| {
            if config.include_intercept && c == 0 {
                1.0
            } else {
                let col_idx = c - usize::from(config.include_intercept);
                z_lf.map_or(0.0, |z| z[(t, col_idx)])
            }
        });

        let mut base_names = Vec::with_capacity(d_z);
        if config.include_intercept {
            base_names.push("const".to_owned());
        }
        for j in 0..n_low_exog {
            base_names.push(format!("z{j}"));
        }

        let default_hac_lags = (4.0 * ((t_len as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize;
        let hac_lags = config.hac_lags.unwrap_or(default_hac_lags);

        match config.weight {
            MidasWeight::AlmonPoly { degree } => {
                let p_poly = degree + 1;
                let p_total = d_z + p_poly;
                if t_len <= p_total {
                    return Err(SoError::InsufficientObservations {
                        context: "MidasModel AlmonPoly".to_owned(),
                        required: p_total + 1,
                        actual: t_len,
                    });
                }
                let kf = k_lags as f64;
                let design = Mat::from_fn(t_len, p_total, |t, c| {
                    if c < d_z {
                        z_design[(t, c)]
                    } else {
                        let deg = (c - d_z) as i32;
                        let mut acc = 0.0_f64;
                        for k in 0..k_lags {
                            let u = ((k + 1) as f64) / kf;
                            acc += u.powi(deg) * x_hf[(t, k)];
                        }
                        acc
                    }
                });
                let y_mat = Mat::from_fn(t_len, 1, |t, _| y[t]);
                let (coef_mat, bread) =
                    equilibrated_ls_full_rank(design.as_ref(), y_mat.as_ref(), "MidasAlmonPoly")?;
                let params: Vec<f64> = (0..p_total).map(|j| coef_mat[(j, 0)]).collect();
                let gamma = params[..d_z].to_vec();
                let alpha_poly = params[d_z..].to_vec();

                let mut implied_c = Vec::with_capacity(k_lags);
                let mut beta_sum = NeumaierSum::new();
                for k in 0..k_lags {
                    let u = ((k + 1) as f64) / kf;
                    let mut ck = 0.0_f64;
                    let mut pow = 1.0_f64;
                    for &ap in &alpha_poly {
                        ck += ap * pow;
                        pow *= u;
                    }
                    implied_c.push(ck);
                    beta_sum.add(ck);
                }
                let beta = beta_sum.sum();
                let weights: Vec<f64> = if beta.abs() > 1e-12 {
                    implied_c.iter().map(|&ck| ck / beta).collect()
                } else {
                    vec![1.0 / (k_lags as f64); k_lags]
                };

                let mut param_names = base_names;
                for deg in 0..=degree {
                    param_names.push(format!("almon_p{deg}"));
                }

                let fitted = mat_vec_mul(design.as_ref(), &params)?;
                let residuals: Vec<f64> = y
                    .iter()
                    .zip(fitted.iter())
                    .map(|(&yt, &yh)| yt - yh)
                    .collect();
                finish_midas_fit(
                    config.weight,
                    config.include_intercept,
                    k_lags,
                    n_low_exog,
                    gamma,
                    beta,
                    alpha_poly,
                    weights,
                    param_names,
                    params,
                    design.as_ref(),
                    bread,
                    y,
                    fitted,
                    residuals,
                    hac_lags,
                    true,
                )
            }

            MidasWeight::ExpAlmon { degree } => {
                if degree == 0 {
                    return Err(SoError::InvalidInput(
                        "MidasWeight::ExpAlmon requires degree >= 1".to_owned(),
                    ));
                }
                let starts: Vec<Vec<f64>> = if degree == 1 {
                    vec![vec![0.0], vec![-0.2], vec![-0.5]]
                } else {
                    let mut base = vec![vec![0.0, -0.05], vec![0.1, -0.15], vec![-0.2, -0.02]];
                    for s in &mut base {
                        s.resize(degree, 0.0);
                    }
                    base
                };
                fit_nonlinear_midas(
                    y,
                    x_hf,
                    z_design.as_ref(),
                    config,
                    n_low_exog,
                    base_names,
                    &starts,
                    hac_lags,
                )
            }

            MidasWeight::Beta => {
                let starts = vec![
                    vec![0.0, 1.0_f64.ln()],
                    vec![0.0, 4.0_f64.ln()],
                    vec![2.0_f64.ln(), 5.0_f64.ln()],
                ];
                fit_nonlinear_midas(
                    y,
                    x_hf,
                    z_design.as_ref(),
                    config,
                    n_low_exog,
                    base_names,
                    &starts,
                    hac_lags,
                )
            }

            MidasWeight::BetaZero => {
                // theta_2 = 1 + exp(raw), so raw = ln(theta_2 - 1).
                let starts = vec![vec![0.0], vec![1.5], vec![-1.0]];
                fit_nonlinear_midas(
                    y,
                    x_hf,
                    z_design.as_ref(),
                    config,
                    n_low_exog,
                    base_names,
                    &starts,
                    hac_lags,
                )
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "nonlinear MIDAS helper threads validated design views and multi-start grid"
)]
fn fit_nonlinear_midas(
    y: &[f64],
    x_hf: MatRef<'_, f64>,
    z_design: MatRef<'_, f64>,
    config: &MidasConfig,
    n_low_exog: usize,
    mut base_names: Vec<String>,
    theta_starts: &[Vec<f64>],
    hac_lags: usize,
) -> SoResult<MidasFit> {
    let t_len = y.len();
    let d_z = z_design.ncols();
    let k_lags = x_hf.ncols();
    let n_th = theta_starts[0].len();
    let p_total = d_z + 1 + n_th;
    if t_len <= p_total {
        return Err(SoError::InsufficientObservations {
            context: "MidasModel nonlinear fit".to_owned(),
            required: p_total + 1,
            actual: t_len,
        });
    }

    let obj = MidasNlsObjective {
        y,
        x_hf,
        z_design,
        weight: config.weight,
    };
    let lm_cfg = LevenbergMarquardtConfig {
        optim: OptimConfig {
            max_iter: config.max_iter,
            grad_tol: 1e-8,
            f_tol: 1e-10,
            x_tol: 1e-9,
        },
        ..LevenbergMarquardtConfig::default()
    };

    let mut best_x: Option<Vec<f64>> = None;
    let mut best_val = f64::INFINITY;
    let mut best_conv = false;

    for th0 in theta_starts {
        // Profile-OLS initialization of (gamma, beta) at starting theta.
        let (w0, _, _) = midas_weights_and_derivs(config.weight, k_lags, th0, true);
        let lin_x = Mat::from_fn(t_len, d_z + 1, |t, c| {
            if c < d_z {
                z_design[(t, c)]
            } else {
                let mut s = 0.0_f64;
                for k in 0..k_lags {
                    s += w0[k] * x_hf[(t, k)];
                }
                s
            }
        });
        let qr = ColPivQrSolver::factor_equilibrated(lin_x.as_ref())?;
        let lin_sol = qr.solve_ls(col_ref_from_slice(y))?;
        let mut x0 = Vec::with_capacity(p_total);
        for c in 0..(d_z + 1) {
            x0.push(lin_sol[c]);
        }
        x0.extend_from_slice(th0);

        if let Ok(res) = minimize_levenberg_marquardt(&obj, &x0, &lm_cfg)
            && res.value.is_finite()
            && res.value < best_val
        {
            best_val = res.value;
            best_x = Some(res.x);
            best_conv = res.converged;
        }
    }

    let x_opt = best_x.ok_or_else(|| SoError::ConvergenceFailure {
        algorithm: "MidasModel".to_owned(),
        iterations: config.max_iter,
        detail: "Levenberg-Marquardt failed from all starting points".to_owned(),
    })?;

    let gamma = x_opt[..d_z].to_vec();
    let beta = x_opt[d_z];
    let raw_th = &x_opt[(d_z + 1)..];
    let (weights, dw_nat, nat_theta) =
        midas_weights_and_derivs(config.weight, k_lags, raw_th, true);
    // Re-evaluate exact natural-scale weight derivatives for natural-scale Jacobian & SEs.
    let (_, dw_natural, _) = midas_weights_and_derivs(config.weight, k_lags, &nat_theta, false);
    let _ = dw_nat;

    let mut fitted = Vec::with_capacity(t_len);
    let mut residuals = Vec::with_capacity(t_len);
    let mut jac_nat = Mat::<f64>::zeros(t_len, p_total);
    for t in 0..t_len {
        let mut pred = 0.0_f64;
        for j in 0..d_z {
            let ztj = z_design[(t, j)];
            pred += ztj * gamma[j];
            jac_nat[(t, j)] = ztj;
        }
        let mut x_tilde = 0.0_f64;
        for k in 0..k_lags {
            x_tilde += weights[k] * x_hf[(t, k)];
        }
        pred += beta * x_tilde;
        jac_nat[(t, d_z)] = x_tilde;
        for r in 0..n_th {
            let mut dx = 0.0_f64;
            for k in 0..k_lags {
                dx += dw_natural[r][k] * x_hf[(t, k)];
            }
            jac_nat[(t, d_z + 1 + r)] = beta * dx;
        }
        fitted.push(pred);
        residuals.push(y[t] - pred);
    }

    let qr = ColPivQrSolver::factor_equilibrated(jac_nat.as_ref())?;
    let mut bread = qr.xtx_pinv()?;
    symmetrize(&mut bread)?;

    base_names.push("beta".to_owned());
    for r in 0..n_th {
        base_names.push(format!("theta{}", r + 1));
    }
    let mut params = Vec::with_capacity(p_total);
    params.extend_from_slice(&gamma);
    params.push(beta);
    params.extend_from_slice(&nat_theta);

    finish_midas_fit(
        config.weight,
        config.include_intercept,
        k_lags,
        n_low_exog,
        gamma,
        beta,
        nat_theta,
        weights,
        base_names,
        params,
        jac_nat.as_ref(),
        bread,
        y,
        fitted,
        residuals,
        hac_lags,
        best_conv,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared MIDAS summary and inference finalizer"
)]
fn finish_midas_fit(
    weight: MidasWeight,
    include_intercept: bool,
    k_lags: usize,
    n_low_exog: usize,
    gamma: Vec<f64>,
    beta: f64,
    theta: Vec<f64>,
    weights: Vec<f64>,
    param_names: Vec<String>,
    params: Vec<f64>,
    jac: MatRef<'_, f64>,
    bread: Mat<f64>,
    y: &[f64],
    fitted: Vec<f64>,
    residuals: Vec<f64>,
    hac_lags: usize,
    converged: bool,
) -> SoResult<MidasFit> {
    let t_len = y.len();
    let p = params.len();
    let mut rss = NeumaierSum::new();
    for &r in &residuals {
        rss.add(r * r);
    }
    let rss_val = rss.sum();
    let df_resid = t_len.saturating_sub(p).max(1) as f64;
    let sigma2 = rss_val / df_resid;

    let y_bar = mean_slice(y);
    let mut tss = NeumaierSum::new();
    for &yt in y {
        let d = yt - y_bar;
        tss.add(d * d);
    }
    let tss_val = tss.sum();
    let r_squared = if tss_val > 0.0 {
        1.0 - rss_val / tss_val
    } else {
        0.0
    };
    let adj_r_squared = if t_len > p && tss_val > 0.0 {
        1.0 - (1.0 - r_squared) * ((t_len - 1) as f64) / df_resid
    } else {
        r_squared
    };

    let sigma2_mle = (rss_val / (t_len as f64)).max(1e-15);
    let log_likelihood = -(t_len as f64) * (HALF_LN_2PI + 0.5 + 0.5 * sigma2_mle.ln());
    let (aic, _, bic) = info_criteria(log_likelihood, p + 1, t_len);

    let vcov = Mat::from_fn(p, p, |i, j| sigma2 * bread[(i, j)]);
    let std_errors: Vec<f64> = (0..p).map(|j| vcov[(j, j)].max(0.0).sqrt()).collect();

    let (hac_vcov, contributions) =
        compute_hac_and_contributions(jac, bread.as_ref(), &residuals, hac_lags)?;
    let hac_std_errors: Vec<f64> = (0..p).map(|j| hac_vcov[(j, j)].max(0.0).sqrt()).collect();
    let mut t_values = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    for j in 0..p {
        let se = hac_std_errors[j];
        let t_stat = if se > 0.0 { params[j] / se } else { 0.0 };
        t_values.push(t_stat);
        p_values.push(2.0 * norm_sf(t_stat.abs()));
    }

    Ok(MidasFit {
        weight,
        include_intercept,
        k_lags,
        n_low_exog,
        gamma,
        beta,
        theta,
        weights,
        param_names,
        params,
        std_errors,
        hac_std_errors,
        t_values,
        p_values,
        vcov,
        hac_vcov,
        fitted,
        residuals,
        sigma2,
        r_squared,
        adj_r_squared,
        log_likelihood,
        aic,
        bic,
        n_obs: t_len,
        converged,
        contributions,
    })
}

// ============================================================================
// 2. ARDL-ECM & Pesaran–Shin–Smith (2001) Bounds Test
// ============================================================================

/// Deterministic specification case (Pesaran, Shin & Smith 2001 Cases I–V).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArdlCase {
    /// Case I: no intercept, no trend ($c_0 = c_1 = 0$).
    CaseI,
    /// Case II: restricted intercept, no trend ($c_1 = 0$, $c_0$ tested jointly in $F$).
    CaseII,
    /// Case III: unrestricted intercept, no trend ($c_1 = 0$).
    CaseIII,
    /// Case IV: unrestricted intercept, restricted linear trend ($c_1$ tested jointly in $F$).
    CaseIV,
    /// Case V: unrestricted intercept and unrestricted linear trend.
    CaseV,
}

/// Configuration for [`ArdlModel::fit`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArdlConfig {
    /// Maximum AR lag order $p \ge 1$ for automatic selection (default `4`).
    pub max_p: usize,
    /// Maximum distributed lag order $q \ge 0$ per exogenous regressor (default `4`).
    pub max_q: usize,
    /// Optional fixed AR lag order $p \ge 1$.
    pub p: Option<usize>,
    /// Optional fixed distributed lag orders $q_1, \dots, q_k$.
    pub q: Option<Vec<usize>>,
    /// Deterministic PSS case (default [`ArdlCase::CaseIII`]).
    pub case: ArdlCase,
    /// Information criterion for automatic lag selection (default [`AutoArimaCriterion::Bic`]).
    pub criterion: AutoArimaCriterion,
    /// Optional Monte Carlo replications for finite-sample bounds p-values and arbitrary-$k$
    /// critical values (`0` uses exact asymptotic PSS 2001 tables for $k \le 10$).
    pub mc_reps: usize,
    /// Deterministic seed for Monte Carlo bounds simulation (default `42`).
    pub mc_seed: u64,
}

impl Default for ArdlConfig {
    fn default() -> Self {
        Self {
            max_p: 4,
            max_q: 4,
            p: None,
            q: None,
            case: ArdlCase::CaseIII,
            criterion: AutoArimaCriterion::Bic,
            mc_reps: 0,
            mc_seed: 42,
        }
    }
}

impl ArdlConfig {
    /// Create a fluent [`ArdlConfigBuilder`].
    #[must_use]
    pub fn builder() -> ArdlConfigBuilder {
        ArdlConfigBuilder::default()
    }
}

/// Fluent builder for [`ArdlConfig`].
#[derive(Debug, Clone, Default)]
pub struct ArdlConfigBuilder {
    max_p: Option<usize>,
    max_q: Option<usize>,
    p: Option<usize>,
    q: Option<Vec<usize>>,
    case: Option<ArdlCase>,
    criterion: Option<AutoArimaCriterion>,
    mc_reps: Option<usize>,
    mc_seed: Option<u64>,
}

impl ArdlConfigBuilder {
    /// Set maximum AR lag order $p$.
    #[must_use]
    pub fn with_max_p(mut self, max_p: usize) -> Self {
        self.max_p = Some(max_p);
        self
    }

    /// Set maximum exogenous lag order $q$.
    #[must_use]
    pub fn with_max_q(mut self, max_q: usize) -> Self {
        self.max_q = Some(max_q);
        self
    }

    /// Pin exact AR lag order $p$.
    #[must_use]
    pub fn with_p(mut self, p: usize) -> Self {
        self.p = Some(p);
        self
    }

    /// Pin exact per-regressor lag orders $q_1, \dots, q_k$.
    #[must_use]
    pub fn with_q(mut self, q: Vec<usize>) -> Self {
        self.q = Some(q);
        self
    }

    /// Set PSS deterministic case.
    #[must_use]
    pub fn with_case(mut self, case: ArdlCase) -> Self {
        self.case = Some(case);
        self
    }

    /// Set lag-selection criterion.
    #[must_use]
    pub fn with_criterion(mut self, criterion: AutoArimaCriterion) -> Self {
        self.criterion = Some(criterion);
        self
    }

    /// Enable Monte Carlo finite-sample bounds p-values and critical values.
    #[must_use]
    pub fn with_mc_reps(mut self, reps: usize, seed: u64) -> Self {
        self.mc_reps = Some(reps);
        self.mc_seed = Some(seed);
        self
    }
}

impl ConfigBuilder for ArdlConfigBuilder {
    type Config = ArdlConfig;

    fn build(self) -> SoResult<Self::Config> {
        let max_p = self.max_p.unwrap_or(4);
        if max_p == 0 {
            return Err(SoError::InvalidInput(
                "ArdlConfig::max_p must be >= 1".to_owned(),
            ));
        }
        if let Some(p) = self.p
            && p == 0
        {
            return Err(SoError::InvalidInput(
                "ArdlConfig::p must be >= 1".to_owned(),
            ));
        }
        Ok(ArdlConfig {
            max_p,
            max_q: self.max_q.unwrap_or(4),
            p: self.p,
            q: self.q,
            case: self.case.unwrap_or(ArdlCase::CaseIII),
            criterion: self.criterion.unwrap_or(AutoArimaCriterion::Bic),
            mc_reps: self.mc_reps.unwrap_or(0),
            mc_seed: self.mc_seed.unwrap_or(42),
        })
    }
}

/// Lower $I(0)$ and upper $I(1)$ critical value pair at significance level `level`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundsCriticalValues {
    /// Significance level (e.g. `0.10`, `0.05`, `0.025`, `0.01`).
    pub level: f64,
    /// Lower bound assuming all regressors are $I(0)$.
    pub i0: f64,
    /// Upper bound assuming all regressors are $I(1)$.
    pub i1: f64,
}

/// Pesaran, Shin & Smith (2001) cointegration bounds test result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArdlBoundsTest {
    /// PSS deterministic case.
    pub case: ArdlCase,
    /// Number of exogenous regressors $k$ (strictly $k$ = number of $x$ series).
    pub k_exog: usize,
    /// Joint levels $F$-statistic $F_{\text{PSS}}$.
    pub f_stat: f64,
    /// Numerator degrees of freedom $d_F$ (`k + 1` for Cases I/III/V, `k + 2` for II/IV).
    pub f_df1: usize,
    /// Denominator residual degrees of freedom $N_{\text{eff}} - K_U$.
    pub f_df2: usize,
    /// Asymptotic or Monte Carlo $I(0)/I(1)$ critical values for $F_{\text{PSS}}$.
    pub f_crit: Vec<BoundsCriticalValues>,
    /// Monte Carlo upper-tail p-value under $I(0)$ null (if `mc_reps > 0`).
    pub f_p_i0: Option<f64>,
    /// Monte Carlo upper-tail p-value under $I(1)$ null (if `mc_reps > 0`).
    pub f_p_i1: Option<f64>,
    /// Error-correction $t$-statistic $t_{\text{PSS}} = \hat{\pi}_y / \operatorname{SE}(\hat{\pi}_y)$
    /// (`Some` for Cases I, III, V; `None` for Cases II, IV).
    pub t_stat: Option<f64>,
    /// Critical values for $t_{\text{PSS}}$ (empty for Cases II, IV).
    pub t_crit: Vec<BoundsCriticalValues>,
    /// Monte Carlo left-tail p-value under $I(0)$ null for $t_{\text{PSS}}$.
    pub t_p_i0: Option<f64>,
    /// Monte Carlo left-tail p-value under $I(1)$ null for $t_{\text{PSS}}$.
    pub t_p_i1: Option<f64>,
}

/// Fitted ARDL-ECM model returned by [`ArdlModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArdlFit {
    /// Selected AR lag order $p$.
    pub p: usize,
    /// Selected distributed lag orders $q_1, \dots, q_k$.
    pub q: Vec<usize>,
    /// PSS deterministic case.
    pub case: ArdlCase,
    /// Effective estimation sample size $N_{\text{eff}} = T - m_0$.
    pub n_obs: usize,
    /// Speed-of-adjustment / error-correction coefficient $\hat{\pi}_y$.
    pub ect_coef: f64,
    /// Standard error of $\hat{\pi}_y$.
    pub ect_se: f64,
    /// Long-run level multipliers $\hat{\theta}_j = -\hat{\pi}_{x,j} / \hat{\pi}_y$ ($j = 0..k$).
    pub long_run_coefs: Vec<f64>,
    /// Exact Delta-method standard errors of $\hat{\theta}_j$.
    pub long_run_se: Vec<f64>,
    /// Exact Delta-method covariance matrix $\widehat{\operatorname{Cov}}(\hat{\boldsymbol{\theta}})$.
    #[serde(with = "serde_mat")]
    pub long_run_vcov: Mat<f64>,
    /// Parameter names in the unrestricted ECM regression.
    pub uecm_param_names: Vec<String>,
    /// Unrestricted ECM OLS parameter estimates.
    pub uecm_params: Vec<f64>,
    /// Unrestricted ECM OLS standard errors.
    pub uecm_se: Vec<f64>,
    /// Unrestricted ECM residuals $\hat{u}_t$.
    pub residuals: Vec<f64>,
    /// Residual variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Coefficient of determination $R^2$ of the UECM regression.
    pub r_squared: f64,
    /// Gaussian log-likelihood on the effective sample.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Pesaran–Shin–Smith (2001) cointegration bounds test result.
    pub bounds_test: ArdlBoundsTest,
}

// Exact Pesaran, Shin & Smith (2001) Tables CI(i)–CI(v) (F-stat, k = 0..=10, alpha = 10%, 5%, 2.5%, 1%).
const PSS_LEVELS: [f64; 4] = [0.10, 0.05, 0.025, 0.01];

const PSS_F_CASE1: [[(f64, f64); 4]; 11] = [
    [(3.00, 3.00), (4.20, 4.20), (5.47, 5.47), (7.17, 7.17)],
    [(2.44, 3.28), (3.15, 4.11), (3.88, 4.92), (4.81, 6.02)],
    [(2.17, 3.19), (2.72, 3.83), (3.22, 4.50), (3.88, 5.30)],
    [(2.01, 3.10), (2.45, 3.63), (2.87, 4.16), (3.42, 4.84)],
    [(1.90, 3.01), (2.26, 3.48), (2.62, 3.90), (3.07, 4.44)],
    [(1.81, 2.93), (2.14, 3.34), (2.44, 3.71), (2.82, 4.21)],
    [(1.75, 2.87), (2.04, 3.24), (2.32, 3.59), (2.66, 4.05)],
    [(1.70, 2.83), (1.97, 3.18), (2.22, 3.49), (2.54, 3.91)],
    [(1.66, 2.79), (1.91, 3.11), (2.15, 3.40), (2.45, 3.79)],
    [(1.63, 2.75), (1.86, 3.05), (2.08, 3.33), (2.37, 3.68)],
    [(1.60, 2.72), (1.82, 2.99), (2.02, 3.27), (2.29, 3.60)],
];

const PSS_F_CASE2: [[(f64, f64); 4]; 11] = [
    [(3.80, 3.80), (4.60, 4.60), (5.39, 5.39), (6.44, 6.44)],
    [(3.02, 3.51), (3.62, 4.16), (4.18, 4.79), (4.94, 5.58)],
    [(2.63, 3.35), (3.10, 3.87), (3.55, 4.38), (4.13, 5.00)],
    [(2.37, 3.20), (2.79, 3.67), (3.15, 4.08), (3.65, 4.66)],
    [(2.20, 3.09), (2.56, 3.49), (2.88, 3.87), (3.29, 4.37)],
    [(2.08, 3.00), (2.39, 3.38), (2.70, 3.73), (3.06, 4.15)],
    [(1.99, 2.94), (2.27, 3.28), (2.55, 3.61), (2.88, 3.99)],
    [(1.92, 2.89), (2.17, 3.21), (2.43, 3.51), (2.73, 3.90)],
    [(1.85, 2.85), (2.11, 3.15), (2.33, 3.42), (2.62, 3.77)],
    [(1.80, 2.80), (2.04, 3.08), (2.24, 3.35), (2.50, 3.68)],
    [(1.76, 2.77), (1.98, 3.04), (2.18, 3.28), (2.41, 3.61)],
];

const PSS_F_CASE3: [[(f64, f64); 4]; 11] = [
    [(6.58, 6.58), (8.21, 8.21), (9.80, 9.80), (11.79, 11.79)],
    [(4.04, 4.78), (4.94, 5.73), (5.77, 6.68), (6.84, 7.84)],
    [(3.17, 4.14), (3.79, 4.85), (4.41, 5.52), (5.15, 6.36)],
    [(2.72, 3.77), (3.23, 4.35), (3.69, 4.89), (4.29, 5.61)],
    [(2.45, 3.52), (2.86, 4.01), (3.25, 4.49), (3.74, 5.06)],
    [(2.26, 3.35), (2.62, 3.79), (2.96, 4.18), (3.41, 4.68)],
    [(2.12, 3.23), (2.45, 3.61), (2.75, 3.99), (3.15, 4.43)],
    [(2.03, 3.13), (2.32, 3.50), (2.60, 3.84), (2.96, 4.26)],
    [(1.95, 3.06), (2.22, 3.39), (2.48, 3.70), (2.79, 4.10)],
    [(1.88, 2.99), (2.14, 3.30), (2.37, 3.60), (2.65, 3.97)],
    [(1.83, 2.94), (2.06, 3.24), (2.28, 3.50), (2.54, 3.86)],
];

const PSS_F_CASE4: [[(f64, f64); 4]; 11] = [
    [(5.37, 5.37), (6.29, 6.29), (7.14, 7.14), (8.26, 8.26)],
    [(4.05, 4.49), (4.68, 5.15), (5.30, 5.83), (6.10, 6.73)],
    [(3.38, 4.02), (3.88, 4.61), (4.37, 5.16), (4.99, 5.85)],
    [(2.97, 3.74), (3.38, 4.23), (3.80, 4.68), (4.30, 5.23)],
    [(2.68, 3.53), (3.05, 3.97), (3.40, 4.36), (3.81, 4.92)],
    [(2.49, 3.38), (2.81, 3.76), (3.11, 4.13), (3.50, 4.63)],
    [(2.33, 3.25), (2.63, 3.62), (2.90, 3.94), (3.27, 4.39)],
    [(2.22, 3.17), (2.50, 3.50), (2.76, 3.81), (3.07, 4.23)],
    [(2.13, 3.09), (2.38, 3.41), (2.62, 3.70), (2.93, 4.06)],
    [(2.05, 3.02), (2.30, 3.33), (2.52, 3.60), (2.79, 3.93)],
    [(1.98, 2.97), (2.21, 3.25), (2.42, 3.52), (2.68, 3.84)],
];

const PSS_F_CASE5: [[(f64, f64); 4]; 11] = [
    [(9.81, 9.81), (11.64, 11.64), (13.36, 13.36), (15.73, 15.73)],
    [(5.59, 6.26), (6.56, 7.30), (7.46, 8.27), (8.74, 9.63)],
    [(4.19, 5.06), (4.87, 5.85), (5.49, 6.59), (6.34, 7.52)],
    [(3.47, 4.45), (4.01, 5.07), (4.52, 5.62), (5.17, 6.36)],
    [(3.03, 4.06), (3.47, 4.57), (3.89, 5.07), (4.40, 5.72)],
    [(2.75, 3.79), (3.12, 4.25), (3.47, 4.67), (3.93, 5.23)],
    [(2.53, 3.59), (2.87, 4.00), (3.19, 4.38), (3.60, 4.90)],
    [(2.38, 3.45), (2.69, 3.83), (2.98, 4.16), (3.34, 4.63)],
    [(2.26, 3.34), (2.55, 3.68), (2.82, 4.02), (3.15, 4.43)],
    [(2.16, 3.24), (2.43, 3.56), (2.67, 3.87), (2.97, 4.24)],
    [(2.07, 3.16), (2.33, 3.46), (2.56, 3.76), (2.84, 4.10)],
];

const PSS_T_CASE1: [[(f64, f64); 4]; 11] = [
    [
        (-1.62, -1.62),
        (-1.95, -1.95),
        (-2.24, -2.24),
        (-2.58, -2.58),
    ],
    [
        (-1.62, -2.28),
        (-1.95, -2.60),
        (-2.24, -2.89),
        (-2.58, -3.22),
    ],
    [
        (-1.62, -2.68),
        (-1.95, -3.02),
        (-2.24, -3.31),
        (-2.58, -3.66),
    ],
    [
        (-1.62, -3.00),
        (-1.95, -3.33),
        (-2.24, -3.64),
        (-2.58, -3.97),
    ],
    [
        (-1.62, -3.26),
        (-1.95, -3.60),
        (-2.24, -3.89),
        (-2.58, -4.23),
    ],
    [
        (-1.62, -3.49),
        (-1.95, -3.83),
        (-2.24, -4.12),
        (-2.58, -4.44),
    ],
    [
        (-1.62, -3.70),
        (-1.95, -4.04),
        (-2.24, -4.34),
        (-2.58, -4.67),
    ],
    [
        (-1.62, -3.90),
        (-1.95, -4.23),
        (-2.24, -4.54),
        (-2.58, -4.88),
    ],
    [
        (-1.62, -4.08),
        (-1.95, -4.41),
        (-2.24, -4.71),
        (-2.58, -5.07),
    ],
    [
        (-1.62, -4.25),
        (-1.95, -4.58),
        (-2.24, -4.88),
        (-2.58, -5.23),
    ],
    [
        (-1.62, -4.42),
        (-1.95, -4.76),
        (-2.24, -5.06),
        (-2.58, -5.41),
    ],
];

const PSS_T_CASE3: [[(f64, f64); 4]; 11] = [
    [
        (-2.57, -2.57),
        (-2.86, -2.86),
        (-3.13, -3.13),
        (-3.43, -3.43),
    ],
    [
        (-2.57, -2.91),
        (-2.86, -3.22),
        (-3.13, -3.50),
        (-3.43, -3.82),
    ],
    [
        (-2.57, -3.21),
        (-2.86, -3.53),
        (-3.13, -3.80),
        (-3.43, -4.10),
    ],
    [
        (-2.57, -3.46),
        (-2.86, -3.78),
        (-3.13, -4.05),
        (-3.43, -4.37),
    ],
    [
        (-2.57, -3.66),
        (-2.86, -3.99),
        (-3.13, -4.26),
        (-3.43, -4.60),
    ],
    [
        (-2.57, -3.86),
        (-2.86, -4.19),
        (-3.13, -4.46),
        (-3.43, -4.79),
    ],
    [
        (-2.57, -4.04),
        (-2.86, -4.38),
        (-3.13, -4.66),
        (-3.43, -4.99),
    ],
    [
        (-2.57, -4.23),
        (-2.86, -4.57),
        (-3.13, -4.85),
        (-3.43, -5.19),
    ],
    [
        (-2.57, -4.40),
        (-2.86, -4.72),
        (-3.13, -5.02),
        (-3.43, -5.37),
    ],
    [
        (-2.57, -4.56),
        (-2.86, -4.88),
        (-3.13, -5.18),
        (-3.43, -5.54),
    ],
    [
        (-2.57, -4.69),
        (-2.86, -5.03),
        (-3.13, -5.34),
        (-3.43, -5.68),
    ],
];

const PSS_T_CASE5: [[(f64, f64); 4]; 11] = [
    [
        (-3.13, -3.13),
        (-3.41, -3.41),
        (-3.65, -3.65),
        (-3.96, -3.96),
    ],
    [
        (-3.13, -3.40),
        (-3.41, -3.69),
        (-3.65, -3.96),
        (-3.96, -4.26),
    ],
    [
        (-3.13, -3.63),
        (-3.41, -3.95),
        (-3.65, -4.20),
        (-3.96, -4.53),
    ],
    [
        (-3.13, -3.84),
        (-3.41, -4.16),
        (-3.65, -4.42),
        (-3.96, -4.73),
    ],
    [
        (-3.13, -4.04),
        (-3.41, -4.36),
        (-3.65, -4.62),
        (-3.96, -4.96),
    ],
    [
        (-3.13, -4.21),
        (-3.41, -4.52),
        (-3.65, -4.79),
        (-3.96, -5.13),
    ],
    [
        (-3.13, -4.37),
        (-3.41, -4.69),
        (-3.65, -4.96),
        (-3.96, -5.31),
    ],
    [
        (-3.13, -4.53),
        (-3.41, -4.85),
        (-3.65, -5.14),
        (-3.96, -5.49),
    ],
    [
        (-3.13, -4.68),
        (-3.41, -5.01),
        (-3.65, -5.30),
        (-3.96, -5.65),
    ],
    [
        (-3.13, -4.82),
        (-3.41, -5.15),
        (-3.65, -5.44),
        (-3.96, -5.79),
    ],
    [
        (-3.13, -4.94),
        (-3.41, -5.29),
        (-3.65, -5.59),
        (-3.96, -5.94),
    ],
];

fn pss_table_crit(
    case: ArdlCase,
    k: usize,
) -> (Vec<BoundsCriticalValues>, Vec<BoundsCriticalValues>) {
    let f_row = match case {
        ArdlCase::CaseI => &PSS_F_CASE1[k],
        ArdlCase::CaseII => &PSS_F_CASE2[k],
        ArdlCase::CaseIII => &PSS_F_CASE3[k],
        ArdlCase::CaseIV => &PSS_F_CASE4[k],
        ArdlCase::CaseV => &PSS_F_CASE5[k],
    };
    let f_crit: Vec<BoundsCriticalValues> = PSS_LEVELS
        .iter()
        .zip(f_row.iter())
        .map(|(&level, &(i0, i1))| BoundsCriticalValues { level, i0, i1 })
        .collect();
    let t_crit: Vec<BoundsCriticalValues> = match case {
        ArdlCase::CaseI => PSS_LEVELS
            .iter()
            .zip(PSS_T_CASE1[k].iter())
            .map(|(&level, &(i0, i1))| BoundsCriticalValues { level, i0, i1 })
            .collect(),
        ArdlCase::CaseIII => PSS_LEVELS
            .iter()
            .zip(PSS_T_CASE3[k].iter())
            .map(|(&level, &(i0, i1))| BoundsCriticalValues { level, i0, i1 })
            .collect(),
        ArdlCase::CaseV => PSS_LEVELS
            .iter()
            .zip(PSS_T_CASE5[k].iter())
            .map(|(&level, &(i0, i1))| BoundsCriticalValues { level, i0, i1 })
            .collect(),
        ArdlCase::CaseII | ArdlCase::CaseIV => Vec::new(),
    };
    (f_crit, t_crit)
}

struct UecmDesign {
    dy: Vec<f64>,
    x_mat: Mat<f64>,
    names: Vec<String>,
    restricted_cols: Vec<usize>,
    pi_y_col: usize,
    pi_x_start: usize,
}

struct UecmEval {
    f_stat: f64,
    t_stat: Option<f64>,
    params: Vec<f64>,
    xtx_inv: Mat<f64>,
    resid: Vec<f64>,
    sigma2: f64,
}

struct PssMcResult {
    f_crit: Vec<BoundsCriticalValues>,
    f_p_i0: Option<f64>,
    f_p_i1: Option<f64>,
    t_crit: Vec<BoundsCriticalValues>,
    t_p_i0: Option<f64>,
    t_p_i1: Option<f64>,
}

fn build_uecm_design(
    y: &[f64],
    x: MatRef<'_, f64>,
    p: usize,
    q: &[usize],
    case: ArdlCase,
    m0: usize,
) -> UecmDesign {
    let t_len = y.len();
    let n_eff = t_len - m0;
    let k_exog = x.ncols();

    let mut cols: Vec<Vec<f64>> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut restricted_cols: Vec<usize> = Vec::new();

    // Deterministics
    let has_const = !matches!(case, ArdlCase::CaseI);
    let has_trend = matches!(case, ArdlCase::CaseIV | ArdlCase::CaseV);
    if has_const {
        if matches!(case, ArdlCase::CaseII) {
            restricted_cols.push(cols.len());
        }
        cols.push(vec![1.0; n_eff]);
        names.push("const".to_owned());
    }
    if has_trend {
        if matches!(case, ArdlCase::CaseIV) {
            restricted_cols.push(cols.len());
        }
        cols.push((m0..t_len).map(|t| (t + 1) as f64).collect());
        names.push("trend".to_owned());
    }

    // Level terms y_{t-1} and x_{j, t-1}
    let pi_y_col = cols.len();
    restricted_cols.push(pi_y_col);
    cols.push((m0..t_len).map(|t| y[t - 1]).collect());
    names.push("L1.y".to_owned());

    let pi_x_start = cols.len();
    for j in 0..k_exog {
        restricted_cols.push(cols.len());
        cols.push((m0..t_len).map(|t| x[(t - 1, j)]).collect());
        names.push(format!("L1.x{j}"));
    }

    // Short-run differences Delta y_{t-i}, i = 1..p-1
    for lag in 1..p {
        cols.push((m0..t_len).map(|t| y[t - lag] - y[t - lag - 1]).collect());
        names.push(format!("D.L{lag}.y"));
    }

    // Short-run differences Delta x_{j, t-ell}, ell = 0..q_j-1
    for (j, &qj) in q.iter().enumerate() {
        for lag in 0..qj {
            cols.push(
                (m0..t_len)
                    .map(|t| x[(t - lag, j)] - x[(t - lag - 1, j)])
                    .collect(),
            );
            names.push(format!("D.L{lag}.x{j}"));
        }
    }

    let dy: Vec<f64> = (m0..t_len).map(|t| y[t] - y[t - 1]).collect();
    let p_cols = cols.len();
    let x_mat = Mat::from_fn(n_eff, p_cols, |r, c| cols[c][r]);
    UecmDesign {
        dy,
        x_mat,
        names,
        restricted_cols,
        pi_y_col,
        pi_x_start,
    }
}

fn eval_uecm_f_and_t(
    dy: &[f64],
    x_u: MatRef<'_, f64>,
    restricted_cols: &[usize],
    pi_y_col: usize,
    has_t: bool,
) -> SoResult<UecmEval> {
    let n = dy.len();
    let k_u = x_u.ncols();
    if n <= k_u {
        return Err(SoError::InsufficientObservations {
            context: "ARDL UECM".to_owned(),
            required: k_u + 1,
            actual: n,
        });
    }
    let y_mat = Mat::from_fn(n, 1, |i, _| dy[i]);
    let (beta_mat, xtx_inv) = equilibrated_ls_full_rank(x_u, y_mat.as_ref(), "ARDL UECM")?;
    let params: Vec<f64> = (0..k_u).map(|j| beta_mat[(j, 0)]).collect();
    let fitted = mat_vec_mul(x_u, &params)?;
    let mut rss_u = NeumaierSum::new();
    let mut resid = Vec::with_capacity(n);
    for i in 0..n {
        let e = dy[i] - fitted[i];
        resid.push(e);
        rss_u.add(e * e);
    }
    let rss_u_val = rss_u.sum();
    let df2 = n - k_u;
    let sigma2 = rss_u_val / (df2 as f64);

    // Restricted regression removing restricted_cols.
    let kept_cols: Vec<usize> = (0..k_u).filter(|c| !restricted_cols.contains(c)).collect();
    let rss_r_val = if kept_cols.is_empty() {
        let mut ss = NeumaierSum::new();
        for &v in dy {
            ss.add(v * v);
        }
        ss.sum()
    } else {
        let x_r = Mat::from_fn(n, kept_cols.len(), |r, c| x_u[(r, kept_cols[c])]);
        let qr_r = ColPivQrSolver::factor_equilibrated(x_r.as_ref())?;
        let beta_r = qr_r.solve_ls(col_ref_from_slice(dy))?;
        let mut ss = NeumaierSum::new();
        for i in 0..n {
            let mut pred = 0.0_f64;
            for c in 0..kept_cols.len() {
                pred += x_r[(i, c)] * beta_r[c];
            }
            let e = dy[i] - pred;
            ss.add(e * e);
        }
        ss.sum()
    };

    let d_f = restricted_cols.len();
    let f_stat = if sigma2 > 0.0 && d_f > 0 {
        ((rss_r_val - rss_u_val).max(0.0) / (d_f as f64)) / sigma2
    } else {
        0.0
    };
    let t_stat = if has_t {
        let se_pi_y = (sigma2 * xtx_inv[(pi_y_col, pi_y_col)]).max(0.0).sqrt();
        Some(if se_pi_y > 0.0 {
            params[pi_y_col] / se_pi_y
        } else {
            0.0
        })
    } else {
        None
    };

    Ok(UecmEval {
        f_stat,
        t_stat,
        params,
        xtx_inv,
        resid,
        sigma2,
    })
}

fn simulate_pss_bounds_mc(
    case: ArdlCase,
    k_exog: usize,
    n_eff: usize,
    reps: usize,
    seed: u64,
    f_obs: f64,
    t_obs: Option<f64>,
) -> SoResult<PssMcResult> {
    let mut rng = SoRng::seed(seed);
    let t_sim = n_eff.max(40) + 2;
    let has_t = matches!(case, ArdlCase::CaseI | ArdlCase::CaseIII | ArdlCase::CaseV);
    let q_zero = vec![0usize; k_exog];

    let mut f_i0 = Vec::with_capacity(reps);
    let mut f_i1 = Vec::with_capacity(reps);
    let mut t_i0 = Vec::with_capacity(reps);
    let mut t_i1 = Vec::with_capacity(reps);

    for &is_i1 in &[false, true] {
        for _ in 0..reps {
            let mut y_sim = vec![0.0_f64; t_sim];
            for t in 1..t_sim {
                y_sim[t] = y_sim[t - 1] + rng.standard_normal();
            }
            let mut x_sim = Mat::<f64>::zeros(t_sim, k_exog);
            for j in 0..k_exog {
                let mut acc = 0.0_f64;
                for t in 0..t_sim {
                    let e = rng.standard_normal();
                    if is_i1 {
                        acc += e;
                        x_sim[(t, j)] = acc;
                    } else {
                        x_sim[(t, j)] = e;
                    }
                }
            }
            let des = build_uecm_design(&y_sim, x_sim.as_ref(), 1, &q_zero, case, 1);
            if let Ok(ev) = eval_uecm_f_and_t(
                &des.dy,
                des.x_mat.as_ref(),
                &des.restricted_cols,
                des.pi_y_col,
                has_t,
            ) {
                if is_i1 {
                    f_i1.push(ev.f_stat);
                    if let Some(tv) = ev.t_stat {
                        t_i1.push(tv);
                    }
                } else {
                    f_i0.push(ev.f_stat);
                    if let Some(tv) = ev.t_stat {
                        t_i0.push(tv);
                    }
                }
            }
        }
    }

    f_i0.sort_unstable_by(f64::total_cmp);
    f_i1.sort_unstable_by(f64::total_cmp);
    t_i0.sort_unstable_by(f64::total_cmp);
    t_i1.sort_unstable_by(f64::total_cmp);

    let emp_q = |sorted: &[f64], prob: f64| -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let idx = ((prob * (sorted.len() as f64)).floor() as usize).min(sorted.len() - 1);
        sorted[idx]
    };

    let f_crit: Vec<BoundsCriticalValues> = PSS_LEVELS
        .iter()
        .map(|&level| BoundsCriticalValues {
            level,
            i0: emp_q(&f_i0, 1.0 - level),
            i1: emp_q(&f_i1, 1.0 - level),
        })
        .collect();
    let f_p_i0 = Some(
        ((1 + f_i0.iter().filter(|&&v| v >= f_obs).count()) as f64) / ((f_i0.len() + 1) as f64),
    );
    let f_p_i1 = Some(
        ((1 + f_i1.iter().filter(|&&v| v >= f_obs).count()) as f64) / ((f_i1.len() + 1) as f64),
    );

    let (t_crit, t_p_i0, t_p_i1) = if let Some(tv) = t_obs {
        let tc = PSS_LEVELS
            .iter()
            .map(|&level| BoundsCriticalValues {
                level,
                i0: emp_q(&t_i0, level),
                i1: emp_q(&t_i1, level),
            })
            .collect();
        let p0 = Some(
            ((1 + t_i0.iter().filter(|&&v| v <= tv).count()) as f64) / ((t_i0.len() + 1) as f64),
        );
        let p1 = Some(
            ((1 + t_i1.iter().filter(|&&v| v <= tv).count()) as f64) / ((t_i1.len() + 1) as f64),
        );
        (tc, p0, p1)
    } else {
        (Vec::new(), None, None)
    };

    Ok(PssMcResult {
        f_crit,
        f_p_i0,
        f_p_i1,
        t_crit,
        t_p_i0,
        t_p_i1,
    })
}

/// Autoregressive Distributed Lag (`ArdlModel`) with Pesaran–Shin–Smith (2001) ECM & bounds test.
#[derive(Debug, Clone, Copy, Default)]
pub struct ArdlModel;

impl ArdlModel {
    /// Fit an ARDL-ECM model and compute the Pesaran–Shin–Smith (2001) bounds $F$/$t$ tests.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
    /// [`SoError::InvalidInput`], [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`].
    pub fn fit(y: &[f64], x: MatRef<'_, f64>, config: &ArdlConfig) -> SoResult<ArdlFit> {
        let t_len = y.len();
        if t_len < 10 {
            return Err(SoError::InsufficientObservations {
                context: "ArdlModel::fit".to_owned(),
                required: 10,
                actual: t_len,
            });
        }
        validate_finite_slice("ArdlModel::y", y)?;
        if x.nrows() != t_len {
            return Err(SoError::DimensionMismatch {
                context: "ArdlModel::fit x rows".to_owned(),
                expected: t_len,
                actual: x.nrows(),
            });
        }
        let k_exog = x.ncols();
        validate_finite_mat("ArdlModel::x", x)?;

        let (best_p, best_q) = if let (Some(p_fix), Some(q_fix)) = (config.p, config.q.as_ref()) {
            if p_fix == 0 {
                return Err(SoError::InvalidInput(
                    "ArdlConfig::p must be >= 1".to_owned(),
                ));
            }
            if q_fix.len() != k_exog {
                return Err(SoError::DimensionMismatch {
                    context: "ArdlConfig::q length".to_owned(),
                    expected: k_exog,
                    actual: q_fix.len(),
                });
            }
            (p_fix, q_fix.clone())
        } else {
            // Common-sample lag selection (m0 = max(max_p, max_q, 1)).
            let p_max = config.p.unwrap_or(config.max_p).max(1);
            let q_max = config.max_q;
            let m0_grid = p_max.max(q_max).max(1);
            if t_len <= m0_grid + k_exog + 4 {
                return Err(SoError::InsufficientObservations {
                    context: "ArdlModel automatic lag selection".to_owned(),
                    required: m0_grid + k_exog + 5,
                    actual: t_len,
                });
            }

            let p_range = if let Some(pf) = config.p {
                pf..=pf
            } else {
                1..=p_max
            };

            let mut best_ic = f64::INFINITY;
            let mut chosen_p = 1usize;
            let mut chosen_q = vec![0usize; k_exog];

            // Coordinate search when k_exog > 2 to avoid exponential grid explosion; exact grid for k_exog <= 2.
            if k_exog <= 2 {
                let mut q_combos: Vec<Vec<usize>> = vec![Vec::new()];
                for _ in 0..k_exog {
                    let mut next = Vec::new();
                    for prefix in &q_combos {
                        for qv in 0..=q_max {
                            let mut c = prefix.clone();
                            c.push(qv);
                            next.push(c);
                        }
                    }
                    q_combos = next;
                }
                for p_cand in p_range {
                    for q_cand in &q_combos {
                        if let Some(ic) = eval_ardl_ic(
                            y,
                            x,
                            p_cand,
                            q_cand,
                            config.case,
                            m0_grid,
                            config.criterion,
                        ) && ic < best_ic
                        {
                            best_ic = ic;
                            chosen_p = p_cand;
                            chosen_q = q_cand.clone();
                        }
                    }
                }
            } else {
                // Step 1: common q across regressors with p search.
                for p_cand in p_range {
                    for q_all in 0..=q_max {
                        let q_cand = vec![q_all; k_exog];
                        if let Some(ic) = eval_ardl_ic(
                            y,
                            x,
                            p_cand,
                            &q_cand,
                            config.case,
                            m0_grid,
                            config.criterion,
                        ) && ic < best_ic
                        {
                            best_ic = ic;
                            chosen_p = p_cand;
                            chosen_q = q_cand;
                        }
                    }
                }
                // Step 2: coordinate refinement per regressor j.
                for j in 0..k_exog {
                    for qv in 0..=q_max {
                        let mut q_cand = chosen_q.clone();
                        q_cand[j] = qv;
                        if let Some(ic) = eval_ardl_ic(
                            y,
                            x,
                            chosen_p,
                            &q_cand,
                            config.case,
                            m0_grid,
                            config.criterion,
                        ) && ic < best_ic
                        {
                            best_ic = ic;
                            chosen_q = q_cand;
                        }
                    }
                }
            }
            (chosen_p, chosen_q)
        };

        let max_q_sel = best_q.iter().copied().max().unwrap_or(0);
        let m0 = best_p.max(max_q_sel).max(1);
        if t_len <= m0 + 2 {
            return Err(SoError::InsufficientObservations {
                context: "ArdlModel::fit effective sample".to_owned(),
                required: m0 + 3,
                actual: t_len,
            });
        }
        let n_eff = t_len - m0;
        let has_t = matches!(
            config.case,
            ArdlCase::CaseI | ArdlCase::CaseIII | ArdlCase::CaseV
        );
        let des = build_uecm_design(y, x, best_p, &best_q, config.case, m0);
        let dy = des.dy;
        let x_u = des.x_mat;
        let uecm_param_names = des.names;
        let restricted_cols = des.restricted_cols;
        let pi_y_col = des.pi_y_col;
        let pi_x_start = des.pi_x_start;

        let ev = eval_uecm_f_and_t(&dy, x_u.as_ref(), &restricted_cols, pi_y_col, has_t)?;
        let f_stat = ev.f_stat;
        let t_stat = ev.t_stat;
        let uecm_params = ev.params;
        let xtx_inv = ev.xtx_inv;
        let residuals = ev.resid;
        let sigma2 = ev.sigma2;

        let k_u = uecm_params.len();
        let uecm_se: Vec<f64> = (0..k_u)
            .map(|j| (sigma2 * xtx_inv[(j, j)]).max(0.0).sqrt())
            .collect();

        let pi_y = uecm_params[pi_y_col];
        let ect_se = uecm_se[pi_y_col];

        // Long-run multipliers theta_j = -pi_{x, j} / pi_y and exact Delta-method covariance.
        let mut long_run_coefs = Vec::with_capacity(k_exog);
        let mut g_jac = Mat::<f64>::zeros(k_exog, k_exog + 1);
        let mut v_pi = Mat::<f64>::zeros(k_exog + 1, k_exog + 1);
        let mut pi_indices = Vec::with_capacity(k_exog + 1);
        pi_indices.push(pi_y_col);
        for j in 0..k_exog {
            pi_indices.push(pi_x_start + j);
        }
        for a in 0..=k_exog {
            for b in 0..=k_exog {
                v_pi[(a, b)] = sigma2 * xtx_inv[(pi_indices[a], pi_indices[b])];
            }
        }
        let pi_y_safe = if pi_y.abs() > 1e-12 {
            pi_y
        } else {
            1e-12_f64.copysign(if pi_y == 0.0 { -1.0 } else { pi_y })
        };
        for j in 0..k_exog {
            let pi_xj = uecm_params[pi_x_start + j];
            long_run_coefs.push(-pi_xj / pi_y_safe);
            g_jac[(j, 0)] = pi_xj / (pi_y_safe * pi_y_safe);
            g_jac[(j, j + 1)] = -1.0 / pi_y_safe;
        }
        let long_run_vcov = if k_exog > 0 {
            let gv = mat_mul(g_jac.as_ref(), v_pi.as_ref())?;
            let mut out = mat_mul_t(gv.as_ref(), g_jac.as_ref())?;
            symmetrize(&mut out)?;
            out
        } else {
            Mat::<f64>::zeros(0, 0)
        };
        let long_run_se: Vec<f64> = (0..k_exog)
            .map(|j| long_run_vcov[(j, j)].max(0.0).sqrt())
            .collect();

        let mc_res = if config.mc_reps > 0 || k_exog > 10 {
            let reps = if config.mc_reps > 0 {
                config.mc_reps
            } else {
                500
            };
            simulate_pss_bounds_mc(
                config.case,
                k_exog,
                n_eff,
                reps,
                config.mc_seed,
                f_stat,
                t_stat,
            )?
        } else {
            let (fc, tc) = pss_table_crit(config.case, k_exog);
            PssMcResult {
                f_crit: fc,
                f_p_i0: None,
                f_p_i1: None,
                t_crit: tc,
                t_p_i0: None,
                t_p_i1: None,
            }
        };
        let f_crit = mc_res.f_crit;
        let f_p_i0 = mc_res.f_p_i0;
        let f_p_i1 = mc_res.f_p_i1;
        let t_crit = mc_res.t_crit;
        let t_p_i0 = mc_res.t_p_i0;
        let t_p_i1 = mc_res.t_p_i1;

        let mut rss = NeumaierSum::new();
        for &e in &residuals {
            rss.add(e * e);
        }
        let rss_val = rss.sum();
        let dy_bar = mean_slice(&dy);
        let mut tss = NeumaierSum::new();
        for &v in &dy {
            let d = v - dy_bar;
            tss.add(d * d);
        }
        let r_squared = if tss.sum() > 0.0 {
            1.0 - rss_val / tss.sum()
        } else {
            0.0
        };
        let sigma2_mle = (rss_val / (n_eff as f64)).max(1e-15);
        let log_likelihood = -(n_eff as f64) * (HALF_LN_2PI + 0.5 + 0.5 * sigma2_mle.ln());
        let (aic, _, bic) = info_criteria(log_likelihood, k_u + 1, n_eff);

        let bounds_test = ArdlBoundsTest {
            case: config.case,
            k_exog,
            f_stat,
            f_df1: restricted_cols.len(),
            f_df2: n_eff.saturating_sub(k_u),
            f_crit,
            f_p_i0,
            f_p_i1,
            t_stat,
            t_crit,
            t_p_i0,
            t_p_i1,
        };

        Ok(ArdlFit {
            p: best_p,
            q: best_q,
            case: config.case,
            n_obs: n_eff,
            ect_coef: pi_y,
            ect_se,
            long_run_coefs,
            long_run_se,
            long_run_vcov,
            uecm_param_names,
            uecm_params,
            uecm_se,
            residuals,
            sigma2,
            r_squared,
            log_likelihood,
            aic,
            bic,
            bounds_test,
        })
    }
}

fn eval_ardl_ic(
    y: &[f64],
    x: MatRef<'_, f64>,
    p: usize,
    q: &[usize],
    case: ArdlCase,
    m0: usize,
    criterion: AutoArimaCriterion,
) -> Option<f64> {
    let des = build_uecm_design(y, x, p, q, case, m0);
    let dy = des.dy;
    let x_u = des.x_mat;
    let n = dy.len();
    let k = x_u.ncols();
    if n <= k + 1 {
        return None;
    }
    let qr = ColPivQrSolver::factor_equilibrated(x_u.as_ref()).ok()?;
    let beta = qr.solve_ls(col_ref_from_slice(&dy)).ok()?;
    let mut rss = NeumaierSum::new();
    for i in 0..n {
        let mut pred = 0.0_f64;
        for c in 0..k {
            pred += x_u[(i, c)] * beta[c];
        }
        let e = dy[i] - pred;
        rss.add(e * e);
    }
    let sigma2 = (rss.sum() / (n as f64)).max(1e-15);
    let ll = -(n as f64) * (HALF_LN_2PI + 0.5 + 0.5 * sigma2.ln());
    let (aic, aicc, bic) = info_criteria(ll, k + 1, n);
    Some(match criterion {
        AutoArimaCriterion::Aic => aic,
        AutoArimaCriterion::Aicc => aicc,
        AutoArimaCriterion::Bic => bic,
    })
}

// ============================================================================
// 3. Politis–White (2004) + Patton–Politis–White (2009) Optimal Block Length
// ============================================================================

/// Optimal stationary and circular block-bootstrap lengths returned by [`politis_white_block_length`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PolitisWhiteResult {
    /// Optimal average block length $\hat{b}_{\text{SB}}^*$ for the stationary bootstrap.
    pub stationary_block_length: f64,
    /// Optimal block length $\hat{b}_{\text{CB}}^*$ for the circular / moving block bootstrap.
    pub circular_block_length: f64,
    /// Selected flat-top spectral bandwidth $M$.
    pub bandwidth_m: usize,
    /// Estimated weighted spectral derivative $\hat{G}$.
    pub spectral_g: f64,
    /// Estimated long-run variance $\hat{c}_0$.
    pub long_run_var_c0: f64,
}

/// Politis–White (2004) + Patton–Politis–White (2009) automatic optimal block-length selector.
///
/// Uses `so_linalg::fft::autocovariance_rfft` and PPW (2009) variance constants
/// ($\hat{D}_{\text{SB}} = 2 \hat{c}_0^2$, $\hat{D}_{\text{CB}} = \frac{4}{3} \hat{c}_0^2$).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `y.len() < 10`, or [`SoError::NonFiniteInput`].
pub fn politis_white_block_length(y: &[f64]) -> SoResult<PolitisWhiteResult> {
    validate_series("politis_white_block_length", y, 10)?;
    let n = y.len();
    let nf = n as f64;

    let acov = autocovariance_rfft(y)?;
    let gamma0 = acov[0];
    if gamma0 <= 1e-30 {
        return Ok(PolitisWhiteResult {
            stationary_block_length: 1.0,
            circular_block_length: 1.0,
            bandwidth_m: 0,
            spectral_g: 0.0,
            long_run_var_c0: gamma0.max(0.0),
        });
    }

    let log10_n = nf.log10();
    let k_n = (log10_n.floor() as usize).max(5);
    let sqrt_n_ceil = nf.sqrt().ceil() as usize;
    let m_max = (sqrt_n_ceil + k_n).min(n - 1);
    let tau = 2.0 * (log10_n / nf).sqrt();
    let b_max = (3.0 * nf.sqrt()).min(nf / 3.0).ceil().max(1.0);

    let mut opt_m: Option<usize> = None;
    let search_end = (m_max + 1).saturating_sub(k_n);
    for m_cand in 1..=search_end {
        let all_small = (m_cand..(m_cand + k_n)).all(|lag| (acov[lag] / gamma0).abs() < tau);
        if all_small {
            opt_m = Some(m_cand);
            break;
        }
    }

    let bw_m = opt_m
        .map_or(m_max, |m| (2 * m.max(1)).min(m_max))
        .min(n - 1);
    if bw_m == 0 {
        return Ok(PolitisWhiteResult {
            stationary_block_length: 1.0,
            circular_block_length: 1.0,
            bandwidth_m: 0,
            spectral_g: 0.0,
            long_run_var_c0: gamma0,
        });
    }

    let mut g_sum = NeumaierSum::new();
    let mut c0_sum = NeumaierSum::new();
    c0_sum.add(gamma0);
    let mf = bw_m as f64;
    for (k, &gk) in acov.iter().enumerate().take(bw_m + 1).skip(1) {
        let u = (k as f64) / mf;
        let lam = (2.0 * (1.0 - u.abs())).clamp(0.0, 1.0);
        g_sum.add(2.0 * lam * (k as f64) * gk);
        c0_sum.add(2.0 * lam * gk);
    }

    let g_hat = g_sum.sum();
    let c0_hat = c0_sum.sum();
    let c0_sq = c0_hat * c0_hat;
    if c0_sq <= 1e-30 {
        return Ok(PolitisWhiteResult {
            stationary_block_length: 1.0,
            circular_block_length: 1.0,
            bandwidth_m: bw_m,
            spectral_g: g_hat,
            long_run_var_c0: c0_hat,
        });
    }

    let d_sb = 2.0 * c0_sq;
    let d_cb = (4.0 / 3.0) * c0_sq;
    let b_sb = ((2.0 * g_hat * g_hat * nf) / d_sb).cbrt().clamp(1.0, b_max);
    let b_cb = ((2.0 * g_hat * g_hat * nf) / d_cb).cbrt().clamp(1.0, b_max);

    Ok(PolitisWhiteResult {
        stationary_block_length: b_sb,
        circular_block_length: b_cb,
        bandwidth_m: bw_m,
        spectral_g: g_hat,
        long_run_var_c0: c0_hat,
    })
}

// ============================================================================
// 4. Forecast Comparison Tests (Diebold–Mariano HLN, Clark–West) & Risk Backtests
// ============================================================================

/// Loss function for [`diebold_mariano_test`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "loss", rename_all = "snake_case")]
pub enum DmLoss {
    /// Squared error loss $L(e) = e^2$.
    Squared,
    /// Absolute error loss $L(e) = |e|$.
    Absolute,
    /// Power loss $L(e) = |e|^p$ ($p > 0$).
    Power(f64),
}

/// Output of [`diebold_mariano_test`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DieboldMarianoResult {
    /// Diebold–Mariano (or HLN-adjusted) $t$-statistic.
    pub statistic: f64,
    /// Student-$t_{T-1}$ p-value under `alternative`.
    pub p_value: f64,
    /// Sample mean loss differential $\bar{d} = \frac{1}{T}\sum (L(e_{1,t}) - L(e_{2,t}))$.
    pub mean_loss_diff: f64,
    /// Estimated long-run variance $\hat{\omega}^2$.
    pub lrv: f64,
    /// Student-$t$ degrees of freedom $T - 1$.
    pub df: usize,
    /// Whether Bartlett/Newey–West LRV was used (either requested or triggered by non-PSD guard).
    pub used_bartlett_fallback: bool,
    /// Whether the Harvey–Leybourne–Newbold small-sample correction was applied.
    pub hln_corrected: bool,
}

fn sample_lrv_1d(d: &[f64], max_lag: usize, bartlett: bool) -> (f64, bool) {
    let t_len = d.len();
    let tf = t_len as f64;
    let d_bar = mean_slice(d);
    let max_k = max_lag.min(t_len.saturating_sub(1));

    let mut gammas = Vec::with_capacity(max_k + 1);
    for k in 0..=max_k {
        let mut acc = NeumaierSum::new();
        for t in k..t_len {
            acc.add((d[t] - d_bar) * (d[t - k] - d_bar));
        }
        gammas.push(acc.sum() / tf);
    }

    let g0 = gammas[0];
    if !bartlett {
        let mut rect = NeumaierSum::new();
        rect.add(g0);
        for &gk in gammas.iter().skip(1) {
            rect.add(2.0 * gk);
        }
        let w_rect = rect.sum();
        if w_rect > 1e-15 * g0.max(1e-30) {
            return (w_rect, false);
        }
    }

    let mut nw = NeumaierSum::new();
    nw.add(g0);
    let denom = (max_k + 1) as f64;
    for (k, &gk) in gammas.iter().enumerate().skip(1) {
        let wt = 1.0 - (k as f64) / denom;
        nw.add(2.0 * wt * gk);
    }
    (nw.sum().max(0.0), true)
}

/// Diebold–Mariano (1995) predictive accuracy test with Harvey–Leybourne–Newbold (1997)
/// small-sample correction and PSD Bartlett LRV fallback.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
pub fn diebold_mariano_test(
    e1: &[f64],
    e2: &[f64],
    horizon: usize,
    loss: DmLoss,
    hln_correction: bool,
    use_bartlett: bool,
    alternative: Alternative,
) -> SoResult<DieboldMarianoResult> {
    if e1.len() != e2.len() {
        return Err(SoError::DimensionMismatch {
            context: "diebold_mariano_test e1 vs e2".to_owned(),
            expected: e1.len(),
            actual: e2.len(),
        });
    }
    validate_series("diebold_mariano_test::e1", e1, 2)?;
    validate_series("diebold_mariano_test::e2", e2, 2)?;
    if horizon == 0 {
        return Err(SoError::InvalidInput(
            "diebold_mariano_test requires horizon >= 1".to_owned(),
        ));
    }
    if let DmLoss::Power(p) = loss {
        validate_positive("DmLoss::Power", p)?;
    }

    let t_len = e1.len();
    let d: Vec<f64> = e1
        .iter()
        .zip(e2.iter())
        .map(|(&a, &b)| match loss {
            DmLoss::Squared => a * a - b * b,
            DmLoss::Absolute => a.abs() - b.abs(),
            DmLoss::Power(p) => a.abs().powf(p) - b.abs().powf(p),
        })
        .collect();

    let d_bar = mean_slice(&d);
    let (lrv, used_bartlett) = sample_lrv_1d(&d, horizon - 1, use_bartlett);
    let tf = t_len as f64;
    let hf = horizon as f64;

    let hln_mult = if hln_correction {
        let inside = (tf + 1.0 - 2.0 * hf + hf * (hf - 1.0) / tf) / tf;
        if inside <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "diebold_mariano_test: HLN factor non-positive for T={t_len}, horizon={horizon}"
            )));
        }
        inside.sqrt()
    } else {
        1.0
    };

    let se = (lrv / tf).sqrt();
    let stat = if se > 0.0 {
        hln_mult * (d_bar / se)
    } else if d_bar == 0.0 {
        0.0
    } else {
        f64::INFINITY.copysign(d_bar)
    };

    let df = t_len - 1;
    let p_value = if stat.is_finite() {
        let cdf = nct_cdf(stat, df as f64, 0.0);
        match alternative {
            Alternative::TwoSided => (2.0 * cdf.min(1.0 - cdf)).clamp(0.0, 1.0),
            Alternative::Greater => (1.0 - cdf).clamp(0.0, 1.0),
            Alternative::Less => cdf.clamp(0.0, 1.0),
        }
    } else {
        match alternative {
            Alternative::TwoSided => 0.0,
            Alternative::Greater => {
                if stat.is_sign_positive() {
                    0.0
                } else {
                    1.0
                }
            }
            Alternative::Less => {
                if stat.is_sign_negative() {
                    0.0
                } else {
                    1.0
                }
            }
        }
    };

    Ok(DieboldMarianoResult {
        statistic: stat,
        p_value,
        mean_loss_diff: d_bar,
        lrv,
        df,
        used_bartlett_fallback: used_bartlett,
        hln_corrected: hln_correction,
    })
}

/// Output of [`clark_west_test`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClarkWestResult {
    /// One-sided Clark–West $t$-statistic (positive favors nesting model 2 over benchmark 1).
    pub statistic: f64,
    /// One-sided upper-tail standard normal p-value $\Phi(-t_{\text{CW}})$.
    pub p_value: f64,
    /// Mean MSPE-adjusted differential $\bar{\tilde{f}}$.
    pub mean_adj_diff: f64,
    /// Newey–West long-run variance of $\tilde{f}_t$.
    pub lrv: f64,
    /// Number of forecast observations $T$.
    pub n_obs: usize,
}

/// Clark & West (2007) MSPE-adjusted test for nested predictive models.
///
/// Tests $H_0$: parsimonious benchmark `y_hat1` has equal MSPE vs $H_1$: larger nesting
/// model `y_hat2` has strictly lower MSPE.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
pub fn clark_west_test(
    y: &[f64],
    y_hat1: &[f64],
    y_hat2: &[f64],
    horizon: usize,
) -> SoResult<ClarkWestResult> {
    let t_len = y.len();
    if y_hat1.len() != t_len || y_hat2.len() != t_len {
        return Err(SoError::DimensionMismatch {
            context: "clark_west_test inputs".to_owned(),
            expected: t_len,
            actual: if y_hat1.len() != t_len {
                y_hat1.len()
            } else {
                y_hat2.len()
            },
        });
    }
    validate_series("clark_west_test::y", y, 2)?;
    validate_series("clark_west_test::y_hat1", y_hat1, 2)?;
    validate_series("clark_west_test::y_hat2", y_hat2, 2)?;
    if horizon == 0 {
        return Err(SoError::InvalidInput(
            "clark_west_test requires horizon >= 1".to_owned(),
        ));
    }

    let f_tilde: Vec<f64> = (0..t_len)
        .map(|t| {
            let e1 = y[t] - y_hat1[t];
            let e2 = y[t] - y_hat2[t];
            let diff = y_hat1[t] - y_hat2[t];
            e1 * e1 - (e2 * e2 - diff * diff)
        })
        .collect();
    let mean_adj = mean_slice(&f_tilde);
    let (lrv, _) = sample_lrv_1d(&f_tilde, horizon - 1, true);
    let se = (lrv / (t_len as f64)).sqrt();
    let stat = if se > 0.0 {
        mean_adj / se
    } else if mean_adj == 0.0 {
        0.0
    } else {
        f64::INFINITY.copysign(mean_adj)
    };
    let p_value = if stat.is_finite() {
        norm_sf(stat).clamp(0.0, 1.0)
    } else if stat.is_sign_positive() {
        0.0
    } else {
        1.0
    };

    Ok(ClarkWestResult {
        statistic: stat,
        p_value,
        mean_adj_diff: mean_adj,
        lrv,
        n_obs: t_len,
    })
}

/// Output of [`var_kupiec_test`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VarKupiecResult {
    /// Unconditional coverage likelihood-ratio statistic $\mathrm{LR}_{\text{uc}} \ge 0$.
    pub lr_uc: f64,
    /// $\chi^2_1$ upper-tail p-value.
    pub p_value: f64,
    /// Observed VaR exceedances $N = \sum \mathbf{1}\{L_t > \text{VaR}_t\}$.
    pub n_exceedances: usize,
    /// Total observations $T$.
    pub n_obs: usize,
    /// Empirical exceedance rate $\hat{\pi} = N / T$.
    pub empirical_rate: f64,
    /// Nominal tail probability $p$.
    pub expected_rate: f64,
}

fn bernoulli_ll(k: usize, m: usize, q: f64) -> f64 {
    if k + m == 0 {
        return 0.0;
    }
    xlogy(k as f64, q) + xlog1py(m as f64, -q)
}

fn validate_var_inputs(
    context: &str,
    losses: &[f64],
    var_forecasts: &[f64],
    alpha_tail: f64,
    min_len: usize,
) -> SoResult<()> {
    if losses.len() != var_forecasts.len() {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} losses vs var_forecasts"),
            expected: losses.len(),
            actual: var_forecasts.len(),
        });
    }
    validate_series(context, losses, min_len)?;
    validate_finite_slice("var_forecasts", var_forecasts)?;
    if !alpha_tail.is_finite() || alpha_tail <= 0.0 || alpha_tail >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: alpha_tail must lie in (0, 1), got {alpha_tail}"
        )));
    }
    Ok(())
}

/// Kupiec (1995) Proportion-of-Failures unconditional Value-at-Risk coverage test.
///
/// Uses realized losses $L_t = -R_t$ and positive VaR thresholds $\text{VaR}_t$, counting
/// exceedances $I_t = \mathbf{1}\{L_t > \text{VaR}_t\}$. Handles $N = 0$ and $N = T$ exactly
/// via `so_special::{xlogy, xlog1py}` and clamps $\mathrm{LR}_{\text{uc}} \ge 0$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
pub fn var_kupiec_test(
    losses: &[f64],
    var_forecasts: &[f64],
    alpha_tail: f64,
) -> SoResult<VarKupiecResult> {
    validate_var_inputs("var_kupiec_test", losses, var_forecasts, alpha_tail, 1)?;
    let t_len = losses.len();
    let n_exc = losses
        .iter()
        .zip(var_forecasts.iter())
        .filter(|&(&l, &v)| l > v)
        .count();
    let pi_hat = (n_exc as f64) / (t_len as f64);
    let ll_alt = bernoulli_ll(n_exc, t_len - n_exc, pi_hat);
    let ll_null = bernoulli_ll(n_exc, t_len - n_exc, alpha_tail);
    // Mandatory #142 #4 guard: clamp rounding noise at 0.0 before gammaincc.
    let lr_uc = (2.0 * (ll_alt - ll_null)).max(0.0);
    let p_value = gammaincc(0.5, 0.5 * lr_uc).clamp(0.0, 1.0);

    Ok(VarKupiecResult {
        lr_uc,
        p_value,
        n_exceedances: n_exc,
        n_obs: t_len,
        empirical_rate: pi_hat,
        expected_rate: alpha_tail,
    })
}

/// Output of [`var_christoffersen_test`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VarChristoffersenResult {
    /// Unconditional coverage $\mathrm{LR}_{\text{uc}} \ge 0$.
    pub lr_uc: f64,
    /// $\chi^2_1$ p-value for unconditional coverage.
    pub p_value_uc: f64,
    /// Markov independence $\mathrm{LR}_{\text{ind}} \ge 0$.
    pub lr_ind: f64,
    /// $\chi^2_1$ p-value for independence.
    pub p_value_ind: f64,
    /// Conditional coverage $\mathrm{LR}_{\text{cc}} = \mathrm{LR}_{\text{uc}} + \mathrm{LR}_{\text{ind}}$.
    pub lr_cc: f64,
    /// $\chi^2_2$ p-value $\exp(-0.5\,\mathrm{LR}_{\text{cc}})$ for conditional coverage.
    pub p_value_cc: f64,
    /// Total observed exceedances $N$.
    pub n_exceedances: usize,
    /// Total observations $T$.
    pub n_obs: usize,
    /// Transition count matrix `[[n00, n01], [n10, n11]]`.
    pub transitions: [[usize; 2]; 2],
}

/// Christoffersen (1998) Markov independence and joint conditional VaR coverage test.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
pub fn var_christoffersen_test(
    losses: &[f64],
    var_forecasts: &[f64],
    alpha_tail: f64,
) -> SoResult<VarChristoffersenResult> {
    validate_var_inputs(
        "var_christoffersen_test",
        losses,
        var_forecasts,
        alpha_tail,
        2,
    )?;
    let kupiec = var_kupiec_test(losses, var_forecasts, alpha_tail)?;
    let hits: Vec<usize> = losses
        .iter()
        .zip(var_forecasts.iter())
        .map(|(&l, &v)| usize::from(l > v))
        .collect();
    let mut trans = [[0usize; 2]; 2];
    for w in hits.windows(2) {
        trans[w[0]][w[1]] += 1;
    }
    let n00 = trans[0][0];
    let n01 = trans[0][1];
    let n10 = trans[1][0];
    let n11 = trans[1][1];

    let n0 = n00 + n01;
    let n1 = n10 + n11;
    let n_tot = n0 + n1;
    let pi0 = if n0 > 0 {
        (n01 as f64) / (n0 as f64)
    } else {
        0.0
    };
    let pi1 = if n1 > 0 {
        (n11 as f64) / (n1 as f64)
    } else {
        0.0
    };
    let pi_pool = ((n01 + n11) as f64) / (n_tot as f64);

    let ll_alt = bernoulli_ll(n01, n00, pi0) + bernoulli_ll(n11, n10, pi1);
    let ll_null = bernoulli_ll(n01 + n11, n00 + n10, pi_pool);
    // Mandatory #142 #4 guard: clamp rounding noise at 0.0.
    let lr_ind = (2.0 * (ll_alt - ll_null)).max(0.0);
    let p_value_ind = gammaincc(0.5, 0.5 * lr_ind).clamp(0.0, 1.0);
    let lr_cc = kupiec.lr_uc + lr_ind;
    let p_value_cc = (-0.5 * lr_cc).exp().clamp(0.0, 1.0);

    Ok(VarChristoffersenResult {
        lr_uc: kupiec.lr_uc,
        p_value_uc: kupiec.p_value,
        lr_ind,
        p_value_ind,
        lr_cc,
        p_value_cc,
        n_exceedances: kupiec.n_exceedances,
        n_obs: kupiec.n_obs,
        transitions: trans,
    })
}

/// Output of [`es_mcneil_frey_test`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EsMcNeilFreyResult {
    /// Student-$t$ test statistic $t_{\text{MF}} = \bar{r} / (s_r / \sqrt{N})$.
    pub statistic: f64,
    /// One-sided Student-$t_{N-1}$ upper-tail p-value ($H_1$: risk underestimation).
    pub p_value_t: f64,
    /// Nonparametric recentered bootstrap upper-tail p-value (when `n_boot > 0`).
    pub p_value_boot: Option<f64>,
    /// Mean standardized exceedance residual $\bar{r}$.
    pub mean_exceedance_resid: f64,
    /// Number of VaR exceedances $N$.
    pub n_exceedances: usize,
}

/// McNeil & Frey (2000) Expected Shortfall exceedance-residual test (Student-$t$ + recentered bootstrap).
///
/// Tests $H_0: \mathbb{E}[(L_t - \text{ES}_t)/\sigma_t \mid L_t > \text{VaR}_t] = 0$ against
/// one-sided risk underestimation $H_1: \mathbb{E}[\cdot] > 0$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`] (if fewer than
/// 2 exceedances occur), [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
pub fn es_mcneil_frey_test(
    losses: &[f64],
    var_forecasts: &[f64],
    es_forecasts: &[f64],
    scales: Option<&[f64]>,
    n_boot: usize,
    seed: u64,
) -> SoResult<EsMcNeilFreyResult> {
    let t_len = losses.len();
    if var_forecasts.len() != t_len || es_forecasts.len() != t_len {
        return Err(SoError::DimensionMismatch {
            context: "es_mcneil_frey_test lengths".to_owned(),
            expected: t_len,
            actual: if var_forecasts.len() != t_len {
                var_forecasts.len()
            } else {
                es_forecasts.len()
            },
        });
    }
    validate_series("es_mcneil_frey_test::losses", losses, 2)?;
    validate_finite_slice("var_forecasts", var_forecasts)?;
    validate_finite_slice("es_forecasts", es_forecasts)?;
    if let Some(sc) = scales {
        if sc.len() != t_len {
            return Err(SoError::DimensionMismatch {
                context: "es_mcneil_frey_test scales".to_owned(),
                expected: t_len,
                actual: sc.len(),
            });
        }
        for (i, &s) in sc.iter().enumerate() {
            if !s.is_finite() || s <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "es_mcneil_frey_test: scale[{i}] must be finite and > 0, got {s}"
                )));
            }
        }
    }

    let mut resids = Vec::new();
    for t in 0..t_len {
        if losses[t] > var_forecasts[t] {
            let s = scales.map_or(1.0, |sc| sc[t]);
            resids.push((losses[t] - es_forecasts[t]) / s);
        }
    }
    let n_exc = resids.len();
    if n_exc < 2 {
        return Err(SoError::InsufficientObservations {
            context: "es_mcneil_frey_test exceedances".to_owned(),
            required: 2,
            actual: n_exc,
        });
    }

    let r_bar = mean_slice(&resids);
    let mut ss = NeumaierSum::new();
    for &r in &resids {
        let d = r - r_bar;
        ss.add(d * d);
    }
    let s_r = (ss.sum() / ((n_exc - 1) as f64)).sqrt();
    let t_stat = if s_r > 0.0 {
        r_bar / (s_r / (n_exc as f64).sqrt())
    } else if r_bar == 0.0 {
        0.0
    } else {
        f64::INFINITY.copysign(r_bar)
    };
    let p_value_t = if t_stat.is_finite() {
        (1.0 - nct_cdf(t_stat, (n_exc - 1) as f64, 0.0)).clamp(0.0, 1.0)
    } else if t_stat.is_sign_positive() {
        0.0
    } else {
        1.0
    };

    let p_value_boot = if n_boot > 0 {
        let centered: Vec<f64> = resids.iter().map(|&r| r - r_bar).collect();
        let mut rng = SoRng::seed(seed);
        let mut ge_count = 0usize;
        let mut draw = vec![0.0_f64; n_exc];
        for _ in 0..n_boot {
            for slot in &mut draw {
                *slot = centered[rng.gen_range_usize(n_exc)?];
            }
            let m = mean_slice(&draw);
            let mut sb = NeumaierSum::new();
            for &v in &draw {
                let d = v - m;
                sb.add(d * d);
            }
            let sd = (sb.sum() / ((n_exc - 1) as f64)).sqrt();
            let tb = if sd > 0.0 {
                m / (sd / (n_exc as f64).sqrt())
            } else {
                0.0
            };
            if tb >= t_stat {
                ge_count += 1;
            }
        }
        Some(((1 + ge_count) as f64) / ((n_boot + 1) as f64))
    } else {
        None
    };

    Ok(EsMcNeilFreyResult {
        statistic: t_stat,
        p_value_t,
        p_value_boot,
        mean_exceedance_resid: r_bar,
        n_exceedances: n_exc,
    })
}

/// Output of [`es_acerbi_szekely_test`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EsAcerbiSzekelyResult {
    /// $Z_1 = 1 - \frac{1}{N}\sum \frac{L_t I_t}{\text{ES}_t}$ (`None` if $N = 0$; negative indicates risk underestimation).
    pub z1: Option<f64>,
    /// Left-tail simulation p-value for $Z_1$ (when `sim_losses` supplied and $N \ge 1$).
    pub p_value_z1: Option<f64>,
    /// $Z_2 = 1 - \frac{1}{T p}\sum \frac{L_t I_t}{\text{ES}_t}$ (negative indicates risk underestimation).
    pub z2: f64,
    /// Left-tail simulation p-value for $Z_2$ (when `sim_losses` supplied).
    pub p_value_z2: Option<f64>,
    /// Number of observed exceedances $N$.
    pub n_exceedances: usize,
    /// Total observations $T$.
    pub n_obs: usize,
}

/// Acerbi & Székely (2014) $Z_1$ and $Z_2$ Expected Shortfall backtests.
///
/// Uses positive losses $L_t = -R_t$ and strictly positive $\text{ES}_t > 0$. Under $H_0$,
/// $\mathbb{E}\[Z_1\] = \mathbb{E}\[Z_2\] = 0$; negative values indicate risk underestimation.
/// Optional `sim_losses` ($B \times T$ matrix of predictive null loss trajectories) yields
/// exact left-tail simulation p-values.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
pub fn es_acerbi_szekely_test(
    losses: &[f64],
    var_forecasts: &[f64],
    es_forecasts: &[f64],
    alpha_tail: f64,
    sim_losses: Option<MatRef<'_, f64>>,
) -> SoResult<EsAcerbiSzekelyResult> {
    validate_var_inputs(
        "es_acerbi_szekely_test",
        losses,
        var_forecasts,
        alpha_tail,
        1,
    )?;
    let t_len = losses.len();
    if es_forecasts.len() != t_len {
        return Err(SoError::DimensionMismatch {
            context: "es_acerbi_szekely_test es_forecasts".to_owned(),
            expected: t_len,
            actual: es_forecasts.len(),
        });
    }
    validate_finite_slice("es_forecasts", es_forecasts)?;
    for (t, &es) in es_forecasts.iter().enumerate() {
        if es <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "es_acerbi_szekely_test requires strictly positive es_forecasts, got {es} at {t}"
            )));
        }
    }

    let mut sum_ratio = NeumaierSum::new();
    let mut n_exc = 0usize;
    for t in 0..t_len {
        if losses[t] > var_forecasts[t] {
            n_exc += 1;
            sum_ratio.add(losses[t] / es_forecasts[t]);
        }
    }
    let ratio_tot = sum_ratio.sum();
    let z1 = if n_exc > 0 {
        Some(1.0 - ratio_tot / (n_exc as f64))
    } else {
        None
    };
    let z2 = 1.0 - ratio_tot / ((t_len as f64) * alpha_tail);

    let (p_value_z1, p_value_z2) = if let Some(sim) = sim_losses {
        if sim.nrows() == 0 {
            return Err(SoError::InsufficientObservations {
                context: "es_acerbi_szekely_test sim_losses".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if sim.ncols() != t_len {
            return Err(SoError::DimensionMismatch {
                context: "es_acerbi_szekely_test sim_losses columns".to_owned(),
                expected: t_len,
                actual: sim.ncols(),
            });
        }
        validate_finite_mat("sim_losses", sim)?;
        let b_reps = sim.nrows();
        let mut z1_le = 0usize;
        let mut z1_valid = 0usize;
        let mut z2_le = 0usize;
        for b in 0..b_reps {
            let mut sb = NeumaierSum::new();
            let mut nb = 0usize;
            for t in 0..t_len {
                let lb = sim[(b, t)];
                if lb > var_forecasts[t] {
                    nb += 1;
                    sb.add(lb / es_forecasts[t]);
                }
            }
            let rt = sb.sum();
            let z2_b = 1.0 - rt / ((t_len as f64) * alpha_tail);
            if z2_b <= z2 {
                z2_le += 1;
            }
            if let Some(z1_obs) = z1
                && nb > 0
            {
                z1_valid += 1;
                let z1_b = 1.0 - rt / (nb as f64);
                if z1_b <= z1_obs {
                    z1_le += 1;
                }
            }
        }
        let pz1 = if z1.is_some() && z1_valid > 0 {
            Some(((1 + z1_le) as f64) / ((z1_valid + 1) as f64))
        } else {
            None
        };
        let pz2 = Some(((1 + z2_le) as f64) / ((b_reps + 1) as f64));
        (pz1, pz2)
    } else {
        (None, None)
    };

    Ok(EsAcerbiSzekelyResult {
        z1,
        p_value_z1,
        z2,
        p_value_z2,
        n_exceedances: n_exc,
        n_obs: t_len,
    })
}

// ============================================================================
// 5. Mixed-Frequency Monthly/Quarterly Dynamic Factor Model (Mariano–Murasawa + BM EM)
// ============================================================================

/// Configuration for [`DynamicFactorMq::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DfmMqConfig {
    /// Number of latent monthly factors $k \ge 1$.
    pub n_factors: usize,
    /// Factor VAR($p$) transition lag order $p \ge 1$ (default `1`).
    pub factor_order: usize,
    /// Number of monthly series $N_M$ (first `n_monthly` columns of `y`).
    pub n_monthly: usize,
    /// Number of quarterly flow series $N_Q$ (last `n_quarterly` columns of `y`).
    pub n_quarterly: usize,
    /// Maximum EM iterations (default `200`).
    pub max_iter: usize,
    /// Relative log-likelihood convergence tolerance (default `1e-5`).
    pub tol: f64,
}

impl DfmMqConfig {
    /// Create a fluent [`DfmMqConfigBuilder`].
    #[must_use]
    pub fn builder() -> DfmMqConfigBuilder {
        DfmMqConfigBuilder::default()
    }
}

/// Fluent builder for [`DfmMqConfig`].
#[derive(Debug, Clone, Default)]
pub struct DfmMqConfigBuilder {
    n_factors: Option<usize>,
    factor_order: Option<usize>,
    n_monthly: Option<usize>,
    n_quarterly: Option<usize>,
    max_iter: Option<usize>,
    tol: Option<f64>,
}

impl DfmMqConfigBuilder {
    /// Set number of latent factors $k \ge 1$.
    #[must_use]
    pub fn with_n_factors(mut self, k: usize) -> Self {
        self.n_factors = Some(k);
        self
    }

    /// Set factor VAR($p$) lag order.
    #[must_use]
    pub fn with_factor_order(mut self, p: usize) -> Self {
        self.factor_order = Some(p);
        self
    }

    /// Set counts of monthly and quarterly columns `(n_monthly, n_quarterly)`.
    #[must_use]
    pub fn with_frequencies(mut self, n_monthly: usize, n_quarterly: usize) -> Self {
        self.n_monthly = Some(n_monthly);
        self.n_quarterly = Some(n_quarterly);
        self
    }

    /// Set maximum EM iterations.
    #[must_use]
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = Some(max_iter);
        self
    }

    /// Set EM relative log-likelihood convergence tolerance.
    #[must_use]
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = Some(tol);
        self
    }
}

impl ConfigBuilder for DfmMqConfigBuilder {
    type Config = DfmMqConfig;

    fn build(self) -> SoResult<Self::Config> {
        let n_factors = self.n_factors.unwrap_or(1);
        let factor_order = self.factor_order.unwrap_or(1);
        let n_monthly = self.n_monthly.unwrap_or(0);
        let n_quarterly = self.n_quarterly.unwrap_or(0);
        let max_iter = self.max_iter.unwrap_or(200);
        let tol = self.tol.unwrap_or(1e-5);
        if n_factors == 0 || factor_order == 0 || max_iter == 0 {
            return Err(SoError::InvalidInput(
                "DfmMqConfig: n_factors, factor_order, and max_iter must be >= 1".to_owned(),
            ));
        }
        if n_monthly + n_quarterly == 0 {
            return Err(SoError::InvalidInput(
                "DfmMqConfig: n_monthly + n_quarterly must be >= 1".to_owned(),
            ));
        }
        validate_positive("DfmMqConfig::tol", tol)?;
        Ok(DfmMqConfig {
            n_factors,
            factor_order,
            n_monthly,
            n_quarterly,
            max_iter,
            tol,
        })
    }
}

/// Fitted mixed-frequency Monthly/Quarterly Dynamic Factor Model returned by [`DynamicFactorMq::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DfmMqFit {
    /// Monthly series loadings $\Lambda_M \in \mathbb{R}^{N_M \times k}$ (original scale).
    #[serde(with = "serde_mat")]
    pub loadings_monthly: Mat<f64>,
    /// Quarterly series loadings $\Lambda_Q \in \mathbb{R}^{N_Q \times k}$ (original scale, pre-Mariano–Murasawa).
    #[serde(with = "serde_mat")]
    pub loadings_quarterly: Mat<f64>,
    /// Factor VAR($p$) transition matrices $\Phi_1, \dots, \Phi_p \in \mathbb{R}^{k \times k}$.
    #[serde(with = "serde_vec_mat")]
    pub factor_ar: Vec<Mat<f64>>,
    /// Factor innovation covariance $Q \in \mathbb{R}^{k \times k}$.
    #[serde(with = "serde_mat")]
    pub factor_cov: Mat<f64>,
    /// Diagonal idiosyncratic observation variances $\psi_1, \dots, \psi_N$ (original scale).
    pub obs_noise_var: Vec<f64>,
    /// Per-series sample means removed prior to filtering.
    pub means: Vec<f64>,
    /// Smoothed monthly latent factors $\hat{f}_{t|T} \in \mathbb{R}^{T \times k}$.
    #[serde(with = "serde_mat")]
    pub smoothed_factors: Mat<f64>,
    /// Smoothed nowcasts / fitted values $\hat{y}_{t|T} \in \mathbb{R}^{T \times N}$ in original units
    /// (including imputed missing and ragged-edge observations!).
    #[serde(with = "serde_mat")]
    pub nowcasts: Mat<f64>,
    /// Original-scale exact Kalman log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Number of EM iterations executed.
    pub iterations: usize,
    /// Whether EM converged within `tol`.
    pub converged: bool,
    /// Underlying unscaled state-space representation.
    pub spec: StateSpaceSpec,
    /// Final Kalman filter pass result.
    pub filter: KalmanFilterResult,
}

impl DfmMqFit {
    /// Forecast all monthly and quarterly series `steps` months ahead in original observation units.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`KalmanFilterResult::forecast`].
    pub fn forecast(&self, steps: usize) -> SoResult<StateSpaceForecast> {
        let mut fc = self.filter.forecast(&self.spec, steps)?;
        for h in 0..fc.mean.nrows() {
            for (i, &mu) in self.means.iter().enumerate() {
                fc.mean[(h, i)] += mu;
            }
        }
        Ok(fc)
    }
}

/// Mixed-frequency Monthly/Quarterly Dynamic Factor Model (Mariano–Murasawa 2003 + Bańbura–Modugno 2014).
#[derive(Debug, Clone, Copy, Default)]
pub struct DynamicFactorMq;

impl DynamicFactorMq {
    fn build_aggregators(k: usize, p_bar: usize) -> (Mat<f64>, Mat<f64>) {
        let m = k * p_bar;
        let mut h_m = Mat::<f64>::zeros(k, m);
        for c in 0..k {
            h_m[(c, c)] = 1.0;
        }
        let weights = [1.0 / 3.0, 2.0 / 3.0, 1.0, 2.0 / 3.0, 1.0 / 3.0];
        let mut h_mm = Mat::<f64>::zeros(k, m);
        for (lag, &w) in weights.iter().enumerate() {
            for c in 0..k {
                h_mm[(c, lag * k + c)] = w;
            }
        }
        (h_m, h_mm)
    }

    fn assemble_spec(
        loadings: MatRef<'_, f64>,
        n_monthly: usize,
        factor_ar: &[Mat<f64>],
        factor_cov: MatRef<'_, f64>,
        obs_noise_var: &[f64],
        h_m: MatRef<'_, f64>,
        h_mm: MatRef<'_, f64>,
    ) -> SoResult<StateSpaceSpec> {
        let n_series = loadings.nrows();
        let k = loadings.ncols();
        let p = factor_ar.len();
        let p_bar = p.max(5);
        let m = k * p_bar;

        let mut z = Mat::<f64>::zeros(n_series, m);
        for i in 0..n_series {
            let h_i = if i < n_monthly { h_m } else { h_mm };
            for col in 0..m {
                let mut acc = 0.0_f64;
                for c in 0..k {
                    acc += loadings[(i, c)] * h_i[(c, col)];
                }
                z[(i, col)] = acc;
            }
        }

        let mut t_mat = Mat::<f64>::zeros(m, m);
        for (lag, phi) in factor_ar.iter().enumerate() {
            for r in 0..k {
                for c in 0..k {
                    t_mat[(r, lag * k + c)] = phi[(r, c)];
                }
            }
        }
        for lag in 1..p_bar {
            for c in 0..k {
                t_mat[(lag * k + c, (lag - 1) * k + c)] = 1.0;
            }
        }

        let mut r_mat = Mat::<f64>::zeros(m, k);
        for c in 0..k {
            r_mat[(c, c)] = 1.0;
        }

        let h_cov = Mat::from_fn(n_series, n_series, |i, j| {
            if i == j { obs_noise_var[i] } else { 0.0 }
        });

        Ok(StateSpaceSpec::time_invariant(
            z,
            t_mat,
            r_mat,
            factor_cov.to_owned_mat(),
            h_cov,
            StateInit::Diffuse { kappa: 1e4 },
        ))
    }

    /// Estimate a mixed-frequency Monthly/Quarterly Dynamic Factor Model via exact EM-Kalman
    /// smoothing with arbitrary ragged-edge `NaN` missingness.
    ///
    /// `y` must have shape $T \times (N_M + N_Q)$ where the first `n_monthly` columns are
    /// monthly indicators and the remaining `n_quarterly` columns are quarterly flow indicators
    /// (observed at quarter-end months, `NaN` elsewhere). Any all-`NaN` column is rejected upfront.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
    pub fn fit(y: MatRef<'_, f64>, config: &DfmMqConfig) -> SoResult<DfmMqFit> {
        let t_len = y.nrows();
        let n_series = y.ncols();
        let expected_cols = config.n_monthly + config.n_quarterly;
        if n_series != expected_cols || expected_cols == 0 {
            return Err(SoError::DimensionMismatch {
                context: "DynamicFactorMq::fit columns".to_owned(),
                expected: expected_cols,
                actual: n_series,
            });
        }
        if config.n_factors == 0 || config.factor_order == 0 || config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "DynamicFactorMq: n_factors, factor_order, and max_iter must be >= 1".to_owned(),
            ));
        }
        validate_positive("DfmMqConfig::tol", config.tol)?;
        let k = config.n_factors;
        let p = config.factor_order;
        let p_bar = p.max(5);
        if t_len < p_bar + 2 {
            return Err(SoError::InsufficientObservations {
                context: "DynamicFactorMq::fit time length".to_owned(),
                required: p_bar + 2,
                actual: t_len,
            });
        }
        if k > n_series {
            return Err(SoError::InvalidInput(format!(
                "DynamicFactorMq: n_factors ({k}) exceeds total series ({n_series})"
            )));
        }

        // Validate no infinities and reject any all-NaN column upfront (#142 #4!).
        let mut means = vec![0.0_f64; n_series];
        let mut col_scales = vec![1.0_f64; n_series];
        let mut col_valid_counts = vec![0usize; n_series];

        for i in 0..n_series {
            let mut sum = NeumaierSum::new();
            let mut cnt = 0usize;
            for t in 0..t_len {
                let v = y[(t, i)];
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "DynamicFactorMq::y".to_owned(),
                        index: i * t_len + t,
                    });
                }
                if !v.is_nan() {
                    sum.add(v);
                    cnt += 1;
                }
            }
            if cnt == 0 {
                return Err(SoError::InsufficientObservations {
                    context: format!("DynamicFactorMq column {i} is entirely NaN"),
                    required: 1,
                    actual: 0,
                });
            }
            col_valid_counts[i] = cnt;
            let mu = sum.sum() / (cnt as f64);
            means[i] = mu;

            let mut ss = NeumaierSum::new();
            for t in 0..t_len {
                let v = y[(t, i)];
                if !v.is_nan() {
                    let d = v - mu;
                    ss.add(d * d);
                }
            }
            let sd = (ss.sum() / (cnt as f64)).sqrt();
            col_scales[i] = if sd > 1e-8 { sd } else { 1.0 };
        }

        let y_std = Mat::from_fn(t_len, n_series, |t, i| {
            let v = y[(t, i)];
            if v.is_nan() {
                f64::NAN
            } else {
                (v - means[i]) / col_scales[i]
            }
        });

        // Zero-imputed PCA initialization on standardized observations.
        let y_imp = Mat::from_fn(t_len, n_series, |t, i| {
            let v = y_std[(t, i)];
            if v.is_nan() { 0.0 } else { v }
        });
        let svd = SvdSolver::factor_thin(y_imp.as_ref())?;
        let v_mat = svd.v();
        let mut loadings = Mat::from_fn(n_series, k, |i, c| {
            let scale = if i < config.n_monthly { 1.0 } else { 1.0 / 3.0 };
            if c < v_mat.ncols() {
                v_mat[(i, c)] * scale
            } else if i == c {
                scale
            } else {
                0.0
            }
        });

        let mut factor_ar: Vec<Mat<f64>> = (0..p)
            .map(|lag| {
                let diag = if lag == 0 { 0.5 } else { 0.0 };
                Mat::from_fn(k, k, |r, c| if r == c { diag } else { 0.0 })
            })
            .collect();
        let mut factor_cov = Mat::from_fn(k, k, |r, c| if r == c { 0.5 } else { 0.0 });
        let mut obs_noise_var = vec![0.5_f64; n_series];

        let (h_m, h_mm) = Self::build_aggregators(k, p_bar);
        let kp = k * p;

        let mut prev_ll = f64::NEG_INFINITY;
        let mut converged = false;
        let mut iters = 0usize;

        for iter in 0..config.max_iter {
            iters = iter + 1;
            let spec = Self::assemble_spec(
                loadings.as_ref(),
                config.n_monthly,
                &factor_ar,
                factor_cov.as_ref(),
                &obs_noise_var,
                h_m.as_ref(),
                h_mm.as_ref(),
            )?;
            let smooth = kalman_smoother(y_std.as_ref(), &spec)?;
            let ll = smooth.filter.log_likelihood;
            if iter > 0 && (ll - prev_ll).abs() / prev_ll.abs().max(1.0) < config.tol {
                converged = true;
                break;
            }
            prev_ll = ll;

            // Precompute monthly and quarterly projected moments g_t = H a_{t|T}, Sigma_t = H V_{t|T} H^T.
            let mut g_m_all = Vec::with_capacity(t_len);
            let mut sig_m_all = Vec::with_capacity(t_len);
            let mut g_q_all = Vec::with_capacity(t_len);
            let mut sig_q_all = Vec::with_capacity(t_len);
            for t in 0..t_len {
                let a_t = &smooth.smoothed_states[t];
                let v_t = smooth.smoothed_covs[t].as_ref();

                let gm = a_t[..k].to_vec();
                let sm = v_t
                    .submatrix(0, 0, k, k)
                    .map_err(so_linalg::map_error)?
                    .to_owned_mat();
                g_m_all.push(gm);
                sig_m_all.push(sm);

                if config.n_quarterly > 0 {
                    let gq = mat_vec_mul(h_mm.as_ref(), a_t)?;
                    let hv = mat_mul(h_mm.as_ref(), v_t)?;
                    let mut sq = mat_mul_t(hv.as_ref(), h_mm.as_ref())?;
                    symmetrize(&mut sq)?;
                    g_q_all.push(gq);
                    sig_q_all.push(sq);
                }
            }

            // M-step 1: Decoupled per-series loading & idiosyncratic variance update.
            for i in 0..n_series {
                let is_monthly = i < config.n_monthly;
                let mut s_gg = Mat::<f64>::zeros(k, k);
                let mut s_yg = vec![0.0_f64; k];
                let mut n_i = 0usize;
                for t in 0..t_len {
                    let yi = y_std[(t, i)];
                    if yi.is_nan() {
                        continue;
                    }
                    n_i += 1;
                    let g_ti = if is_monthly { &g_m_all[t] } else { &g_q_all[t] };
                    let sig_ti = if is_monthly {
                        sig_m_all[t].as_ref()
                    } else {
                        sig_q_all[t].as_ref()
                    };
                    axpy(yi, g_ti, &mut s_yg)?;
                    syr_into(1.0, s_gg.as_mut(), 1.0, g_ti)?;
                    mat_axpy_in_place(1.0, sig_ti, s_gg.as_mut())?;
                }
                let s_gg_inv = invert_symmetric_safe(s_gg.as_ref())?;
                let lam_i = mat_vec_mul(s_gg_inv.as_ref(), &s_yg)?;
                for c in 0..k {
                    loadings[(i, c)] = lam_i[c];
                }

                let mut rss_i = NeumaierSum::new();
                for t in 0..t_len {
                    let yi = y_std[(t, i)];
                    if yi.is_nan() {
                        continue;
                    }
                    let g_ti = if is_monthly { &g_m_all[t] } else { &g_q_all[t] };
                    let sig_ti = if is_monthly {
                        sig_m_all[t].as_ref()
                    } else {
                        sig_q_all[t].as_ref()
                    };
                    let err = yi - dot(&lam_i, g_ti)?;
                    let v_term = safe_quad_form(&lam_i, sig_ti)?;
                    rss_i.add(err * err + v_term);
                }
                obs_noise_var[i] = (rss_i.sum() / (n_i as f64)).max(1e-5);
            }

            // M-step 2: Factor VAR(p) transition [Phi_1, ..., Phi_p] and covariance Q.
            let mut s10 = Mat::<f64>::zeros(k, kp);
            let mut s00 = Mat::<f64>::zeros(kp, kp);
            let mut s11 = Mat::<f64>::zeros(k, k);
            let t_pairs = (t_len - 1) as f64;

            for t in 1..t_len {
                let a_cur_k = &smooth.smoothed_states[t][..k];
                let a_prev_kp = &smooth.smoothed_states[t - 1][..kp];
                let v_cur_kk = smooth.smoothed_covs[t]
                    .as_ref()
                    .submatrix(0, 0, k, k)
                    .map_err(so_linalg::map_error)?;
                let v_prev_kp = smooth.smoothed_covs[t - 1]
                    .as_ref()
                    .submatrix(0, 0, kp, kp)
                    .map_err(so_linalg::map_error)?;
                let v_lag_k_kp = smooth.lag_one_covs[t - 1]
                    .as_ref()
                    .submatrix(0, 0, k, kp)
                    .map_err(so_linalg::map_error)?;

                syr_into(1.0, s11.as_mut(), 1.0, a_cur_k)?;
                mat_axpy_in_place(1.0, v_cur_kk, s11.as_mut())?;
                ger_into(1.0, a_cur_k, a_prev_kp, s10.as_mut())?;
                mat_axpy_in_place(1.0, v_lag_k_kp, s10.as_mut())?;
                syr_into(1.0, s00.as_mut(), 1.0, a_prev_kp)?;
                mat_axpy_in_place(1.0, v_prev_kp, s00.as_mut())?;
            }

            let s00_inv = invert_symmetric_safe(s00.as_ref())?;
            let phi_all = mat_mul(s10.as_ref(), s00_inv.as_ref())?;
            for (lag, phi_mat) in factor_ar.iter_mut().enumerate() {
                for r in 0..k {
                    for c in 0..k {
                        phi_mat[(r, c)] = phi_all[(r, lag * k + c)];
                    }
                }
            }

            let phi_s01 = mat_mul_t(phi_all.as_ref(), s10.as_ref())?;
            let mut q_new = mat_sub(s11.as_ref(), phi_s01.as_ref())?;
            mat_scal_in_place(1.0 / t_pairs, q_new.as_mut())?;
            symmetrize(&mut q_new)?;
            if CholeskySolver::factor(q_new.as_ref()).is_err() {
                let eig = SymEigSolver::factor(q_new.as_ref())?;
                q_new = eig.nearest_psd(1e-5)?;
            }
            factor_cov = q_new;
        }

        let mut spec = Self::assemble_spec(
            loadings.as_ref(),
            config.n_monthly,
            &factor_ar,
            factor_cov.as_ref(),
            &obs_noise_var,
            h_m.as_ref(),
            h_mm.as_ref(),
        )?;
        let smooth = kalman_smoother(y_std.as_ref(), &spec)?;
        let smoothed_factors = Mat::from_fn(t_len, k, |t, c| smooth.smoothed_states[t][c]);

        // Unscale back to original units.
        for (i, &si) in col_scales.iter().enumerate() {
            for c in 0..k {
                loadings[(i, c)] *= si;
            }
            obs_noise_var[i] *= si * si;
        }
        if let TimeMatrix::Constant { ref mut mat } = spec.z {
            for (i, &si) in col_scales.iter().enumerate() {
                for c in 0..mat.ncols() {
                    mat[(i, c)] *= si;
                }
            }
        }
        if let TimeMatrix::Constant { ref mut mat } = spec.h {
            for (i, &si) in col_scales.iter().enumerate() {
                mat[(i, i)] *= si * si;
            }
        }

        // Compute original-scale nowcasts: means[i] + (Z_unscaled * a_{t|T})[i].
        let z_unscaled = spec.z.at(0);
        let mut nowcasts = Mat::<f64>::zeros(t_len, n_series);
        for t in 0..t_len {
            let za = mat_vec_mul(z_unscaled, &smooth.smoothed_states[t])?;
            for i in 0..n_series {
                nowcasts[(t, i)] = means[i] + za[i];
            }
        }

        let log_jac: f64 = col_valid_counts
            .iter()
            .zip(col_scales.iter())
            .map(|(&cnt, &si)| (cnt as f64) * si.ln())
            .sum();
        let ll = smooth.filter.log_likelihood - log_jac;
        let mut filter = smooth.filter;
        filter.log_likelihood = ll;
        for inn in &mut filter.innovations {
            for (i, &si) in col_scales.iter().enumerate() {
                if !inn[i].is_nan() {
                    inn[i] *= si;
                }
            }
        }
        for cov in &mut filter.innovation_covs {
            for i in 0..n_series {
                for j in 0..n_series {
                    cov[(i, j)] *= col_scales[i] * col_scales[j];
                }
            }
        }

        let loadings_monthly = Mat::from_fn(config.n_monthly, k, |i, c| loadings[(i, c)]);
        let loadings_quarterly = Mat::from_fn(config.n_quarterly, k, |j, c| {
            loadings[(config.n_monthly + j, c)]
        });

        let n_params = n_series * k + n_series + k * k * p + k * (k + 1) / 2;
        let (aic, _, bic) = info_criteria(ll, n_params, filter.n_obs_valid);

        Ok(DfmMqFit {
            loadings_monthly,
            loadings_quarterly,
            factor_ar,
            factor_cov,
            obs_noise_var,
            means,
            smoothed_factors,
            nowcasts,
            log_likelihood: ll,
            aic,
            bic,
            iterations: iters,
            converged,
            spec,
            filter,
        })
    }
}
