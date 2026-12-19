//! Quantile Regression powered by Portnoy–Koenker bounded-dual Mehrotra IPM
//! (`so_optim::solve_quantile_lp`), featuring Powell (1991) kernel sandwich standard errors
//! with Hall–Sheather bandwidth, deterministic Rayon-parallel pairs bootstrap SEs, and
//! Koenker–Machado (1999) pseudo-$R^2$.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SoRng, SummaryTable};
use so_linalg::{
    Mat, MatRef, gram_xtwx, gram_xtx, mat_mul, mat_mul_t, mat_vec_mul, validate_finite_mat,
};
use so_optim::{IpmConfig, solve_quantile_lp};
use so_special::norm_ppf;

use crate::utils::{
    CoefTableInput, build_summary_table, invert_symmetric_matrix, norm_pdf, normal_inference,
    quantile_type7, resolve_col_names, serde_mat, std_errors_from_vcov, symmetrize, validate_xy,
};

/// Standard-error estimation method for [`QuantRegModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum QuantRegSeMethod {
    /// Powell (1991) kernel sandwich covariance with Hall–Sheather (1988) bandwidth
    /// (default in `statsmodels.QuantReg` and R `quantreg::summary.rq(..., se = "ker")`).
    #[default]
    PowellKernel,
    /// Deterministic Rayon-parallel pairs bootstrap covariance.
    Bootstrap {
        /// Number of bootstrap replications ($B \ge 2$).
        n_boot: usize,
        /// Deterministic 64-bit RNG seed.
        seed: u64,
    },
}

/// Configuration for [`QuantRegModel::fit`] and [`QuantRegModel::fit_multi`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantRegConfig {
    /// Covariance / standard-error method (default [`QuantRegSeMethod::PowellKernel`]).
    pub se_method: QuantRegSeMethod,
    /// Underlying Mehrotra interior-point LP configuration.
    pub ipm: IpmConfig,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for QuantRegConfig {
    fn default() -> Self {
        Self {
            se_method: QuantRegSeMethod::PowellKernel,
            ipm: IpmConfig::default(),
            alpha: 0.05,
        }
    }
}

/// Fitted Quantile Regression result at quantile $\tau \in (0, 1)$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantRegFit {
    /// Target quantile level $\tau \in (0, 1)$.
    pub tau: f64,
    /// Estimated quantile regression coefficients $\hat{\beta}(\tau)$.
    pub coefficients: Vec<f64>,
    /// Estimated asymptotic covariance matrix.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Parameter standard errors.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals at `(1 - alpha)`.
    pub conf_int: Vec<ConfInt>,
    /// Fitted quantile predictions $X \hat{\beta}(\tau)$.
    pub fitted: Vec<f64>,
    /// Residuals $y - X \hat{\beta}(\tau)$.
    pub residuals: Vec<f64>,
    /// Check-loss objective $\sum_{i=1}^n \rho_\tau(y_i - x_i^\top \hat{\beta}(\tau))$.
    pub check_loss: f64,
    /// Koenker–Machado (1999) pseudo-$R^2 = 1 - \hat{V}(\tau) / \tilde{V}(\tau)$.
    pub pseudo_r2: f64,
    /// Interior-point solver iterations.
    pub iterations: usize,
    /// Whether the underlying LP converged cleanly.
    pub converged: bool,
    /// Number of observations.
    pub n_obs: usize,
    /// Predictor column names.
    pub col_names: Vec<String>,
}

impl QuantRegFit {
    /// Predict conditional $\tau$-quantile $X_{\text{new}} \hat{\beta}(\tau)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_new.ncols() != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "QuantRegFit::predict columns".to_owned(),
                expected: self.coefficients.len(),
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        mat_vec_mul(x_new, &self.coefficients)
    }

    /// Format quantile regression results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Quantile (tau)".to_owned(), format!("{:.4}", self.tau)),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Check Loss".to_owned(), format!("{:.4}", self.check_loss)),
            (
                "Pseudo R-squared".to_owned(),
                format!("{:.4}", self.pseudo_r2),
            ),
            ("IPM Iterations".to_owned(), format!("{}", self.iterations)),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table("Quantile Regression Results", metadata, &coefs, Vec::new())
    }
}

/// Powell (1991) Epanechnikov kernel sandwich covariance with Hall–Sheather (1988) bandwidth.
fn powell_kernel_vcov(x: MatRef<'_, f64>, resid: &[f64], tau: f64) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;

    // Hall-Sheather (1988) plug-in quantile bandwidth.
    let z_alpha = norm_ppf(0.975);
    let z_tau = norm_ppf(tau);
    let phi_tau = norm_pdf(z_tau).max(1e-12);
    let h_hs = nf.powf(-1.0 / 3.0)
        * z_alpha.powf(2.0 / 3.0)
        * (1.5 * phi_tau * phi_tau / (2.0 * z_tau * z_tau + 1.0)).cbrt();

    // Robust residual scale min(std, IQR / 1.3489795) matching statsmodels & quantreg.
    let mean_r = resid.iter().sum::<f64>() / nf;
    let std_r =
        (resid.iter().map(|&r| (r - mean_r).powi(2)).sum::<f64>() / (nf - 1.0).max(1.0)).sqrt();
    let q75 = quantile_type7(resid, 0.75)?;
    let q25 = quantile_type7(resid, 0.25)?;
    let iqr_scale = (q75 - q25) / 1.348_979_500_392_163_4;
    let scale = if iqr_scale > 1e-12 {
        std_r.min(iqr_scale)
    } else {
        std_r
    };

    if scale <= 1e-15 {
        return Ok(Mat::<f64>::zeros(p, p));
    }

    let p_hi = (tau + h_hs).min(0.9999);
    let p_lo = (tau - h_hs).max(0.0001);
    let mut bw = scale * (norm_ppf(p_hi) - norm_ppf(p_lo));
    if !bw.is_finite() || bw <= 1e-8 * scale {
        bw = 1.06 * scale * nf.powf(-0.2);
    }

    // Epanechnikov kernel density weights at residual 0 (fallback to Gaussian if too few active).
    let mut k_weights: Vec<f64> = resid
        .iter()
        .map(|&r| {
            let u = r / bw;
            if u.abs() < 1.0 {
                0.75 * (1.0 - u * u) / bw
            } else {
                0.0
            }
        })
        .collect();

    let n_pos = k_weights.iter().filter(|&&w| w > 0.0).count();
    if n_pos < p + 1 {
        let g_bw = bw.max(1.06 * scale * nf.powf(-0.2));
        for (w, &r) in k_weights.iter_mut().zip(resid.iter()) {
            *w = norm_pdf(r / g_bw) / g_bw;
        }
    }

    // Powell sandwich: V = (1/n) * H^{-1} J H^{-1}, H = (1/n) X^T W X, J = tau*(1-tau)/n * X^T X.
    let xwx = gram_xtwx(x, &k_weights)?;
    let h_mat = Mat::from_fn(p, p, |i, j| xwx[(i, j)] / nf);
    let h_inv = invert_symmetric_matrix(h_mat.as_ref())?;

    let xtx = gram_xtx(x)?;
    let meat_scale = tau * (1.0 - tau) / (nf * nf);
    let j_scaled = Mat::from_fn(p, p, |i, j| meat_scale * xtx[(i, j)]);

    let tmp = mat_mul(h_inv.as_ref(), j_scaled.as_ref())?;
    let mut vcov = mat_mul_t(tmp.as_ref(), h_inv.as_ref())?;
    symmetrize(&mut vcov);
    Ok(vcov)
}

/// Deterministic Rayon-parallel pairs bootstrap covariance for quantile regression.
fn bootstrap_qr_vcov(
    x: MatRef<'_, f64>,
    y: &[f64],
    tau: f64,
    ipm: &IpmConfig,
    n_boot: usize,
    seed: u64,
) -> SoResult<Mat<f64>> {
    if n_boot < 2 {
        return Err(SoError::InvalidInput(format!(
            "QuantReg bootstrap requires n_boot >= 2, got {n_boot}"
        )));
    }
    let n = x.nrows();
    let p = x.ncols();
    let streams = SoRng::seed(seed).split_streams(n_boot);

    let draws: Vec<Vec<f64>> = streams
        .into_par_iter()
        .filter_map(|mut rng| {
            let idxs = rng.sample_indices_with_replacement(n, n).ok()?;
            let xb = Mat::from_fn(n, p, |r, j| x[(idxs[r], j)]);
            let yb: Vec<f64> = idxs.iter().map(|&i| y[i]).collect();
            let res = solve_quantile_lp(xb.as_ref(), &yb, tau, ipm).ok()?;
            Some(res.coef)
        })
        .collect();

    let m = draws.len();
    if m < 2 {
        return Err(SoError::ConvergenceFailure {
            algorithm: "QuantReg pairs bootstrap".to_owned(),
            iterations: n_boot,
            detail: format!("only {m} of {n_boot} bootstrap LP solves succeeded"),
        });
    }

    let mut mean = vec![0.0_f64; p];
    for b in &draws {
        for (slot, &v) in mean.iter_mut().zip(b.iter()) {
            *slot += v;
        }
    }
    let inv_m = 1.0 / (m as f64);
    for slot in &mut mean {
        *slot *= inv_m;
    }

    let inv_mm1 = 1.0 / ((m - 1) as f64);
    let mut vcov = Mat::<f64>::zeros(p, p);
    for b in &draws {
        for j in 0..p {
            let dj = b[j] - mean[j];
            for i in j..p {
                let val = (b[i] - mean[i]) * dj * inv_mm1;
                vcov[(i, j)] += val;
                if i != j {
                    vcov[(j, i)] += val;
                }
            }
        }
    }
    symmetrize(&mut vcov);
    Ok(vcov)
}

/// Quantile Regression estimator backed by Portnoy–Koenker Mehrotra IPM (`solve_quantile_lp`).
#[derive(Debug, Clone, Copy, Default)]
pub struct QuantRegModel;

impl QuantRegModel {
    /// Fit Quantile Regression at a single quantile `tau` $\in (0, 1)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs, `tau`, or configuration are invalid.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        tau: f64,
        config: &QuantRegConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<QuantRegFit> {
        let (n, p) = validate_xy("QuantRegModel::fit", x, y)?;
        if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "QuantRegModel::fit requires tau in (0, 1), got {tau}"
            )));
        }
        let names = resolve_col_names(p, col_names)?;
        let lp = solve_quantile_lp(x, y, tau, &config.ipm)?;

        let fitted = mat_vec_mul(x, &lp.coef)?;
        let residuals: Vec<f64> = y
            .iter()
            .zip(fitted.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();

        // Koenker-Machado (1999) null check loss at empirical tau-quantile of y.
        let q_y = quantile_type7(y, tau)?;
        let null_loss: f64 = y
            .iter()
            .map(|&yi| {
                let r = yi - q_y;
                if r >= 0.0 { tau * r } else { (tau - 1.0) * r }
            })
            .sum();
        let pseudo_r2 = if null_loss > 0.0 {
            (1.0 - lp.check_loss / null_loss).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let vcov = match config.se_method {
            QuantRegSeMethod::PowellKernel => powell_kernel_vcov(x, &residuals, tau)?,
            QuantRegSeMethod::Bootstrap { n_boot, seed } => {
                bootstrap_qr_vcov(x, y, tau, &config.ipm, n_boot, seed)?
            }
        };
        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, conf_int) = normal_inference(&lp.coef, &std_errors, config.alpha)?;

        Ok(QuantRegFit {
            tau,
            coefficients: lp.coef,
            vcov,
            std_errors,
            z_values,
            p_values,
            conf_int,
            fitted,
            residuals,
            check_loss: lp.check_loss,
            pseudo_r2,
            iterations: lp.iterations,
            converged: lp.converged,
            n_obs: n,
            col_names: names,
        })
    }

    /// Fit Quantile Regression across multiple quantiles `taus` (e.g., `&[0.1, 0.25, 0.5, 0.75, 0.9]`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `taus` is empty or any quantile fit fails.
    pub fn fit_multi(
        x: MatRef<'_, f64>,
        y: &[f64],
        taus: &[f64],
        config: &QuantRegConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<Vec<QuantRegFit>> {
        if taus.is_empty() {
            return Err(SoError::InvalidInput(
                "QuantRegModel::fit_multi requires at least one quantile in `taus`".to_owned(),
            ));
        }
        let mut results = Vec::with_capacity(taus.len());
        for &tau in taus {
            results.push(Self::fit(x, y, tau, config, col_names)?);
        }
        Ok(results)
    }
}
