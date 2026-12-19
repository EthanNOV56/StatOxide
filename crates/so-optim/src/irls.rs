//! Generic QR-based step-halving Iteratively Reweighted Least Squares (IRLS) engine
//! for Generalized Linear Models (GLM) and quasi-likelihood estimators.
//!
//! Solves each weighted least-squares subproblem via [`so_linalg::ColPivQrSolver`] on the
//! scaled design $\sqrt{W} X$ (never forming the normal equations $X^\top W X$), preserving
//! condition number $\kappa_2(\sqrt{W} X)$ and returning exact $(X^\top W X + \Lambda)^+$.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice, validate_non_negative};
use so_linalg::{ColPivQrSolver, Mat, MatRef, col_ref_from_slice, col_to_vec, validate_finite_mat};

use crate::traits::{OptimStatus, inf_norm, serde_opt_mat};

/// Model interface for generic IRLS estimation (e.g., Binomial, Poisson, Gamma,
/// Inverse-Gaussian, and Negative-Binomial GLMs).
pub trait IrlsModel {
    /// Given the current linear predictor $\eta = X \beta + \text{offset}$, return
    /// `(working_weights, working_response)` where $w_i \ge 0$ and
    /// $z_i = \eta_i + (y_i - \mu_i) \frac{d\eta_i}{d\mu_i}$.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if $\eta$ is invalid or numerical overflow occurs.
    fn working_weights_and_response(&self, eta: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)>;

    /// Evaluate the total model deviance $D(\eta) = 2 (\ell_{\text{sat}} - \ell(\eta))$.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if $\eta$ lies outside the valid link/variance domain.
    fn deviance(&self, eta: &[f64]) -> SoResult<f64>;

    /// Fast domain predicate returning `true` when $\eta$ lies strictly inside the valid
    /// domain of the link and variance functions (e.g., $\mu(\eta) > 0$ for Gamma/Inverse-Gaussian).
    fn is_valid_eta(&self, eta: &[f64]) -> bool;
}

/// Configuration for [`solve_irls`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrlsConfig {
    /// Maximum number of IRLS iterations (default `100`).
    pub max_iter: usize,
    /// Simultaneous relative deviance and relative coefficient-step convergence tolerance (default `1e-10`).
    pub tol: f64,
    /// Maximum number of step-halvings per iteration when deviance increases or $\eta$ exits domain (default `25`).
    pub max_step_halving: usize,
    /// Optional $L_2$ ridge penalty $\lambda \ge 0$ adding $\lambda \sum_j \beta_j^2$ to deviance
    /// (equivalently $\frac{\lambda}{2} \|\beta\|_2^2$ to negative log-likelihood; default `0.0`).
    pub ridge: f64,
    /// Whether the first parameter $\beta_0$ is included in the ridge penalty (default `true`;
    /// set `false` when column `0` is an unpenalized intercept).
    pub penalize_first: bool,
}

impl Default for IrlsConfig {
    fn default() -> Self {
        Self {
            max_iter: 100,
            tol: 1e-10,
            max_step_halving: 25,
            ridge: 0.0,
            penalize_first: true,
        }
    }
}

impl IrlsConfig {
    /// Validate IRLS configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn validate(&self) -> SoResult<()> {
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "IrlsConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_non_negative("IrlsConfig::tol", self.tol)?;
        validate_non_negative("IrlsConfig::ridge", self.ridge)?;
        Ok(())
    }
}

/// Solution returned by [`solve_irls`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IrlsResult {
    /// Estimated regression coefficients $\hat{\beta}$.
    pub beta: Vec<f64>,
    /// Converged linear predictor $\hat{\eta} = X \hat{\beta} + \text{offset}$.
    pub eta: Vec<f64>,
    /// Final combined weights (prior weights $\times$ IRLS working weights).
    pub working_weights: Vec<f64>,
    /// Final model deviance $D(\hat{\eta})$ (unpenalized model deviance).
    pub deviance: f64,
    /// Number of IRLS iterations executed.
    pub iterations: usize,
    /// Numerical rank of the final weighted design matrix $\sqrt{W} X$.
    pub rank: usize,
    /// `true` if convergence tolerance was met.
    pub converged: bool,
    /// Detailed termination status.
    pub status: OptimStatus,
    /// Pivoted generalized inverse $(X^\top W X + \Lambda)^+$ computed directly from
    /// $R_{11}^{-1} R_{11}^{-\top}$ without forming $X^\top W X$.
    #[serde(default, with = "serde_opt_mat")]
    pub xtwx_pinv: Option<Mat<f64>>,
}

fn compute_eta(
    x: MatRef<'_, f64>,
    beta: &[f64],
    offset: Option<&[f64]>,
    out: &mut [f64],
) -> SoResult<()> {
    so_linalg::mat_vec_mul_into(x, beta, out)?;
    if let Some(off) = offset {
        for (e, &o) in out.iter_mut().zip(off.iter()) {
            *e += o;
        }
    }
    Ok(())
}

fn ridge_deviance_penalty(beta: &[f64], config: &IrlsConfig) -> f64 {
    if config.ridge == 0.0 {
        return 0.0;
    }
    let start = usize::from(!config.penalize_first);
    let sq: f64 = beta.iter().skip(start).map(|&b| b * b).sum();
    config.ridge * sq
}

fn fill_weighted_qr_system(
    x: MatRef<'_, f64>,
    weights: &[f64],
    z: &[f64],
    offset: Option<&[f64]>,
    config: &IrlsConfig,
    wx: &mut Mat<f64>,
    wz: &mut [f64],
) {
    let n = x.nrows();
    let p = x.ncols();
    for i in 0..n {
        let sw = weights[i].sqrt();
        let off = offset.map_or(0.0, |o| o[i]);
        wz[i] = sw * (z[i] - off);
        for j in 0..p {
            wx[(i, j)] = sw * x[(i, j)];
        }
    }
    if config.ridge > 0.0 {
        let sr = config.ridge.sqrt();
        let start = usize::from(!config.penalize_first);
        for i in 0..p {
            wz[n + i] = 0.0;
            for j in 0..p {
                wx[(n + i, j)] = if i == j && i >= start { sr } else { 0.0 };
            }
        }
    }
}

/// Solve an Iteratively Reweighted Least Squares (IRLS) model via column-pivoted QR on
/// $\sqrt{W} X$ with automatic step-halving, optional offset, prior weights, and $L_2$ ridge penalty.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] on invalid inputs/weights/config, or propagates errors
/// from [`IrlsModel`] or [`ColPivQrSolver`].
pub fn solve_irls<M: IrlsModel + ?Sized>(
    model: &M,
    x: MatRef<'_, f64>,
    beta_init: &[f64],
    offset: Option<&[f64]>,
    prior_weights: Option<&[f64]>,
    config: &IrlsConfig,
) -> SoResult<IrlsResult> {
    config.validate()?;
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "solve_irls: design matrix must be non-empty, got {n}x{p}"
        )));
    }
    validate_finite_mat("x", x)?;
    if beta_init.len() != p {
        return Err(SoError::DimensionMismatch {
            context: "solve_irls beta_init".to_owned(),
            expected: p,
            actual: beta_init.len(),
        });
    }
    validate_finite_slice("beta_init", beta_init)?;

    if let Some(off) = offset {
        if off.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "solve_irls offset".to_owned(),
                expected: n,
                actual: off.len(),
            });
        }
        validate_finite_slice("offset", off)?;
    }
    if let Some(pw) = prior_weights {
        if pw.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "solve_irls prior_weights".to_owned(),
                expected: n,
                actual: pw.len(),
            });
        }
        validate_finite_slice("prior_weights", pw)?;
        for (idx, &w) in pw.iter().enumerate() {
            if w < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "solve_irls: prior weight at index {idx} is negative ({w})"
                )));
            }
        }
    }

    let mut beta = beta_init.to_vec();
    let mut eta = vec![0.0_f64; n];
    compute_eta(x, &beta, offset, &mut eta)?;
    if !model.is_valid_eta(&eta) {
        return Err(SoError::InvalidInput(
            "solve_irls: initial beta produces invalid linear predictor eta".to_owned(),
        ));
    }

    let mut dev = model.deviance(&eta)?;
    if !dev.is_finite() {
        return Err(SoError::NumericalInstability(
            "solve_irls: initial deviance is non-finite".to_owned(),
        ));
    }
    let mut dev_pen = dev + ridge_deviance_penalty(&beta, config);

    let aug_rows = if config.ridge > 0.0 { n + p } else { n };
    let mut wx = Mat::<f64>::zeros(aug_rows, p);
    let mut wz = vec![0.0_f64; aug_rows];
    let mut combined_w = vec![0.0_f64; n];
    let mut delta = vec![0.0_f64; p];
    let mut beta_try = vec![0.0_f64; p];
    let mut eta_try = vec![0.0_f64; n];
    let mut actual_step = vec![0.0_f64; p];

    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;
    let mut last_rank = 0usize;

    for iter in 0..config.max_iter {
        iterations = iter + 1;

        let (work_w, z) = model.working_weights_and_response(&eta)?;
        if work_w.len() != n || z.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "IrlsModel::working_weights_and_response".to_owned(),
                expected: n,
                actual: if work_w.len() != n {
                    work_w.len()
                } else {
                    z.len()
                },
            });
        }
        validate_finite_slice("working_weights", &work_w)?;
        validate_finite_slice("working_response", &z)?;

        for (i, (&ww, slot)) in work_w.iter().zip(combined_w.iter_mut()).enumerate() {
            if ww < 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "solve_irls: negative working weight {ww} at index {i}"
                )));
            }
            let pw = prior_weights.map_or(1.0, |v| v[i]);
            *slot = ww * pw;
        }

        fill_weighted_qr_system(x, &combined_w, &z, offset, config, &mut wx, &mut wz);
        let qr = ColPivQrSolver::factor(wx.as_ref(), None)?;
        last_rank = qr.rank();
        let beta_cand = col_to_vec(qr.solve_ls(col_ref_from_slice(&wz))?.as_ref());

        for ((d, &bc), &bo) in delta.iter_mut().zip(beta_cand.iter()).zip(beta.iter()) {
            *d = bc - bo;
        }

        // Step-halving safeguard when penalized deviance increases or eta leaves valid domain
        let mut step = 1.0_f64;
        let mut accepted: Option<(f64, f64)> = None;
        let wiggle = 1e-12 * dev_pen.abs().max(1.0);

        for _ in 0..=config.max_step_halving {
            for ((bt, &bo), &di) in beta_try.iter_mut().zip(beta.iter()).zip(delta.iter()) {
                *bt = bo + step * di;
            }
            compute_eta(x, &beta_try, offset, &mut eta_try)?;
            if model.is_valid_eta(&eta_try)
                && let Ok(d_try) = model.deviance(&eta_try)
                && d_try.is_finite()
            {
                let d_pen_try = d_try + ridge_deviance_penalty(&beta_try, config);
                if d_pen_try <= dev_pen + wiggle {
                    accepted = Some((d_try, d_pen_try));
                    break;
                }
            }
            step *= 0.5;
        }

        let Some((dev_new, dev_pen_new)) = accepted else {
            let rel_delta = inf_norm(&delta) / (inf_norm(&beta) + 1.0);
            status = if rel_delta <= config.tol {
                OptimStatus::Converged
            } else {
                OptimStatus::LineSearchFailed
            };
            break;
        };

        for ((as_i, &bt), &bo) in actual_step.iter_mut().zip(beta_try.iter()).zip(beta.iter()) {
            *as_i = bt - bo;
        }
        let rel_dev = (dev_pen - dev_pen_new).abs() / (dev_pen_new.abs() + 0.1);
        let rel_step = inf_norm(&actual_step) / (inf_norm(&beta_try) + 1.0);

        beta.copy_from_slice(&beta_try);
        eta.copy_from_slice(&eta_try);
        dev = dev_new;
        dev_pen = dev_pen_new;

        if rel_dev <= config.tol && rel_step <= config.tol {
            status = OptimStatus::Converged;
            break;
        }
    }

    // Recompute exact working weights and (X^T W X + Lambda)^+ at the terminal eta
    let mut xtwx_pinv = None;
    if let Ok((work_w, z)) = model.working_weights_and_response(&eta)
        && work_w.len() == n
        && z.len() == n
        && work_w.iter().all(|&w| w.is_finite() && w >= 0.0)
        && z.iter().all(|v| v.is_finite())
    {
        for (i, (&ww, slot)) in work_w.iter().zip(combined_w.iter_mut()).enumerate() {
            let pw = prior_weights.map_or(1.0, |v| v[i]);
            *slot = ww * pw;
        }
        fill_weighted_qr_system(x, &combined_w, &z, offset, config, &mut wx, &mut wz);
        if let Ok(qr) = ColPivQrSolver::factor(wx.as_ref(), None) {
            last_rank = qr.rank();
            xtwx_pinv = qr.xtx_pinv().ok();
        }
    }

    Ok(IrlsResult {
        beta,
        eta,
        working_weights: combined_w,
        deviance: dev,
        iterations,
        rank: last_rank,
        converged: status == OptimStatus::Converged,
        status,
        xtwx_pinv,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use so_linalg::mat_from_row_major;

    struct LogisticIrls {
        y: Vec<f64>,
    }

    impl IrlsModel for LogisticIrls {
        fn working_weights_and_response(&self, eta: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)> {
            let mut w = Vec::with_capacity(eta.len());
            let mut z = Vec::with_capacity(eta.len());
            for (&e, &yi) in eta.iter().zip(self.y.iter()) {
                let mu = (1.0 / (1.0 + (-e).exp())).clamp(1e-15, 1.0 - 1e-15);
                let wi = (mu * (1.0 - mu)).max(1e-15);
                w.push(wi);
                z.push(e + (yi - mu) / wi);
            }
            Ok((w, z))
        }

        fn deviance(&self, eta: &[f64]) -> SoResult<f64> {
            let mut dev = 0.0;
            for (&e, &yi) in eta.iter().zip(self.y.iter()) {
                let mu = (1.0 / (1.0 + (-e).exp())).clamp(1e-15, 1.0 - 1e-15);
                if yi > 0.0 {
                    dev += 2.0 * yi * (yi / mu).ln();
                }
                if yi < 1.0 {
                    dev += 2.0 * (1.0 - yi) * ((1.0 - yi) / (1.0 - mu)).ln();
                }
            }
            Ok(dev)
        }

        fn is_valid_eta(&self, eta: &[f64]) -> bool {
            eta.iter().all(|&e| e.is_finite() && e.abs() < 50.0)
        }
    }

    struct PoissonIrls {
        y: Vec<f64>,
    }

    impl IrlsModel for PoissonIrls {
        fn working_weights_and_response(&self, eta: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)> {
            let mut w = Vec::with_capacity(eta.len());
            let mut z = Vec::with_capacity(eta.len());
            for (&e, &yi) in eta.iter().zip(self.y.iter()) {
                let mu = e.exp();
                w.push(mu);
                z.push(e + (yi - mu) / mu);
            }
            Ok((w, z))
        }

        fn deviance(&self, eta: &[f64]) -> SoResult<f64> {
            let mut dev = 0.0;
            for (&e, &yi) in eta.iter().zip(self.y.iter()) {
                let mu = e.exp();
                if yi > 0.0 {
                    dev += 2.0 * (yi * (yi / mu).ln() - (yi - mu));
                } else {
                    dev += 2.0 * mu;
                }
            }
            Ok(dev)
        }

        fn is_valid_eta(&self, eta: &[f64]) -> bool {
            eta.iter().all(|&e| e.is_finite() && e < 30.0 && e > -30.0)
        }
    }

    #[test]
    fn irls_logistic_and_poisson_satisfy_exact_score_equations() {
        let x_data = [
            1.0, -2.0, 0.5, 1.0, -1.5, -0.3, 1.0, -1.0, 0.8, 1.0, -0.5, -0.4, 1.0, 0.0, 0.1, 1.0,
            0.5, -0.2, 1.0, 1.0, 0.9, 1.0, 1.5, -0.6, 1.0, 2.0, 0.3, 1.0, 2.5, 0.7,
        ];
        let x = mat_from_row_major(&x_data, 10, 3).unwrap();

        // Logistic GLM
        let y_bin = vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        let logit = LogisticIrls { y: y_bin.clone() };
        let cfg = IrlsConfig {
            tol: 1e-12,
            ..IrlsConfig::default()
        };
        let res_l = solve_irls(&logit, x.as_ref(), &[0.0, 0.0, 0.0], None, None, &cfg).unwrap();
        assert!(res_l.converged);
        assert_eq!(res_l.rank, 3);
        assert!(res_l.xtwx_pinv.is_some());

        // Check exact score X^T (y - mu) == 0 to < 1e-11
        for j in 0..3 {
            let mut score = 0.0;
            for i in 0..10 {
                let mu = 1.0 / (1.0 + (-res_l.eta[i]).exp());
                score += x[(i, j)] * (y_bin[i] - mu);
            }
            assert!(score.abs() < 1e-11, "logistic score[{j}]={score:.3e}");
        }

        // Poisson GLM with exposure offset
        let y_cnt = vec![1.0, 0.0, 2.0, 1.0, 3.0, 2.0, 5.0, 4.0, 8.0, 12.0];
        let offset = vec![0.1, -0.2, 0.0, 0.3, 0.0, -0.1, 0.2, 0.1, 0.0, 0.4];
        let pois = PoissonIrls { y: y_cnt.clone() };
        let res_p = solve_irls(
            &pois,
            x.as_ref(),
            &[0.0, 0.0, 0.0],
            Some(&offset),
            None,
            &cfg,
        )
        .unwrap();
        assert!(res_p.converged);
        for j in 0..3 {
            let mut score = 0.0;
            for i in 0..10 {
                let mu = res_p.eta[i].exp();
                score += x[(i, j)] * (y_cnt[i] - mu);
            }
            assert!(score.abs() < 1e-11, "poisson score[{j}]={score:.3e}");
        }
    }
}
