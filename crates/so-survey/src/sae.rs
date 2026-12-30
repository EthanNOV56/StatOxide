//! Fay–Herriot (1979) area-level Small Area Estimation ([`sae_fay_herriot`]) supporting
//! `Reml`, `Ml`, `FayHerriot`, and `PrasadRao` variance estimation with exact second-order
//! unbiased MSE ($g_{1d} + g_{2d} + 2 g_{3d} - b(\hat{A}) B_d^2$, R `sae 1.4::mseFH` parity).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SummaryTable, validate_finite_slice};
use so_linalg::{
    ColPivQrSolver, EquilibratedCholesky, Mat, MatRef, mat_mul, mat_vec_mul, symmetrize, trace,
    validate_finite_mat,
};

use crate::serde_util::{
    SummaryInput, build_summary, inference_from_vcov, resolve_names, serde_mat, validate_alpha,
};

/// Between-area variance estimation method for [`sae_fay_herriot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SaeMethod {
    /// Restricted Maximum Likelihood (REML) with Datta & Lahiri (2000) MSE (default).
    #[default]
    Reml,
    /// Maximum Likelihood (ML) with Datta & Lahiri (2000) bias-corrected MSE.
    Ml,
    /// Fay & Herriot (1979) moment estimator with Datta, Rao & Smith (2005) MSE.
    FayHerriot,
    /// Prasad & Rao (1990) closed-form OLS moment estimator and MSE.
    PrasadRao,
}

/// Result of [`sae_fay_herriot`] Small Area Estimation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FayHerriotResult {
    /// Variance estimation method used.
    pub method: SaeMethod,
    /// Empirical Best Linear Unbiased Predictors $\hat{\theta}_d^{\text{EBLUP}}$ (length $m$).
    pub eblup: Vec<f64>,
    /// Second-order unbiased MSE estimates $g_{1d} + g_{2d} + 2 g_{3d} - b(\hat{A}) B_d^2$ (length $m$).
    pub mse: Vec<f64>,
    /// Root MSE $\sqrt{\max(\text{mse}_d, 0)}$ (length $m$).
    pub rmse: Vec<f64>,
    /// Leading Bayes variance component $g_{1d} = \gamma_d D_d$.
    pub g1: Vec<f64>,
    /// Fixed-effect estimation uncertainty $g_{2d} = B_d^2 x_d^\top Q x_d$.
    pub g2: Vec<f64>,
    /// Between-area variance estimation uncertainty $g_{3d} = B_d^2 \bar{V}(\hat{A}) / (\hat{A} + D_d)$.
    pub g3: Vec<f64>,
    /// Method bias correction $-b(\hat{A}) B_d^2$.
    pub bias_term: Vec<f64>,
    /// Area shrinkage weights $\gamma_d = \hat{A} / (\hat{A} + D_d) \in [0, 1]$.
    pub shrinkage: Vec<f64>,
    /// Estimated between-area random-effect variance $\hat{A} = \hat{\sigma}_u^2 \ge 0$.
    pub sigma2_u: f64,
    /// Generalized least-squares fixed-effect estimates $\hat{\beta}(\hat{A})$.
    pub beta: Vec<f64>,
    /// Covariance matrix $Q(\hat{A}) = (X^\top V(\hat{A})^{-1} X)^{-1}$.
    #[serde(with = "serde_mat")]
    pub beta_vcov: Mat<f64>,
    /// Standard errors of $\hat{\beta}$.
    pub beta_std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics of $\hat{\beta}$.
    pub beta_z_values: Vec<f64>,
    /// Two-sided $p$-values of $\hat{\beta}$.
    pub beta_p_values: Vec<f64>,
    /// Two-sided $(1 - \alpha)$ confidence intervals of $\hat{\beta}$.
    pub beta_conf_int: Vec<ConfInt>,
    /// Profiled ML log-likelihood $\ell_{\text{ML}}(\hat{A})$.
    pub log_likelihood: f64,
    /// Restricted log-likelihood $\ell_{\text{REML}}(\hat{A})$.
    pub reml_log_likelihood: f64,
    /// Akaike Information Criterion $-2 \ell_{\text{ML}}(\hat{A}) + 2 (p + 1)$.
    pub aic: f64,
    /// Bayesian Information Criterion $-2 \ell_{\text{ML}}(\hat{A}) + (p + 1) \ln m$.
    pub bic: f64,
    /// Whether variance estimation converged.
    pub converged: bool,
    /// Number of Fisher scoring / Newton iterations executed.
    pub iterations: usize,
    /// Number of small areas $m$.
    pub n_areas: usize,
    /// Covariate column names (length $p$).
    pub col_names: Vec<String>,
}

impl FayHerriotResult {
    /// Format fixed-effect coefficients and variance diagnostics as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        build_summary(
            &format!("Fay-Herriot Small Area Estimation ({:?})", self.method),
            vec![
                ("Areas (m)".to_owned(), self.n_areas.to_string()),
                (
                    "sigma2_u (A_hat)".to_owned(),
                    format!("{:.6}", self.sigma2_u),
                ),
                (
                    "Log-Likelihood".to_owned(),
                    format!("{:.4}", self.log_likelihood),
                ),
                (
                    "REML Log-Lik".to_owned(),
                    format!("{:.4}", self.reml_log_likelihood),
                ),
                ("AIC".to_owned(), format!("{:.4}", self.aic)),
                ("BIC".to_owned(), format!("{:.4}", self.bic)),
            ],
            &SummaryInput {
                names: &self.col_names,
                estimates: &self.beta,
                std_errors: &self.beta_std_errors,
                statistics: &self.beta_z_values,
                p_values: &self.beta_p_values,
                conf_int: &self.beta_conf_int,
            },
            Vec::new(),
        )
    }
}

/// Precomputed $O(m p^2 + p^3)$ Fay–Herriot quantities at candidate variance $A \ge 0$.
struct FhEval {
    beta: Vec<f64>,
    q: Mat<f64>,
    resid: Vec<f64>,
    s1: f64,
    s2: f64,
    tr_qh1: f64,
    tr_p: f64,
    tr_p2: f64,
    quad_r_v1: f64,
    quad_r_v2: f64,
    ll_ml: f64,
    ll_reml: f64,
}

fn eval_fh_at_a(a: f64, y: &[f64], x: MatRef<'_, f64>, d: &[f64]) -> SoResult<FhEval> {
    let m = y.len();
    let p = x.ncols();

    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut sum_log_v = 0.0_f64;
    let mut xvx = Mat::zeros(p, p);
    let mut xvy = vec![0.0_f64; p];
    let mut h1 = Mat::zeros(p, p);
    let mut h2 = Mat::zeros(p, p);

    for i in 0..m {
        let vi = a + d[i];
        let inv_v = 1.0 / vi;
        let inv_v2 = inv_v * inv_v;
        let inv_v3 = inv_v2 * inv_v;
        s1 += inv_v;
        s2 += inv_v2;
        sum_log_v += vi.ln();
        let yi = y[i];
        for r in 0..p {
            let xr = x[(i, r)];
            xvy[r] += inv_v * xr * yi;
            for c in r..p {
                let prod = xr * x[(i, c)];
                xvx[(r, c)] += inv_v * prod;
                h1[(r, c)] += inv_v2 * prod;
                h2[(r, c)] += inv_v3 * prod;
            }
        }
    }
    for r in 0..p {
        for c in (r + 1)..p {
            xvx[(c, r)] = xvx[(r, c)];
            h1[(c, r)] = h1[(r, c)];
            h2[(c, r)] = h2[(r, c)];
        }
    }
    symmetrize(&mut xvx)?;
    symmetrize(&mut h1)?;
    symmetrize(&mut h2)?;

    let chol = EquilibratedCholesky::factor_strict(xvx.as_ref(), "sae_fay_herriot X'V^{-1}X")?;
    let log_det_xvx = chol.log_det();
    let mut q = chol.inverse()?;
    symmetrize(&mut q)?;
    let beta = mat_vec_mul(q.as_ref(), &xvy)?;

    let mut resid = Vec::with_capacity(m);
    let mut quad_r_v1 = 0.0_f64;
    let mut quad_r_v2 = 0.0_f64;
    for i in 0..m {
        let mut pred = 0.0_f64;
        for c in 0..p {
            pred += x[(i, c)] * beta[c];
        }
        let r = y[i] - pred;
        resid.push(r);
        let inv_v = 1.0 / (a + d[i]);
        let r2 = r * r;
        quad_r_v1 += r2 * inv_v;
        quad_r_v2 += r2 * inv_v * inv_v;
    }

    let qh1 = mat_mul(q.as_ref(), h1.as_ref())?;
    let qh2 = mat_mul(q.as_ref(), h2.as_ref())?;
    let qh1_sq = mat_mul(qh1.as_ref(), qh1.as_ref())?;
    let tr_qh1 = trace(qh1.as_ref())?;
    let tr_qh2 = trace(qh2.as_ref())?;
    let tr_qh1_sq = trace(qh1_sq.as_ref())?;

    let tr_p = s1 - tr_qh1;
    let tr_p2 = (s2 - 2.0 * tr_qh2 + tr_qh1_sq).max(0.0);

    let half_ln_2pi = 0.5 * (2.0 * PI).ln();
    let ll_ml = -(m as f64) * half_ln_2pi - 0.5 * sum_log_v - 0.5 * quad_r_v1;
    let ll_reml = ll_ml + (p as f64) * half_ln_2pi - 0.5 * log_det_xvx;

    Ok(FhEval {
        beta,
        q,
        resid,
        s1,
        s2,
        tr_qh1,
        tr_p,
        tr_p2,
        quad_r_v1,
        quad_r_v2,
        ll_ml,
        ll_reml,
    })
}

/// Closed-form Prasad & Rao (1990) OLS moment estimate $\hat{A}_{\text{PR}} \ge 0$.
fn prasad_rao_a(y: &[f64], x: MatRef<'_, f64>, d: &[f64]) -> SoResult<f64> {
    let m = y.len();
    let p = x.ncols();
    let qr = ColPivQrSolver::factor_equilibrated(x)?;
    if qr.rank() < p {
        return Err(SoError::SingularMatrix(
            "sae_fay_herriot design matrix X is rank-deficient".to_owned(),
        ));
    }
    let y_col = so_linalg::col_ref_from_slice(y);
    let beta_ols = qr.solve_ls(y_col)?;
    let hat = qr.hat_diag()?;

    let mut rss = 0.0_f64;
    let mut sum_d_1mh = 0.0_f64;
    for i in 0..m {
        let mut pred = 0.0_f64;
        for c in 0..p {
            pred += x[(i, c)] * beta_ols[c];
        }
        let u = y[i] - pred;
        rss += u * u;
        sum_d_1mh += d[i] * (1.0 - hat[i]);
    }
    Ok(((rss - sum_d_1mh) / ((m - p) as f64)).max(0.0))
}

/// Median of a non-empty finite slice (used for robust log-grid scaling).
fn slice_median(vals: &[f64]) -> f64 {
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n.is_multiple_of(2) {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    } else {
        sorted[n / 2]
    }
}

/// Fit the Fay–Herriot (1979) area-level Small Area Estimation model with exact second-order
/// unbiased MSE matching R `sae 1.4::mseFH` across all 4 [`SaeMethod`] variants.
///
/// # Errors
///
/// Returns [`SoError`] if $m \le p$, dimensions mismatch, any $D_d \le 0$ or input is non-finite,
/// $X$ is rank-deficient, or variance estimation fails to converge.
#[allow(
    clippy::too_many_arguments,
    reason = "matches public Fay-Herriot estimation contract with explicit convergence and naming controls"
)]
pub fn sae_fay_herriot(
    y: &[f64],
    x: MatRef<'_, f64>,
    sampling_var: &[f64],
    method: SaeMethod,
    max_iter: usize,
    tol: f64,
    alpha: f64,
    col_names: Option<Vec<String>>,
) -> SoResult<FayHerriotResult> {
    let m = y.len();
    let p = x.ncols();
    if x.nrows() != m || sampling_var.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "sae_fay_herriot y/x/sampling_var".to_owned(),
            expected: m,
            actual: x.nrows().min(sampling_var.len()),
        });
    }
    if p == 0 {
        return Err(SoError::InvalidInput(
            "sae_fay_herriot requires at least 1 covariate column".to_owned(),
        ));
    }
    if m <= p {
        return Err(SoError::InsufficientObservations {
            context: "sae_fay_herriot requires m > p areas".to_owned(),
            required: p + 1,
            actual: m,
        });
    }
    validate_finite_slice("y", y)?;
    validate_finite_mat("x", x)?;
    validate_finite_slice("sampling_var", sampling_var)?;
    for (i, &di) in sampling_var.iter().enumerate() {
        if di <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "sae_fay_herriot sampling_var must be strictly positive, got D[{i}] = {di}"
            )));
        }
    }
    if max_iter == 0 || !tol.is_finite() || tol <= 0.0 {
        return Err(SoError::InvalidInput(
            "sae_fay_herriot requires max_iter >= 1 and finite positive tol".to_owned(),
        ));
    }
    validate_alpha(alpha)?;
    let resolved_names = resolve_names(col_names, p, "x")?;

    let a_pr = prasad_rao_a(y, x, sampling_var)?;
    let med_d = slice_median(sampling_var).max(1e-12);
    let df_mp = (m - p) as f64;

    let (a_hat, converged, iterations) = match method {
        SaeMethod::PrasadRao => (a_pr, true, 1usize),
        SaeMethod::FayHerriot => {
            // Strictly decreasing f_FH(A) = sum r_d(A)^2 / (A + D_d) - (m - p).
            let ev0 = eval_fh_at_a(0.0, y, x, sampling_var)?;
            let f0 = ev0.quad_r_v1 - df_mp;
            if f0 <= 0.0 {
                (0.0, true, 1usize)
            } else {
                // Bracket root in [lo, hi] where f(lo) > 0 and f(hi) <= 0.
                let mut lo = 0.0_f64;
                let mut hi = a_pr.max(1e-2 * med_d);
                for _ in 0..80 {
                    let ev_hi = eval_fh_at_a(hi, y, x, sampling_var)?;
                    if ev_hi.quad_r_v1 - df_mp <= 0.0 {
                        break;
                    }
                    lo = hi;
                    hi *= 2.0;
                }
                let mut a = a_pr.clamp(lo + 1e-12 * (hi - lo), hi);
                let mut conv = false;
                let mut iters = 0usize;
                for iter in 0..max_iter {
                    iters = iter + 1;
                    let ev = eval_fh_at_a(a, y, x, sampling_var)?;
                    let f_val = ev.quad_r_v1 - df_mp;
                    if f_val > 0.0 {
                        lo = a;
                    } else {
                        hi = a;
                    }
                    if f_val.abs() <= tol * df_mp || (hi - lo) <= tol * (1.0 + a) {
                        conv = true;
                        break;
                    }
                    // f'_FH(A) = -sum r_d^2 / (A + D_d)^2 < 0.
                    let fp = -ev.quad_r_v2;
                    let a_newt = if fp < -1e-30 {
                        a - f_val / fp
                    } else {
                        0.5 * (lo + hi)
                    };
                    a = if a_newt > lo && a_newt < hi {
                        a_newt
                    } else {
                        0.5 * (lo + hi)
                    };
                }
                (a.max(0.0), conv, iters)
            }
        }
        SaeMethod::Ml | SaeMethod::Reml => {
            let is_reml = method == SaeMethod::Reml;
            let obj_of = |ev: &FhEval| if is_reml { ev.ll_reml } else { ev.ll_ml };
            let score_info_of = |ev: &FhEval| -> (f64, f64) {
                if is_reml {
                    (0.5 * (ev.quad_r_v2 - ev.tr_p), 0.5 * ev.tr_p2)
                } else {
                    (0.5 * (ev.quad_r_v2 - ev.s1), 0.5 * ev.s2)
                }
            };

            // Quick coarse log-grid check BEFORE clamping A = 0 (#136 #4)!
            let mut candidates: Vec<f64> = vec![0.0];
            if a_pr > 0.0 {
                candidates.push(a_pr);
            }
            for exp_idx in -4..=3 {
                let scale = 10.0_f64.powi(exp_idx);
                candidates.push(scale * med_d);
                candidates.push(3.0 * scale * med_d);
            }

            let ev0 = eval_fh_at_a(0.0, y, x, sampling_var)?;
            let ll0 = obj_of(&ev0);
            let (s0, _) = score_info_of(&ev0);

            let mut best_grid_a = 0.0_f64;
            let mut best_grid_ll = ll0;
            for &cand in &candidates[1..] {
                if let Ok(ev_c) = eval_fh_at_a(cand, y, x, sampling_var) {
                    let ll_c = obj_of(&ev_c);
                    if ll_c.is_finite() && ll_c > best_grid_ll {
                        best_grid_ll = ll_c;
                        best_grid_a = cand;
                    }
                }
            }

            if best_grid_a == 0.0 && s0 <= 0.0 {
                (0.0, true, 1usize)
            } else {
                let mut a = if best_grid_a > 0.0 {
                    best_grid_a
                } else {
                    1e-4 * med_d
                };
                let mut ev = eval_fh_at_a(a, y, x, sampling_var)?;
                let mut conv = false;
                let mut iters = 0usize;

                for iter in 0..max_iter {
                    iters = iter + 1;
                    let (score, fisher) = score_info_of(&ev);
                    if a == 0.0 && score <= 0.0 {
                        conv = true;
                        break;
                    }
                    if !fisher.is_finite() || fisher <= 0.0 {
                        break;
                    }
                    let delta = score / fisher;
                    let cur_ll = obj_of(&ev);

                    let mut alpha_step = 1.0_f64;
                    let mut accepted = false;
                    let mut a_next = a;
                    let mut ev_next: Option<FhEval> = None;

                    for _bt in 0..40 {
                        let cand_a = (a + alpha_step * delta).max(0.0);
                        if let Ok(ev_c) = eval_fh_at_a(cand_a, y, x, sampling_var) {
                            let cand_ll = obj_of(&ev_c);
                            if cand_ll.is_finite()
                                && cand_ll >= cur_ll - 1e-12 * (1.0 + cur_ll.abs())
                            {
                                a_next = cand_a;
                                ev_next = Some(ev_c);
                                accepted = true;
                                break;
                            }
                        }
                        alpha_step *= 0.5;
                    }
                    if !accepted {
                        break;
                    }
                    let step_diff = (a_next - a).abs();
                    a = a_next;
                    if let Some(en) = ev_next {
                        ev = en;
                    }
                    if step_diff <= tol * (1.0 + a) {
                        conv = true;
                        break;
                    }
                }

                // Final safety comparison against boundary A = 0 and best grid point.
                let final_ll = obj_of(&ev);
                if ll0 > final_ll && ll0 >= best_grid_ll {
                    (0.0, true, iters)
                } else {
                    (a.max(0.0), conv, iters)
                }
            }
        }
    };

    // Final evaluation at converged A_hat >= 0.
    let ev = eval_fh_at_a(a_hat, y, x, sampling_var)?;
    let (v_bar_a, bias_a) = match method {
        SaeMethod::Reml => (2.0 / ev.s2, 0.0),
        SaeMethod::Ml => (2.0 / ev.s2, -ev.tr_qh1 / ev.s2),
        SaeMethod::FayHerriot => {
            let mf = m as f64;
            let s1 = ev.s1;
            let v_bar = (2.0 * mf) / (s1 * s1);
            let b_fh = (2.0 * (mf * ev.s2 - s1 * s1)) / (s1 * s1 * s1);
            (v_bar, b_fh)
        }
        SaeMethod::PrasadRao => {
            let mf = m as f64;
            let sum_v2: f64 = sampling_var.iter().map(|&dj| (a_hat + dj).powi(2)).sum();
            ((2.0 / (mf * mf)) * sum_v2, 0.0)
        }
    };

    let mut eblup = Vec::with_capacity(m);
    let mut mse = Vec::with_capacity(m);
    let mut rmse = Vec::with_capacity(m);
    let mut g1 = Vec::with_capacity(m);
    let mut g2 = Vec::with_capacity(m);
    let mut g3 = Vec::with_capacity(m);
    let mut bias_term = Vec::with_capacity(m);
    let mut shrinkage = Vec::with_capacity(m);

    for i in 0..m {
        let di = sampling_var[i];
        let denom = a_hat + di;
        let gamma_d = a_hat / denom;
        let b_d = di / denom;
        let x_beta = y[i] - ev.resid[i];
        let theta_d = gamma_d * y[i] + b_d * x_beta;

        // Quadratic form x_d^T Q x_d.
        let mut xqx = 0.0_f64;
        for r in 0..p {
            let xr = x[(i, r)];
            for c in 0..p {
                xqx += xr * ev.q[(r, c)] * x[(i, c)];
            }
        }
        let g1_d = gamma_d * di;
        let g2_d = b_d * b_d * xqx;
        let g3_d = b_d * b_d * (v_bar_a / denom);
        let bias_d = -bias_a * b_d * b_d;
        let mse_d = g1_d + g2_d + 2.0 * g3_d + bias_d;

        shrinkage.push(gamma_d);
        eblup.push(theta_d);
        g1.push(g1_d);
        g2.push(g2_d);
        g3.push(g3_d);
        bias_term.push(bias_d);
        mse.push(mse_d);
        rmse.push(mse_d.max(0.0).sqrt());
    }

    let (beta_std_errors, beta_z_values, beta_p_values, beta_conf_int) =
        inference_from_vcov(&ev.beta, &ev.q, None, alpha)?;

    let k_params = (p + 1) as f64;
    let aic = -2.0 * ev.ll_ml + 2.0 * k_params;
    let bic = -2.0 * ev.ll_ml + k_params * (m as f64).ln();

    Ok(FayHerriotResult {
        method,
        eblup,
        mse,
        rmse,
        g1,
        g2,
        g3,
        bias_term,
        shrinkage,
        sigma2_u: a_hat,
        beta: ev.beta,
        beta_vcov: ev.q,
        beta_std_errors,
        beta_z_values,
        beta_p_values,
        beta_conf_int,
        log_likelihood: ev.ll_ml,
        reml_log_likelihood: ev.ll_reml,
        aic,
        bic,
        converged,
        iterations,
        n_areas: m,
        col_names: resolved_names,
    })
}
