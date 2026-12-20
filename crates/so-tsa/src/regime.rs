//! $K$-state Markov Regime-Switching regression and autoregressive models
//! (Hamilton 1989 forward filter, Kim 1994 backward smoother, Baum–Welch / EM estimation,
//! and L-BFGS exact maximum-likelihood refinement).

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_positive};
use so_linalg::{
    ColPivQrSolver, L2NormAccumulator, LuSolver, Mat, MatRef, col_ref_from_slice, frobenius_norm,
    inf_norm, mat_vec_mul, mat_vec_mul_into, validate_finite_mat, weighted_l2_norm,
};
use so_optim::{FiniteDiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_lbfgs};
use so_special::logsumexp;

use crate::utils::{
    HALF_LN_2PI, exact_pow2_scale, info_criteria, serde_mat, validate_series, variance_slice,
};

/// Configuration for [`MarkovSwitchingModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarkovSwitchingConfig {
    /// Maximum EM iterations (default `200`).
    pub max_em_iter: usize,
    /// Relative log-likelihood convergence tolerance for EM (default `1e-7`).
    pub em_tol: f64,
    /// Run joint unconstrained L-BFGS polish after EM (default `true`).
    pub polish_lbfgs: bool,
    /// Maximum iterations for L-BFGS polish (default `150`).
    pub lbfgs_max_iter: usize,
}

impl Default for MarkovSwitchingConfig {
    fn default() -> Self {
        Self {
            max_em_iter: 200,
            em_tol: 1e-7,
            polish_lbfgs: true,
            lbfgs_max_iter: 150,
        }
    }
}

/// Fitted $K$-state Markov Regime-Switching model returned by [`MarkovSwitchingModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarkovSwitchingFit {
    /// Number of discrete hidden regimes $K \ge 2$.
    pub k_regimes: usize,
    /// Autoregressive order $p \ge 0$.
    pub ar_order: usize,
    /// Whether error variances switch across regimes.
    pub switching_variance: bool,
    /// Effective sample size $T - p$.
    pub n_obs: usize,
    /// Regime-specific coefficient vectors `[intercept, ar_1..ar_p, exog_1..exog_kx]` sorted by intercept.
    pub regime_coefs: Vec<Vec<f64>>,
    /// Regime-specific innovation variances $\hat{\sigma}_j^2$ (identical across regimes if `!switching_variance`).
    pub regime_variances: Vec<f64>,
    /// Row-stochastic Markov transition matrix $P \in \mathbb{R}^{K \times K}$ where $P_{ij} = \mathbb{P}(S_t = j \mid S_{t-1} = i)$.
    #[serde(with = "serde_mat")]
    pub transition_matrix: Mat<f64>,
    /// Ergodic (stationary) regime probabilities $\pi_0 \in \Delta^{K-1}$.
    pub ergodic_probs: Vec<f64>,
    /// Expected regime durations $1 / (1 - P_{jj})$ for each regime $j$.
    pub expected_durations: Vec<f64>,
    /// Hamilton filtered regime probabilities $\mathbb{P}(S_t = j \mid Y_{0:t})$ (`n_obs x K`).
    #[serde(with = "serde_mat")]
    pub filtered_probs: Mat<f64>,
    /// Kim smoothed regime probabilities $\mathbb{P}(S_t = j \mid Y_{0:T-1})$ (`n_obs x K`).
    #[serde(with = "serde_mat")]
    pub smoothed_probs: Mat<f64>,
    /// Exact maximized Hamilton log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Number of EM iterations executed.
    pub em_iterations: usize,
    /// Whether estimation converged within tolerance.
    pub converged: bool,
}

/// Compute the stationary (ergodic) distribution $\pi^\top P = \pi^\top, \sum_j \pi_j = 1$.
fn ergodic_distribution(trans: MatRef<'_, f64>) -> Vec<f64> {
    let k = trans.nrows();
    let mut a = Mat::<f64>::zeros(k, k);
    for i in 0..(k - 1) {
        for j in 0..k {
            a[(i, j)] = trans[(j, i)] - if i == j { 1.0 } else { 0.0 };
        }
    }
    for j in 0..k {
        a[(k - 1, j)] = 1.0;
    }
    let mut rhs = vec![0.0_f64; k];
    rhs[k - 1] = 1.0;

    if let Ok(lu) = LuSolver::factor(a.as_ref())
        && let Ok(sol) = lu.solve(col_ref_from_slice(&rhs))
    {
        let mut probs: Vec<f64> = (0..k).map(|i| sol[i].max(1e-12)).collect();
        let sum: f64 = probs.iter().sum();
        if sum.is_finite() && sum > 0.0 {
            for p in &mut probs {
                *p /= sum;
            }
            return probs;
        }
    }
    vec![1.0 / (k as f64); k]
}

struct HamiltonKimPass {
    log_lik: f64,
    ergodic: Vec<f64>,
    filtered: Mat<f64>,
    smoothed: Mat<f64>,
    trans_counts: Mat<f64>,
}

/// Run exact log-space Hamilton (1989) forward filter and Kim (1994) backward smoother.
fn hamilton_kim_pass(
    y: &[f64],
    w: MatRef<'_, f64>,
    coefs: &[Vec<f64>],
    variances: &[f64],
    trans: MatRef<'_, f64>,
) -> SoResult<HamiltonKimPass> {
    let n = y.len();
    let k = coefs.len();
    let ergodic = ergodic_distribution(trans);
    let yhat_all: Vec<Vec<f64>> = coefs
        .iter()
        .map(|c| mat_vec_mul(w, c))
        .collect::<SoResult<_>>()?;
    let trans_t = trans.transpose();

    let mut pred = vec![vec![0.0_f64; k]; n + 1];
    pred[0].copy_from_slice(&ergodic);

    let mut filt = vec![vec![0.0_f64; k]; n];
    let mut log_lik = 0.0_f64;
    let mut log_joint = vec![0.0_f64; k];

    for t in 0..n {
        let yt = y[t];
        for j in 0..k {
            let s2 = variances[j];
            if !s2.is_finite() || s2 <= 0.0 {
                return Err(SoError::NumericalInstability(
                    "non-positive variance in Hamilton filter".to_owned(),
                ));
            }
            let err = yt - yhat_all[j][t];
            let log_emit = -HALF_LN_2PI - 0.5 * s2.ln() - 0.5 * err * err / s2;
            let prior = pred[t][j].max(1e-300);
            log_joint[j] = prior.ln() + log_emit;
        }

        let log_c = logsumexp(&log_joint);
        if !log_c.is_finite() {
            return Err(SoError::NumericalInstability(
                "non-finite marginal density in Hamilton filter".to_owned(),
            ));
        }
        log_lik += log_c;

        for (f_slot, &lj) in filt[t].iter_mut().zip(log_joint.iter()) {
            *f_slot = (lj - log_c).exp();
        }

        mat_vec_mul_into(trans_t, &filt[t], &mut pred[t + 1])?;
    }

    // Kim (1994) backward smoother + exact two-slice joint expectations.
    let mut smooth = vec![vec![0.0_f64; k]; n];
    smooth[n - 1].copy_from_slice(&filt[n - 1]);
    let mut trans_counts = Mat::<f64>::zeros(k, k);

    for t in (0..(n - 1)).rev() {
        let mut row_sum = 0.0_f64;
        for i in 0..k {
            let mut acc = 0.0_f64;
            for j in 0..k {
                let denom = pred[t + 1][j].max(1e-300);
                let xi_ij = filt[t][i] * trans[(i, j)] * smooth[t + 1][j] / denom;
                trans_counts[(i, j)] += xi_ij;
                acc += xi_ij;
            }
            smooth[t][i] = acc;
            row_sum += acc;
        }
        if row_sum > 0.0 {
            for v in &mut smooth[t] {
                *v /= row_sum;
            }
        }
    }

    let filtered = Mat::from_fn(n, k, |t, j| filt[t][j]);
    let smoothed = Mat::from_fn(n, k, |t, j| smooth[t][j]);

    Ok(HamiltonKimPass {
        log_lik,
        ergodic,
        filtered,
        smoothed,
        trans_counts,
    })
}

/// Forward-only Hamilton log-likelihood evaluation for fast L-BFGS optimization.
fn hamilton_loglik_only(
    y: &[f64],
    w: MatRef<'_, f64>,
    coefs: &[Vec<f64>],
    variances: &[f64],
    trans: MatRef<'_, f64>,
) -> f64 {
    let k = coefs.len();
    let Ok(yhat_all) = coefs
        .iter()
        .map(|c| mat_vec_mul(w, c))
        .collect::<SoResult<Vec<_>>>()
    else {
        return f64::NEG_INFINITY;
    };
    let trans_t = trans.transpose();
    let mut pred = ergodic_distribution(trans);
    let mut filt = vec![0.0_f64; k];
    let mut next_pred = vec![0.0_f64; k];
    let mut log_joint = vec![0.0_f64; k];
    let mut log_lik = 0.0_f64;

    for (t, &yt) in y.iter().enumerate() {
        for j in 0..k {
            let s2 = variances[j];
            if !s2.is_finite() || s2 <= 1e-14 {
                return f64::NEG_INFINITY;
            }
            let err = yt - yhat_all[j][t];
            let log_emit = -HALF_LN_2PI - 0.5 * s2.ln() - 0.5 * err * err / s2;
            log_joint[j] = pred[j].max(1e-300).ln() + log_emit;
        }
        let log_c = logsumexp(&log_joint);
        if !log_c.is_finite() {
            return f64::NEG_INFINITY;
        }
        log_lik += log_c;
        for (f_slot, &lj) in filt.iter_mut().zip(log_joint.iter()) {
            *f_slot = (lj - log_c).exp();
        }
        if mat_vec_mul_into(trans_t, &filt, &mut next_pred).is_err() {
            return f64::NEG_INFINITY;
        }
        pred.copy_from_slice(&next_pred);
    }
    log_lik
}

/// $K$-state Markov Regime-Switching estimator (Hamilton 1989; Kim 1994).
#[derive(Debug, Clone, Copy, Default)]
pub struct MarkovSwitchingModel;

impl MarkovSwitchingModel {
    /// Fit a $K$-regime Markov-switching regression / AR($p$) model to `y` with optional
    /// exogenous covariates `x_opt` (`T x k_x`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `k_regimes < 2`, `y` or `x_opt` is non-finite or mismatched,
    /// or insufficient observations remain after lagging.
    pub fn fit(
        y: &[f64],
        x_opt: Option<MatRef<'_, f64>>,
        k_regimes: usize,
        ar_order: usize,
        switching_variance: bool,
        config: &MarkovSwitchingConfig,
    ) -> SoResult<MarkovSwitchingFit> {
        if k_regimes < 2 {
            return Err(SoError::InvalidInput(format!(
                "MarkovSwitchingModel::fit requires k_regimes >= 2, got {k_regimes}"
            )));
        }
        validate_positive("MarkovSwitchingConfig::em_tol", config.em_tol)?;
        validate_series("MarkovSwitchingModel::fit y", y, ar_order + 4 * k_regimes)?;
        let t_total = y.len();

        let k_x = if let Some(x) = x_opt {
            validate_finite_mat("MarkovSwitchingModel::fit x", x)?;
            if x.nrows() != t_total {
                return Err(SoError::DimensionMismatch {
                    context: "MarkovSwitchingModel::fit x rows".to_owned(),
                    expected: t_total,
                    actual: x.nrows(),
                });
            }
            x.ncols()
        } else {
            0
        };

        let n_obs = t_total - ar_order;
        let m = 1 + ar_order + k_x;
        if n_obs <= k_regimes * (m + 1) {
            return Err(SoError::InsufficientObservations {
                context: "MarkovSwitchingModel::fit".to_owned(),
                required: ar_order + k_regimes * (m + 1) + 1,
                actual: t_total,
            });
        }

        let y_eff_raw: &[f64] = &y[ar_order..];
        let raw_sd = variance_slice(y_eff_raw, 1).sqrt();
        let raw_max_abs = inf_norm(y_eff_raw);
        let scale_y = if raw_sd.is_finite() && raw_sd > 0.0 {
            exact_pow2_scale(raw_sd)
        } else if raw_max_abs.is_finite() && raw_max_abs > 0.0 {
            exact_pow2_scale(raw_max_abs)
        } else {
            1.0
        };
        let inv_scale_y = 1.0 / scale_y;
        let x_scales: Vec<f64> = if let Some(x) = x_opt {
            let x_eff = x.subrows(ar_order, n_obs).map_err(so_linalg::map_error)?;
            let inv_sqrt_n = 1.0 / (n_obs as f64).sqrt();
            (0..k_x)
                .map(|j| {
                    let col = x_eff.col(j).map_err(so_linalg::map_error)?;
                    Ok(exact_pow2_scale(frobenius_norm(col)? * inv_sqrt_n))
                })
                .collect::<SoResult<Vec<f64>>>()?
        } else {
            Vec::new()
        };

        let y_eff: Vec<f64> = y_eff_raw.iter().map(|&v| v * inv_scale_y).collect();
        let w = Mat::from_fn(n_obs, m, |row, col| {
            let t_orig = ar_order + row;
            if col == 0 {
                1.0
            } else if col <= ar_order {
                y[t_orig - col] * inv_scale_y
            } else {
                let xj = col - 1 - ar_order;
                x_opt.map_or(0.0, |x| x[(t_orig, xj)] / x_scales[xj])
            }
        });

        // Deterministic quantile-stratified initialization across K regimes.
        let mut y_sorted = y_eff.clone();
        y_sorted.sort_by(f64::total_cmp);
        let var_y = variance_slice(&y_eff, 1).max(1e-6);
        let var_floor = (1e-8 * var_y).max(1e-10);

        let mut coefs = vec![vec![0.0_f64; m]; k_regimes];
        let mut variances = vec![var_y; k_regimes];
        for j in 0..k_regimes {
            let q = ((j as f64) + 0.5) / (k_regimes as f64);
            let idx = ((q * ((n_obs - 1) as f64)).round() as usize).min(n_obs - 1);
            coefs[j][0] = y_sorted[idx];
            if switching_variance {
                // Slightly distinct initial variances break exact symmetry even when means tie.
                variances[j] = var_y * (0.5 + (j as f64) / (k_regimes as f64));
            }
        }

        let diag_p = 0.85_f64;
        let off_p = (1.0 - diag_p) / ((k_regimes - 1) as f64);
        let mut trans = Mat::from_fn(
            k_regimes,
            k_regimes,
            |i, j| {
                if i == j { diag_p } else { off_p }
            },
        );

        let mut prev_ll = f64::NEG_INFINITY;
        let mut em_iters = 0usize;
        let mut converged = false;

        for iter in 0..config.max_em_iter.max(1) {
            em_iters = iter + 1;
            let pass = hamilton_kim_pass(&y_eff, w.as_ref(), &coefs, &variances, trans.as_ref())?;
            let ll = pass.log_lik;

            if iter > 0 && (ll - prev_ll).abs() <= config.em_tol * (1.0 + ll.abs()) {
                converged = true;
                break;
            }
            prev_ll = ll;

            // M-step 1: Update regime regression coefficients via weighted QR.
            for (j, coef_j) in coefs.iter_mut().enumerate() {
                let mut w_sum = 0.0_f64;
                let mut sqrt_w = Vec::with_capacity(n_obs);
                for t in 0..n_obs {
                    let wt = pass.smoothed[(t, j)].max(0.0);
                    w_sum += wt;
                    sqrt_w.push(wt.sqrt());
                }
                if w_sum <= 1e-6 {
                    continue;
                }
                let wx = Mat::from_fn(n_obs, m, |t, c| sqrt_w[t] * w[(t, c)]);
                let wy: Vec<f64> = y_eff
                    .iter()
                    .zip(sqrt_w.iter())
                    .map(|(&yt, &sw)| sw * yt)
                    .collect();
                if let Ok(qr) = ColPivQrSolver::factor(wx.as_ref(), None)
                    && let Ok(sol) = qr.solve_ls(col_ref_from_slice(&wy))
                {
                    for (c, slot) in coef_j.iter_mut().enumerate() {
                        *slot = sol[c];
                    }
                }
            }

            // M-step 2: Update regime variances via overflow-safe weighted L2 norms.
            if switching_variance {
                for (j, var_slot) in variances.iter_mut().enumerate() {
                    let yhat = mat_vec_mul(w.as_ref(), &coefs[j])?;
                    let resid: Vec<f64> = y_eff
                        .iter()
                        .zip(yhat.iter())
                        .map(|(&yt, &yh)| yt - yh)
                        .collect();
                    let wt_j: Vec<f64> =
                        (0..n_obs).map(|t| pass.smoothed[(t, j)].max(0.0)).collect();
                    let den: f64 = wt_j.iter().sum();
                    if den > 1e-6 {
                        let w_norm = weighted_l2_norm(&resid, &wt_j)?;
                        *var_slot = (w_norm / den.sqrt()).powi(2).max(var_floor);
                    }
                }
            } else {
                let mut pooled_acc = L2NormAccumulator::new();
                for (j, coef_j) in coefs.iter().enumerate() {
                    let yhat = mat_vec_mul(w.as_ref(), coef_j)?;
                    let resid: Vec<f64> = y_eff
                        .iter()
                        .zip(yhat.iter())
                        .map(|(&yt, &yh)| yt - yh)
                        .collect();
                    let wt_j: Vec<f64> =
                        (0..n_obs).map(|t| pass.smoothed[(t, j)].max(0.0)).collect();
                    pooled_acc.add(weighted_l2_norm(&resid, &wt_j)?);
                }
                let pooled = (pooled_acc.finish() / (n_obs as f64).sqrt())
                    .powi(2)
                    .max(var_floor);
                variances.fill(pooled);
            }

            // M-step 3: Update Markov transition matrix rows.
            let eps = 1e-8;
            for i in 0..k_regimes {
                let mut row_tot = 0.0_f64;
                for j in 0..k_regimes {
                    row_tot += pass.trans_counts[(i, j)] + eps;
                }
                for j in 0..k_regimes {
                    trans[(i, j)] = (pass.trans_counts[(i, j)] + eps) / row_tot;
                }
            }
        }

        // Optional joint unconstrained L-BFGS refinement from EM solution.
        if config.polish_lbfgs {
            let n_var_params = if switching_variance { k_regimes } else { 1 };
            let n_trans_params = k_regimes * (k_regimes - 1);
            let mut x0 = Vec::with_capacity(k_regimes * m + n_var_params + n_trans_params);
            for cj in &coefs {
                x0.extend_from_slice(cj);
            }
            for &v in variances.iter().take(n_var_params) {
                x0.push(v.max(var_floor).ln());
            }
            for i in 0..k_regimes {
                let last = trans[(i, k_regimes - 1)].max(1e-12);
                for j in 0..(k_regimes - 1) {
                    x0.push((trans[(i, j)].max(1e-12) / last).ln());
                }
            }

            let unpack = |vec: &[f64]| -> (Vec<Vec<f64>>, Vec<f64>, Mat<f64>) {
                let mut pos = 0usize;
                let mut c_out = Vec::with_capacity(k_regimes);
                for _ in 0..k_regimes {
                    c_out.push(vec[pos..(pos + m)].to_vec());
                    pos += m;
                }
                let v_out = if switching_variance {
                    let vs: Vec<f64> = vec[pos..(pos + k_regimes)]
                        .iter()
                        .map(|&lv| lv.clamp(-25.0, 25.0).exp().max(var_floor))
                        .collect();
                    pos += k_regimes;
                    vs
                } else {
                    let v = vec[pos].clamp(-25.0, 25.0).exp().max(var_floor);
                    pos += 1;
                    vec![v; k_regimes]
                };
                let mut p_out = Mat::<f64>::zeros(k_regimes, k_regimes);
                for i in 0..k_regimes {
                    let mut logits = Vec::with_capacity(k_regimes);
                    for _ in 0..(k_regimes - 1) {
                        logits.push(vec[pos].clamp(-20.0, 20.0));
                        pos += 1;
                    }
                    logits.push(0.0);
                    let lse = logsumexp(&logits);
                    for (j, &lj) in logits.iter().enumerate() {
                        p_out[(i, j)] = (lj - lse).exp();
                    }
                }
                (c_out, v_out, p_out)
            };

            struct MsObj<'a> {
                y: &'a [f64],
                w: MatRef<'a, f64>,
                k: usize,
                m: usize,
                switching_var: bool,
                var_floor: f64,
            }
            impl ScalarObjective for MsObj<'_> {
                fn value(&self, x: &[f64]) -> SoResult<f64> {
                    let mut pos = 0usize;
                    let mut c_out = Vec::with_capacity(self.k);
                    for _ in 0..self.k {
                        c_out.push(x[pos..(pos + self.m)].to_vec());
                        pos += self.m;
                    }
                    let v_out = if self.switching_var {
                        let vs: Vec<f64> = x[pos..(pos + self.k)]
                            .iter()
                            .map(|&lv| lv.clamp(-25.0, 25.0).exp().max(self.var_floor))
                            .collect();
                        pos += self.k;
                        vs
                    } else {
                        let v = x[pos].clamp(-25.0, 25.0).exp().max(self.var_floor);
                        pos += 1;
                        vec![v; self.k]
                    };
                    let mut p_out = Mat::<f64>::zeros(self.k, self.k);
                    for i in 0..self.k {
                        let mut logits = Vec::with_capacity(self.k);
                        for _ in 0..(self.k - 1) {
                            logits.push(x[pos].clamp(-20.0, 20.0));
                            pos += 1;
                        }
                        logits.push(0.0);
                        let lse = logsumexp(&logits);
                        for (j, &lj) in logits.iter().enumerate() {
                            p_out[(i, j)] = (lj - lse).exp();
                        }
                    }
                    let ll = hamilton_loglik_only(self.y, self.w, &c_out, &v_out, p_out.as_ref());
                    if ll.is_finite() { Ok(-ll) } else { Ok(1e30) }
                }
            }

            let em_ll =
                hamilton_loglik_only(&y_eff, w.as_ref(), &coefs, &variances, trans.as_ref());
            let obj = MsObj {
                y: &y_eff,
                w: w.as_ref(),
                k: k_regimes,
                m,
                switching_var: switching_variance,
                var_floor,
            };
            let fd = FiniteDiffObjective::new(&obj);
            let lbfgs_cfg = LbfgsConfig {
                optim: OptimConfig {
                    max_iter: config.lbfgs_max_iter.max(10),
                    grad_tol: 1e-6,
                    f_tol: 1e-11,
                    x_tol: 1e-11,
                },
                ..LbfgsConfig::default()
            };
            if let Ok(opt) = minimize_lbfgs(&fd, &x0, &lbfgs_cfg)
                && -opt.value > em_ll
            {
                let (c_opt, v_opt, p_opt) = unpack(&opt.x);
                coefs = c_opt;
                variances = v_opt;
                trans = p_opt;
                if opt.converged {
                    converged = true;
                }
            }
        }

        // Canonicalize regime ordering by intercept ascending (tie-break by variance ascending).
        let mut order: Vec<usize> = (0..k_regimes).collect();
        order.sort_by(|&a, &b| {
            coefs[a][0]
                .total_cmp(&coefs[b][0])
                .then_with(|| variances[a].total_cmp(&variances[b]))
        });
        let coefs_ord: Vec<Vec<f64>> = order.iter().map(|&idx| coefs[idx].clone()).collect();
        let vars_ord: Vec<f64> = order.iter().map(|&idx| variances[idx]).collect();
        let trans_ord = Mat::from_fn(k_regimes, k_regimes, |i, j| trans[(order[i], order[j])]);

        let final_pass = hamilton_kim_pass(
            &y_eff,
            w.as_ref(),
            &coefs_ord,
            &vars_ord,
            trans_ord.as_ref(),
        )?;

        // Unscale regime intercepts, exogenous slopes, variances, and log-likelihood back to original y units.
        let mut coefs_nat = coefs_ord;
        for cj in &mut coefs_nat {
            cj[0] *= scale_y;
            for (xj, &sx) in x_scales.iter().enumerate() {
                cj[1 + ar_order + xj] *= scale_y / sx;
            }
        }
        let scale_y2 = scale_y * scale_y;
        let vars_nat: Vec<f64> = vars_ord.iter().map(|&v| v * scale_y2).collect();
        let log_likelihood = final_pass.log_lik - (n_obs as f64) * scale_y.ln();

        let expected_durations: Vec<f64> = (0..k_regimes)
            .map(|j| 1.0 / (1.0 - trans_ord[(j, j)]).max(1e-12))
            .collect();

        let n_params = k_regimes * m
            + if switching_variance { k_regimes } else { 1 }
            + k_regimes * (k_regimes - 1);
        let (aic, _, bic) = info_criteria(log_likelihood, n_params, n_obs);

        Ok(MarkovSwitchingFit {
            k_regimes,
            ar_order,
            switching_variance,
            n_obs,
            regime_coefs: coefs_nat,
            regime_variances: vars_nat,
            transition_matrix: trans_ord,
            ergodic_probs: final_pass.ergodic,
            expected_durations,
            filtered_probs: final_pass.filtered,
            smoothed_probs: final_pass.smoothed,
            log_likelihood,
            aic,
            bic,
            em_iterations: em_iters,
            converged,
        })
    }
}
