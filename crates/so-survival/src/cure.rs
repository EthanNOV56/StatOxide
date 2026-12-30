//! Mixture Cure Survival Models ([`MixtureCureModel`], Sy & Taylor 2000; Peng & Dear 2000)
//! and Survival Calibration Diagnostics ([`survival_calibration`], Austin, Harrell & van Klaveren 2020).
//!
//! - [`MixtureCureModel`] models $S(t \mid x_i, z_i) = 1 - \pi_i + \pi_i S_u(t \mid x_i)$ with
//!   logistic uncured incidence $\pi_i = \operatorname{expit}(\tilde{z}_i^\top \gamma)$ and
//!   either parametric [`CureLatency::Weibull`] or semi-parametric [`CureLatency::Cox`] latency
//!   (with Sy–Taylor zero-tail constraint), cancellation-free log-space E-step, Louis (1982)
//!   exact observed Fisher information SEs for Weibull latency, and stratified nonparametric
//!   bootstrap SEs for Cox latency.
//! - [`survival_calibration`] evaluates horizon calibration slope, calibration-in-the-large
//!   intercept, smoothed natural-cubic-spline or IPCW-LOESS calibration curve, and Austin–Harrell
//!   integrated calibration index (`ICI`, `E50`, `E90`, `E_max`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, SoRng, validate_finite_slice, validate_non_empty, validate_positive,
    validate_probability,
};
use so_formula::NaturalSplineBasis;
use so_linalg::{Mat, MatRef, mat_from_row_major, validate_finite_mat};
use so_optim::{DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_lbfgs};
use so_special::{NeumaierSum, expit, logaddexp, norm_sf, softplus};

use crate::cox::{CoxConfig, CoxPhModel, TieMethod};
use crate::metrics::fit_censoring_km;
use crate::utils::{
    invert_info_matrix, serde_mat, solve_damped_spd, std_errors_from_vcov, symmetrize,
    validate_alpha, validate_design_survival, validate_durations,
};

/// Latency sub-model family for [`MixtureCureModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CureLatency {
    /// Parametric Weibull AFT latency sub-model (exact Louis observed Fisher SEs).
    #[default]
    Weibull,
    /// Semi-parametric Cox PH latency sub-model with Sy–Taylor zero-tail constraint
    /// and stratified nonparametric bootstrap SEs.
    Cox,
}

/// Configuration for [`MixtureCureModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixtureCureConfig {
    /// Latency survival distribution (`Weibull` or `Cox`; default `Weibull`).
    pub latency: CureLatency,
    /// Maximum EM iterations (default `500`).
    pub max_iter: usize,
    /// Convergence tolerance on observed log-likelihood and parameter change (default `1e-7`).
    pub tol: f64,
    /// Number of stratified bootstrap replicates for `Cox` latency SEs (`0` skips bootstrap; default `200`).
    pub n_boot: usize,
    /// Deterministic PRNG seed for `Cox` bootstrap SEs (default `42`).
    pub seed: u64,
    /// Two-sided Wald significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
}

impl Default for MixtureCureConfig {
    fn default() -> Self {
        Self {
            latency: CureLatency::Weibull,
            max_iter: 500,
            tol: 1e-7,
            n_boot: 200,
            seed: 42,
            alpha: 0.05,
        }
    }
}

/// Fitted Mixture Cure Survival Model returned by [`MixtureCureModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixtureCureFit {
    /// Latency sub-model family.
    pub latency: CureLatency,
    /// Logistic incidence coefficients $\hat{\gamma} = (\hat{\gamma}_0, \hat{\gamma}_1, \dots, \hat{\gamma}_q)$.
    pub incidence_coef: Vec<f64>,
    /// Standard errors for `incidence_coef`.
    pub incidence_std_errors: Vec<f64>,
    /// Two-sided Wald p-values for `incidence_coef`.
    pub incidence_p_values: Vec<f64>,
    /// Latency coefficients: `Weibull` = `[\beta_0, \beta_1, ..., \beta_p]`, `Cox` = `[\beta_1, ..., \beta_p]`.
    pub latency_coef: Vec<f64>,
    /// Standard errors for `latency_coef`.
    pub latency_std_errors: Vec<f64>,
    /// Two-sided Wald p-values for `latency_coef`.
    pub latency_p_values: Vec<f64>,
    /// Estimated Weibull $\log\sigma$ (`Some` for `Weibull`, `None` for `Cox`).
    pub log_scale: Option<f64>,
    /// Standard error of `log_scale` (`Some` for `Weibull`, `None` for `Cox`).
    pub log_scale_std_error: Option<f64>,
    /// Estimated Weibull scale $\sigma = e^{\log\sigma}$ (`Some` for `Weibull`).
    pub scale: Option<f64>,
    /// Joint parameter covariance matrix (exact Louis observed info inverse for `Weibull`,
    /// bootstrap covariance for `Cox`).
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Conditional uncured posterior weights $\hat{w}_i$ at convergence (length $n$).
    pub uncured_weights: Vec<f64>,
    /// Unique ascending event times for `Cox` latency baseline hazard (empty for `Weibull`).
    pub event_times: Vec<f64>,
    /// Baseline cumulative hazard $\hat{H}_{0,u}(\tau_k)$ for `Cox` latency (empty for `Weibull`).
    pub baseline_chf: Vec<f64>,
    /// Maximum observed event time $t_{\max,\text{ev}}$ (zero-tail cutoff for `Cox`).
    pub max_event_time: f64,
    /// Observed data log-likelihood $\ell_{\text{obs}}(\hat{\theta})$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Number of observed events.
    pub n_events: usize,
    /// Number of incidence covariates $q$ (excluding intercept).
    pub n_incidence_features: usize,
    /// Number of latency covariates $p$.
    pub n_latency_features: usize,
    /// Whether the EM algorithm converged within tolerance.
    pub converged: bool,
    /// Number of EM iterations executed.
    pub iterations: usize,
}

/// Mixture Cure Survival Model entry point.
#[derive(Debug, Clone, Copy)]
pub struct MixtureCureModel;

/// Weighted logistic M-step: maximize $\sum_i \[w_i (\tilde{z}_i^\top \gamma) - \operatorname{softplus}(\tilde{z}_i^\top \gamma)\]$.
fn fit_weighted_logistic(z_aug: MatRef<'_, f64>, w: &[f64], gamma: &mut [f64]) -> SoResult<()> {
    let n = z_aug.nrows();
    let d = z_aug.ncols();
    let eval_obj = |g: &[f64]| -> f64 {
        let mut s = NeumaierSum::new();
        for i in 0..n {
            let mut eta = 0.0_f64;
            for j in 0..d {
                eta += z_aug[(i, j)] * g[j];
            }
            s.add(w[i] * eta - softplus(eta));
        }
        s.sum()
    };

    let mut cur_ll = eval_obj(gamma);
    for _ in 0..40 {
        let mut grad = vec![0.0_f64; d];
        let mut hess = Mat::<f64>::zeros(d, d);
        for i in 0..n {
            let mut eta = 0.0_f64;
            for j in 0..d {
                eta += z_aug[(i, j)] * gamma[j];
            }
            let p_i = expit(eta);
            let res = w[i] - p_i;
            let wt = (p_i * (1.0 - p_i)).max(1e-12);
            for a in 0..d {
                let za = z_aug[(i, a)];
                grad[a] += res * za;
                for b in 0..=a {
                    hess[(a, b)] += wt * za * z_aug[(i, b)];
                }
            }
        }
        for a in 0..d {
            hess[(a, a)] += 1e-8;
            for b in 0..a {
                hess[(b, a)] = hess[(a, b)];
            }
        }
        let step = solve_damped_spd(hess.as_ref(), &grad)?;
        let step_norm = step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if step_norm <= 1e-11 {
            break;
        }
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut trial = vec![0.0_f64; d];
        for _ in 0..25 {
            for j in 0..d {
                trial[j] = (gamma[j] + alpha * step[j]).clamp(-30.0, 30.0);
            }
            let ll_try = eval_obj(&trial);
            if ll_try.is_finite() && ll_try >= cur_ll - 1e-12 {
                gamma.copy_from_slice(&trial);
                cur_ll = ll_try;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted || alpha * step_norm <= 1e-11 {
            break;
        }
    }
    Ok(())
}

/// Negative complete-data Weibull latency log-likelihood for `minimize_lbfgs`.
struct WeibullLatencyObj<'a> {
    x: MatRef<'a, f64>,
    log_t: &'a [f64],
    events: &'a [bool],
    w: &'a [f64],
}

impl ScalarObjective for WeibullLatencyObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let b0 = params[0];
        let beta = &params[1..=p];
        let log_sig = params[p + 1].clamp(-12.0, 12.0);
        let sigma = log_sig.exp();
        let mut nll = NeumaierSum::new();
        for i in 0..n {
            let mut mu = b0;
            for j in 0..p {
                mu += self.x[(i, j)] * beta[j];
            }
            let r = (self.log_t[i] - mu) / sigma;
            if r > 500.0 || !r.is_finite() {
                return Ok(1e300);
            }
            let er = r.exp();
            let ev = if self.events[i] { 1.0 } else { 0.0 };
            nll.add(self.w[i] * er - ev * (-log_sig - self.log_t[i] + r));
        }
        Ok(nll.sum())
    }
}

impl DiffObjective for WeibullLatencyObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let b0 = params[0];
        let beta = &params[1..=p];
        let log_sig = params[p + 1];
        if !log_sig.is_finite() || log_sig.abs() > 15.0 {
            grad.fill(0.0);
            return Ok(1e300);
        }
        let sigma = log_sig.exp();
        let inv_sig = 1.0 / sigma;
        grad.fill(0.0);
        let mut nll = NeumaierSum::new();
        for i in 0..n {
            let mut mu = b0;
            for j in 0..p {
                mu += self.x[(i, j)] * beta[j];
            }
            let r = (self.log_t[i] - mu) / sigma;
            if r > 500.0 || !r.is_finite() {
                grad.fill(0.0);
                return Ok(1e300);
            }
            let er = r.exp();
            let wi_er = self.w[i] * er;
            let ev = if self.events[i] { 1.0 } else { 0.0 };
            nll.add(wi_er - ev * (-log_sig - self.log_t[i] + r));

            let d_mu = (ev - wi_er) * inv_sig;
            grad[0] += d_mu;
            for j in 0..p {
                grad[1 + j] += d_mu * self.x[(i, j)];
            }
            grad[p + 1] += ev * (1.0 + r) - wi_er * r;
        }
        Ok(nll.sum())
    }
}

/// Weighted Breslow Cox latency M-step for Mixture Cure EM.
fn fit_weighted_cox_latency(
    x: MatRef<'_, f64>,
    durations: &[f64],
    events: &[bool],
    w: &[f64],
    beta: &mut [f64],
) -> SoResult<(Vec<f64>, Vec<f64>)> {
    let n = x.nrows();
    let p = x.ncols();

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        durations[a]
            .total_cmp(&durations[b])
            .then_with(|| a.cmp(&b))
    });

    let mut block_starts = Vec::new();
    let mut block_ends = Vec::new();
    let mut block_times = Vec::new();
    let mut block_d = Vec::new();
    let mut pos = 0usize;
    while pos < n {
        let t = durations[order[pos]];
        let start = pos;
        let mut d_k = 0.0_f64;
        while pos < n && durations[order[pos]] == t {
            if events[order[pos]] {
                d_k += 1.0;
            }
            pos += 1;
        }
        block_starts.push(start);
        block_ends.push(pos);
        block_times.push(t);
        block_d.push(d_k);
    }
    let k_blocks = block_times.len();

    let eval_cox = |b: &[f64]| -> SoResult<(f64, Vec<f64>, Mat<f64>)> {
        let mut eta = vec![0.0_f64; n];
        let mut eta_max = f64::NEG_INFINITY;
        for i in 0..n {
            let mut s = 0.0_f64;
            for j in 0..p {
                s += x[(i, j)] * b[j];
            }
            eta[i] = s;
            eta_max = eta_max.max(s);
        }
        let mut s0 = 0.0_f64;
        let mut s1 = vec![0.0_f64; p];
        let mut s2 = Mat::<f64>::zeros(p, p);
        let mut ll = 0.0_f64;
        let mut grad = vec![0.0_f64; p];
        let mut info = Mat::<f64>::zeros(p, p);

        for k in (0..k_blocks).rev() {
            for &r in &order[block_starts[k]..block_ends[k]] {
                let we = w[r] * (eta[r] - eta_max).exp();
                s0 += we;
                for a in 0..p {
                    let xa = x[(r, a)];
                    s1[a] += we * xa;
                    for c in 0..=a {
                        s2[(a, c)] += we * xa * x[(r, c)];
                    }
                }
            }
            let dk = block_d[k];
            if dk > 0.0 {
                if s0 <= 0.0 || !s0.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "MixtureCure Cox risk set vanished".to_owned(),
                    ));
                }
                for &r in &order[block_starts[k]..block_ends[k]] {
                    if events[r] {
                        ll += eta[r] - eta_max;
                        for a in 0..p {
                            grad[a] += x[(r, a)];
                        }
                    }
                }
                ll -= dk * s0.ln();
                for a in 0..p {
                    let xbar_a = s1[a] / s0;
                    grad[a] -= dk * xbar_a;
                    for c in 0..=a {
                        let xbar_c = s1[c] / s0;
                        info[(a, c)] += dk * (s2[(a, c)] / s0 - xbar_a * xbar_c);
                    }
                }
            }
        }
        for a in 0..p {
            info[(a, a)] += 1e-8;
            for c in 0..a {
                info[(c, a)] = info[(a, c)];
            }
        }
        Ok((ll, grad, info))
    };

    if p > 0 {
        let (mut cur_ll, mut grad, mut info) = eval_cox(beta)?;
        for _ in 0..30 {
            let step = solve_damped_spd(info.as_ref(), &grad)?;
            let snorm = step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if snorm <= 1e-10 {
                break;
            }
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            let mut trial = vec![0.0_f64; p];
            for _ in 0..20 {
                for j in 0..p {
                    trial[j] = (beta[j] + alpha * step[j]).clamp(-20.0, 20.0);
                }
                if let Ok((ll_t, g_t, i_t)) = eval_cox(&trial)
                    && ll_t.is_finite()
                    && ll_t >= cur_ll - 1e-12
                {
                    beta.copy_from_slice(&trial);
                    cur_ll = ll_t;
                    grad = g_t;
                    info = i_t;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted || alpha * snorm <= 1e-10 {
                break;
            }
        }
    }

    // Compute Breslow baseline cumulative hazard H_{0,u}(tau_k) with weights w_i.
    let mut s0_arr = vec![0.0_f64; k_blocks];
    let mut run_s0 = 0.0_f64;
    for k in (0..k_blocks).rev() {
        for &r in &order[block_starts[k]..block_ends[k]] {
            let mut eta_r = 0.0_f64;
            for j in 0..p {
                eta_r += x[(r, j)] * beta[j];
            }
            run_s0 += w[r] * eta_r.exp();
        }
        s0_arr[k] = run_s0;
    }

    let mut ev_times = Vec::new();
    let mut chf = Vec::new();
    let mut cum_h = 0.0_f64;
    for k in 0..k_blocks {
        let dk = block_d[k];
        if dk > 0.0 {
            cum_h += dk / s0_arr[k].max(1e-300);
            ev_times.push(block_times[k]);
            chf.push(cum_h);
        }
    }
    Ok((ev_times, chf))
}

/// Core EM fitter for MixtureCureModel (without SE computation; reused by bootstrap).
#[allow(
    clippy::type_complexity,
    reason = "internal EM result tuple consumed immediately by fit and bootstrap"
)]
fn fit_cure_em_core(
    x_latency: MatRef<'_, f64>,
    z_incidence: MatRef<'_, f64>,
    durations: &[f64],
    events: &[bool],
    config: &MixtureCureConfig,
) -> SoResult<(
    Vec<f64>,
    Vec<f64>,
    Option<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    f64,
    f64,
    bool,
    usize,
)> {
    let n = durations.len();
    let p = x_latency.ncols();
    let q = z_incidence.ncols();
    let d_inc = q + 1;

    let mut z_aug = Mat::<f64>::zeros(n, d_inc);
    for i in 0..n {
        z_aug[(i, 0)] = 1.0;
        for j in 0..q {
            z_aug[(i, 1 + j)] = z_incidence[(i, j)];
        }
    }

    let max_event_time = durations
        .iter()
        .zip(events.iter())
        .filter_map(|(&t, &ev)| ev.then_some(t))
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_event_time.is_finite() {
        return Err(SoError::InsufficientObservations {
            context: "MixtureCureModel::fit (observed events)".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    let n_ev = events.iter().filter(|&&e| e).count();
    let p_init = ((n_ev as f64) / (n as f64)).clamp(0.05, 0.95);
    let mut gamma = vec![0.0_f64; d_inc];
    gamma[0] = (p_init / (1.0 - p_init)).ln();

    let mut w: Vec<f64> = events
        .iter()
        .zip(durations.iter())
        .map(|(&ev, &t)| {
            if ev {
                1.0
            } else if config.latency == CureLatency::Cox && t > max_event_time {
                0.0
            } else {
                p_init
            }
        })
        .collect();

    let log_t: Vec<f64> = durations.iter().map(|&t| t.ln()).collect();
    let mean_log_t: f64 = log_t
        .iter()
        .zip(events.iter())
        .filter_map(|(&lt, &ev)| ev.then_some(lt))
        .sum::<f64>()
        / (n_ev as f64);

    let mut lat_params = match config.latency {
        CureLatency::Weibull => {
            let mut v = vec![0.0_f64; p + 2];
            v[0] = mean_log_t;
            v[p + 1] = 0.0; // log_sigma = 0 => sigma = 1
            v
        }
        CureLatency::Cox => vec![0.0_f64; p],
    };

    let mut ev_times = Vec::new();
    let mut baseline_chf = Vec::new();
    let mut prev_ll = f64::NEG_INFINITY;
    let mut converged = false;
    let mut iters = 0usize;

    let lbfgs_cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter: 100,
            grad_tol: 1e-10,
            f_tol: 1e-14,
            x_tol: 1e-12,
        },
        memory: 10,
        ..LbfgsConfig::default()
    };

    for iter in 0..config.max_iter {
        iters = iter + 1;

        // M-step 1: logistic incidence.
        fit_weighted_logistic(z_aug.as_ref(), &w, &mut gamma)?;

        // M-step 2: latency.
        match config.latency {
            CureLatency::Weibull => {
                let obj = WeibullLatencyObj {
                    x: x_latency,
                    log_t: &log_t,
                    events,
                    w: &w,
                };
                let opt = minimize_lbfgs(&obj, &lat_params, &lbfgs_cfg)?;
                lat_params = opt.x;
            }
            CureLatency::Cox => {
                let (et, chf) =
                    fit_weighted_cox_latency(x_latency, durations, events, &w, &mut lat_params)?;
                ev_times = et;
                baseline_chf = chf;
            }
        }

        // E-step (cancellation-free log-space) + observed log-likelihood.
        let mut ll_obs = NeumaierSum::new();
        let mut max_w_change = 0.0_f64;
        for i in 0..n {
            let mut xi = 0.0_f64;
            for j in 0..d_inc {
                xi += z_aug[(i, j)] * gamma[j];
            }
            let (ln_su, ln_fu) = match config.latency {
                CureLatency::Weibull => {
                    let mut mu = lat_params[0];
                    for j in 0..p {
                        mu += x_latency[(i, j)] * lat_params[1 + j];
                    }
                    let log_sig = lat_params[p + 1];
                    let sigma = log_sig.exp();
                    let r = (log_t[i] - mu) / sigma;
                    let er = r.min(500.0).exp();
                    let lsu = -er;
                    let lfu = -log_sig - log_t[i] + r - er;
                    (lsu, lfu)
                }
                CureLatency::Cox => {
                    let mut eta = 0.0_f64;
                    for j in 0..p {
                        eta += x_latency[(i, j)] * lat_params[j];
                    }
                    let hr = eta.exp();
                    if durations[i] > max_event_time {
                        (f64::NEG_INFINITY, f64::NEG_INFINITY)
                    } else {
                        let pos =
                            ev_times.partition_point(|&tau| tau.total_cmp(&durations[i]).is_le());
                        let h0 = match pos.checked_sub(1) {
                            Some(k) => baseline_chf[k],
                            None => 0.0,
                        };
                        let lsu = -h0 * hr;
                        let dh0 = if events[i] {
                            let k = pos.saturating_sub(1);
                            let prev_h = if k == 0 { 0.0 } else { baseline_chf[k - 1] };
                            (baseline_chf[k] - prev_h).max(1e-300)
                        } else {
                            1.0
                        };
                        let lfu = dh0.ln() + eta + lsu;
                        (lsu, lfu)
                    }
                }
            };

            let w_new = if events[i] {
                ll_obs.add(-softplus(-xi) + ln_fu);
                1.0
            } else if ln_su == f64::NEG_INFINITY {
                ll_obs.add(-softplus(xi));
                0.0
            } else {
                ll_obs.add(logaddexp(-softplus(xi), -softplus(-xi) + ln_su));
                expit(xi + ln_su)
            };
            max_w_change = max_w_change.max((w_new - w[i]).abs());
            w[i] = w_new;
        }

        let cur_ll = ll_obs.sum();
        if iter > 0
            && (cur_ll - prev_ll).abs() <= config.tol * (1.0 + cur_ll.abs())
            && max_w_change <= config.tol
        {
            converged = true;
            prev_ll = cur_ll;
            break;
        }
        prev_ll = cur_ll;
    }

    match config.latency {
        CureLatency::Weibull => {
            let log_sig = lat_params[p + 1];
            let lat_coef = lat_params[..=p].to_vec();
            Ok((
                gamma,
                lat_coef,
                Some(log_sig),
                w,
                ev_times,
                baseline_chf,
                max_event_time,
                prev_ll,
                converged,
                iters,
            ))
        }
        CureLatency::Cox => Ok((
            gamma,
            lat_params,
            None,
            w,
            ev_times,
            baseline_chf,
            max_event_time,
            prev_ll,
            converged,
            iters,
        )),
    }
}

/// Exact Louis (1982) observed Fisher information matrix for Weibull Mixture Cure model.
#[allow(
    clippy::too_many_arguments,
    reason = "internal Louis observed-information helper bundling design and EM estimates"
)]
fn louis_weibull_vcov(
    x_latency: MatRef<'_, f64>,
    z_incidence: MatRef<'_, f64>,
    durations: &[f64],
    events: &[bool],
    gamma: &[f64],
    lat_coef: &[f64],
    log_sig: f64,
    w: &[f64],
) -> SoResult<Mat<f64>> {
    let n = durations.len();
    let p = x_latency.ncols();
    let q = z_incidence.ncols();
    let d_inc = q + 1;
    let d_lat = p + 2; // [beta_0, beta_1..beta_p, log_sigma]
    let d_tot = d_inc + d_lat;

    let sigma = log_sig.exp();
    let inv_sig = 1.0 / sigma;
    let inv_sig2 = inv_sig * inv_sig;

    let mut info_obs = Mat::<f64>::zeros(d_tot, d_tot);
    let mut z_row = vec![0.0_f64; d_inc];
    let mut x_row = vec![0.0_f64; p + 1];
    let mut ds = vec![0.0_f64; d_tot];

    for i in 0..n {
        z_row[0] = 1.0;
        for j in 0..q {
            z_row[1 + j] = z_incidence[(i, j)];
        }
        x_row[0] = 1.0;
        for j in 0..p {
            x_row[1 + j] = x_latency[(i, j)];
        }

        let mut xi = 0.0_f64;
        for j in 0..d_inc {
            xi += z_row[j] * gamma[j];
        }
        let pi_i = expit(xi);
        let pi_var = pi_i * (1.0 - pi_i);

        // Complete incidence block.
        for a in 0..d_inc {
            for b in 0..=a {
                info_obs[(a, b)] += pi_var * z_row[a] * z_row[b];
            }
        }

        let lt = durations[i].ln();
        let mut mu = 0.0_f64;
        for j in 0..=p {
            mu += x_row[j] * lat_coef[j];
        }
        let r = (lt - mu) * inv_sig;
        let er = r.min(500.0).exp();
        let wi = w[i];
        let ev = if events[i] { 1.0 } else { 0.0 };

        // Complete latency block: -nabla^2 Q_lat.
        let h_mumu = wi * er * inv_sig2;
        let h_musig = (-ev + wi * er * (1.0 + r)) * inv_sig;
        let h_sigsig = -ev * r + wi * r * er * (1.0 + r);

        for a in 0..=p {
            for b in 0..=a {
                info_obs[(d_inc + a, d_inc + b)] += h_mumu * x_row[a] * x_row[b];
            }
            info_obs[(d_tot - 1, d_inc + a)] += h_musig * x_row[a];
        }
        info_obs[(d_tot - 1, d_tot - 1)] += h_sigsig;

        // Louis missing-information subtraction for censored observations.
        if !events[i] {
            let wt_miss = wi * (1.0 - wi);
            if wt_miss > 0.0 {
                ds[..d_inc].copy_from_slice(&z_row);
                let d_lsu_mu = er * inv_sig;
                for a in 0..=p {
                    ds[d_inc + a] = d_lsu_mu * x_row[a];
                }
                ds[d_tot - 1] = r * er;

                for a in 0..d_tot {
                    for b in 0..=a {
                        info_obs[(a, b)] -= wt_miss * ds[a] * ds[b];
                    }
                }
            }
        }
    }

    for a in 0..d_tot {
        for b in 0..a {
            info_obs[(b, a)] = info_obs[(a, b)];
        }
    }
    symmetrize(&mut info_obs)?;
    let (vcov, _) = invert_info_matrix(info_obs.as_ref())?;
    Ok(vcov)
}

impl MixtureCureModel {
    /// Fit a Mixture Cure survival model with logistic incidence covariates `z_incidence` and
    /// latency covariates `x_latency`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid/non-finite inputs, non-positive durations (required for
    /// Weibull), mismatched dimensions, or zero observed events.
    pub fn fit(
        x_latency: MatRef<'_, f64>,
        z_incidence: MatRef<'_, f64>,
        durations: &[f64],
        events: &[bool],
        config: &MixtureCureConfig,
    ) -> SoResult<MixtureCureFit> {
        let strictly_pos = config.latency == CureLatency::Weibull;
        let allow_zero_lat = config.latency == CureLatency::Weibull;
        validate_design_survival(x_latency, durations, events, strictly_pos, allow_zero_lat)?;
        let n = durations.len();
        if z_incidence.nrows() != n {
            return Err(SoError::DimensionMismatch {
                context: "MixtureCureModel::fit z_incidence rows".to_owned(),
                expected: n,
                actual: z_incidence.nrows(),
            });
        }
        if z_incidence.ncols() > 0 {
            validate_finite_mat("z_incidence", z_incidence)?;
        }
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "MixtureCureConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("MixtureCureConfig::tol", config.tol)?;
        validate_alpha(config.alpha)?;

        let (
            gamma,
            lat_coef,
            log_sig_opt,
            w,
            ev_times,
            baseline_chf,
            max_event_time,
            log_lik,
            converged,
            iterations,
        ) = fit_cure_em_core(x_latency, z_incidence, durations, events, config)?;

        let d_inc = gamma.len();
        let d_lat_only = lat_coef.len();
        let d_tot = d_inc + d_lat_only + usize::from(log_sig_opt.is_some());

        let vcov = match config.latency {
            CureLatency::Weibull => {
                let log_sig = log_sig_opt.unwrap_or(0.0);
                louis_weibull_vcov(
                    x_latency,
                    z_incidence,
                    durations,
                    events,
                    &gamma,
                    &lat_coef,
                    log_sig,
                    &w,
                )?
            }
            CureLatency::Cox => {
                if config.n_boot == 0 {
                    Mat::<f64>::zeros(d_tot, d_tot)
                } else {
                    let ev_rows: Vec<usize> = (0..n).filter(|&i| events[i]).collect();
                    let cen_rows: Vec<usize> = (0..n).filter(|&i| !events[i]).collect();
                    let p = x_latency.ncols();
                    let q = z_incidence.ncols();
                    let streams = SoRng::seed(config.seed).split_streams(config.n_boot);
                    let boot_cfg = MixtureCureConfig {
                        n_boot: 0,
                        ..config.clone()
                    };

                    let boot_vecs: Vec<Vec<f64>> = streams
                        .into_par_iter()
                        .filter_map(|mut rng| {
                            let mut idx = Vec::with_capacity(n);
                            if !ev_rows.is_empty() {
                                let picks = rng
                                    .sample_indices_with_replacement(ev_rows.len(), ev_rows.len())
                                    .ok()?;
                                for k in picks {
                                    idx.push(ev_rows[k]);
                                }
                            }
                            if !cen_rows.is_empty() {
                                let picks = rng
                                    .sample_indices_with_replacement(cen_rows.len(), cen_rows.len())
                                    .ok()?;
                                for k in picks {
                                    idx.push(cen_rows[k]);
                                }
                            }
                            let mut x_rm = Vec::with_capacity(n * p);
                            let mut z_rm = Vec::with_capacity(n * q);
                            let mut d_b = Vec::with_capacity(n);
                            let mut e_b = Vec::with_capacity(n);
                            for &r in &idx {
                                for j in 0..p {
                                    x_rm.push(x_latency[(r, j)]);
                                }
                                for j in 0..q {
                                    z_rm.push(z_incidence[(r, j)]);
                                }
                                d_b.push(durations[r]);
                                e_b.push(events[r]);
                            }
                            let x_b = mat_from_row_major(&x_rm, n, p).ok()?;
                            let z_b = if q > 0 {
                                mat_from_row_major(&z_rm, n, q).ok()?
                            } else {
                                Mat::<f64>::zeros(n, 0)
                            };
                            let (g_b, l_b, _, _, _, _, _, _, _, _) =
                                fit_cure_em_core(x_b.as_ref(), z_b.as_ref(), &d_b, &e_b, &boot_cfg)
                                    .ok()?;
                            let mut theta = Vec::with_capacity(d_tot);
                            theta.extend_from_slice(&g_b);
                            theta.extend_from_slice(&l_b);
                            if theta.iter().all(|v| v.is_finite()) {
                                Some(theta)
                            } else {
                                None
                            }
                        })
                        .collect();

                    let b_ok = boot_vecs.len();
                    if b_ok >= 2 {
                        let mut mean = vec![0.0_f64; d_tot];
                        for tv in &boot_vecs {
                            for j in 0..d_tot {
                                mean[j] += tv[j] / (b_ok as f64);
                            }
                        }
                        let mut cov = Mat::<f64>::zeros(d_tot, d_tot);
                        let denom = (b_ok - 1) as f64;
                        for tv in &boot_vecs {
                            for a in 0..d_tot {
                                let da = tv[a] - mean[a];
                                for b in 0..=a {
                                    cov[(a, b)] += da * (tv[b] - mean[b]) / denom;
                                }
                            }
                        }
                        for a in 0..d_tot {
                            for b in 0..a {
                                cov[(b, a)] = cov[(a, b)];
                            }
                        }
                        cov
                    } else {
                        Mat::<f64>::zeros(d_tot, d_tot)
                    }
                }
            }
        };

        let all_se = std_errors_from_vcov(vcov.as_ref());
        let incidence_std_errors = all_se[..d_inc].to_vec();
        let latency_std_errors = all_se[d_inc..(d_inc + d_lat_only)].to_vec();
        let log_scale_std_error = log_sig_opt.map(|_| all_se[d_tot - 1]);

        let pvals = |coefs: &[f64], ses: &[f64]| -> Vec<f64> {
            coefs
                .iter()
                .zip(ses.iter())
                .map(|(&c, &s)| {
                    if s > 0.0 && s.is_finite() {
                        (2.0 * norm_sf((c / s).abs())).clamp(0.0, 1.0)
                    } else {
                        1.0
                    }
                })
                .collect()
        };
        let incidence_p_values = pvals(&gamma, &incidence_std_errors);
        let latency_p_values = pvals(&lat_coef, &latency_std_errors);

        let k_f = d_tot as f64;
        let aic = -2.0 * log_lik + 2.0 * k_f;
        let bic = -2.0 * log_lik + k_f * (n as f64).ln();
        let n_events = events.iter().filter(|&&e| e).count();

        Ok(MixtureCureFit {
            latency: config.latency,
            incidence_coef: gamma,
            incidence_std_errors,
            incidence_p_values,
            latency_coef: lat_coef,
            latency_std_errors,
            latency_p_values,
            log_scale: log_sig_opt,
            log_scale_std_error,
            scale: log_sig_opt.map(f64::exp),
            vcov,
            uncured_weights: w,
            event_times: ev_times,
            baseline_chf,
            max_event_time,
            log_likelihood: log_lik,
            aic,
            bic,
            n_obs: n,
            n_events,
            n_incidence_features: z_incidence.ncols(),
            n_latency_features: x_latency.ncols(),
            converged,
            iterations,
        })
    }
}

impl MixtureCureFit {
    /// Predict uncured probability $\hat{\pi}(z_i) = \operatorname{expit}(\hat{\gamma}_0 + z_i^\top \hat{\gamma})$
    /// for each row of `z_incidence`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_incidence(&self, z_incidence: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if z_incidence.ncols() != self.n_incidence_features {
            return Err(SoError::DimensionMismatch {
                context: "MixtureCureFit::predict_incidence".to_owned(),
                expected: self.n_incidence_features,
                actual: z_incidence.ncols(),
            });
        }
        if z_incidence.ncols() > 0 {
            validate_finite_mat("z_incidence", z_incidence)?;
        }
        let n = z_incidence.nrows();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut xi = self.incidence_coef[0];
            for j in 0..self.n_incidence_features {
                xi += z_incidence[(i, j)] * self.incidence_coef[1 + j];
            }
            out.push(expit(xi));
        }
        Ok(out)
    }

    /// Predict conditional uncured survival $\hat{S}_u(t \mid x_i)$ at `times`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or invalid times.
    pub fn predict_latency_survival(
        &self,
        x_latency: MatRef<'_, f64>,
        times: &[f64],
    ) -> SoResult<Mat<f64>> {
        if x_latency.ncols() != self.n_latency_features {
            return Err(SoError::DimensionMismatch {
                context: "MixtureCureFit::predict_latency_survival".to_owned(),
                expected: self.n_latency_features,
                actual: x_latency.ncols(),
            });
        }
        if x_latency.ncols() > 0 {
            validate_finite_mat("x_latency", x_latency)?;
        }
        validate_durations("times", times, false)?;
        let n = x_latency.nrows();
        let m = times.len();
        let mut out = Mat::<f64>::zeros(n, m);

        match self.latency {
            CureLatency::Weibull => {
                let sigma = self.scale.unwrap_or(1.0);
                for i in 0..n {
                    let mut mu = self.latency_coef[0];
                    for j in 0..self.n_latency_features {
                        mu += x_latency[(i, j)] * self.latency_coef[1 + j];
                    }
                    for (k, &t) in times.iter().enumerate() {
                        if t <= 0.0 {
                            out[(i, k)] = 1.0;
                        } else {
                            let r = (t.ln() - mu) / sigma;
                            let h = r.min(500.0).exp();
                            out[(i, k)] = (-h).exp().clamp(0.0, 1.0);
                        }
                    }
                }
            }
            CureLatency::Cox => {
                for i in 0..n {
                    let mut eta = 0.0_f64;
                    for j in 0..self.n_latency_features {
                        eta += x_latency[(i, j)] * self.latency_coef[j];
                    }
                    let hr = eta.exp();
                    for (k, &t) in times.iter().enumerate() {
                        if t > self.max_event_time {
                            out[(i, k)] = 0.0;
                        } else {
                            let pos = self
                                .event_times
                                .partition_point(|&tau| tau.total_cmp(&t).is_le());
                            let h0 = match pos.checked_sub(1) {
                                Some(idx) => self.baseline_chf[idx],
                                None => 0.0,
                            };
                            out[(i, k)] = (-h0 * hr).exp().clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Predict marginal population survival $\hat{S}(t \mid x_i, z_i) = 1 - \hat{\pi}_i + \hat{\pi}_i \hat{S}_u(t \mid x_i)$
    /// at query `times`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on mismatched row/column dimensions or invalid times.
    pub fn predict_survival(
        &self,
        x_latency: MatRef<'_, f64>,
        z_incidence: MatRef<'_, f64>,
        times: &[f64],
    ) -> SoResult<Mat<f64>> {
        if x_latency.nrows() != z_incidence.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "MixtureCureFit::predict_survival rows".to_owned(),
                expected: x_latency.nrows(),
                actual: z_incidence.nrows(),
            });
        }
        let pi = self.predict_incidence(z_incidence)?;
        let su = self.predict_latency_survival(x_latency, times)?;
        let n = x_latency.nrows();
        let m = times.len();
        let mut out = Mat::<f64>::zeros(n, m);
        for i in 0..n {
            let p_i = pi[i];
            for k in 0..m {
                out[(i, k)] = ((1.0 - p_i) + p_i * su[(i, k)]).clamp(0.0, 1.0);
            }
        }
        Ok(out)
    }
}

/// Smoothing method for survival calibration curve estimation (Austin, Harrell & van Klaveren 2020).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurvCalibMethod {
    /// Hazard-regression calibration via natural cubic spline on $\eta = \ln(-\ln \hat{S}(t^*))$ (default).
    #[default]
    NaturalSpline,
    /// IPCW-weighted locally linear tricube LOESS smoother on predicted failure probability.
    IpcwLoess,
}

/// Survival calibration diagnostic summary returned by [`survival_calibration`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurvivalCalibrationResult {
    /// Evaluation horizon $t^*$.
    pub horizon: f64,
    /// Integrated Calibration Index $\text{ICI} = \frac{1}{n}\sum_i |\tilde{P}_i - \hat{P}_i|$.
    pub ici: f64,
    /// Median absolute calibration error $E_{50}$.
    pub e50: f64,
    /// 90th percentile absolute calibration error $E_{90}$.
    pub e90: f64,
    /// Maximum absolute calibration error $E_{\max}$.
    pub e_max: f64,
    /// Calibration slope $\hat{\gamma}_1$ from 1-covariate Cox model on $\eta_i = \ln(-\ln \hat{S}_i(t^*))$ (`1.0` = ideal).
    pub slope: f64,
    /// Standard error of calibration slope $\hat{\gamma}_1$.
    pub slope_se: f64,
    /// Calibration-in-the-large intercept $\hat{\gamma}_0 = \ln \hat{H}_{0,\text{off}}(t^*)$ (`0.0` = ideal).
    pub intercept: f64,
    /// Predicted failure probabilities $\hat{P}_i = 1 - \hat{S}_i(t^*)$.
    pub predicted_risk: Vec<f64>,
    /// Smoothed observed (calibrated) failure probabilities $\tilde{P}_i$.
    pub calibrated_risk: Vec<f64>,
}

fn empirical_quantile(sorted: &[f64], prob: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let h = prob * ((n - 1) as f64);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let frac = h - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Evaluate Breslow baseline cumulative hazard at `horizon` given fixed linear predictor `eta`.
fn offset_breslow_chf(durations: &[f64], events: &[bool], eta: &[f64], horizon: f64) -> f64 {
    let n = durations.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| durations[a].total_cmp(&durations[b]));

    let mut s0_blocks = Vec::new();
    let mut block_t = Vec::new();
    let mut block_d = Vec::new();
    let mut starts = Vec::new();
    let mut ends = Vec::new();

    let mut pos = 0usize;
    while pos < n {
        let t = durations[order[pos]];
        let st = pos;
        let mut d_k = 0.0_f64;
        while pos < n && durations[order[pos]] == t {
            if events[order[pos]] {
                d_k += 1.0;
            }
            pos += 1;
        }
        starts.push(st);
        ends.push(pos);
        block_t.push(t);
        block_d.push(d_k);
    }
    let kb = block_t.len();
    s0_blocks.resize(kb, 0.0);
    let mut run = 0.0_f64;
    for k in (0..kb).rev() {
        for &r in &order[starts[k]..ends[k]] {
            run += eta[r].exp();
        }
        s0_blocks[k] = run;
    }

    let mut h0 = 0.0_f64;
    for k in 0..kb {
        if block_t[k] > horizon {
            break;
        }
        if block_d[k] > 0.0 && s0_blocks[k] > 0.0 {
            h0 += block_d[k] / s0_blocks[k];
        }
    }
    h0
}

/// Compute Austin, Harrell & van Klaveren (2020) survival calibration diagnostics at `horizon`.
///
/// # Errors
///
/// Returns [`SoError`] on invalid/mismatched inputs, non-positive `horizon`, probabilities
/// outside `\[0, 1\]`, or insufficient observed events.
pub fn survival_calibration(
    durations: &[f64],
    events: &[bool],
    predicted_survival: &[f64],
    horizon: f64,
    method: SurvCalibMethod,
) -> SoResult<SurvivalCalibrationResult> {
    validate_durations("durations", durations, false)?;
    validate_non_empty("events", events)?;
    let n = durations.len();
    if events.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "survival_calibration events".to_owned(),
            expected: n,
            actual: events.len(),
        });
    }
    if predicted_survival.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "survival_calibration predicted_survival".to_owned(),
            expected: n,
            actual: predicted_survival.len(),
        });
    }
    validate_finite_slice("predicted_survival", predicted_survival)?;
    for (idx, &s) in predicted_survival.iter().enumerate() {
        validate_probability(&format!("predicted_survival[{idx}]"), s)?;
    }
    validate_positive("horizon", horizon)?;

    let n_ev = events.iter().filter(|&&e| e).count();
    if n_ev == 0 {
        return Err(SoError::InsufficientObservations {
            context: "survival_calibration (observed events)".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    let mut predicted_risk = Vec::with_capacity(n);
    let mut eta = Vec::with_capacity(n);
    for &s_raw in predicted_survival {
        let s = s_raw.clamp(1e-12, 1.0 - 1e-12);
        predicted_risk.push(1.0 - s);
        eta.push((-s.ln()).ln());
    }

    // Calibration-in-the-large intercept from offset Breslow hazard at horizon.
    let h0_off = offset_breslow_chf(durations, events, &eta, horizon);
    let intercept = if h0_off > 0.0 {
        h0_off.ln()
    } else {
        f64::NEG_INFINITY
    };

    // Calibration slope via 1-covariate Cox PH on cloglog linear predictor eta.
    let eta_min = eta.iter().copied().fold(f64::INFINITY, f64::min);
    let eta_max = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (slope, slope_se) = if (eta_max - eta_min).abs() <= 1e-12 {
        (1.0, 0.0)
    } else {
        let x_eta = Mat::from_fn(n, 1, |i, _| eta[i]);
        let cox_cfg = CoxConfig::default().with_tie_method(TieMethod::Breslow);
        let fit = CoxPhModel::fit(x_eta.as_ref(), durations, events, &cox_cfg)?;
        (fit.coefficients[0], fit.std_errors[0])
    };

    let calibrated_risk: Vec<f64> = match method {
        SurvCalibMethod::NaturalSpline => {
            if (eta_max - eta_min).abs() <= 1e-12 {
                let p_const = 1.0 - (-h0_off * eta[0].exp()).exp();
                vec![p_const.clamp(0.0, 1.0); n]
            } else {
                let df = (n_ev / 20).clamp(1, 3);
                let cox_cfg = CoxConfig::default().with_tie_method(TieMethod::Breslow);
                let fitted_eta = if df >= 2 {
                    match NaturalSplineBasis::fit(&eta, df, false)
                        .and_then(|basis| basis.eval(&eta))
                        .and_then(|bmat| {
                            CoxPhModel::fit(bmat.as_ref(), durations, events, &cox_cfg)
                                .map(|fit| (bmat, fit))
                        }) {
                        Ok((bmat, fit)) => {
                            let mut lp = vec![0.0_f64; n];
                            for (i, slot) in lp.iter_mut().enumerate() {
                                let mut s = 0.0_f64;
                                for j in 0..bmat.ncols() {
                                    s += bmat[(i, j)] * fit.coefficients[j];
                                }
                                *slot = s;
                            }
                            lp
                        }
                        Err(_) => eta.iter().map(|&e| slope * e).collect(),
                    }
                } else {
                    eta.iter().map(|&e| slope * e).collect()
                };
                let h0_sp = offset_breslow_chf(durations, events, &fitted_eta, horizon);
                fitted_eta
                    .iter()
                    .map(|&lp| (1.0 - (-h0_sp * lp.exp()).exp()).clamp(0.0, 1.0))
                    .collect()
            }
        }
        SurvCalibMethod::IpcwLoess => {
            let g_km = fit_censoring_km(durations, events)?;
            let g_t = g_km.survival_at(horizon).max(1e-12);
            let mut y_ind = vec![0.0_f64; n];
            let mut w_ipcw = vec![0.0_f64; n];
            for i in 0..n {
                if durations[i] <= horizon {
                    if events[i] {
                        let g_l = g_km.left_survival_at(durations[i]).max(1e-12);
                        y_ind[i] = 1.0;
                        w_ipcw[i] = 1.0 / g_l;
                    }
                } else {
                    y_ind[i] = 0.0;
                    w_ipcw[i] = 1.0 / g_t;
                }
            }

            let span_k = (((0.75 * (n as f64)).ceil() as usize).clamp(3.min(n), n)).max(1);
            let mut dists = vec![0.0_f64; n];
            let mut out = vec![0.0_f64; n];
            for i in 0..n {
                let x0 = predicted_risk[i];
                for j in 0..n {
                    dists[j] = (predicted_risk[j] - x0).abs();
                }
                let mut sorted_d = dists.clone();
                sorted_d.sort_by(f64::total_cmp);
                let bw = sorted_d[span_k - 1].max(1e-12);

                let mut sw = 0.0_f64;
                let mut swx = 0.0_f64;
                let mut swxx = 0.0_f64;
                let mut swy = 0.0_f64;
                let mut swxy = 0.0_f64;
                for j in 0..n {
                    let u = dists[j] / bw;
                    if u < 1.0 && w_ipcw[j] > 0.0 {
                        let t = 1.0 - u * u * u;
                        let kw = w_ipcw[j] * t * t * t;
                        let dx = predicted_risk[j] - x0;
                        sw += kw;
                        swx += kw * dx;
                        swxx += kw * dx * dx;
                        swy += kw * y_ind[j];
                        swxy += kw * dx * y_ind[j];
                    }
                }
                let det = sw * swxx - swx * swx;
                let est = if det.abs() > 1e-18 {
                    (swxx * swy - swx * swxy) / det
                } else if sw > 0.0 {
                    swy / sw
                } else {
                    x0
                };
                out[i] = est.clamp(0.0, 1.0);
            }
            out
        }
    };

    let mut abs_err: Vec<f64> = predicted_risk
        .iter()
        .zip(calibrated_risk.iter())
        .map(|(&p, &c)| (c - p).abs())
        .collect();
    let ici = NeumaierSum::from_slice(&abs_err).sum() / (n as f64);
    abs_err.sort_by(f64::total_cmp);
    let e50 = empirical_quantile(&abs_err, 0.50);
    let e90 = empirical_quantile(&abs_err, 0.90);
    let e_max = abs_err.last().copied().unwrap_or(0.0);

    Ok(SurvivalCalibrationResult {
        horizon,
        ici,
        e50,
        e90,
        e_max,
        slope,
        slope_se,
        intercept,
        predicted_risk,
        calibrated_risk,
    })
}
