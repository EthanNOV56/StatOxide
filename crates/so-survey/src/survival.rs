//! Self-contained complex-survey survival analysis ([`svy_km`] and [`svy_coxph`]) with
//! Williams (1995) linearized Kaplan–Meier / Nelson–Aalen SEs and Binder (1992) / Lin (2000)
//! weighted Efron & Breslow Cox PH with suffix-max overflow protection.
//!
//! Zero dependency on `so-survival` to preserve StatOxide's Tier-2 `independent_siblings` DAG.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use so_core::{
    CoefficientRow, ConfInt, FitDiagnostics, PostEstimable, Predictable, SoError, SoResult,
    SummaryTable, TabularFit, VcovKind, WeightKind, validate_finite_slice,
};
use so_infer::{Estimate, EstimateVec, Sample};
use so_linalg::{
    ColPivQrSolver, EquilibratedCholesky, Mat, MatRef, col_ref_from_slice, mat_mul,
    mat_to_row_major, mat_vec_mul, symmetrize, validate_finite_mat,
};
use so_special::{norm_ppf, norm_sf};

use crate::design::SurveyDesign;
use crate::serde_util::{SummaryInput, build_summary, resolve_names, serde_mat, validate_alpha};

/// Complex-survey Kaplan–Meier / Nelson–Aalen survival estimate ([`svy_km`]).
///
/// Matches R `survey::svykm` verbatim: when `compute_se == true`, `survival` stores the
/// Nelson–Aalen survival $\exp(-\hat{\Lambda}(t_m))$ while `survival_km` always retains
/// the product-limit $\prod_{k \le m} (1 - \hat{h}_k)$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurveyKmResult {
    /// Distinct uncensored event times $t_1 < t_2 < \dots < t_M$.
    pub times: Vec<f64>,
    /// Primary survival curve (`survival_aalen` if `compute_se == true`, else `survival_km`).
    pub survival: Vec<f64>,
    /// Weighted product-limit survival $\hat{S}_{\text{KM}}(t_m) = \prod_{k \le m} (1 - \hat{h}_k)$.
    pub survival_km: Vec<f64>,
    /// Weighted Nelson–Aalen survival $\hat{S}_{\text{Aalen}}(t_m) = \exp(-\hat{\Lambda}(t_m))$.
    pub survival_aalen: Vec<f64>,
    /// Weighted Nelson–Aalen cumulative hazard $\hat{\Lambda}(t_m) = \sum_{k \le m} \hat{h}_k$.
    pub cum_hazard: Vec<f64>,
    /// Linearized standard errors $\hat{S}(t_m) \sqrt{\text{var\_log}_m}$ (when `compute_se == true`).
    pub std_errors: Option<Vec<f64>>,
    /// Taylor variance of $\ln \hat{S}(t_m) = -\hat{\Lambda}(t_m)$ (when `compute_se == true`).
    pub var_log: Option<Vec<f64>>,
    /// Log-scale $(1 - \alpha)$ confidence intervals (when `compute_se == true`).
    pub conf_int: Option<Vec<ConfInt>>,
    /// Active in-domain observation count $|\mathcal{D}|$.
    pub n_obs: usize,
    /// Uncensored event count in $\mathcal{D}$.
    pub n_events: usize,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
}

/// Estimate complex-survey Kaplan–Meier / Nelson–Aalen survival curves with optional
/// Williams (1995) linearized standard errors and log-survival confidence intervals.
///
/// # Errors
///
/// Returns [`SoError`] on dimension mismatch, non-finite/negative times, zero active observations,
/// invalid `alpha`, or lonely-PSU error (when `compute_se == true`).
pub fn svy_km(
    design: &SurveyDesign,
    time: &[f64],
    event: &[bool],
    compute_se: bool,
    alpha: f64,
) -> SoResult<SurveyKmResult> {
    let n = design.n_obs();
    if time.len() != n || event.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "svy_km time/event".to_owned(),
            expected: n,
            actual: time.len().min(event.len()),
        });
    }
    validate_finite_slice("time", time)?;
    validate_alpha(alpha)?;

    let w = design.weights();
    let mask = design.domain_mask();

    let mut active: Vec<(f64, bool, f64, usize)> = Vec::new();
    let mut n_events = 0usize;
    for i in 0..n {
        if mask[i] && w[i] > 0.0 {
            if time[i] < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "svy_km requires non-negative event times, got time[{i}] = {}",
                    time[i]
                )));
            }
            if event[i] {
                n_events += 1;
            }
            active.push((time[i], event[i], w[i], i));
        }
    }
    let n_obs = active.len();
    if n_obs == 0 {
        return Err(SoError::InsufficientObservations {
            context: "svy_km requires at least 1 active in-domain observation".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    // Sort descending by time to compute weighted risk sets Y_k = sum_{T_i >= t_k} w_i in O(n log n).
    active.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.3.cmp(&b.3)));

    // Group distinct times descending, collecting weighted events and total weight at each time.
    let mut rev_times: Vec<f64> = Vec::new();
    let mut rev_d_hat: Vec<f64> = Vec::new();
    let mut rev_y_hat: Vec<f64> = Vec::new();

    let mut running_risk = 0.0_f64;
    let mut idx = 0usize;
    while idx < n_obs {
        let t_cur = active[idx].0;
        let mut d_sum = 0.0_f64;
        let mut w_at_t = 0.0_f64;
        while idx < n_obs && active[idx].0 == t_cur {
            let (_, ev, wi, _) = active[idx];
            w_at_t += wi;
            if ev {
                d_sum += wi;
            }
            idx += 1;
        }
        running_risk += w_at_t;
        if d_sum > 0.0 {
            rev_times.push(t_cur);
            rev_d_hat.push(d_sum);
            rev_y_hat.push(running_risk);
        }
    }

    rev_times.reverse();
    rev_d_hat.reverse();
    rev_y_hat.reverse();
    let m = rev_times.len();

    let mut survival_km = Vec::with_capacity(m);
    let mut survival_aalen = Vec::with_capacity(m);
    let mut cum_hazard = Vec::with_capacity(m);
    let mut prefix_p = Vec::with_capacity(m + 1);
    prefix_p.push(0.0_f64);

    let mut km_prod = 1.0_f64;
    let mut lam_acc = 0.0_f64;
    let mut p_acc = 0.0_f64;
    for k in 0..m {
        let h_k = rev_d_hat[k] / rev_y_hat[k];
        km_prod *= (1.0 - h_k).max(0.0);
        lam_acc += h_k;
        p_acc += rev_d_hat[k] / (rev_y_hat[k] * rev_y_hat[k]);
        survival_km.push(km_prod);
        cum_hazard.push(lam_acc);
        survival_aalen.push((-lam_acc).exp());
        prefix_p.push(p_acc);
    }

    let (std_errors, var_log, conf_int) = if compute_se && m > 0 {
        // Linearized influence function z_i(Lambda(t_m)) = w_i [ delta_i I(T_i <= t_m) / Y(T_i) - P_{min(k(i), m)} ].
        let mut z = Mat::zeros(n, m);
        for &(ti, ev, wi, orig_i) in &active {
            // k(i) = #{k : t_k <= T_i} in 0..=m.
            let ki = rev_times.partition_point(|&tk| tk <= ti);
            let event_term = if ev && ki > 0 {
                1.0 / rev_y_hat[ki - 1]
            } else {
                0.0
            };
            for j in 0..m {
                let m1 = j + 1;
                let ind = if ev && ti <= rev_times[j] {
                    event_term
                } else {
                    0.0
                };
                let p_idx = ki.min(m1);
                z[(orig_i, j)] = wi * (ind - prefix_p[p_idx]);
            }
        }

        let v_log = design.taylor_var_diag(z.as_ref())?;
        let z_crit = norm_ppf(1.0 - 0.5 * alpha);
        let level = 1.0 - alpha;
        let mut ses = Vec::with_capacity(m);
        let mut cis = Vec::with_capacity(m);
        for j in 0..m {
            let vl = v_log[j].max(0.0);
            let sd_log = vl.sqrt();
            let s_val = survival_aalen[j];
            ses.push(s_val * sd_log);
            let log_s = -cum_hazard[j];
            let lo = (log_s - z_crit * sd_log).exp().clamp(0.0, 1.0);
            let hi = (log_s + z_crit * sd_log).exp().clamp(0.0, 1.0);
            cis.push(ConfInt::new(lo.min(hi), lo.max(hi), level)?);
        }
        (Some(ses), Some(v_log), Some(cis))
    } else if compute_se {
        (Some(Vec::new()), Some(Vec::new()), Some(Vec::new()))
    } else {
        (None, None, None)
    };

    let survival = if compute_se {
        survival_aalen.clone()
    } else {
        survival_km.clone()
    };

    Ok(SurveyKmResult {
        times: rev_times,
        survival,
        survival_km,
        survival_aalen,
        cum_hazard,
        std_errors,
        var_log,
        conf_int,
        n_obs,
        n_events,
        alpha,
    })
}

/// Tie-handling method for [`svy_coxph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurveyCoxTieMethod {
    /// Efron (1977) partial-likelihood tie approximation (default, matching R `coxph`).
    #[default]
    Efron,
    /// Breslow (1974) partial-likelihood tie approximation.
    Breslow,
}

/// Configuration for [`svy_coxph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurveyCoxConfig {
    /// Tie-handling method (`Efron` default, or `Breslow`).
    pub tie_method: SurveyCoxTieMethod,
    /// Optional Cox baseline stratification identifiers (distinct from survey design strata).
    pub strata: Option<Vec<usize>>,
    /// Optional fixed offset vector (length `design.n_obs()`).
    pub offset: Option<Vec<f64>>,
    /// Maximum Newton–Raphson iterations (default `50`).
    pub max_iter: usize,
    /// Relative convergence tolerance (default `1e-10`).
    pub tol: f64,
    /// Two-sided significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Optional covariate column names (length $p$).
    pub col_names: Option<Vec<String>>,
}

impl Default for SurveyCoxConfig {
    fn default() -> Self {
        Self {
            tie_method: SurveyCoxTieMethod::Efron,
            strata: None,
            offset: None,
            max_iter: 50,
            tol: 1e-10,
            alpha: 0.05,
            col_names: None,
        }
    }
}

impl SurveyCoxConfig {
    /// Override the tie-handling method (`Efron` or `Breslow`).
    #[must_use]
    pub const fn with_tie_method(mut self, tie_method: SurveyCoxTieMethod) -> Self {
        self.tie_method = tie_method;
        self
    }

    /// Attach Cox baseline stratification codes.
    #[must_use]
    pub fn with_strata(mut self, strata: Vec<usize>) -> Self {
        self.strata = Some(strata);
        self
    }

    /// Attach a fixed offset vector.
    #[must_use]
    pub fn with_offset(mut self, offset: Vec<f64>) -> Self {
        self.offset = Some(offset);
        self
    }

    /// Set maximum Newton–Raphson iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set convergence tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set covariate column names.
    #[must_use]
    pub fn with_col_names(mut self, col_names: Vec<String>) -> Self {
        self.col_names = Some(col_names);
        self
    }
}

/// Fitted complex-survey Cox Proportional Hazards model ([`svy_coxph`]) with Binder (1992) /
/// Lin (2000) score-residual Taylor sandwich covariance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurveyCoxPhFit {
    /// Estimated log-hazard-ratio coefficients $\hat{\beta}$.
    pub coefficients: Vec<f64>,
    /// Hazard ratios $\exp(\hat{\beta}_j)$.
    pub hazard_ratios: Vec<f64>,
    /// Complex-survey Binder/Lin Taylor sandwich covariance $\widehat{V}_{\text{svy}}(\hat{\beta})$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Naive inverse partial-likelihood information $I_{\bar{w}}(\hat{\beta})^{-1}$.
    #[serde(with = "serde_mat")]
    pub naive_vcov: Mat<f64>,
    /// Complex-survey standard errors.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics $\hat{\beta}_j / \widehat{\text{SE}}_j$.
    pub z_values: Vec<f64>,
    /// Two-sided normal $p$-values.
    pub p_values: Vec<f64>,
    /// Two-sided $(1 - \alpha)$ Wald confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Weighted log partial likelihood at $\hat{\beta}$ (under mean-1 normalized weights $\bar{w}$).
    pub log_partial_likelihood: f64,
    /// Weighted log partial likelihood at $\beta = 0$.
    pub null_log_partial_likelihood: f64,
    /// Whether Newton–Raphson converged.
    pub converged: bool,
    /// Number of Newton iterations executed.
    pub iterations: usize,
    /// Active in-domain observation count $|\mathcal{D}|$.
    pub n_obs: usize,
    /// Uncensored event count in $\mathcal{D}$.
    pub n_events: usize,
    /// Design degrees of freedom `design.degf()`.
    pub df: usize,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Tie-handling method used.
    pub tie_method: SurveyCoxTieMethod,
    /// Covariate column names.
    pub col_names: Vec<String>,
    /// Weighted covariate means $\bar{x}_{\bar{w}}$ used for centering.
    pub x_center: Vec<f64>,
    /// Root-aligned weighted `dfbeta` score matrix $Z \in \mathbb{R}^{N \times p}$.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
}

/// One time-group within a Cox stratum (observations sharing exact time $t$).
struct CoxTimeGroup {
    censored_rows: Vec<usize>,
    event_rows: Vec<usize>,
}

/// Evaluate weighted Efron or Breslow partial log-likelihood, gradient, and information matrix
/// across all Cox strata using running suffix-max shifted `exp(eta - m_cur)` (`#136 #4`).
fn cox_eval_ll_grad_info(
    strata_groups: &[Vec<CoxTimeGroup>],
    x_tilde: &Mat<f64>,
    w_bar: &[f64],
    offset: &[f64],
    beta: &[f64],
    tie_method: SurveyCoxTieMethod,
) -> SoResult<(f64, Vec<f64>, Mat<f64>)> {
    let n_act = x_tilde.nrows();
    let p = beta.len();

    let mut eta = vec![0.0_f64; n_act];
    for r in 0..n_act {
        let mut e = offset[r];
        for c in 0..p {
            e += x_tilde[(r, c)] * beta[c];
        }
        if !e.is_finite() {
            return Err(SoError::NumericalInstability(
                "svy_coxph encountered non-finite linear predictor".to_owned(),
            ));
        }
        eta[r] = e;
    }

    let mut ll = 0.0_f64;
    let mut grad = vec![0.0_f64; p];
    let mut info = Mat::zeros(p, p);

    for groups in strata_groups {
        // Running risk sums strictly after deaths at current t, scaled by exp(-m_cur).
        let mut m_cur = f64::NEG_INFINITY;
        let mut s0_gt = 0.0_f64;
        let mut s1_gt = vec![0.0_f64; p];
        let mut s2_gt = vec![0.0_f64; p * p];

        for grp in groups.iter().rev() {
            // 1. Add censored observations at time t into risk set strictly after deaths at t.
            if !grp.censored_rows.is_empty() {
                let mut m_c = m_cur;
                for &r in &grp.censored_rows {
                    if eta[r] > m_c {
                        m_c = eta[r];
                    }
                }
                if s0_gt > 0.0 && m_c > m_cur {
                    let scale = (m_cur - m_c).exp();
                    s0_gt *= scale;
                    for v in &mut s1_gt {
                        *v *= scale;
                    }
                    for v in &mut s2_gt {
                        *v *= scale;
                    }
                }
                m_cur = m_c;
                for &r in &grp.censored_rows {
                    let ew = w_bar[r] * (eta[r] - m_cur).exp();
                    s0_gt += ew;
                    for a in 0..p {
                        let xa = x_tilde[(r, a)];
                        let ewa = ew * xa;
                        s1_gt[a] += ewa;
                        for b in a..p {
                            s2_gt[a * p + b] += ewa * x_tilde[(r, b)];
                        }
                    }
                }
            }

            if grp.event_rows.is_empty() {
                continue;
            }

            // 2. Shift running risk sums to max(m_cur, max_{i in D_t} eta_i) so exp <= 1.0 ALWAYS.
            let mut m_step = m_cur;
            for &r in &grp.event_rows {
                if eta[r] > m_step {
                    m_step = eta[r];
                }
            }
            if s0_gt > 0.0 && m_step > m_cur {
                let scale = (m_cur - m_step).exp();
                s0_gt *= scale;
                for v in &mut s1_gt {
                    *v *= scale;
                }
                for v in &mut s2_gt {
                    *v *= scale;
                }
            }
            m_cur = m_step;

            // 3. Accumulate tied-death sums d0, d1, d2 at shift m_cur.
            let m_t = grp.event_rows.len();
            let mut w_t = 0.0_f64;
            let mut d0 = 0.0_f64;
            let mut d1 = vec![0.0_f64; p];
            let mut d2 = vec![0.0_f64; p * p];

            for &r in &grp.event_rows {
                let wi = w_bar[r];
                w_t += wi;
                ll += wi * (eta[r] - m_cur);
                for a in 0..p {
                    grad[a] += wi * x_tilde[(r, a)];
                }
                let ew = wi * (eta[r] - m_cur).exp();
                d0 += ew;
                for a in 0..p {
                    let xa = x_tilde[(r, a)];
                    let ewa = ew * xa;
                    d1[a] += ewa;
                    for b in a..p {
                        d2[a * p + b] += ewa * x_tilde[(r, b)];
                    }
                }
            }

            // 4. Efron sub-steps (or single Breslow step).
            let (n_sub, w_bar_t) = match tie_method {
                SurveyCoxTieMethod::Efron => (m_t, w_t / (m_t as f64)),
                SurveyCoxTieMethod::Breslow => (1usize, w_t),
            };
            let mut x_bar = vec![0.0_f64; p];
            for ell in 0..n_sub {
                let alpha_ell = match tie_method {
                    SurveyCoxTieMethod::Efron => ((m_t - ell) as f64) / (m_t as f64),
                    SurveyCoxTieMethod::Breslow => 1.0,
                };
                let s0_l = s0_gt + alpha_ell * d0;
                if !s0_l.is_finite() || s0_l <= 0.0 {
                    return Err(SoError::NumericalInstability(
                        "svy_coxph encountered non-positive risk set sum".to_owned(),
                    ));
                }
                ll -= w_bar_t * s0_l.ln();
                let inv_s0 = 1.0 / s0_l;
                for a in 0..p {
                    let xb = (s1_gt[a] + alpha_ell * d1[a]) * inv_s0;
                    x_bar[a] = xb;
                    grad[a] -= w_bar_t * xb;
                }
                for a in 0..p {
                    for b in a..p {
                        let s2_ab = s2_gt[a * p + b] + alpha_ell * d2[a * p + b];
                        info[(a, b)] += w_bar_t * (s2_ab * inv_s0 - x_bar[a] * x_bar[b]);
                    }
                }
            }

            // 5. Fold tied-death sums into running risk sums.
            s0_gt += d0;
            for a in 0..p {
                s1_gt[a] += d1[a];
                for b in a..p {
                    s2_gt[a * p + b] += d2[a * p + b];
                }
            }
        }
    }

    for a in 0..p {
        for b in (a + 1)..p {
            info[(b, a)] = info[(a, b)];
        }
    }
    symmetrize(&mut info)?;
    Ok((ll, grad, info))
}

/// Per-time-group precomputed backward-pass quantities for Cox score residuals.
struct CoxStepData {
    has_event: bool,
    m_t: f64,
    dh_full: f64,
    dm_full: Vec<f64>,
    dh_self: f64,
    dm_self: Vec<f64>,
    x_avg: Vec<f64>,
}

/// Compute exact Efron & Breslow unit score residuals $u_i(\hat{\beta})$ (`n_act x p`) using
/// suffix-max shifted risk sets and monotonic forward scale tracking (`exp(eta_i - m_ref) <= 1`).
fn cox_score_residuals(
    strata_groups: &[Vec<CoxTimeGroup>],
    x_tilde: &Mat<f64>,
    w_bar: &[f64],
    offset: &[f64],
    beta: &[f64],
    tie_method: SurveyCoxTieMethod,
) -> SoResult<Mat<f64>> {
    let n_act = x_tilde.nrows();
    let p = beta.len();
    let mut eta = vec![0.0_f64; n_act];
    for r in 0..n_act {
        let mut e = offset[r];
        for c in 0..p {
            e += x_tilde[(r, c)] * beta[c];
        }
        eta[r] = e;
    }

    let mut u_mat = Mat::zeros(n_act, p);

    for groups in strata_groups {
        let g_len = groups.len();
        let mut step_data: Vec<CoxStepData> = Vec::with_capacity(g_len);

        let mut m_cur = f64::NEG_INFINITY;
        let mut s0_gt = 0.0_f64;
        let mut s1_gt = vec![0.0_f64; p];

        for grp in groups.iter().rev() {
            if !grp.censored_rows.is_empty() {
                let mut m_c = m_cur;
                for &r in &grp.censored_rows {
                    if eta[r] > m_c {
                        m_c = eta[r];
                    }
                }
                if s0_gt > 0.0 && m_c > m_cur {
                    let scale = (m_cur - m_c).exp();
                    s0_gt *= scale;
                    for v in &mut s1_gt {
                        *v *= scale;
                    }
                }
                m_cur = m_c;
                for &r in &grp.censored_rows {
                    let ew = w_bar[r] * (eta[r] - m_cur).exp();
                    s0_gt += ew;
                    for a in 0..p {
                        s1_gt[a] += ew * x_tilde[(r, a)];
                    }
                }
            }

            if grp.event_rows.is_empty() {
                step_data.push(CoxStepData {
                    has_event: false,
                    m_t: 0.0,
                    dh_full: 0.0,
                    dm_full: Vec::new(),
                    dh_self: 0.0,
                    dm_self: Vec::new(),
                    x_avg: Vec::new(),
                });
                continue;
            }

            let mut m_step = m_cur;
            for &r in &grp.event_rows {
                if eta[r] > m_step {
                    m_step = eta[r];
                }
            }
            if s0_gt > 0.0 && m_step > m_cur {
                let scale = (m_cur - m_step).exp();
                s0_gt *= scale;
                for v in &mut s1_gt {
                    *v *= scale;
                }
            }
            m_cur = m_step;

            let m_t = grp.event_rows.len();
            let mut w_t = 0.0_f64;
            let mut d0 = 0.0_f64;
            let mut d1 = vec![0.0_f64; p];
            for &r in &grp.event_rows {
                let wi = w_bar[r];
                w_t += wi;
                let ew = wi * (eta[r] - m_cur).exp();
                d0 += ew;
                for a in 0..p {
                    d1[a] += ew * x_tilde[(r, a)];
                }
            }

            let (n_sub, w_bar_t) = match tie_method {
                SurveyCoxTieMethod::Efron => (m_t, w_t / (m_t as f64)),
                SurveyCoxTieMethod::Breslow => (1usize, w_t),
            };

            let mut dh_full = 0.0_f64;
            let mut dm_full = vec![0.0_f64; p];
            let mut dh_self = 0.0_f64;
            let mut dm_self = vec![0.0_f64; p];
            let mut x_avg = vec![0.0_f64; p];

            for ell in 0..n_sub {
                let alpha_ell = match tie_method {
                    SurveyCoxTieMethod::Efron => ((m_t - ell) as f64) / (m_t as f64),
                    SurveyCoxTieMethod::Breslow => 1.0,
                };
                let s0_l = s0_gt + alpha_ell * d0;
                let inv_s0 = 1.0 / s0_l;
                let inc_full = w_bar_t * inv_s0;
                let inc_self = alpha_ell * inc_full;
                dh_full += inc_full;
                dh_self += inc_self;
                for a in 0..p {
                    let xb = (s1_gt[a] + alpha_ell * d1[a]) * inv_s0;
                    dm_full[a] += inc_full * xb;
                    dm_self[a] += inc_self * xb;
                    x_avg[a] += xb;
                }
            }
            let inv_nsub = 1.0 / (n_sub as f64);
            for v in &mut x_avg {
                *v *= inv_nsub;
            }

            step_data.push(CoxStepData {
                has_event: true,
                m_t: m_cur,
                dh_full,
                dm_full,
                dh_self,
                dm_self,
                x_avg,
            });

            s0_gt += d0;
            for a in 0..p {
                s1_gt[a] += d1[a];
            }
        }
        step_data.reverse();

        // Forward pass accumulating true H = exp(-m_ref) * h_acc, M = exp(-m_ref) * m_acc.
        // Because every subject i in risk set at t_k <= T_i satisfies eta_i <= m_{t_k},
        // we have eta_i <= m_ref ALWAYS => exp(eta_i - m_ref) <= 1.0 (zero overflow!).
        let mut has_prev = false;
        let mut m_ref = 0.0_f64;
        let mut h_acc = 0.0_f64;
        let mut m_acc = vec![0.0_f64; p];

        for (grp, step) in groups.iter().zip(step_data.iter()) {
            let CoxStepData {
                has_event,
                m_t,
                dh_full,
                dm_full,
                dh_self,
                dm_self,
                x_avg,
            } = step;

            // Event rows at time t use H(t^-) + dH_self and M(t^-) + dM_self.
            if *has_event {
                let (m_ev, h_ev, m_ev_vec) = if !has_prev {
                    (*m_t, *dh_self, dm_self.clone())
                } else {
                    let m_new = m_ref.min(*m_t);
                    let sc_prev = (m_new - m_ref).exp();
                    let sc_cur = (m_new - *m_t).exp();
                    let h_tot = sc_prev * h_acc + sc_cur * (*dh_self);
                    let mut mv = vec![0.0_f64; p];
                    for a in 0..p {
                        mv[a] = sc_prev * m_acc[a] + sc_cur * dm_self[a];
                    }
                    (m_new, h_tot, mv)
                };

                for &r in &grp.event_rows {
                    let ef = (eta[r] - m_ev).exp();
                    for a in 0..p {
                        u_mat[(r, a)] = (x_tilde[(r, a)] - x_avg[a])
                            - ef * (h_ev * x_tilde[(r, a)] - m_ev_vec[a]);
                    }
                }

                // Advance cumulative H(t) and M(t) by full step at time t.
                if !has_prev {
                    has_prev = true;
                    m_ref = *m_t;
                    h_acc = *dh_full;
                    m_acc.copy_from_slice(dm_full);
                } else {
                    let m_new = m_ref.min(*m_t);
                    let sc_prev = (m_new - m_ref).exp();
                    let sc_cur = (m_new - *m_t).exp();
                    h_acc = sc_prev * h_acc + sc_cur * (*dh_full);
                    for a in 0..p {
                        m_acc[a] = sc_prev * m_acc[a] + sc_cur * dm_full[a];
                    }
                    m_ref = m_new;
                }
            }

            // Censored rows at time t use H(t) and M(t) (including full step if t had events).
            if has_prev {
                for &r in &grp.censored_rows {
                    let ef = (eta[r] - m_ref).exp();
                    for a in 0..p {
                        u_mat[(r, a)] = -ef * (h_acc * x_tilde[(r, a)] - m_acc[a]);
                    }
                }
            }
        }
    }

    Ok(u_mat)
}

/// Fit a complex-survey Cox Proportional Hazards model (Binder 1992 / Lin 2000) with weighted
/// Efron or Breslow partial likelihood and exact score-residual Taylor sandwich covariance.
///
/// # Errors
///
/// Returns [`SoError`] on dimension mismatch, non-finite inputs, zero events, singular
/// information matrix, Newton–Raphson failure, or lonely-PSU error.
pub fn svy_coxph(
    design: &SurveyDesign,
    x: MatRef<'_, f64>,
    time: &[f64],
    event: &[bool],
    config: &SurveyCoxConfig,
) -> SoResult<SurveyCoxPhFit> {
    let n = design.n_obs();
    let p = x.ncols();
    if x.nrows() != n || time.len() != n || event.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "svy_coxph inputs".to_owned(),
            expected: n,
            actual: x.nrows().min(time.len()).min(event.len()),
        });
    }
    if p == 0 {
        return Err(SoError::InvalidInput(
            "svy_coxph requires at least 1 covariate column".to_owned(),
        ));
    }
    validate_finite_mat("x", x)?;
    validate_finite_slice("time", time)?;
    validate_alpha(config.alpha)?;
    if config.max_iter == 0 || !config.tol.is_finite() || config.tol <= 0.0 {
        return Err(SoError::InvalidInput(
            "svy_coxph requires max_iter >= 1 and finite positive tol".to_owned(),
        ));
    }
    if let Some(ref st) = config.strata
        && st.len() != n
    {
        return Err(SoError::DimensionMismatch {
            context: "svy_coxph strata".to_owned(),
            expected: n,
            actual: st.len(),
        });
    }
    if let Some(ref off) = config.offset {
        if off.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "svy_coxph offset".to_owned(),
                expected: n,
                actual: off.len(),
            });
        }
        validate_finite_slice("offset", off)?;
    }

    let col_names = resolve_names(config.col_names.clone(), p, "x")?;
    let w = design.weights();
    let mask = design.domain_mask();

    let active: Vec<usize> = (0..n).filter(|&i| mask[i] && w[i] > 0.0).collect();
    let n_act = active.len();
    if n_act == 0 {
        return Err(SoError::InsufficientObservations {
            context: "svy_coxph active domain observations".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let n_events = active.iter().filter(|&&i| event[i]).count();
    if n_events == 0 {
        return Err(SoError::InsufficientObservations {
            context: "svy_coxph requires at least 1 uncensored event".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    let w_sum: f64 = active.iter().map(|&i| w[i]).sum();
    let w_scale = (n_act as f64) / w_sum;
    let w_bar: Vec<f64> = active.iter().map(|&i| w[i] * w_scale).collect();
    let off_act: Vec<f64> = match &config.offset {
        Some(off) => active.iter().map(|&i| off[i]).collect(),
        None => vec![0.0_f64; n_act],
    };

    // Weighted covariate centering x_tilde = x - x_bar_w.
    let mut x_center = vec![0.0_f64; p];
    let inv_n_act = 1.0 / (n_act as f64);
    for (r, &i) in active.iter().enumerate() {
        let wi = w_bar[r];
        for c in 0..p {
            x_center[c] += wi * x[(i, c)];
        }
    }
    for v in &mut x_center {
        *v *= inv_n_act;
    }
    let x_tilde = Mat::from_fn(n_act, p, |r, c| x[(active[r], c)] - x_center[c]);

    // Group active rows by Cox stratum -> ascending distinct times -> (censored, events).
    let mut by_stratum: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (r, &orig_i) in active.iter().enumerate() {
        let st = config.strata.as_ref().map_or(0usize, |s| s[orig_i]);
        by_stratum.entry(st).or_default().push(r);
    }

    let mut strata_groups: Vec<Vec<CoxTimeGroup>> = Vec::with_capacity(by_stratum.len());
    for (_, mut rows) in by_stratum {
        rows.sort_by(|&a, &b| {
            time[active[a]]
                .total_cmp(&time[active[b]])
                .then_with(|| a.cmp(&b))
        });
        let mut groups: Vec<CoxTimeGroup> = Vec::new();
        let mut idx = 0usize;
        while idx < rows.len() {
            let t_cur = time[active[rows[idx]]];
            let mut cens = Vec::new();
            let mut evs = Vec::new();
            while idx < rows.len() && time[active[rows[idx]]] == t_cur {
                let r = rows[idx];
                if event[active[r]] {
                    evs.push(r);
                } else {
                    cens.push(r);
                }
                idx += 1;
            }
            groups.push(CoxTimeGroup {
                censored_rows: cens,
                event_rows: evs,
            });
        }
        strata_groups.push(groups);
    }

    // Newton-Raphson with backtracking step-halving starting from beta = 0.
    let mut beta = vec![0.0_f64; p];
    let (null_ll, mut grad, mut info) = cox_eval_ll_grad_info(
        &strata_groups,
        &x_tilde,
        &w_bar,
        &off_act,
        &beta,
        config.tie_method,
    )?;
    let mut ll = null_ll;
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..config.max_iter {
        iterations = iter + 1;
        let grad_inf = grad.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
        if grad_inf <= config.tol * (n_act as f64).max(1.0) && iter > 0 {
            converged = true;
            break;
        }

        let g_col = col_ref_from_slice(&grad);
        let step = if let Ok(chol) = EquilibratedCholesky::factor_strict(info.as_ref(), "svy_coxph")
            && let Ok(sol) = chol.solve(g_col)
        {
            sol.as_slice().to_vec()
        } else {
            let qr = ColPivQrSolver::factor_equilibrated(info.as_ref())?;
            qr.solve_ls(g_col)?.as_slice().to_vec()
        };

        let step_inf = step.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
        let beta_inf = beta.iter().fold(1.0_f64, |a, &v| a.max(v.abs()));

        let mut alpha_step = 1.0_f64;
        let mut accepted = false;
        let mut beta_try = vec![0.0_f64; p];
        for _bt in 0..40 {
            for c in 0..p {
                beta_try[c] = beta[c] + alpha_step * step[c];
            }
            if let Ok((ll_try, g_try, i_try)) = cox_eval_ll_grad_info(
                &strata_groups,
                &x_tilde,
                &w_bar,
                &off_act,
                &beta_try,
                config.tie_method,
            ) && ll_try.is_finite()
                && ll_try >= ll - 1e-12 * (1.0 + ll.abs())
            {
                beta.copy_from_slice(&beta_try);
                ll = ll_try;
                grad = g_try;
                info = i_try;
                accepted = true;
                break;
            }
            alpha_step *= 0.5;
        }

        if !accepted {
            break;
        }
        if alpha_step * step_inf <= config.tol * beta_inf {
            converged = true;
            break;
        }
    }

    // Invert observed information I_{w_bar}(beta_hat).
    let mut naive_vcov =
        if let Ok(chol) = EquilibratedCholesky::factor_strict(info.as_ref(), "svy_coxph info") {
            chol.inverse()?
        } else {
            let qr = ColPivQrSolver::factor_equilibrated(info.as_ref())?;
            qr.xtx_pinv()?
        };
    symmetrize(&mut naive_vcov)?;

    // Exact score residuals u_i(beta_hat) and root-aligned weighted dfbeta scores.
    let u_mat = cox_score_residuals(
        &strata_groups,
        &x_tilde,
        &w_bar,
        &off_act,
        &beta,
        config.tie_method,
    )?;
    let u_inv = mat_mul(u_mat.as_ref(), naive_vcov.as_ref())?;
    let mut scores = Mat::zeros(n, p);
    for (r, &orig_i) in active.iter().enumerate() {
        let wi = w_bar[r];
        for c in 0..p {
            scores[(orig_i, c)] = wi * u_inv[(r, c)];
        }
    }

    let vcov = design.taylor_vcov(scores.as_ref())?;
    let z_crit = norm_ppf(1.0 - 0.5 * config.alpha);
    let level = 1.0 - config.alpha;
    let mut std_errors = Vec::with_capacity(p);
    let mut z_values = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    let mut conf_int = Vec::with_capacity(p);
    let mut hazard_ratios = Vec::with_capacity(p);

    for j in 0..p {
        let bj = beta[j];
        let se = vcov[(j, j)].max(0.0).sqrt();
        let zv = if se > 0.0 {
            bj / se
        } else if bj == 0.0 {
            0.0
        } else {
            f64::INFINITY.copysign(bj)
        };
        let pv = if zv.is_finite() {
            (2.0 * norm_sf(zv.abs())).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let half = z_crit * se;
        std_errors.push(se);
        z_values.push(zv);
        p_values.push(pv);
        conf_int.push(ConfInt::new(bj - half, bj + half, level)?);
        hazard_ratios.push(bj.exp());
    }

    Ok(SurveyCoxPhFit {
        coefficients: beta,
        hazard_ratios,
        vcov,
        naive_vcov,
        std_errors,
        z_values,
        p_values,
        conf_int,
        log_partial_likelihood: ll,
        null_log_partial_likelihood: null_ll,
        converged,
        iterations,
        n_obs: n_act,
        n_events,
        df: design.degf(),
        alpha: config.alpha,
        tie_method: config.tie_method,
        col_names,
        x_center,
        scores,
    })
}

impl SurveyCoxPhFit {
    /// Predict centered linear predictor $(X_{\text{new}} - \bar{x}_{\bar{w}}) \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_linear(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let p = self.coefficients.len();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "SurveyCoxPhFit::predict_linear columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let raw = mat_vec_mul(x_new, &self.coefficients)?;
        let center_dot: f64 = self
            .x_center
            .iter()
            .zip(self.coefficients.iter())
            .map(|(&xc, &b)| xc * b)
            .sum();
        Ok(raw.into_iter().map(|v| v - center_dot).collect())
    }

    /// Predict relative hazard $\exp((X_{\text{new}} - \bar{x}_{\bar{w}}) \hat{\beta})$.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::predict_linear`].
    pub fn predict_risk(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let lp = self.predict_linear(x_new)?;
        Ok(lp.into_iter().map(f64::exp).collect())
    }

    /// Export coefficient `index` as a composable [`so_infer::Estimate`] aligned to `sample`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `index` is out of bounds or `sample` length mismatches root rows.
    pub fn to_estimate(&self, sample: &Sample, index: usize) -> SoResult<Estimate> {
        if index >= self.coefficients.len() {
            return Err(SoError::InvalidInput(format!(
                "SurveyCoxPhFit::to_estimate: index {index} out of bounds for len {}",
                self.coefficients.len()
            )));
        }
        let n = self.scores.nrows();
        if sample.n_units() != n {
            return Err(SoError::DimensionMismatch {
                context: "SurveyCoxPhFit::to_estimate sample".to_owned(),
                expected: n,
                actual: sample.n_units(),
            });
        }
        let col: Vec<f64> = (0..n).map(|i| self.scores[(i, index)]).collect();
        Estimate::from_contributions(
            &sample.rows(),
            self.coefficients[index],
            &col,
            self.col_names[index].clone(),
        )
    }

    /// Export all $p$ coefficients as a composable [`so_infer::EstimateVec`] aligned to `sample`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::to_estimate`] or [`EstimateVec::new`].
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        let mut ests = Vec::with_capacity(self.coefficients.len());
        for j in 0..self.coefficients.len() {
            ests.push(self.to_estimate(sample, j)?);
        }
        EstimateVec::new(ests)?.with_names(self.col_names.clone())
    }

    /// Format this survey Cox PH fit as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        build_summary(
            "Survey Cox Proportional Hazards (Binder/Lin)",
            vec![
                ("Active N".to_owned(), self.n_obs.to_string()),
                ("Events".to_owned(), self.n_events.to_string()),
                ("Design df".to_owned(), self.df.to_string()),
                ("Ties".to_owned(), format!("{:?}", self.tie_method)),
                (
                    "Log partial lik".to_owned(),
                    format!("{:.4}", self.log_partial_likelihood),
                ),
            ],
            &SummaryInput {
                names: &self.col_names,
                estimates: &self.coefficients,
                std_errors: &self.std_errors,
                statistics: &self.z_values,
                p_values: &self.p_values,
                conf_int: &self.conf_int,
            },
            Vec::new(),
        )
    }
}

impl Predictable<MatRef<'_, f64>> for SurveyCoxPhFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        self.predict_risk(*input)
    }
}

impl TabularFit for SurveyCoxPhFit {
    fn model_label(&self) -> String {
        "SurveyCoxPH".to_owned()
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        (0..self.coefficients.len())
            .map(|j| CoefficientRow {
                name: self.col_names[j].clone(),
                estimate: self.coefficients[j],
                std_error: self.std_errors[j],
                statistic: self.z_values[j],
                p_value: self.p_values[j],
                conf_int: self.conf_int[j],
            })
            .collect()
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::HC0
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.coefficients.len() as f64,
            df_resid: self.df as f64,
            log_likelihood: Some(self.log_partial_likelihood),
            aic: None,
            bic: None,
            r_squared: None,
            adj_r_squared: None,
            converged: self.converged,
            iterations: self.iterations,
            weight_kind: WeightKind::Sampling,
            n_raw: Some(self.scores.nrows()),
            n_active: Some(self.n_obs),
            n_eff: Some(self.n_obs as f64),
        }
    }
}

impl PostEstimable for SurveyCoxPhFit {
    fn param_names(&self) -> &[String] {
        &self.col_names
    }

    fn param_values(&self) -> &[f64] {
        &self.coefficients
    }

    fn param_std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.vcov.as_ref()))
    }

    fn residual_df(&self) -> Option<f64> {
        None
    }
}
