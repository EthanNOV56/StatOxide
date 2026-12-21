//! Competing risks survival analysis: non-parametric Aalen–Johansen Cumulative Incidence
//! Function (CIF) with exact variance and log-log CIs, and Fine & Gray (1999) proportional
//! subdistribution hazard regression with $O(n p^2)$ factorized IPCW partial likelihood and
//! exact censoring-corrected sandwich covariance (matching R `cmprsk::cuminc` / `cmprsk::crr`
//! and `lifelines::AalenJohansenFitter`).

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfInt, HypothesisTest, SoError, SoResult, SummaryTable, validate_finite_slice,
    validate_non_negative, validate_positive,
};
use so_linalg::{
    Mat, MatRef, accurate_mean_and_residuals, dot, inf_norm, mat_mul, mat_ref_row_major,
    mat_vec_mul, mat_vec_mul_into, mirror_lower_to_upper_in_place, syr_into, validate_finite_mat,
};
use so_special::NeumaierSum;

use crate::cox::run_penalized_newton;
use crate::metrics::fit_censoring_km;
use crate::utils::{
    SummarySpec, build_summary_table, build_wald_inference, chisq_sf, compute_centered_col_scales,
    invert_info_matrix, invert_penalized_cox_fisher, quad_form, resolve_col_names, serde_mat,
    std_errors_from_vcov, symmetrize, validate_alpha, validate_durations, z_critical,
};

// ============================================================================
// 1. Aalen–Johansen Non-Parametric Cumulative Incidence Function (CIF)
// ============================================================================

/// Non-parametric Aalen–Johansen Cumulative Incidence Function estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct AalenJohansen;

/// Fitted Aalen–Johansen Cumulative Incidence Function $\hat{F}_k(t)$ for a target cause $k \ge 1$.
///
/// Event types are encoded as `0` = right-censored and `k >= 1` = failure from cause `k`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AalenJohansenFit {
    /// Target failure cause code ($k \ge 1$).
    pub target_cause: usize,
    /// Sorted unique observed event/censoring times $t_1 < t_2 < \dots < t_m$.
    pub timeline: Vec<f64>,
    /// Number of subjects at risk $n_j$ immediately before $t_j$.
    pub n_at_risk: Vec<f64>,
    /// Number of target-cause events $d_{kj}$ at $t_j$.
    pub n_target_events: Vec<f64>,
    /// Number of competing-cause events $d_{-k, j}$ at $t_j$.
    pub n_competing_events: Vec<f64>,
    /// Number of right-censored observations $c_j$ at $t_j$.
    pub n_censored: Vec<f64>,
    /// Overall all-cause Kaplan–Meier survival $\hat{S}(t_j)$.
    pub overall_survival: Vec<f64>,
    /// Aalen–Johansen cumulative incidence $\hat{F}_k(t_j) = \sum_{l \le j} \hat{S}(t_l^-) \frac{d_{kl}}{n_l}$.
    pub cif: Vec<f64>,
    /// Exact Aalen–Johansen variance $\widehat{\mathrm{Var}}(\hat{F}_k(t_j))$.
    pub variance: Vec<f64>,
    /// Standard error $\sqrt{\widehat{\mathrm{Var}}(\hat{F}_k(t_j))}$.
    pub std_error: Vec<f64>,
    /// Lower complementary log-log confidence bound for $\hat{F}_k(t_j)$ in $[0, 1]$.
    pub ci_lower: Vec<f64>,
    /// Upper complementary log-log confidence bound for $\hat{F}_k(t_j)$ in $[0, 1]$.
    pub ci_upper: Vec<f64>,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Total number of observations $n$.
    pub n_obs: usize,
}

impl AalenJohansen {
    /// Fit the non-parametric Aalen–Johansen Cumulative Incidence Function for `target_cause >= 1`.
    ///
    /// Event coding in `event_types`: `0` denotes right-censoring; any positive integer `k >= 1`
    /// denotes failure from cause `k`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid durations, mismatched lengths, `target_cause == 0`,
    /// or invalid `alpha`.
    pub fn fit(
        durations: &[f64],
        event_types: &[usize],
        target_cause: usize,
        alpha: f64,
    ) -> SoResult<AalenJohansenFit> {
        validate_durations("durations", durations, false)?;
        validate_alpha(alpha)?;
        let n = durations.len();
        if event_types.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "event_types".to_owned(),
                expected: n,
                actual: event_types.len(),
            });
        }
        if target_cause == 0 {
            return Err(SoError::InvalidInput(
                "AalenJohansen target_cause must be >= 1 (0 is reserved for censoring)".to_owned(),
            ));
        }

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| durations[a].total_cmp(&durations[b]));

        let mut timeline = Vec::new();
        let mut n_target = Vec::new();
        let mut n_comp = Vec::new();
        let mut n_cens = Vec::new();

        let mut pos = 0usize;
        while pos < n {
            let t = durations[order[pos]];
            let mut dk = 0.0_f64;
            let mut dc = 0.0_f64;
            let mut cen = 0.0_f64;
            while pos < n && durations[order[pos]] == t {
                let ev = event_types[order[pos]];
                if ev == 0 {
                    cen += 1.0;
                } else if ev == target_cause {
                    dk += 1.0;
                } else {
                    dc += 1.0;
                }
                pos += 1;
            }
            timeline.push(t);
            n_target.push(dk);
            n_comp.push(dc);
            n_cens.push(cen);
        }

        let m = timeline.len();
        let mut n_at_risk = vec![0.0_f64; m];
        let mut risk_acc = 0.0_f64;
        for j in (0..m).rev() {
            risk_acc += n_target[j] + n_comp[j] + n_cens[j];
            n_at_risk[j] = risk_acc;
        }

        let mut overall_survival = Vec::with_capacity(m);
        let mut cif = Vec::with_capacity(m);
        let mut variance = Vec::with_capacity(m);
        let mut std_error = Vec::with_capacity(m);
        let mut ci_lower = Vec::with_capacity(m);
        let mut ci_upper = Vec::with_capacity(m);

        // Exact O(m) single-pass Aalen–Johansen variance via completed-square recurrence
        // (algebraically identical to Aalen 1978 / Klein–Moeschberger eq. 4.5.3).
        //
        // Writing 1 - S_j = F_j + F_{c,j} transforms each 0 < d_l < n_l summand into
        //   v_l(j) = c_{bin,l} + w_l (S_j + xi_{j,l})^2,
        // where c_{bin,l} = (S_l^-)^2 d_{kl} d_{cl} / (n_l^2 d_l) >= 0,
        // w_l = d_l / (n_l (n_l - d_l)) > 0, and xi_{j,l} = (F_{c,j} - F_{c,l}) - (d_{cl}/d_l) S_l.
        // Because xi_{j,l} = xi_{j-1,l} + Delta_{c,j} with Delta_{c,j} = S_j^- d_{cj} / n_j,
        // four Neumaier accumulators (B_j, W_j, M_j, V_j) update in O(1) per time step and
        // reduce with zero subtractions to Greenwood variance S_j^2 W_j when d_{cl} == 0.
        let z = z_critical(alpha);
        let mut s_curr = 1.0_f64;
        let mut cif_acc = NeumaierSum::new();
        let mut b_acc = NeumaierSum::new();
        let mut w_acc = NeumaierSum::new();
        let mut m_acc = NeumaierSum::new();
        let mut v_acc = NeumaierSum::new();

        for j in 0..m {
            let s_prev = s_curr;
            let nj = n_at_risk[j];
            let dkj = n_target[j];
            let dcj = n_comp[j];
            let dj = dkj + dcj;
            if dkj > 0.0 && nj > 0.0 {
                cif_acc.add(s_prev * (dkj / nj));
            }
            if dj > 0.0 && nj > 0.0 {
                s_curr = if dj >= nj {
                    0.0
                } else {
                    (s_curr * (1.0 - dj / nj)).clamp(0.0, 1.0)
                };
            }
            let fk_t = cif_acc.sum().clamp(0.0, 1.0);
            overall_survival.push(s_curr);
            cif.push(fk_t);

            if dcj > 0.0 && nj > 0.0 {
                let delta_c = s_prev * (dcj / nj);
                if delta_c > 0.0 {
                    let m_prev = m_acc.sum();
                    let w_prev = w_acc.sum();
                    v_acc.add(2.0 * delta_c * m_prev + (delta_c * delta_c) * w_prev);
                    m_acc.add(delta_c * w_prev);
                }
            }

            if dj > 0.0 && dj < nj {
                let c_bin = (s_prev * s_prev) * (dkj / nj) * (dcj / dj) / nj;
                let wj = dj / (nj * (nj - dj));
                let xi_jj = -(dcj / dj) * s_curr;
                b_acc.add(c_bin);
                w_acc.add(wj);
                m_acc.add(wj * xi_jj);
                v_acc.add(wj * xi_jj * xi_jj);
            } else if dj >= nj && nj > 0.0 {
                let h_k = dkj / nj;
                b_acc.add((s_prev * s_prev) * h_k * (1.0 - h_k).max(0.0) / nj);
            }

            let var_j = if fk_t == 0.0 {
                0.0
            } else {
                let quad =
                    ((s_curr * s_curr) * w_acc.sum() + v_acc.sum() + 2.0 * s_curr * m_acc.sum())
                        .max(0.0);
                b_acc.sum() + quad
            };
            let se_j = var_j.sqrt();
            let (lo, hi) = cif_loglog_ci(fk_t, se_j, z);

            variance.push(var_j);
            std_error.push(se_j);
            ci_lower.push(lo);
            ci_upper.push(hi);
        }

        Ok(AalenJohansenFit {
            target_cause,
            timeline,
            n_at_risk,
            n_target_events: n_target,
            n_competing_events: n_comp,
            n_censored: n_cens,
            overall_survival,
            cif,
            variance,
            std_error,
            ci_lower,
            ci_upper,
            alpha,
            n_obs: n,
        })
    }
}

fn cif_loglog_ci(fk: f64, se: f64, z: f64) -> (f64, f64) {
    if fk <= 0.0 {
        return (0.0, 0.0);
    }
    if fk >= 1.0 {
        return (1.0, 1.0);
    }
    if se <= 0.0 || !se.is_finite() {
        return (fk, fk);
    }
    let s = 1.0 - fk;
    let log_s = (-fk).ln_1p();
    let neg_log_s = -log_s;
    if s <= 0.0 || neg_log_s <= 0.0 {
        return (fk, fk);
    }
    let se_ll = se / (s * neg_log_s);
    let s_lo = (log_s * (z * se_ll).exp()).exp().clamp(0.0, s);
    let s_hi = (log_s * (-z * se_ll).exp()).exp().clamp(s, 1.0);
    ((1.0 - s_hi).clamp(0.0, fk), (1.0 - s_lo).clamp(fk, 1.0))
}

impl AalenJohansenFit {
    /// Evaluate the right-continuous Cumulative Incidence Function $\hat{F}_k(t)$ at time `t`.
    ///
    /// Returns `0.0` for `t < timeline[0]`.
    #[must_use]
    pub fn cif_at(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let pos = self.timeline.partition_point(|&ti| ti <= t);
        if pos == 0 { 0.0 } else { self.cif[pos - 1] }
    }

    /// Evaluate the overall all-cause Kaplan–Meier survival $\hat{S}(t)$ at time `t`.
    #[must_use]
    pub fn overall_survival_at(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let pos = self.timeline.partition_point(|&ti| ti <= t);
        if pos == 0 {
            1.0
        } else {
            self.overall_survival[pos - 1]
        }
    }
}

// ============================================================================
// 2. Fine & Gray (1999) Proportional Subdistribution Hazard Regression
// ============================================================================

/// Configuration for [`FineGrayModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FineGrayConfig {
    /// Elastic-net penalty strength $\lambda \ge 0$ (default `0.0`).
    pub penalizer: f64,
    /// Elastic-net mixing parameter $\alpha_{\ell_1} \in [0, 1]$ (`0.0` = Ridge, `1.0` = Lasso).
    pub l1_ratio: f64,
    /// Maximum outer Newton iterations (default `100`).
    pub max_iter: usize,
    /// Convergence tolerance on parameter step / score norm (default `1e-9`).
    pub tol: f64,
    /// Significance level $\alpha \in (0, 1)$ for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Optional covariate column names.
    pub col_names: Option<Vec<String>>,
}

impl Default for FineGrayConfig {
    fn default() -> Self {
        Self {
            penalizer: 0.0,
            l1_ratio: 0.0,
            max_iter: 100,
            tol: 1e-9,
            alpha: 0.05,
            col_names: None,
        }
    }
}

impl FineGrayConfig {
    fn validate(&self) -> SoResult<()> {
        validate_alpha(self.alpha)?;
        validate_non_negative("FineGrayConfig::penalizer", self.penalizer)?;
        if !self.l1_ratio.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "FineGrayConfig::l1_ratio".to_owned(),
                index: 0,
            });
        }
        if !(0.0..=1.0).contains(&self.l1_ratio) {
            return Err(SoError::InvalidInput(format!(
                "FineGrayConfig::l1_ratio must lie in [0, 1], got {}",
                self.l1_ratio
            )));
        }
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "FineGrayConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("FineGrayConfig::tol", self.tol)?;
        Ok(())
    }
}

/// Fitted Fine & Gray (1999) subdistribution hazard regression model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FineGrayFit {
    /// Target failure cause code ($k \ge 1$).
    pub target_cause: usize,
    /// Estimated log subdistribution hazard ratios $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Subdistribution hazard ratios (SHRs) $\exp(\hat{\beta}_j)$.
    pub subdistribution_hazard_ratios: Vec<f64>,
    /// Fine & Gray (1999) censoring-corrected robust sandwich covariance $\widehat{V}_{\mathrm{FG}}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Naive inverse observed information $I(\hat{\beta})^{-1}$.
    #[serde(with = "serde_mat")]
    pub naive_vcov: Mat<f64>,
    /// Robust Fine & Gray standard errors $\sqrt{\operatorname{diag}(\widehat{V}_{\mathrm{FG}})}$.
    pub std_errors: Vec<f64>,
    /// Wald $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided Wald p-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals for $\beta_j$.
    pub conf_int: Vec<ConfInt>,
    /// Confidence intervals for subdistribution hazard ratios $\exp(\beta_j)$.
    pub shr_conf_int: Vec<ConfInt>,
    /// Maximized unpenalized subdistribution partial log-likelihood $\ell(\hat{\beta})$.
    pub log_partial_likelihood: f64,
    /// Null subdistribution partial log-likelihood $\ell(0)$.
    pub null_log_partial_likelihood: f64,
    /// Global likelihood-ratio test $2(\ell(\hat{\beta}) - \ell(0))$.
    pub lr_test: HypothesisTest,
    /// Global robust Wald test $\hat{\beta}^\top \widehat{V}_{\mathrm{FG}}^{-1} \hat{\beta}$.
    pub wald_test: HypothesisTest,
    /// Distinct target-cause event times in ascending order.
    pub baseline_times: Vec<f64>,
    /// Baseline subdistribution cumulative hazard $\hat{H}_{0,k}(t)$ at $x = 0$.
    pub baseline_subhazard: Vec<f64>,
    /// Centered baseline subdistribution cumulative hazard $\hat{H}_{0,k}^{\mathrm{centered}}(t)$ at $x = \bar{x}$.
    pub centered_baseline_subhazard: Vec<f64>,
    /// Sample covariate means $\bar{x}$ used for overflow-safe centering.
    pub x_mean: Vec<f64>,
    /// Covariate column names.
    pub col_names: Vec<String>,
    /// Total number of observations $n$.
    pub n_obs: usize,
    /// Number of target-cause events.
    pub n_target_events: usize,
    /// Number of competing-cause events.
    pub n_competing_events: usize,
    /// Number of right-censored observations.
    pub n_censored: usize,
    /// Whether the Newton solver converged cleanly.
    pub converged: bool,
    /// Outer Newton iterations executed.
    pub iterations: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
}

/// Fine & Gray (1999) proportional subdistribution hazard regression namespace.
#[derive(Debug, Clone, Copy, Default)]
pub struct FineGrayModel;

struct FineGrayPrepared {
    n: usize,
    p: usize,
    target_cause: usize,
    x_centered_rm: Vec<f64>,
    x_mean: Vec<f64>,
    durations: Vec<f64>,
    event_types: Vec<usize>,
    /// Left-continuous censoring survival $\hat{G}(T_i^-)$ for each subject `i`.
    g_left: Vec<f64>,
    /// All subject indices sorted **descending** by duration.
    all_desc: Vec<usize>,
    /// Competing-event subject indices sorted **ascending** by duration.
    comp_asc: Vec<usize>,
    /// Distinct target-cause event times in **ascending** order with event indices `(t_k, Vec<usize>)`.
    target_blocks_asc: Vec<(f64, Vec<usize>)>,
    /// $\hat{G}(t_k^-)$ at each target-cause event time $t_k$.
    g_at_target: Vec<f64>,
}

impl FineGrayPrepared {
    #[inline]
    fn row(&self, i: usize) -> &[f64] {
        let base = i * self.p;
        &self.x_centered_rm[base..(base + self.p)]
    }

    /// Factorized $O(n p^2)$ Fine & Gray (1999) partial log-likelihood, gradient, and observed info.
    ///
    /// Exploits $S^{(r)}(t_k) = A^{(r)}(t_k) + \hat{G}(t_k^-) B^{(r)}(t_k)$ where $A^{(r)}$ is a
    /// descending suffix sum over $T_i \ge t_k$ and $B^{(r)}$ is an ascending prefix sum over
    /// competing events $T_i < t_k$ weighted by $1 / \hat{G}(T_i^-)$.
    fn eval_ll_grad_info(
        &self,
        beta: &[f64],
        need_info: bool,
    ) -> SoResult<(f64, Vec<f64>, Mat<f64>)> {
        let p = self.p;
        let n = self.n;
        let k_ev = self.target_blocks_asc.len();

        let x_rm = mat_ref_row_major(&self.x_centered_rm, n, p)?;
        let mut eta = vec![0.0_f64; n];
        mat_vec_mul_into(x_rm, beta, &mut eta)?;
        let mut eta_shift = f64::NEG_INFINITY;
        for &lin in &eta {
            if !lin.is_finite() || lin.abs() > 500.0 {
                return Err(SoError::NumericalInstability(
                    "Fine-Gray linear predictor overflowed safe exp range".to_owned(),
                ));
            }
            eta_shift = eta_shift.max(lin);
        }

        // 1. Descending pass over all subjects to build A^{(0, 1, 2)}(t_k) for k = k_ev-1..0.
        let mut a0_arr = vec![0.0_f64; k_ev];
        let mut a1_arr = vec![vec![0.0_f64; p]; k_ev];
        let mut a2_arr = if need_info {
            vec![vec![0.0_f64; p * p]; k_ev]
        } else {
            Vec::new()
        };

        let mut cur_a0 = 0.0_f64;
        let mut cur_a1 = vec![0.0_f64; p];
        let mut cur_a2 = vec![0.0_f64; p * p];
        let mut ptr = 0usize;

        for k in (0..k_ev).rev() {
            let t_k = self.target_blocks_asc[k].0;
            while ptr < n {
                let i = self.all_desc[ptr];
                if self.durations[i] >= t_k {
                    let ri = (eta[i] - eta_shift).exp();
                    let xi = self.row(i);
                    cur_a0 += ri;
                    for a in 0..p {
                        let xia = xi[a];
                        cur_a1[a] += ri * xia;
                        if need_info {
                            let base = a * p;
                            for b in a..p {
                                cur_a2[base + b] += ri * xia * xi[b];
                            }
                        }
                    }
                    ptr += 1;
                } else {
                    break;
                }
            }
            a0_arr[k] = cur_a0;
            a1_arr[k].copy_from_slice(&cur_a1);
            if need_info {
                a2_arr[k].copy_from_slice(&cur_a2);
            }
        }

        // 2. Ascending pass over competing-event subjects to build B^{(0, 1, 2)}(t_k) and combine!
        let mut ll = 0.0_f64;
        let mut grad = vec![0.0_f64; p];
        let mut info = Mat::<f64>::zeros(p, p);

        let mut cur_b0 = 0.0_f64;
        let mut cur_b1 = vec![0.0_f64; p];
        let mut cur_b2 = vec![0.0_f64; p * p];
        let mut xbar = vec![0.0_f64; p];
        let mut c_ptr = 0usize;
        let n_comp = self.comp_asc.len();

        for k in 0..k_ev {
            let (t_k, ref ev_indices) = self.target_blocks_asc[k];
            while c_ptr < n_comp {
                let i = self.comp_asc[c_ptr];
                if self.durations[i] < t_k {
                    let inv_gi = 1.0 / self.g_left[i];
                    let ri = (eta[i] - eta_shift).exp() * inv_gi;
                    let xi = self.row(i);
                    cur_b0 += ri;
                    for a in 0..p {
                        let xia = xi[a];
                        cur_b1[a] += ri * xia;
                        if need_info {
                            let base = a * p;
                            for b in a..p {
                                cur_b2[base + b] += ri * xia * xi[b];
                            }
                        }
                    }
                    c_ptr += 1;
                } else {
                    break;
                }
            }

            let gk = self.g_at_target[k];
            let s0 = a0_arr[k] + gk * cur_b0;
            if s0 <= 0.0 || !s0.is_finite() {
                return Err(SoError::NumericalInstability(
                    "Fine-Gray risk-set denominator vanished".to_owned(),
                ));
            }

            let d_k = ev_indices.len() as f64;
            let mut e_d = 0.0_f64;
            for &i in ev_indices {
                e_d += eta[i] - eta_shift;
                let xi = self.row(i);
                for (a, &xia) in xi.iter().enumerate() {
                    grad[a] += xia;
                }
            }
            ll += e_d - d_k * s0.ln();

            for a in 0..p {
                let xba = (a1_arr[k][a] + gk * cur_b1[a]) / s0;
                xbar[a] = xba;
                grad[a] -= d_k * xba;
            }
            if need_info {
                for a in 0..p {
                    let base = a * p;
                    for b in a..p {
                        let s2_ab = a2_arr[k][base + b] + gk * cur_b2[base + b];
                        info[(b, a)] += d_k * (s2_ab / s0 - xbar[a] * xbar[b]);
                    }
                }
            }
        }

        if need_info {
            mirror_lower_to_upper_in_place(info.as_mut())?;
        }

        Ok((ll, grad, info))
    }
}

type FineGrayPostfit = (Vec<f64>, Vec<f64>, Vec<f64>, Mat<f64>);

/// Compute baseline subdistribution cumulative hazards and exact Fine & Gray (1999)
/// censoring-corrected sandwich variance $I^{-1} \bigl(\sum_i (\eta_i + \psi_i)(\eta_i + \psi_i)^\top\bigr) I^{-1}$
/// in $O(n p^2)$ time.
fn compute_fine_gray_postfit(
    prep: &FineGrayPrepared,
    beta: &[f64],
    inv_info: MatRef<'_, f64>,
) -> SoResult<FineGrayPostfit> {
    let n = prep.n;
    let p = prep.p;
    let k_ev = prep.target_blocks_asc.len();

    let x_rm = mat_ref_row_major(&prep.x_centered_rm, n, p)?;
    let mut eta = vec![0.0_f64; n];
    mat_vec_mul_into(x_rm, beta, &mut eta)?;
    let mean_linpred = dot(&prep.x_mean, beta)?;
    let uncenter_scale = (-mean_linpred).exp();

    // 1. Recompute S^{(0)}(t_k) and xbar(t_k) at beta_hat (without eta_shift so baseline scale is exact).
    let mut a0_arr = vec![0.0_f64; k_ev];
    let mut a1_arr = vec![vec![0.0_f64; p]; k_ev];
    let mut cur_a0 = 0.0_f64;
    let mut cur_a1 = vec![0.0_f64; p];
    let mut ptr = 0usize;
    for k in (0..k_ev).rev() {
        let t_k = prep.target_blocks_asc[k].0;
        while ptr < n {
            let i = prep.all_desc[ptr];
            if prep.durations[i] >= t_k {
                let ri = eta[i].exp();
                let xi = prep.row(i);
                cur_a0 += ri;
                for a in 0..p {
                    cur_a1[a] += ri * xi[a];
                }
                ptr += 1;
            } else {
                break;
            }
        }
        a0_arr[k] = cur_a0;
        a1_arr[k].copy_from_slice(&cur_a1);
    }

    let mut baseline_times = Vec::with_capacity(k_ev);
    let mut dh_arr = Vec::with_capacity(k_ev);
    let mut xbar_arr = Vec::with_capacity(k_ev);
    let mut centered_cum_h = Vec::with_capacity(k_ev);
    let mut uncentered_cum_h = Vec::with_capacity(k_ev);

    let mut cur_b0 = 0.0_f64;
    let mut cur_b1 = vec![0.0_f64; p];
    let mut c_ptr = 0usize;
    let n_comp = prep.comp_asc.len();
    let mut h_cum = 0.0_f64;

    for k in 0..k_ev {
        let (t_k, ref ev_indices) = prep.target_blocks_asc[k];
        while c_ptr < n_comp {
            let i = prep.comp_asc[c_ptr];
            if prep.durations[i] < t_k {
                let ri = eta[i].exp() / prep.g_left[i];
                let xi = prep.row(i);
                cur_b0 += ri;
                for a in 0..p {
                    cur_b1[a] += ri * xi[a];
                }
                c_ptr += 1;
            } else {
                break;
            }
        }
        let gk = prep.g_at_target[k];
        let s0 = a0_arr[k] + gk * cur_b0;
        let dh = (ev_indices.len() as f64) / s0;
        let mut xbar = vec![0.0_f64; p];
        for a in 0..p {
            xbar[a] = (a1_arr[k][a] + gk * cur_b1[a]) / s0;
        }
        h_cum += dh;
        baseline_times.push(t_k);
        dh_arr.push(dh);
        xbar_arr.push(xbar);
        centered_cum_h.push(h_cum);
        uncentered_cum_h.push(h_cum * uncenter_scale);
    }

    // 2. Prefix sums for T_i >= t_k and IPCW-weighted suffix sums for competing events T_i < t_k.
    let mut h_pref = vec![0.0_f64; k_ev + 1];
    let mut m_pref = vec![vec![0.0_f64; p]; k_ev + 1];
    for k in 0..k_ev {
        h_pref[k + 1] = h_pref[k] + dh_arr[k];
        for a in 0..p {
            m_pref[k + 1][a] = m_pref[k][a] + dh_arr[k] * xbar_arr[k][a];
        }
    }

    let mut gh_suff = vec![0.0_f64; k_ev + 1];
    let mut gm_suff = vec![vec![0.0_f64; p]; k_ev + 1];
    for k in (0..k_ev).rev() {
        let g_dh = prep.g_at_target[k] * dh_arr[k];
        gh_suff[k] = gh_suff[k + 1] + g_dh;
        for a in 0..p {
            gm_suff[k][a] = gm_suff[k + 1][a] + g_dh * xbar_arr[k][a];
        }
    }

    // 3. Direct score residuals eta_i for every subject i in O(n p).
    let mut total_score = vec![vec![0.0_f64; p]; n];
    for i in 0..n {
        let xi = prep.row(i);
        let risk_i = eta[i].exp();
        let k_le = baseline_times.partition_point(|&t| t <= prep.durations[i]);
        let mut h_i = h_pref[k_le];
        let mut m_i = m_pref[k_le].clone();

        let ev_i = prep.event_types[i];
        if ev_i != 0 && ev_i != prep.target_cause {
            let inv_gi = 1.0 / prep.g_left[i];
            h_i += gh_suff[k_le] * inv_gi;
            for a in 0..p {
                m_i[a] += gm_suff[k_le][a] * inv_gi;
            }
        }

        if ev_i == prep.target_cause {
            let k_ev_idx = k_le.saturating_sub(1);
            for a in 0..p {
                total_score[i][a] =
                    (xi[a] - xbar_arr[k_ev_idx][a]) - risk_i * (h_i * xi[a] - m_i[a]);
            }
        } else {
            for a in 0..p {
                total_score[i][a] = -risk_i * (h_i * xi[a] - m_i[a]);
            }
        }
    }

    // 4. Fine & Gray (1999) eq. (10) censoring-distribution IPCW adjustment psi_i in O(n p).
    let mut cens_times_raw: Vec<f64> = (0..n)
        .filter_map(|i| {
            if prep.event_types[i] == 0 {
                Some(prep.durations[i])
            } else {
                None
            }
        })
        .collect();
    if !cens_times_raw.is_empty() && !prep.comp_asc.is_empty() {
        cens_times_raw.sort_by(f64::total_cmp);
        let mut cens_times = Vec::new();
        let mut cens_counts = Vec::new();
        let mut pos = 0usize;
        while pos < cens_times_raw.len() {
            let u = cens_times_raw[pos];
            let start = pos;
            while pos < cens_times_raw.len() && cens_times_raw[pos] == u {
                pos += 1;
            }
            cens_times.push(u);
            cens_counts.push((pos - start) as f64);
        }

        let n_c = cens_times.len();
        // Compute at-risk counts pi(u_l) = #{i : T_i >= u_l} via descending sweep.
        let mut pi_arr = vec![0.0_f64; n_c];
        let mut r_ptr = 0usize;
        for l in (0..n_c).rev() {
            let u_l = cens_times[l];
            while r_ptr < n && prep.durations[prep.all_desc[r_ptr]] >= u_l {
                r_ptr += 1;
            }
            pi_arr[l] = r_ptr as f64;
        }

        // Sweep competing events ascending to form q(u_l) = -(Q0 P1 - P0 Q1) and cumulative integral.
        let mut q_arr = vec![vec![0.0_f64; p]; n_c];
        let mut psi_pref = vec![vec![0.0_f64; p]; n_c + 1];
        let mut p0 = 0.0_f64;
        let mut p1 = vec![0.0_f64; p];
        let mut comp_ptr = 0usize;

        for l in 0..n_c {
            let u_l = cens_times[l];
            while comp_ptr < n_comp {
                let m = prep.comp_asc[comp_ptr];
                if prep.durations[m] < u_l {
                    let rm = eta[m].exp() / prep.g_left[m];
                    let xm = prep.row(m);
                    p0 += rm;
                    for a in 0..p {
                        p1[a] += rm * xm[a];
                    }
                    comp_ptr += 1;
                } else {
                    break;
                }
            }
            let k_ge = baseline_times.partition_point(|&t| t < u_l);
            let q0 = gh_suff[k_ge];
            let q1 = &gm_suff[k_ge];
            let pi_l = pi_arr[l];
            let dc_l = cens_counts[l];

            for a in 0..p {
                let qa = -(q0 * p1[a] - p0 * q1[a]);
                q_arr[l][a] = qa;
                let inc = if pi_l > 0.0 {
                    (dc_l / (pi_l * pi_l)) * qa
                } else {
                    0.0
                };
                psi_pref[l + 1][a] = psi_pref[l][a] + inc;
            }
        }

        for i in 0..n {
            let l_le = cens_times.partition_point(|&u| u <= prep.durations[i]);
            for a in 0..p {
                total_score[i][a] -= psi_pref[l_le][a];
            }
            if prep.event_types[i] == 0 && l_le > 0 {
                let l_idx = l_le - 1;
                let pi_l = pi_arr[l_idx];
                if pi_l > 0.0 {
                    for a in 0..p {
                        total_score[i][a] += q_arr[l_idx][a] / pi_l;
                    }
                }
            }
        }
    }

    // 5. Assemble sandwich covariance V_FG = I^{-1} (sum_i u_i u_i^T) I^{-1}.
    let mut meat = Mat::<f64>::zeros(p, p);
    for u in &total_score {
        if let Err(err) = syr_into(1.0, meat.as_mut(), 1.0, u) {
            if matches!(err, SoError::NumericalInstability(_)) && inf_norm(u) <= 1e100 {
                for a in 0..p {
                    for b in a..p {
                        let v = u[a] * u[b];
                        meat[(a, b)] += v;
                        if a != b {
                            meat[(b, a)] += v;
                        }
                    }
                }
            } else {
                return Err(err);
            }
        }
    }
    let tmp = mat_mul(inv_info, meat.as_ref())?;
    let mut robust_vcov = mat_mul(tmp.as_ref(), inv_info)?;
    symmetrize(&mut robust_vcov)?;

    Ok((
        baseline_times,
        uncentered_cum_h,
        centered_cum_h,
        robust_vcov,
    ))
}

impl FineGrayModel {
    /// Fit a Fine & Gray (1999) proportional subdistribution hazard regression model for
    /// `target_cause >= 1` using IPCW censoring-distribution weights and exact censoring-corrected
    /// robust sandwich SEs (matching R `cmprsk::crr`).
    ///
    /// Event coding in `event_types`: `0` = right-censored, `k >= 1` = failure from cause `k`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, `target_cause == 0`, zero target-cause events,
    /// singular information matrix, or numerical instability.
    pub fn fit(
        x: MatRef<'_, f64>,
        durations: &[f64],
        event_types: &[usize],
        target_cause: usize,
        config: &FineGrayConfig,
    ) -> SoResult<FineGrayFit> {
        validate_durations("durations", durations, false)?;
        config.validate()?;
        let n = durations.len();
        let p = x.ncols();
        if event_types.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "event_types".to_owned(),
                expected: n,
                actual: event_types.len(),
            });
        }
        if x.nrows() != n {
            return Err(SoError::DimensionMismatch {
                context: "design matrix rows".to_owned(),
                expected: n,
                actual: x.nrows(),
            });
        }
        if p == 0 {
            return Err(SoError::InvalidInput(
                "FineGrayModel::fit requires at least one covariate column".to_owned(),
            ));
        }
        if target_cause == 0 {
            return Err(SoError::InvalidInput(
                "FineGrayModel target_cause must be >= 1 (0 is reserved for censoring)".to_owned(),
            ));
        }
        validate_finite_mat("x", x)?;
        let col_names = resolve_col_names(p, config.col_names.as_deref())?;

        let mut n_target = 0usize;
        let mut n_competing = 0usize;
        let mut n_censored = 0usize;
        for &e in event_types {
            if e == 0 {
                n_censored += 1;
            } else if e == target_cause {
                n_target += 1;
            } else {
                n_competing += 1;
            }
        }
        if n_target == 0 {
            return Err(SoError::InsufficientObservations {
                context: format!("FineGrayModel::fit (target_cause={target_cause} events)"),
                required: 1,
                actual: 0,
            });
        }

        // Fit censoring Kaplan-Meier G(t) = P(C > t) where any failure (e != 0) is uncensored for C.
        let any_failure: Vec<bool> = event_types.iter().map(|&e| e != 0).collect();
        let g_km = fit_censoring_km(durations, &any_failure)?;
        let g_left: Vec<f64> = durations
            .iter()
            .map(|&t| g_km.left_survival_at(t).max(1e-12))
            .collect();

        // Center covariates for overflow-safe linear predictor.
        let mut x_mean = vec![0.0_f64; p];
        let mut x_centered_rm = vec![0.0_f64; n * p];
        let mut col_buf = vec![0.0_f64; n];
        for (j, mean_slot) in x_mean.iter_mut().enumerate() {
            for (i, dst) in col_buf.iter_mut().enumerate() {
                *dst = x[(i, j)];
            }
            let parts = accurate_mean_and_residuals(&col_buf)?;
            *mean_slot = parts.mean;
            for (i, &r) in parts.residuals.iter().enumerate() {
                x_centered_rm[i * p + j] = r;
            }
        }
        let col_scales = if config.penalizer == 0.0 {
            compute_centered_col_scales(&x_centered_rm, n, p, None)?
        } else {
            vec![1.0_f64; p]
        };
        if config.penalizer == 0.0 {
            for i in 0..n {
                for (j, &sj) in col_scales.iter().enumerate() {
                    x_centered_rm[i * p + j] /= sj;
                }
            }
        }
        let x_mean_eq: Vec<f64> = x_mean
            .iter()
            .zip(col_scales.iter())
            .map(|(&m, &s)| m / s)
            .collect();

        let mut all_desc: Vec<usize> = (0..n).collect();
        all_desc.sort_by(|&a, &b| durations[b].total_cmp(&durations[a]));

        let mut comp_asc: Vec<usize> = (0..n)
            .filter(|&i| event_types[i] != 0 && event_types[i] != target_cause)
            .collect();
        comp_asc.sort_by(|&a, &b| durations[a].total_cmp(&durations[b]));

        let mut target_idx: Vec<usize> =
            (0..n).filter(|&i| event_types[i] == target_cause).collect();
        target_idx.sort_by(|&a, &b| durations[a].total_cmp(&durations[b]));

        let mut target_blocks_asc = Vec::new();
        let mut g_at_target = Vec::new();
        let mut pos = 0usize;
        while pos < target_idx.len() {
            let t = durations[target_idx[pos]];
            let mut block = Vec::new();
            while pos < target_idx.len() && durations[target_idx[pos]] == t {
                block.push(target_idx[pos]);
                pos += 1;
            }
            target_blocks_asc.push((t, block));
            g_at_target.push(g_km.left_survival_at(t).max(1e-12));
        }

        let prep = FineGrayPrepared {
            n,
            p,
            target_cause,
            x_centered_rm,
            x_mean: x_mean_eq,
            durations: durations.to_vec(),
            event_types: event_types.to_vec(),
            g_left,
            all_desc,
            comp_asc,
            target_blocks_asc,
            g_at_target,
        };

        let newton = run_penalized_newton(
            p,
            config.penalizer,
            config.l1_ratio,
            config.max_iter,
            config.tol,
            |b, need_info| prep.eval_ll_grad_info(b, need_info),
        )?;

        let naive_vcov_eq = invert_penalized_cox_fisher(
            newton.info_null.as_ref(),
            newton.info_final.as_ref(),
            &newton.beta,
            config.penalizer,
            config.l1_ratio,
            "FineGrayModel::fit",
        )?;
        if !newton.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "FineGrayModel Newton-Raphson".to_owned(),
                iterations: newton.iterations,
                detail: format!(
                    "Fine-Gray partial likelihood Newton-Raphson failed to converge within {} iterations",
                    config.max_iter
                ),
            });
        }
        let (baseline_times, baseline_subhazard, centered_baseline_subhazard, robust_vcov_eq) =
            compute_fine_gray_postfit(&prep, &newton.beta, naive_vcov_eq.as_ref())?;

        if config.penalizer == 0.0 {
            let std_errors_eq = std_errors_from_vcov(robust_vcov_eq.as_ref());
            let (_, _, conf_int_eq) =
                build_wald_inference(&newton.beta, &std_errors_eq, config.alpha)?;
            for (&b_eq, ci_eq) in newton.beta.iter().zip(conf_int_eq.iter()) {
                if !b_eq.exp().is_finite()
                    || !ci_eq.lower.exp().is_finite()
                    || !ci_eq.upper.exp().is_finite()
                {
                    return Err(SoError::NumericalInstability(
                        "FineGrayModel::fit: equilibrated subdistribution hazard ratio CI overflowed finite range (monotone likelihood / separation)".to_owned(),
                    ));
                }
            }
        }

        let beta_orig: Vec<f64> = newton
            .beta
            .iter()
            .zip(col_scales.iter())
            .map(|(&b, &sj)| b / sj)
            .collect();
        let mut naive_vcov = Mat::from_fn(p, p, |a, b| {
            (naive_vcov_eq[(a, b)] / col_scales[a]) / col_scales[b]
        });
        symmetrize(&mut naive_vcov)?;
        let mut robust_vcov = Mat::from_fn(p, p, |a, b| {
            (robust_vcov_eq[(a, b)] / col_scales[a]) / col_scales[b]
        });
        symmetrize(&mut robust_vcov)?;

        let std_errors = std_errors_from_vcov(robust_vcov.as_ref());
        let (z_values, p_values, conf_int) =
            build_wald_inference(&beta_orig, &std_errors, config.alpha)?;

        let shrs: Vec<f64> = beta_orig.iter().map(|&b| b.exp()).collect();
        let shr_conf_int: Vec<ConfInt> = conf_int
            .iter()
            .map(|ci| ConfInt {
                lower: ci.lower.exp(),
                upper: ci.upper.exp(),
                level: ci.level,
            })
            .collect();

        let df_p = p as f64;
        let lr_stat = (2.0 * (newton.ll_unpen - newton.ll_null)).max(0.0);
        let lr_test = HypothesisTest {
            test_name: "Fine-Gray Likelihood-Ratio test".to_owned(),
            statistic: lr_stat,
            p_value: chisq_sf(lr_stat, df_p)?,
            df: Some(df_p),
            alternative: Alternative::TwoSided,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        };
        let wald_stat = match invert_info_matrix(robust_vcov_eq.as_ref()) {
            Ok((v_inv, _)) => quad_form(&newton.beta, v_inv.as_ref())?.max(0.0),
            Err(_) => 0.0,
        };
        let wald_test = HypothesisTest {
            test_name: "Fine-Gray Robust Wald test".to_owned(),
            statistic: wald_stat,
            p_value: chisq_sf(wald_stat, df_p)?,
            df: Some(df_p),
            alternative: Alternative::TwoSided,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        };

        Ok(FineGrayFit {
            target_cause,
            coefficients: beta_orig,
            subdistribution_hazard_ratios: shrs,
            vcov: robust_vcov,
            naive_vcov,
            std_errors,
            z_values,
            p_values,
            conf_int,
            shr_conf_int,
            log_partial_likelihood: newton.ll_unpen,
            null_log_partial_likelihood: newton.ll_null,
            lr_test,
            wald_test,
            baseline_times,
            baseline_subhazard,
            centered_baseline_subhazard,
            x_mean,
            col_names,
            n_obs: n,
            n_target_events: n_target,
            n_competing_events: n_competing,
            n_censored,
            converged: newton.converged,
            iterations: newton.iterations,
            alpha: config.alpha,
        })
    }
}

impl FineGrayFit {
    /// Predict centered partial subdistribution hazard $\exp\bigl((x_i - \bar{x})^\top \hat{\beta}\bigr)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on mismatched dimensions or non-finite inputs.
    pub fn predict_partial_subhazard(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let p = self.coefficients.len();
        if x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "FineGrayFit::predict_partial_subhazard columns".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("x", x)?;
        let n = x.nrows();
        if n == 0 {
            return Ok(Vec::new());
        }
        let x_c = Mat::from_fn(n, p, |i, j| x[(i, j)] - self.x_mean[j]);
        let mut out = mat_vec_mul(x_c.as_ref(), &self.coefficients)?;
        for v in &mut out {
            *v = v.exp();
        }
        Ok(out)
    }

    /// Predict subject-specific Cumulative Incidence Function
    /// $\widehat{\mathrm{CIF}}_k(t_m \mid x_i) = 1 - \exp\bigl(-\hat{H}_{0,k}(t_m) e^{x_i^\top \hat{\beta}}\bigr)$,
    /// returning a `(x.nrows(), times.len())` matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on mismatched dimensions or non-finite inputs.
    pub fn predict_cif(&self, x: MatRef<'_, f64>, times: &[f64]) -> SoResult<Mat<f64>> {
        validate_finite_slice("times", times)?;
        let psh = self.predict_partial_subhazard(x)?;
        let n = x.nrows();
        let m = times.len();

        let h0_at_times: Vec<f64> = times
            .iter()
            .map(|&t| {
                let pos = self.baseline_times.partition_point(|&ti| ti <= t);
                if pos == 0 {
                    0.0
                } else {
                    self.centered_baseline_subhazard[pos - 1]
                }
            })
            .collect();

        let mut out = Mat::<f64>::zeros(n, m);
        for (i, &psh_i) in psh.iter().enumerate() {
            for (k, &h0) in h0_at_times.iter().enumerate() {
                out[(i, k)] = (-(-h0 * psh_i).exp_m1()).clamp(0.0, 1.0);
            }
        }
        Ok(out)
    }

    /// Build a formatted [`SummaryTable`] of fitted Fine–Gray subdistribution hazard parameters.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Target cause".to_owned(), format!("{}", self.target_cause)),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            (
                "Target / Competing / Censored".to_owned(),
                format!(
                    "{} / {} / {}",
                    self.n_target_events, self.n_competing_events, self.n_censored
                ),
            ),
            (
                "Partial log-likelihood".to_owned(),
                format!("{:.4}", self.log_partial_likelihood),
            ),
            (
                "LR test".to_owned(),
                format!(
                    "{:.4} (p = {:.4})",
                    self.lr_test.statistic, self.lr_test.p_value
                ),
            ),
            (
                "Robust Wald test".to_owned(),
                format!(
                    "{:.4} (p = {:.4})",
                    self.wald_test.statistic, self.wald_test.p_value
                ),
            ),
        ];
        build_summary_table(&SummarySpec {
            title: "Fine-Gray Subdistribution Hazard Results",
            metadata,
            col_names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            z_values: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
            notes: vec![
                "Standard errors: Fine & Gray (1999) IPCW-corrected sandwich variance".to_owned(),
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nonparametric::KaplanMeier;

    /// Standalone non-homologous O(m^2) textbook Aalen (1978) / Klein & Moeschberger (2003)
    /// eq. (4.5.3) three-term variance reference computed directly from event counts.
    fn textbook_eq_4_5_3_o_m2_variance(fit: &AalenJohansenFit) -> Vec<f64> {
        let m = fit.timeline.len();
        let mut s_left = Vec::with_capacity(m);
        let mut fk = Vec::with_capacity(m);
        let mut s_curr = 1.0_f64;
        let mut f_acc = 0.0_f64;
        for j in 0..m {
            let nj = fit.n_at_risk[j];
            let dkj = fit.n_target_events[j];
            let dj = dkj + fit.n_competing_events[j];
            s_left.push(s_curr);
            if dkj > 0.0 && nj > 0.0 {
                f_acc += s_curr * (dkj / nj);
            }
            if dj > 0.0 && nj > 0.0 {
                s_curr = if dj >= nj {
                    0.0
                } else {
                    (s_curr * (1.0 - dj / nj)).clamp(0.0, 1.0)
                };
            }
            fk.push(f_acc.clamp(0.0, 1.0));
        }

        let mut out = Vec::with_capacity(m);
        for j in 0..m {
            let fk_j = fk[j];
            let mut sum = 0.0_f64;
            for l in 0..=j {
                let nl = fit.n_at_risk[l];
                let dkl = fit.n_target_events[l];
                let dl = dkl + fit.n_competing_events[l];
                if dl <= 0.0 || nl <= 0.0 {
                    continue;
                }
                let sl = s_left[l];
                let t1 = (sl * sl) * dkl * (nl - dkl).max(0.0) / (nl * nl * nl);
                if dl < nl {
                    let df = fk_j - fk[l];
                    let t2 = -2.0 * df * sl * dkl / (nl * nl);
                    let t3 = df * df * dl / (nl * (nl - dl));
                    sum += t1 + t2 + t3;
                } else {
                    sum += t1;
                }
            }
            out.push(sum.max(0.0));
        }
        out
    }

    /// Standalone non-homologous O(m^2) unexpanded multinomial 3-square variance reference
    /// (avoids the right-tail cancellation of the raw eq. 4.5.3 expansion on rare competing causes).
    fn multinomial_o_m2_variance(fit: &AalenJohansenFit) -> Vec<f64> {
        let m = fit.timeline.len();
        let mut s_left = Vec::with_capacity(m);
        let mut s_curr = 1.0_f64;
        for j in 0..m {
            s_left.push(s_curr);
            let nj = fit.n_at_risk[j];
            let dj = fit.n_target_events[j] + fit.n_competing_events[j];
            if dj > 0.0 && nj > 0.0 {
                s_curr = if dj >= nj {
                    0.0
                } else {
                    (s_curr * (1.0 - dj / nj)).clamp(0.0, 1.0)
                };
            }
        }
        let mut out = Vec::with_capacity(m);
        for j in 0..m {
            let fk_j = fit.cif[j];
            let mut v_sum = NeumaierSum::new();
            for l in 0..=j {
                let nl = fit.n_at_risk[l];
                let dkl = fit.n_target_events[l];
                let dcl = fit.n_competing_events[l];
                let dl = dkl + dcl;
                if dl <= 0.0 || nl <= 0.0 {
                    continue;
                }
                let h_kl = dkl / nl;
                let h_cl = dcl / nl;
                let s_rem = (1.0 - dl / nl).max(0.0);
                let r_l = if dl < nl {
                    (fk_j - fit.cif[l]) / s_rem
                } else {
                    0.0
                };
                let a_l = s_left[l] - r_l;
                let b_l = -r_l;
                let m_bar = h_kl * a_l + h_cl * b_l;
                let da = a_l - m_bar;
                let db = b_l - m_bar;
                v_sum.add((h_kl * da * da + h_cl * db * db + s_rem * m_bar * m_bar) / nl);
            }
            out.push(v_sum.sum().max(0.0));
        }
        out
    }

    #[test]
    fn aalen_johansen_o_m_matches_textbook_o_m2_across_regimes() {
        // Deterministic LCG generator for reproducible synthetic competing-risk cohorts.
        let mut seed = 0x51a7_0001_u64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            seed
        };

        // 1. Untied N = 2,500 with 3 causes + right censoring, unsorted input order.
        let n = 2_500usize;
        let mut durations_untied = Vec::with_capacity(n);
        let mut events_untied = Vec::with_capacity(n);
        for i in 0..n {
            let r = next_u64();
            let u = ((r >> 11) as f64) / ((1_u64 << 53) as f64);
            durations_untied.push(0.01 + 100.0 * u + (i as f64) * 1e-7);
            let ev = match (r >> 3) % 10 {
                0..=3 => 1,
                4..=6 => 2,
                7 => 3,
                _ => 0,
            };
            events_untied.push(ev);
        }
        let fit_untied = AalenJohansen::fit(&durations_untied, &events_untied, 1, 0.05).unwrap();
        let ref_eq_untied = textbook_eq_4_5_3_o_m2_variance(&fit_untied);
        let ref_mn_untied = multinomial_o_m2_variance(&fit_untied);
        for j in 0..fit_untied.timeline.len() {
            let got = fit_untied.variance[j];
            let r_eq = ref_eq_untied[j];
            let r_mn = ref_mn_untied[j];
            let abs_eq = (got - r_eq).abs();
            let rel_eq = if r_eq > 1e-15 { abs_eq / r_eq } else { 0.0 };
            assert!(
                abs_eq <= 1e-14 && rel_eq <= 1e-12,
                "untied j={j}: got={got:e}, eq453={r_eq:e}, abs={abs_eq:e}, rel={rel_eq:e}"
            );
            let abs_mn = (got - r_mn).abs();
            let rel_mn = if r_mn > 1e-15 { abs_mn / r_mn } else { 0.0 };
            assert!(
                abs_mn <= 1e-14 && rel_mn <= 1e-12,
                "untied multinomial j={j}: got={got:e}, mn={r_mn:e}"
            );
            assert!((fit_untied.std_error[j] - got.sqrt()).abs() <= 1e-15);
        }

        // 2. Heavily tied N = 2,500 with pure-censoring intervals, zero-target prefix,
        //    and terminal simultaneous failure (d_j == n_j across both target and competing causes).
        let mut durations_tied = Vec::with_capacity(n);
        let mut events_tied = Vec::with_capacity(n);
        for i in 0..n {
            if i < 40 {
                // Pure censoring prefix (d_j == 0).
                durations_tied.push(1.0);
                events_tied.push(0);
            } else if i < 120 {
                // Competing-only prefix (d_kj == 0, F_k == 0 -> exact zero variance).
                durations_tied.push(2.0 + ((i % 4) as f64));
                events_tied.push(2);
            } else if i >= n - 25 {
                // Terminal simultaneous failure where all remaining 25 subjects fail (d_j == n_j).
                durations_tied.push(100.0);
                events_tied.push(if i % 3 == 0 { 1 } else { 2 });
            } else {
                let bin = (i % 45) + 6;
                durations_tied.push(bin as f64);
                // Insert pure-censoring bins at multiples of 11.
                if bin % 11 == 0 {
                    events_tied.push(0);
                } else {
                    let ev = match (next_u64() >> 5) % 5 {
                        0 | 1 => 1,
                        2 | 3 => 2,
                        _ => 0,
                    };
                    events_tied.push(ev);
                }
            }
        }
        let fit_tied = AalenJohansen::fit(&durations_tied, &events_tied, 1, 0.05).unwrap();
        let ref_eq_tied = textbook_eq_4_5_3_o_m2_variance(&fit_tied);
        let m_tied = fit_tied.timeline.len();
        // Zero-target prefix must have exact 0.0 variance and SE.
        for j in 0..m_tied {
            if fit_tied.cif[j] == 0.0 {
                assert_eq!(fit_tied.variance[j], 0.0);
                assert_eq!(fit_tied.std_error[j], 0.0);
            }
            let got = fit_tied.variance[j];
            let r = ref_eq_tied[j];
            let abs_err = (got - r).abs();
            let rel_err = if r > 1e-15 { abs_err / r } else { 0.0 };
            assert!(
                abs_err <= 1e-14 && rel_err <= 1e-12,
                "tied j={j}: got={got:e}, ref={r:e}, abs={abs_err:e}, rel={rel_err:e}"
            );
        }
        // Terminal bin must satisfy d_j == n_j and S(t_last) == 0.0.
        assert_eq!(fit_tied.overall_survival[m_tied - 1], 0.0);
        assert_eq!(
            fit_tied.n_target_events[m_tied - 1] + fit_tied.n_competing_events[m_tied - 1],
            fit_tied.n_at_risk[m_tied - 1]
        );

        // 3. Rare competing cause (p_c = 1e-4, 1 competing event out of N = 10,000 across
        //    500 distinct times) pushing S(t) into the right tail where naive expansion cancels.
        let n_rare = 10_000usize;
        let mut dur_rare = Vec::with_capacity(n_rare);
        let mut ev_rare = Vec::with_capacity(n_rare);
        for i in 0..n_rare {
            let t = ((i / 20) + 1) as f64;
            dur_rare.push(t);
            if i == 1_234 {
                ev_rare.push(2);
            } else if i % 25 == 0 {
                ev_rare.push(0);
            } else {
                ev_rare.push(1);
            }
        }
        let fit_rare = AalenJohansen::fit(&dur_rare, &ev_rare, 1, 0.05).unwrap();
        let ref_mn_rare = multinomial_o_m2_variance(&fit_rare);
        for j in 0..fit_rare.timeline.len() {
            let got = fit_rare.variance[j];
            let r = ref_mn_rare[j];
            let abs_err = (got - r).abs();
            let rel_err = if r > 1e-15 { abs_err / r } else { 0.0 };
            assert!(
                abs_err <= 1e-14 && rel_err <= 1e-12,
                "rare competing j={j}: got={got:e}, ref={r:e}, abs={abs_err:e}, rel={rel_err:e}"
            );
        }
    }

    #[test]
    fn aalen_johansen_single_cause_greenwood_uncensored_binomial_and_guards() {
        // 1. Single-cause (d_cl == 0) reduces identically to Kaplan–Meier Greenwood variance
        //    even deep into the right tail (N = 2,500) and at terminal d_j == n_j.
        let n = 2_500usize;
        let mut durations = Vec::with_capacity(n);
        let mut ev_aj = Vec::with_capacity(n);
        let mut ev_km = Vec::with_capacity(n);
        for i in 0..n {
            durations.push((i + 1) as f64 * 0.5);
            let is_event = (i % 7 != 0) || (i == n - 1);
            ev_aj.push(usize::from(is_event));
            ev_km.push(is_event);
        }
        let aj = AalenJohansen::fit(&durations, &ev_aj, 1, 0.05).unwrap();
        let km = KaplanMeier::fit(&durations, &ev_km, None, 0.05).unwrap();
        assert_eq!(aj.timeline.len(), km.timeline.len());
        for j in 0..aj.timeline.len() {
            assert!((aj.cif[j] - (1.0 - km.survival[j])).abs() <= 1e-14);
            let abs_err = (aj.variance[j] - km.variance[j]).abs();
            let rel_err = if km.variance[j] > 1e-30 {
                abs_err / km.variance[j]
            } else {
                0.0
            };
            assert!(
                abs_err <= 1e-15 && rel_err <= 1e-13,
                "single-cause j={j}: aj_var={:e}, km_var={:e}, abs={abs_err:e}, rel={rel_err:e}",
                aj.variance[j],
                km.variance[j]
            );
        }

        // 2. Exact closed-form uncensored competing-risk binomial identity:
        //    when censoring == 0 everywhere, Var(F_k(t)) == F_k(t) * (1 - F_k(t)) / n
        //    identically even under arbitrary ties and multiple competing causes.
        let uncens_dur = [1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0, 5.0];
        let uncens_ev = [1, 2, 1, 2, 3, 2, 1, 3, 1, 2, 2, 1];
        let n_u = uncens_dur.len() as f64;
        for cause in [1_usize, 2, 3] {
            let fit = AalenJohansen::fit(&uncens_dur, &uncens_ev, cause, 0.05).unwrap();
            for j in 0..fit.timeline.len() {
                let expected = fit.cif[j] * (1.0 - fit.cif[j]) / n_u;
                assert!(
                    (fit.variance[j] - expected).abs() <= 1e-15,
                    "uncensored cause={cause} j={j}: got={:e}, expected={:e}",
                    fit.variance[j],
                    expected
                );
            }
        }

        // 3. Edge-case guards: all-censored / zero-target events and invalid inputs.
        let all_cens = AalenJohansen::fit(&[1.0, 2.0, 3.0], &[0, 0, 0], 1, 0.05).unwrap();
        assert!(all_cens.cif.iter().all(|&v| v == 0.0));
        assert!(all_cens.variance.iter().all(|&v| v == 0.0));
        assert!(all_cens.std_error.iter().all(|&v| v == 0.0));

        assert!(matches!(
            AalenJohansen::fit(&[1.0, 2.0], &[1, 2], 0, 0.05),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            AalenJohansen::fit(&[1.0, 2.0], &[1], 1, 0.05),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(AalenJohansen::fit(&[-1.0, 2.0], &[1, 2], 1, 0.05).is_err());
        assert!(AalenJohansen::fit(&[f64::NAN, 2.0], &[1, 2], 1, 0.05).is_err());
        assert!(AalenJohansen::fit(&[f64::INFINITY, 2.0], &[1, 2], 1, 0.05).is_err());
    }
}
