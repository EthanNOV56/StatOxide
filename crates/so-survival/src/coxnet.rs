//! Warm-started Elastic-Net Cox Proportional Hazards regularization paths ([`CoxnetModel`])
//! and Verweij–van Houwelingen stratified $K$-fold cross-validation ([`cv_coxnet`]).
//!
//! Achieves `glmnet` (`family = "cox"`) and `scikit-survival` (`CoxnetSurvivalAnalysis`) parity:
//! - Exact $\lambda_{\max}$ computation supporting unpenalized predictors (`penalty_factor == 0`).
//! - Exact $O(n)$ Breslow and Efron working scores $u_i$ and diagonal negative Hessians $v_i$
//!   (correctly retaining censored ties at $\tau_k$ in $S_{\text{non-ev},k} = S_{0,k} - D_{0,k}$).
//! - Column-major safeguarded proximal-Newton coordinate descent with Tibshirani et al. (2012)
//!   sequential strong rules and full-$p$ KKT optimality verification.
//! - Parallel stratified $K$-fold Verweij & van Houwelingen (1993) CV partial log-likelihood
//!   with `lambda_min` and `lambda_1se` selection.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    Predictable, SoError, SoResult, SoRng, Weights, validate_non_empty, validate_non_negative,
    validate_positive,
};
use so_linalg::{Mat, MatRef, mat_from_row_major, validate_finite_mat};
use so_special::NeumaierSum;

use crate::cox::{TieMethod, prepare_typed_weights};
use crate::utils::{serde_mat, validate_design_survival};

/// Configuration for [`CoxnetModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoxnetConfig {
    /// Elastic-net mixing parameter $\alpha \in \[0, 1\]$ (`1.0` = Lasso, `0.0` = Ridge; default `1.0`).
    pub l1_ratio: f64,
    /// Number of $\lambda$ values generated automatically when `lambdas` is `None` (default `100`).
    pub n_lambdas: usize,
    /// Ratio $\lambda_{\min} / \lambda_{\max}$ (`None` defaults to `1e-4` for $n \ge p$ else `1e-2`).
    pub lambda_min_ratio: Option<f64>,
    /// Optional explicit positive $\lambda$ sequence (used verbatim; descending recommended).
    pub lambdas: Option<Vec<f64>>,
    /// Optional non-negative per-feature penalty multipliers $\gamma_j \ge 0$ (`0` = unpenalized).
    pub penalty_factor: Option<Vec<f64>>,
    /// Tied-event partial likelihood method (`Breslow` default matching `glmnet`; `Efron` supported).
    pub tie_method: TieMethod,
    /// Typed observation weights (`Uniform`, `Frequency`, `Analytic`, or `Sampling`).
    pub weights: Weights,
    /// Standardize predictors to unit population standard deviation internally (default `true`).
    pub standardize: bool,
    /// Maximum outer proximal-Newton iterations per $\lambda$ (default `200`).
    pub max_iter: usize,
    /// KKT and relative objective convergence tolerance (default `1e-7`).
    pub tol: f64,
}

impl Default for CoxnetConfig {
    fn default() -> Self {
        Self {
            l1_ratio: 1.0,
            n_lambdas: 100,
            lambda_min_ratio: None,
            lambdas: None,
            penalty_factor: None,
            tie_method: TieMethod::Breslow,
            weights: Weights::Uniform,
            standardize: true,
            max_iter: 200,
            tol: 1e-7,
        }
    }
}

impl CoxnetConfig {
    /// Validate configuration hyperparameters against feature dimension `p`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid or non-finite hyperparameters.
    pub fn validate(&self, p: usize) -> SoResult<()> {
        if !self.l1_ratio.is_finite() || !(0.0..=1.0).contains(&self.l1_ratio) {
            return Err(SoError::InvalidInput(format!(
                "CoxnetConfig::l1_ratio must lie in [0, 1], got {}",
                self.l1_ratio
            )));
        }
        if self.tie_method == TieMethod::Exact {
            return Err(SoError::UnsupportedOperation(
                "CoxnetModel supports TieMethod::Breslow and TieMethod::Efron (not Exact)"
                    .to_owned(),
            ));
        }
        if let Some(ref lams) = self.lambdas {
            validate_non_empty("CoxnetConfig::lambdas", lams)?;
            for (idx, &lam) in lams.iter().enumerate() {
                validate_non_negative(&format!("lambdas[{idx}]"), lam)?;
            }
        } else {
            if self.n_lambdas == 0 {
                return Err(SoError::InvalidInput(
                    "CoxnetConfig::n_lambdas must be at least 1".to_owned(),
                ));
            }
            if let Some(r) = self.lambda_min_ratio {
                validate_positive("CoxnetConfig::lambda_min_ratio", r)?;
                if r >= 1.0 {
                    return Err(SoError::InvalidInput(format!(
                        "CoxnetConfig::lambda_min_ratio must be strictly less than 1, got {r}"
                    )));
                }
            }
        }
        if let Some(ref pf) = self.penalty_factor {
            if pf.len() != p {
                return Err(SoError::DimensionMismatch {
                    context: "CoxnetConfig::penalty_factor".to_owned(),
                    expected: p,
                    actual: pf.len(),
                });
            }
            for (idx, &g) in pf.iter().enumerate() {
                validate_non_negative(&format!("penalty_factor[{idx}]"), g)?;
            }
        }
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "CoxnetConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("CoxnetConfig::tol", self.tol)?;
        Ok(())
    }
}

/// Fitted elastic-net Cox regularization path across $\lambda_0, \dots, \lambda_{L-1}$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoxnetModel {
    /// Sequence of regularization strengths $\lambda_0, \dots, \lambda_{L-1}$.
    pub lambdas: Vec<f64>,
    /// Unscaled coefficient path matrix of shape `(n_features, n_lambdas)`.
    #[serde(with = "serde_mat")]
    pub coefficients: Mat<f64>,
    /// Number of non-zero coefficients at each $\lambda_k$.
    pub n_nonzero: Vec<usize>,
    /// Partial log-likelihood $\ell(\hat{\beta}(\lambda_k))$ along the path.
    pub log_partial_likelihoods: Vec<f64>,
    /// Fraction of null deviance explained along the path.
    pub deviance_ratios: Vec<f64>,
    /// Null partial log-likelihood $\ell(0)$.
    pub null_log_partial_likelihood: f64,
    /// Saturated partial log-likelihood $\ell_{\text{sat}}$.
    pub saturated_log_partial_likelihood: f64,
    /// Maximum KKT violation verified across all $p$ features at each $\lambda_k$.
    pub kkt_violations: Vec<f64>,
    /// Convergence flag at each $\lambda_k$.
    pub converged: Vec<bool>,
    /// Predictor means used during centering (length $p$).
    pub col_means: Vec<f64>,
    /// Predictor scales used during standardization (length $p$).
    pub col_scales: Vec<f64>,
    /// Unique ascending training event times $\tau_1 < \dots < \tau_M$.
    pub event_times: Vec<f64>,
    /// Baseline cumulative hazard $\hat{H}_0(\tau_m; \lambda_k)$ of shape `(n_event_times, n_lambdas)`.
    #[serde(with = "serde_mat")]
    pub baseline_chf: Mat<f64>,
    /// Number of active training observations $n$.
    pub n_obs: usize,
    /// Number of features $p$.
    pub n_features: usize,
    /// Mixing parameter $\alpha$.
    pub l1_ratio: f64,
    /// Tie approximation method used.
    pub tie_method: TieMethod,
}

/// Configuration for stratified $K$-fold Verweij–van Houwelingen cross-validation ([`cv_coxnet`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CvCoxnetConfig {
    /// Base [`CoxnetConfig`] controlling $\alpha$, tie handling, weights, and path generation.
    pub coxnet: CoxnetConfig,
    /// Number of stratified CV folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Deterministic seed for stratified fold partitioning (default `42`).
    pub seed: u64,
}

impl Default for CvCoxnetConfig {
    fn default() -> Self {
        Self {
            coxnet: CoxnetConfig::default(),
            n_folds: 5,
            seed: 42,
        }
    }
}

/// Stratified $K$-fold cross-validation result returned by [`cv_coxnet`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CvCoxnetResult {
    /// Evaluated regularization grid $\lambda_0, \dots, \lambda_{L-1}$.
    pub lambdas: Vec<f64>,
    /// Weighted mean cross-validated partial-likelihood deviance per unit weight (`cvm`).
    pub cvm: Vec<f64>,
    /// Standard error of `cvm` across the $K$ folds (`cvsd`).
    pub cvsd: Vec<f64>,
    /// Index of the minimum-deviance $\lambda$ (`best_idx`).
    pub best_idx: usize,
    /// Index of the largest $\lambda$ within 1 SE of the minimum (`one_se_idx`).
    pub one_se_idx: usize,
    /// Optimal $\lambda_{\min} = \lambda_{\text{best\_idx}}$.
    pub lambda_min: f64,
    /// Parsimonious 1-SE rule $\lambda_{\text{1se}} = \lambda_{\text{one\_se\_idx}}$.
    pub lambda_1se: f64,
    /// Full-data [`CoxnetModel`] fitted along the same $\lambda$ sequence.
    pub full_fit: CoxnetModel,
}

/// Pre-indexed tied-time block structure over active rows `0..n_act` in ascending time order.
struct CoxTimeBlocks {
    /// Ascending unique observation times $\tau_0 < \dots < \tau_{K-1}$.
    times: Vec<f64>,
    /// Contiguous slices in `sorted_rows` for each time block $k$.
    block_starts: Vec<usize>,
    block_ends: Vec<usize>,
    /// Row indices grouped by ascending time block.
    sorted_rows: Vec<usize>,
    /// Time block index for each active row $i \in 0..n_{\text{act}}$.
    row_block: Vec<usize>,
    /// Event indicator per active row.
    events: Vec<bool>,
    /// Normalized positive weight per active row ($\sum w_i = n_{\text{act}}$ or custom).
    weights: Vec<f64>,
    /// Total event weight $d_k$ at each time block $k$.
    block_event_weight: Vec<f64>,
    /// Number of event observations $m_k$ at each time block $k$.
    block_event_count: Vec<usize>,
    /// Saturated Breslow partial log-likelihood $-\sum_{k: d_k > 0} d_k \ln d_k$.
    saturated_ll: f64,
}

impl CoxTimeBlocks {
    fn build(durations: &[f64], events: &[bool], weights: &[f64]) -> SoResult<Self> {
        let n = durations.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            let ta = if durations[a] == 0.0 {
                0.0
            } else {
                durations[a]
            };
            let tb = if durations[b] == 0.0 {
                0.0
            } else {
                durations[b]
            };
            ta.total_cmp(&tb).then_with(|| a.cmp(&b))
        });

        let mut times = Vec::new();
        let mut block_starts = Vec::new();
        let mut block_ends = Vec::new();
        let mut row_block = vec![0usize; n];
        let mut block_event_weight = Vec::new();
        let mut block_event_count = Vec::new();

        let mut pos = 0usize;
        let mut total_events = 0usize;
        while pos < n {
            let t_raw = durations[order[pos]];
            let t = if t_raw == 0.0 { 0.0 } else { t_raw };
            let start = pos;
            let k = times.len();
            let mut d_w = 0.0_f64;
            let mut m_k = 0usize;
            while pos < n {
                let ti = durations[order[pos]];
                let ti_c = if ti == 0.0 { 0.0 } else { ti };
                if ti_c != t {
                    break;
                }
                let r = order[pos];
                row_block[r] = k;
                if events[r] {
                    d_w += weights[r];
                    m_k += 1;
                    total_events += 1;
                }
                pos += 1;
            }
            times.push(t);
            block_starts.push(start);
            block_ends.push(pos);
            block_event_weight.push(d_w);
            block_event_count.push(m_k);
        }

        if total_events == 0 {
            return Err(SoError::InsufficientObservations {
                context: "CoxnetModel (observed events)".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        // Saturated log-partial-likelihood (glmnet convention): -sum_{d_k > 0} d_k * ln(d_k)
        // when weights are unit; with weights w_i: sum_{i in D_k} w_i ln(w_i / d_k).
        let mut sat = NeumaierSum::new();
        for k in 0..times.len() {
            let dk = block_event_weight[k];
            if dk > 0.0 {
                for &r in &order[block_starts[k]..block_ends[k]] {
                    if events[r] {
                        let wi = weights[r];
                        sat.add(wi * (wi / dk).ln());
                    }
                }
            }
        }

        Ok(Self {
            times,
            block_starts,
            block_ends,
            sorted_rows: order,
            row_block,
            events: events.to_vec(),
            weights: weights.to_vec(),
            block_event_weight,
            block_event_count,
            saturated_ll: sat.sum(),
        })
    }

    /// Evaluate exact partial log-likelihood $\ell(\eta)$, working gradient $u_i$, and
    /// exact diagonal negative Hessian $v_i = -\partial^2 \ell / \partial \eta_i^2$ in $O(n)$.
    ///
    /// For Efron ties, explicitly retains censored ties at $\tau_k$ via
    /// $S_{\text{non-ev},k} = S_{0,k} - D_{0,k}$.
    fn eval_ll_u_v(
        &self,
        eta: &[f64],
        tie_method: TieMethod,
        u: &mut [f64],
        v: &mut [f64],
    ) -> SoResult<f64> {
        let n = eta.len();
        let k_blocks = self.times.len();

        let eta_max = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !eta_max.is_finite() {
            return Err(SoError::NumericalInstability(
                "CoxnetModel: linear predictor became non-finite".to_owned(),
            ));
        }

        let mut w_exp = vec![0.0_f64; n];
        for i in 0..n {
            let e = (eta[i] - eta_max).exp();
            if !e.is_finite() {
                return Err(SoError::NumericalInstability(
                    "CoxnetModel: exp(eta) overflowed".to_owned(),
                ));
            }
            w_exp[i] = self.weights[i] * e;
        }

        // Descending suffix sum for risk set sum S_{0,k} = sum_{l: T_l >= tau_k} w_l e^{eta_l}
        // and block event sum D_{0,k} = sum_{l in D_k} w_l e^{eta_l}.
        let mut s0 = vec![0.0_f64; k_blocks];
        let mut d0 = vec![0.0_f64; k_blocks];
        let mut running_s0 = NeumaierSum::new();
        for k in (0..k_blocks).rev() {
            let mut blk_d0 = NeumaierSum::new();
            for &r in &self.sorted_rows[self.block_starts[k]..self.block_ends[k]] {
                let we = w_exp[r];
                running_s0.add(we);
                if self.events[r] {
                    blk_d0.add(we);
                }
            }
            s0[k] = running_s0.sum();
            d0[k] = blk_d0.sum();
        }

        let mut ll = NeumaierSum::new();
        let mut h0_prefix = vec![0.0_f64; k_blocks];
        let mut q0_prefix = vec![0.0_f64; k_blocks];
        let mut dh_self = vec![0.0_f64; k_blocks];
        let mut dq_self = vec![0.0_f64; k_blocks];

        let mut cum_h = NeumaierSum::new();
        let mut cum_q = NeumaierSum::new();

        for k in 0..k_blocks {
            let m_k = self.block_event_count[k];
            let d_k = self.block_event_weight[k];
            if m_k > 0 {
                for &r in &self.sorted_rows[self.block_starts[k]..self.block_ends[k]] {
                    if self.events[r] {
                        ll.add(self.weights[r] * (eta[r] - eta_max));
                    }
                }
                match tie_method {
                    TieMethod::Breslow | TieMethod::Exact => {
                        let sk = s0[k];
                        if sk <= 0.0 || !sk.is_finite() {
                            return Err(SoError::NumericalInstability(
                                "CoxnetModel: risk-set sum vanished".to_owned(),
                            ));
                        }
                        ll.add(-d_k * sk.ln());
                        let dh = d_k / sk;
                        let dq = d_k / (sk * sk);
                        cum_h.add(dh);
                        cum_q.add(dq);
                        dh_self[k] = dh;
                        dq_self[k] = dq;
                    }
                    TieMethod::Efron => {
                        // Exact non-event risk sum S_{non-ev,k} = S_{0,k} - D_{0,k}
                        // (retaining censored observations tied at tau_k!).
                        let s_non_ev = (s0[k] - d0[k]).max(0.0);
                        let d0k = d0[k];
                        let w_bar = d_k / (m_k as f64);
                        let mf = m_k as f64;
                        let mut blk_dh = 0.0_f64;
                        let mut blk_dq = 0.0_f64;
                        let mut blk_dh_s = 0.0_f64;
                        let mut blk_dq_s = 0.0_f64;
                        for l in 0..m_k {
                            let c = ((m_k - l) as f64) / mf;
                            let denom = s_non_ev + c * d0k;
                            if denom <= 0.0 || !denom.is_finite() {
                                return Err(SoError::NumericalInstability(
                                    "CoxnetModel: Efron risk-set denominator vanished".to_owned(),
                                ));
                            }
                            ll.add(-w_bar * denom.ln());
                            let inv = w_bar / denom;
                            let inv2 = inv / denom;
                            blk_dh += inv;
                            blk_dq += inv2;
                            blk_dh_s += c * inv;
                            blk_dq_s += (c * c) * inv2;
                        }
                        cum_h.add(blk_dh);
                        cum_q.add(blk_dq);
                        dh_self[k] = blk_dh_s;
                        dq_self[k] = blk_dq_s;
                    }
                }
            }
            h0_prefix[k] = cum_h.sum();
            q0_prefix[k] = cum_q.sum();
        }

        for i in 0..n {
            let k = self.row_block[i];
            let (h_i, q_i) = if self.events[i] && tie_method == TieMethod::Efron {
                let h_prev = if k == 0 { 0.0 } else { h0_prefix[k - 1] };
                let q_prev = if k == 0 { 0.0 } else { q0_prefix[k - 1] };
                (h_prev + dh_self[k], q_prev + dq_self[k])
            } else {
                (h0_prefix[k], q0_prefix[k])
            };
            let we = w_exp[i];
            let ev_w = if self.events[i] { self.weights[i] } else { 0.0 };
            u[i] = ev_w - we * h_i;
            v[i] = (we * (h_i - we * q_i)).max(0.0);
        }

        let total_ll = ll.sum();
        if !total_ll.is_finite() {
            return Err(SoError::NumericalInstability(
                "CoxnetModel: partial log-likelihood became non-finite".to_owned(),
            ));
        }
        Ok(total_ll)
    }

    /// Evaluate partial log-likelihood only (fast path for line search and CV evaluation).
    fn eval_ll_only(&self, eta: &[f64], tie_method: TieMethod) -> SoResult<f64> {
        let n = eta.len();
        let k_blocks = self.times.len();
        let eta_max = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !eta_max.is_finite() {
            return Err(SoError::NumericalInstability(
                "CoxnetModel: linear predictor became non-finite".to_owned(),
            ));
        }
        let mut w_exp = vec![0.0_f64; n];
        for i in 0..n {
            let e = (eta[i] - eta_max).exp();
            if !e.is_finite() {
                return Err(SoError::NumericalInstability(
                    "CoxnetModel: exp(eta) overflowed".to_owned(),
                ));
            }
            w_exp[i] = self.weights[i] * e;
        }
        let mut s0 = vec![0.0_f64; k_blocks];
        let mut d0 = vec![0.0_f64; k_blocks];
        let mut running_s0 = NeumaierSum::new();
        for k in (0..k_blocks).rev() {
            let mut blk_d0 = NeumaierSum::new();
            for &r in &self.sorted_rows[self.block_starts[k]..self.block_ends[k]] {
                let we = w_exp[r];
                running_s0.add(we);
                if self.events[r] {
                    blk_d0.add(we);
                }
            }
            s0[k] = running_s0.sum();
            d0[k] = blk_d0.sum();
        }
        let mut ll = NeumaierSum::new();
        for k in 0..k_blocks {
            let m_k = self.block_event_count[k];
            let d_k = self.block_event_weight[k];
            if m_k > 0 {
                for &r in &self.sorted_rows[self.block_starts[k]..self.block_ends[k]] {
                    if self.events[r] {
                        ll.add(self.weights[r] * (eta[r] - eta_max));
                    }
                }
                match tie_method {
                    TieMethod::Breslow | TieMethod::Exact => {
                        let sk = s0[k];
                        if sk <= 0.0 || !sk.is_finite() {
                            return Err(SoError::NumericalInstability(
                                "CoxnetModel: risk-set sum vanished".to_owned(),
                            ));
                        }
                        ll.add(-d_k * sk.ln());
                    }
                    TieMethod::Efron => {
                        let s_non_ev = (s0[k] - d0[k]).max(0.0);
                        let d0k = d0[k];
                        let w_bar = d_k / (m_k as f64);
                        let mf = m_k as f64;
                        for l in 0..m_k {
                            let c = ((m_k - l) as f64) / mf;
                            let denom = s_non_ev + c * d0k;
                            if denom <= 0.0 || !denom.is_finite() {
                                return Err(SoError::NumericalInstability(
                                    "CoxnetModel: Efron risk-set denominator vanished".to_owned(),
                                ));
                            }
                            ll.add(-w_bar * denom.ln());
                        }
                    }
                }
            }
        }
        let total = ll.sum();
        if !total.is_finite() {
            return Err(SoError::NumericalInstability(
                "CoxnetModel: partial log-likelihood became non-finite".to_owned(),
            ));
        }
        Ok(total)
    }

    /// Compute Breslow/Efron baseline cumulative hazard at all event times for uncentered `eta`.
    fn baseline_chf_at_events(
        &self,
        eta: &[f64],
        tie_method: TieMethod,
    ) -> SoResult<(Vec<f64>, Vec<f64>)> {
        let n = eta.len();
        let k_blocks = self.times.len();
        let mut w_exp = vec![0.0_f64; n];
        for i in 0..n {
            w_exp[i] = self.weights[i] * eta[i].exp();
        }
        let mut s0 = vec![0.0_f64; k_blocks];
        let mut d0 = vec![0.0_f64; k_blocks];
        let mut running_s0 = NeumaierSum::new();
        for k in (0..k_blocks).rev() {
            let mut blk_d0 = NeumaierSum::new();
            for &r in &self.sorted_rows[self.block_starts[k]..self.block_ends[k]] {
                let we = w_exp[r];
                running_s0.add(we);
                if self.events[r] {
                    blk_d0.add(we);
                }
            }
            s0[k] = running_s0.sum();
            d0[k] = blk_d0.sum();
        }
        let mut ev_times = Vec::new();
        let mut chf = Vec::new();
        let mut cum = 0.0_f64;
        for k in 0..k_blocks {
            let m_k = self.block_event_count[k];
            let d_k = self.block_event_weight[k];
            if m_k > 0 {
                let inc = match tie_method {
                    TieMethod::Breslow | TieMethod::Exact => d_k / s0[k].max(1e-300),
                    TieMethod::Efron => {
                        let s_non_ev = (s0[k] - d0[k]).max(0.0);
                        let d0k = d0[k];
                        let w_bar = d_k / (m_k as f64);
                        let mf = m_k as f64;
                        let mut s_inc = 0.0_f64;
                        for l in 0..m_k {
                            let c = ((m_k - l) as f64) / mf;
                            let denom = (s_non_ev + c * d0k).max(1e-300);
                            s_inc += w_bar / denom;
                        }
                        s_inc
                    }
                };
                cum += inc;
                ev_times.push(self.times[k]);
                chf.push(cum);
            }
        }
        Ok((ev_times, chf))
    }
}

#[inline]
fn soft_threshold(z: f64, thresh: f64) -> f64 {
    if z > thresh {
        z - thresh
    } else if z < -thresh {
        z + thresh
    } else {
        0.0
    }
}

/// Evaluate penalized objective $\mathcal{L}(\tilde{\beta}; \lambda)$ given partial log-lik `ll`.
#[inline]
fn penalized_objective(
    ll: f64,
    n_f: f64,
    beta: &[f64],
    gamma: &[f64],
    lambda: f64,
    alpha: f64,
) -> f64 {
    let mut pen = 0.0_f64;
    for (&b, &g) in beta.iter().zip(gamma.iter()) {
        if g > 0.0 && b != 0.0 {
            pen += g * (alpha * b.abs() + 0.5 * (1.0 - alpha) * b * b);
        }
    }
    -ll / n_f + lambda * pen
}

/// Compute gradient $g_j = \frac{1}{n} \tilde{X}_j^\top u$ for all columns $j = 0..p-1$.
fn compute_full_score(x_cols: &[Vec<f64>], active_col: &[bool], u: &[f64], n_f: f64) -> Vec<f64> {
    let p = x_cols.len();
    let mut g = vec![0.0_f64; p];
    for j in 0..p {
        if !active_col[j] {
            continue;
        }
        let col = &x_cols[j];
        let mut s = 0.0_f64;
        for (&xij, &ui) in col.iter().zip(u.iter()) {
            s += xij * ui;
        }
        g[j] = s / n_f;
    }
    g
}

#[inline]
fn kkt_violation(g_j: f64, beta_j: f64, gamma_j: f64, lambda: f64, alpha: f64) -> f64 {
    let l1 = lambda * alpha * gamma_j;
    let l2 = lambda * (1.0 - alpha) * gamma_j;
    if beta_j != 0.0 {
        (g_j - l2 * beta_j - l1 * beta_j.signum()).abs()
    } else {
        (g_j.abs() - l1).max(0.0)
    }
}

/// Solve elastic-net Cox at a single `lambda` over `strong_mask` with warm-started `beta` & `eta`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal proximal-Newton coordinate descent solver sharing preallocated buffers"
)]
fn solve_single_lambda(
    x_cols: &[Vec<f64>],
    active_col: &[bool],
    blocks: &CoxTimeBlocks,
    gamma: &[f64],
    lambda: f64,
    alpha: f64,
    tie_method: TieMethod,
    max_iter: usize,
    tol: f64,
    beta: &mut [f64],
    eta: &mut [f64],
    strong_mask: &mut [bool],
    u: &mut [f64],
    v: &mut [f64],
) -> SoResult<(f64, f64, bool)> {
    let n = eta.len();
    let p = x_cols.len();
    let n_f = n as f64;

    let mut ll = blocks.eval_ll_u_v(eta, tie_method, u, v)?;
    let mut obj = penalized_objective(ll, n_f, beta, gamma, lambda, alpha);

    let mut beta_cd = beta.to_vec();
    let mut r = vec![0.0_f64; n];
    let mut v_active = vec![0.0_f64; n];
    let mut cur_a = vec![0.0_f64; p];
    let mut eta_trial = vec![0.0_f64; n];
    let mut beta_trial = vec![0.0_f64; p];
    let mut converged = false;

    for _kkt_round in 0..16 {
        let mut active_list: Vec<usize> = (0..p)
            .filter(|&j| active_col[j] && strong_mask[j])
            .collect();

        let mut ever_active: Vec<bool> = (0..p)
            .map(|j| active_col[j] && (beta[j] != 0.0 || gamma[j] == 0.0))
            .collect();

        let mut inner_conv = false;
        for _outer in 0..max_iter {
            // Prepare active diagonal curvature v_i and working residual r_i = u_i / v_i.
            for i in 0..n {
                if v[i] > 1e-15 {
                    v_active[i] = v[i];
                    r[i] = u[i] / v[i];
                } else {
                    v_active[i] = 0.0;
                    r[i] = 0.0;
                }
            }

            for &j in &active_list {
                let col = &x_cols[j];
                let mut sum_a = 0.0_f64;
                for (&xij, &vi) in col.iter().zip(v_active.iter()) {
                    sum_a += vi * xij * xij;
                }
                cur_a[j] = sum_a / n_f;
            }

            beta_cd.copy_from_slice(beta);

            // Inner coordinate descent on working quadratic approximation.
            for cd_pass in 0..200 {
                let mut max_delta = 0.0_f64;
                let use_subset = cd_pass > 0 && ever_active.iter().any(|&ea| ea);

                for &j in &active_list {
                    if use_subset && !ever_active[j] {
                        continue;
                    }
                    let aj = cur_a[j];
                    let l1 = lambda * alpha * gamma[j];
                    let l2 = lambda * (1.0 - alpha) * gamma[j];
                    let denom = aj + l2;
                    if denom <= 1e-15 {
                        continue;
                    }
                    let col = &x_cols[j];
                    let mut vr = 0.0_f64;
                    for ((&xij, &vi), &ri) in col.iter().zip(v_active.iter()).zip(r.iter()) {
                        vr += vi * xij * ri;
                    }
                    let cj = vr / n_f + aj * beta_cd[j];
                    let new_bj = soft_threshold(cj, l1) / denom;
                    let diff = new_bj - beta_cd[j];
                    if diff != 0.0 {
                        beta_cd[j] = new_bj;
                        if new_bj != 0.0 {
                            ever_active[j] = true;
                        }
                        for (ri, &xij) in r.iter_mut().zip(col.iter()) {
                            *ri -= diff * xij;
                        }
                        max_delta = max_delta.max(diff.abs() * aj.max(1.0));
                    }
                }

                if max_delta <= 0.1 * tol {
                    if use_subset {
                        // One full sweep over `active_list` to verify no new active coordinate enters.
                        let mut entered = false;
                        for &j in &active_list {
                            if ever_active[j] {
                                continue;
                            }
                            let aj = cur_a[j];
                            let l1 = lambda * alpha * gamma[j];
                            let l2 = lambda * (1.0 - alpha) * gamma[j];
                            let denom = aj + l2;
                            if denom <= 1e-15 {
                                continue;
                            }
                            let col = &x_cols[j];
                            let mut vr = 0.0_f64;
                            for ((&xij, &vi), &ri) in col.iter().zip(v_active.iter()).zip(r.iter())
                            {
                                vr += vi * xij * ri;
                            }
                            let cj = vr / n_f + aj * beta_cd[j];
                            let new_bj = soft_threshold(cj, l1) / denom;
                            let diff = new_bj - beta_cd[j];
                            if diff.abs() > 0.0 {
                                beta_cd[j] = new_bj;
                                ever_active[j] = true;
                                entered = true;
                                for (ri, &xij) in r.iter_mut().zip(col.iter()) {
                                    *ri -= diff * xij;
                                }
                            }
                        }
                        if !entered {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }

            // Compute direction d = beta_cd - beta and safeguarded step-halving on exact objective.
            let mut max_step = 0.0_f64;
            for j in 0..p {
                max_step = max_step.max((beta_cd[j] - beta[j]).abs());
            }
            if max_step <= tol * 1e-2 {
                inner_conv = true;
                break;
            }

            let mut step = 1.0_f64;
            let mut accepted = false;
            let mut new_ll = ll;
            let mut new_obj = obj;

            for _ls in 0..30 {
                for j in 0..p {
                    beta_trial[j] = beta[j] + step * (beta_cd[j] - beta[j]);
                }
                eta_trial.fill(0.0);
                for &j in &active_list {
                    let bj = beta_trial[j];
                    if bj != 0.0 {
                        let col = &x_cols[j];
                        for (ei, &xij) in eta_trial.iter_mut().zip(col.iter()) {
                            *ei += bj * xij;
                        }
                    }
                }
                if let Ok(ll_try) = blocks.eval_ll_only(&eta_trial, tie_method) {
                    let obj_try =
                        penalized_objective(ll_try, n_f, &beta_trial, gamma, lambda, alpha);
                    if obj_try.is_finite() && obj_try <= obj + 1e-12 * (1.0 + obj.abs()) {
                        new_ll = ll_try;
                        new_obj = obj_try;
                        accepted = true;
                        break;
                    }
                }
                step *= 0.5;
            }

            if !accepted {
                inner_conv = true;
                break;
            }

            let obj_drop = (obj - new_obj).abs();
            beta.copy_from_slice(&beta_trial);
            eta.copy_from_slice(&eta_trial);
            ll = blocks.eval_ll_u_v(eta, tie_method, u, v)?;
            obj = new_obj;
            let _ = new_ll;

            if obj_drop <= tol * (1.0 + obj.abs()) && step * max_step <= tol {
                inner_conv = true;
                break;
            }
        }

        // Exact KKT verification sweep across ALL p features.
        let score = compute_full_score(x_cols, active_col, u, n_f);
        let mut max_viol = 0.0_f64;
        let mut added_any = false;
        for j in 0..p {
            if !active_col[j] {
                continue;
            }
            let viol = kkt_violation(score[j], beta[j], gamma[j], lambda, alpha);
            max_viol = max_viol.max(viol);
            if !strong_mask[j] && viol > tol {
                strong_mask[j] = true;
                added_any = true;
            }
        }

        if !added_any {
            converged = inner_conv || max_viol <= tol;
            return Ok((ll, max_viol, converged));
        }
        // Re-solve with expanded strong set.
        active_list.clear();
    }

    let score = compute_full_score(x_cols, active_col, u, n_f);
    let max_viol = (0..p)
        .filter(|&j| active_col[j])
        .map(|j| kkt_violation(score[j], beta[j], gamma[j], lambda, alpha))
        .fold(0.0_f64, f64::max);
    Ok((ll, max_viol, converged || max_viol <= tol))
}

/// Core path fitter accepting pre-normalized active weights (shared by `fit` and `cv_coxnet`).
fn fit_coxnet_core(
    x: MatRef<'_, f64>,
    durations: &[f64],
    events: &[bool],
    raw_weights: &[f64],
    config: &CoxnetConfig,
    explicit_lambdas: Option<&[f64]>,
) -> SoResult<CoxnetModel> {
    let n_total = x.nrows();
    let p = x.ncols();

    // Filter strictly positive weights.
    let active_rows: Vec<usize> = (0..n_total).filter(|&i| raw_weights[i] > 0.0).collect();
    let n = active_rows.len();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "CoxnetModel::fit (active rows)".to_owned(),
            required: 2,
            actual: n,
        });
    }

    // Normalize active weights to sum to n (uniform -> all 1.0).
    let w_sum: f64 = active_rows.iter().map(|&i| raw_weights[i]).sum();
    let w_scale = (n as f64) / w_sum;
    let mut act_dur = Vec::with_capacity(n);
    let mut act_ev = Vec::with_capacity(n);
    let mut act_w = Vec::with_capacity(n);
    for &i in &active_rows {
        act_dur.push(durations[i]);
        act_ev.push(events[i]);
        act_w.push(raw_weights[i] * w_scale);
    }

    let blocks = CoxTimeBlocks::build(&act_dur, &act_ev, &act_w)?;
    let n_f = n as f64;

    // Column-major predictor standardization (ddof = 0 matching glmnet).
    let mut x_cols = Vec::with_capacity(p);
    let mut col_means = vec![0.0_f64; p];
    let mut col_scales = vec![1.0_f64; p];
    let mut active_col = vec![true; p];

    for j in 0..p {
        let mut mean_acc = NeumaierSum::new();
        for (loc, &orig) in active_rows.iter().enumerate() {
            mean_acc.add(act_w[loc] * x[(orig, j)]);
        }
        let mu = mean_acc.sum() / n_f;
        col_means[j] = mu;

        let mut var_acc = NeumaierSum::new();
        for (loc, &orig) in active_rows.iter().enumerate() {
            let d = x[(orig, j)] - mu;
            var_acc.add(act_w[loc] * d * d);
        }
        let sd = (var_acc.sum() / n_f).max(0.0).sqrt();
        if sd <= 1e-15 || !sd.is_finite() {
            active_col[j] = false;
            col_scales[j] = 1.0;
            x_cols.push(vec![0.0_f64; n]);
        } else if config.standardize {
            col_scales[j] = sd;
            let mut col = Vec::with_capacity(n);
            for &orig in &active_rows {
                col.push((x[(orig, j)] - mu) / sd);
            }
            x_cols.push(col);
        } else {
            col_scales[j] = 1.0;
            let mut col = Vec::with_capacity(n);
            for &orig in &active_rows {
                col.push(x[(orig, j)] - mu);
            }
            x_cols.push(col);
        }
    }

    // Rescale non-negative penalty factors gamma_j.
    let mut gamma = match &config.penalty_factor {
        Some(pf) => pf.clone(),
        None => vec![1.0_f64; p],
    };
    let mut n_pen = 0usize;
    let mut sum_pen = 0.0_f64;
    for j in 0..p {
        if active_col[j] && gamma[j] > 0.0 {
            n_pen += 1;
            sum_pen += gamma[j];
        }
    }
    if n_pen > 0 && sum_pen > 0.0 {
        let factor = (n_pen as f64) / sum_pen;
        for j in 0..p {
            if active_col[j] && gamma[j] > 0.0 {
                gamma[j] *= factor;
            }
        }
    }

    // Evaluate null model at beta = 0.
    let mut beta = vec![0.0_f64; p];
    let mut eta = vec![0.0_f64; n];
    let mut u = vec![0.0_f64; n];
    let mut v = vec![0.0_f64; n];
    let null_ll = blocks.eval_ll_u_v(&eta, config.tie_method, &mut u, &mut v)?;

    // Fit unpenalized columns first if any exist to determine exact lambda_max.
    let has_unpenalized = (0..p).any(|j| active_col[j] && gamma[j] == 0.0);
    if has_unpenalized {
        let mut unpen_mask: Vec<bool> = (0..p).map(|j| active_col[j] && gamma[j] == 0.0).collect();
        let _ = solve_single_lambda(
            &x_cols,
            &active_col,
            &blocks,
            &gamma,
            0.0,
            config.l1_ratio,
            config.tie_method,
            config.max_iter,
            config.tol,
            &mut beta,
            &mut eta,
            &mut unpen_mask,
            &mut u,
            &mut v,
        )?;
    }

    let init_score = compute_full_score(&x_cols, &active_col, &u, n_f);

    // Construct lambda path.
    let lambdas: Vec<f64> = if let Some(lams) = explicit_lambdas {
        lams.to_vec()
    } else if let Some(ref lams) = config.lambdas {
        lams.clone()
    } else {
        let alpha_eff = config.l1_ratio.max(1e-3);
        let max_grad = (0..p)
            .filter(|&j| active_col[j] && gamma[j] > 0.0)
            .map(|j| init_score[j].abs() / gamma[j])
            .fold(0.0_f64, f64::max);
        let lam_max = (max_grad / alpha_eff).max(1e-8);
        let ratio = config
            .lambda_min_ratio
            .unwrap_or(if n >= p { 1e-4 } else { 1e-2 });
        if config.n_lambdas == 1 {
            vec![lam_max]
        } else {
            let log_max = lam_max.ln();
            let log_min = (lam_max * ratio).ln();
            let denom = (config.n_lambdas - 1) as f64;
            (0..config.n_lambdas)
                .map(|k| (log_max + (log_min - log_max) * (k as f64) / denom).exp())
                .collect()
        }
    };

    let n_lam = lambdas.len();
    let mut coef_mat = Mat::<f64>::zeros(p, n_lam);
    let mut n_nonzero = Vec::with_capacity(n_lam);
    let mut lls = Vec::with_capacity(n_lam);
    let mut dev_ratios = Vec::with_capacity(n_lam);
    let mut kkt_violations = Vec::with_capacity(n_lam);
    let mut converged = Vec::with_capacity(n_lam);
    let mut prev_score = init_score;

    // Collect event times once for baseline CHF matrix.
    let (event_times, _) = blocks.baseline_chf_at_events(&vec![0.0_f64; n], config.tie_method)?;
    let mut baseline_chf = Mat::<f64>::zeros(event_times.len(), n_lam);

    let sat_minus_null = (blocks.saturated_ll - null_ll).max(1e-15);

    for (k, &lam) in lambdas.iter().enumerate() {
        // Sequential Strong Rule (Tibshirani et al. 2012).
        let mut strong_mask = vec![false; p];
        if k == 0 {
            for j in 0..p {
                if active_col[j]
                    && (gamma[j] == 0.0
                        || beta[j] != 0.0
                        || prev_score[j].abs() >= config.l1_ratio * gamma[j] * lam)
                {
                    strong_mask[j] = true;
                }
            }
        } else {
            let lam_prev = lambdas[k - 1];
            let thresh_factor = (2.0 * lam - lam_prev).max(0.0);
            for j in 0..p {
                if !active_col[j] {
                    continue;
                }
                let lhs =
                    (prev_score[j] - lam_prev * (1.0 - config.l1_ratio) * gamma[j] * beta[j]).abs();
                if gamma[j] == 0.0
                    || beta[j] != 0.0
                    || lhs >= config.l1_ratio * gamma[j] * thresh_factor
                {
                    strong_mask[j] = true;
                }
            }
        }

        let (ll_k, viol_k, conv_k) = solve_single_lambda(
            &x_cols,
            &active_col,
            &blocks,
            &gamma,
            lam,
            config.l1_ratio,
            config.tie_method,
            config.max_iter,
            config.tol,
            &mut beta,
            &mut eta,
            &mut strong_mask,
            &mut u,
            &mut v,
        )?;
        prev_score = compute_full_score(&x_cols, &active_col, &u, n_f);

        // Unscale coefficients to original feature units.
        let mut nnz = 0usize;
        let mut mean_shift = 0.0_f64;
        for j in 0..p {
            let b_orig = if active_col[j] {
                beta[j] / col_scales[j]
            } else {
                0.0
            };
            coef_mat[(j, k)] = b_orig;
            if b_orig != 0.0 {
                nnz += 1;
                mean_shift += b_orig * col_means[j];
            }
        }

        // Baseline CHF in original uncentered predictor coordinates.
        let eta_uncentered: Vec<f64> = eta.iter().map(|&e| e + mean_shift).collect();
        let (_, chf_k) = blocks.baseline_chf_at_events(&eta_uncentered, config.tie_method)?;
        for (m, &h) in chf_k.iter().enumerate() {
            baseline_chf[(m, k)] = h;
        }

        let dev_ratio = ((ll_k - null_ll) / sat_minus_null).clamp(0.0, 1.0);
        n_nonzero.push(nnz);
        lls.push(ll_k);
        dev_ratios.push(dev_ratio);
        kkt_violations.push(viol_k);
        converged.push(conv_k);
    }

    Ok(CoxnetModel {
        lambdas,
        coefficients: coef_mat,
        n_nonzero,
        log_partial_likelihoods: lls,
        deviance_ratios: dev_ratios,
        null_log_partial_likelihood: null_ll,
        saturated_log_partial_likelihood: blocks.saturated_ll,
        kkt_violations,
        converged,
        col_means,
        col_scales,
        event_times,
        baseline_chf,
        n_obs: n,
        n_features: p,
        l1_ratio: config.l1_ratio,
        tie_method: config.tie_method,
    })
}

impl CoxnetModel {
    /// Fit a warm-started elastic-net Cox proportional hazards regularization path.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, mismatched dimensions, zero events, or invalid config.
    pub fn fit(
        x: MatRef<'_, f64>,
        durations: &[f64],
        events: &[bool],
        config: &CoxnetConfig,
    ) -> SoResult<Self> {
        validate_design_survival(x, durations, events, false, false)?;
        let n = x.nrows();
        let p = x.ncols();
        config.validate(p)?;
        let prep = prepare_typed_weights(&config.weights, n)?;
        fit_coxnet_core(x, durations, events, &prep.values, config, None)
    }

    /// Return the unscaled coefficient vector $\hat{\beta}(\lambda_{\text{idx}})$ at path index `idx`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `idx >= self.lambdas.len()`.
    pub fn coefficients_at(&self, idx: usize) -> SoResult<Vec<f64>> {
        if idx >= self.lambdas.len() {
            return Err(SoError::InvalidInput(format!(
                "lambda index {idx} out of range for path length {}",
                self.lambdas.len()
            )));
        }
        Ok((0..self.n_features)
            .map(|j| self.coefficients[(j, idx)])
            .collect())
    }

    /// Predict Cox linear predictor (log relative hazard) $\eta_i = x_i^\top \hat{\beta}(\lambda_{\text{idx}})$
    /// for each row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on feature mismatch, invalid `idx`, or non-finite inputs.
    pub fn predict_risk_at(&self, x: MatRef<'_, f64>, idx: usize) -> SoResult<Vec<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "CoxnetModel::predict_risk_at features".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("CoxnetModel::predict_risk_at", x)?;
        let beta = self.coefficients_at(idx)?;
        let n_new = x.nrows();
        let mut out = vec![0.0_f64; n_new];
        for (i, slot) in out.iter_mut().enumerate() {
            let mut s = 0.0_f64;
            for (j, &bj) in beta.iter().enumerate() {
                if bj != 0.0 {
                    s += x[(i, j)] * bj;
                }
            }
            *slot = s;
        }
        Ok(out)
    }

    /// Predict survival probabilities $\hat{S}(t \mid x_i) = \exp(-\hat{H}_0(t; \lambda_{\text{idx}}) e^{\eta_i})$
    /// at query `times` (or training [`Self::event_times`] when `times` is `None`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, invalid `idx`, or non-finite inputs.
    pub fn predict_survival_at(
        &self,
        x: MatRef<'_, f64>,
        idx: usize,
        times: Option<&[f64]>,
    ) -> SoResult<Mat<f64>> {
        let eta = self.predict_risk_at(x, idx)?;
        let n_new = x.nrows();
        match times {
            None => {
                let m = self.event_times.len();
                let mut out = Mat::<f64>::zeros(n_new, m);
                for i in 0..n_new {
                    let hr = eta[i].exp();
                    for k in 0..m {
                        out[(i, k)] = (-self.baseline_chf[(k, idx)] * hr).exp().clamp(0.0, 1.0);
                    }
                }
                Ok(out)
            }
            Some(q_times) => {
                validate_non_empty("times", q_times)?;
                so_core::validate_finite_slice("times", q_times)?;
                let m_q = q_times.len();
                let h0_q: Vec<f64> = q_times
                    .iter()
                    .map(|&t| {
                        let pos = self
                            .event_times
                            .partition_point(|&tau| tau.total_cmp(&t).is_le());
                        match pos.checked_sub(1) {
                            Some(k) => self.baseline_chf[(k, idx)],
                            None => 0.0,
                        }
                    })
                    .collect();
                let mut out = Mat::<f64>::zeros(n_new, m_q);
                for i in 0..n_new {
                    let hr = eta[i].exp();
                    for (q, &h0) in h0_q.iter().enumerate() {
                        out[(i, q)] = (-h0 * hr).exp().clamp(0.0, 1.0);
                    }
                }
                Ok(out)
            }
        }
    }
}

impl Predictable<MatRef<'_, f64>> for CoxnetModel {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        let last = self.lambdas.len().saturating_sub(1);
        self.predict_risk_at(*input, last)
    }
}

impl Predictable<Mat<f64>> for CoxnetModel {
    type Output = Vec<f64>;

    fn predict(&self, input: &Mat<f64>) -> SoResult<Self::Output> {
        let last = self.lambdas.len().saturating_sub(1);
        self.predict_risk_at(input.as_ref(), last)
    }
}

/// Stratified $K$-fold cross-validation for [`CoxnetModel`] using the exact
/// Verweij & van Houwelingen (1993) CV partial log-likelihood (`glmnet::cv.glmnet(..., grouped = TRUE)`).
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs, insufficient observations per fold, or solver failure.
pub fn cv_coxnet(
    x: MatRef<'_, f64>,
    durations: &[f64],
    events: &[bool],
    config: &CvCoxnetConfig,
) -> SoResult<CvCoxnetResult> {
    validate_design_survival(x, durations, events, false, false)?;
    let n = x.nrows();
    let p = x.ncols();
    config.coxnet.validate(p)?;
    if config.n_folds < 2 {
        return Err(SoError::InvalidInput(format!(
            "cv_coxnet requires n_folds >= 2, got {}",
            config.n_folds
        )));
    }
    if n < config.n_folds {
        return Err(SoError::InsufficientObservations {
            context: "cv_coxnet".to_owned(),
            required: config.n_folds,
            actual: n,
        });
    }

    let prep = prepare_typed_weights(&config.coxnet.weights, n)?;
    let active_rows: Vec<usize> = (0..n).filter(|&i| prep.values[i] > 0.0).collect();
    let n_act = active_rows.len();
    if n_act < config.n_folds {
        return Err(SoError::InsufficientObservations {
            context: "cv_coxnet (active rows)".to_owned(),
            required: config.n_folds,
            actual: n_act,
        });
    }

    // Fit full-data path once to fix the common lambda grid.
    let full_fit = fit_coxnet_core(x, durations, events, &prep.values, &config.coxnet, None)?;
    let lambdas = full_fit.lambdas.clone();
    let n_lam = lambdas.len();

    // Normalize full weights consistently across full and training CV log-likelihoods.
    let w_sum: f64 = active_rows.iter().map(|&i| prep.values[i]).sum();
    let w_scale = (n_act as f64) / w_sum;
    let act_dur: Vec<f64> = active_rows.iter().map(|&i| durations[i]).collect();
    let act_ev: Vec<bool> = active_rows.iter().map(|&i| events[i]).collect();
    let act_w: Vec<f64> = active_rows
        .iter()
        .map(|&i| prep.values[i] * w_scale)
        .collect();
    let full_blocks = CoxTimeBlocks::build(&act_dur, &act_ev, &act_w)?;

    let mut rng = SoRng::seed(config.seed);
    let folds = rng.stratified_kfold_indices(&act_ev, config.n_folds)?;

    // Parallel fold evaluation.
    let fold_results: Vec<(f64, Vec<f64>)> = folds
        .par_iter()
        .map(|val_fold| -> SoResult<(f64, Vec<f64>)> {
            let mut is_val = vec![false; n_act];
            let mut w_fold = 0.0_f64;
            for &loc in val_fold {
                is_val[loc] = true;
                w_fold += act_w[loc];
            }

            let train_locs: Vec<usize> = (0..n_act).filter(|&i| !is_val[i]).collect();
            let n_tr = train_locs.len();
            let mut x_tr_rm = Vec::with_capacity(n_tr * p);
            let mut dur_tr = Vec::with_capacity(n_tr);
            let mut ev_tr = Vec::with_capacity(n_tr);
            let mut w_tr = Vec::with_capacity(n_tr);
            for &loc in &train_locs {
                let orig = active_rows[loc];
                for j in 0..p {
                    x_tr_rm.push(x[(orig, j)]);
                }
                dur_tr.push(act_dur[loc]);
                ev_tr.push(act_ev[loc]);
                w_tr.push(act_w[loc]);
            }
            let x_tr = mat_from_row_major(&x_tr_rm, n_tr, p)?;
            let tr_fit = fit_coxnet_core(
                x_tr.as_ref(),
                &dur_tr,
                &ev_tr,
                &w_tr,
                &config.coxnet,
                Some(&lambdas),
            )?;
            let tr_blocks = CoxTimeBlocks::build(&dur_tr, &ev_tr, &w_tr)?;

            let mut fold_dev = Vec::with_capacity(n_lam);
            let mut eta_full = vec![0.0_f64; n_act];
            let mut eta_tr = vec![0.0_f64; n_tr];
            for lam_idx in 0..n_lam {
                eta_full.fill(0.0);
                for j in 0..p {
                    let bj = tr_fit.coefficients[(j, lam_idx)];
                    if bj != 0.0 {
                        for (loc, &orig) in active_rows.iter().enumerate() {
                            eta_full[loc] += x[(orig, j)] * bj;
                        }
                    }
                }
                for (tr_pos, &loc) in train_locs.iter().enumerate() {
                    eta_tr[tr_pos] = eta_full[loc];
                }
                let ll_full = full_blocks.eval_ll_only(&eta_full, config.coxnet.tie_method)?;
                let ll_tr = tr_blocks.eval_ll_only(&eta_tr, config.coxnet.tie_method)?;
                let cv_k = ll_full - ll_tr;
                let d_k = (-2.0 * cv_k) / w_fold.max(1e-15);
                fold_dev.push(d_k);
            }
            Ok((w_fold, fold_dev))
        })
        .collect::<SoResult<Vec<_>>>()?;

    let total_w: f64 = fold_results.iter().map(|(w, _)| *w).sum();
    let k_folds = fold_results.len();
    let mut cvm = vec![0.0_f64; n_lam];
    let mut cvsd = vec![0.0_f64; n_lam];

    for l in 0..n_lam {
        let mut mean_acc = NeumaierSum::new();
        for (wk, dk) in &fold_results {
            mean_acc.add((*wk / total_w) * dk[l]);
        }
        let mu = mean_acc.sum();
        cvm[l] = mu;

        let mut var_acc = NeumaierSum::new();
        for (wk, dk) in &fold_results {
            let diff = dk[l] - mu;
            var_acc.add((*wk / total_w) * diff * diff);
        }
        cvsd[l] = (var_acc.sum() / ((k_folds - 1) as f64)).max(0.0).sqrt();
    }

    let mut best_idx = 0usize;
    let mut best_val = f64::INFINITY;
    for (idx, &v) in cvm.iter().enumerate() {
        if v < best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    let lambda_min = lambdas[best_idx];
    let threshold_1se = cvm[best_idx] + cvsd[best_idx];

    let mut one_se_idx = best_idx;
    let mut lambda_1se = lambda_min;
    for (idx, (&lam, &val)) in lambdas.iter().zip(cvm.iter()).enumerate() {
        if lam >= lambda_min && val <= threshold_1se && lam >= lambda_1se {
            one_se_idx = idx;
            lambda_1se = lam;
        }
    }

    Ok(CvCoxnetResult {
        lambdas,
        cvm,
        cvsd,
        best_idx,
        one_se_idx,
        lambda_min,
        lambda_1se,
        full_fit,
    })
}
