//! Shared Frailty Cox Proportional Hazards ([`SharedFrailtyCox`], Klein 1992;
//! Therneau, Grambsch & Pankratz 2003) and Aalen Additive Hazard Regression
//! ([`AalenAdditiveModel`], Aalen 1989).
//!
//! - [`SharedFrailtyCox`] supports:
//!   - Exact Gamma shared frailty ($z_g \sim \operatorname{Gamma}(\nu, \nu)$, $\theta = \nu^{-1}$)
//!     maximizing the exact closed-form marginal profile log-likelihood with cancellation-free
//!     telescoping $\Phi_\Gamma(\nu, D_g)$ for small $\theta$, Kendall's $\hat{\tau}$, block-Schur
//!     fixed-effect covariance, effective degrees of freedom, and 50:50 $\frac{1}{2}\chi^2_0 +
//!     \frac{1}{2}\chi^2_1$ boundary likelihood-ratio frailty test.
//!   - Log-Normal shared frailty ($u_g \sim \mathcal{N}(0, \theta)$) via Laplace penalized partial
//!     likelihood and optional 20-point Gauss–Hermite quadrature refinement.
//! - [`AalenAdditiveModel`] implements cancellation-free descending suffix-Gram accumulation
//!   $G_k = \sum_{i \in R_k} \tilde{x}_i \tilde{x}_i^\top$, exact $O(d^3)$ increments
//!   $d\hat{B}(\tau_k)$ and covariance $\widehat{\operatorname{Cov}}(\hat{B}(t))$, and
//!   variance-inverse or uniform integrated Aalen hypothesis tests.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, Weights, validate_positive};
use so_linalg::{CholeskySolver, Mat, MatRef, SymEigSolver, mat_mul, mat_vec_mul};
use so_optim::brent_min;
use so_special::{NeumaierSum, gauss_hermite_nodes_weights, lgamma, logsumexp, norm_sf};

use crate::cox::{TieMethod, prepare_typed_weights};
use crate::utils::{
    build_wald_inference, chisq_sf, invert_info_matrix, resolve_col_names, serde_mat,
    solve_damped_spd, std_errors_from_vcov, symmetrize, validate_alpha, validate_design_survival,
};

/// Frailty random-effect distribution for [`SharedFrailtyCox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrailtyDist {
    /// Gamma shared frailty $z_g = e^{u_g} \sim \operatorname{Gamma}(1/\theta, 1/\theta)$.
    #[default]
    Gamma,
    /// Log-Normal shared frailty $u_g \sim \mathcal{N}(0, \theta)$.
    LogNormal,
}

/// Configuration for [`SharedFrailtyCox::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SharedFrailtyConfig {
    /// Frailty distribution (`Gamma` or `LogNormal`; default `Gamma`).
    pub dist: FrailtyDist,
    /// Tied-event approximation (`Breslow` or `Efron`; default `Breslow`).
    pub tie_method: TieMethod,
    /// Number of Gauss–Hermite quadrature nodes for `LogNormal` refinement (default `20`).
    pub n_quad: usize,
    /// Apply Gauss–Hermite quadrature refinement for `LogNormal` frailty (default `true`).
    pub use_ghq: bool,
    /// Maximum inner PPL/EM iterations (default `200`).
    pub max_iter: usize,
    /// Convergence tolerance (default `1e-8`).
    pub tol: f64,
    /// Two-sided Wald significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Optional covariate column names.
    pub col_names: Option<Vec<String>>,
}

impl Default for SharedFrailtyConfig {
    fn default() -> Self {
        Self {
            dist: FrailtyDist::Gamma,
            tie_method: TieMethod::Breslow,
            n_quad: 20,
            use_ghq: true,
            max_iter: 200,
            tol: 1e-8,
            alpha: 0.05,
            col_names: None,
        }
    }
}

/// Fitted Shared Frailty Cox PH model returned by [`SharedFrailtyCox::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SharedFrailtyFit {
    /// Frailty distribution used.
    pub dist: FrailtyDist,
    /// Covariate column names.
    pub col_names: Vec<String>,
    /// Estimated fixed-effect coefficients $\hat{\beta}$.
    pub coefficients: Vec<f64>,
    /// Standard errors of $\hat{\beta}$ from the block-Schur penalized information matrix.
    pub std_errors: Vec<f64>,
    /// Wald $z$-statistics for $\hat{\beta}$.
    pub z_values: Vec<f64>,
    /// Two-sided Wald p-values for $\hat{\beta}$.
    pub p_values: Vec<f64>,
    /// Fixed-effect asymptotic covariance matrix ($p \times p$).
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Estimated frailty variance $\hat{\theta} \ge 0$.
    pub frailty_variance: f64,
    /// Cluster IDs in canonical ascending order (length $G$).
    pub cluster_ids: Vec<usize>,
    /// Estimated cluster log-frailties $\hat{u}_g$ (length $G$).
    pub cluster_log_frailties: Vec<f64>,
    /// Estimated cluster multiplicative frailties $\hat{z}_g = e^{\hat{u}_g}$ (length $G$).
    pub cluster_frailties: Vec<f64>,
    /// Kendall's $\hat{\tau} = \hat{\theta} / (\hat{\theta} + 2)$ (`Some` for `Gamma`, `None` for `LogNormal`).
    pub kendall_tau: Option<f64>,
    /// Effective degrees of freedom of the penalized frailty model.
    pub edf: f64,
    /// Marginal (or Laplace/GHQ) profile log-likelihood at $\hat{\theta}$.
    pub marginal_log_likelihood: f64,
    /// Null (no-frailty, $\theta = 0$) Cox partial log-likelihood.
    pub null_frailty_log_likelihood: f64,
    /// Boundary likelihood-ratio test statistic $T_{\text{LR}} = 2\max(0, \ell_{\text{marg}}(\hat{\theta}) - \ell_0)$.
    pub frailty_lr_stat: f64,
    /// 50:50 mixture $\frac{1}{2}\chi^2_0 + \frac{1}{2}\chi^2_1$ boundary p-value for $H_0: \theta = 0$.
    pub frailty_lr_p_value: f64,
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Number of events.
    pub n_events: usize,
    /// Number of clusters $G$.
    pub n_clusters: usize,
}

/// Shared Frailty Cox Proportional Hazards entry point.
#[derive(Debug, Clone, Copy)]
pub struct SharedFrailtyCox;

/// Pre-indexed risk blocks for shared-frailty Cox models.
struct FrailtyBlocks {
    order: Vec<usize>,
    block_starts: Vec<usize>,
    block_ends: Vec<usize>,
    block_times: Vec<f64>,
    block_d: Vec<f64>,
    block_m: Vec<usize>,
    row_block: Vec<usize>,
    events: Vec<bool>,
    cluster_idx: Vec<usize>,
    cluster_events: Vec<usize>,
    n_clusters: usize,
}

impl FrailtyBlocks {
    fn build(
        durations: &[f64],
        events: &[bool],
        clusters: &[usize],
    ) -> SoResult<(Self, Vec<usize>)> {
        let n = durations.len();
        let mut id_map: BTreeMap<usize, usize> = BTreeMap::new();
        for &cid in clusters {
            let next = id_map.len();
            id_map.entry(cid).or_insert(next);
        }
        let cluster_ids: Vec<usize> = id_map.keys().copied().collect();
        let n_clusters = cluster_ids.len();
        if n_clusters < 2 {
            return Err(SoError::InvalidInput(format!(
                "SharedFrailtyCox requires at least 2 clusters, got {n_clusters}"
            )));
        }

        let mut cluster_idx = Vec::with_capacity(n);
        let mut cluster_events = vec![0usize; n_clusters];
        for (i, &cid) in clusters.iter().enumerate() {
            let g = id_map[&cid];
            cluster_idx.push(g);
            if events[i] {
                cluster_events[g] += 1;
            }
        }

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
        let mut block_m = Vec::new();
        let mut row_block = vec![0usize; n];
        let mut total_ev = 0usize;

        let mut pos = 0usize;
        while pos < n {
            let t = durations[order[pos]];
            let st = pos;
            let k = block_times.len();
            let mut m_k = 0usize;
            while pos < n && durations[order[pos]] == t {
                let r = order[pos];
                row_block[r] = k;
                if events[r] {
                    m_k += 1;
                    total_ev += 1;
                }
                pos += 1;
            }
            block_starts.push(st);
            block_ends.push(pos);
            block_times.push(t);
            block_d.push(m_k as f64);
            block_m.push(m_k);
        }

        if total_ev == 0 {
            return Err(SoError::InsufficientObservations {
                context: "SharedFrailtyCox::fit (observed events)".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        Ok((
            Self {
                order,
                block_starts,
                block_ends,
                block_times,
                block_d,
                block_m,
                row_block,
                events: events.to_vec(),
                cluster_idx,
                cluster_events,
                n_clusters,
            },
            cluster_ids,
        ))
    }

    /// Evaluate Cox partial log-likelihood, score wrt `beta`, and Fisher info wrt `beta`
    /// given fixed cluster offsets `u_cluster`.
    fn eval_cox_beta(
        &self,
        x: MatRef<'_, f64>,
        beta: &[f64],
        u_cluster: &[f64],
        tie_method: TieMethod,
    ) -> SoResult<(f64, Vec<f64>, Mat<f64>)> {
        let n = x.nrows();
        let p = x.ncols();
        let kb = self.block_times.len();

        let mut eta = vec![0.0_f64; n];
        let mut eta_max = f64::NEG_INFINITY;
        for i in 0..n {
            let mut s = u_cluster[self.cluster_idx[i]];
            for j in 0..p {
                s += x[(i, j)] * beta[j];
            }
            eta[i] = s;
            eta_max = eta_max.max(s);
        }

        let mut s0 = 0.0_f64;
        let mut s1 = vec![0.0_f64; p];
        let mut s2 = Mat::<f64>::zeros(p, p);

        let mut ll = NeumaierSum::new();
        let mut grad = vec![0.0_f64; p];
        let mut info = Mat::<f64>::zeros(p, p);

        for k in (0..kb).rev() {
            let mut d0 = 0.0_f64;
            let mut d1 = vec![0.0_f64; p];
            let mut d2 = Mat::<f64>::zeros(p, p);

            for &r in &self.order[self.block_starts[k]..self.block_ends[k]] {
                let e = (eta[r] - eta_max).exp();
                s0 += e;
                for a in 0..p {
                    let xa = x[(r, a)];
                    s1[a] += e * xa;
                    for c in 0..=a {
                        s2[(a, c)] += e * xa * x[(r, c)];
                    }
                }
                if self.events[r] {
                    d0 += e;
                    for a in 0..p {
                        let xa = x[(r, a)];
                        d1[a] += e * xa;
                        for c in 0..=a {
                            d2[(a, c)] += e * xa * x[(r, c)];
                        }
                    }
                }
            }

            let m_k = self.block_m[k];
            let d_k = self.block_d[k];
            if m_k > 0 {
                for &r in &self.order[self.block_starts[k]..self.block_ends[k]] {
                    if self.events[r] {
                        ll.add(eta[r] - eta_max);
                        for a in 0..p {
                            grad[a] += x[(r, a)];
                        }
                    }
                }
                match tie_method {
                    TieMethod::Breslow | TieMethod::Exact => {
                        if s0 <= 0.0 || !s0.is_finite() {
                            return Err(SoError::NumericalInstability(
                                "SharedFrailtyCox: risk set vanished".to_owned(),
                            ));
                        }
                        ll.add(-d_k * s0.ln());
                        for a in 0..p {
                            let xb_a = s1[a] / s0;
                            grad[a] -= d_k * xb_a;
                            for c in 0..=a {
                                let xb_c = s1[c] / s0;
                                info[(a, c)] += d_k * (s2[(a, c)] / s0 - xb_a * xb_c);
                            }
                        }
                    }
                    TieMethod::Efron => {
                        let mf = m_k as f64;
                        for l in 0..m_k {
                            let frac = (l as f64) / mf;
                            let sl = (s0 - frac * d0).max(1e-300);
                            ll.add(-sl.ln());
                            for a in 0..p {
                                let s1l_a = s1[a] - frac * d1[a];
                                let xb_a = s1l_a / sl;
                                grad[a] -= xb_a;
                                for c in 0..=a {
                                    let s1l_c = s1[c] - frac * d1[c];
                                    let xb_c = s1l_c / sl;
                                    let s2l_ac = s2[(a, c)] - frac * d2[(a, c)];
                                    info[(a, c)] += s2l_ac / sl - xb_a * xb_c;
                                }
                            }
                        }
                    }
                }
            }
        }
        for a in 0..p {
            for c in 0..a {
                info[(c, a)] = info[(a, c)];
            }
        }
        Ok((ll.sum(), grad, info))
    }

    /// Evaluate full Cox partial log-likelihood, score $(g_\beta, g_u)$, and exact
    /// Fisher information blocks $(I_{\beta\beta}, I_{\beta u}, I_{uu})$.
    #[allow(
        clippy::type_complexity,
        reason = "internal Cox Fisher block bundle for Schur-complement Newton and edf"
    )]
    fn eval_cox_full_blocks(
        &self,
        x: MatRef<'_, f64>,
        beta: &[f64],
        u_cluster: &[f64],
        tie_method: TieMethod,
    ) -> SoResult<(f64, Vec<f64>, Vec<f64>, Mat<f64>, Mat<f64>, Mat<f64>)> {
        let n = x.nrows();
        let p = x.ncols();
        let g_cnt = self.n_clusters;
        let kb = self.block_times.len();

        let mut eta = vec![0.0_f64; n];
        let mut eta_max = f64::NEG_INFINITY;
        for i in 0..n {
            let mut s = u_cluster[self.cluster_idx[i]];
            for j in 0..p {
                s += x[(i, j)] * beta[j];
            }
            eta[i] = s;
            eta_max = eta_max.max(s);
        }

        let mut s0 = 0.0_f64;
        let mut sx = vec![0.0_f64; p];
        let mut sxx = Mat::<f64>::zeros(p, p);
        let mut su = vec![0.0_f64; g_cnt];
        let mut sxu = Mat::<f64>::zeros(p, g_cnt);

        let mut ll = NeumaierSum::new();
        let mut g_b = vec![0.0_f64; p];
        let mut g_u = vec![0.0_f64; g_cnt];
        let mut i_bb = Mat::<f64>::zeros(p, p);
        let mut i_bu = Mat::<f64>::zeros(p, g_cnt);
        let mut i_uu = Mat::<f64>::zeros(g_cnt, g_cnt);

        for k in (0..kb).rev() {
            let mut d0 = 0.0_f64;
            let mut dx = vec![0.0_f64; p];
            let mut dxx = Mat::<f64>::zeros(p, p);
            let mut du = vec![0.0_f64; g_cnt];
            let mut dxu = Mat::<f64>::zeros(p, g_cnt);

            for &r in &self.order[self.block_starts[k]..self.block_ends[k]] {
                let e = (eta[r] - eta_max).exp();
                let cg = self.cluster_idx[r];
                s0 += e;
                su[cg] += e;
                for a in 0..p {
                    let xa = x[(r, a)];
                    sx[a] += e * xa;
                    sxu[(a, cg)] += e * xa;
                    for c in 0..=a {
                        sxx[(a, c)] += e * xa * x[(r, c)];
                    }
                }
                if self.events[r] {
                    d0 += e;
                    du[cg] += e;
                    for a in 0..p {
                        let xa = x[(r, a)];
                        dx[a] += e * xa;
                        dxu[(a, cg)] += e * xa;
                        for c in 0..=a {
                            dxx[(a, c)] += e * xa * x[(r, c)];
                        }
                    }
                }
            }

            let m_k = self.block_m[k];
            let d_k = self.block_d[k];
            if m_k > 0 {
                for &r in &self.order[self.block_starts[k]..self.block_ends[k]] {
                    if self.events[r] {
                        ll.add(eta[r] - eta_max);
                        g_u[self.cluster_idx[r]] += 1.0;
                        for a in 0..p {
                            g_b[a] += x[(r, a)];
                        }
                    }
                }
                let steps = match tie_method {
                    TieMethod::Breslow | TieMethod::Exact => 1usize,
                    TieMethod::Efron => m_k,
                };
                let w_step = if steps == 1 { d_k } else { 1.0 };
                let mf = m_k as f64;
                for l in 0..steps {
                    let frac = if steps == 1 { 0.0 } else { (l as f64) / mf };
                    let sl = (s0 - frac * d0).max(1e-300);
                    ll.add(-w_step * sl.ln());
                    let xb: Vec<f64> = (0..p).map(|a| (sx[a] - frac * dx[a]) / sl).collect();
                    let ub: Vec<f64> = (0..g_cnt).map(|g| (su[g] - frac * du[g]) / sl).collect();
                    for a in 0..p {
                        g_b[a] -= w_step * xb[a];
                        for c in 0..=a {
                            let s2 = sxx[(a, c)] - frac * dxx[(a, c)];
                            i_bb[(a, c)] += w_step * (s2 / sl - xb[a] * xb[c]);
                        }
                        for g in 0..g_cnt {
                            let s_ag = sxu[(a, g)] - frac * dxu[(a, g)];
                            i_bu[(a, g)] += w_step * (s_ag / sl - xb[a] * ub[g]);
                        }
                    }
                    for g in 0..g_cnt {
                        g_u[g] -= w_step * ub[g];
                        i_uu[(g, g)] += w_step * (ub[g] - ub[g] * ub[g]);
                        for h in 0..g {
                            i_uu[(g, h)] -= w_step * ub[g] * ub[h];
                        }
                    }
                }
            }
        }
        for a in 0..p {
            for c in 0..a {
                i_bb[(c, a)] = i_bb[(a, c)];
            }
        }
        for g in 0..g_cnt {
            for h in 0..g {
                i_uu[(h, g)] = i_uu[(g, h)];
            }
        }
        Ok((ll.sum(), g_b, g_u, i_bb, i_bu, i_uu))
    }

    /// Compute Breslow baseline cumulative hazard $H_0(T_i)$ and cluster cumulative exposures $E_g$.
    fn cluster_exposures(
        &self,
        x: MatRef<'_, f64>,
        beta: &[f64],
        z_cluster: &[f64],
        tie_method: TieMethod,
    ) -> (Vec<f64>, Vec<f64>, f64) {
        let n = x.nrows();
        let p = x.ncols();
        let kb = self.block_times.len();

        let mut exp_xb = vec![0.0_f64; n];
        for i in 0..n {
            let mut xb = 0.0_f64;
            for j in 0..p {
                xb += x[(i, j)] * beta[j];
            }
            exp_xb[i] = xb.exp();
        }

        let mut s0_arr = vec![0.0_f64; kb];
        let mut d0_arr = vec![0.0_f64; kb];
        let mut run = 0.0_f64;
        for k in (0..kb).rev() {
            let mut dk_e = 0.0_f64;
            for &r in &self.order[self.block_starts[k]..self.block_ends[k]] {
                let ze = z_cluster[self.cluster_idx[r]] * exp_xb[r];
                run += ze;
                if self.events[r] {
                    dk_e += ze;
                }
            }
            s0_arr[k] = run;
            d0_arr[k] = dk_e;
        }

        let mut h0_block = vec![0.0_f64; kb];
        let mut cum = 0.0_f64;
        let mut sum_log_dh0_xb = 0.0_f64;
        for k in 0..kb {
            let m_k = self.block_m[k];
            let d_k = self.block_d[k];
            if m_k > 0 {
                let dh = match tie_method {
                    TieMethod::Breslow | TieMethod::Exact => d_k / s0_arr[k].max(1e-300),
                    TieMethod::Efron => {
                        let mf = m_k as f64;
                        let mut acc = 0.0_f64;
                        for l in 0..m_k {
                            let frac = (l as f64) / mf;
                            acc += 1.0 / (s0_arr[k] - frac * d0_arr[k]).max(1e-300);
                        }
                        acc
                    }
                };
                cum += dh;
                let per_ev_dh = (dh / (m_k as f64)).max(1e-300);
                for &r in &self.order[self.block_starts[k]..self.block_ends[k]] {
                    if self.events[r] {
                        let mut xb = 0.0_f64;
                        for j in 0..p {
                            xb += x[(r, j)] * beta[j];
                        }
                        sum_log_dh0_xb += per_ev_dh.ln() + xb;
                    }
                }
            }
            h0_block[k] = cum;
        }

        let mut e_g = vec![0.0_f64; self.n_clusters];
        for i in 0..n {
            let h_i = h0_block[self.row_block[i]];
            e_g[self.cluster_idx[i]] += h_i * exp_xb[i];
        }
        (h0_block, e_g, sum_log_dh0_xb)
    }
}

/// Exact cancellation-free Gamma marginal term
/// $\Phi_\Gamma(\nu, D) = \ln\Gamma(\nu + D) - \ln\Gamma(\nu) + \nu\ln\nu - (\nu + D)\ln(\nu + D) + D$.
fn phi_gamma(nu: f64, d: usize) -> f64 {
    if d == 0 {
        return 0.0;
    }
    let df = d as f64;
    if nu <= 1e4 {
        lgamma(nu + df) - lgamma(nu) + nu * nu.ln() - (nu + df) * (nu + df).ln() + df
    } else {
        // Exact finite telescoping sum avoiding catastrophic lgamma cancellation at large nu.
        let mut s = NeumaierSum::new();
        let denom = nu + df;
        for m in 0..d {
            let ratio = ((m as f64) - df) / denom;
            s.add(ratio.ln_1p());
        }
        let u = df / nu;
        let tail = if u < 1e-3 {
            let u2 = u * u;
            let u3 = u2 * u;
            let u4 = u2 * u2;
            nu * (0.5 * u2 - (1.0 / 3.0) * u3 + 0.25 * u4 - 0.2 * u4 * u)
        } else {
            df - nu * u.ln_1p()
        };
        s.sum() + tail
    }
}

/// Internal tuple `(beta, u_cluster, z_cluster, marginal_log_lik)` for shared-frailty inner solvers.
type FrailtyInnerSol = (Vec<f64>, Vec<f64>, Vec<f64>, f64);

/// Solve fixed-theta Gamma shared frailty inner problem and return `(beta, u, z, marginal_ll)`.
fn solve_gamma_inner(
    blocks: &FrailtyBlocks,
    x: MatRef<'_, f64>,
    theta: f64,
    tie_method: TieMethod,
    max_iter: usize,
    tol: f64,
    beta_init: &[f64],
) -> SoResult<FrailtyInnerSol> {
    let p = x.ncols();
    let g_cnt = blocks.n_clusters;
    let nu = 1.0 / theta;

    let mut beta = beta_init.to_vec();
    let mut z = vec![1.0_f64; g_cnt];
    let mut u = vec![0.0_f64; g_cnt];

    for _ in 0..max_iter {
        let prev_beta = beta.clone();
        let prev_u = u.clone();

        // Update beta via damped Newton with fixed offset u.
        if p > 0 {
            let (mut cur_ll, mut grad, mut info) =
                blocks.eval_cox_beta(x, &beta, &u, tie_method)?;
            for _ in 0..10 {
                let step = solve_damped_spd(info.as_ref(), &grad)?;
                let snorm = step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if snorm <= 1e-10 {
                    break;
                }
                let mut alpha = 1.0_f64;
                let mut accepted = false;
                let mut trial = vec![0.0_f64; p];
                for _ in 0..15 {
                    for j in 0..p {
                        trial[j] = beta[j] + alpha * step[j];
                    }
                    if let Ok((ll_t, g_t, i_t)) = blocks.eval_cox_beta(x, &trial, &u, tie_method)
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

        // Exact closed-form Gamma frailty update (inner fixed-point polish on z_g).
        for _ in 0..15 {
            let (_, e_g, _) = blocks.cluster_exposures(x, &beta, &z, tie_method);
            let mut max_dz = 0.0_f64;
            for g in 0..g_cnt {
                let dg = blocks.cluster_events[g] as f64;
                let z_new = ((nu + dg) / (nu + e_g[g])).clamp(1e-12, 1e12);
                max_dz = max_dz.max((z_new - z[g]).abs());
                z[g] = z_new;
                u[g] = z_new.ln();
            }
            if max_dz <= 1e-12 {
                break;
            }
        }

        let db = beta
            .iter()
            .zip(prev_beta.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let du = u
            .iter()
            .zip(prev_u.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if db <= tol && du <= tol {
            break;
        }
    }

    let (ll_cox, _, _) = blocks.eval_cox_beta(x, &beta, &u, tie_method)?;
    let mut pen_sum = NeumaierSum::new();
    for g in 0..g_cnt {
        pen_sum.add(nu * u[g] + phi_gamma(nu, blocks.cluster_events[g]));
    }
    Ok((beta, u, z, ll_cox + pen_sum.sum()))
}

/// Solve fixed-theta Log-Normal Laplace PPL via block-Schur damped Newton on $(\beta, u)$.
fn solve_lognormal_laplace(
    blocks: &FrailtyBlocks,
    x: MatRef<'_, f64>,
    theta: f64,
    tie_method: TieMethod,
    max_iter: usize,
    tol: f64,
    beta_init: &[f64],
) -> SoResult<(Vec<f64>, Vec<f64>, f64)> {
    let p = x.ncols();
    let g_cnt = blocks.n_clusters;
    let inv_theta = 1.0 / theta;

    let mut beta = beta_init.to_vec();
    let mut u = vec![0.0_f64; g_cnt];

    let eval_ppl = |b: &[f64], u_vec: &[f64]| -> SoResult<f64> {
        let (ll, _, _) = blocks.eval_cox_beta(x, b, u_vec, tie_method)?;
        let quad: f64 = u_vec.iter().map(|&ug| ug * ug).sum();
        Ok(ll - 0.5 * inv_theta * quad)
    };

    let mut cur_ppl = eval_ppl(&beta, &u)?;
    for _ in 0..max_iter {
        let (_, g_b, mut g_u, i_bb, i_bu, mut h_uu) =
            blocks.eval_cox_full_blocks(x, &beta, &u, tie_method)?;
        for g in 0..g_cnt {
            g_u[g] -= inv_theta * u[g];
            h_uu[(g, g)] += inv_theta;
        }
        let chol_uu = CholeskySolver::factor(h_uu.as_ref())?;
        let h_uu_inv_gu = chol_uu.solve(so_linalg::col_ref_from_slice(&g_u))?;
        let h_uu_inv_gu_vec = so_linalg::col_to_vec(h_uu_inv_gu.as_ref());

        let (step_b, step_u) = if p > 0 {
            let h_uu_inv_iub = chol_uu.solve_mat(i_bu.as_ref().transpose())?;
            let schur_sub = mat_mul(i_bu.as_ref(), h_uu_inv_iub.as_ref())?;
            let mut h_eff = Mat::from_fn(p, p, |a, b| i_bb[(a, b)] - schur_sub[(a, b)]);
            symmetrize(&mut h_eff)?;
            let ibu_gu = mat_vec_mul(i_bu.as_ref(), &h_uu_inv_gu_vec)?;
            let rhs_b: Vec<f64> = g_b
                .iter()
                .zip(ibu_gu.iter())
                .map(|(&gb, &c)| gb - c)
                .collect();
            let sb = solve_damped_spd(h_eff.as_ref(), &rhs_b)?;
            let corr_u = mat_vec_mul(h_uu_inv_iub.as_ref(), &sb)?;
            let su: Vec<f64> = h_uu_inv_gu_vec
                .iter()
                .zip(corr_u.iter())
                .map(|(&a, &c)| a - c)
                .collect();
            (sb, su)
        } else {
            (Vec::new(), h_uu_inv_gu_vec)
        };

        let snorm = step_b
            .iter()
            .chain(step_u.iter())
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        if snorm <= tol {
            break;
        }

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut b_try = vec![0.0_f64; p];
        let mut u_try = vec![0.0_f64; g_cnt];
        for _ in 0..20 {
            for j in 0..p {
                b_try[j] = beta[j] + alpha * step_b[j];
            }
            for g in 0..g_cnt {
                u_try[g] = (u[g] + alpha * step_u[g]).clamp(-15.0, 15.0);
            }
            if let Ok(ppl_t) = eval_ppl(&b_try, &u_try)
                && ppl_t.is_finite()
                && ppl_t >= cur_ppl - 1e-12
            {
                beta.copy_from_slice(&b_try);
                u.copy_from_slice(&u_try);
                cur_ppl = ppl_t;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted || alpha * snorm <= tol {
            break;
        }
    }

    let (_, _, _, _, _, mut h_uu) = blocks.eval_cox_full_blocks(x, &beta, &u, tie_method)?;
    for g in 0..g_cnt {
        h_uu[(g, g)] += inv_theta;
    }
    let chol_uu = CholeskySolver::factor(h_uu.as_ref())?;
    let lap_ll = cur_ppl - 0.5 * (g_cnt as f64) * theta.ln() - 0.5 * chol_uu.log_det();
    Ok((beta, u, lap_ll))
}

/// Optional Gauss–Hermite quadrature refinement for Log-Normal shared frailty.
fn refine_lognormal_ghq(
    blocks: &FrailtyBlocks,
    x: MatRef<'_, f64>,
    theta: f64,
    tie_method: TieMethod,
    n_quad: usize,
    beta_init: &[f64],
    u_init: &[f64],
) -> SoResult<FrailtyInnerSol> {
    let p = x.ncols();
    let g_cnt = blocks.n_clusters;
    let (gh_x, gh_w) = gauss_hermite_nodes_weights(n_quad.max(5));
    let scale_u = (2.0 * theta).sqrt();
    let log_sqrt_pi = 0.5 * PI.ln();
    let u_nodes: Vec<f64> = gh_x.iter().map(|&xq| scale_u * xq).collect();
    let exp_u_nodes: Vec<f64> = u_nodes.iter().map(|&uq| uq.exp()).collect();
    let log_w_nodes: Vec<f64> = gh_w.iter().map(|&wq| wq.ln() - log_sqrt_pi).collect();

    let mut beta = beta_init.to_vec();
    let mut u_post = u_init.to_vec();
    let mut z_post: Vec<f64> = u_init.iter().map(|&ug| ug.exp()).collect();
    let mut log_terms = vec![0.0_f64; u_nodes.len()];

    for _ in 0..40 {
        let prev_b = beta.clone();
        let (_, e_g, _) = blocks.cluster_exposures(x, &beta, &z_post, tie_method);
        for g in 0..g_cnt {
            let dg = blocks.cluster_events[g] as f64;
            let eg = e_g[g];
            for (q, (&uq, (&euq, &lwq))) in u_nodes
                .iter()
                .zip(exp_u_nodes.iter().zip(log_w_nodes.iter()))
                .enumerate()
            {
                log_terms[q] = lwq + dg * uq - euq * eg;
            }
            let lse = logsumexp(&log_terms);
            let mut ez = 0.0_f64;
            let mut eu = 0.0_f64;
            for (q, (&uq, &euq)) in u_nodes.iter().zip(exp_u_nodes.iter()).enumerate() {
                let pq = (log_terms[q] - lse).exp();
                ez += pq * euq;
                eu += pq * uq;
            }
            z_post[g] = ez.clamp(1e-12, 1e12);
            u_post[g] = eu;
        }
        let log_z: Vec<f64> = z_post.iter().map(|&zg| zg.ln()).collect();
        if p > 0 {
            let (mut cur_ll, mut grad, mut info) =
                blocks.eval_cox_beta(x, &beta, &log_z, tie_method)?;
            for _ in 0..6 {
                let step = solve_damped_spd(info.as_ref(), &grad)?;
                let snorm = step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if snorm <= 1e-9 {
                    break;
                }
                let mut alpha = 1.0_f64;
                let mut trial = vec![0.0_f64; p];
                let mut ok = false;
                for _ in 0..10 {
                    for j in 0..p {
                        trial[j] = beta[j] + alpha * step[j];
                    }
                    if let Ok((ll_t, g_t, i_t)) =
                        blocks.eval_cox_beta(x, &trial, &log_z, tie_method)
                        && ll_t.is_finite()
                        && ll_t >= cur_ll - 1e-12
                    {
                        beta.copy_from_slice(&trial);
                        cur_ll = ll_t;
                        grad = g_t;
                        info = i_t;
                        ok = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if !ok {
                    break;
                }
            }
        }
        let db = beta
            .iter()
            .zip(prev_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if db <= 1e-7 {
            break;
        }
    }

    // Evaluate profile GHQ marginal log-likelihood matching exact null baseline at theta -> 0.
    let (_, e_g, _) = blocks.cluster_exposures(x, &beta, &z_post, tie_method);
    let log_z: Vec<f64> = z_post.iter().map(|&zg| zg.ln()).collect();
    let (ll_cox_z, _, _) = blocks.eval_cox_beta(x, &beta, &log_z, tie_method)?;
    let mut ghq_corr = NeumaierSum::new();
    for g in 0..g_cnt {
        let dg = blocks.cluster_events[g] as f64;
        let eg = e_g[g];
        for (q, (&uq, (&euq, &lwq))) in u_nodes
            .iter()
            .zip(exp_u_nodes.iter().zip(log_w_nodes.iter()))
            .enumerate()
        {
            log_terms[q] = lwq + dg * uq - euq * eg;
        }
        let lse = logsumexp(&log_terms);
        // Relate GHQ profile log-lik to Cox partial log-lik:
        // sum_i delta_i (ln h0 + xb) = ll_cox(beta, log_z) - sum_g (D_g log_z_g - z_g E_g)
        ghq_corr.add(lse - (dg * log_z[g] - z_post[g] * eg));
    }
    Ok((beta, u_post, z_post, ll_cox_z + ghq_corr.sum()))
}

/// Compute block-Schur fixed-effect covariance and effective degrees of freedom from penalized Hessian.
fn compute_frailty_vcov_and_edf(
    blocks: &FrailtyBlocks,
    x: MatRef<'_, f64>,
    beta: &[f64],
    u: &[f64],
    pen_diag: &[f64],
    tie_method: TieMethod,
) -> SoResult<(Mat<f64>, f64)> {
    let p = x.ncols();
    let g_cnt = blocks.n_clusters;
    let (_, _, _, i_bb, i_bu, mut h_uu) = blocks.eval_cox_full_blocks(x, beta, u, tie_method)?;
    for g in 0..g_cnt {
        h_uu[(g, g)] += pen_diag[g];
    }
    let chol_uu = CholeskySolver::factor(h_uu.as_ref())?;
    let h_uu_inv = chol_uu.inverse()?;

    if p == 0 {
        let mut tr_pen = 0.0_f64;
        for g in 0..g_cnt {
            tr_pen += h_uu_inv[(g, g)] * pen_diag[g];
        }
        let edf = ((g_cnt as f64) - tr_pen).max(0.0);
        return Ok((Mat::<f64>::zeros(0, 0), edf));
    }

    let h_uu_inv_iub = chol_uu.solve_mat(i_bu.as_ref().transpose())?;
    let schur_sub = mat_mul(i_bu.as_ref(), h_uu_inv_iub.as_ref())?;
    let mut h_eff = Mat::from_fn(p, p, |a, b| i_bb[(a, b)] - schur_sub[(a, b)]);
    symmetrize(&mut h_eff)?;
    let (vcov, _) = invert_info_matrix(h_eff.as_ref())?;

    // (u, u) diagonal of H_PPL^{-1}: (H_uu^{-1})_{gg} + (H_uu^{-1} I_{ub} Vcov I_{bu} H_uu^{-1})_{gg}.
    let v_tmp = mat_mul(h_uu_inv_iub.as_ref(), vcov.as_ref())?;
    let mut tr_pen = 0.0_f64;
    for g in 0..g_cnt {
        let mut extra = 0.0_f64;
        for j in 0..p {
            extra += v_tmp[(g, j)] * h_uu_inv_iub[(g, j)];
        }
        tr_pen += (h_uu_inv[(g, g)] + extra) * pen_diag[g];
    }
    let edf = ((p + g_cnt) as f64 - tr_pen).max(p as f64);
    Ok((vcov, edf))
}

impl SharedFrailtyCox {
    /// Fit a Shared Frailty Cox Proportional Hazards model with cluster grouping `clusters`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, mismatched dimensions, fewer than 2 clusters,
    /// zero observed events, or unsupported tie method.
    pub fn fit(
        x: MatRef<'_, f64>,
        durations: &[f64],
        events: &[bool],
        clusters: &[usize],
        config: &SharedFrailtyConfig,
    ) -> SoResult<SharedFrailtyFit> {
        validate_design_survival(x, durations, events, false, true)?;
        let n = durations.len();
        let p = x.ncols();
        if clusters.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "SharedFrailtyCox::fit clusters".to_owned(),
                expected: n,
                actual: clusters.len(),
            });
        }
        if config.tie_method == TieMethod::Exact {
            return Err(SoError::UnsupportedOperation(
                "SharedFrailtyCox supports TieMethod::Breslow and TieMethod::Efron".to_owned(),
            ));
        }
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SharedFrailtyConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("SharedFrailtyConfig::tol", config.tol)?;
        validate_alpha(config.alpha)?;
        let col_names = resolve_col_names(p, config.col_names.as_deref())?;

        let (blocks, cluster_ids) = FrailtyBlocks::build(durations, events, clusters)?;
        let g_cnt = blocks.n_clusters;

        // Fit null (no-frailty, theta = 0) Cox baseline.
        let zero_u = vec![0.0_f64; g_cnt];
        let mut beta_null = vec![0.0_f64; p];
        if p > 0 {
            let (mut cur_ll, mut grad, mut info) =
                blocks.eval_cox_beta(x, &beta_null, &zero_u, config.tie_method)?;
            for _ in 0..40 {
                let step = solve_damped_spd(info.as_ref(), &grad)?;
                let snorm = step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if snorm <= 1e-11 {
                    break;
                }
                let mut alpha = 1.0_f64;
                let mut trial = vec![0.0_f64; p];
                let mut ok = false;
                for _ in 0..20 {
                    for j in 0..p {
                        trial[j] = beta_null[j] + alpha * step[j];
                    }
                    if let Ok((ll_t, g_t, i_t)) =
                        blocks.eval_cox_beta(x, &trial, &zero_u, config.tie_method)
                        && ll_t.is_finite()
                        && ll_t >= cur_ll - 1e-12
                    {
                        beta_null.copy_from_slice(&trial);
                        cur_ll = ll_t;
                        grad = g_t;
                        info = i_t;
                        ok = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if !ok || alpha * snorm <= 1e-11 {
                    break;
                }
            }
        }
        let (null_ll, _, null_info) =
            blocks.eval_cox_beta(x, &beta_null, &zero_u, config.tie_method)?;

        // Coarse profile scan over xi = ln(theta) in [-12, 6] to locate unimodal bracket for Brent.
        let grid_xi: [f64; 13] = [
            -12.0, -9.0, -6.0, -4.0, -2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 4.0, 6.0,
        ];
        let eval_profile_xi = |xi: f64| -> f64 {
            let theta = xi.exp();
            match config.dist {
                FrailtyDist::Gamma => solve_gamma_inner(
                    &blocks,
                    x,
                    theta,
                    config.tie_method,
                    config.max_iter,
                    config.tol,
                    &beta_null,
                )
                .map_or(f64::INFINITY, |(_, _, _, ll)| -ll),
                FrailtyDist::LogNormal => solve_lognormal_laplace(
                    &blocks,
                    x,
                    theta,
                    config.tie_method,
                    config.max_iter,
                    config.tol,
                    &beta_null,
                )
                .map_or(f64::INFINITY, |(_, _, ll)| -ll),
            }
        };

        let mut best_grid_idx = 0usize;
        let mut best_grid_neg_ll = f64::INFINITY;
        for (idx, &xi) in grid_xi.iter().enumerate() {
            let v = eval_profile_xi(xi);
            if v < best_grid_neg_ll {
                best_grid_neg_ll = v;
                best_grid_idx = idx;
            }
        }
        let lo_xi = if best_grid_idx == 0 {
            grid_xi[0]
        } else {
            grid_xi[best_grid_idx - 1]
        };
        let hi_xi = if best_grid_idx + 1 == grid_xi.len() {
            grid_xi[best_grid_idx]
        } else {
            grid_xi[best_grid_idx + 1]
        };

        let (opt_xi, opt_neg_ll) = if lo_xi < hi_xi {
            brent_min(eval_profile_xi, lo_xi, hi_xi, 1e-5, 60)
                .unwrap_or((grid_xi[best_grid_idx], best_grid_neg_ll))
        } else {
            (grid_xi[best_grid_idx], best_grid_neg_ll)
        };
        let opt_ll = -opt_neg_ll;

        let (theta_hat, beta_hat, u_hat, z_hat, marg_ll, vcov, edf) =
            if !opt_ll.is_finite() || opt_ll <= null_ll + 1e-10 {
                let (vcov_0, _) = if p > 0 {
                    invert_info_matrix(null_info.as_ref())?
                } else {
                    (Mat::<f64>::zeros(0, 0), 0)
                };
                (
                    0.0,
                    beta_null,
                    vec![0.0_f64; g_cnt],
                    vec![1.0_f64; g_cnt],
                    null_ll,
                    vcov_0,
                    p as f64,
                )
            } else {
                let theta = opt_xi.exp();
                match config.dist {
                    FrailtyDist::Gamma => {
                        let (b, u, z, ll) = solve_gamma_inner(
                            &blocks,
                            x,
                            theta,
                            config.tie_method,
                            config.max_iter,
                            config.tol,
                            &beta_null,
                        )?;
                        let nu = 1.0 / theta;
                        let pen_diag: Vec<f64> = z.iter().map(|&zg| nu * zg).collect();
                        let (vc, edf_v) = compute_frailty_vcov_and_edf(
                            &blocks,
                            x,
                            &b,
                            &u,
                            &pen_diag,
                            config.tie_method,
                        )?;
                        (theta, b, u, z, ll, vc, edf_v)
                    }
                    FrailtyDist::LogNormal => {
                        let (b_lap, u_lap, ll_lap) = solve_lognormal_laplace(
                            &blocks,
                            x,
                            theta,
                            config.tie_method,
                            config.max_iter,
                            config.tol,
                            &beta_null,
                        )?;
                        let (b, u, z, ll) = if config.use_ghq {
                            refine_lognormal_ghq(
                                &blocks,
                                x,
                                theta,
                                config.tie_method,
                                config.n_quad,
                                &b_lap,
                                &u_lap,
                            )
                            .unwrap_or_else(|_| {
                                let z_l: Vec<f64> = u_lap.iter().map(|&ug| ug.exp()).collect();
                                (b_lap, u_lap, z_l, ll_lap)
                            })
                        } else {
                            let z_l: Vec<f64> = u_lap.iter().map(|&ug| ug.exp()).collect();
                            (b_lap, u_lap, z_l, ll_lap)
                        };
                        let pen_diag = vec![1.0 / theta; g_cnt];
                        let (vc, edf_v) = compute_frailty_vcov_and_edf(
                            &blocks,
                            x,
                            &b,
                            &u,
                            &pen_diag,
                            config.tie_method,
                        )?;
                        (theta, b, u, z, ll, vc, edf_v)
                    }
                }
            };

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, _) = build_wald_inference(&beta_hat, &std_errors, config.alpha)?;

        let frailty_lr_stat = (2.0 * (marg_ll - null_ll)).max(0.0);
        let frailty_lr_p_value = if frailty_lr_stat > 0.0 {
            (0.5 * chisq_sf(frailty_lr_stat, 1.0)?).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let kendall_tau = match config.dist {
            FrailtyDist::Gamma => Some(theta_hat / (theta_hat + 2.0)),
            FrailtyDist::LogNormal => None,
        };
        let n_events = events.iter().filter(|&&e| e).count();

        Ok(SharedFrailtyFit {
            dist: config.dist,
            col_names,
            coefficients: beta_hat,
            std_errors,
            z_values,
            p_values,
            vcov,
            frailty_variance: theta_hat,
            cluster_ids,
            cluster_log_frailties: u_hat,
            cluster_frailties: z_hat,
            kendall_tau,
            edf,
            marginal_log_likelihood: marg_ll,
            null_frailty_log_likelihood: null_ll,
            frailty_lr_stat,
            frailty_lr_p_value,
            n_obs: n,
            n_events,
            n_clusters: g_cnt,
        })
    }
}

/// Integrated test weighting scheme for [`AalenAdditiveModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AalenWeightKind {
    /// Inverse-variance weights $\omega_{k,j} = 1 / \[(G_k^+)_{jj}\]$ (default matching R `survival::aareg`).
    #[default]
    VarianceInverse,
    /// Uniform unit weights $\omega_{k,j} = 1$.
    Uniform,
}

/// Configuration for [`AalenAdditiveModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AalenConfig {
    /// Prepend a baseline intercept column $1$ to the additive design (default `true`).
    pub fit_intercept: bool,
    /// Weighting scheme for Aalen's integrated hypothesis test (default `VarianceInverse`).
    pub weight_kind: AalenWeightKind,
    /// Observation weights (default `Weights::Uniform`).
    pub weights: Weights,
    /// Continue past the last full-rank event time using SVD/spectral pseudoinverse (default `false`).
    pub allow_rank_deficient_tail: bool,
    /// Two-sided Wald significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Optional covariate column names (length $p$, excluding intercept).
    pub col_names: Option<Vec<String>>,
}

impl Default for AalenConfig {
    fn default() -> Self {
        Self {
            fit_intercept: true,
            weight_kind: AalenWeightKind::VarianceInverse,
            weights: Weights::Uniform,
            allow_rank_deficient_tail: false,
            alpha: 0.05,
            col_names: None,
        }
    }
}

/// Fitted Aalen Additive Hazard Regression model returned by [`AalenAdditiveModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AalenFit {
    /// Parameter column names (including `"intercept"` when `fit_intercept == true`).
    pub param_names: Vec<String>,
    /// Ascending event times $\tau_1 < \dots < \tau_{K^*}$ included in estimation.
    pub event_times: Vec<f64>,
    /// Step increments $d\hat{B}(\tau_k)$ of shape `(K*, d)`.
    #[serde(with = "serde_mat")]
    pub increments: Mat<f64>,
    /// Cumulative regression functions $\hat{B}(\tau_k) = \sum_{m \le k} d\hat{B}(\tau_m)$ of shape `(K*, d)`.
    #[serde(with = "serde_mat")]
    pub cumulative_coefficients: Mat<f64>,
    /// Pointwise standard errors of $\hat{B}(\tau_k)$ of shape `(K*, d)`.
    #[serde(with = "serde_mat")]
    pub cumulative_std_errors: Mat<f64>,
    /// Terminal covariance matrix $\widehat{\operatorname{Cov}}(\hat{B}(\tau_{K^*}))$ ($d \times d$).
    #[serde(with = "serde_mat")]
    pub terminal_cov: Mat<f64>,
    /// Integrated Aalen test statistics $U_j$ (length $d$).
    pub test_statistics: Vec<f64>,
    /// Standard errors of $U_j$ (length $d$).
    pub test_std_errors: Vec<f64>,
    /// Standardized test $z$-statistics $U_j / \text{SE}(U_j)$ (length $d$).
    pub z_values: Vec<f64>,
    /// Two-sided p-values for $H_0: B_j(t) \equiv 0$ (length $d$).
    pub p_values: Vec<f64>,
    /// Number of active observations $n$.
    pub n_obs: usize,
    /// Number of event times included $K^*$.
    pub n_event_times: usize,
}

impl AalenFit {
    /// Evaluate the right-continuous step cumulative regression vector $\hat{B}(t)$ at time `t`.
    #[must_use]
    pub fn cumulative_coef_at(&self, t: f64) -> Vec<f64> {
        let d = self.param_names.len();
        let pos = self
            .event_times
            .partition_point(|&tau| tau.total_cmp(&t).is_le());
        match pos.checked_sub(1) {
            Some(k) => (0..d)
                .map(|j| self.cumulative_coefficients[(k, j)])
                .collect(),
            None => vec![0.0_f64; d],
        }
    }
}

/// Aalen Additive Hazard Regression entry point (Aalen 1989).
#[derive(Debug, Clone, Copy)]
pub struct AalenAdditiveModel;

impl AalenAdditiveModel {
    /// Fit an Aalen additive hazard model via cancellation-free descending suffix-Gram
    /// accumulation in $O(n d^2 + K d^3)$ time.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, mismatched dimensions, or zero full-rank event times.
    pub fn fit(
        x: MatRef<'_, f64>,
        durations: &[f64],
        events: &[bool],
        config: &AalenConfig,
    ) -> SoResult<AalenFit> {
        validate_design_survival(x, durations, events, false, config.fit_intercept)?;
        let n_raw = durations.len();
        let p = x.ncols();
        validate_alpha(config.alpha)?;
        let cov_names = resolve_col_names(p, config.col_names.as_deref())?;
        let prep = prepare_typed_weights(&config.weights, n_raw)?;

        let active_rows: Vec<usize> = (0..n_raw).filter(|&i| prep.values[i] > 0.0).collect();
        let n = active_rows.len();
        let d = p + usize::from(config.fit_intercept);
        if n < d {
            return Err(SoError::InsufficientObservations {
                context: "AalenAdditiveModel::fit".to_owned(),
                required: d,
                actual: n,
            });
        }

        let mut param_names = Vec::with_capacity(d);
        if config.fit_intercept {
            param_names.push("intercept".to_owned());
        }
        param_names.extend(cov_names);

        // Sort active rows ascending by duration.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            let ta = durations[active_rows[a]];
            let tb = durations[active_rows[b]];
            ta.total_cmp(&tb).then_with(|| a.cmp(&b))
        });

        let mut starts = Vec::new();
        let mut ends = Vec::new();
        let mut times = Vec::new();
        let mut has_event = Vec::new();
        let mut pos = 0usize;
        while pos < n {
            let t = durations[active_rows[order[pos]]];
            let st = pos;
            let mut ev_any = false;
            while pos < n && durations[active_rows[order[pos]]] == t {
                if events[active_rows[order[pos]]] {
                    ev_any = true;
                }
                pos += 1;
            }
            starts.push(st);
            ends.push(pos);
            times.push(t);
            has_event.push(ev_any);
        }

        let kb = times.len();
        // Pure additive descending suffix-Gram accumulation (zero downdate subtraction!).
        let mut g_cur = Mat::<f64>::zeros(d, d);
        let mut row_x = vec![0.0_f64; d];

        struct EventStep {
            time: f64,
            db: Vec<f64>,
            dcov: Mat<f64>,
            diag_ginv: Vec<f64>,
        }
        let mut rev_steps: Vec<EventStep> = Vec::new();
        let mut seen_full_rank = false;

        for k in (0..kb).rev() {
            let mut m_k = Mat::<f64>::zeros(d, d);
            let mut s_k = vec![0.0_f64; d];

            for &loc in &order[starts[k]..ends[k]] {
                let orig = active_rows[loc];
                let w_i = prep.values[orig];
                if config.fit_intercept {
                    row_x[0] = 1.0;
                    for j in 0..p {
                        row_x[1 + j] = x[(orig, j)];
                    }
                } else {
                    for j in 0..p {
                        row_x[j] = x[(orig, j)];
                    }
                }
                for a in 0..d {
                    let xa = row_x[a];
                    for b in 0..=a {
                        g_cur[(a, b)] += w_i * xa * row_x[b];
                    }
                }
                if events[orig] {
                    let w2 = w_i * w_i;
                    for a in 0..d {
                        let xa = row_x[a];
                        s_k[a] += w_i * xa;
                        for b in 0..=a {
                            m_k[(a, b)] += w2 * xa * row_x[b];
                        }
                    }
                }
            }

            if !has_event[k] {
                continue;
            }

            let mut g_sym = Mat::<f64>::zeros(d, d);
            for a in 0..d {
                for b in 0..=a {
                    g_sym[(a, b)] = g_cur[(a, b)];
                    g_sym[(b, a)] = g_cur[(a, b)];
                }
            }
            for a in 0..d {
                for b in 0..a {
                    m_k[(b, a)] = m_k[(a, b)];
                }
            }

            let eig = SymEigSolver::factor(g_sym.as_ref())?;
            let (g_pinv, rank) = eig.psd_pinv_with_rank(1e-12)?;
            if rank == d {
                seen_full_rank = true;
            } else if !config.allow_rank_deficient_tail && !seen_full_rank {
                // Tail risk set after K* has rank < d; skip.
                continue;
            } else if !config.allow_rank_deficient_tail {
                continue;
            }

            let db = mat_vec_mul(g_pinv.as_ref(), &s_k)?;
            let tmp = mat_mul(g_pinv.as_ref(), m_k.as_ref())?;
            let mut dcov = mat_mul(tmp.as_ref(), g_pinv.as_ref())?;
            symmetrize(&mut dcov)?;
            let diag_ginv: Vec<f64> = (0..d).map(|j| g_pinv[(j, j)].max(0.0)).collect();

            rev_steps.push(EventStep {
                time: times[k],
                db,
                dcov,
                diag_ginv,
            });
        }

        if rev_steps.is_empty() {
            return Err(SoError::SingularMatrix(
                "AalenAdditiveModel::fit: no full-rank event risk set found".to_owned(),
            ));
        }

        rev_steps.reverse();
        let k_star = rev_steps.len();
        let mut event_times = Vec::with_capacity(k_star);
        let mut increments = Mat::<f64>::zeros(k_star, d);
        let mut cumulative_coefficients = Mat::<f64>::zeros(k_star, d);
        let mut cumulative_std_errors = Mat::<f64>::zeros(k_star, d);
        let mut terminal_cov = Mat::<f64>::zeros(d, d);
        let mut cum_b = vec![0.0_f64; d];

        let mut u_stat = vec![0.0_f64; d];
        let mut u_var = vec![0.0_f64; d];

        for (step_idx, st) in rev_steps.iter().enumerate() {
            event_times.push(st.time);
            for a in 0..d {
                increments[(step_idx, a)] = st.db[a];
                cum_b[a] += st.db[a];
                cumulative_coefficients[(step_idx, a)] = cum_b[a];
                for b in 0..d {
                    terminal_cov[(a, b)] += st.dcov[(a, b)];
                }
                cumulative_std_errors[(step_idx, a)] = terminal_cov[(a, a)].max(0.0).sqrt();

                let omega = match config.weight_kind {
                    AalenWeightKind::VarianceInverse => {
                        if st.diag_ginv[a] > 1e-15 {
                            1.0 / st.diag_ginv[a]
                        } else {
                            0.0
                        }
                    }
                    AalenWeightKind::Uniform => 1.0,
                };
                u_stat[a] += omega * st.db[a];
                u_var[a] += omega * omega * st.dcov[(a, a)].max(0.0);
            }
        }
        symmetrize(&mut terminal_cov)?;

        let test_std_errors: Vec<f64> = u_var.iter().map(|&v| v.max(0.0).sqrt()).collect();
        let z_values: Vec<f64> = u_stat
            .iter()
            .zip(test_std_errors.iter())
            .map(|(&u, &se)| if se > 0.0 { u / se } else { 0.0 })
            .collect();
        let p_values: Vec<f64> = z_values
            .iter()
            .zip(test_std_errors.iter())
            .map(|(&z, &se)| {
                if se > 0.0 {
                    (2.0 * norm_sf(z.abs())).clamp(0.0, 1.0)
                } else {
                    1.0
                }
            })
            .collect();

        Ok(AalenFit {
            param_names,
            event_times,
            increments,
            cumulative_coefficients,
            cumulative_std_errors,
            terminal_cov,
            test_statistics: u_stat,
            test_std_errors,
            z_values,
            p_values,
            n_obs: n,
            n_event_times: k_star,
        })
    }
}
