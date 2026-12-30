//! Non-parametric Maximum Likelihood Estimation (NPMLE) for arbitrarily interval-, left-,
//! and right-censored survival data ([`TurnbullNpmle`], Turnbull 1976; Wellner & Zhan 1997).
//!
//! Achieves R `interval::icfit` parity with $O(n \log n)$ 4-rank topological Turnbull
//! equivalence-interval construction, $O(1)$-per-observation contiguous range encoding
//! (zero $O(nm)$ indicator matrix), $O(n + m)$ forward probability / difference-array gradient
//! evaluation, and hybrid EM + $O(m)$ stack-based PAVA ICM acceleration with exact
//! right-unbounded boundary and zero-mass line-search guards.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_non_empty, validate_positive};
use so_special::NeumaierSum;

use crate::utils::validate_weights_opt;

/// Configuration for [`TurnbullNpmle`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnbullConfig {
    /// Maximum hybrid EM-ICM iterations (default `500`).
    pub max_iter: usize,
    /// Simplex KKT reduced-gradient convergence tolerance (default `1e-10`).
    pub tol: f64,
    /// Enable Wellner–Zhan PAVA ICM acceleration half-step (default `true`).
    pub use_icm: bool,
}

impl Default for TurnbullConfig {
    fn default() -> Self {
        Self {
            max_iter: 500,
            tol: 1e-10,
            use_icm: true,
        }
    }
}

/// A single maximal-intersection Turnbull equivalence interval `\[left, right\]`.
///
/// The rightmost interval may be right-unbounded (`right == f64::INFINITY`) when the
/// largest observations are right-censored.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TurnbullInterval {
    /// Left endpoint $q_j$.
    pub left: f64,
    /// Right endpoint $p_j$ (may be `f64::INFINITY`).
    pub right: f64,
    /// Estimated probability mass $s_j \ge 0$ placed on `\[q_j, p_j\]` ($\sum_j s_j = 1$).
    pub mass: f64,
    /// Survival probability strictly after this interval's right endpoint,
    /// $S(p_j^+) = \sum_{k > j} s_k$.
    pub survival_after: f64,
}

/// Fitted Turnbull NPMLE survival estimator returned by [`TurnbullNpmle::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnbullFit {
    /// Disjoint ordered Turnbull equivalence intervals `\[q_j, p_j\]` ($j = 0, \dots, m - 1$).
    pub intervals: Vec<TurnbullInterval>,
    /// Terminal interval-censored log-likelihood $\sum_{i=1}^n w_i \ln P_i(\hat{s})$.
    pub log_likelihood: f64,
    /// Maximum simplex KKT reduced-gradient violation $\max_j (g_j / W - 1)$.
    pub max_kkt_violation: f64,
    /// Whether the KKT tolerance was satisfied.
    pub converged: bool,
    /// Number of EM/EM-ICM iterations completed.
    pub iterations: usize,
    /// Number of observations $n$.
    pub n_obs: usize,
}

impl TurnbullFit {
    /// Return the exact Turnbull set-valued survival bounds `(S_lower(t), S_upper(t))` at `t`.
    ///
    /// Because probability mass $s_j$ can lie anywhere inside `\[q_j, p_j\]`:
    /// - $S_{\text{lower}}(t) = \sum_{j: q_j > t} s_j$ (all mass placed at $q_j$),
    /// - $S_{\text{upper}}(t) = \sum_{j: p_j > t} s_j$ (all mass placed at $p_j$).
    ///
    /// Never forms $p_j \pm q_j$, so right-unbounded intervals with $p_{m-1} = +\infty$
    /// are handled exactly without `NaN` or `Inf`.
    #[must_use]
    pub fn survival_bounds_at(&self, t: f64) -> (f64, f64) {
        let mut s_lower = 0.0_f64;
        let mut s_upper = 0.0_f64;
        for iv in &self.intervals {
            if iv.left > t {
                s_lower += iv.mass;
            }
            if iv.right > t {
                s_upper += iv.mass;
            }
        }
        (s_lower.clamp(0.0, 1.0), s_upper.clamp(0.0, 1.0))
    }

    /// Evaluate the right-continuous step survival function $\hat{S}(t) = S_{\text{upper}}(t)$ at `t`.
    ///
    /// Matches the Kaplan–Meier product-limit survival curve identically on right-censored data
    /// (including a flat tail above the largest censored observation when $p_{m-1} = +\infty$).
    #[must_use]
    pub fn survival_at(&self, t: f64) -> f64 {
        self.survival_bounds_at(t).1
    }
}

/// Turnbull NPMLE estimator for interval-, left-, and right-censored survival data.
#[derive(Debug, Clone, Copy)]
pub struct TurnbullNpmle;

/// Exact 4-rank topological endpoint ordering:
/// `RightOpen (0) < LeftClosed (1) < RightClosed (2) < LeftOpen (3)`.
const RANK_RIGHT_OPEN: u8 = 0;
const RANK_LEFT_CLOSED: u8 = 1;
const RANK_RIGHT_CLOSED: u8 = 2;
const RANK_LEFT_OPEN: u8 = 3;

#[derive(Debug, Clone, Copy)]
struct TaggedEndpoint {
    coord: f64,
    rank: u8,
}

#[inline]
fn is_left_rank(rank: u8) -> bool {
    rank == RANK_LEFT_CLOSED || rank == RANK_LEFT_OPEN
}

#[inline]
fn cmp_ep(a: TaggedEndpoint, b: TaggedEndpoint) -> std::cmp::Ordering {
    let ca = if a.coord == 0.0 { 0.0 } else { a.coord };
    let cb = if b.coord == 0.0 { 0.0 } else { b.coord };
    ca.total_cmp(&cb).then_with(|| a.rank.cmp(&b.rank))
}

/// Weighted Pool-Adjacent-Violators Algorithm (PAVA) solving
/// $\min_{0 \le \tilde{F}_1 \le \dots \le \tilde{F}_{r} \le 1} \sum_k w_k (\tilde{F}_k - y_k)^2$ in $O(r)$.
fn pava_isotonic_unit(y: &[f64], w: &[f64]) -> Vec<f64> {
    let r = y.len();
    if r == 0 {
        return Vec::new();
    }
    struct Block {
        start: usize,
        end: usize,
        w_sum: f64,
        wy_sum: f64,
        val: f64,
    }
    let mut stack: Vec<Block> = Vec::with_capacity(r);
    for k in 0..r {
        let wk = w[k].max(1e-18);
        stack.push(Block {
            start: k,
            end: k,
            w_sum: wk,
            wy_sum: wk * y[k],
            val: y[k],
        });
        while stack.len() >= 2 {
            let len = stack.len();
            if stack[len - 2].val > stack[len - 1].val {
                let top = stack.pop();
                if let (Some(t), Some(prev)) = (top, stack.last_mut()) {
                    prev.end = t.end;
                    prev.w_sum += t.w_sum;
                    prev.wy_sum += t.wy_sum;
                    prev.val = prev.wy_sum / prev.w_sum;
                }
            } else {
                break;
            }
        }
    }
    let mut out = vec![0.0_f64; r];
    for blk in stack {
        let clamped = blk.val.clamp(0.0, 1.0);
        for slot in out.iter_mut().take(blk.end + 1).skip(blk.start) {
            *slot = clamped;
        }
    }
    out
}

/// Evaluate cumulative mass `f_cum`, observation probabilities `p_obs`, and log-likelihood.
/// Returns `None` if any observation has `P_i(s) <= 0.0` or non-finite log-likelihood.
fn eval_ll_and_probs(
    s: &[f64],
    ranges: &[(usize, usize)],
    weights: &[f64],
    f_cum: &mut [f64],
    p_obs: &mut [f64],
) -> Option<f64> {
    let m = s.len();
    f_cum[0] = 0.0;
    let mut acc = 0.0_f64;
    for j in 0..m {
        acc += s[j];
        f_cum[j + 1] = acc;
    }
    let mut ll = NeumaierSum::new();
    for (i, &(a, b)) in ranges.iter().enumerate() {
        let pi = f_cum[b + 1] - f_cum[a];
        if !pi.is_finite() || pi <= 0.0 {
            return None;
        }
        p_obs[i] = pi;
        if weights[i] > 0.0 {
            ll.add(weights[i] * pi.ln());
        }
    }
    let total = ll.sum();
    total.is_finite().then_some(total)
}

/// Evaluate gradient $g_j(s) = \sum_{i: a_i \le j \le b_i} w_i / P_i(s)$ in $O(n + m)$ via
/// difference array prefix sum.
fn eval_gradient(
    ranges: &[(usize, usize)],
    weights: &[f64],
    p_obs: &[f64],
    diff: &mut [f64],
    grad: &mut [f64],
) {
    let m = grad.len();
    diff.fill(0.0);
    for (i, &(a, b)) in ranges.iter().enumerate() {
        if weights[i] > 0.0 {
            let term = weights[i] / p_obs[i];
            diff[a] += term;
            diff[b + 1] -= term;
        }
    }
    let mut run = NeumaierSum::new();
    for j in 0..m {
        run.add(diff[j]);
        grad[j] = run.sum().max(0.0);
    }
}

impl TurnbullNpmle {
    /// Fit the Turnbull NPMLE under standard `interval2` semantics:
    /// - Exact observation `left[i] == right[i]` (finite) $\implies \[L_i, R_i\]$.
    /// - Interval / right-censored `left[i] < right[i]` $\implies (L_i, R_i]$ (or $(L_i, +\infty)$
    ///   when `right[i] == f64::INFINITY`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty/mismatched slices, negative `left`, `NaN`, `left > right`,
    /// `left == +Inf`, or invalid config/weights.
    pub fn fit(
        left: &[f64],
        right: &[f64],
        weights: Option<&[f64]>,
        config: &TurnbullConfig,
    ) -> SoResult<TurnbullFit> {
        validate_non_empty("left", left)?;
        let n = left.len();
        if right.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "TurnbullNpmle::fit right".to_owned(),
                expected: n,
                actual: right.len(),
            });
        }
        let mut l_open = Vec::with_capacity(n);
        let mut r_open = Vec::with_capacity(n);
        for i in 0..n {
            let l = left[i];
            let r = right[i];
            if l.is_nan() || !l.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "left".to_owned(),
                    index: i,
                });
            }
            if r.is_nan() || r == f64::NEG_INFINITY {
                return Err(SoError::NonFiniteInput {
                    name: "right".to_owned(),
                    index: i,
                });
            }
            if l < 0.0 || l > r {
                return Err(SoError::InvalidInput(format!(
                    "TurnbullNpmle::fit requires 0 <= left[{i}] <= right[{i}], got ({l}, {r})"
                )));
            }
            if l == r {
                l_open.push(false);
                r_open.push(false);
            } else {
                l_open.push(true);
                r_open.push(r.is_infinite());
            }
        }
        Self::fit_with_open_flags(left, right, &l_open, &r_open, weights, config)
    }

    /// Fit the Turnbull NPMLE with explicit per-observation open/closed boundary flags
    /// `(left_open[i], right_open[i])`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid endpoints, open empty intervals (`left == right` with any
    /// open flag), mismatched lengths, or invalid configuration.
    pub fn fit_with_open_flags(
        left: &[f64],
        right: &[f64],
        left_open: &[bool],
        right_open: &[bool],
        weights: Option<&[f64]>,
        config: &TurnbullConfig,
    ) -> SoResult<TurnbullFit> {
        validate_non_empty("left", left)?;
        let n = left.len();
        if right.len() != n || left_open.len() != n || right_open.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "TurnbullNpmle::fit_with_open_flags".to_owned(),
                expected: n,
                actual: right.len(),
            });
        }
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "TurnbullConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("TurnbullConfig::tol", config.tol)?;
        let w = validate_weights_opt(n, weights)?;

        // Build tagged endpoints for active observations (w_i > 0).
        let mut obs_l = Vec::with_capacity(n);
        let mut obs_r = Vec::with_capacity(n);
        let mut obs_w = Vec::with_capacity(n);
        let mut endpoints = Vec::with_capacity(2 * n);

        for i in 0..n {
            let l = left[i];
            let r = right[i];
            if l.is_nan() || !l.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "left".to_owned(),
                    index: i,
                });
            }
            if r.is_nan() || r == f64::NEG_INFINITY {
                return Err(SoError::NonFiniteInput {
                    name: "right".to_owned(),
                    index: i,
                });
            }
            if l < 0.0 || l > r {
                return Err(SoError::InvalidInput(format!(
                    "TurnbullNpmle: invalid interval ({l}, {r}) at index {i}"
                )));
            }
            if l == r && (left_open[i] || right_open[i]) {
                return Err(SoError::InvalidInput(format!(
                    "TurnbullNpmle: degenerate open interval at index {i} ({l}, {r})"
                )));
            }
            if w[i] <= 0.0 {
                continue;
            }
            let l_ep = TaggedEndpoint {
                coord: l,
                rank: if left_open[i] {
                    RANK_LEFT_OPEN
                } else {
                    RANK_LEFT_CLOSED
                },
            };
            let r_ep = TaggedEndpoint {
                coord: r,
                rank: if r.is_infinite() || right_open[i] {
                    RANK_RIGHT_OPEN
                } else {
                    RANK_RIGHT_CLOSED
                },
            };
            obs_l.push(l_ep);
            obs_r.push(r_ep);
            obs_w.push(w[i]);
            endpoints.push(l_ep);
            endpoints.push(r_ep);
        }

        let n_act = obs_w.len();
        if n_act == 0 {
            return Err(SoError::InsufficientObservations {
                context: "TurnbullNpmle (positive weights)".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        // Exact 4-rank topological endpoint sort in O(n log n).
        endpoints.sort_by(|&a, &b| cmp_ep(a, b));

        // Emit maximal intersection Turnbull equivalence intervals at every (Left*, Right*) transition.
        let mut q_ep: Vec<TaggedEndpoint> = Vec::new();
        let mut p_ep: Vec<TaggedEndpoint> = Vec::new();
        for pair in endpoints.windows(2) {
            if is_left_rank(pair[0].rank) && !is_left_rank(pair[1].rank) {
                q_ep.push(pair[0]);
                p_ep.push(pair[1]);
            }
        }
        let m = q_ep.len();
        if m == 0 {
            return Err(SoError::InvalidInput(
                "TurnbullNpmle: failed to construct any equivalence intervals".to_owned(),
            ));
        }

        // O(1)-per-observation contiguous Turnbull index range encoding [a_i, b_i].
        let mut ranges = Vec::with_capacity(n_act);
        for i in 0..n_act {
            let a_i = q_ep.partition_point(|&q| cmp_ep(q, obs_l[i]).is_lt());
            let b_plus_1 = p_ep.partition_point(|&p| cmp_ep(p, obs_r[i]).is_le());
            if b_plus_1 == 0 || a_i >= b_plus_1 {
                return Err(SoError::InvalidInput(format!(
                    "TurnbullNpmle: observation {i} covers zero equivalence intervals"
                )));
            }
            ranges.push((a_i, b_plus_1 - 1));
        }

        let total_w = NeumaierSum::from_slice(&obs_w).sum();
        let mut s = vec![1.0 / (m as f64); m];
        let mut s_em = vec![0.0_f64; m];
        let mut s_icm = vec![0.0_f64; m];
        let mut s_trial = vec![0.0_f64; m];
        let mut f_cum = vec![0.0_f64; m + 1];
        let mut p_obs = vec![0.0_f64; n_act];
        let mut diff = vec![0.0_f64; m + 1];
        let mut grad = vec![0.0_f64; m];
        let mut w_icm = vec![0.0_f64; m.saturating_sub(1)];
        let mut y_icm = vec![0.0_f64; m.saturating_sub(1)];

        let mut cur_ll = eval_ll_and_probs(&s, &ranges, &obs_w, &mut f_cum, &mut p_obs)
            .ok_or_else(|| {
                SoError::NumericalInstability(
                    "TurnbullNpmle: initial uniform probability vector yielded zero observation mass"
                        .to_owned(),
                )
            })?;
        eval_gradient(&ranges, &obs_w, &p_obs, &mut diff, &mut grad);

        let mut max_kkt = grad
            .iter()
            .map(|&gj| gj / total_w - 1.0)
            .fold(f64::NEG_INFINITY, f64::max)
            .max(0.0);
        let mut converged = max_kkt <= config.tol;
        let mut iterations = 0usize;

        for iter in 0..config.max_iter {
            if converged {
                break;
            }
            iterations = iter + 1;

            // 1. EM half-step (guaranteed monotone ascent).
            let mut sum_em = 0.0_f64;
            for j in 0..m {
                let sj = (s[j] * (grad[j] / total_w)).max(0.0);
                s_em[j] = sj;
                sum_em += sj;
            }
            if sum_em > 0.0 {
                for sj in &mut s_em {
                    *sj /= sum_em;
                }
            }

            let ll_em = eval_ll_and_probs(&s_em, &ranges, &obs_w, &mut f_cum, &mut p_obs)
                .ok_or_else(|| {
                    SoError::NumericalInstability(
                        "TurnbullNpmle: EM half-step produced zero observation probability"
                            .to_owned(),
                    )
                })?;
            eval_gradient(&ranges, &obs_w, &p_obs, &mut diff, &mut grad);

            // 2. Wellner–Zhan O(n + m) PAVA ICM half-step with zero-mass & monotone guard.
            let mut accepted_icm = false;
            if config.use_icm && m >= 2 {
                let r = m - 1;
                w_icm.fill(0.0);
                for (i, &(a, b)) in ranges.iter().enumerate() {
                    let wt_term = obs_w[i] / (p_obs[i] * p_obs[i]);
                    if b < r {
                        w_icm[b] += wt_term;
                    }
                    if a >= 1 && a <= r {
                        w_icm[a - 1] += wt_term;
                    }
                }
                let w_floor = 1e-12 * total_w;
                for k in 1..=r {
                    let wk = w_icm[k - 1].max(w_floor);
                    w_icm[k - 1] = wk;
                    let dl_dfk = grad[k - 1] - grad[k];
                    y_icm[k - 1] = f_cum[k] + dl_dfk / wk;
                }
                let f_iso = pava_isotonic_unit(&y_icm, &w_icm);
                s_icm[0] = f_iso[0].max(0.0);
                for j in 1..(m - 1) {
                    s_icm[j] = (f_iso[j] - f_iso[j - 1]).max(0.0);
                }
                s_icm[m - 1] = (1.0 - f_iso[m - 2]).max(0.0);
                let sum_icm: f64 = s_icm.iter().sum();
                if sum_icm > 0.0 {
                    for sj in &mut s_icm {
                        *sj /= sum_icm;
                    }
                }

                // Backtrack alpha in {1, 1/2, 1/4, ...} ensuring P_i(s_trial) > 0 for ALL i
                // and strict monotone ascent ll(s_trial) >= ll(s_em), else fall back to s_em.
                let mut alpha = 1.0_f64;
                while alpha >= 1e-12 {
                    let one_minus = 1.0 - alpha;
                    let mut sum_tr = 0.0_f64;
                    for j in 0..m {
                        let v = (one_minus * s_em[j] + alpha * s_icm[j]).max(0.0);
                        s_trial[j] = v;
                        sum_tr += v;
                    }
                    if sum_tr > 0.0 {
                        for sj in &mut s_trial {
                            *sj /= sum_tr;
                        }
                    }
                    if let Some(ll_try) =
                        eval_ll_and_probs(&s_trial, &ranges, &obs_w, &mut f_cum, &mut p_obs)
                        && ll_try >= ll_em - 1e-14 * (1.0 + ll_em.abs())
                    {
                        s.copy_from_slice(&s_trial);
                        cur_ll = ll_try;
                        eval_gradient(&ranges, &obs_w, &p_obs, &mut diff, &mut grad);
                        accepted_icm = true;
                        break;
                    }
                    alpha *= 0.5;
                }
            }

            if !accepted_icm {
                s.copy_from_slice(&s_em);
                cur_ll = ll_em;
                // Re-evaluate f_cum/p_obs/grad cleanly at s_em if line search mutated them.
                if config.use_icm && m >= 2 {
                    let _ = eval_ll_and_probs(&s, &ranges, &obs_w, &mut f_cum, &mut p_obs);
                    eval_gradient(&ranges, &obs_w, &p_obs, &mut diff, &mut grad);
                }
            }

            max_kkt = grad
                .iter()
                .map(|&gj| gj / total_w - 1.0)
                .fold(f64::NEG_INFINITY, f64::max)
                .max(0.0);
            if max_kkt <= config.tol {
                converged = true;
                break;
            }
        }

        // Assemble final Turnbull intervals with exact survival_after.
        let mut intervals = Vec::with_capacity(m);
        let mut cum_mass = 0.0_f64;
        for j in 0..m {
            cum_mass += s[j];
            let surv_after = (1.0 - cum_mass).clamp(0.0, 1.0);
            intervals.push(TurnbullInterval {
                left: q_ep[j].coord,
                right: p_ep[j].coord,
                mass: s[j],
                survival_after: surv_after,
            });
        }

        Ok(TurnbullFit {
            intervals,
            log_likelihood: cur_ll,
            max_kkt_violation: max_kkt,
            converged,
            iterations,
            n_obs: n,
        })
    }
}
