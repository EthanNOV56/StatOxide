//! Multi-state survival models, recurrent event regression, and Mean Cumulative Function
//! (MCF) estimators (`mstate` / `survival` / Ghosh–Lin parity).
//!
//! Provides:
//! - [`MultiStateModel`]: arbitrary-graph (including cyclic/reversible) non-parametric
//!   matrix-product Aalen–Johansen transition probability matrix $\hat{P}(s, t) = \prod(I + d\hat{A}(u))$,
//!   exact recursive Greenwood covariance (ABGK 1993 eq. 4.4.17), state occupation probabilities,
//!   exact backward-recursion Restricted Mean Time in State (RMST) variance, and transition-specific
//!   or shared Markov Cox regression built directly on [`CoxTimeVarying`].
//! - [`RecurrentEventModel`]: [`RecurrentMethod::AndersenGill`], [`RecurrentMethod::PwpTotalTime`],
//!   [`RecurrentMethod::PwpGapTime`], and [`RecurrentMethod::WlwMarginal`] (Wei–Lin–Weissfeld 1989)
//!   with exact subject-clustered Lin–Wei sandwich variance.
//! - [`mcf_nelson_aalen`] (Lawless & Nadeau 1995) and [`mcf_ghosh_lin`] (Ghosh & Lin 2000)
//!   with exact $O(n M)$ influence-function variance and log-scale confidence intervals.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{
    ConfInt, HypothesisTest, SoError, SoResult, Weights, validate_finite_slice,
    validate_non_negative,
};
use so_linalg::{Mat, MatRef, mat_from_row_major, mat_mul, mat_to_row_major, validate_finite_mat};
use so_special::{NeumaierSum, norm_ppf};

use crate::cox::{CoxConfig, CoxPhModel, CoxTimeVarying, CoxTimeVaryingFit, StratumBaseline};
use crate::utils::{serde_mat, validate_alpha};

/// Serde adapter for `Vec<Mat<f64>>`.
mod serde_vec_mat {
    use super::*;

    pub(super) fn serialize<S>(mats: &[Mat<f64>], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let payload: Vec<(usize, usize, Vec<f64>)> = mats
            .iter()
            .map(|m| (m.nrows(), m.ncols(), mat_to_row_major(m.as_ref())))
            .collect();
        payload.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<Vec<Mat<f64>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let items = Vec::<(usize, usize, Vec<f64>)>::deserialize(deserializer)?;
        let mut out = Vec::with_capacity(items.len());
        for (nrows, ncols, data) in items {
            out.push(mat_from_row_major(&data, nrows, ncols).map_err(serde::de::Error::custom)?);
        }
        Ok(out)
    }
}

// ============================================================================
// 1. General-Graph Multi-State Models (Aalen–Johansen + Markov Cox)
// ============================================================================

/// A single counting-process episode `(start, stop]` in a multi-state trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MultiStateEpisode {
    /// Subject identifier (shared across all episodes of the same individual).
    pub subject_id: usize,
    /// Interval entry time (`0 <= start < stop`).
    pub start: f64,
    /// Interval exit or censoring time (`stop > start`).
    pub stop: f64,
    /// State occupied throughout `(start, stop]`.
    pub from_state: usize,
    /// Destination state entered at `stop`, or `None` if right-censored in `from_state`.
    pub to_state: Option<usize>,
    /// Positive observation weight (default `1.0`).
    pub weight: f64,
}

impl MultiStateEpisode {
    /// Construct a unit-weight multi-state episode.
    #[must_use]
    pub const fn new(
        subject_id: usize,
        start: f64,
        stop: f64,
        from_state: usize,
        to_state: Option<usize>,
    ) -> Self {
        Self {
            subject_id,
            start,
            stop,
            from_state,
            to_state,
            weight: 1.0,
        }
    }

    /// Attach a positive case weight to this episode.
    #[must_use]
    pub const fn with_weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }
}

/// Directed transition graph over states `0..n_states` (cyclic/reversible transitions allowed;
/// self-loops `g -> g` are always disallowed).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransitionGraph {
    /// Number of states $S \ge 2$.
    pub n_states: usize,
    /// Boolean adjacency matrix `allowed[from][to]`.
    pub allowed: Vec<Vec<bool>>,
    /// Optional human-readable state labels of length `n_states`.
    pub state_names: Option<Vec<String>>,
}

impl TransitionGraph {
    /// Construct a directed transition graph over `n_states >= 2` with explicit `transitions`
    /// `(from_state, to_state)` edges.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `n_states < 2`, no edges are supplied, any state
    /// index is out of bounds, or a self-loop `(g, g)` is requested.
    pub fn new(n_states: usize, transitions: &[(usize, usize)]) -> SoResult<Self> {
        if n_states < 2 {
            return Err(SoError::InvalidInput(format!(
                "TransitionGraph requires at least 2 states, got {n_states}"
            )));
        }
        if transitions.is_empty() {
            return Err(SoError::InvalidInput(
                "TransitionGraph requires at least one allowed transition".to_owned(),
            ));
        }
        let mut allowed = vec![vec![false; n_states]; n_states];
        for &(from, to) in transitions {
            if from >= n_states || to >= n_states {
                return Err(SoError::InvalidInput(format!(
                    "transition ({from} -> {to}) out of bounds for n_states={n_states}"
                )));
            }
            if from == to {
                return Err(SoError::InvalidInput(format!(
                    "self-transition ({from} -> {to}) is not allowed in TransitionGraph"
                )));
            }
            allowed[from][to] = true;
        }
        Ok(Self {
            n_states,
            allowed,
            state_names: None,
        })
    }

    /// Construct the canonical 3-state illness-death graph (`0 = Healthy`, `1 = Ill`, `2 = Dead`),
    /// optionally allowing recovery `1 -> 0` when `reversible` is `true`.
    #[must_use]
    pub fn illness_death(reversible: bool) -> Self {
        let mut allowed = vec![vec![false; 3]; 3];
        allowed[0][1] = true;
        allowed[0][2] = true;
        allowed[1][2] = true;
        if reversible {
            allowed[1][0] = true;
        }
        Self {
            n_states: 3,
            allowed,
            state_names: Some(vec![
                "Healthy".to_owned(),
                "Ill".to_owned(),
                "Dead".to_owned(),
            ]),
        }
    }

    /// Construct a single-origin competing-risks graph with state `0` transitioning to causes `1..=n_causes`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `n_causes == 0`.
    pub fn competing_risks(n_causes: usize) -> SoResult<Self> {
        if n_causes == 0 {
            return Err(SoError::InvalidInput(
                "TransitionGraph::competing_risks requires n_causes >= 1".to_owned(),
            ));
        }
        let edges: Vec<(usize, usize)> = (1..=n_causes).map(|c| (0, c)).collect();
        Self::new(n_causes + 1, &edges)
    }

    /// Construct a complete bidirectional graph connecting every ordered pair `g != h`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `n_states < 2`.
    pub fn complete(n_states: usize) -> SoResult<Self> {
        if n_states < 2 {
            return Err(SoError::InvalidInput(format!(
                "TransitionGraph::complete requires n_states >= 2, got {n_states}"
            )));
        }
        let mut allowed = vec![vec![true; n_states]; n_states];
        for (g, row) in allowed.iter_mut().enumerate() {
            row[g] = false;
        }
        Ok(Self {
            n_states,
            allowed,
            state_names: None,
        })
    }

    /// Attach custom state names of length `n_states`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `names.len() != self.n_states`.
    pub fn with_state_names(mut self, names: Vec<String>) -> SoResult<Self> {
        if names.len() != self.n_states {
            return Err(SoError::DimensionMismatch {
                context: "TransitionGraph::state_names".to_owned(),
                expected: self.n_states,
                actual: names.len(),
            });
        }
        self.state_names = Some(names);
        Ok(self)
    }

    /// Return all allowed directed transitions `(from, to)` in canonical lexicographic order.
    #[must_use]
    pub fn transitions(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (g, row) in self.allowed.iter().enumerate() {
            for (h, &ok) in row.iter().enumerate() {
                if ok {
                    out.push((g, h));
                }
            }
        }
        out
    }

    fn validate(&self) -> SoResult<()> {
        if self.n_states < 2 {
            return Err(SoError::InvalidInput(format!(
                "TransitionGraph requires n_states >= 2, got {}",
                self.n_states
            )));
        }
        if self.allowed.len() != self.n_states
            || self.allowed.iter().any(|r| r.len() != self.n_states)
        {
            return Err(SoError::DimensionMismatch {
                context: "TransitionGraph::allowed".to_owned(),
                expected: self.n_states,
                actual: self.allowed.len(),
            });
        }
        let mut n_edges = 0usize;
        for (g, row) in self.allowed.iter().enumerate() {
            if row[g] {
                return Err(SoError::InvalidInput(format!(
                    "TransitionGraph::allowed[{g}][{g}] must be false"
                )));
            }
            for &ok in row {
                if ok {
                    n_edges += 1;
                }
            }
        }
        if n_edges == 0 {
            return Err(SoError::InvalidInput(
                "TransitionGraph must allow at least one transition".to_owned(),
            ));
        }
        Ok(())
    }
}

/// State occupation probability vector and Greenwood covariance at time `t`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateOccupationResult {
    /// Evaluation time $t$.
    pub time: f64,
    /// Estimated state occupation probabilities $\hat{\pi}(t) \in \Delta^{S-1}$.
    pub probs: Vec<f64>,
    /// Exact Greenwood covariance matrix $\widehat{\mathrm{Cov}}(\hat{\pi}(t)) \in \mathbb{R}^{S \times S}$.
    #[serde(with = "serde_mat")]
    pub cov: Mat<f64>,
    /// Pointwise Greenwood standard errors $\sqrt{\widehat{\mathrm{Var}}(\hat{\pi}_h(t))}$.
    pub std_errors: Vec<f64>,
}

/// Restricted Mean Time in State $\operatorname{RMST}_{ih}(s, \tau) = \int_s^\tau P_{ih}(s, u)\,du$
/// with exact backward-recursion Greenwood variance and confidence intervals.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiStateRmstResult {
    /// Landmark start time $s$.
    pub start_time: f64,
    /// Horizon time $\tau > s$.
    pub tau: f64,
    /// Point estimates $\widehat{\mathrm{RMST}}_{ih}(s, \tau)$ (`S x S`).
    #[serde(with = "serde_mat")]
    pub rmst: Mat<f64>,
    /// Exact Greenwood variances $\widehat{\mathrm{Var}}(\widehat{\mathrm{RMST}}_{ih}(s, \tau))$ (`S x S`).
    #[serde(with = "serde_mat")]
    pub variance: Mat<f64>,
    /// Standard errors $\sqrt{\widehat{\mathrm{Var}}(\widehat{\mathrm{RMST}}_{ih}(s, \tau))}$ (`S x S`).
    #[serde(with = "serde_mat")]
    pub std_errors: Mat<f64>,
    /// Lower normal-approximation confidence bounds (`S x S`).
    #[serde(with = "serde_mat")]
    pub ci_lower: Mat<f64>,
    /// Upper normal-approximation confidence bounds (`S x S`).
    #[serde(with = "serde_mat")]
    pub ci_upper: Mat<f64>,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
}

/// Fitted non-parametric matrix-product Aalen–Johansen multi-state model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiStateAjFit {
    /// Number of states $S$.
    pub n_states: usize,
    /// Landmark start time $s$.
    pub start_time: f64,
    /// Sorted unique transition times $s < u_1 < \dots < u_M$.
    pub timeline: Vec<f64>,
    /// Transition probability matrices $\hat{P}(s, u_k)$ (`S x S`, length $M$).
    #[serde(with = "serde_vec_mat")]
    pub transition_probs: Vec<Mat<f64>>,
    /// Recursive Greenwood covariance matrices $V_k \in \mathbb{R}^{S^2 \times S^2}$ indexed by `(i, h) -> h * S + i`.
    #[serde(with = "serde_vec_mat")]
    pub cov_matrices: Vec<Mat<f64>>,
    /// Pointwise Greenwood standard errors (`S x S`, length $M$).
    #[serde(with = "serde_vec_mat")]
    pub std_errors: Vec<Mat<f64>>,
    /// Cumulative Nelson–Aalen transition hazard matrices $\hat{A}(s, u_k)$ (`S x S`, length $M$).
    #[serde(with = "serde_vec_mat")]
    pub cum_hazards: Vec<Mat<f64>>,
    /// Nelson–Aalen transition hazard increment matrices $d\hat{A}(u_k)$ (`S x S`, length $M$).
    #[serde(with = "serde_vec_mat")]
    pub d_hazards: Vec<Mat<f64>>,
    /// Weighted risk-set counts $Y_g(u_k)$ per state $g$ at each $u_k$.
    pub n_at_risk: Vec<Vec<f64>>,
    /// Weighted transition count matrices $dN_{gh}(u_k)$ at each $u_k$.
    #[serde(with = "serde_vec_mat")]
    pub n_transitions: Vec<Mat<f64>>,
}

/// Covariate sharing mode for [`MultiStateModel::fit_cox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionCovariateMode {
    /// Separate transition-specific coefficient vectors $\beta_q$ and baselines $H_{0,q}$ (default).
    #[default]
    TransitionSpecific,
    /// Shared coefficient vector $\beta$ across transitions with transition-stratified baselines $H_{0,q}$.
    Shared,
}

/// Configuration for [`MultiStateModel::fit_cox`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiStateCoxConfig {
    /// Covariate sharing mode (default [`TransitionCovariateMode::TransitionSpecific`]).
    pub mode: TransitionCovariateMode,
    /// Underlying [`CoxConfig`] forwarded to [`CoxTimeVarying::fit`].
    pub cox: CoxConfig,
}

impl Default for MultiStateCoxConfig {
    fn default() -> Self {
        Self {
            mode: TransitionCovariateMode::TransitionSpecific,
            cox: CoxConfig::default().with_robust(true),
        }
    }
}

impl MultiStateCoxConfig {
    /// Set the transition covariate sharing mode.
    #[must_use]
    pub fn with_mode(mut self, mode: TransitionCovariateMode) -> Self {
        self.mode = mode;
        self
    }

    /// Set the underlying Cox regression configuration.
    #[must_use]
    pub fn with_cox(mut self, cox: CoxConfig) -> Self {
        self.cox = cox;
        self
    }
}

/// Per-transition summary and optional fitted [`CoxTimeVaryingFit`] inside [`MultiStateCoxFit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransitionCoxEntry {
    /// Origin state $g$.
    pub from_state: usize,
    /// Destination state $h$.
    pub to_state: usize,
    /// Canonical transition index $q \in 0..K_{\mathrm{trans}}$.
    pub transition_id: usize,
    /// Number of observed transitions $g \to h$.
    pub n_events: usize,
    /// Number of episodes at risk in origin state $g$.
    pub n_at_risk_episodes: usize,
    /// Transition-specific [`CoxTimeVaryingFit`] (`Some` when `TransitionSpecific` and `n_events > 0`, `None` otherwise).
    pub fit: Option<CoxTimeVaryingFit>,
}

/// Fitted Markov Cox multi-state regression model returned by [`MultiStateModel::fit_cox`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiStateCoxFit {
    /// Directed transition graph over states `0..S`.
    pub graph: TransitionGraph,
    /// Covariate sharing mode used during fitting.
    pub mode: TransitionCovariateMode,
    /// Number of covariates $p$.
    pub n_covariates: usize,
    /// Joint transition-stratified fit when `mode == TransitionCovariateMode::Shared`.
    pub shared_fit: Option<CoxTimeVaryingFit>,
    /// Per-transition metadata and transition-specific fits in canonical edge order.
    pub transitions: Vec<TransitionCoxEntry>,
}

/// Arbitrary-graph multi-state survival estimator (Aalen–Johansen & Markov Cox).
#[derive(Debug, Clone, Copy, Default)]
pub struct MultiStateModel;

fn validate_episodes(episodes: &[MultiStateEpisode], graph: &TransitionGraph) -> SoResult<()> {
    graph.validate()?;
    if episodes.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "MultiStateModel episodes".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let s = graph.n_states;
    for (idx, ep) in episodes.iter().enumerate() {
        if !ep.start.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "episode.start".to_owned(),
                index: idx,
            });
        }
        if !ep.stop.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "episode.stop".to_owned(),
                index: idx,
            });
        }
        if !ep.weight.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "episode.weight".to_owned(),
                index: idx,
            });
        }
        if ep.start < 0.0 || ep.start >= ep.stop {
            return Err(SoError::InvalidInput(format!(
                "episode[{idx}] must satisfy 0 <= start < stop, got ({}, {})",
                ep.start, ep.stop
            )));
        }
        if ep.weight <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "episode[{idx}].weight must be strictly positive, got {}",
                ep.weight
            )));
        }
        if ep.from_state >= s {
            return Err(SoError::InvalidInput(format!(
                "episode[{idx}].from_state={} out of bounds for n_states={s}",
                ep.from_state
            )));
        }
        if let Some(to) = ep.to_state {
            if to >= s {
                return Err(SoError::InvalidInput(format!(
                    "episode[{idx}].to_state={to} out of bounds for n_states={s}",
                )));
            }
            if !graph.allowed[ep.from_state][to] {
                return Err(SoError::InvalidInput(format!(
                    "episode[{idx}] transition ({} -> {to}) is disallowed by TransitionGraph",
                    ep.from_state
                )));
            }
        }
    }
    Ok(())
}

/// Multinomial Greenwood row-increment covariance $\Sigma^{(g)}(u_k) \in \mathbb{R}^{S \times S}$
/// for origin state $g$ with risk count $Y_g > 0$ and transition counts $dN_{gh}$.
fn row_greenwood_sigma(s: usize, g: usize, yg: f64, dn_row: &[f64]) -> Mat<f64> {
    let mut sig = Mat::<f64>::zeros(s, s);
    if yg <= 0.0 {
        return sig;
    }
    let yg3 = yg * yg * yg;
    let mut dn_tot = 0.0_f64;
    for (h, &v) in dn_row.iter().enumerate() {
        if h != g {
            dn_tot += v;
        }
    }
    let rem = yg - dn_tot;
    sig[(g, g)] = (dn_tot * rem) / yg3;
    for h in 0..s {
        if h == g {
            continue;
        }
        let dnh = dn_row[h];
        sig[(h, h)] = (dnh * (yg - dnh)) / yg3;
        let cross_g = -(dnh * rem) / yg3;
        sig[(h, g)] = cross_g;
        sig[(g, h)] = cross_g;
        for h2 in (h + 1)..s {
            if h2 == g {
                continue;
            }
            let cross = -(dnh * dn_row[h2]) / yg3;
            sig[(h, h2)] = cross;
            sig[(h2, h)] = cross;
        }
    }
    sig
}

impl MultiStateModel {
    /// Fit the non-parametric matrix-product Aalen–Johansen transition probability matrix
    /// $\hat{P}(s, t) = \prod_{s < u_k \le t} (I_S + d\hat{A}(u_k))$ and exact recursive
    /// Greenwood covariance starting from landmark time `start_time >= 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `episodes`, `graph`, or `start_time` is invalid.
    pub fn fit_aalen_johansen(
        episodes: &[MultiStateEpisode],
        graph: &TransitionGraph,
        start_time: f64,
    ) -> SoResult<MultiStateAjFit> {
        validate_episodes(episodes, graph)?;
        validate_non_negative("start_time", start_time)?;

        let s = graph.n_states;
        let s2 = s * s;

        // Collect all strictly increasing distinct transition times u_k > start_time.
        let mut time_bits: BTreeSet<u64> = BTreeSet::new();
        for ep in episodes {
            if ep.to_state.is_some() && ep.stop > start_time {
                time_bits.insert(ep.stop.to_bits());
            }
        }
        let timeline: Vec<f64> = time_bits.into_iter().map(f64::from_bits).collect();
        let m_times = timeline.len();

        let mut transition_probs = Vec::with_capacity(m_times);
        let mut cov_matrices = Vec::with_capacity(m_times);
        let mut std_errors = Vec::with_capacity(m_times);
        let mut cum_hazards = Vec::with_capacity(m_times);
        let mut d_hazards = Vec::with_capacity(m_times);
        let mut n_at_risk = Vec::with_capacity(m_times);
        let mut n_transitions = Vec::with_capacity(m_times);

        let mut p_cur = Mat::<f64>::identity(s, s);
        let mut v_cur = Mat::<f64>::zeros(s2, s2);
        let mut a_cum = Mat::<f64>::zeros(s, s);

        let mut dn_row_buf = vec![0.0_f64; s];

        for &u_k in &timeline {
            let mut y_k = vec![0.0_f64; s];
            let mut dn_k = Mat::<f64>::zeros(s, s);

            for ep in episodes {
                if ep.start < u_k && u_k <= ep.stop {
                    y_k[ep.from_state] += ep.weight;
                    if ep.stop == u_k
                        && let Some(to) = ep.to_state
                    {
                        dn_k[(ep.from_state, to)] += ep.weight;
                    }
                }
            }

            let mut da_k = Mat::<f64>::zeros(s, s);
            let mut step_k = Mat::<f64>::identity(s, s);
            let mut sigmas: Vec<Mat<f64>> = Vec::with_capacity(s);

            for g in 0..s {
                let yg = y_k[g];
                let mut dn_tot = 0.0_f64;
                for h in 0..s {
                    dn_row_buf[h] = if h == g { 0.0 } else { dn_k[(g, h)] };
                    dn_tot += dn_row_buf[h];
                }
                if yg > 0.0 {
                    for h in 0..s {
                        if h != g {
                            let inc = dn_row_buf[h] / yg;
                            da_k[(g, h)] = inc;
                            step_k[(g, h)] = inc;
                            a_cum[(g, h)] += inc;
                        }
                    }
                    let diag_inc = -dn_tot / yg;
                    da_k[(g, g)] = diag_inc;
                    step_k[(g, g)] = 1.0 + diag_inc;
                    a_cum[(g, g)] += diag_inc;
                }
                sigmas.push(row_greenwood_sigma(s, g, yg, &dn_row_buf));
            }

            // Recursive Greenwood covariance update (ABGK 1993 eq. 4.4.17):
            // V_k[(i,h), (i',h')] = sum_{a,b} step[a,h] * V_{k-1}[(i,a),(i',b)] * step[b,h']
            //                     + sum_g P_{k-1}[i,g] * P_{k-1}[i',g] * Sigma^{(g)}[h,h']
            // Factor the first term in two O(S^4) contractions via W[(i,h),(i',b)] = sum_a step[a,h] V[(i,a),(i',b)].
            let mut w_tmp = vec![0.0_f64; s2 * s2];
            for i in 0..s {
                for h in 0..s {
                    let row_ih = h * s + i;
                    let w_row = &mut w_tmp[row_ih * s2..(row_ih + 1) * s2];
                    for a in 0..s {
                        let s_ah = step_k[(a, h)];
                        if s_ah == 0.0 {
                            continue;
                        }
                        let row_ia = a * s + i;
                        for col in 0..s2 {
                            w_row[col] += s_ah * v_cur[(row_ia, col)];
                        }
                    }
                }
            }

            let mut v_next = Mat::<f64>::zeros(s2, s2);
            for i in 0..s {
                for h in 0..s {
                    let row_ih = h * s + i;
                    let w_row = &w_tmp[row_ih * s2..(row_ih + 1) * s2];
                    for i2 in 0..s {
                        for h2 in 0..s {
                            let col_i2h2 = h2 * s + i2;
                            let mut val = 0.0_f64;
                            for b in 0..s {
                                let s_bh2 = step_k[(b, h2)];
                                if s_bh2 != 0.0 {
                                    val += w_row[b * s + i2] * s_bh2;
                                }
                            }
                            for (g, sig_g) in sigmas.iter().enumerate() {
                                let s_hh2 = sig_g[(h, h2)];
                                if s_hh2 != 0.0 {
                                    val += p_cur[(i, g)] * p_cur[(i2, g)] * s_hh2;
                                }
                            }
                            v_next[(row_ih, col_i2h2)] = val;
                        }
                    }
                }
            }

            // Symmetrize V_next to keep numerical symmetry exact.
            for r in 0..s2 {
                for c in (r + 1)..s2 {
                    let avg = 0.5 * (v_next[(r, c)] + v_next[(c, r)]);
                    v_next[(r, c)] = avg;
                    v_next[(c, r)] = avg;
                }
            }

            let p_next = mat_mul(p_cur.as_ref(), step_k.as_ref())?;
            let mut se_k = Mat::<f64>::zeros(s, s);
            for i in 0..s {
                for h in 0..s {
                    let idx = h * s + i;
                    se_k[(i, h)] = v_next[(idx, idx)].max(0.0).sqrt();
                }
            }

            p_cur = p_next;
            v_cur = v_next;

            transition_probs.push(p_cur.clone());
            cov_matrices.push(v_cur.clone());
            std_errors.push(se_k);
            cum_hazards.push(a_cum.clone());
            d_hazards.push(da_k);
            n_at_risk.push(y_k);
            n_transitions.push(dn_k);
        }

        Ok(MultiStateAjFit {
            n_states: s,
            start_time,
            timeline,
            transition_probs,
            cov_matrices,
            std_errors,
            cum_hazards,
            d_hazards,
            n_at_risk,
            n_transitions,
        })
    }

    /// Fit a Markov Cox multi-state regression model across all allowed transitions in `graph`,
    /// reusing [`CoxTimeVarying`] with subject-clustered Lin–Wei sandwich variance.
    ///
    /// Handles transitions with zero observed events gracefully ($d\hat{A}_{gh} \equiv 0$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are invalid, dimensions mismatch, or no transition has
    /// any observed event under [`TransitionCovariateMode::Shared`].
    pub fn fit_cox(
        episodes: &[MultiStateEpisode],
        x: MatRef<'_, f64>,
        graph: &TransitionGraph,
        config: &MultiStateCoxConfig,
    ) -> SoResult<MultiStateCoxFit> {
        validate_episodes(episodes, graph)?;
        let n_ep = episodes.len();
        let p = x.ncols();
        if x.nrows() != n_ep {
            return Err(SoError::DimensionMismatch {
                context: "MultiStateModel::fit_cox covariate rows".to_owned(),
                expected: n_ep,
                actual: x.nrows(),
            });
        }
        if p == 0 {
            return Err(SoError::InvalidInput(
                "MultiStateModel::fit_cox requires at least one covariate column".to_owned(),
            ));
        }
        validate_finite_mat("x", x)?;

        let edge_list = graph.transitions();
        let mut entries = Vec::with_capacity(edge_list.len());

        match config.mode {
            TransitionCovariateMode::TransitionSpecific => {
                for (q, &(from_s, to_s)) in edge_list.iter().enumerate() {
                    let row_indices: Vec<usize> = episodes
                        .iter()
                        .enumerate()
                        .filter_map(|(i, ep)| (ep.from_state == from_s).then_some(i))
                        .collect();
                    let n_risk = row_indices.len();
                    let mut start_q = Vec::with_capacity(n_risk);
                    let mut stop_q = Vec::with_capacity(n_risk);
                    let mut ev_q = Vec::with_capacity(n_risk);
                    let mut id_q = Vec::with_capacity(n_risk);
                    let mut w_q = Vec::with_capacity(n_risk);
                    let mut n_ev = 0usize;
                    let mut has_non_unit_w = false;

                    for &i in &row_indices {
                        let ep = episodes[i];
                        let is_ev = ep.to_state == Some(to_s);
                        if is_ev {
                            n_ev += 1;
                        }
                        if (ep.weight - 1.0).abs() > 0.0 {
                            has_non_unit_w = true;
                        }
                        start_q.push(ep.start);
                        stop_q.push(ep.stop);
                        ev_q.push(is_ev);
                        id_q.push(ep.subject_id);
                        w_q.push(ep.weight);
                    }

                    let fit = if n_ev == 0 {
                        None
                    } else {
                        let x_q = Mat::from_fn(n_risk, p, |r, c| x[(row_indices[r], c)]);
                        let mut cfg_q = config.cox.clone();
                        cfg_q.strata = None;
                        cfg_q.clusters = None;
                        cfg_q.robust = true;
                        if has_non_unit_w {
                            cfg_q.weights = Weights::analytic(w_q)?;
                        } else {
                            cfg_q.weights = Weights::Uniform;
                        }
                        Some(CoxTimeVarying::fit(
                            x_q.as_ref(),
                            &start_q,
                            &stop_q,
                            &ev_q,
                            Some(&id_q),
                            &cfg_q,
                        )?)
                    };

                    entries.push(TransitionCoxEntry {
                        from_state: from_s,
                        to_state: to_s,
                        transition_id: q,
                        n_events: n_ev,
                        n_at_risk_episodes: n_risk,
                        fit,
                    });
                }

                Ok(MultiStateCoxFit {
                    graph: graph.clone(),
                    mode: TransitionCovariateMode::TransitionSpecific,
                    n_covariates: p,
                    shared_fit: None,
                    transitions: entries,
                })
            }
            TransitionCovariateMode::Shared => {
                // Expand each episode across all outgoing allowed transitions (mstate::msprep).
                let mut row_src = Vec::new();
                let mut start_exp = Vec::new();
                let mut stop_exp = Vec::new();
                let mut ev_exp = Vec::new();
                let mut id_exp = Vec::new();
                let mut strata_exp = Vec::new();
                let mut w_exp = Vec::new();
                let mut has_non_unit_w = false;

                let mut ev_counts = vec![0usize; edge_list.len()];
                let mut risk_counts = vec![0usize; edge_list.len()];

                for (i, ep) in episodes.iter().enumerate() {
                    if (ep.weight - 1.0).abs() > 0.0 {
                        has_non_unit_w = true;
                    }
                    for (q, &(from_s, to_s)) in edge_list.iter().enumerate() {
                        if ep.from_state == from_s {
                            let is_ev = ep.to_state == Some(to_s);
                            risk_counts[q] += 1;
                            if is_ev {
                                ev_counts[q] += 1;
                            }
                            row_src.push(i);
                            start_exp.push(ep.start);
                            stop_exp.push(ep.stop);
                            ev_exp.push(is_ev);
                            id_exp.push(ep.subject_id);
                            strata_exp.push(q);
                            w_exp.push(ep.weight);
                        }
                    }
                }

                let total_events: usize = ev_counts.iter().sum();
                if total_events == 0 {
                    return Err(SoError::InsufficientObservations {
                        context: "MultiStateModel::fit_cox (Shared mode total events)".to_owned(),
                        required: 1,
                        actual: 0,
                    });
                }

                let x_exp = Mat::from_fn(row_src.len(), p, |r, c| x[(row_src[r], c)]);
                let mut cfg_shared = config.cox.clone();
                cfg_shared.strata = Some(strata_exp);
                cfg_shared.clusters = None;
                cfg_shared.robust = true;
                if has_non_unit_w {
                    cfg_shared.weights = Weights::analytic(w_exp)?;
                } else {
                    cfg_shared.weights = Weights::Uniform;
                }

                let shared_fit = CoxTimeVarying::fit(
                    x_exp.as_ref(),
                    &start_exp,
                    &stop_exp,
                    &ev_exp,
                    Some(&id_exp),
                    &cfg_shared,
                )?;

                for (q, &(from_s, to_s)) in edge_list.iter().enumerate() {
                    entries.push(TransitionCoxEntry {
                        from_state: from_s,
                        to_state: to_s,
                        transition_id: q,
                        n_events: ev_counts[q],
                        n_at_risk_episodes: risk_counts[q],
                        fit: None,
                    });
                }

                Ok(MultiStateCoxFit {
                    graph: graph.clone(),
                    mode: TransitionCovariateMode::Shared,
                    n_covariates: p,
                    shared_fit: Some(shared_fit),
                    transitions: entries,
                })
            }
        }
    }
}

impl MultiStateAjFit {
    /// Evaluate the right-continuous step-function transition probability matrix $\hat{P}(s, t)$.
    #[must_use]
    pub fn transition_prob_at(&self, t: f64) -> Mat<f64> {
        let pos = self.timeline.partition_point(|&u| u <= t);
        if pos == 0 {
            Mat::<f64>::identity(self.n_states, self.n_states)
        } else {
            self.transition_probs[pos - 1].clone()
        }
    }

    /// Evaluate the pointwise Greenwood standard error matrix at time `t`.
    #[must_use]
    pub fn std_error_at(&self, t: f64) -> Mat<f64> {
        let pos = self.timeline.partition_point(|&u| u <= t);
        if pos == 0 {
            Mat::<f64>::zeros(self.n_states, self.n_states)
        } else {
            self.std_errors[pos - 1].clone()
        }
    }

    /// Evaluate the full $S^2 \times S^2$ Greenwood covariance matrix $V(t)$ at time `t`.
    #[must_use]
    pub fn cov_at(&self, t: f64) -> Mat<f64> {
        let s2 = self.n_states * self.n_states;
        let pos = self.timeline.partition_point(|&u| u <= t);
        if pos == 0 {
            Mat::<f64>::zeros(s2, s2)
        } else {
            self.cov_matrices[pos - 1].clone()
        }
    }

    /// Compute state occupation probabilities $\hat{\pi}(t)^\top = \pi(s)^\top \hat{P}(s, t)$
    /// and exact Greenwood covariance $\widehat{\mathrm{Cov}}(\hat{\pi}(t))$ given initial
    /// state probabilities `initial_probs` in $\Delta^{S-1}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `initial_probs` has wrong length, negative/non-finite entries,
    /// or does not sum to `1.0` within `1e-6`, or if `t < self.start_time`.
    pub fn state_occupation(
        &self,
        initial_probs: &[f64],
        t: f64,
    ) -> SoResult<StateOccupationResult> {
        let s = self.n_states;
        if initial_probs.len() != s {
            return Err(SoError::DimensionMismatch {
                context: "initial_probs".to_owned(),
                expected: s,
                actual: initial_probs.len(),
            });
        }
        validate_finite_slice("initial_probs", initial_probs)?;
        if !t.is_finite() || t < self.start_time {
            return Err(SoError::InvalidInput(format!(
                "evaluation time t={t} must be finite and >= start_time={}",
                self.start_time
            )));
        }
        let mut sum_pi = 0.0_f64;
        for (i, &pi) in initial_probs.iter().enumerate() {
            if pi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "initial_probs[{i}] must be non-negative, got {pi}"
                )));
            }
            sum_pi += pi;
        }
        if (sum_pi - 1.0).abs() > 1e-6 {
            return Err(SoError::InvalidInput(format!(
                "initial_probs must sum to 1.0, got {sum_pi}"
            )));
        }

        let p_mat = self.transition_prob_at(t);
        let v_mat = self.cov_at(t);

        let mut probs = vec![0.0_f64; s];
        for h in 0..s {
            let mut acc = 0.0_f64;
            for (i, &pi) in initial_probs.iter().enumerate() {
                acc += pi * p_mat[(i, h)];
            }
            probs[h] = acc;
        }

        let mut cov = Mat::<f64>::zeros(s, s);
        for h in 0..s {
            for h2 in h..s {
                let mut acc = 0.0_f64;
                for (i, &pi) in initial_probs.iter().enumerate() {
                    if pi == 0.0 {
                        continue;
                    }
                    let row = h * s + i;
                    for (i2, &pi2) in initial_probs.iter().enumerate() {
                        if pi2 == 0.0 {
                            continue;
                        }
                        acc += pi * pi2 * v_mat[(row, h2 * s + i2)];
                    }
                }
                cov[(h, h2)] = acc;
                cov[(h2, h)] = acc;
            }
        }
        let std_errors: Vec<f64> = (0..s).map(|h| cov[(h, h)].max(0.0).sqrt()).collect();

        Ok(StateOccupationResult {
            time: t,
            probs,
            cov,
            std_errors,
        })
    }

    /// Compute the exact Restricted Mean Time in State
    /// $\widehat{\mathrm{RMST}}_{ih}(s, \tau) = \int_s^\tau \hat{P}_{ih}(s, u)\,du$
    /// and exact Greenwood variance via backward integral matrix recursion.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `tau <= self.start_time`, `tau` is non-finite, or `alpha` is not in `(0, 1)`.
    pub fn rmst(&self, tau: f64, alpha: f64) -> SoResult<MultiStateRmstResult> {
        validate_alpha(alpha)?;
        if !tau.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "tau".to_owned(),
                index: 0,
            });
        }
        if tau <= self.start_time {
            return Err(SoError::InvalidInput(format!(
                "RMST horizon tau={tau} must be strictly greater than start_time={}",
                self.start_time
            )));
        }

        let s = self.n_states;
        let m_tau = self.timeline.partition_point(|&u| u <= tau);

        // Point estimate: RMST_{ih}(s, tau) = sum_{k=0}^{m_tau} P_{ih}(s, u_k) * (u_{k+1} - u_k)
        // where u_0 = s and u_{m_tau + 1} = tau.
        let mut rmst = Mat::<f64>::zeros(s, s);
        let eye = Mat::<f64>::identity(s, s);
        for k in 0..=m_tau {
            let u_lo = if k == 0 {
                self.start_time
            } else {
                self.timeline[k - 1]
            };
            let u_hi = if k == m_tau { tau } else { self.timeline[k] };
            let dt = u_hi - u_lo;
            if dt <= 0.0 {
                continue;
            }
            let p_k = if k == 0 {
                eye.as_ref()
            } else {
                self.transition_probs[k - 1].as_ref()
            };
            for i in 0..s {
                for h in 0..s {
                    rmst[(i, h)] += p_k[(i, h)] * dt;
                }
            }
        }

        // Exact backward integral recursion:
        // R_tilde(u_{m_tau}, tau) = (tau - u_{m_tau}) I_S
        // R_tilde(u_{k-1}, tau)   = (u_k - u_{k-1}) I_S + (I_S + dA(u_k)) R_tilde(u_k, tau)
        // Var(RMST_{ih}) = sum_{k=1}^{m_tau} sum_{g=0}^{S-1} P_{ig}(s, u_{k-1})^2 * (R_tilde_{.,h}(u_k, tau)^T Sigma^{(g)}(u_k) R_tilde_{.,h}(u_k, tau)).
        let mut variance = Mat::<f64>::zeros(s, s);
        if m_tau > 0 {
            let mut r_tilde_list: Vec<Mat<f64>> = vec![Mat::<f64>::zeros(s, s); m_tau];
            let last_dt = tau - self.timeline[m_tau - 1];
            let mut r_cur = Mat::<f64>::zeros(s, s);
            for g in 0..s {
                r_cur[(g, g)] = last_dt;
            }
            r_tilde_list[m_tau - 1] = r_cur.clone();

            for k in (1..m_tau).rev() {
                // Compute step_{k+1} = I + dA(u_{k+1}) where index is k (0-based for u_{k+1}).
                let da_next = &self.d_hazards[k];
                let step_next = Mat::from_fn(s, s, |a, b| {
                    if a == b {
                        1.0 + da_next[(a, b)]
                    } else {
                        da_next[(a, b)]
                    }
                });
                let prod = mat_mul(step_next.as_ref(), r_cur.as_ref())?;
                let dt_k = self.timeline[k] - self.timeline[k - 1];
                let mut r_prev = prod;
                for g in 0..s {
                    r_prev[(g, g)] += dt_k;
                }
                r_tilde_list[k - 1] = r_prev.clone();
                r_cur = r_prev;
            }

            let mut dn_row = vec![0.0_f64; s];
            for k in 0..m_tau {
                // Step index k corresponds to jump time u_{k+1} = timeline[k].
                let p_prev = if k == 0 {
                    eye.as_ref()
                } else {
                    self.transition_probs[k - 1].as_ref()
                };
                let r_k = &r_tilde_list[k];
                let y_k = &self.n_at_risk[k];
                let dn_k = &self.n_transitions[k];

                for g in 0..s {
                    let yg = y_k[g];
                    if yg <= 0.0 {
                        continue;
                    }
                    for h in 0..s {
                        dn_row[h] = if h == g { 0.0 } else { dn_k[(g, h)] };
                    }
                    let sig_g = row_greenwood_sigma(s, g, yg, &dn_row);
                    for h in 0..s {
                        // Quadratic form q = r_k[:, h]^T * sig_g * r_k[:, h].
                        let mut quad = 0.0_f64;
                        for a in 0..s {
                            let ra = r_k[(a, h)];
                            if ra == 0.0 {
                                continue;
                            }
                            for b in 0..s {
                                let rb = r_k[(b, h)];
                                if rb != 0.0 {
                                    quad += ra * sig_g[(a, b)] * rb;
                                }
                            }
                        }
                        if quad == 0.0 {
                            continue;
                        }
                        for i in 0..s {
                            let pig = p_prev[(i, g)];
                            if pig != 0.0 {
                                variance[(i, h)] += pig * pig * quad;
                            }
                        }
                    }
                }
            }
        }

        let z = norm_ppf(1.0 - 0.5 * alpha);
        let span = tau - self.start_time;
        let mut std_errors = Mat::<f64>::zeros(s, s);
        let mut ci_lower = Mat::<f64>::zeros(s, s);
        let mut ci_upper = Mat::<f64>::zeros(s, s);
        for i in 0..s {
            for h in 0..s {
                let v = variance[(i, h)].max(0.0);
                variance[(i, h)] = v;
                let se = v.sqrt();
                std_errors[(i, h)] = se;
                ci_lower[(i, h)] = (rmst[(i, h)] - z * se).clamp(0.0, span);
                ci_upper[(i, h)] = (rmst[(i, h)] + z * se).clamp(0.0, span);
            }
        }

        Ok(MultiStateRmstResult {
            start_time: self.start_time,
            tau,
            rmst,
            variance,
            std_errors,
            ci_lower,
            ci_upper,
            alpha,
        })
    }
}

impl MultiStateCoxFit {
    /// Predict the subject-specific Markov transition probability matrix
    /// $\hat{P}(s, t \mid x_{\mathrm{new}}) = \prod_{s < u_k \le t} (I_S + d\hat{A}(u_k \mid x_{\mathrm{new}}))$.
    ///
    /// Uses global `shared_fit.x_mean` under [`TransitionCovariateMode::Shared`] and
    /// per-transition `fit_q.x_mean` under [`TransitionCovariateMode::TransitionSpecific`],
    /// setting $d\hat{A}_{gh} \equiv 0$ on transitions with zero observed events.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x_new` has wrong length or non-finite entries, or `t < s`.
    pub fn predict_transition_probs(&self, x_new: &[f64], s: f64, t: f64) -> SoResult<Mat<f64>> {
        if x_new.len() != self.n_covariates {
            return Err(SoError::DimensionMismatch {
                context: "MultiStateCoxFit::predict_transition_probs x_new".to_owned(),
                expected: self.n_covariates,
                actual: x_new.len(),
            });
        }
        validate_finite_slice("x_new", x_new)?;
        validate_non_negative("s", s)?;
        if !t.is_finite() || t < s {
            return Err(SoError::InvalidInput(format!(
                "predict_transition_probs requires finite t >= s, got s={s}, t={t}"
            )));
        }

        let n_states = self.graph.n_states;
        if t == s {
            return Ok(Mat::<f64>::identity(n_states, n_states));
        }

        // Collect (time_bits -> list of (from, to, d_hazard)) across all transitions in (s, t].
        let mut jumps: BTreeMap<u64, Vec<(usize, usize, f64)>> = BTreeMap::new();

        match self.mode {
            TransitionCovariateMode::Shared => {
                let shared = self.shared_fit.as_ref().ok_or_else(|| {
                    SoError::NumericalInstability(
                        "MultiStateCoxFit in Shared mode missing shared_fit".to_owned(),
                    )
                })?;
                let mut eta = 0.0_f64;
                for j in 0..self.n_covariates {
                    eta += (x_new[j] - shared.x_mean[j]) * shared.coefficients[j];
                }
                if !eta.is_finite() || eta.abs() > 500.0 {
                    return Err(SoError::NumericalInstability(
                        "MultiStateCoxFit linear predictor overflowed safe exp range".to_owned(),
                    ));
                }
                let risk = eta.exp();

                for entry in &self.transitions {
                    if entry.n_events == 0 {
                        continue;
                    }
                    if let Some(base) = shared
                        .baseline_hazards
                        .iter()
                        .find(|b| b.stratum_id == entry.transition_id)
                    {
                        collect_centered_increments(
                            base,
                            s,
                            t,
                            risk,
                            entry.from_state,
                            entry.to_state,
                            &mut jumps,
                        );
                    }
                }
            }
            TransitionCovariateMode::TransitionSpecific => {
                for entry in &self.transitions {
                    let Some(ref fit_q) = entry.fit else {
                        // Zero-event transition: dA_{gh} === 0.
                        continue;
                    };
                    let mut eta_q = 0.0_f64;
                    for j in 0..self.n_covariates {
                        eta_q += (x_new[j] - fit_q.x_mean[j]) * fit_q.coefficients[j];
                    }
                    if !eta_q.is_finite() || eta_q.abs() > 500.0 {
                        return Err(SoError::NumericalInstability(
                            "MultiStateCoxFit linear predictor overflowed safe exp range"
                                .to_owned(),
                        ));
                    }
                    let risk_q = eta_q.exp();
                    if let Some(base) = fit_q.baseline_hazards.first() {
                        collect_centered_increments(
                            base,
                            s,
                            t,
                            risk_q,
                            entry.from_state,
                            entry.to_state,
                            &mut jumps,
                        );
                    }
                }
            }
        }

        let mut p_cur = Mat::<f64>::identity(n_states, n_states);
        for (_t_bits, edge_incs) in jumps {
            let mut step = Mat::<f64>::identity(n_states, n_states);
            let mut row_out = vec![0.0_f64; n_states];
            for (g, h, dh) in edge_incs {
                step[(g, h)] += dh;
                row_out[g] += dh;
            }
            for (g, &tot_out) in row_out.iter().enumerate() {
                if tot_out > 1.0 {
                    // Guard extreme covariate extrapolation so each jump remains row-stochastic.
                    let scale = 1.0 / tot_out;
                    for h in 0..n_states {
                        if h != g {
                            step[(g, h)] *= scale;
                        }
                    }
                    step[(g, g)] = 0.0;
                } else {
                    step[(g, g)] = 1.0 - tot_out;
                }
            }
            p_cur = mat_mul(p_cur.as_ref(), step.as_ref())?;
        }

        Ok(p_cur)
    }
}

fn collect_centered_increments(
    base: &StratumBaseline,
    s: f64,
    t: f64,
    risk: f64,
    from_state: usize,
    to_state: usize,
    jumps: &mut BTreeMap<u64, Vec<(usize, usize, f64)>>,
) {
    let mut prev_h = 0.0_f64;
    for (&u_k, &h_cum) in base
        .timeline
        .iter()
        .zip(base.centered_cumulative_hazard.iter())
    {
        let dh = (h_cum - prev_h).max(0.0);
        prev_h = h_cum;
        if u_k > s && u_k <= t && dh > 0.0 {
            jumps
                .entry(u_k.to_bits())
                .or_default()
                .push((from_state, to_state, dh * risk));
        }
    }
}

// ============================================================================
// 2. Recurrent Event Regression (Andersen–Gill, PWP-TT, PWP-GT, WLW)
// ============================================================================

/// Recurrent event Cox regression formulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecurrentMethod {
    /// Andersen–Gill (1982) intensity model: common baseline, calendar `(start, stop]` risk sets,
    /// subject-clustered Lin–Wei sandwich variance (default).
    #[default]
    AndersenGill,
    /// Prentice–Williams–Peterson Total Time (PWP-TT): calendar `(start, stop]` risk sets
    /// stratified by event order $k = 1, 2, \dots$ with subject-clustered sandwich variance.
    PwpTotalTime,
    /// Prentice–Williams–Peterson Gap Time (PWP-GT): reset gap durations `(0, stop - start]`
    /// stratified by event order $k = 1, 2, \dots$ with subject-clustered sandwich variance.
    PwpGapTime,
    /// Wei–Lin–Weissfeld (1989) marginal model: every subject enters every stratum $k = 1 \dots K_{\max}$
    /// from time `0` (with event time $T_{i,k}$ if $k \le e_i$, else censored at $C_i$) with
    /// subject-clustered Lin–Wei sandwich variance.
    WlwMarginal,
}

/// Configuration for [`RecurrentEventModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecurrentConfig {
    /// Recurrent-event formulation (default [`RecurrentMethod::AndersenGill`]).
    pub method: RecurrentMethod,
    /// Underlying [`CoxConfig`] (`robust` is always forced `true` with subject clustering).
    pub cox: CoxConfig,
    /// Optional cap $K_{\max} \ge 1$ on event-order strata for PWP and WLW models.
    pub max_order: Option<usize>,
    /// When `true` in [`RecurrentMethod::WlwMarginal`], estimate stratum-specific covariate
    /// blocks $\beta_1, \dots, \beta_{K_{\max}}$ jointly with exact subject-clustered sandwich covariance.
    pub stratum_specific_coefs: bool,
}

impl Default for RecurrentConfig {
    fn default() -> Self {
        Self {
            method: RecurrentMethod::AndersenGill,
            cox: CoxConfig::default().with_robust(true),
            max_order: None,
            stratum_specific_coefs: false,
        }
    }
}

impl RecurrentConfig {
    /// Construct a default configuration for the given [`RecurrentMethod`].
    #[must_use]
    pub fn new(method: RecurrentMethod) -> Self {
        Self {
            method,
            ..Self::default()
        }
    }

    /// Set the underlying [`CoxConfig`].
    #[must_use]
    pub fn with_cox(mut self, cox: CoxConfig) -> Self {
        self.cox = cox;
        self
    }

    /// Set the maximum event-order stratum $K_{\max}$.
    #[must_use]
    pub const fn with_max_order(mut self, max_order: Option<usize>) -> Self {
        self.max_order = max_order;
        self
    }

    /// Enable or disable stratum-specific coefficients in [`RecurrentMethod::WlwMarginal`].
    #[must_use]
    pub const fn with_stratum_specific_coefs(mut self, enabled: bool) -> Self {
        self.stratum_specific_coefs = enabled;
        self
    }
}

/// Fitted recurrent-event Cox model returned by [`RecurrentEventModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecurrentEventFit {
    /// Recurrent-event formulation used.
    pub method: RecurrentMethod,
    /// Estimated log-hazard-ratio coefficients $\hat{\beta}$.
    pub coefficients: Vec<f64>,
    /// Hazard ratios $\exp(\hat{\beta}_j)$.
    pub hazard_ratios: Vec<f64>,
    /// Subject-clustered Lin–Wei robust sandwich covariance matrix.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Model-based inverse observed information covariance matrix $I(\hat{\beta})^{-1}$.
    #[serde(with = "serde_mat")]
    pub naive_vcov: Mat<f64>,
    /// Subject-clustered Lin–Wei robust standard errors.
    pub std_errors: Vec<f64>,
    /// Wald $z$-statistics $\hat{\beta}_j / \widehat{\mathrm{SE}}_j$.
    pub z_values: Vec<f64>,
    /// Two-sided Wald p-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals for $\beta_j$.
    pub conf_int: Vec<ConfInt>,
    /// Maximized partial log-likelihood $\ell(\hat{\beta})$.
    pub log_partial_likelihood: f64,
    /// Null partial log-likelihood $\ell(0)$.
    pub null_log_partial_likelihood: f64,
    /// Global Wald test under the subject-clustered sandwich covariance.
    pub wald_test: HypothesisTest,
    /// Baseline cumulative hazards per stratum.
    pub baseline_hazards: Vec<StratumBaseline>,
    /// Coefficient column names.
    pub col_names: Vec<String>,
    /// Number of unique subjects.
    pub n_subjects: usize,
    /// Number of fitted risk intervals / rows.
    pub n_intervals: usize,
    /// Total number of recurrent events included in the fit.
    pub n_events: usize,
    /// Number of baseline hazard strata.
    pub n_strata: usize,
    /// Convergence indicator.
    pub converged: bool,
    /// Newton-Raphson iterations completed.
    pub iterations: usize,
    /// Confidence interval significance level $\alpha$.
    pub alpha: f64,
}

/// Recurrent-event semi-parametric Cox regression estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct RecurrentEventModel;

fn validate_recurrent_inputs(
    x: MatRef<'_, f64>,
    subject_id: &[usize],
    start: &[f64],
    stop: &[f64],
    event: &[bool],
) -> SoResult<()> {
    let n = x.nrows();
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: "RecurrentEventModel::fit".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if x.ncols() == 0 {
        return Err(SoError::InvalidInput(
            "RecurrentEventModel::fit requires at least one covariate column".to_owned(),
        ));
    }
    if subject_id.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "subject_id".to_owned(),
            expected: n,
            actual: subject_id.len(),
        });
    }
    if start.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "start".to_owned(),
            expected: n,
            actual: start.len(),
        });
    }
    if stop.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "stop".to_owned(),
            expected: n,
            actual: stop.len(),
        });
    }
    if event.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "event".to_owned(),
            expected: n,
            actual: event.len(),
        });
    }
    validate_finite_mat("x", x)?;
    validate_finite_slice("start", start)?;
    validate_finite_slice("stop", stop)?;
    for i in 0..n {
        if start[i] < 0.0 || start[i] >= stop[i] {
            return Err(SoError::InvalidInput(format!(
                "recurrent episode {i} must satisfy 0 <= start < stop, got ({}, {})",
                start[i], stop[i]
            )));
        }
    }
    Ok(())
}

/// Assign chronological event-order strata $k \in \{1, 2, \dots\}$ per subject.
fn compute_event_orders(
    subject_id: &[usize],
    start: &[f64],
    stop: &[f64],
    event: &[bool],
) -> Vec<usize> {
    let mut by_subj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &sid) in subject_id.iter().enumerate() {
        by_subj.entry(sid).or_default().push(i);
    }
    let mut orders = vec![1usize; subject_id.len()];
    for mut idxs in by_subj.into_values() {
        idxs.sort_by(|&a, &b| {
            start[a]
                .total_cmp(&start[b])
                .then_with(|| stop[a].total_cmp(&stop[b]))
                .then_with(|| a.cmp(&b))
        });
        let mut prior_events = 0usize;
        for idx in idxs {
            orders[idx] = prior_events + 1;
            if event[idx] {
                prior_events += 1;
            }
        }
    }
    orders
}

impl RecurrentEventModel {
    /// Fit a recurrent-event Cox model (`AndersenGill`, `PwpTotalTime`, `PwpGapTime`, or
    /// `WlwMarginal`) with exact subject-clustered Lin–Wei sandwich variance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid intervals, mismatched dimensions, zero events, or
    /// singular Cox information matrix.
    pub fn fit(
        x: MatRef<'_, f64>,
        subject_id: &[usize],
        start: &[f64],
        stop: &[f64],
        event: &[bool],
        config: &RecurrentConfig,
    ) -> SoResult<RecurrentEventFit> {
        validate_recurrent_inputs(x, subject_id, start, stop, event)?;
        if let Some(m) = config.max_order
            && m == 0
        {
            return Err(SoError::InvalidInput(
                "RecurrentConfig::max_order must be at least 1".to_owned(),
            ));
        }

        let n = x.nrows();
        let p = x.ncols();

        match config.method {
            RecurrentMethod::AndersenGill => {
                let mut cfg = config.cox.clone();
                cfg.robust = true;
                cfg.clusters = None;
                let fit = CoxTimeVarying::fit(x, start, stop, event, Some(subject_id), &cfg)?;
                let n_strata = fit.baseline_hazards.len();
                Ok(RecurrentEventFit {
                    method: RecurrentMethod::AndersenGill,
                    coefficients: fit.coefficients,
                    hazard_ratios: fit.hazard_ratios,
                    vcov: fit.vcov,
                    naive_vcov: fit.naive_vcov,
                    std_errors: fit.std_errors,
                    z_values: fit.z_values,
                    p_values: fit.p_values,
                    conf_int: fit.conf_int,
                    log_partial_likelihood: fit.log_partial_likelihood,
                    null_log_partial_likelihood: fit.null_log_partial_likelihood,
                    wald_test: fit.wald_test,
                    baseline_hazards: fit.baseline_hazards,
                    col_names: fit.col_names,
                    n_subjects: fit.n_subjects,
                    n_intervals: fit.n_intervals,
                    n_events: fit.n_events,
                    n_strata,
                    converged: fit.converged,
                    iterations: fit.iterations,
                    alpha: fit.alpha,
                })
            }
            RecurrentMethod::PwpTotalTime => {
                let orders = compute_event_orders(subject_id, start, stop, event);
                let kept: Vec<usize> = match config.max_order {
                    Some(cap) => (0..n).filter(|&i| orders[i] <= cap).collect(),
                    None => (0..n).collect(),
                };
                if kept.is_empty() {
                    return Err(SoError::InsufficientObservations {
                        context: "PwpTotalTime episodes within max_order".to_owned(),
                        required: 1,
                        actual: 0,
                    });
                }
                let x_sub = Mat::from_fn(kept.len(), p, |r, c| x[(kept[r], c)]);
                let s_sub: Vec<f64> = kept.iter().map(|&i| start[i]).collect();
                let t_sub: Vec<f64> = kept.iter().map(|&i| stop[i]).collect();
                let e_sub: Vec<bool> = kept.iter().map(|&i| event[i]).collect();
                let id_sub: Vec<usize> = kept.iter().map(|&i| subject_id[i]).collect();
                let ord_sub: Vec<usize> = kept.iter().map(|&i| orders[i]).collect();

                let mut cfg = config.cox.clone();
                cfg.strata = Some(ord_sub);
                cfg.clusters = None;
                cfg.robust = true;
                let fit = CoxTimeVarying::fit(
                    x_sub.as_ref(),
                    &s_sub,
                    &t_sub,
                    &e_sub,
                    Some(&id_sub),
                    &cfg,
                )?;
                let n_strata = fit.baseline_hazards.len();
                Ok(RecurrentEventFit {
                    method: RecurrentMethod::PwpTotalTime,
                    coefficients: fit.coefficients,
                    hazard_ratios: fit.hazard_ratios,
                    vcov: fit.vcov,
                    naive_vcov: fit.naive_vcov,
                    std_errors: fit.std_errors,
                    z_values: fit.z_values,
                    p_values: fit.p_values,
                    conf_int: fit.conf_int,
                    log_partial_likelihood: fit.log_partial_likelihood,
                    null_log_partial_likelihood: fit.null_log_partial_likelihood,
                    wald_test: fit.wald_test,
                    baseline_hazards: fit.baseline_hazards,
                    col_names: fit.col_names,
                    n_subjects: fit.n_subjects,
                    n_intervals: fit.n_intervals,
                    n_events: fit.n_events,
                    n_strata,
                    converged: fit.converged,
                    iterations: fit.iterations,
                    alpha: fit.alpha,
                })
            }
            RecurrentMethod::PwpGapTime => {
                let orders = compute_event_orders(subject_id, start, stop, event);
                let kept: Vec<usize> = match config.max_order {
                    Some(cap) => (0..n).filter(|&i| orders[i] <= cap).collect(),
                    None => (0..n).collect(),
                };
                if kept.is_empty() {
                    return Err(SoError::InsufficientObservations {
                        context: "PwpGapTime episodes within max_order".to_owned(),
                        required: 1,
                        actual: 0,
                    });
                }
                let x_sub = Mat::from_fn(kept.len(), p, |r, c| x[(kept[r], c)]);
                let gaps: Vec<f64> = kept.iter().map(|&i| stop[i] - start[i]).collect();
                let e_sub: Vec<bool> = kept.iter().map(|&i| event[i]).collect();
                let id_sub: Vec<usize> = kept.iter().map(|&i| subject_id[i]).collect();
                let ord_sub: Vec<usize> = kept.iter().map(|&i| orders[i]).collect();

                let mut uniq_ids = id_sub.clone();
                uniq_ids.sort_unstable();
                uniq_ids.dedup();
                let n_subjects = uniq_ids.len();

                let mut cfg = config.cox.clone();
                cfg.strata = Some(ord_sub);
                cfg.clusters = Some(id_sub);
                cfg.robust = true;
                let fit = CoxPhModel::fit(x_sub.as_ref(), &gaps, &e_sub, &cfg)?;
                let n_strata = fit.baseline_hazards.len();
                Ok(RecurrentEventFit {
                    method: RecurrentMethod::PwpGapTime,
                    coefficients: fit.coefficients,
                    hazard_ratios: fit.hazard_ratios,
                    vcov: fit.vcov,
                    naive_vcov: fit.naive_vcov,
                    std_errors: fit.std_errors,
                    z_values: fit.z_values,
                    p_values: fit.p_values,
                    conf_int: fit.conf_int,
                    log_partial_likelihood: fit.log_partial_likelihood,
                    null_log_partial_likelihood: fit.null_log_partial_likelihood,
                    wald_test: fit.wald_test,
                    baseline_hazards: fit.baseline_hazards,
                    col_names: fit.col_names,
                    n_subjects,
                    n_intervals: fit.n_obs,
                    n_events: fit.n_events,
                    n_strata,
                    converged: fit.converged,
                    iterations: fit.iterations,
                    alpha: fit.alpha,
                })
            }
            RecurrentMethod::WlwMarginal => {
                // Group chronologically by subject_id to extract terminal C_i and event times T_{i,1..e_i}.
                let mut by_subj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for (i, &sid) in subject_id.iter().enumerate() {
                    by_subj.entry(sid).or_default().push(i);
                }

                struct SubjWlw {
                    sid: usize,
                    c_time: f64,
                    last_row: usize,
                    event_rows: Vec<(f64, usize)>,
                }

                let mut subjects = Vec::with_capacity(by_subj.len());
                let mut max_obs_events = 0usize;
                for (sid, mut idxs) in by_subj {
                    idxs.sort_by(|&a, &b| {
                        start[a]
                            .total_cmp(&start[b])
                            .then_with(|| stop[a].total_cmp(&stop[b]))
                            .then_with(|| a.cmp(&b))
                    });
                    let mut c_time = 0.0_f64;
                    let mut last_row = idxs[0];
                    let mut ev_rows = Vec::new();
                    for &idx in &idxs {
                        if stop[idx] >= c_time {
                            c_time = stop[idx];
                            last_row = idx;
                        }
                        if event[idx] {
                            ev_rows.push((stop[idx], idx));
                        }
                    }
                    if ev_rows.len() > max_obs_events {
                        max_obs_events = ev_rows.len();
                    }
                    subjects.push(SubjWlw {
                        sid,
                        c_time,
                        last_row,
                        event_rows: ev_rows,
                    });
                }

                let k_max = match config.max_order {
                    Some(cap) => cap.min(max_obs_events),
                    None => max_obs_events,
                };
                if k_max == 0 {
                    return Err(SoError::InsufficientObservations {
                        context: "WlwMarginal observed recurrent events".to_owned(),
                        required: 1,
                        actual: 0,
                    });
                }

                let n_subjects = subjects.len();
                let n_rows = n_subjects * k_max;
                let mut durations = Vec::with_capacity(n_rows);
                let mut ev_wlw = Vec::with_capacity(n_rows);
                let mut strata_wlw = Vec::with_capacity(n_rows);
                let mut clusters_wlw = Vec::with_capacity(n_rows);
                let mut src_rows = Vec::with_capacity(n_rows);

                for subj in &subjects {
                    for k in 1..=k_max {
                        strata_wlw.push(k);
                        clusters_wlw.push(subj.sid);
                        if k <= subj.event_rows.len() {
                            let (t_ev, r_idx) = subj.event_rows[k - 1];
                            durations.push(t_ev);
                            ev_wlw.push(true);
                            src_rows.push(r_idx);
                        } else {
                            durations.push(subj.c_time);
                            ev_wlw.push(false);
                            src_rows.push(subj.last_row);
                        }
                    }
                }

                let (x_wlw, col_names_opt) = if config.stratum_specific_coefs && k_max > 1 {
                    let p_tot = k_max * p;
                    let mut x_blk = Mat::<f64>::zeros(n_rows, p_tot);
                    for r in 0..n_rows {
                        let k0 = strata_wlw[r] - 1;
                        let src = src_rows[r];
                        for j in 0..p {
                            x_blk[(r, k0 * p + j)] = x[(src, j)];
                        }
                    }
                    let base_names: Vec<String> = match config.cox.col_names.as_deref() {
                        Some(names) if names.len() == p => names.to_vec(),
                        _ => (0..p).map(|j| format!("x{j}")).collect(),
                    };
                    let mut expanded_names = Vec::with_capacity(p_tot);
                    for k in 1..=k_max {
                        for name in &base_names {
                            expanded_names.push(format!("{name}_stratum{k}"));
                        }
                    }
                    (x_blk, Some(expanded_names))
                } else {
                    let x_mat = Mat::from_fn(n_rows, p, |r, c| x[(src_rows[r], c)]);
                    (x_mat, config.cox.col_names.clone())
                };

                let mut cfg = config.cox.clone();
                cfg.strata = Some(strata_wlw);
                cfg.clusters = Some(clusters_wlw);
                cfg.robust = true;
                cfg.col_names = col_names_opt;

                let fit = CoxPhModel::fit(x_wlw.as_ref(), &durations, &ev_wlw, &cfg)?;
                let n_strata = fit.baseline_hazards.len();
                Ok(RecurrentEventFit {
                    method: RecurrentMethod::WlwMarginal,
                    coefficients: fit.coefficients,
                    hazard_ratios: fit.hazard_ratios,
                    vcov: fit.vcov,
                    naive_vcov: fit.naive_vcov,
                    std_errors: fit.std_errors,
                    z_values: fit.z_values,
                    p_values: fit.p_values,
                    conf_int: fit.conf_int,
                    log_partial_likelihood: fit.log_partial_likelihood,
                    null_log_partial_likelihood: fit.null_log_partial_likelihood,
                    wald_test: fit.wald_test,
                    baseline_hazards: fit.baseline_hazards,
                    col_names: fit.col_names,
                    n_subjects,
                    n_intervals: fit.n_obs,
                    n_events: fit.n_events,
                    n_strata,
                    converged: fit.converged,
                    iterations: fit.iterations,
                    alpha: fit.alpha,
                })
            }
        }
    }
}

// ============================================================================
// 3. Mean Cumulative Function (Lawless–Nadeau & Ghosh–Lin)
// ============================================================================

/// Non-parametric Mean Cumulative Function (MCF) estimate returned by
/// [`mcf_nelson_aalen`] and [`mcf_ghosh_lin`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McfResult {
    /// Sorted unique event (or pooled event/death) times $t_1 < \dots < t_M$.
    pub timeline: Vec<f64>,
    /// Estimated Mean Cumulative Function $\hat{M}(t_m)$.
    pub mcf: Vec<f64>,
    /// Exact Lawless–Nadeau or Ghosh–Lin influence-function variance $\widehat{\mathrm{Var}}(\hat{M}(t_m))$.
    pub variance: Vec<f64>,
    /// Standard error $\sqrt{\widehat{\mathrm{Var}}(\hat{M}(t_m))}$.
    pub std_error: Vec<f64>,
    /// Lower log-scale $1 - \alpha$ confidence bound.
    pub ci_lower: Vec<f64>,
    /// Upper log-scale $1 - \alpha$ confidence bound.
    pub ci_upper: Vec<f64>,
    /// Number of subjects at risk $Y(t_m)$ just before $t_m$.
    pub n_at_risk: Vec<f64>,
    /// Number of recurrent events $dN^R(t_m)$ at $t_m$.
    pub n_events: Vec<f64>,
    /// Terminal event counts $dN^D(t_m)$ (`Some` for [`mcf_ghosh_lin`], `None` for [`mcf_nelson_aalen`]).
    pub n_terminal_events: Option<Vec<f64>>,
    /// Kaplan–Meier terminal-event survival $\hat{S}_D(t_m)$ (`Some` for [`mcf_ghosh_lin`]).
    pub terminal_survival: Option<Vec<f64>>,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Number of unique subjects $n$.
    pub n_subjects: usize,
}

impl McfResult {
    /// Evaluate the right-continuous step-function MCF $\hat{M}(t)$ at time `t`.
    #[must_use]
    pub fn mcf_at(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let pos = self.timeline.partition_point(|&ti| ti <= t);
        if pos == 0 { 0.0 } else { self.mcf[pos - 1] }
    }
}

/// Compute log-scale confidence interval $\hat{M}\exp(\pm z \cdot \mathrm{SE} / \hat{M})$.
#[inline]
fn mcf_log_ci(m: f64, se: f64, z: f64) -> (f64, f64) {
    if m <= 0.0 || se <= 0.0 {
        (m.max(0.0), m.max(0.0))
    } else {
        let half = z * se / m;
        (m * (-half).exp(), m * half.exp())
    }
}

/// Estimate the Nelson–Aalen Mean Cumulative Function (MCF) with exact Lawless & Nadeau (1995)
/// robust variance and log-scale confidence intervals from counting-process `(start, stop, event)`
/// episodes.
///
/// # Errors
///
/// Returns [`SoError`] on empty or mismatched slices, invalid interval bounds `start >= stop`,
/// negative times, or invalid `alpha`.
pub fn mcf_nelson_aalen(
    subject_id: &[usize],
    start: &[f64],
    stop: &[f64],
    event: &[bool],
    alpha: f64,
) -> SoResult<McfResult> {
    validate_alpha(alpha)?;
    let n_ep = subject_id.len();
    if n_ep == 0 {
        return Err(SoError::InsufficientObservations {
            context: "mcf_nelson_aalen".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if start.len() != n_ep || stop.len() != n_ep || event.len() != n_ep {
        return Err(SoError::DimensionMismatch {
            context: "mcf_nelson_aalen inputs".to_owned(),
            expected: n_ep,
            actual: if start.len() != n_ep {
                start.len()
            } else if stop.len() != n_ep {
                stop.len()
            } else {
                event.len()
            },
        });
    }
    validate_finite_slice("start", start)?;
    validate_finite_slice("stop", stop)?;
    for i in 0..n_ep {
        if start[i] < 0.0 || start[i] >= stop[i] {
            return Err(SoError::InvalidInput(format!(
                "mcf_nelson_aalen episode {i} must satisfy 0 <= start < stop, got ({}, {})",
                start[i], stop[i]
            )));
        }
    }

    // Map unique subject IDs to dense indices 0..n_subjects.
    let mut subj_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut ep_subj = Vec::with_capacity(n_ep);
    let mut event_time_bits: BTreeSet<u64> = BTreeSet::new();

    for i in 0..n_ep {
        let next_id = subj_map.len();
        let s_idx = *subj_map.entry(subject_id[i]).or_insert(next_id);
        ep_subj.push(s_idx);
        if event[i] {
            event_time_bits.insert(stop[i].to_bits());
        }
    }

    let n_subjects = subj_map.len();
    let timeline: Vec<f64> = event_time_bits.into_iter().map(f64::from_bits).collect();
    let m_len = timeline.len();

    let mut mcf = Vec::with_capacity(m_len);
    let mut variance = Vec::with_capacity(m_len);
    let mut std_error = Vec::with_capacity(m_len);
    let mut ci_lower = Vec::with_capacity(m_len);
    let mut ci_upper = Vec::with_capacity(m_len);
    let mut n_at_risk = Vec::with_capacity(m_len);
    let mut n_events = Vec::with_capacity(m_len);

    // Group episodes per subject so each time-step computes exact Y_i(t_k) and dN_i(t_k).
    let mut subj_eps: Vec<Vec<(f64, f64, bool)>> = vec![Vec::new(); n_subjects];
    for i in 0..n_ep {
        subj_eps[ep_subj[i]].push((start[i], stop[i], event[i]));
    }

    let mut psi = vec![NeumaierSum::new(); n_subjects];
    let mut m_acc = NeumaierSum::new();
    let z = norm_ppf(1.0 - 0.5 * alpha);

    let mut yi_buf = vec![0.0_f64; n_subjects];
    let mut dni_buf = vec![0.0_f64; n_subjects];

    for &t_k in &timeline {
        let mut y_tot = 0.0_f64;
        let mut dn_tot = 0.0_f64;
        for s_idx in 0..n_subjects {
            let mut at_risk = 0.0_f64;
            let mut d_ev = 0.0_f64;
            for &(s0, s1, ev) in &subj_eps[s_idx] {
                if s0 < t_k && t_k <= s1 {
                    at_risk = 1.0;
                    if ev && s1 == t_k {
                        d_ev += 1.0;
                    }
                }
            }
            yi_buf[s_idx] = at_risk;
            dni_buf[s_idx] = d_ev;
            y_tot += at_risk;
            dn_tot += d_ev;
        }

        let dm = if y_tot > 0.0 { dn_tot / y_tot } else { 0.0 };
        m_acc.add(dm);
        let cur_m = m_acc.sum();

        let mut var_acc = NeumaierSum::new();
        if y_tot > 0.0 {
            let inv_y = 1.0 / y_tot;
            for s_idx in 0..n_subjects {
                if yi_buf[s_idx] > 0.0 {
                    psi[s_idx].add((dni_buf[s_idx] - dm) * inv_y);
                }
                let p_i = psi[s_idx].sum();
                var_acc.add(p_i * p_i);
            }
        } else {
            for p in psi.iter().take(n_subjects) {
                let p_i = p.sum();
                var_acc.add(p_i * p_i);
            }
        }

        let var = var_acc.sum().max(0.0);
        let se = var.sqrt();
        let (lo, hi) = mcf_log_ci(cur_m, se, z);

        mcf.push(cur_m);
        variance.push(var);
        std_error.push(se);
        ci_lower.push(lo);
        ci_upper.push(hi);
        n_at_risk.push(y_tot);
        n_events.push(dn_tot);
    }

    Ok(McfResult {
        timeline,
        mcf,
        variance,
        std_error,
        ci_lower,
        ci_upper,
        n_at_risk,
        n_events,
        n_terminal_events: None,
        terminal_survival: None,
        alpha,
        n_subjects,
    })
}

/// Estimate the Ghosh & Lin (2000) Mean Cumulative Function (MCF) in the presence of a
/// competing terminal event (e.g. death) with exact $O(n M)$ Theorem 1 influence-function
/// variance (and finite-sample Duhamel Kaplan–Meier denominator matching exact Greenwood
/// variance when $dN^R \equiv dN^D$).
///
/// For subject $i \in 0..n$:
/// - `followup[i]` is $X_i = \min(D_i, C_i) > 0$,
/// - `terminal_event[i]` is $\delta_i^D \in \{\mathrm{false}, \mathrm{true}\}$,
/// - `recurrent_times[i]` contains that subject's recurrent event times in `(0, X_i]`.
///
/// # Errors
///
/// Returns [`SoError`] on empty or mismatched slices, non-positive or non-finite follow-up
/// times, recurrent times outside `(0, followup[i]]`, or invalid `alpha`.
pub fn mcf_ghosh_lin(
    followup: &[f64],
    terminal_event: &[bool],
    recurrent_times: &[Vec<f64>],
    alpha: f64,
) -> SoResult<McfResult> {
    validate_alpha(alpha)?;
    let n = followup.len();
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: "mcf_ghosh_lin".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if terminal_event.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "terminal_event".to_owned(),
            expected: n,
            actual: terminal_event.len(),
        });
    }
    if recurrent_times.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "recurrent_times".to_owned(),
            expected: n,
            actual: recurrent_times.len(),
        });
    }
    validate_finite_slice("followup", followup)?;

    let mut pooled_bits: BTreeSet<u64> = BTreeSet::new();
    let mut rec_counts: Vec<BTreeMap<u64, f64>> = Vec::with_capacity(n);

    for i in 0..n {
        let xi = followup[i];
        if xi <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "followup[{i}] must be strictly positive, got {xi}"
            )));
        }
        if terminal_event[i] {
            pooled_bits.insert(xi.to_bits());
        }
        let mut map_i: BTreeMap<u64, f64> = BTreeMap::new();
        for (k, &t_rec) in recurrent_times[i].iter().enumerate() {
            if !t_rec.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: format!("recurrent_times[{i}]"),
                    index: k,
                });
            }
            if t_rec <= 0.0 || t_rec > xi {
                return Err(SoError::InvalidInput(format!(
                    "recurrent_times[{i}][{k}]={t_rec} must lie in (0, followup[{i}]={xi}]"
                )));
            }
            let bits = t_rec.to_bits();
            *map_i.entry(bits).or_insert(0.0) += 1.0;
            pooled_bits.insert(bits);
        }
        rec_counts.push(map_i);
    }

    let timeline: Vec<f64> = pooled_bits.into_iter().map(f64::from_bits).collect();
    let m_len = timeline.len();

    let mut mcf = Vec::with_capacity(m_len);
    let mut variance = Vec::with_capacity(m_len);
    let mut std_error = Vec::with_capacity(m_len);
    let mut ci_lower = Vec::with_capacity(m_len);
    let mut ci_upper = Vec::with_capacity(m_len);
    let mut n_at_risk = Vec::with_capacity(m_len);
    let mut n_events = Vec::with_capacity(m_len);
    let mut n_terminal = Vec::with_capacity(m_len);
    let mut term_surv = Vec::with_capacity(m_len);

    // Three running per-subject influence accumulators for exact O(n M) Ghosh–Lin variance.
    let mut psi1 = vec![NeumaierSum::new(); n];
    let mut a_acc = vec![NeumaierSum::new(); n];
    let mut b_acc = vec![NeumaierSum::new(); n];

    let mut s_d_prev = 1.0_f64;
    let mut m_gl = 0.0_f64;
    let z = norm_ppf(1.0 - 0.5 * alpha);

    for &u_k in &timeline {
        let u_bits = u_k.to_bits();
        let mut y_k = 0.0_f64;
        let mut dn_r = 0.0_f64;
        let mut dn_d = 0.0_f64;

        for i in 0..n {
            if followup[i] >= u_k {
                y_k += 1.0;
                if let Some(&cnt) = rec_counts[i].get(&u_bits) {
                    dn_r += cnt;
                }
                if terminal_event[i] && followup[i] == u_k {
                    dn_d += 1.0;
                }
            }
        }

        let dr_hat = if y_k > 0.0 { dn_r / y_k } else { 0.0 };
        let dlam_d = if y_k > 0.0 { dn_d / y_k } else { 0.0 };
        m_gl += s_d_prev * dr_hat;

        let y_eff = if y_k > dn_d { y_k - dn_d } else { y_k };
        let inv_y = if y_k > 0.0 { 1.0 / y_k } else { 0.0 };
        let inv_yeff = if y_eff > 0.0 { 1.0 / y_eff } else { 0.0 };

        let mut var_sum = NeumaierSum::new();
        for i in 0..n {
            if followup[i] >= u_k && y_k > 0.0 {
                let dnr_i = rec_counts[i].get(&u_bits).copied().unwrap_or(0.0);
                let dnd_i = if terminal_event[i] && followup[i] == u_k {
                    1.0
                } else {
                    0.0
                };
                let dm_r = dnr_i - dr_hat;
                let dm_d = dnd_i - dlam_d;

                psi1[i].add((s_d_prev * inv_y) * dm_r);
                a_acc[i].add(dm_d * inv_yeff);
                b_acc[i].add((m_gl * inv_yeff) * dm_d);
            }
            let psi_tilde = psi1[i].sum() - (m_gl * a_acc[i].sum() - b_acc[i].sum());
            var_sum.add(psi_tilde * psi_tilde);
        }

        let s_d_cur = if y_k > 0.0 {
            s_d_prev * (1.0 - dlam_d)
        } else {
            s_d_prev
        };
        s_d_prev = s_d_cur;

        let var = var_sum.sum().max(0.0);
        let se = var.sqrt();
        let (lo, hi) = mcf_log_ci(m_gl, se, z);

        mcf.push(m_gl);
        variance.push(var);
        std_error.push(se);
        ci_lower.push(lo);
        ci_upper.push(hi);
        n_at_risk.push(y_k);
        n_events.push(dn_r);
        n_terminal.push(dn_d);
        term_surv.push(s_d_cur);
    }

    Ok(McfResult {
        timeline,
        mcf,
        variance,
        std_error,
        ci_lower,
        ci_upper,
        n_at_risk,
        n_events,
        n_terminal_events: Some(n_terminal),
        terminal_survival: Some(term_surv),
        alpha,
        n_subjects: n,
    })
}
