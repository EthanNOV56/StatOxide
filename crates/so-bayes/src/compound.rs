//! Exact discrete Gibbs, cancellation-free Liu (1996) Metropolized Gibbs, and
//! compound Metropolis-within-Gibbs (NUTS + discrete Gibbs) samplers for hybrid
//! continuous–discrete Bayesian models.
//!
//! Features:
//! - Finite discrete support domains ([`DiscreteDomain::Binary`],
//!   [`DiscreteDomain::FiniteCategorical`], [`DiscreteDomain::BoundedInt`]).
//! - Cancellation-free log-complement Liu (1996) Metropolized Gibbs transition
//!   ($P_{\text{MG}} \succeq_{\text{Peskun}} P_{\text{SG}}$) eliminating `1 - p`
//!   catastrophic cancellation across extreme log-conditionals.
//! - Standalone multi-chain discrete Gibbs sampling ([`sample_discrete_gibbs`]) with
//!   `Systematic`, `RandomPermutation`, and `RandomCoordinate` scan orders.
//! - Exact compound NUTS + discrete Gibbs sampler ([`sample_compound_nuts_gibbs`])
//!   reusing `so-bayes`'s zero-allocation iterative dynamic multinomial NUTS transition
//!   directly, with mandatory continuous `(lp, grad_x)` cache refresh on discrete switches,
//!   coupled 3-stage windowed warmup adaptation, and [`CompoundInferenceData`] exposing
//!   both standard continuous [`InferenceData`] and categorical diagnostics.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfigBuilder, SoError, SoResult, SoRng, validate_finite_slice, validate_positive};
use so_infer::PosteriorEstimate;
use so_special::logsumexp;

use crate::diagnostics::{ess_bulk, r_hat};
use crate::mcmc::{
    DualAveraging, EuclideanMetric, FisherWindowBuffer, InferenceData, MassMatrixKind,
    NutsWorkspace, SampleStats, WelfordCov, find_reasonable_epsilon, find_reasonable_epsilon_from,
    initialize_chain_point, median_diag_scale_ratio, metric_max_rank, nuts_transition,
    stan_slow_windows,
};
use crate::model::LogDensityEval;

/// Maximum cardinality supported by exact finite discrete enumeration.
const MAX_DISCRETE_CARDINALITY: usize = 10_000;

// =============================================================================
// Discrete Support Domains, Scan Order & Transition Kernel Kinds
// =============================================================================

/// Supported finite discrete coordinate domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiscreteDomain {
    /// Binary indicator variable $\{0, 1\}$ ($K = 2$).
    Binary,
    /// Finite categorical variable $\{0, 1, \dots, k - 1\}$ ($2 \le k \le 10\_000$).
    FiniteCategorical {
        /// Number of discrete categories $k$.
        k: usize,
    },
    /// Contiguous bounded integer variable $\{\text{low}, \dots, \text{high}\}$
    /// with $\text{low} < \text{high}$ and $\text{high} - \text{low} + 1 \le 10\_000$.
    BoundedInt {
        /// Inclusive lower integer bound.
        low: i64,
        /// Inclusive upper integer bound.
        high: i64,
    },
}

impl DiscreteDomain {
    /// Validate that the domain has cardinality $2 \le K \le 10\_000$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if bounds are reversed, degenerate ($K < 2$), or
    /// exceed `10_000`.
    pub fn validate(&self) -> SoResult<()> {
        match *self {
            Self::Binary => Ok(()),
            Self::FiniteCategorical { k } => {
                if !(2..=MAX_DISCRETE_CARDINALITY).contains(&k) {
                    return Err(SoError::InvalidInput(format!(
                        "DiscreteDomain::FiniteCategorical requires 2 <= k <= {MAX_DISCRETE_CARDINALITY}, got {k}"
                    )));
                }
                Ok(())
            }
            Self::BoundedInt { low, high } => {
                if low >= high {
                    return Err(SoError::InvalidInput(format!(
                        "DiscreteDomain::BoundedInt requires low < high, got [{low}, {high}]"
                    )));
                }
                let span = high.checked_sub(low).and_then(|d| d.checked_add(1));
                let Some(card) = span.and_then(|v| usize::try_from(v).ok()) else {
                    return Err(SoError::InvalidInput(format!(
                        "DiscreteDomain::BoundedInt span [{low}, {high}] overflows supported cardinality"
                    )));
                };
                if card > MAX_DISCRETE_CARDINALITY {
                    return Err(SoError::InvalidInput(format!(
                        "DiscreteDomain::BoundedInt cardinality {card} exceeds maximum {MAX_DISCRETE_CARDINALITY}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Number of discrete states $K$ in this domain.
    #[must_use]
    pub fn cardinality(&self) -> usize {
        match *self {
            Self::Binary => 2,
            Self::FiniteCategorical { k } => k,
            Self::BoundedInt { low, high } => {
                usize::try_from(high.saturating_sub(low).saturating_add(1)).unwrap_or(0)
            }
        }
    }

    /// Map zero-based index `idx in 0..cardinality()` to its integer value.
    #[inline]
    #[must_use]
    pub fn value_at(&self, idx: usize) -> i64 {
        match *self {
            Self::Binary | Self::FiniteCategorical { .. } => idx as i64,
            Self::BoundedInt { low, .. } => low + (idx as i64),
        }
    }

    /// Map an integer value to its zero-based index if contained in this domain.
    #[inline]
    #[must_use]
    pub fn index_of(&self, val: i64) -> Option<usize> {
        match *self {
            Self::Binary => match val {
                0 => Some(0),
                1 => Some(1),
                _ => None,
            },
            Self::FiniteCategorical { k } => {
                if val >= 0 {
                    let idx = usize::try_from(val).ok()?;
                    (idx < k).then_some(idx)
                } else {
                    None
                }
            }
            Self::BoundedInt { low, high } => {
                if val >= low && val <= high {
                    usize::try_from(val - low).ok()
                } else {
                    None
                }
            }
        }
    }

    /// Enumerate all valid integer values in ascending order.
    #[must_use]
    pub fn all_values(&self) -> Vec<i64> {
        let k = self.cardinality();
        (0..k).map(|i| self.value_at(i)).collect()
    }
}

/// Coordinate visit order during a discrete Gibbs sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiscreteScanOrder {
    /// Deterministic sequential scan $0, 1, \dots, d_z - 1$.
    Systematic,
    /// Uniformly shuffled permutation of $\{0, \dots, d_z - 1\}$ on every sweep.
    RandomPermutation,
    /// Sample $d_z$ coordinates uniformly at random with replacement per sweep.
    RandomCoordinate,
}

/// Single-coordinate discrete transition kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiscreteKernelKind {
    /// Exact full-conditional categorical Gibbs draw.
    StandardGibbs,
    /// Cancellation-free Liu (1996) Metropolized Gibbs kernel (Peskun-dominating
    /// [`Self::StandardGibbs`] with strictly higher or equal switch rate).
    MetropolizedGibbs,
}

// =============================================================================
// Exact Cancellation-Free Discrete Transition Kernels
// =============================================================================

/// Compute $\operatorname{logsumexp}_{m \ne \text{excl}}(\ell_m)$ without ever forming $1 - p$.
#[inline]
fn logsumexp_excluding(log_probs: &[f64], excl: usize) -> f64 {
    let mut max_v = f64::NEG_INFINITY;
    for (m, &lp) in log_probs.iter().enumerate() {
        if m != excl && lp > max_v {
            max_v = lp;
        }
    }
    if !max_v.is_finite() {
        return f64::NEG_INFINITY;
    }
    let mut sum_exp = 0.0_f64;
    for (m, &lp) in log_probs.iter().enumerate() {
        if m != excl && lp.is_finite() {
            sum_exp += (lp - max_v).exp();
        }
    }
    if sum_exp <= 0.0 {
        f64::NEG_INFINITY
    } else {
        max_v + sum_exp.ln()
    }
}

/// Sample one coordinate index given unnormalized log-conditionals `log_probs` (length $K \ge 2$)
/// and current index `c0`, returning `(next_idx, switched)`.
fn sample_discrete_step(
    log_probs: &[f64],
    c0: usize,
    kernel: DiscreteKernelKind,
    rng: &mut SoRng,
) -> SoResult<(usize, bool)> {
    let k = log_probs.len();
    if k < 2 {
        return Err(SoError::InvalidInput(
            "discrete coordinate must have at least 2 states".to_owned(),
        ));
    }
    if log_probs.iter().any(|v| v.is_nan() || *v == f64::INFINITY) {
        return Err(SoError::NumericalInstability(
            "discrete log-conditional produced NaN or +inf".to_owned(),
        ));
    }

    match kernel {
        DiscreteKernelKind::StandardGibbs => {
            let z_all = logsumexp(log_probs);
            if !z_all.is_finite() {
                return Err(SoError::NumericalInstability(
                    "all discrete states have -inf log-conditional probability".to_owned(),
                ));
            }
            let u = rng.next_f64();
            let mut cdf = 0.0_f64;
            let mut last_valid = c0;
            let mut chosen = None;
            for (m, &lp) in log_probs.iter().enumerate() {
                if lp.is_finite() {
                    last_valid = m;
                    cdf += (lp - z_all).exp();
                    if u <= cdf {
                        chosen = Some(m);
                        break;
                    }
                }
            }
            let chosen = chosen.unwrap_or(last_valid);
            Ok((chosen, chosen != c0))
        }
        DiscreteKernelKind::MetropolizedGibbs => {
            let z_minus_c0 = logsumexp_excluding(log_probs, c0);
            if !z_minus_c0.is_finite() {
                // Only state c0 has positive probability mass; stay deterministically.
                if !log_probs[c0].is_finite() {
                    return Err(SoError::NumericalInstability(
                        "all discrete states have -inf log-conditional probability".to_owned(),
                    ));
                }
                return Ok((c0, false));
            }

            // Sample proposal c_prop != c0 with probability exp(ell[m] - z_minus_c0).
            let u = rng.next_f64();
            let mut cdf = 0.0_f64;
            let mut last_valid = c0;
            let mut c_prop = None;
            for (m, &lp) in log_probs.iter().enumerate() {
                if m == c0 {
                    continue;
                }
                if lp.is_finite() {
                    last_valid = m;
                    cdf += (lp - z_minus_c0).exp();
                    if u <= cdf {
                        c_prop = Some(m);
                        break;
                    }
                }
            }
            let c_prop = c_prop.unwrap_or(last_valid);
            if c_prop == c0 {
                return Ok((c0, false));
            }

            let z_minus_prop = logsumexp_excluding(log_probs, c_prop);
            let log_alpha = if z_minus_prop == f64::NEG_INFINITY {
                0.0
            } else {
                (z_minus_c0 - z_minus_prop).min(0.0)
            };

            if log_alpha >= 0.0 || rng.next_f64().ln() < log_alpha {
                Ok((c_prop, true))
            } else {
                Ok((c0, false))
            }
        }
    }
}

/// Execute `n_sweeps` discrete coordinate sweeps over `state`, returning `(any_switched, n_switches)`.
#[allow(
    clippy::too_many_arguments,
    reason = "zero-allocation discrete Gibbs sweep reuses order and log-probability buffers across iterations"
)]
fn run_discrete_sweeps<F>(
    domains: &[DiscreteDomain],
    state: &mut [i64],
    n_sweeps: usize,
    kernel: DiscreteKernelKind,
    scan_order: DiscreteScanOrder,
    order_buf: &mut [usize],
    log_probs_buf: &mut Vec<f64>,
    rng: &mut SoRng,
    mut eval_logp_cond: F,
) -> SoResult<(bool, usize)>
where
    F: FnMut(usize, i64, &[i64]) -> SoResult<f64>,
{
    let d_z = domains.len();
    let mut any_switched = false;
    let mut n_switches = 0usize;

    for _ in 0..n_sweeps {
        match scan_order {
            DiscreteScanOrder::Systematic => {
                for (i, slot) in order_buf.iter_mut().enumerate().take(d_z) {
                    *slot = i;
                }
            }
            DiscreteScanOrder::RandomPermutation => {
                for (i, slot) in order_buf.iter_mut().enumerate().take(d_z) {
                    *slot = i;
                }
                rng.shuffle(&mut order_buf[..d_z]);
            }
            DiscreteScanOrder::RandomCoordinate => {
                for slot in order_buf.iter_mut().take(d_z) {
                    let u = (rng.next_f64() * (d_z as f64)).floor() as usize;
                    *slot = u.min(d_z - 1);
                }
            }
        }

        for &j in &order_buf[..d_z] {
            let dom = domains[j];
            let k = dom.cardinality();
            let cur_val = state[j];
            let c0 = dom.index_of(cur_val).ok_or_else(|| {
                SoError::InvalidInput(format!(
                    "discrete coordinate {j} value {cur_val} lies outside domain {dom:?}"
                ))
            })?;
            log_probs_buf.clear();
            log_probs_buf.reserve(k);
            for m in 0..k {
                let cand = dom.value_at(m);
                let lp = eval_logp_cond(j, cand, state)?;
                log_probs_buf.push(lp);
            }
            let (next_idx, switched) = sample_discrete_step(log_probs_buf, c0, kernel, rng)?;
            if switched {
                state[j] = dom.value_at(next_idx);
                any_switched = true;
                n_switches += 1;
            }
        }
    }

    Ok((any_switched, n_switches))
}

// =============================================================================
// Discrete Diagnostics (Skipping Zero-Variance Constant Categories)
// =============================================================================

/// Posterior summaries and convergence diagnostics for a single discrete parameter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscreteParamDiagnostics {
    /// Parameter name.
    pub name: String,
    /// Ordered discrete support values $\{v_0, \dots, v_{K-1}\}$.
    pub values: Vec<i64>,
    /// Pooled posterior marginal probabilities $\hat{p}(v_m)$ across all chains.
    pub marginal_probs: Vec<f64>,
    /// Per-chain posterior marginal probabilities (`[chain][category]`).
    pub chain_marginal_probs: Vec<Vec<f64>>,
    /// Posterior mode $\arg\max_{v_m} \hat{p}(v_m)$.
    pub mode: i64,
    /// Shannon posterior entropy $-\sum_m \hat{p}_m \ln \hat{p}_m$ (in nats).
    pub posterior_entropy: f64,
    /// Pooled lag-1 state switch rate $\Pr(z^{(t)} \ne z^{(t-1)})$.
    pub switch_rate: f64,
    /// Per-chain lag-1 state switch rates.
    pub chain_switch_rates: Vec<f64>,
    /// Maximum split rank-normalized $\hat{R}$ across non-degenerate binary category indicators,
    /// or `None` when fewer than 4 draws exist or all categories have zero variance.
    pub max_indicator_r_hat: Option<f64>,
    /// Minimum bulk-ESS across non-degenerate binary category indicators,
    /// or `None` when fewer than 4 draws exist or all categories have zero variance.
    pub min_indicator_ess: Option<f64>,
}

fn compute_discrete_diagnostics(
    param_names: &[String],
    domains: &[DiscreteDomain],
    draws: &[Vec<Vec<i64>>],
) -> SoResult<Vec<DiscreteParamDiagnostics>> {
    let n_chains = draws.len();
    let n_draws = draws.first().map_or(0, Vec::len);
    let total = (n_chains * n_draws) as f64;
    let d_z = domains.len();
    let mut out = Vec::with_capacity(d_z);

    for j in 0..d_z {
        let dom = domains[j];
        let values = dom.all_values();
        let k = values.len();
        let mut pooled_counts = vec![0usize; k];
        let mut chain_marginal_probs = Vec::with_capacity(n_chains);
        let mut chain_switch_rates = Vec::with_capacity(n_chains);
        let mut total_switches = 0usize;
        let mut total_transitions = 0usize;

        for ch in draws {
            let mut c_counts = vec![0usize; k];
            let mut c_switches = 0usize;
            for (d, row) in ch.iter().enumerate() {
                if let Some(cat_idx) = dom.index_of(row[j]) {
                    c_counts[cat_idx] += 1;
                    pooled_counts[cat_idx] += 1;
                }
                if d > 0 && row[j] != ch[d - 1][j] {
                    c_switches += 1;
                }
            }
            let c_probs: Vec<f64> = c_counts
                .iter()
                .map(|&cnt| (cnt as f64) / (n_draws.max(1) as f64))
                .collect();
            chain_marginal_probs.push(c_probs);
            let trans = n_draws.saturating_sub(1);
            let c_sr = if trans > 0 {
                (c_switches as f64) / (trans as f64)
            } else {
                0.0
            };
            chain_switch_rates.push(c_sr);
            total_switches += c_switches;
            total_transitions += trans;
        }

        let marginal_probs: Vec<f64> = pooled_counts
            .iter()
            .map(|&cnt| (cnt as f64) / total.max(1.0))
            .collect();

        let mut mode_idx = 0usize;
        let mut mode_p = -1.0_f64;
        let mut entropy = 0.0_f64;
        for (m, &p) in marginal_probs.iter().enumerate() {
            if p > mode_p {
                mode_p = p;
                mode_idx = m;
            }
            if p > 0.0 {
                entropy -= p * p.ln();
            }
        }
        let mode = values[mode_idx];
        let switch_rate = if total_transitions > 0 {
            (total_switches as f64) / (total_transitions as f64)
        } else {
            0.0
        };

        // Compute binary category-indicator R-hat and ESS ONLY on non-degenerate categories
        // (skipping 0%-mass and 100%-mass constant indicator chains!).
        let mut max_rhat: Option<f64> = None;
        let mut min_ess: Option<f64> = None;
        if n_draws >= 4 {
            let total_usize = n_chains * n_draws;
            for (cat_idx, &val) in values.iter().enumerate() {
                let cnt = pooled_counts[cat_idx];
                if cnt == 0 || cnt == total_usize {
                    continue;
                }
                let ind_chains: Vec<Vec<f64>> = draws
                    .iter()
                    .map(|ch| {
                        ch.iter()
                            .map(|row| if row[j] == val { 1.0 } else { 0.0 })
                            .collect()
                    })
                    .collect();
                if let Ok(rh) = r_hat(&ind_chains)
                    && rh.is_finite()
                {
                    max_rhat = Some(max_rhat.map_or(rh, |prev| prev.max(rh)));
                }
                if let Ok(es) = ess_bulk(&ind_chains)
                    && es.is_finite()
                {
                    min_ess = Some(min_ess.map_or(es, |prev| prev.min(es)));
                }
            }
        }

        out.push(DiscreteParamDiagnostics {
            name: param_names[j].clone(),
            values,
            marginal_probs,
            chain_marginal_probs,
            mode,
            posterior_entropy: entropy,
            switch_rate,
            chain_switch_rates,
            max_indicator_r_hat: max_rhat,
            min_indicator_ess: min_ess,
        });
    }

    Ok(out)
}

// =============================================================================
// 1. Standalone Discrete Gibbs Sampler
// =============================================================================

/// Purely discrete Bayesian target for [`sample_discrete_gibbs`].
pub trait DiscreteGibbsTarget: Sync {
    /// Finite support domain for each discrete coordinate $j \in 0..d_z$.
    fn domains(&self) -> &[DiscreteDomain];

    /// Human-readable names of the discrete parameters.
    fn param_names(&self) -> Vec<String> {
        (0..self.domains().len())
            .map(|j| format!("z[{j}]"))
            .collect()
    }

    /// Evaluate the unnormalized log full-conditional
    /// $\ln \tilde{\pi}(z_{\text{coord}} = \text{candidate\_val} \mid z_{-\text{coord}})$.
    ///
    /// May return `f64::NEG_INFINITY` for zero-probability states.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on invalid inputs or numerical failures.
    fn logp_conditional(&self, coord: usize, candidate_val: i64, state: &[i64]) -> SoResult<f64>;
}

/// Configuration for standalone discrete Gibbs sampling ([`sample_discrete_gibbs`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscreteGibbsConfig {
    /// Number of independent parallel chains (default `4`).
    pub n_chains: usize,
    /// Number of warmup iterations discarded per chain (default `200`).
    pub n_warmup: usize,
    /// Number of retained post-warmup draws per chain (default `500`).
    pub n_draws: usize,
    /// Number of full discrete sweeps per MCMC iteration (default `1`).
    pub n_sweeps_per_draw: usize,
    /// Coordinate transition kernel (default [`DiscreteKernelKind::MetropolizedGibbs`]).
    pub kernel: DiscreteKernelKind,
    /// Coordinate scan order (default [`DiscreteScanOrder::Systematic`]).
    pub scan_order: DiscreteScanOrder,
    /// Optional deterministic initial discrete state shared across chains.
    pub init: Option<Vec<i64>>,
    /// Explicit deterministic PRNG seed (default `42`).
    pub seed: u64,
}

impl Default for DiscreteGibbsConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 200,
            n_draws: 500,
            n_sweeps_per_draw: 1,
            kernel: DiscreteKernelKind::MetropolizedGibbs,
            scan_order: DiscreteScanOrder::Systematic,
            init: None,
            seed: 42,
        }
    }
}

impl DiscreteGibbsConfig {
    /// Create a fluent [`DiscreteGibbsConfigBuilder`] starting from [`DiscreteGibbsConfig::default`].
    #[must_use]
    pub fn builder() -> DiscreteGibbsConfigBuilder {
        DiscreteGibbsConfigBuilder {
            config: Self::default(),
        }
    }

    /// Validate discrete Gibbs configuration against `domains`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::DimensionMismatch`] on invalid settings.
    pub fn validate(&self, domains: &[DiscreteDomain]) -> SoResult<()> {
        if domains.is_empty() {
            return Err(SoError::InvalidInput(
                "DiscreteGibbsTarget requires at least 1 discrete coordinate".to_owned(),
            ));
        }
        for d in domains {
            d.validate()?;
        }
        if self.n_chains == 0 || self.n_draws == 0 || self.n_sweeps_per_draw == 0 {
            return Err(SoError::InvalidInput(
                "DiscreteGibbsConfig requires n_chains >= 1, n_draws >= 1, n_sweeps_per_draw >= 1"
                    .to_owned(),
            ));
        }
        if let Some(ref z0) = self.init {
            if z0.len() != domains.len() {
                return Err(SoError::DimensionMismatch {
                    context: "DiscreteGibbsConfig::init".to_owned(),
                    expected: domains.len(),
                    actual: z0.len(),
                });
            }
            for (j, (&v, dom)) in z0.iter().zip(domains.iter()).enumerate() {
                if dom.index_of(v).is_none() {
                    return Err(SoError::InvalidInput(format!(
                        "DiscreteGibbsConfig::init[{j}] = {v} lies outside domain {dom:?}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Fluent builder for [`DiscreteGibbsConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone)]
pub struct DiscreteGibbsConfigBuilder {
    config: DiscreteGibbsConfig,
}

impl DiscreteGibbsConfigBuilder {
    /// Set number of parallel chains.
    #[must_use]
    pub const fn with_n_chains(mut self, n_chains: usize) -> Self {
        self.config.n_chains = n_chains;
        self
    }

    /// Set warmup iterations per chain.
    #[must_use]
    pub const fn with_n_warmup(mut self, n_warmup: usize) -> Self {
        self.config.n_warmup = n_warmup;
        self
    }

    /// Set retained draws per chain.
    #[must_use]
    pub const fn with_n_draws(mut self, n_draws: usize) -> Self {
        self.config.n_draws = n_draws;
        self
    }

    /// Set sweeps per draw.
    #[must_use]
    pub const fn with_n_sweeps_per_draw(mut self, sweeps: usize) -> Self {
        self.config.n_sweeps_per_draw = sweeps;
        self
    }

    /// Set discrete kernel kind (`StandardGibbs` or `MetropolizedGibbs`).
    #[must_use]
    pub const fn with_kernel(mut self, kernel: DiscreteKernelKind) -> Self {
        self.config.kernel = kernel;
        self
    }

    /// Set coordinate scan order.
    #[must_use]
    pub const fn with_scan_order(mut self, scan_order: DiscreteScanOrder) -> Self {
        self.config.scan_order = scan_order;
        self
    }

    /// Set explicit initial discrete state.
    #[must_use]
    pub fn with_init(mut self, init: Vec<i64>) -> Self {
        self.config.init = Some(init);
        self
    }

    /// Set deterministic PRNG seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for DiscreteGibbsConfigBuilder {
    type Config = DiscreteGibbsConfig;

    fn build(self) -> SoResult<Self::Config> {
        if self.config.n_chains == 0
            || self.config.n_draws == 0
            || self.config.n_sweeps_per_draw == 0
        {
            return Err(SoError::InvalidInput(
                "DiscreteGibbsConfig requires n_chains >= 1, n_draws >= 1, n_sweeps_per_draw >= 1"
                    .to_owned(),
            ));
        }
        Ok(self.config)
    }
}

/// Output of standalone discrete Gibbs sampling ([`sample_discrete_gibbs`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscreteGibbsResult {
    /// Discrete parameter names.
    pub param_names: Vec<String>,
    /// Support domains for each discrete parameter.
    pub domains: Vec<DiscreteDomain>,
    /// Number of parallel chains.
    pub n_chains: usize,
    /// Number of retained post-warmup draws per chain.
    pub n_draws: usize,
    /// Number of warmup iterations discarded per chain.
    pub n_warmup: usize,
    /// Discrete draws indexed as `[chain][draw][param]`.
    pub draws: Vec<Vec<Vec<i64>>>,
    /// Per-parameter posterior probabilities, modes, entropies, switch rates, and indicator diagnostics.
    pub diagnostics: Vec<DiscreteParamDiagnostics>,
    /// Total coordinate switches accepted per chain during post-warmup sampling.
    pub switch_counts: Vec<usize>,
}

fn initialize_discrete_state(
    domains: &[DiscreteDomain],
    init: Option<&[i64]>,
    rng: &mut SoRng,
) -> Vec<i64> {
    if let Some(z0) = init {
        return z0.to_vec();
    }
    domains
        .iter()
        .map(|dom| {
            let k = dom.cardinality();
            let idx = ((rng.next_f64() * (k as f64)).floor() as usize).min(k - 1);
            dom.value_at(idx)
        })
        .collect()
}

/// Sample from a purely discrete [`DiscreteGibbsTarget`] using multi-chain Rayon-parallel
/// exact Gibbs or Liu (1996) Metropolized Gibbs transitions.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
/// [`SoError::NumericalInstability`] on invalid target/config or degenerate conditionals.
pub fn sample_discrete_gibbs<T: DiscreteGibbsTarget + ?Sized>(
    target: &T,
    config: &DiscreteGibbsConfig,
) -> SoResult<DiscreteGibbsResult> {
    let domains = target.domains();
    config.validate(domains)?;
    let param_names = target.param_names();
    if param_names.len() != domains.len() {
        return Err(SoError::DimensionMismatch {
            context: "DiscreteGibbsTarget::param_names".to_owned(),
            expected: domains.len(),
            actual: param_names.len(),
        });
    }

    let d_z = domains.len();
    let streams = SoRng::seed(config.seed).split_streams(config.n_chains);
    let chains_res: SoResult<Vec<(Vec<Vec<i64>>, usize)>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let mut state = initialize_discrete_state(domains, config.init.as_deref(), &mut rng);
            let mut order_buf = vec![0usize; d_z];
            let mut log_probs_buf = Vec::new();

            for _ in 0..config.n_warmup {
                let _ = run_discrete_sweeps(
                    domains,
                    &mut state,
                    config.n_sweeps_per_draw,
                    config.kernel,
                    config.scan_order,
                    &mut order_buf,
                    &mut log_probs_buf,
                    &mut rng,
                    |j, cand, s| target.logp_conditional(j, cand, s),
                )?;
            }

            let mut chain_draws = Vec::with_capacity(config.n_draws);
            let mut switches_total = 0usize;
            for _ in 0..config.n_draws {
                let (_, sw) = run_discrete_sweeps(
                    domains,
                    &mut state,
                    config.n_sweeps_per_draw,
                    config.kernel,
                    config.scan_order,
                    &mut order_buf,
                    &mut log_probs_buf,
                    &mut rng,
                    |j, cand, s| target.logp_conditional(j, cand, s),
                )?;
                switches_total += sw;
                chain_draws.push(state.clone());
            }

            Ok((chain_draws, switches_total))
        })
        .collect();
    let chains = chains_res?;

    let mut draws = Vec::with_capacity(config.n_chains);
    let mut switch_counts = Vec::with_capacity(config.n_chains);
    for (ch_draws, sw) in chains {
        draws.push(ch_draws);
        switch_counts.push(sw);
    }

    let diagnostics = compute_discrete_diagnostics(&param_names, domains, &draws)?;
    Ok(DiscreteGibbsResult {
        param_names,
        domains: domains.to_vec(),
        n_chains: config.n_chains,
        n_draws: config.n_draws,
        n_warmup: config.n_warmup,
        draws,
        diagnostics,
        switch_counts,
    })
}

// =============================================================================
// 2. Compound Continuous-NUTS + Discrete-Gibbs Sampler
// =============================================================================

/// Hybrid continuous–discrete Bayesian target $\pi(x, z)$ for [`sample_compound_nuts_gibbs`].
pub trait CompoundTarget: Sync {
    /// Unconstrained continuous coordinate dimension $d_x \ge 1$.
    fn continuous_dim(&self) -> usize;

    /// Constrained continuous output parameter names.
    fn continuous_param_names(&self) -> Vec<String> {
        (0..self.continuous_dim())
            .map(|i| format!("x[{i}]"))
            .collect()
    }

    /// Number of constrained continuous output coordinates (default `continuous_param_names().len()`).
    fn continuous_output_dim(&self) -> usize {
        self.continuous_param_names().len()
    }

    /// Support domains for all discrete coordinates $j \in 0..d_z$ ($d_z \ge 1$).
    fn discrete_domains(&self) -> &[DiscreteDomain];

    /// Human-readable names of the discrete parameters.
    fn discrete_param_names(&self) -> Vec<String> {
        (0..self.discrete_domains().len())
            .map(|j| format!("z[{j}]"))
            .collect()
    }

    /// Map unconstrained continuous state `x_unc` into constrained output slice `out`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or domain transform errors.
    fn constrain_continuous(&self, x_unc: &[f64], out: &mut [f64]) -> SoResult<()> {
        if x_unc.len() != self.continuous_dim() {
            return Err(SoError::DimensionMismatch {
                context: "CompoundTarget::constrain_continuous x_unc".to_owned(),
                expected: self.continuous_dim(),
                actual: x_unc.len(),
            });
        }
        if out.len() != x_unc.len() {
            return Err(SoError::DimensionMismatch {
                context: "CompoundTarget::constrain_continuous out".to_owned(),
                expected: x_unc.len(),
                actual: out.len(),
            });
        }
        out.copy_from_slice(x_unc);
        Ok(())
    }

    /// Evaluate $\ln \pi(x_{\text{unc}}, z)$ and write $\nabla_{x_{\text{unc}}} \ln \pi(x_{\text{unc}}, z)$
    /// into `grad_x` holding discrete state `z` fixed.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on invalid inputs or non-finite derivatives.
    fn logp_and_grad_continuous(
        &self,
        x_unc: &[f64],
        z: &[i64],
        grad_x: &mut [f64],
    ) -> SoResult<f64>;

    /// Evaluate the unnormalized log full-conditional
    /// $\ln \tilde{\pi}(z_j = \text{val} \mid x_{\text{unc}}, z_{-j})$.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on invalid inputs or numerical failures.
    fn logp_discrete_conditional(
        &self,
        j: usize,
        val: i64,
        x_unc: &[f64],
        z: &[i64],
    ) -> SoResult<f64>;

    /// Optional pointwise observation log-likelihood `[chain][draw][obs]` receiving BOTH
    /// unconstrained continuous draws and discrete draws for PSIS-LOO / WAIC.
    ///
    /// # Errors
    ///
    /// Returns evaluation errors if pointwise likelihood computation fails.
    fn pointwise_log_lik(
        &self,
        _x_unc_draws: &[Vec<Vec<f64>>],
        _z_draws: &[Vec<Vec<i64>>],
    ) -> SoResult<Option<Vec<Vec<Vec<f64>>>>> {
        Ok(None)
    }
}

/// Zero-allocation stack adapter borrowing `(target, z)` as a [`LogDensityEval`] for
/// conditioned continuous NUTS transitions.
struct ConditionedContinuousEval<'a, T: CompoundTarget + ?Sized> {
    target: &'a T,
    z: &'a [i64],
    grad_scratch: Vec<f64>,
}

impl<'a, T: CompoundTarget + ?Sized> ConditionedContinuousEval<'a, T> {
    fn new(target: &'a T, z: &'a [i64]) -> Self {
        Self {
            target,
            z,
            grad_scratch: vec![0.0_f64; target.continuous_dim()],
        }
    }
}

impl<T: CompoundTarget + ?Sized> LogDensityEval for ConditionedContinuousEval<'_, T> {
    fn eval_logp_and_grad(&mut self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        self.target.logp_and_grad_continuous(x, self.z, grad)
    }

    fn eval_logp(&mut self, x: &[f64]) -> SoResult<f64> {
        self.target
            .logp_and_grad_continuous(x, self.z, &mut self.grad_scratch)
    }
}

/// Configuration for compound NUTS + discrete Gibbs sampling ([`sample_compound_nuts_gibbs`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompoundNutsGibbsConfig {
    /// Number of independent parallel chains (default `4`).
    pub n_chains: usize,
    /// Number of warmup iterations per chain (default `500`).
    pub n_warmup: usize,
    /// Number of post-warmup draws per chain (default `500`).
    pub n_draws: usize,
    /// Target NUTS acceptance rate $\delta \in \[0.05, 0.999\]$ (default `0.80`).
    pub target_accept: f64,
    /// Maximum NUTS binary tree depth in `1..=14` (default `10`).
    pub max_treedepth: usize,
    /// Maximum Hamiltonian energy error before flagging divergence (default `1000.0`).
    pub max_delta_h: f64,
    /// Euclidean mass-matrix structure for continuous coordinates (default [`MassMatrixKind::Diagonal`]).
    pub mass_matrix: MassMatrixKind,
    /// Optional fixed initial NUTS step size; `None` runs `find_reasonable_epsilon`.
    pub init_step_size: Option<f64>,
    /// Optional unconstrained continuous starting point.
    pub init_continuous: Option<Vec<f64>>,
    /// Optional discrete starting point.
    pub init_discrete: Option<Vec<i64>>,
    /// Half-width of continuous initialization box `[-init_radius, init_radius]` (default `1.0`).
    pub init_radius: f64,
    /// Discrete transition kernel (default [`DiscreteKernelKind::MetropolizedGibbs`]).
    pub discrete_kernel: DiscreteKernelKind,
    /// Discrete coordinate scan order (default [`DiscreteScanOrder::Systematic`]).
    pub discrete_scan_order: DiscreteScanOrder,
    /// Number of discrete coordinate sweeps per NUTS transition (default `1`).
    pub n_discrete_sweeps: usize,
    /// Automatically compute pointwise log-likelihoods if supported (default `true`).
    pub compute_log_lik: bool,
    /// Explicit deterministic PRNG seed (default `42`).
    pub seed: u64,
}

impl Default for CompoundNutsGibbsConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 500,
            n_draws: 500,
            target_accept: 0.80,
            max_treedepth: 10,
            max_delta_h: 1000.0,
            mass_matrix: MassMatrixKind::Diagonal,
            init_step_size: None,
            init_continuous: None,
            init_discrete: None,
            init_radius: 1.0,
            discrete_kernel: DiscreteKernelKind::MetropolizedGibbs,
            discrete_scan_order: DiscreteScanOrder::Systematic,
            n_discrete_sweeps: 1,
            compute_log_lik: true,
            seed: 42,
        }
    }
}

impl CompoundNutsGibbsConfig {
    /// Create a fluent [`CompoundNutsGibbsConfigBuilder`] starting from [`CompoundNutsGibbsConfig::default`].
    #[must_use]
    pub fn builder() -> CompoundNutsGibbsConfigBuilder {
        CompoundNutsGibbsConfigBuilder {
            config: Self::default(),
        }
    }

    fn validate_core(&self) -> SoResult<()> {
        if self.n_chains == 0 || self.n_draws == 0 || self.n_discrete_sweeps == 0 {
            return Err(SoError::InvalidInput(
                "CompoundNutsGibbsConfig requires n_chains >= 1, n_draws >= 1, n_discrete_sweeps >= 1"
                    .to_owned(),
            ));
        }
        if !self.target_accept.is_finite() || !(0.05..=0.999).contains(&self.target_accept) {
            return Err(SoError::InvalidInput(format!(
                "CompoundNutsGibbsConfig::target_accept must lie in [0.05, 0.999], got {}",
                self.target_accept
            )));
        }
        if self.max_treedepth == 0 || self.max_treedepth > 14 {
            return Err(SoError::InvalidInput(format!(
                "CompoundNutsGibbsConfig::max_treedepth must lie in 1..=14, got {}",
                self.max_treedepth
            )));
        }
        validate_positive("CompoundNutsGibbsConfig::max_delta_h", self.max_delta_h)?;
        if let Some(eps) = self.init_step_size {
            validate_positive("CompoundNutsGibbsConfig::init_step_size", eps)?;
        }
        if !self.init_radius.is_finite() || self.init_radius < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "CompoundNutsGibbsConfig::init_radius must be finite and non-negative, got {}",
                self.init_radius
            )));
        }
        Ok(())
    }

    /// Validate compound sampler configuration against target dimensions and discrete domains.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
    /// [`SoError::NonFiniteInput`] on invalid settings.
    pub fn validate(
        &self,
        continuous_dim: usize,
        discrete_domains: &[DiscreteDomain],
    ) -> SoResult<()> {
        self.validate_core()?;
        if continuous_dim == 0 || discrete_domains.is_empty() {
            return Err(SoError::InvalidInput(
                "sample_compound_nuts_gibbs requires continuous_dim >= 1 and at least 1 discrete coordinate"
                    .to_owned(),
            ));
        }
        for d in discrete_domains {
            d.validate()?;
        }
        if let Some(ref x0) = self.init_continuous {
            if x0.len() != continuous_dim {
                return Err(SoError::DimensionMismatch {
                    context: "CompoundNutsGibbsConfig::init_continuous".to_owned(),
                    expected: continuous_dim,
                    actual: x0.len(),
                });
            }
            validate_finite_slice("init_continuous", x0)?;
        }
        if let Some(ref z0) = self.init_discrete {
            if z0.len() != discrete_domains.len() {
                return Err(SoError::DimensionMismatch {
                    context: "CompoundNutsGibbsConfig::init_discrete".to_owned(),
                    expected: discrete_domains.len(),
                    actual: z0.len(),
                });
            }
            for (j, (&v, dom)) in z0.iter().zip(discrete_domains.iter()).enumerate() {
                if dom.index_of(v).is_none() {
                    return Err(SoError::InvalidInput(format!(
                        "CompoundNutsGibbsConfig::init_discrete[{j}] = {v} lies outside domain {dom:?}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Fluent builder for [`CompoundNutsGibbsConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone)]
pub struct CompoundNutsGibbsConfigBuilder {
    config: CompoundNutsGibbsConfig,
}

impl CompoundNutsGibbsConfigBuilder {
    /// Set number of parallel chains.
    #[must_use]
    pub const fn with_n_chains(mut self, n_chains: usize) -> Self {
        self.config.n_chains = n_chains;
        self
    }

    /// Set warmup iterations per chain.
    #[must_use]
    pub const fn with_n_warmup(mut self, n_warmup: usize) -> Self {
        self.config.n_warmup = n_warmup;
        self
    }

    /// Set post-warmup draws per chain.
    #[must_use]
    pub const fn with_n_draws(mut self, n_draws: usize) -> Self {
        self.config.n_draws = n_draws;
        self
    }

    /// Set target NUTS acceptance rate.
    #[must_use]
    pub const fn with_target_accept(mut self, target_accept: f64) -> Self {
        self.config.target_accept = target_accept;
        self
    }

    /// Set maximum NUTS binary tree depth.
    #[must_use]
    pub const fn with_max_treedepth(mut self, max_treedepth: usize) -> Self {
        self.config.max_treedepth = max_treedepth;
        self
    }

    /// Set divergence energy threshold.
    #[must_use]
    pub const fn with_max_delta_h(mut self, max_delta_h: f64) -> Self {
        self.config.max_delta_h = max_delta_h;
        self
    }

    /// Set continuous mass-matrix adaptation kind.
    #[must_use]
    pub const fn with_mass_matrix(mut self, mass_matrix: MassMatrixKind) -> Self {
        self.config.mass_matrix = mass_matrix;
        self
    }

    /// Set explicit initial NUTS step size.
    #[must_use]
    pub const fn with_init_step_size(mut self, eps: f64) -> Self {
        self.config.init_step_size = Some(eps);
        self
    }

    /// Set initial unconstrained continuous state.
    #[must_use]
    pub fn with_init_continuous(mut self, x0: Vec<f64>) -> Self {
        self.config.init_continuous = Some(x0);
        self
    }

    /// Set initial discrete state.
    #[must_use]
    pub fn with_init_discrete(mut self, z0: Vec<i64>) -> Self {
        self.config.init_discrete = Some(z0);
        self
    }

    /// Set continuous initialization jitter box radius.
    #[must_use]
    pub const fn with_init_radius(mut self, radius: f64) -> Self {
        self.config.init_radius = radius;
        self
    }

    /// Set discrete kernel kind.
    #[must_use]
    pub const fn with_discrete_kernel(mut self, kernel: DiscreteKernelKind) -> Self {
        self.config.discrete_kernel = kernel;
        self
    }

    /// Set discrete coordinate scan order.
    #[must_use]
    pub const fn with_discrete_scan_order(mut self, order: DiscreteScanOrder) -> Self {
        self.config.discrete_scan_order = order;
        self
    }

    /// Set number of discrete sweeps per NUTS transition.
    #[must_use]
    pub const fn with_n_discrete_sweeps(mut self, sweeps: usize) -> Self {
        self.config.n_discrete_sweeps = sweeps;
        self
    }

    /// Toggle automatic pointwise log-likelihood computation.
    #[must_use]
    pub const fn with_compute_log_lik(mut self, enabled: bool) -> Self {
        self.config.compute_log_lik = enabled;
        self
    }

    /// Set deterministic PRNG seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for CompoundNutsGibbsConfigBuilder {
    type Config = CompoundNutsGibbsConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate_core()?;
        Ok(self.config)
    }
}

/// Unified hybrid continuous–discrete posterior container returned by [`sample_compound_nuts_gibbs`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompoundInferenceData {
    /// Continuous parameter posterior draws, sample statistics, optional pointwise
    /// log-likelihoods, and nominal [`so_infer::PosteriorDrawPlan`].
    pub continuous: InferenceData,
    /// Names of discrete parameters.
    pub discrete_param_names: Vec<String>,
    /// Support domains of discrete parameters.
    pub discrete_domains: Vec<DiscreteDomain>,
    /// Post-warmup discrete draws indexed as `[chain][draw][discrete_param]`.
    pub discrete_draws: Vec<Vec<Vec<i64>>>,
    /// Per-parameter discrete marginal probabilities, modes, entropies, switch rates,
    /// and binary category-indicator diagnostics.
    pub discrete_diagnostics: Vec<DiscreteParamDiagnostics>,
}

impl CompoundInferenceData {
    /// Extract per-chain discrete draw series `[chain][draw]` for discrete parameter `name`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is not found among discrete parameters.
    pub fn discrete_param_chains(&self, name: &str) -> SoResult<Vec<Vec<i64>>> {
        let idx = self
            .discrete_param_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| SoError::InvalidInput(format!("unknown discrete parameter `{name}`")))?;
        Ok(self
            .discrete_draws
            .iter()
            .map(|ch| ch.iter().map(|row| row[idx]).collect())
            .collect())
    }

    /// Extract the binary category indicator $\mathbf{1}\{z_{\text{name}} = \text{val}\}$ as a
    /// composable [`PosteriorEstimate`] sharing `self.continuous.plan()` nominal plan identity.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is unknown or `val` lies outside the
    /// parameter's [`DiscreteDomain`].
    pub fn discrete_indicator_estimate(&self, name: &str, val: i64) -> SoResult<PosteriorEstimate> {
        let idx = self
            .discrete_param_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| SoError::InvalidInput(format!("unknown discrete parameter `{name}`")))?;
        let dom = self.discrete_domains[idx];
        if dom.index_of(val).is_none() {
            return Err(SoError::InvalidInput(format!(
                "value {val} lies outside discrete domain {dom:?} for `{name}`"
            )));
        }
        let mut flat = Vec::with_capacity(self.continuous.plan().total_draws());
        for ch in &self.discrete_draws {
            for row in ch {
                flat.push(if row[idx] == val { 1.0 } else { 0.0 });
            }
        }
        PosteriorEstimate::from_draws(
            self.continuous.plan().clone(),
            flat,
            format!("I({name} == {val})"),
        )
    }
}

/// Update continuous metric at a slow-window boundary with coupled step-size re-anchoring.
#[allow(
    clippy::too_many_arguments,
    reason = "coupled window-boundary adaptation helper for compound NUTS+Gibbs"
)]
fn finalize_compound_metric_window<T: CompoundTarget + ?Sized>(
    kind: MassMatrixKind,
    welford: &mut WelfordCov,
    fisher_buf: &mut FisherWindowBuffer,
    metric: &mut EuclideanMetric,
    target: &T,
    q: &[f64],
    z: &[i64],
    lp: f64,
    grad: &[f64],
    da: &mut DualAveraging,
    eps: &mut f64,
    tmp_k: &mut [f64],
    rng: &mut SoRng,
) -> SoResult<()> {
    let old_diag = metric.diag_scales();
    match kind {
        MassMatrixKind::Diagonal => {
            if let Some(var) = welford.regularized_var() {
                *metric = EuclideanMetric::from_diagonal_var(&var);
            }
            welford.reset();
        }
        MassMatrixKind::Dense => {
            if let Some(cov) = welford.regularized_cov() {
                *metric = EuclideanMetric::from_dense_cov(cov)?;
            }
            welford.reset();
        }
        MassMatrixKind::FisherDiag => {
            if let Some(d) = fisher_buf.fit_fisher_diag(&old_diag)? {
                *metric = EuclideanMetric::from_diagonal_var(&d);
            }
            fisher_buf.reset();
        }
        MassMatrixKind::LowRank { max_rank } => {
            if let Some(new_metric) = fisher_buf.fit_low_rank(&old_diag, max_rank)? {
                *metric = new_metric;
            }
            fisher_buf.reset();
        }
        MassMatrixKind::Unit => {}
    }

    let new_diag = metric.diag_scales();
    let med_ratio = median_diag_scale_ratio(&old_diag, &new_diag);
    let eps_seed = (da.final_step_size() * med_ratio).clamp(1e-7, 10.0);
    let mut cond_eval = ConditionedContinuousEval::new(target, z);
    *eps = find_reasonable_epsilon_from(
        &mut cond_eval,
        metric,
        q,
        lp,
        grad,
        eps_seed,
        32,
        tmp_k,
        rng,
    )?;
    da.reset(*eps);
    Ok(())
}

struct CompoundChainOutput {
    param_major_draws: Vec<f64>,
    param_major_unconstrained: Vec<f64>,
    discrete_draws: Vec<Vec<i64>>,
    lp: Vec<f64>,
    energy: Vec<f64>,
    diverging: Vec<bool>,
    tree_depth: Vec<usize>,
    step_size: Vec<f64>,
    accept_stat: Vec<f64>,
    n_leapfrog: Vec<usize>,
}

/// Sample from a hybrid continuous–discrete [`CompoundTarget`] by alternating conditioned
/// dynamic multinomial NUTS transitions on $x \mid z$ with exact Gibbs or Liu (1996)
/// Metropolized Gibbs sweeps on $z \mid x$.
///
/// Guarantees exact $\pi(x, z)$ invariance post-warmup, refreshes `(lp, grad_x)` whenever
/// any discrete coordinate switches, and couples slow-window metric updates with median-scale
/// step-size re-anchoring.
///
/// # Errors
///
/// Returns validation, dimension mismatch, or numerical instability errors if inputs are
/// invalid or initialization fails.
pub fn sample_compound_nuts_gibbs<T: CompoundTarget + ?Sized>(
    target: &T,
    config: &CompoundNutsGibbsConfig,
) -> SoResult<CompoundInferenceData> {
    let dim_x = target.continuous_dim();
    let domains = target.discrete_domains();
    config.validate(dim_x, domains)?;

    let cont_names = target.continuous_param_names();
    let n_cont_params = target.continuous_output_dim();
    if cont_names.len() != n_cont_params {
        return Err(SoError::DimensionMismatch {
            context: "CompoundTarget::continuous_param_names vs continuous_output_dim".to_owned(),
            expected: n_cont_params,
            actual: cont_names.len(),
        });
    }
    let disc_names = target.discrete_param_names();
    if disc_names.len() != domains.len() {
        return Err(SoError::DimensionMismatch {
            context: "CompoundTarget::discrete_param_names".to_owned(),
            expected: domains.len(),
            actual: disc_names.len(),
        });
    }

    let d_z = domains.len();
    let max_rank = metric_max_rank(config.mass_matrix, dim_x);
    let m_max = max_rank.saturating_mul(2).max(80);
    let use_fisher = matches!(
        config.mass_matrix,
        MassMatrixKind::FisherDiag | MassMatrixKind::LowRank { .. }
    );
    let windows = if config.n_warmup == 0 {
        Vec::new()
    } else {
        stan_slow_windows(config.n_warmup, config.mass_matrix)
    };
    let streams = SoRng::seed(config.seed).split_streams(config.n_chains);

    let chains_res: SoResult<Vec<CompoundChainOutput>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let mut z =
                initialize_discrete_state(domains, config.init_discrete.as_deref(), &mut rng);
            let (mut q, mut lp, mut grad) = {
                let mut cond_eval = ConditionedContinuousEval::new(target, &z);
                initialize_chain_point(
                    &mut cond_eval,
                    dim_x,
                    config.init_continuous.as_deref(),
                    config.init_radius,
                    true,
                    &mut rng,
                )?
            };

            let mut metric = EuclideanMetric::unit(dim_x);
            let mut ws = NutsWorkspace::new(dim_x, config.max_treedepth, max_rank);
            let init_eps = match config.init_step_size {
                Some(e) => e,
                None => {
                    let mut cond_eval = ConditionedContinuousEval::new(target, &z);
                    find_reasonable_epsilon(
                        &mut cond_eval,
                        &metric,
                        &q,
                        lp,
                        &grad,
                        &mut ws.tmp_k,
                        &mut rng,
                    )?
                }
            };

            let mut eps = init_eps;
            let mut da = DualAveraging::new(eps, config.target_accept);
            let mut welford = WelfordCov::new(dim_x, config.mass_matrix == MassMatrixKind::Dense);
            let mut fisher_buf = if use_fisher {
                FisherWindowBuffer::new(dim_x, m_max)
            } else {
                FisherWindowBuffer::new(0, 2)
            };
            let mut win_idx = 0usize;
            let mut order_buf = vec![0usize; d_z];
            let mut log_probs_buf = Vec::new();

            // Explicit n_warmup == 0 guard: skip warmup loop & slow windows cleanly.
            for iter in 0..config.n_warmup {
                // Step (a): conditioned NUTS on x | z^(t)
                let stats = {
                    let mut cond_eval = ConditionedContinuousEval::new(target, &z);
                    nuts_transition(
                        &mut cond_eval,
                        &metric,
                        &mut q,
                        &mut lp,
                        &mut grad,
                        eps,
                        config.max_treedepth,
                        config.max_delta_h,
                        &mut ws,
                        &mut rng,
                    )?
                };
                eps = da.update(stats.accept_stat);

                // Step (b): exact discrete Gibbs / Metropolized Gibbs sweep on z | x^(t+1)
                let (any_switched, _) = run_discrete_sweeps(
                    domains,
                    &mut z,
                    config.n_discrete_sweeps,
                    config.discrete_kernel,
                    config.discrete_scan_order,
                    &mut order_buf,
                    &mut log_probs_buf,
                    &mut rng,
                    |j, cand, s| target.logp_discrete_conditional(j, cand, &q, s),
                )?;

                // Mandatory (lp, grad_x) cache refresh whenever any discrete state switched.
                if any_switched {
                    lp = target.logp_and_grad_continuous(&q, &z, &mut grad)?;
                    if !lp.is_finite() || !grad.iter().all(|g| g.is_finite()) {
                        return Err(SoError::NumericalInstability(
                            "non-finite log-density or gradient after discrete transition during warmup"
                                .to_owned(),
                        ));
                    }
                }

                if let Some(&(w_start, w_end)) = windows.get(win_idx) {
                    if iter >= w_start && iter < w_end {
                        if use_fisher {
                            fisher_buf.push(&q, &grad);
                        } else {
                            welford.add_sample(&q);
                        }
                    }
                    if iter + 1 == w_end {
                        finalize_compound_metric_window(
                            config.mass_matrix,
                            &mut welford,
                            &mut fisher_buf,
                            &mut metric,
                            target,
                            &q,
                            &z,
                            lp,
                            &grad,
                            &mut da,
                            &mut eps,
                            &mut ws.tmp_k,
                            &mut rng,
                        )?;
                        win_idx += 1;
                    }
                }
            }

            let fixed_eps = if config.n_warmup > 0 {
                da.final_step_size()
            } else {
                init_eps
            };

            let mut param_major_draws = vec![0.0_f64; n_cont_params * config.n_draws];
            let mut param_major_unconstrained = vec![0.0_f64; dim_x * config.n_draws];
            let mut constrain_buf = vec![0.0_f64; n_cont_params];
            let mut discrete_draws = Vec::with_capacity(config.n_draws);
            let mut lps = Vec::with_capacity(config.n_draws);
            let mut energies = Vec::with_capacity(config.n_draws);
            let mut divergings = Vec::with_capacity(config.n_draws);
            let mut depths = Vec::with_capacity(config.n_draws);
            let mut step_sizes = Vec::with_capacity(config.n_draws);
            let mut accept_stats = Vec::with_capacity(config.n_draws);
            let mut n_leapfrogs = Vec::with_capacity(config.n_draws);

            for draw_idx in 0..config.n_draws {
                // Step (a): conditioned NUTS with frozen (fixed_eps, metric)
                let stats = {
                    let mut cond_eval = ConditionedContinuousEval::new(target, &z);
                    nuts_transition(
                        &mut cond_eval,
                        &metric,
                        &mut q,
                        &mut lp,
                        &mut grad,
                        fixed_eps,
                        config.max_treedepth,
                        config.max_delta_h,
                        &mut ws,
                        &mut rng,
                    )?
                };

                // Step (b): discrete sweep on z | x^(t+1)
                let (any_switched, _) = run_discrete_sweeps(
                    domains,
                    &mut z,
                    config.n_discrete_sweeps,
                    config.discrete_kernel,
                    config.discrete_scan_order,
                    &mut order_buf,
                    &mut log_probs_buf,
                    &mut rng,
                    |j, cand, s| target.logp_discrete_conditional(j, cand, &q, s),
                )?;

                // Mandatory (lp, grad_x) cache refresh whenever any discrete coordinate switched.
                if any_switched {
                    lp = target.logp_and_grad_continuous(&q, &z, &mut grad)?;
                    if !lp.is_finite() || !grad.iter().all(|g| g.is_finite()) {
                        return Err(SoError::NumericalInstability(
                            "non-finite log-density or gradient after discrete transition"
                                .to_owned(),
                        ));
                    }
                }

                target.constrain_continuous(&q, &mut constrain_buf)?;
                for (p, &val) in constrain_buf.iter().enumerate() {
                    param_major_draws[p * config.n_draws + draw_idx] = val;
                }
                for (u, &val) in q.iter().enumerate() {
                    param_major_unconstrained[u * config.n_draws + draw_idx] = val;
                }
                discrete_draws.push(z.clone());
                lps.push(lp);
                energies.push(stats.energy);
                divergings.push(stats.diverging);
                depths.push(stats.tree_depth);
                step_sizes.push(fixed_eps);
                accept_stats.push(stats.accept_stat);
                n_leapfrogs.push(stats.n_leapfrog);
            }

            Ok(CompoundChainOutput {
                param_major_draws,
                param_major_unconstrained,
                discrete_draws,
                lp: lps,
                energy: energies,
                diverging: divergings,
                tree_depth: depths,
                step_size: step_sizes,
                accept_stat: accept_stats,
                n_leapfrog: n_leapfrogs,
            })
        })
        .collect();
    let chains = chains_res?;

    let n_chains = config.n_chains;
    let n_draws = config.n_draws;
    let stride = n_chains * n_draws;
    let mut param_major_draws = vec![0.0_f64; n_cont_params * stride];
    let mut param_major_unconstrained = vec![0.0_f64; dim_x * stride];
    let mut discrete_draws = Vec::with_capacity(n_chains);
    let mut lp = Vec::with_capacity(n_chains);
    let mut energy = Vec::with_capacity(n_chains);
    let mut diverging = Vec::with_capacity(n_chains);
    let mut tree_depth = Vec::with_capacity(n_chains);
    let mut step_size = Vec::with_capacity(n_chains);
    let mut accept_stat = Vec::with_capacity(n_chains);
    let mut n_leapfrog = Vec::with_capacity(n_chains);

    for (c, ch) in chains.into_iter().enumerate() {
        for p in 0..n_cont_params {
            let src = &ch.param_major_draws[p * n_draws..(p + 1) * n_draws];
            let dst_start = p * stride + c * n_draws;
            param_major_draws[dst_start..dst_start + n_draws].copy_from_slice(src);
        }
        for u in 0..dim_x {
            let src = &ch.param_major_unconstrained[u * n_draws..(u + 1) * n_draws];
            let dst_start = u * stride + c * n_draws;
            param_major_unconstrained[dst_start..dst_start + n_draws].copy_from_slice(src);
        }
        discrete_draws.push(ch.discrete_draws);
        lp.push(ch.lp);
        energy.push(ch.energy);
        diverging.push(ch.diverging);
        tree_depth.push(ch.tree_depth);
        step_size.push(ch.step_size);
        accept_stat.push(ch.accept_stat);
        n_leapfrog.push(ch.n_leapfrog);
    }

    let mut continuous = InferenceData::from_columnar(
        cont_names,
        dim_x,
        n_chains,
        n_draws,
        config.n_warmup,
        param_major_draws,
        param_major_unconstrained,
        SampleStats {
            lp,
            energy,
            diverging,
            tree_depth,
            step_size,
            accept_stat,
            n_leapfrog,
        },
        None,
        None,
        Some(config.seed),
        "compound_nuts_gibbs",
    )?;

    if config.compute_log_lik {
        continuous.log_likelihood =
            target.pointwise_log_lik(&continuous.unconstrained_draws, &discrete_draws)?;
    }

    let discrete_diagnostics = compute_discrete_diagnostics(&disc_names, domains, &discrete_draws)?;

    Ok(CompoundInferenceData {
        continuous,
        discrete_param_names: disc_names,
        discrete_domains: domains.to_vec(),
        discrete_draws,
        discrete_diagnostics,
    })
}
