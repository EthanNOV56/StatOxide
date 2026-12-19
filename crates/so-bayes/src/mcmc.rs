//! Pure-Rust Hamiltonian & derivative-free MCMC samplers for StatOxide:
//!
//! - [`sample_nuts`]: Iterative (non-recursive) dynamic multinomial No-U-Turn Sampler
//!   (Hoffman & Gelman 2014; Betancourt 2017; Stan 2.24 generalized subtree U-turn
//!   criterion), with Nesterov dual-averaging step-size adaptation and Stan 3-stage
//!   windowed Welford mass-matrix adaptation (`Unit`, `Diagonal`, `Dense`).
//! - [`sample_hmc`]: Static Euclidean HMC with dual-averaging step size and windowed
//!   mass-matrix adaptation.
//! - [`sample_slice`]: Neal (2003) univariate coordinate-wise slice sampler with
//!   stepping-out and shrinkage (zero gradients required).
//! - [`sample_metropolis`]: Haario–Saksman–Tamminen (2001) adaptive Random-Walk
//!   Metropolis-Hastings with Robbins–Monro scale tuning during warmup.
//!
//! All samplers execute chains in parallel via Rayon using deterministic
//! [`SoRng::split_streams`], guaranteeing bit-reproducible draws independent of
//! thread scheduling, and reuse pre-allocated workspaces/buffers on every leapfrog step.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_finite_slice, validate_positive};
use so_infer::{PosteriorDrawPlan, PosteriorEstimate};
use so_linalg::{CholeskySolver, Mat, SymEigSolver};
use so_special::logaddexp;

use crate::model::{LogDensity, LogDensityEval};

// =============================================================================
// Unified Posterior Output Structures
// =============================================================================

/// Per-chain, per-draw sampler diagnostics matching `ArviZ` `sample_stats`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleStats {
    /// Target unconstrained log-posterior $\ln p(z)$ at each accepted draw (`[chain][draw]`).
    pub lp: Vec<Vec<f64>>,
    /// Total Hamiltonian energy $H(q, p) = -\ln p(q) + K(p)$ (`[chain][draw]`).
    pub energy: Vec<Vec<f64>>,
    /// Whether the transition encountered a numerical divergence (`[chain][draw]`).
    pub diverging: Vec<Vec<bool>>,
    /// Binary tree depth reached by NUTS (`0` for non-NUTS samplers) (`[chain][draw]`).
    pub tree_depth: Vec<Vec<usize>>,
    /// Integration step size / proposal scale used (`[chain][draw]`).
    pub step_size: Vec<Vec<f64>>,
    /// Mean Metropolis acceptance probability along trajectory/step (`[chain][draw]`).
    pub accept_stat: Vec<Vec<f64>>,
    /// Number of leapfrog / target evaluations in the transition (`[chain][draw]`).
    pub n_leapfrog: Vec<Vec<usize>>,
}

/// Wire representation for backwards-compatible [`InferenceData`] deserialization,
/// allocating a fresh nominal [`PosteriorDrawPlan`] on every deserialized instance.
#[derive(Deserialize)]
struct InferenceDataWire {
    param_names: Vec<String>,
    unconstrained_dim: usize,
    n_chains: usize,
    n_draws: usize,
    n_warmup: usize,
    draws: Vec<Vec<Vec<f64>>>,
    unconstrained_draws: Vec<Vec<Vec<f64>>>,
    sample_stats: SampleStats,
    log_likelihood: Option<Vec<Vec<Vec<f64>>>>,
}

impl TryFrom<InferenceDataWire> for InferenceData {
    type Error = String;

    fn try_from(wire: InferenceDataWire) -> Result<Self, Self::Error> {
        Self::from_parts(
            wire.param_names,
            wire.unconstrained_dim,
            wire.n_chains,
            wire.n_draws,
            wire.n_warmup,
            wire.draws,
            wire.unconstrained_draws,
            wire.sample_stats,
            wire.log_likelihood,
            None,
            "deserialized",
        )
        .map_err(|e| e.to_string())
    }
}

/// Unified posterior inference container holding constrained draws, unconstrained draws,
/// sampler statistics, optional pointwise log-likelihoods for PSIS-LOO / WAIC, and a
/// nominal [`PosteriorDrawPlan`] enforcing joint cross-parameter pairing identity.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "InferenceDataWire")]
pub struct InferenceData {
    /// Names of constrained parameters (and named deterministic transforms).
    pub param_names: Vec<String>,
    /// Dimension of underlying unconstrained Euclidean coordinates.
    pub unconstrained_dim: usize,
    /// Number of independent chains.
    pub n_chains: usize,
    /// Number of retained post-warmup draws per chain.
    pub n_draws: usize,
    /// Number of warmup / adaptation iterations discarded per chain.
    pub n_warmup: usize,
    /// Constrained posterior draws indexed as `[chain][draw][param]`.
    pub draws: Vec<Vec<Vec<f64>>>,
    /// Unconstrained posterior draws indexed as `[chain][draw][unconstrained_coord]`.
    pub unconstrained_draws: Vec<Vec<Vec<f64>>>,
    /// Per-draw sampler transition statistics.
    pub sample_stats: SampleStats,
    /// Optional pointwise observation log-likelihoods indexed as `[chain][draw][obs]`.
    pub log_likelihood: Option<Vec<Vec<Vec<f64>>>>,
    #[serde(skip_serializing)]
    plan: PosteriorDrawPlan,
}

impl InferenceData {
    #[allow(
        clippy::too_many_arguments,
        reason = "internal constructor shared across mcmc, vi, smc, and serde deserialization"
    )]
    pub(crate) fn from_parts(
        param_names: Vec<String>,
        unconstrained_dim: usize,
        n_chains: usize,
        n_draws: usize,
        n_warmup: usize,
        draws: Vec<Vec<Vec<f64>>>,
        unconstrained_draws: Vec<Vec<Vec<f64>>>,
        sample_stats: SampleStats,
        log_likelihood: Option<Vec<Vec<Vec<f64>>>>,
        seed: Option<u64>,
        sampler_name: &str,
    ) -> SoResult<Self> {
        let n_params = param_names.len();
        if draws.len() != n_chains {
            return Err(SoError::DimensionMismatch {
                context: "InferenceData draws chain count".to_owned(),
                expected: n_chains,
                actual: draws.len(),
            });
        }
        for (c, chain) in draws.iter().enumerate() {
            if chain.len() != n_draws {
                return Err(SoError::DimensionMismatch {
                    context: format!("InferenceData draws[{c}] length"),
                    expected: n_draws,
                    actual: chain.len(),
                });
            }
            for (d, row) in chain.iter().enumerate() {
                if row.len() != n_params {
                    return Err(SoError::DimensionMismatch {
                        context: format!("InferenceData draws[{c}][{d}] param count"),
                        expected: n_params,
                        actual: row.len(),
                    });
                }
            }
        }
        let total_divergences = sample_stats
            .diverging
            .iter()
            .flat_map(|c| c.iter())
            .filter(|&&d| d)
            .count();
        let plan = PosteriorDrawPlan::new(
            n_chains,
            n_draws,
            n_warmup,
            1,
            seed,
            sampler_name,
            total_divergences,
        )?;
        Ok(Self {
            param_names,
            unconstrained_dim,
            n_chains,
            n_draws,
            n_warmup,
            draws,
            unconstrained_draws,
            sample_stats,
            log_likelihood,
            plan,
        })
    }

    /// Nominal [`PosteriorDrawPlan`] shared across every parameter drawn in this sampling run.
    #[inline]
    #[must_use]
    pub fn plan(&self) -> &PosteriorDrawPlan {
        &self.plan
    }

    pub(crate) fn posterior_estimate_at(
        &self,
        idx: usize,
        label: &str,
    ) -> SoResult<PosteriorEstimate> {
        let expected_c = self.plan.n_chains();
        let expected_d = self.plan.n_draws();
        if self.draws.len() != expected_c {
            return Err(SoError::DimensionMismatch {
                context: "InferenceData::posterior_estimate n_chains".to_owned(),
                expected: expected_c,
                actual: self.draws.len(),
            });
        }
        let mut flat = Vec::with_capacity(self.plan.total_draws());
        for (c, chain) in self.draws.iter().enumerate() {
            if chain.len() != expected_d {
                return Err(SoError::DimensionMismatch {
                    context: format!("InferenceData::posterior_estimate chain[{c}] length"),
                    expected: expected_d,
                    actual: chain.len(),
                });
            }
            for (d, draw) in chain.iter().enumerate() {
                let Some(&val) = draw.get(idx) else {
                    return Err(SoError::DimensionMismatch {
                        context: format!(
                            "InferenceData::posterior_estimate chain[{c}][{d}] param count"
                        ),
                        expected: idx + 1,
                        actual: draw.len(),
                    });
                };
                flat.push(val);
            }
        }
        PosteriorEstimate::from_draws(self.plan.clone(), flat, label)
    }

    /// Extract parameter `name` as a composable 2D `(n_chains, n_draws)` [`PosteriorEstimate`]
    /// bound to this sampling run's nominal [`PosteriorDrawPlan`].
    ///
    /// Parameters extracted from the same `InferenceData` share nominal plan identity and can
    /// be combined via `try_add`, `try_sub`, `try_mul`, `try_div`, `try_lincomb`, and
    /// `try_zip_with` while preserving Markov chain geometry for split-$\hat{R}$, ESS, and MCSE.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is not present, [`SoError::DimensionMismatch`]
    /// if `draws` no longer matches the recorded `(n_chains, n_draws)` plan shape, or
    /// [`SoError::NonFiniteInput`] if any draw for `name` is non-finite.
    pub fn posterior_estimate(&self, name: &str) -> SoResult<PosteriorEstimate> {
        let idx = self
            .param_index(name)
            .ok_or_else(|| SoError::InvalidInput(format!("unknown parameter `{name}`")))?;
        self.posterior_estimate_at(idx, name)
    }

    /// Locate a parameter's column index by name.
    #[must_use]
    pub fn param_index(&self, name: &str) -> Option<usize> {
        self.param_names.iter().position(|n| n == name)
    }

    /// Extract per-chain draw series `[chain][draw]` for parameter `name`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is not present, or
    /// [`SoError::DimensionMismatch`] if any draw vector is shorter than `idx + 1`.
    pub fn param_chains(&self, name: &str) -> SoResult<Vec<Vec<f64>>> {
        let idx = self
            .param_index(name)
            .ok_or_else(|| SoError::InvalidInput(format!("unknown parameter `{name}`")))?;
        let mut out = Vec::with_capacity(self.draws.len());
        for (c, chain) in self.draws.iter().enumerate() {
            let mut series = Vec::with_capacity(chain.len());
            for (d, draw) in chain.iter().enumerate() {
                let Some(&val) = draw.get(idx) else {
                    return Err(SoError::DimensionMismatch {
                        context: format!("InferenceData::param_chains chain[{c}][{d}] param count"),
                        expected: idx + 1,
                        actual: draw.len(),
                    });
                };
                series.push(val);
            }
            out.push(series);
        }
        Ok(out)
    }

    /// Extract all draws pooled across chains for parameter `name`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is not present, or
    /// [`SoError::DimensionMismatch`] if any draw vector is shorter than `idx + 1`.
    pub fn param_flat(&self, name: &str) -> SoResult<Vec<f64>> {
        let idx = self
            .param_index(name)
            .ok_or_else(|| SoError::InvalidInput(format!("unknown parameter `{name}`")))?;
        let mut out = Vec::with_capacity(self.n_chains * self.n_draws);
        for (c, chain) in self.draws.iter().enumerate() {
            for (d, draw) in chain.iter().enumerate() {
                let Some(&val) = draw.get(idx) else {
                    return Err(SoError::DimensionMismatch {
                        context: format!("InferenceData::param_flat chain[{c}][{d}] param count"),
                        expected: idx + 1,
                        actual: draw.len(),
                    });
                };
                out.push(val);
            }
        }
        Ok(out)
    }

    /// Total number of post-warmup divergent transitions across all chains.
    #[must_use]
    pub fn total_divergences(&self) -> usize {
        self.sample_stats
            .diverging
            .iter()
            .flat_map(|c| c.iter())
            .filter(|&&d| d)
            .count()
    }

    /// Attach pre-computed pointwise log-likelihoods `[chain][draw][obs]`.
    #[must_use]
    pub fn with_log_likelihood(mut self, log_likelihood: Vec<Vec<Vec<f64>>>) -> Self {
        self.log_likelihood = Some(log_likelihood);
        self
    }
}

// =============================================================================
// Sampler Configurations
// =============================================================================

/// Euclidean kinetic-energy metric $M^{-1}$ adapted during warmup in NUTS/HMC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MassMatrixKind {
    /// Identity metric $M^{-1} = I_d$ (no metric adaptation).
    Unit,
    /// Diagonal metric $M^{-1} = \operatorname{diag}(\widehat{\operatorname{Var}}(z_i))$
    /// with Stan shrinkage regularization.
    Diagonal,
    /// Dense covariance metric $M^{-1} = \widehat{\operatorname{Cov}}(z)$
    /// factored via Cholesky with Stan shrinkage regularization.
    Dense,
}

/// Configuration for dynamic multinomial NUTS ([`sample_nuts`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NutsConfig {
    /// Number of independent parallel chains (default `4`).
    pub n_chains: usize,
    /// Number of warmup / adaptation iterations per chain (default `500`).
    pub n_warmup: usize,
    /// Number of post-warmup draws per chain (default `500`).
    pub n_draws: usize,
    /// Target Metropolis acceptance rate $\delta \in (0, 1)$ for dual averaging (default `0.80`).
    pub target_accept: f64,
    /// Maximum binary tree depth $D_{\max}$ (at most $2^{D_{\max}}$ leapfrog steps, default `10`).
    pub max_treedepth: usize,
    /// Maximum Hamiltonian error $\Delta H$ before flagging a divergence (default `1000.0`).
    pub max_delta_h: f64,
    /// Euclidean mass-matrix structure (default [`MassMatrixKind::Diagonal`]).
    pub mass_matrix: MassMatrixKind,
    /// Optional fixed initial step size; `None` runs `find_reasonable_epsilon`.
    pub init_step_size: Option<f64>,
    /// Optional unconstrained starting point shared across chains (with jitter).
    pub init: Option<Vec<f64>>,
    /// Half-width of random initialization box `[-init_radius, init_radius]` (default `1.0`).
    pub init_radius: f64,
    /// Compute exact pointwise log-likelihoods automatically when supported (default `true`).
    pub compute_log_lik: bool,
    /// Explicit deterministic seed for bit-reproducible parallel sampling.
    pub seed: u64,
}

impl Default for NutsConfig {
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
            init: None,
            init_radius: 1.0,
            compute_log_lik: true,
            seed: 42,
        }
    }
}

impl NutsConfig {
    /// Validate NUTS configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid settings.
    pub fn validate(&self, dim: usize) -> SoResult<()> {
        if dim == 0 {
            return Err(SoError::InvalidInput(
                "target dimension must be at least 1".to_owned(),
            ));
        }
        if self.n_chains == 0 || self.n_draws == 0 {
            return Err(SoError::InvalidInput(
                "NutsConfig requires n_chains >= 1 and n_draws >= 1".to_owned(),
            ));
        }
        if !self.target_accept.is_finite() || !(0.05..=0.999).contains(&self.target_accept) {
            return Err(SoError::InvalidInput(format!(
                "NutsConfig::target_accept must lie in [0.05, 0.999], got {}",
                self.target_accept
            )));
        }
        if self.max_treedepth == 0 || self.max_treedepth > 14 {
            return Err(SoError::InvalidInput(format!(
                "NutsConfig::max_treedepth must lie in 1..=14, got {}",
                self.max_treedepth
            )));
        }
        validate_positive("max_delta_h", self.max_delta_h)?;
        if let Some(eps) = self.init_step_size {
            validate_positive("init_step_size", eps)?;
        }
        if !self.init_radius.is_finite() || self.init_radius < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "NutsConfig::init_radius must be finite and non-negative, got {}",
                self.init_radius
            )));
        }
        if let Some(ref z0) = self.init {
            if z0.len() != dim {
                return Err(SoError::DimensionMismatch {
                    context: "NutsConfig::init".to_owned(),
                    expected: dim,
                    actual: z0.len(),
                });
            }
            validate_finite_slice("init", z0)?;
        }
        Ok(())
    }
}

/// Configuration for static Euclidean HMC ([`sample_hmc`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HmcConfig {
    /// Number of independent parallel chains (default `4`).
    pub n_chains: usize,
    /// Number of warmup iterations per chain (default `500`).
    pub n_warmup: usize,
    /// Number of retained draws per chain (default `500`).
    pub n_draws: usize,
    /// Number of leapfrog steps per trajectory (default `15`).
    pub n_leapfrog: usize,
    /// Target Metropolis acceptance rate for dual averaging (default `0.65`).
    pub target_accept: f64,
    /// Maximum Hamiltonian error before flagging divergence (default `1000.0`).
    pub max_delta_h: f64,
    /// Euclidean metric adaptation kind (default [`MassMatrixKind::Diagonal`]).
    pub mass_matrix: MassMatrixKind,
    /// Optional initial step size.
    pub init_step_size: Option<f64>,
    /// Optional unconstrained starting point.
    pub init: Option<Vec<f64>>,
    /// Random initialization box radius (default `1.0`).
    pub init_radius: f64,
    /// Automatically compute pointwise log-likelihoods if supported (default `true`).
    pub compute_log_lik: bool,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for HmcConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 500,
            n_draws: 500,
            n_leapfrog: 15,
            target_accept: 0.65,
            max_delta_h: 1000.0,
            mass_matrix: MassMatrixKind::Diagonal,
            init_step_size: None,
            init: None,
            init_radius: 1.0,
            compute_log_lik: true,
            seed: 42,
        }
    }
}

/// Configuration for Neal (2003) coordinate-wise Slice Sampler ([`sample_slice`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceConfig {
    /// Number of independent parallel chains (default `4`).
    pub n_chains: usize,
    /// Number of warmup sweeps per chain (default `250`).
    pub n_warmup: usize,
    /// Number of post-warmup sweeps per chain (default `500`).
    pub n_draws: usize,
    /// Initial bracket width $w$ per coordinate (default `1.0`).
    pub initial_width: f64,
    /// Maximum stepping-out expansions per coordinate (default `25`).
    pub max_stepping_out: usize,
    /// Optional unconstrained starting point.
    pub init: Option<Vec<f64>>,
    /// Random initialization box radius (default `1.0`).
    pub init_radius: f64,
    /// Automatically compute pointwise log-likelihoods if supported (default `true`).
    pub compute_log_lik: bool,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for SliceConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 250,
            n_draws: 500,
            initial_width: 1.0,
            max_stepping_out: 25,
            init: None,
            init_radius: 1.0,
            compute_log_lik: true,
            seed: 42,
        }
    }
}

/// Configuration for Haario–Saksman–Tamminen (2001) Adaptive Random-Walk Metropolis-Hastings
/// ([`sample_metropolis`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetropolisConfig {
    /// Number of independent parallel chains (default `4`).
    pub n_chains: usize,
    /// Number of adaptive warmup iterations per chain (default `1000`).
    pub n_warmup: usize,
    /// Number of retained draws per chain (default `1000`).
    pub n_draws: usize,
    /// Initial isotropic proposal standard deviation (default `0.5`).
    pub initial_scale: f64,
    /// Target acceptance rate during warmup scale tuning (default `0.234`).
    pub target_accept: f64,
    /// Optional unconstrained starting point.
    pub init: Option<Vec<f64>>,
    /// Random initialization box radius (default `1.0`).
    pub init_radius: f64,
    /// Automatically compute pointwise log-likelihoods if supported (default `true`).
    pub compute_log_lik: bool,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for MetropolisConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 1000,
            n_draws: 1000,
            initial_scale: 0.5,
            target_accept: 0.234,
            init: None,
            init_radius: 1.0,
            compute_log_lik: true,
            seed: 42,
        }
    }
}

// =============================================================================
// Internal Metric, Dual Averaging, and Stan Windowed Welford Adaptation
// =============================================================================

#[derive(Debug, Clone)]
enum EuclideanMetric {
    Unit {
        dim: usize,
    },
    Diagonal {
        /// Inverse mass diagonal $M^{-1}_{ii} \approx \operatorname{Var}(z_i)$.
        inv_mass: Vec<f64>,
        /// Precomputed $1 / \sqrt{M^{-1}_{ii}} = \sqrt{M_{ii}}$ for momentum sampling.
        sqrt_mass: Vec<f64>,
    },
    Dense {
        /// Inverse mass matrix $\Sigma = M^{-1} \approx \operatorname{Cov}(z)$.
        inv_mass: Mat<f64>,
        /// Lower Cholesky factor $L$ such that $\Sigma = L L^\top$.
        chol_lower: Mat<f64>,
    },
}

/// Equilibrate a symmetric proposal covariance, lifting null directions
/// only when Cholesky fails. Factor the ordinary SPD case exactly once.
pub(crate) fn proposal_factor(cov: Mat<f64>, min_var: f64) -> SoResult<(Mat<f64>, Mat<f64>)> {
    let d = cov.nrows();
    let scales: Vec<_> = (0..d)
        .map(|i| {
            let sd = cov[(i, i)].max(min_var).sqrt();
            let exp = (sd.log2().round() as i32).clamp(-1022, 1023);
            2.0_f64.powi(-exp)
        })
        .collect();
    let c = Mat::from_fn(d, d, |i, j| scales[i] * cov[(i, j)] * scales[j]);
    let (spd, factor) = match CholeskySolver::factor(c.as_ref()) {
        Ok(ch) => (c, ch),
        Err(_) => {
            let projected = SymEigSolver::factor(c.as_ref())?.nearest_psd(1e-12)?;
            let ch = CholeskySolver::factor(projected.as_ref())?;
            (projected, ch)
        }
    };
    let lc = factor.lower_factor();
    let restored = Mat::from_fn(d, d, |i, j| spd[(i, j)] / scales[i] / scales[j]);
    so_linalg::validate_finite_mat("restored proposal covariance", restored.as_ref())?;
    let lower = Mat::from_fn(
        d,
        d,
        |i, j| if j <= i { lc[(i, j)] / scales[i] } else { 0.0 },
    );
    Ok((restored, lower))
}

impl EuclideanMetric {
    fn unit(dim: usize) -> Self {
        Self::Unit { dim }
    }

    fn from_diagonal_var(var: &[f64]) -> Self {
        let mut inv_mass = Vec::with_capacity(var.len());
        let mut sqrt_mass = Vec::with_capacity(var.len());
        for &v in var {
            let clamped = v.clamp(1e-200, 1e200);
            inv_mass.push(clamped);
            sqrt_mass.push(1.0 / clamped.sqrt());
        }
        Self::Diagonal {
            inv_mass,
            sqrt_mass,
        }
    }

    fn from_dense_cov(cov: Mat<f64>) -> SoResult<Self> {
        let d = cov.nrows();
        let trace_avg = (0..d).map(|i| cov[(i, i)].max(0.0)).sum::<f64>() / (d as f64);
        if !trace_avg.is_finite() || trace_avg <= 0.0 {
            return Err(SoError::NumericalInstability(
                "dense mass adaptation requires positive finite variance".to_owned(),
            ));
        }
        let (inv_mass, chol_lower) = proposal_factor(cov, 1e-12 * trace_avg)?;
        Ok(Self::Dense {
            inv_mass,
            chol_lower,
        })
    }

    /// Sample $p \sim \mathcal{N}(0, M)$ directly into `p_out` (zero heap allocation).
    fn sample_momentum_into(&self, rng: &mut SoRng, p_out: &mut [f64]) {
        match self {
            Self::Unit { .. } => {
                for pi in p_out.iter_mut() {
                    *pi = rng.standard_normal();
                }
            }
            Self::Diagonal { sqrt_mass, .. } => {
                for (pi, &sm) in p_out.iter_mut().zip(sqrt_mass.iter()) {
                    *pi = sm * rng.standard_normal();
                }
            }
            Self::Dense { chol_lower, .. } => {
                // Draw xi ~ N(0, I) into p_out, then solve L^T p = xi in place
                // so Cov(p) = L^{-T} L^{-1} = (L L^T)^{-1} = Sigma^{-1} = M.
                let d = chol_lower.nrows();
                for pi in p_out.iter_mut().take(d) {
                    *pi = rng.standard_normal();
                }
                for i in (0..d).rev() {
                    let mut acc = p_out[i];
                    for k in (i + 1)..d {
                        acc -= chol_lower[(k, i)] * p_out[k];
                    }
                    p_out[i] = acc / chol_lower[(i, i)];
                }
            }
        }
    }

    /// Compute velocity $v = M^{-1} p$ in place into `v_out` (zero heap allocation).
    #[inline]
    fn velocity_into(&self, p: &[f64], v_out: &mut [f64]) {
        match self {
            Self::Unit { .. } => {
                v_out.copy_from_slice(p);
            }
            Self::Diagonal { inv_mass, .. } => {
                for ((vi, &mi), &pi) in v_out.iter_mut().zip(inv_mass.iter()).zip(p.iter()) {
                    *vi = mi * pi;
                }
            }
            Self::Dense { inv_mass, .. } => {
                let d = inv_mass.nrows();
                for (i, vi) in v_out.iter_mut().enumerate().take(d) {
                    let mut acc = 0.0_f64;
                    for (j, &pj) in p.iter().enumerate().take(d) {
                        acc += inv_mass[(i, j)] * pj;
                    }
                    *vi = acc;
                }
            }
        }
    }

    /// Kinetic energy $K(p) = \frac{1}{2} p^\top M^{-1} p$ using scratch buffer `v_scratch`.
    #[inline]
    fn kinetic_energy(&self, p: &[f64], v_scratch: &mut [f64]) -> f64 {
        match self {
            Self::Unit { .. } => 0.5 * slice_dot(p, p),
            Self::Diagonal { inv_mass, .. } => {
                let mut acc = 0.0_f64;
                for (&mi, &pi) in inv_mass.iter().zip(p.iter()) {
                    acc += mi * pi * pi;
                }
                0.5 * acc
            }
            Self::Dense { .. } => {
                self.velocity_into(p, v_scratch);
                0.5 * slice_dot(p, v_scratch)
            }
        }
    }

    #[inline]
    fn dim(&self) -> usize {
        match self {
            Self::Unit { dim } => *dim,
            Self::Diagonal { inv_mass, .. } => inv_mass.len(),
            Self::Dense { inv_mass, .. } => inv_mass.nrows(),
        }
    }
}

#[inline]
fn slice_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Stan / Hoffman–Gelman (2014) Nesterov dual-averaging step-size controller.
#[derive(Debug, Clone)]
struct DualAveraging {
    target_accept: f64,
    mu: f64,
    gamma: f64,
    t0: f64,
    kappa: f64,
    step_count: usize,
    h_bar: f64,
    log_eps_bar: f64,
}

impl DualAveraging {
    fn new(init_eps: f64, target_accept: f64) -> Self {
        let eps = init_eps.clamp(1e-10, 1e2);
        Self {
            target_accept,
            mu: (10.0 * eps).ln(),
            gamma: 0.05,
            t0: 10.0,
            kappa: 0.75,
            step_count: 0,
            h_bar: 0.0,
            log_eps_bar: 0.0,
        }
    }

    fn reset(&mut self, init_eps: f64) {
        let eps = init_eps.clamp(1e-10, 1e2);
        self.mu = (10.0 * eps).ln();
        self.step_count = 0;
        self.h_bar = 0.0;
        self.log_eps_bar = 0.0;
    }

    fn update(&mut self, accept_stat: f64) -> f64 {
        let alpha = if accept_stat.is_finite() {
            accept_stat.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.step_count += 1;
        let m = self.step_count as f64;
        let eta = 1.0 / (m + self.t0);
        self.h_bar = (1.0 - eta) * self.h_bar + eta * (self.target_accept - alpha);
        let log_eps =
            (self.mu - (m.sqrt() / self.gamma) * self.h_bar).clamp(1e-10_f64.ln(), 1e2_f64.ln());
        let w = m.powf(-self.kappa);
        self.log_eps_bar = w * log_eps + (1.0 - w) * self.log_eps_bar;
        log_eps.exp()
    }

    fn final_step_size(&self) -> f64 {
        if self.step_count == 0 {
            (self.mu - 10.0_f64.ln()).exp()
        } else {
            self.log_eps_bar.exp().clamp(1e-10, 1e2)
        }
    }
}

/// Online Welford mean + variance / covariance accumulator for Stan metric adaptation.
#[derive(Debug, Clone)]
struct WelfordCov {
    dim: usize,
    dense: bool,
    count: usize,
    mean: Vec<f64>,
    m2_diag: Vec<f64>,
    m2_mat: Vec<f64>,
    delta: Vec<f64>,
}

impl WelfordCov {
    fn new(dim: usize, dense: bool) -> Self {
        Self {
            dim,
            dense,
            count: 0,
            mean: vec![0.0_f64; dim],
            m2_diag: vec![0.0_f64; dim],
            m2_mat: if dense {
                vec![0.0_f64; dim * dim]
            } else {
                Vec::new()
            },
            delta: vec![0.0_f64; dim],
        }
    }

    fn reset(&mut self) {
        self.count = 0;
        self.mean.fill(0.0);
        self.m2_diag.fill(0.0);
        self.m2_mat.fill(0.0);
    }

    fn add_sample(&mut self, x: &[f64]) {
        self.count += 1;
        let n = self.count as f64;
        for i in 0..self.dim {
            let d = x[i] - self.mean[i];
            self.delta[i] = d;
            self.mean[i] += d / n;
            let d2 = x[i] - self.mean[i];
            self.m2_diag[i] += d * d2;
        }
        if self.dense {
            for i in 0..self.dim {
                let di = self.delta[i];
                for j in 0..=i {
                    let dj2 = x[j] - self.mean[j];
                    let val = self.m2_mat[i * self.dim + j] + di * dj2;
                    self.m2_mat[i * self.dim + j] = val;
                    self.m2_mat[j * self.dim + i] = val;
                }
            }
        }
    }

    /// Scale-invariant trace-relative regularized diagonal variance.
    fn regularized_var(&self) -> Option<Vec<f64>> {
        if self.count < 2 {
            return None;
        }
        let n = self.count as f64;
        let inv_nm1 = 1.0 / (n - 1.0);
        let raw_vars: Vec<f64> = self
            .m2_diag
            .iter()
            .map(|&m2| (m2 * inv_nm1).max(0.0))
            .collect();
        let trace_avg = raw_vars.iter().sum::<f64>() / (self.dim as f64);
        if !trace_avg.is_finite() || trace_avg <= 0.0 {
            return None;
        }
        let shrink = 5.0 / (n + 5.0);
        let min_var = 1e-12 * trace_avg;
        let out = raw_vars
            .iter()
            .map(|&v| ((1.0 - shrink) * v + shrink * v.max(min_var)).clamp(1e-200, 1e200))
            .collect();
        Some(out)
    }

    /// Scale-invariant trace-relative shrinkage regularized dense covariance:
    /// `(1 - shrink) * sample_cov + shrink * diag(var_j.max(1e-12 * trace_avg))`.
    fn regularized_cov(&self) -> Option<Mat<f64>> {
        if self.count < 2 || !self.dense {
            return None;
        }
        let n = self.count as f64;
        let inv_nm1 = 1.0 / (n - 1.0);
        let trace_avg = (0..self.dim)
            .map(|i| (self.m2_mat[i * self.dim + i] * inv_nm1).max(0.0))
            .sum::<f64>()
            / (self.dim as f64);
        if !trace_avg.is_finite() || trace_avg <= 0.0 {
            return None;
        }
        let shrink = 5.0 / (n + 5.0);
        let min_var = 1e-12 * trace_avg;
        let mut cov = Mat::<f64>::zeros(self.dim, self.dim);
        for i in 0..self.dim {
            for j in 0..=i {
                let c = self.m2_mat[i * self.dim + j] * inv_nm1;
                let entry = if i == j {
                    let v = c.max(0.0);
                    (1.0 - shrink) * v + shrink * v.max(min_var)
                } else {
                    (1.0 - shrink) * c
                };
                cov[(i, j)] = entry;
                cov[(j, i)] = entry;
            }
        }
        Some(cov)
    }
}

/// Build Stan 3-stage adaptation slow-window end indices (inclusive) inside `0..n_warmup`.
fn stan_slow_windows(n_warmup: usize, kind: MassMatrixKind) -> Vec<(usize, usize)> {
    if kind == MassMatrixKind::Unit || n_warmup < 20 {
        return Vec::new();
    }
    let mut init_buf = 75usize;
    let mut term_buf = 50usize;
    let mut base_win = 25usize;
    if init_buf + term_buf + base_win > n_warmup {
        init_buf = ((0.15 * n_warmup as f64).floor() as usize).max(1);
        term_buf = ((0.10 * n_warmup as f64).floor() as usize).max(1);
        base_win = n_warmup.saturating_sub(init_buf + term_buf).max(1);
    }
    let slow_end = n_warmup.saturating_sub(term_buf);
    let mut windows = Vec::new();
    let mut start = init_buf;
    let mut size = base_win;
    while start < slow_end {
        let next_end = start + size;
        if next_end + 2 * size > slow_end {
            windows.push((start, slow_end));
            break;
        }
        windows.push((start, next_end));
        start = next_end;
        size *= 2;
    }
    windows
}

// =============================================================================
// Zero-Allocation Leapfrog & Heuristic Initial Step Size
// =============================================================================

/// Execute a single Symplectic Velocity-Verlet (leapfrog) step in place with zero heap allocation.
///
/// Updates `(q, p, grad)` and returns `Ok(logp)` or `Err` if evaluation fails/diverges.
fn leapfrog_step(
    eval: &mut dyn LogDensityEval,
    metric: &EuclideanMetric,
    q: &mut [f64],
    p: &mut [f64],
    grad: &mut [f64],
    v_scratch: &mut [f64],
    step: f64,
) -> SoResult<f64> {
    let half = 0.5 * step;
    for (pi, &gi) in p.iter_mut().zip(grad.iter()) {
        *pi += half * gi;
    }
    metric.velocity_into(p, v_scratch);
    for (qi, &vi) in q.iter_mut().zip(v_scratch.iter()) {
        *qi += step * vi;
    }
    let lp = eval.eval_logp_and_grad(q, grad)?;
    if !lp.is_finite() || !grad.iter().all(|g| g.is_finite()) {
        return Err(SoError::NumericalInstability(
            "non-finite log-density or gradient during leapfrog".to_owned(),
        ));
    }
    for (pi, &gi) in p.iter_mut().zip(grad.iter()) {
        *pi += half * gi;
    }
    Ok(lp)
}

/// Hoffman–Gelman (2014) Algorithm 4 heuristic initial step-size finder.
fn find_reasonable_epsilon(
    eval: &mut dyn LogDensityEval,
    metric: &EuclideanMetric,
    q0: &[f64],
    lp0: f64,
    grad0: &[f64],
    rng: &mut SoRng,
) -> f64 {
    let d = metric.dim();
    let mut p0 = vec![0.0_f64; d];
    let mut q = vec![0.0_f64; d];
    let mut p = vec![0.0_f64; d];
    let mut grad = vec![0.0_f64; d];
    let mut v_scratch = vec![0.0_f64; d];

    metric.sample_momentum_into(rng, &mut p0);
    let h0 = -lp0 + metric.kinetic_energy(&p0, &mut v_scratch);

    let mut eps = 1.0_f64;
    q.copy_from_slice(q0);
    p.copy_from_slice(&p0);
    grad.copy_from_slice(grad0);
    let log_accept_init =
        match leapfrog_step(eval, metric, &mut q, &mut p, &mut grad, &mut v_scratch, eps) {
            Ok(lp1) => {
                let h1 = -lp1 + metric.kinetic_energy(&p, &mut v_scratch);
                if h1.is_finite() {
                    h0 - h1
                } else {
                    f64::NEG_INFINITY
                }
            }
            Err(_) => f64::NEG_INFINITY,
        };

    let log_half = 0.5_f64.ln();
    let a = if log_accept_init > log_half {
        1.0
    } else {
        -1.0
    };

    for _ in 0..80 {
        let next_eps = if a > 0.0 { eps * 2.0 } else { eps * 0.5 };
        if !(1e-8..=1e2).contains(&next_eps) {
            break;
        }
        eps = next_eps;
        q.copy_from_slice(q0);
        p.copy_from_slice(&p0);
        grad.copy_from_slice(grad0);
        let log_acc =
            match leapfrog_step(eval, metric, &mut q, &mut p, &mut grad, &mut v_scratch, eps) {
                Ok(lp1) => {
                    let h1 = -lp1 + metric.kinetic_energy(&p, &mut v_scratch);
                    if h1.is_finite() {
                        h0 - h1
                    } else {
                        f64::NEG_INFINITY
                    }
                }
                Err(_) => f64::NEG_INFINITY,
            };
        if a * log_acc <= a * log_half {
            break;
        }
    }
    eps.clamp(1e-7, 10.0)
}

/// Choose a valid finite starting point for a chain, shrinking jitter if needed.
fn initialize_chain_point(
    eval: &mut dyn LogDensityEval,
    dim: usize,
    init: Option<&[f64]>,
    init_radius: f64,
    need_grad: bool,
    rng: &mut SoRng,
) -> SoResult<(Vec<f64>, f64, Vec<f64>)> {
    let mut z = vec![0.0_f64; dim];
    let mut grad = vec![0.0_f64; dim];
    let mut radius = init_radius;

    for attempt in 0..32 {
        if let Some(z0) = init {
            if attempt == 0 && radius == 0.0 {
                z.copy_from_slice(z0);
            } else {
                let jitter = if attempt == 0 {
                    radius.min(0.1)
                } else {
                    radius * 0.5_f64.powi(attempt)
                };
                for (zi, &z0i) in z.iter_mut().zip(z0.iter()) {
                    *zi = z0i + jitter * (2.0 * rng.next_f64() - 1.0);
                }
            }
        } else {
            for zi in &mut z {
                *zi = radius * (2.0 * rng.next_f64() - 1.0);
            }
            if attempt > 0 {
                radius *= 0.5;
            }
        }

        let res = if need_grad {
            eval.eval_logp_and_grad(&z, &mut grad)
        } else {
            eval.eval_logp(&z)
        };
        if let Ok(lp) = res
            && lp.is_finite()
            && (!need_grad || grad.iter().all(|g| g.is_finite()))
        {
            return Ok((z, lp, grad));
        }
    }

    // Final deterministic fallback at exact init or origin
    if let Some(z0) = init {
        z.copy_from_slice(z0);
    } else {
        z.fill(0.0);
    }
    let lp = if need_grad {
        eval.eval_logp_and_grad(&z, &mut grad)?
    } else {
        eval.eval_logp(&z)?
    };
    if !lp.is_finite() || (need_grad && !grad.iter().all(|g| g.is_finite())) {
        return Err(SoError::NumericalInstability(
            "failed to find a finite starting point with valid log-density/gradient".to_owned(),
        ));
    }
    Ok((z, lp, grad))
}

// =============================================================================
// 1. Dynamic Multinomial NUTS (Iterative, Zero-Allocation Hot Loop)
// =============================================================================

/// Pre-allocated momentum summary for one completed binary subtree level.
#[derive(Debug, Clone)]
struct SubtreeNode {
    p_first: Vec<f64>,
    p_last: Vec<f64>,
    rho: Vec<f64>,
}

impl SubtreeNode {
    fn zeros(dim: usize) -> Self {
        Self {
            p_first: vec![0.0_f64; dim],
            p_last: vec![0.0_f64; dim],
            rho: vec![0.0_f64; dim],
        }
    }
}

/// Pre-allocated per-chain scratch buffers for zero-allocation NUTS trajectories.
struct NutsWorkspace {
    // Active trajectory endpoints (forward-time ordered: minus = left, plus = right)
    q_minus: Vec<f64>,
    p_minus: Vec<f64>,
    g_minus: Vec<f64>,
    q_plus: Vec<f64>,
    p_plus: Vec<f64>,
    g_plus: Vec<f64>,
    rho_tree: Vec<f64>,
    // Current proposal for full trajectory
    q_prop: Vec<f64>,
    g_prop: Vec<f64>,
    // Subtree frontier & proposal
    q_cur: Vec<f64>,
    p_cur: Vec<f64>,
    g_cur: Vec<f64>,
    sub_q_prop: Vec<f64>,
    sub_g_prop: Vec<f64>,
    // Iterative binary-tree merge stack (size = max_treedepth)
    stack: Vec<SubtreeNode>,
    cur_node: SubtreeNode,
    // Velocity & cross-rho scratch vectors
    v_a: Vec<f64>,
    v_b: Vec<f64>,
    rho_tmp: Vec<f64>,
}

impl NutsWorkspace {
    fn new(dim: usize, max_treedepth: usize) -> Self {
        Self {
            q_minus: vec![0.0_f64; dim],
            p_minus: vec![0.0_f64; dim],
            g_minus: vec![0.0_f64; dim],
            q_plus: vec![0.0_f64; dim],
            p_plus: vec![0.0_f64; dim],
            g_plus: vec![0.0_f64; dim],
            rho_tree: vec![0.0_f64; dim],
            q_prop: vec![0.0_f64; dim],
            g_prop: vec![0.0_f64; dim],
            q_cur: vec![0.0_f64; dim],
            p_cur: vec![0.0_f64; dim],
            g_cur: vec![0.0_f64; dim],
            sub_q_prop: vec![0.0_f64; dim],
            sub_g_prop: vec![0.0_f64; dim],
            stack: (0..max_treedepth)
                .map(|_| SubtreeNode::zeros(dim))
                .collect(),
            cur_node: SubtreeNode::zeros(dim),
            v_a: vec![0.0_f64; dim],
            v_b: vec![0.0_f64; dim],
            rho_tmp: vec![0.0_f64; dim],
        }
    }
}

/// Betancourt (2017) generalized momentum-sum U-turn check in Euclidean metric $M$.
#[inline]
fn check_uturn_pair(
    metric: &EuclideanMetric,
    p_left: &[f64],
    p_right: &[f64],
    rho: &[f64],
    v_a: &mut [f64],
    v_b: &mut [f64],
) -> bool {
    metric.velocity_into(p_left, v_a);
    if slice_dot(v_a, rho) <= 0.0 {
        return true;
    }
    metric.velocity_into(p_right, v_b);
    slice_dot(v_b, rho) <= 0.0
}

/// Stan 2.24 generalized subtree U-turn criterion checking full merged span plus
/// both cross-boundary sub-spans `(left, right.first)` and `(left.last, right)`.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "Zero-allocation scratch slices for Stan 2.24 U-turn check"
)]
fn check_merged_uturn(
    metric: &EuclideanMetric,
    left_first: &[f64],
    left_last: &[f64],
    left_rho: &[f64],
    right_first: &[f64],
    right_last: &[f64],
    right_rho: &[f64],
    rho_tmp: &mut [f64],
    v_a: &mut [f64],
    v_b: &mut [f64],
) -> bool {
    // 1. Full span: rho = left_rho + right_rho
    for ((rt, &lr), &rr) in rho_tmp
        .iter_mut()
        .zip(left_rho.iter())
        .zip(right_rho.iter())
    {
        *rt = lr + rr;
    }
    if check_uturn_pair(metric, left_first, right_last, rho_tmp, v_a, v_b) {
        return true;
    }
    // 2. Cross-span A: (left_first .. right_first) with rho = left_rho + right_first
    for ((rt, &lr), &rf) in rho_tmp
        .iter_mut()
        .zip(left_rho.iter())
        .zip(right_first.iter())
    {
        *rt = lr + rf;
    }
    if check_uturn_pair(metric, left_first, right_first, rho_tmp, v_a, v_b) {
        return true;
    }
    // 3. Cross-span B: (left_last .. right_last) with rho = left_last + right_rho
    for ((rt, &ll), &rr) in rho_tmp
        .iter_mut()
        .zip(left_last.iter())
        .zip(right_rho.iter())
    {
        *rt = ll + rr;
    }
    check_uturn_pair(metric, left_last, right_last, rho_tmp, v_a, v_b)
}

struct NutsTransitionStats {
    lp: f64,
    energy: f64,
    diverging: bool,
    tree_depth: usize,
    accept_stat: f64,
    n_leapfrog: usize,
}

/// Perform one dynamic multinomial NUTS transition updating `(q, lp, grad)` in place.
#[allow(
    clippy::too_many_arguments,
    reason = "Zero-allocation NUTS transition kernel"
)]
fn nuts_transition(
    eval: &mut dyn LogDensityEval,
    metric: &EuclideanMetric,
    q: &mut [f64],
    lp: &mut f64,
    grad: &mut [f64],
    eps: f64,
    max_treedepth: usize,
    max_delta_h: f64,
    ws: &mut NutsWorkspace,
    rng: &mut SoRng,
) -> NutsTransitionStats {
    let dim = q.len();
    metric.sample_momentum_into(rng, &mut ws.p_minus);
    ws.p_plus.copy_from_slice(&ws.p_minus);
    ws.q_minus.copy_from_slice(q);
    ws.q_plus.copy_from_slice(q);
    ws.g_minus.copy_from_slice(grad);
    ws.g_plus.copy_from_slice(grad);
    ws.rho_tree.copy_from_slice(&ws.p_minus);

    ws.q_prop.copy_from_slice(q);
    ws.g_prop.copy_from_slice(grad);
    let mut lp_prop = *lp;
    let h0 = -(*lp) + metric.kinetic_energy(&ws.p_minus, &mut ws.v_a);
    let mut energy_prop = h0;

    let mut log_sum_weight = 0.0_f64; // Initial point has weight exp(H0 - H0) = 1 => log_w = 0
    let mut alpha_sum = 0.0_f64;
    let mut n_alpha = 0usize;
    let mut n_leapfrog = 0usize;
    let mut tree_depth = 0usize;
    let mut diverging = false;

    for depth in 0..max_treedepth {
        let go_forward = rng.next_f64() >= 0.5;
        let signed_eps = if go_forward { eps } else { -eps };
        if go_forward {
            ws.q_cur.copy_from_slice(&ws.q_plus);
            ws.p_cur.copy_from_slice(&ws.p_plus);
            ws.g_cur.copy_from_slice(&ws.g_plus);
        } else {
            ws.q_cur.copy_from_slice(&ws.q_minus);
            ws.p_cur.copy_from_slice(&ws.p_minus);
            ws.g_cur.copy_from_slice(&ws.g_minus);
        }

        // Iteratively build a binary subtree of 2^depth leaves without recursion or allocations.
        let n_steps = 1usize << depth;
        let mut sub_log_weight = f64::NEG_INFINITY;
        let mut sub_lp_prop = lp_prop;
        let mut sub_energy_prop = h0;
        let mut sub_diverging = false;
        let mut sub_turning = false;

        for step in 0..n_steps {
            n_leapfrog += 1;
            let step_res = leapfrog_step(
                eval,
                metric,
                &mut ws.q_cur,
                &mut ws.p_cur,
                &mut ws.g_cur,
                &mut ws.v_a,
                signed_eps,
            );
            let Ok(lp_cur) = step_res else {
                sub_diverging = true;
                n_alpha += 1;
                break;
            };
            let h_cur = -lp_cur + metric.kinetic_energy(&ws.p_cur, &mut ws.v_a);
            let delta_h = h_cur - h0;
            if !h_cur.is_finite() || !delta_h.is_finite() || delta_h > max_delta_h {
                sub_diverging = true;
                n_alpha += 1;
                break;
            }

            let leaf_alpha = (-delta_h).exp().min(1.0);
            alpha_sum += leaf_alpha;
            n_alpha += 1;

            // Online multinomial reservoir sampling within the new subtree.
            let leaf_log_w = -delta_h;
            let next_sub_log_w = logaddexp(sub_log_weight, leaf_log_w);
            if sub_log_weight == f64::NEG_INFINITY
                || rng.next_f64().ln() < (leaf_log_w - next_sub_log_w)
            {
                ws.sub_q_prop.copy_from_slice(&ws.q_cur);
                ws.sub_g_prop.copy_from_slice(&ws.g_cur);
                sub_lp_prop = lp_cur;
                sub_energy_prop = h_cur;
            }
            sub_log_weight = next_sub_log_w;

            // Initialize leaf subtree summary.
            ws.cur_node.p_first.copy_from_slice(&ws.p_cur);
            ws.cur_node.p_last.copy_from_slice(&ws.p_cur);
            ws.cur_node.rho.copy_from_slice(&ws.p_cur);

            // Binary-carry merges corresponding to completed 2^lvl subtrees.
            let n_merges = step.trailing_ones() as usize;
            for lvl in 0..n_merges {
                let st = &ws.stack[lvl];
                let turned = if go_forward {
                    check_merged_uturn(
                        metric,
                        &st.p_first,
                        &st.p_last,
                        &st.rho,
                        &ws.cur_node.p_first,
                        &ws.cur_node.p_last,
                        &ws.cur_node.rho,
                        &mut ws.rho_tmp,
                        &mut ws.v_a,
                        &mut ws.v_b,
                    )
                } else {
                    check_merged_uturn(
                        metric,
                        &ws.cur_node.p_first,
                        &ws.cur_node.p_last,
                        &ws.cur_node.rho,
                        &st.p_first,
                        &st.p_last,
                        &st.rho,
                        &mut ws.rho_tmp,
                        &mut ws.v_a,
                        &mut ws.v_b,
                    )
                };
                if turned {
                    sub_turning = true;
                    break;
                }
                if go_forward {
                    ws.cur_node.p_first.copy_from_slice(&st.p_first);
                } else {
                    ws.cur_node.p_last.copy_from_slice(&st.p_last);
                }
                for (r, &sr) in ws.cur_node.rho.iter_mut().zip(st.rho.iter()) {
                    *r += sr;
                }
            }

            if sub_turning {
                break;
            }

            if step + 1 < n_steps {
                let slot = &mut ws.stack[n_merges];
                slot.p_first.copy_from_slice(&ws.cur_node.p_first);
                slot.p_last.copy_from_slice(&ws.cur_node.p_last);
                slot.rho.copy_from_slice(&ws.cur_node.rho);
            }
        }

        tree_depth = depth + 1;
        if sub_diverging {
            diverging = true;
            break;
        }
        if sub_turning {
            break;
        }

        // Biased progressive transition (Betancourt 2017 Eq. A.3.1): accept the
        // new subtree proposal with prob min(1, exp(sub_log_weight - log_sum_weight)).
        let accept_sub = (sub_log_weight - log_sum_weight).min(0.0);
        if rng.next_f64().ln() < accept_sub {
            ws.q_prop.copy_from_slice(&ws.sub_q_prop);
            ws.g_prop.copy_from_slice(&ws.sub_g_prop);
            lp_prop = sub_lp_prop;
            energy_prop = sub_energy_prop;
        }
        log_sum_weight = logaddexp(log_sum_weight, sub_log_weight);

        // Check full-tree + cross-subtree U-turn before accepting another doubling.
        let full_turned = if go_forward {
            check_merged_uturn(
                metric,
                &ws.p_minus,
                &ws.p_plus,
                &ws.rho_tree,
                &ws.cur_node.p_first,
                &ws.cur_node.p_last,
                &ws.cur_node.rho,
                &mut ws.rho_tmp,
                &mut ws.v_a,
                &mut ws.v_b,
            )
        } else {
            check_merged_uturn(
                metric,
                &ws.cur_node.p_first,
                &ws.cur_node.p_last,
                &ws.cur_node.rho,
                &ws.p_minus,
                &ws.p_plus,
                &ws.rho_tree,
                &mut ws.rho_tmp,
                &mut ws.v_a,
                &mut ws.v_b,
            )
        };

        // Advance active endpoint and integrated momentum.
        if go_forward {
            ws.q_plus.copy_from_slice(&ws.q_cur);
            ws.p_plus.copy_from_slice(&ws.p_cur);
            ws.g_plus.copy_from_slice(&ws.g_cur);
        } else {
            ws.q_minus.copy_from_slice(&ws.q_cur);
            ws.p_minus.copy_from_slice(&ws.p_cur);
            ws.g_minus.copy_from_slice(&ws.g_cur);
        }
        for i in 0..dim {
            ws.rho_tree[i] += ws.cur_node.rho[i];
        }

        if full_turned {
            break;
        }
    }

    q.copy_from_slice(&ws.q_prop);
    grad.copy_from_slice(&ws.g_prop);
    *lp = lp_prop;

    let accept_stat = if n_alpha > 0 {
        (alpha_sum / (n_alpha as f64)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    NutsTransitionStats {
        lp: lp_prop,
        energy: energy_prop,
        diverging,
        tree_depth,
        accept_stat,
        n_leapfrog,
    }
}

struct ChainOutput {
    draws: Vec<Vec<f64>>,
    unconstrained: Vec<Vec<f64>>,
    lp: Vec<f64>,
    energy: Vec<f64>,
    diverging: Vec<bool>,
    tree_depth: Vec<usize>,
    step_size: Vec<f64>,
    accept_stat: Vec<f64>,
    n_leapfrog: Vec<usize>,
}

fn assemble_inference_data<D: LogDensity + ?Sized>(
    target: &D,
    chains: Vec<ChainOutput>,
    n_warmup: usize,
    compute_log_lik: bool,
    seed: Option<u64>,
    sampler_name: &str,
) -> SoResult<InferenceData> {
    let n_chains = chains.len();
    let n_draws = chains.first().map_or(0, |c| c.draws.len());
    let mut draws = Vec::with_capacity(n_chains);
    let mut unconstrained_draws = Vec::with_capacity(n_chains);
    let mut lp = Vec::with_capacity(n_chains);
    let mut energy = Vec::with_capacity(n_chains);
    let mut diverging = Vec::with_capacity(n_chains);
    let mut tree_depth = Vec::with_capacity(n_chains);
    let mut step_size = Vec::with_capacity(n_chains);
    let mut accept_stat = Vec::with_capacity(n_chains);
    let mut n_leapfrog = Vec::with_capacity(n_chains);

    for ch in chains {
        draws.push(ch.draws);
        unconstrained_draws.push(ch.unconstrained);
        lp.push(ch.lp);
        energy.push(ch.energy);
        diverging.push(ch.diverging);
        tree_depth.push(ch.tree_depth);
        step_size.push(ch.step_size);
        accept_stat.push(ch.accept_stat);
        n_leapfrog.push(ch.n_leapfrog);
    }

    let log_likelihood = if compute_log_lik {
        target.pointwise_log_lik(&unconstrained_draws)?
    } else {
        None
    };

    InferenceData::from_parts(
        target.param_names(),
        target.dim(),
        n_chains,
        n_draws,
        n_warmup,
        draws,
        unconstrained_draws,
        SampleStats {
            lp,
            energy,
            diverging,
            tree_depth,
            step_size,
            accept_stat,
            n_leapfrog,
        },
        log_likelihood,
        seed,
        sampler_name,
    )
}

/// Sample from any differentiable [`LogDensity`] (including [`crate::CompiledBayesModel`])
/// using multi-chain Rayon-parallel dynamic multinomial NUTS.
///
/// # Errors
///
/// Returns validation errors for invalid `config` or numerical instability if
/// initialization fails.
pub fn sample_nuts<D: LogDensity + ?Sized>(
    target: &D,
    config: &NutsConfig,
) -> SoResult<InferenceData> {
    let dim = target.dim();
    config.validate(dim)?;

    let streams = SoRng::seed(config.seed).split_streams(config.n_chains);
    let windows = stan_slow_windows(config.n_warmup, config.mass_matrix);

    let chains: SoResult<Vec<ChainOutput>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let mut eval = target.make_evaluator();
            let (mut q, mut lp, mut grad) = initialize_chain_point(
                eval.as_mut(),
                dim,
                config.init.as_deref(),
                config.init_radius,
                true,
                &mut rng,
            )?;

            let mut metric = EuclideanMetric::unit(dim);
            let init_eps = match config.init_step_size {
                Some(e) => e,
                None => find_reasonable_epsilon(eval.as_mut(), &metric, &q, lp, &grad, &mut rng),
            };
            let mut eps = init_eps;
            let mut da = DualAveraging::new(eps, config.target_accept);
            let mut welford = WelfordCov::new(dim, config.mass_matrix == MassMatrixKind::Dense);
            let mut ws = NutsWorkspace::new(dim, config.max_treedepth);
            let mut win_idx = 0usize;

            for iter in 0..config.n_warmup {
                let stats = nuts_transition(
                    eval.as_mut(),
                    &metric,
                    &mut q,
                    &mut lp,
                    &mut grad,
                    eps,
                    config.max_treedepth,
                    config.max_delta_h,
                    &mut ws,
                    &mut rng,
                );
                eps = da.update(stats.accept_stat);

                if let Some(&(w_start, w_end)) = windows.get(win_idx) {
                    if iter >= w_start && iter < w_end {
                        welford.add_sample(&q);
                    }
                    if iter + 1 == w_end {
                        match config.mass_matrix {
                            MassMatrixKind::Diagonal => {
                                if let Some(var) = welford.regularized_var() {
                                    metric = EuclideanMetric::from_diagonal_var(&var);
                                }
                            }
                            MassMatrixKind::Dense => {
                                if let Some(cov) = welford.regularized_cov() {
                                    metric = EuclideanMetric::from_dense_cov(cov)?;
                                }
                            }
                            MassMatrixKind::Unit => {}
                        }
                        welford.reset();
                        eps = find_reasonable_epsilon(
                            eval.as_mut(),
                            &metric,
                            &q,
                            lp,
                            &grad,
                            &mut rng,
                        );
                        da.reset(eps);
                        win_idx += 1;
                    }
                }
            }

            let fixed_eps = if config.n_warmup > 0 {
                da.final_step_size()
            } else {
                init_eps
            };

            let mut draws = Vec::with_capacity(config.n_draws);
            let mut unconstrained = Vec::with_capacity(config.n_draws);
            let mut lps = Vec::with_capacity(config.n_draws);
            let mut energies = Vec::with_capacity(config.n_draws);
            let mut divergings = Vec::with_capacity(config.n_draws);
            let mut depths = Vec::with_capacity(config.n_draws);
            let mut step_sizes = Vec::with_capacity(config.n_draws);
            let mut accept_stats = Vec::with_capacity(config.n_draws);
            let mut n_leapfrogs = Vec::with_capacity(config.n_draws);

            for _ in 0..config.n_draws {
                let stats = nuts_transition(
                    eval.as_mut(),
                    &metric,
                    &mut q,
                    &mut lp,
                    &mut grad,
                    fixed_eps,
                    config.max_treedepth,
                    config.max_delta_h,
                    &mut ws,
                    &mut rng,
                );
                draws.push(target.constrain(&q)?);
                unconstrained.push(q.clone());
                lps.push(stats.lp);
                energies.push(stats.energy);
                divergings.push(stats.diverging);
                depths.push(stats.tree_depth);
                step_sizes.push(fixed_eps);
                accept_stats.push(stats.accept_stat);
                n_leapfrogs.push(stats.n_leapfrog);
            }

            Ok(ChainOutput {
                draws,
                unconstrained,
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

    assemble_inference_data(
        target,
        chains?,
        config.n_warmup,
        config.compute_log_lik,
        Some(config.seed),
        "nuts",
    )
}

// =============================================================================
// 2. Static Euclidean HMC
// =============================================================================

/// Sample from any differentiable [`LogDensity`] using static Euclidean HMC with
/// Nesterov dual-averaging step-size adaptation and Stan windowed mass-matrix adaptation.
///
/// # Errors
///
/// Returns validation errors for invalid configuration or initialization failure.
pub fn sample_hmc<D: LogDensity + ?Sized>(
    target: &D,
    config: &HmcConfig,
) -> SoResult<InferenceData> {
    let dim = target.dim();
    if dim == 0 || config.n_chains == 0 || config.n_draws == 0 || config.n_leapfrog == 0 {
        return Err(SoError::InvalidInput(
            "HmcConfig requires dim >= 1, n_chains >= 1, n_draws >= 1, n_leapfrog >= 1".to_owned(),
        ));
    }
    if !config.target_accept.is_finite() || !(0.05..=0.999).contains(&config.target_accept) {
        return Err(SoError::InvalidInput(format!(
            "HmcConfig::target_accept must lie in [0.05, 0.999], got {}",
            config.target_accept
        )));
    }
    validate_positive("max_delta_h", config.max_delta_h)?;
    if let Some(e) = config.init_step_size {
        validate_positive("init_step_size", e)?;
    }

    let streams = SoRng::seed(config.seed).split_streams(config.n_chains);
    let windows = stan_slow_windows(config.n_warmup, config.mass_matrix);

    let chains: SoResult<Vec<ChainOutput>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let mut eval = target.make_evaluator();
            let (mut q, mut lp, mut grad) = initialize_chain_point(
                eval.as_mut(),
                dim,
                config.init.as_deref(),
                config.init_radius,
                true,
                &mut rng,
            )?;

            let mut metric = EuclideanMetric::unit(dim);
            let init_eps = match config.init_step_size {
                Some(e) => e,
                None => find_reasonable_epsilon(eval.as_mut(), &metric, &q, lp, &grad, &mut rng),
            };
            let mut eps = init_eps;
            let mut da = DualAveraging::new(eps, config.target_accept);
            let mut welford = WelfordCov::new(dim, config.mass_matrix == MassMatrixKind::Dense);
            let mut win_idx = 0usize;

            let mut p = vec![0.0_f64; dim];
            let mut q_prop = vec![0.0_f64; dim];
            let mut g_prop = vec![0.0_f64; dim];
            let mut v_scratch = vec![0.0_f64; dim];

            let mut step_once = |ev: &mut dyn LogDensityEval,
                                 cur_eps: f64,
                                 q_st: &mut [f64],
                                 lp_st: &mut f64,
                                 g_st: &mut [f64],
                                 met: &EuclideanMetric,
                                 r: &mut SoRng|
             -> (f64, bool, f64) {
                met.sample_momentum_into(r, &mut p);
                let h0 = -(*lp_st) + met.kinetic_energy(&p, &mut v_scratch);
                q_prop.copy_from_slice(q_st);
                g_prop.copy_from_slice(g_st);

                let mut lp_prop = *lp_st;
                let mut div = false;
                for _ in 0..config.n_leapfrog {
                    match leapfrog_step(
                        ev,
                        met,
                        &mut q_prop,
                        &mut p,
                        &mut g_prop,
                        &mut v_scratch,
                        cur_eps,
                    ) {
                        Ok(val) => lp_prop = val,
                        Err(_) => {
                            div = true;
                            break;
                        }
                    }
                }
                if div {
                    return (h0, true, 0.0);
                }
                let h1 = -lp_prop + met.kinetic_energy(&p, &mut v_scratch);
                let delta_h = h1 - h0;
                if !h1.is_finite() || !delta_h.is_finite() || delta_h > config.max_delta_h {
                    return (h0, true, 0.0);
                }
                let log_acc = (-delta_h).min(0.0);
                let acc_prob = log_acc.exp();
                if r.next_f64().ln() < log_acc {
                    q_st.copy_from_slice(&q_prop);
                    g_st.copy_from_slice(&g_prop);
                    *lp_st = lp_prop;
                    (h1, false, acc_prob)
                } else {
                    (h0, false, acc_prob)
                }
            };

            for iter in 0..config.n_warmup {
                let (_, _, acc) = step_once(
                    eval.as_mut(),
                    eps,
                    &mut q,
                    &mut lp,
                    &mut grad,
                    &metric,
                    &mut rng,
                );
                eps = da.update(acc);
                if let Some(&(w_start, w_end)) = windows.get(win_idx) {
                    if iter >= w_start && iter < w_end {
                        welford.add_sample(&q);
                    }
                    if iter + 1 == w_end {
                        match config.mass_matrix {
                            MassMatrixKind::Diagonal => {
                                if let Some(var) = welford.regularized_var() {
                                    metric = EuclideanMetric::from_diagonal_var(&var);
                                }
                            }
                            MassMatrixKind::Dense => {
                                if let Some(cov) = welford.regularized_cov() {
                                    metric = EuclideanMetric::from_dense_cov(cov)?;
                                }
                            }
                            MassMatrixKind::Unit => {}
                        }
                        welford.reset();
                        eps = find_reasonable_epsilon(
                            eval.as_mut(),
                            &metric,
                            &q,
                            lp,
                            &grad,
                            &mut rng,
                        );
                        da.reset(eps);
                        win_idx += 1;
                    }
                }
            }

            let fixed_eps = if config.n_warmup > 0 {
                da.final_step_size()
            } else {
                init_eps
            };

            let mut draws = Vec::with_capacity(config.n_draws);
            let mut unconstrained = Vec::with_capacity(config.n_draws);
            let mut lps = Vec::with_capacity(config.n_draws);
            let mut energies = Vec::with_capacity(config.n_draws);
            let mut divergings = Vec::with_capacity(config.n_draws);
            let mut depths = Vec::with_capacity(config.n_draws);
            let mut step_sizes = Vec::with_capacity(config.n_draws);
            let mut accept_stats = Vec::with_capacity(config.n_draws);
            let mut n_leapfrogs = Vec::with_capacity(config.n_draws);

            for _ in 0..config.n_draws {
                let (energy, div, acc) = step_once(
                    eval.as_mut(),
                    fixed_eps,
                    &mut q,
                    &mut lp,
                    &mut grad,
                    &metric,
                    &mut rng,
                );
                draws.push(target.constrain(&q)?);
                unconstrained.push(q.clone());
                lps.push(lp);
                energies.push(energy);
                divergings.push(div);
                depths.push(0);
                step_sizes.push(fixed_eps);
                accept_stats.push(acc);
                n_leapfrogs.push(config.n_leapfrog);
            }

            Ok(ChainOutput {
                draws,
                unconstrained,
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

    assemble_inference_data(
        target,
        chains?,
        config.n_warmup,
        config.compute_log_lik,
        Some(config.seed),
        "hmc",
    )
}

// =============================================================================
// 3. Neal (2003) Univariate Coordinate-Wise Slice Sampler (Gradient-Free)
// =============================================================================

/// Sample from any [`LogDensity`] without gradients using Neal (2003)
/// coordinate-wise slice sampling with stepping-out and shrinkage.
///
/// # Errors
///
/// Returns validation errors for invalid configuration or initialization failure.
pub fn sample_slice<D: LogDensity + ?Sized>(
    target: &D,
    config: &SliceConfig,
) -> SoResult<InferenceData> {
    let dim = target.dim();
    if dim == 0 || config.n_chains == 0 || config.n_draws == 0 {
        return Err(SoError::InvalidInput(
            "SliceConfig requires dim >= 1, n_chains >= 1, n_draws >= 1".to_owned(),
        ));
    }
    validate_positive("initial_width", config.initial_width)?;

    let streams = SoRng::seed(config.seed).split_streams(config.n_chains);
    let chains: SoResult<Vec<ChainOutput>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let mut eval = target.make_evaluator();
            let (mut z, mut lp, _) = initialize_chain_point(
                eval.as_mut(),
                dim,
                config.init.as_deref(),
                config.init_radius,
                false,
                &mut rng,
            )?;

            let mut widths = vec![config.initial_width; dim];
            let mut order: Vec<usize> = (0..dim).collect();
            let total_iters = config.n_warmup + config.n_draws;

            let mut draws = Vec::with_capacity(config.n_draws);
            let mut unconstrained = Vec::with_capacity(config.n_draws);
            let mut lps = Vec::with_capacity(config.n_draws);
            let mut energies = Vec::with_capacity(config.n_draws);
            let mut divergings = Vec::with_capacity(config.n_draws);
            let mut depths = Vec::with_capacity(config.n_draws);
            let mut step_sizes = Vec::with_capacity(config.n_draws);
            let mut accept_stats = Vec::with_capacity(config.n_draws);
            let mut n_evals_vec = Vec::with_capacity(config.n_draws);

            for iter in 0..total_iters {
                rng.shuffle(&mut order);
                let mut sweep_evals = 0usize;

                for &coord in &order {
                    let x0 = z[coord];
                    let w = widths[coord];
                    let log_y = lp - rng.standard_exponential();

                    // Randomly position initial bracket [left, right] of width w around x0.
                    let u = rng.next_f64();
                    let mut left = x0 - u * w;
                    let mut right = left + w;

                    // Stepping-out procedure (Neal 2003, Figure 3).
                    let m = config.max_stepping_out;
                    let mut j = (rng.next_f64() * (m as f64)).floor() as usize;
                    let mut k = m.saturating_sub(1).saturating_sub(j);

                    while j > 0 {
                        z[coord] = left;
                        sweep_evals += 1;
                        let Ok(lp_l) = eval.eval_logp(&z) else {
                            break;
                        };
                        if !lp_l.is_finite() || lp_l <= log_y {
                            break;
                        }
                        left -= w;
                        j -= 1;
                    }

                    while k > 0 {
                        z[coord] = right;
                        sweep_evals += 1;
                        let Ok(lp_r) = eval.eval_logp(&z) else {
                            break;
                        };
                        if !lp_r.is_finite() || lp_r <= log_y {
                            break;
                        }
                        right += w;
                        k -= 1;
                    }

                    // Shrinkage procedure (Neal 2003, Figure 5).
                    let mut accepted_x = x0;
                    let mut accepted_lp = lp;
                    for _ in 0..200 {
                        let x_prop = left + rng.next_f64() * (right - left);
                        z[coord] = x_prop;
                        sweep_evals += 1;
                        if let Ok(lp_prop) = eval.eval_logp(&z)
                            && lp_prop.is_finite()
                            && lp_prop >= log_y
                        {
                            accepted_x = x_prop;
                            accepted_lp = lp_prop;
                            break;
                        }
                        if x_prop < x0 {
                            left = x_prop;
                        } else {
                            right = x_prop;
                        }
                        if (right - left).abs() <= 1e-14 * x0.abs().max(1.0) {
                            break;
                        }
                    }

                    z[coord] = accepted_x;
                    lp = accepted_lp;

                    // Light width adaptation strictly during warmup (frozen during sampling).
                    if iter < config.n_warmup {
                        let step_dist = (accepted_x - x0).abs();
                        if step_dist > 0.0 {
                            widths[coord] =
                                (0.9 * widths[coord] + 0.2 * step_dist).clamp(1e-5, 1e4);
                        }
                    }
                }

                if iter >= config.n_warmup {
                    let mean_w = widths.iter().sum::<f64>() / (dim as f64);
                    draws.push(target.constrain(&z)?);
                    unconstrained.push(z.clone());
                    lps.push(lp);
                    energies.push(-lp);
                    divergings.push(false);
                    depths.push(0);
                    step_sizes.push(mean_w);
                    accept_stats.push(1.0);
                    n_evals_vec.push(sweep_evals);
                }
            }

            Ok(ChainOutput {
                draws,
                unconstrained,
                lp: lps,
                energy: energies,
                diverging: divergings,
                tree_depth: depths,
                step_size: step_sizes,
                accept_stat: accept_stats,
                n_leapfrog: n_evals_vec,
            })
        })
        .collect();

    assemble_inference_data(
        target,
        chains?,
        config.n_warmup,
        config.compute_log_lik,
        Some(config.seed),
        "slice",
    )
}

// =============================================================================
// 4. Haario–Saksman–Tamminen (2001) Adaptive Random-Walk Metropolis-Hastings
// =============================================================================

/// Sample from any [`LogDensity`] without gradients using Haario–Saksman–Tamminen (2001)
/// adaptive Random-Walk Metropolis-Hastings (covariance scaled by $2.38^2 / d$, frozen
/// after warmup to preserve exact stationarity).
///
/// # Errors
///
/// Returns validation errors for invalid configuration or initialization failure.
pub fn sample_metropolis<D: LogDensity + ?Sized>(
    target: &D,
    config: &MetropolisConfig,
) -> SoResult<InferenceData> {
    let dim = target.dim();
    if dim == 0 || config.n_chains == 0 || config.n_draws == 0 {
        return Err(SoError::InvalidInput(
            "MetropolisConfig requires dim >= 1, n_chains >= 1, n_draws >= 1".to_owned(),
        ));
    }
    validate_positive("initial_scale", config.initial_scale)?;
    if !config.target_accept.is_finite() || !(0.05..=0.95).contains(&config.target_accept) {
        return Err(SoError::InvalidInput(format!(
            "MetropolisConfig::target_accept must lie in [0.05, 0.95], got {}",
            config.target_accept
        )));
    }

    let streams = SoRng::seed(config.seed).split_streams(config.n_chains);
    let optimal_factor = 2.38_f64 / (dim as f64).sqrt();
    let target_acc = if dim == 1 && (config.target_accept - 0.234).abs() < 1e-12 {
        0.44
    } else {
        config.target_accept
    };

    let chains: SoResult<Vec<ChainOutput>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let mut eval = target.make_evaluator();
            let (mut z, mut lp, _) = initialize_chain_point(
                eval.as_mut(),
                dim,
                config.init.as_deref(),
                config.init_radius,
                false,
                &mut rng,
            )?;

            let mut chol_l = Mat::<f64>::identity(dim, dim);
            let mut log_scale = config.initial_scale.ln();
            let mut welford = WelfordCov::new(dim, true);
            let mut z_prop = vec![0.0_f64; dim];
            let mut xi = vec![0.0_f64; dim];
            let adapt_interval = (dim * 10).clamp(25, 100);

            let total_iters = config.n_warmup + config.n_draws;
            let mut draws = Vec::with_capacity(config.n_draws);
            let mut unconstrained = Vec::with_capacity(config.n_draws);
            let mut lps = Vec::with_capacity(config.n_draws);
            let mut energies = Vec::with_capacity(config.n_draws);
            let mut divergings = Vec::with_capacity(config.n_draws);
            let mut depths = Vec::with_capacity(config.n_draws);
            let mut step_sizes = Vec::with_capacity(config.n_draws);
            let mut accept_stats = Vec::with_capacity(config.n_draws);
            let mut n_evals_vec = Vec::with_capacity(config.n_draws);

            for iter in 0..total_iters {
                let scale = log_scale.exp();
                for x in &mut xi {
                    *x = rng.standard_normal();
                }
                for i in 0..dim {
                    let mut delta = 0.0_f64;
                    for (j, &xj) in xi.iter().enumerate().take(i + 1) {
                        delta += chol_l[(i, j)] * xj;
                    }
                    z_prop[i] = z[i] + scale * delta;
                }

                let (acc_prob, accepted) = match eval.eval_logp(&z_prop) {
                    Ok(lp_prop) if lp_prop.is_finite() => {
                        let log_a = (lp_prop - lp).min(0.0);
                        let p = log_a.exp();
                        if rng.next_f64().ln() < log_a {
                            z.copy_from_slice(&z_prop);
                            lp = lp_prop;
                            (p, true)
                        } else {
                            (p, false)
                        }
                    }
                    _ => (0.0, false),
                };

                if iter < config.n_warmup {
                    welford.add_sample(&z);
                    let gamma = ((iter + 1) as f64).powf(-0.6);
                    log_scale = (log_scale + gamma * (acc_prob - target_acc))
                        .clamp(1e-6_f64.ln(), 1e3_f64.ln());

                    if iter >= 2 * dim + 20
                        && (iter + 1).is_multiple_of(adapt_interval)
                        && let Some(mut cov) = welford.regularized_cov()
                    {
                        for i in 0..dim {
                            cov[(i, i)] += 1e-6;
                        }
                        if let Ok(ch) = CholeskySolver::factor(cov.as_ref()) {
                            let l = ch.lower_factor();
                            for i in 0..dim {
                                for j in 0..=i {
                                    chol_l[(i, j)] = l[(i, j)] * optimal_factor;
                                }
                            }
                            // Reset global multiplier near 1.0 once Cholesky carries 2.38/sqrt(d).
                            if iter < adapt_interval * 2 {
                                log_scale = 0.0;
                            }
                        }
                    }
                } else {
                    let _ = accepted;
                    draws.push(target.constrain(&z)?);
                    unconstrained.push(z.clone());
                    lps.push(lp);
                    energies.push(-lp);
                    divergings.push(false);
                    depths.push(0);
                    step_sizes.push(scale);
                    accept_stats.push(acc_prob);
                    n_evals_vec.push(1);
                }
            }

            Ok(ChainOutput {
                draws,
                unconstrained,
                lp: lps,
                energy: energies,
                diverging: divergings,
                tree_depth: depths,
                step_size: step_sizes,
                accept_stat: accept_stats,
                n_leapfrog: n_evals_vec,
            })
        })
        .collect();

    assemble_inference_data(
        target,
        chains?,
        config.n_warmup,
        config.compute_log_lik,
        Some(config.seed),
        "metropolis",
    )
}
