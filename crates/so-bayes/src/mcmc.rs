//! Pure-Rust Hamiltonian & derivative-free MCMC samplers for StatOxide:
//!
//! - [`sample_nuts`]: Iterative (non-recursive) dynamic multinomial No-U-Turn Sampler
//!   (Hoffman & Gelman 2014; Betancourt 2017; Stan 2.24 generalized subtree U-turn
//!   criterion), with Nesterov dual-averaging step-size adaptation and windowed
//!   mass-matrix adaptation (`Unit`, `Diagonal`, `Dense`, `FisherDiag`, `LowRank`).
//! - [`sample_walnuts`]: Within-Orbit Adaptive Leapfrog NUTS (Bou-Rabee, Carpenter,
//!   Kleppe & Liu 2024) using an exact $C^\infty$ randomized dyadic micro-step kernel
//!   with zero-overhead $\ell = 0$ fast path and telescoping multinomial log-weights.
//! - [`sample_mclmc`]: Unadjusted Microcanonical Langevin Monte Carlo (Robnik, De Luca,
//!   Silverstein & Seljak 2023) with exact $c = d - 1$ Sundman measure ($d \ge 2$),
//!   overflow-free cancellation-free isokinetic ESH kick, and `eevpd` safety refusal.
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
use so_linalg::{
    CholeskySolver, Mat, Par, PrevalidatedMat, SvdSolver, SymEigSolver, Workspace, mat_mul_with_par,
};
use so_special::logaddexp;

use crate::model::{LogDensity, LogDensityEval};

// =============================================================================
// Unified Posterior Output Structures
// =============================================================================

/// Per-chain, per-draw sampler diagnostics matching `ArviZ` `sample_stats`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleStats {
    /// Target unconstrained log-posterior $\ln p(z)$ at each accepted draw (`[chain][draw]`).
    ///
    /// Note: [`crate::vi::fit_laplace`] records the exact Laplace quadratic log-posterior
    /// $\ln p(\hat{z}) - \frac{1}{2}(z - \hat{z})^\top (-H(\hat{z})) (z - \hat{z})$
    /// (algebraically identical to $\ln p(z)$ on Gaussian targets) rather than re-evaluating
    /// the full target log-density on every Gaussian draw.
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

/// Explicit diagnostic record for unadjusted Microcanonical Langevin Monte Carlo
/// ([`sample_mclmc`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MclmcDiagnostics {
    /// Always `true`: MCLMC is an unadjusted kinetic sampler with $O(\epsilon^2)$
    /// discretization bias and no Metropolis–Hastings acceptance step.
    pub unadjusted: bool,
    /// Post-warmup energy error variance per dimension ($\operatorname{Var}(\Delta E) / d$)
    /// measured independently on each chain.
    pub eevpd: Vec<f64>,
    /// Adapted momentum decoherence length $L$ per chain.
    pub l_adapted: Vec<f64>,
    /// Adapted integration step size $\epsilon$ per chain.
    pub step_size: Vec<f64>,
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
    #[serde(default)]
    mclmc_diagnostics: Option<MclmcDiagnostics>,
}

impl TryFrom<InferenceDataWire> for InferenceData {
    type Error = String;

    fn try_from(wire: InferenceDataWire) -> Result<Self, Self::Error> {
        let mut idata = Self::from_parts(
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
        .map_err(|e| e.to_string())?;
        idata.mclmc_diagnostics = wire.mclmc_diagnostics;
        Ok(idata)
    }
}

/// Unified posterior inference container holding constrained draws, unconstrained draws,
/// contiguous parameter-major draw buffers, sampler statistics, optional pointwise
/// log-likelihoods for PSIS-LOO / WAIC, optional MCLMC diagnostics, and a nominal
/// [`PosteriorDrawPlan`] enforcing joint cross-parameter pairing identity.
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
    /// Explicit unadjusted-sampler diagnostics when generated by [`sample_mclmc`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mclmc_diagnostics: Option<MclmcDiagnostics>,
    /// Contiguous parameter-major constrained draws `[param][chain][draw]`
    /// (stride `n_chains * n_draws` per parameter) for zero-copy matrix diagnostics and Arrow export.
    #[serde(skip)]
    param_major_draws: Vec<f64>,
    /// Contiguous parameter-major unconstrained draws `[coord][chain][draw]`.
    #[serde(skip)]
    param_major_unconstrained: Vec<f64>,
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
        let stride = n_chains * n_draws;
        let mut param_major_draws = vec![0.0_f64; n_params * stride];
        for (c, chain) in draws.iter().enumerate() {
            for (d, row) in chain.iter().enumerate() {
                let offset = c * n_draws + d;
                for (p, &val) in row.iter().enumerate() {
                    param_major_draws[p * stride + offset] = val;
                }
            }
        }
        let mut param_major_unconstrained = vec![0.0_f64; unconstrained_dim * stride];
        if unconstrained_draws.len() == n_chains {
            for (c, chain) in unconstrained_draws.iter().enumerate() {
                if chain.len() == n_draws {
                    for (d, row) in chain.iter().enumerate() {
                        if row.len() == unconstrained_dim {
                            let offset = c * n_draws + d;
                            for (u, &val) in row.iter().enumerate() {
                                param_major_unconstrained[u * stride + offset] = val;
                            }
                        }
                    }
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
            mclmc_diagnostics: None,
            param_major_draws,
            param_major_unconstrained,
            plan,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal columnar constructor avoiding nested per-draw allocations during MCMC"
    )]
    pub(crate) fn from_columnar(
        param_names: Vec<String>,
        unconstrained_dim: usize,
        n_chains: usize,
        n_draws: usize,
        n_warmup: usize,
        param_major_draws: Vec<f64>,
        param_major_unconstrained: Vec<f64>,
        sample_stats: SampleStats,
        log_likelihood: Option<Vec<Vec<Vec<f64>>>>,
        mclmc_diagnostics: Option<MclmcDiagnostics>,
        seed: Option<u64>,
        sampler_name: &str,
    ) -> SoResult<Self> {
        let n_params = param_names.len();
        let stride = n_chains * n_draws;
        if param_major_draws.len() != n_params * stride {
            return Err(SoError::DimensionMismatch {
                context: "InferenceData columnar param_major_draws length".to_owned(),
                expected: n_params * stride,
                actual: param_major_draws.len(),
            });
        }
        if param_major_unconstrained.len() != unconstrained_dim * stride {
            return Err(SoError::DimensionMismatch {
                context: "InferenceData columnar param_major_unconstrained length".to_owned(),
                expected: unconstrained_dim * stride,
                actual: param_major_unconstrained.len(),
            });
        }

        let mut draws = Vec::with_capacity(n_chains);
        let mut unconstrained_draws = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            let mut chain_d = Vec::with_capacity(n_draws);
            let mut chain_u = Vec::with_capacity(n_draws);
            for d in 0..n_draws {
                let offset = c * n_draws + d;
                let mut row_d = Vec::with_capacity(n_params);
                for p in 0..n_params {
                    row_d.push(param_major_draws[p * stride + offset]);
                }
                chain_d.push(row_d);
                let mut row_u = Vec::with_capacity(unconstrained_dim);
                for u in 0..unconstrained_dim {
                    row_u.push(param_major_unconstrained[u * stride + offset]);
                }
                chain_u.push(row_u);
            }
            draws.push(chain_d);
            unconstrained_draws.push(chain_u);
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
            mclmc_diagnostics,
            param_major_draws,
            param_major_unconstrained,
            plan,
        })
    }

    /// Borrow the zero-copy contiguous `(n_chains, n_draws)` row-major slice for
    /// parameter `name` from parameter-major storage.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is not present.
    pub fn param_slice(&self, name: &str) -> SoResult<&[f64]> {
        let idx = self
            .param_index(name)
            .ok_or_else(|| SoError::InvalidInput(format!("unknown parameter `{name}`")))?;
        self.param_slice_at(idx)
    }

    /// Borrow the zero-copy contiguous `(n_chains, n_draws)` row-major slice for
    /// parameter index `idx` from parameter-major storage.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `idx >= self.param_names.len()`.
    pub fn param_slice_at(&self, idx: usize) -> SoResult<&[f64]> {
        let n_params = self.param_names.len();
        if idx >= n_params {
            return Err(SoError::DimensionMismatch {
                context: "InferenceData::param_slice_at index".to_owned(),
                expected: n_params,
                actual: idx + 1,
            });
        }
        let stride = self.n_chains * self.n_draws;
        let start = idx * stride;
        Ok(&self.param_major_draws[start..start + stride])
    }

    /// Borrow the full contiguous parameter-major constrained draw buffer
    /// laid out as `[param][chain][draw]`.
    #[inline]
    #[must_use]
    pub fn param_major_draws(&self) -> &[f64] {
        &self.param_major_draws
    }

    /// Borrow the full contiguous parameter-major unconstrained draw buffer
    /// laid out as `[coord][chain][draw]`.
    #[inline]
    #[must_use]
    pub fn param_major_unconstrained(&self) -> &[f64] {
        &self.param_major_unconstrained
    }

    /// Borrow explicit unadjusted MCLMC diagnostics when present.
    #[inline]
    #[must_use]
    pub fn mclmc_diagnostics(&self) -> Option<&MclmcDiagnostics> {
        self.mclmc_diagnostics.as_ref()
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

/// Euclidean kinetic-energy metric $M^{-1}$ adapted during warmup in NUTS/HMC/WALNUTS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MassMatrixKind {
    /// Identity metric $M^{-1} = I_d$ (no metric adaptation).
    Unit,
    /// Sample-only Stan Welford diagonal metric $M^{-1} = \operatorname{diag}(\widehat{\operatorname{Var}}(z_i))$
    /// with shrinkage regularization.
    Diagonal,
    /// Sample-only Stan Welford dense covariance metric $M^{-1} = \widehat{\operatorname{Cov}}(z)$
    /// factored via Cholesky with shrinkage regularization.
    Dense,
    /// Score-informed Fisher-divergence diagonal metric
    /// $M^{-1}_{jj} = \sqrt{\widehat{\operatorname{Var}}(z_j) / \widehat{\operatorname{Var}}(g_j)}$
    /// with coordinate-wise scale-equivariant Cauchy–Schwarz stabilization.
    FisherDiag,
    /// Score-informed low-rank + diagonal Riemannian Fisher metric
    /// $M^{-1} = D^{1/2}(I_d + U \operatorname{diag}(\gamma) U^\top) D^{1/2}$
    /// computed in $O(d m^2)$ without $O(d^3)$ dense operations.
    LowRank {
        /// Maximum number of low-rank eigen-directions retained (e.g. `20`).
        max_rank: usize,
    },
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
    /// Euclidean mass-matrix structure (default [`MassMatrixKind::FisherDiag`]).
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
            mass_matrix: MassMatrixKind::FisherDiag,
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
    /// Euclidean metric adaptation kind (default [`MassMatrixKind::FisherDiag`]).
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
            mass_matrix: MassMatrixKind::FisherDiag,
            init_step_size: None,
            init: None,
            init_radius: 1.0,
            compute_log_lik: true,
            seed: 42,
        }
    }
}

/// Configuration for Within-Orbit Adaptive Leapfrog NUTS ([`sample_walnuts`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WalnutsConfig {
    /// Number of independent parallel chains (default `4`).
    pub n_chains: usize,
    /// Number of warmup / adaptation iterations per chain (default `500`).
    pub n_warmup: usize,
    /// Number of post-warmup draws per chain (default `500`).
    pub n_draws: usize,
    /// Target macro-step acceptance rate $\delta \in (0, 1)$ for dual averaging (default `0.80`).
    pub target_accept: f64,
    /// Maximum binary tree depth $D_{\max}$ (default `10`).
    pub max_treedepth: usize,
    /// Maximum Hamiltonian error $\Delta H$ before flagging a divergence (default `1000.0`).
    pub max_delta_h: f64,
    /// Maximum dyadic micro-step halving level $L_{\max}$ ($2^{L_{\max}}$ micro-steps, default `8`).
    pub max_halving_level: usize,
    /// Smooth stopping energy tolerance $\tau_{\text{micro}} > 0$ (default `0.25`).
    pub micro_energy_tol: f64,
    /// Maximum smooth stopping probability $p_{\max} \in (0, 1)$ (default `0.85`).
    pub max_stop_prob: f64,
    /// Euclidean mass-matrix structure (default [`MassMatrixKind::FisherDiag`]).
    pub mass_matrix: MassMatrixKind,
    /// Optional fixed initial macro step size; `None` runs `find_reasonable_epsilon`.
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

impl Default for WalnutsConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 500,
            n_draws: 500,
            target_accept: 0.80,
            max_treedepth: 10,
            max_delta_h: 1000.0,
            max_halving_level: 8,
            micro_energy_tol: 0.25,
            max_stop_prob: 0.85,
            mass_matrix: MassMatrixKind::FisherDiag,
            init_step_size: None,
            init: None,
            init_radius: 1.0,
            compute_log_lik: true,
            seed: 42,
        }
    }
}

impl WalnutsConfig {
    /// Validate WALNUTS configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
    /// [`SoError::NonFiniteInput`] on invalid settings.
    pub fn validate(&self, dim: usize) -> SoResult<()> {
        if dim == 0 {
            return Err(SoError::InvalidInput(
                "target dimension must be at least 1".to_owned(),
            ));
        }
        if self.n_chains == 0 || self.n_draws == 0 {
            return Err(SoError::InvalidInput(
                "WalnutsConfig requires n_chains >= 1 and n_draws >= 1".to_owned(),
            ));
        }
        if !self.target_accept.is_finite() || !(0.05..=0.999).contains(&self.target_accept) {
            return Err(SoError::InvalidInput(format!(
                "WalnutsConfig::target_accept must lie in [0.05, 0.999], got {}",
                self.target_accept
            )));
        }
        if self.max_treedepth == 0 || self.max_treedepth > 14 {
            return Err(SoError::InvalidInput(format!(
                "WalnutsConfig::max_treedepth must lie in 1..=14, got {}",
                self.max_treedepth
            )));
        }
        if self.max_halving_level > 12 {
            return Err(SoError::InvalidInput(format!(
                "WalnutsConfig::max_halving_level must lie in 0..=12, got {}",
                self.max_halving_level
            )));
        }
        validate_positive("max_delta_h", self.max_delta_h)?;
        validate_positive("micro_energy_tol", self.micro_energy_tol)?;
        if !self.max_stop_prob.is_finite()
            || !(0.0 < self.max_stop_prob && self.max_stop_prob < 1.0)
        {
            return Err(SoError::InvalidInput(format!(
                "WalnutsConfig::max_stop_prob must lie strictly in (0, 1), got {}",
                self.max_stop_prob
            )));
        }
        if let Some(eps) = self.init_step_size {
            validate_positive("init_step_size", eps)?;
        }
        if !self.init_radius.is_finite() || self.init_radius < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "WalnutsConfig::init_radius must be finite and non-negative, got {}",
                self.init_radius
            )));
        }
        if let Some(ref z0) = self.init {
            if z0.len() != dim {
                return Err(SoError::DimensionMismatch {
                    context: "WalnutsConfig::init".to_owned(),
                    expected: dim,
                    actual: z0.len(),
                });
            }
            validate_finite_slice("init", z0)?;
        }
        Ok(())
    }
}

/// Configuration for unadjusted Microcanonical Langevin Monte Carlo ([`sample_mclmc`]).
///
/// Requires target dimension `dim >= 2` (unit sphere $\mathbb{S}^{d-1}$ is disconnected
/// for $d < 2$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MclmcConfig {
    /// Number of independent parallel chains (default `4`).
    pub n_chains: usize,
    /// Number of warmup / adaptation steps per chain (default `1000`).
    pub n_warmup: usize,
    /// Number of retained post-warmup draws per chain (default `1000`).
    pub n_draws: usize,
    /// Target energy error variance per dimension $\tau_{\text{eevpd}}$ (default `5e-4`).
    pub target_eevpd: f64,
    /// Maximum allowable post-warmup `eevpd` before refusing draws with
    /// [`SoError::ConvergenceFailure`] (default `0.05`).
    pub max_eevpd: f64,
    /// Optional fixed initial step size $\epsilon$.
    pub init_step_size: Option<f64>,
    /// Optional fixed momentum decoherence length $L$.
    pub init_l: Option<f64>,
    /// Adapt diagonal Fisher preconditioner $D$ during warmup (default `true`).
    pub adapt_mass_matrix: bool,
    /// Optional unconstrained starting point shared across chains (with jitter).
    pub init: Option<Vec<f64>>,
    /// Half-width of random initialization box `[-init_radius, init_radius]` (default `1.0`).
    pub init_radius: f64,
    /// Compute exact pointwise log-likelihoods automatically when supported (default `true`).
    pub compute_log_lik: bool,
    /// Explicit deterministic seed for bit-reproducible parallel sampling.
    pub seed: u64,
}

impl Default for MclmcConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            n_warmup: 1000,
            n_draws: 1000,
            target_eevpd: 5e-4,
            max_eevpd: 0.05,
            init_step_size: None,
            init_l: None,
            adapt_mass_matrix: true,
            init: None,
            init_radius: 1.0,
            compute_log_lik: true,
            seed: 42,
        }
    }
}

impl MclmcConfig {
    /// Validate MCLMC configuration parameters (enforcing `dim >= 2`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
    /// [`SoError::NonFiniteInput`] on invalid settings.
    pub fn validate(&self, dim: usize) -> SoResult<()> {
        if dim < 2 {
            return Err(SoError::InvalidInput(format!(
                "sample_mclmc requires target dimension dim >= 2 (unit sphere S^(d-1) is disconnected for d < 2), got dim={dim}"
            )));
        }
        if self.n_chains == 0 || self.n_draws == 0 {
            return Err(SoError::InvalidInput(
                "MclmcConfig requires n_chains >= 1 and n_draws >= 1".to_owned(),
            ));
        }
        validate_positive("target_eevpd", self.target_eevpd)?;
        validate_positive("max_eevpd", self.max_eevpd)?;
        if let Some(eps) = self.init_step_size {
            validate_positive("init_step_size", eps)?;
        }
        if let Some(l) = self.init_l {
            validate_positive("init_l", l)?;
        }
        if !self.init_radius.is_finite() || self.init_radius < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "MclmcConfig::init_radius must be finite and non-negative, got {}",
                self.init_radius
            )));
        }
        if let Some(ref z0) = self.init {
            if z0.len() != dim {
                return Err(SoError::DimensionMismatch {
                    context: "MclmcConfig::init".to_owned(),
                    expected: dim,
                    actual: z0.len(),
                });
            }
            validate_finite_slice("init", z0)?;
        }
        Ok(())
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
pub(crate) enum EuclideanMetric {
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
    LowRank {
        /// Diagonal scale $D = \operatorname{diag}(d_1, \dots, d_d)$.
        inv_mass_diag: Vec<f64>,
        /// Precomputed $D^{1/2}$.
        sqrt_inv_mass: Vec<f64>,
        /// Precomputed $D^{-1/2}$.
        inv_sqrt_inv_mass: Vec<f64>,
        /// Orthonormal subspace factor $U \in \mathbb{R}^{d \times k}$ ($U^\top U = I_k$), pre-validated.
        u: PrevalidatedMat,
        /// Velocity rank-k weights $\gamma_i = \sigma_i - 1 > -1$.
        gamma: Vec<f64>,
        /// Momentum-sampling rank-k weights $\beta_i = \sigma_i^{-1/2} - 1$.
        beta: Vec<f64>,
        /// Selected eigenvalues $\sigma_1, \dots, \sigma_k$ (ordered by $|\ln \sigma_i|$ descending).
        #[cfg_attr(
            not(test),
            allow(dead_code, reason = "inspected by Fixture F1 and I1 tests")
        )]
        sigma: Vec<f64>,
    },
}

/// Equilibrate a symmetric proposal covariance, lifting null directions
/// only when Cholesky fails. Factor the ordinary SPD case exactly once.
pub(crate) fn proposal_factor(cov: Mat<f64>, min_var: f64) -> SoResult<(Mat<f64>, Mat<f64>)> {
    let d = cov.nrows();
    let scales: Vec<_> = (0..d)
        .map(|i| so_linalg::nearest_pow2_scale(cov[(i, i)].max(min_var).sqrt()).recip())
        .collect();
    let mut c = Mat::from_fn(d, d, |i, j| scales[i] * cov[(i, j)] * scales[j]);
    let factor = match CholeskySolver::factor(c.as_ref()) {
        Ok(ch) => ch,
        Err(_) => {
            let mut ws = Workspace::new();
            SymEigSolver::nearest_psd_in_place(c.as_mut(), 1e-12, &mut ws)?;
            CholeskySolver::factor(c.as_ref())?
        }
    };
    let lc = factor.lower_factor();
    let restored = Mat::from_fn(d, d, |i, j| c[(i, j)] / scales[i] / scales[j]);
    so_linalg::validate_finite_mat("restored proposal covariance", restored.as_ref())?;
    let lower = Mat::from_fn(
        d,
        d,
        |i, j| if j <= i { lc[(i, j)] / scales[i] } else { 0.0 },
    );
    Ok((restored, lower))
}

impl EuclideanMetric {
    pub(crate) fn unit(dim: usize) -> Self {
        Self::Unit { dim }
    }

    pub(crate) fn from_diagonal_var(var: &[f64]) -> Self {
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

    pub(crate) fn from_dense_cov(cov: Mat<f64>) -> SoResult<Self> {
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
    fn sample_momentum_into(
        &self,
        rng: &mut SoRng,
        p_out: &mut [f64],
        tmp_k: &mut [f64],
    ) -> SoResult<()> {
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
                so_linalg::solve_lower_transpose_in_place(chol_lower.as_ref(), p_out)?;
            }
            Self::LowRank {
                inv_sqrt_inv_mass,
                u,
                beta,
                ..
            } => {
                let k = beta.len();
                for pi in p_out.iter_mut() {
                    *pi = rng.standard_normal();
                }
                let tk = &mut tmp_k[..k];
                u.mat_vec_t_update(0.0, tk, 1.0, p_out)?;
                for (t, &b) in tk.iter_mut().zip(beta.iter()) {
                    *t *= b;
                }
                u.mat_vec_update(1.0, p_out, 1.0, tk)?;
                for (pi, &isd) in p_out.iter_mut().zip(inv_sqrt_inv_mass.iter()) {
                    *pi *= isd;
                }
            }
        }
        Ok(())
    }

    /// Compute velocity $v = M^{-1} p$ in place into `v_out` (zero heap allocation).
    #[inline]
    fn velocity_into(&self, p: &[f64], v_out: &mut [f64], tmp_k: &mut [f64]) -> SoResult<()> {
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
                so_linalg::mat_vec_mul_into(inv_mass.as_ref(), p, v_out)?;
            }
            Self::LowRank {
                sqrt_inv_mass,
                u,
                gamma,
                ..
            } => {
                let k = gamma.len();
                for ((wi, &sd), &pi) in v_out.iter_mut().zip(sqrt_inv_mass.iter()).zip(p.iter()) {
                    *wi = sd * pi;
                }
                let tk = &mut tmp_k[..k];
                u.mat_vec_t_update(0.0, tk, 1.0, v_out)?;
                for (t, &g) in tk.iter_mut().zip(gamma.iter()) {
                    *t *= g;
                }
                u.mat_vec_update(1.0, v_out, 1.0, tk)?;
                for (vi, &sd) in v_out.iter_mut().zip(sqrt_inv_mass.iter()) {
                    *vi *= sd;
                }
            }
        }
        Ok(())
    }

    /// Kinetic energy from momentum and velocity, reusing the integrator scratch.
    #[inline]
    fn kinetic_energy(&self, p: &[f64], v_scratch: &mut [f64], tmp_k: &mut [f64]) -> SoResult<f64> {
        let velocity = if matches!(self, Self::Unit { .. }) {
            p
        } else {
            self.velocity_into(p, v_scratch, tmp_k)?;
            v_scratch
        };
        Ok(0.5 * so_linalg::dot(p, velocity)?)
    }

    /// An unrepresentable trial energy rejects the proposal as a divergence.
    /// Initial energies and structural errors must still propagate to the caller.
    fn trial_energy(&self, p: &[f64], scratch: &mut [f64], tmp_k: &mut [f64]) -> SoResult<f64> {
        match self.kinetic_energy(p, scratch, tmp_k) {
            Err(SoError::NumericalInstability(_) | SoError::NonFiniteInput { .. }) => {
                Ok(f64::INFINITY)
            }
            result => result,
        }
    }

    /// Extract coordinate-wise diagonal inverse-mass scale $d_j$ for step-size coupling.
    pub(crate) fn diag_scales(&self) -> Vec<f64> {
        match self {
            Self::Unit { dim } => vec![1.0; *dim],
            Self::Diagonal { inv_mass, .. } => inv_mass.clone(),
            Self::Dense { inv_mass, .. } => (0..inv_mass.nrows())
                .map(|i| inv_mass[(i, i)].clamp(1e-200, 1e200))
                .collect(),
            Self::LowRank { inv_mass_diag, .. } => inv_mass_diag.clone(),
        }
    }

    #[inline]
    pub(crate) fn dim(&self) -> usize {
        match self {
            Self::Unit { dim } => *dim,
            Self::Diagonal { inv_mass, .. } => inv_mass.len(),
            Self::Dense { inv_mass, .. } => inv_mass.nrows(),
            Self::LowRank { inv_mass_diag, .. } => inv_mass_diag.len(),
        }
    }
}

/// Stan / Hoffman–Gelman (2014) Nesterov dual-averaging step-size controller.
#[derive(Debug, Clone)]
pub(crate) struct DualAveraging {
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
    pub(crate) fn new(init_eps: f64, target_accept: f64) -> Self {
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

    pub(crate) fn reset(&mut self, init_eps: f64) {
        let eps = init_eps.clamp(1e-10, 1e2);
        self.mu = (10.0 * eps).ln();
        self.step_count = 0;
        self.h_bar = 0.0;
        self.log_eps_bar = 0.0;
    }

    pub(crate) fn update(&mut self, accept_stat: f64) -> f64 {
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

    pub(crate) fn final_step_size(&self) -> f64 {
        if self.step_count == 0 {
            (self.mu - 10.0_f64.ln()).exp()
        } else {
            self.log_eps_bar.exp().clamp(1e-10, 1e2)
        }
    }
}

/// Online Welford mean + variance / covariance accumulator for Stan metric adaptation.
#[derive(Debug, Clone)]
pub(crate) struct WelfordCov {
    dim: usize,
    dense: bool,
    count: usize,
    mean: Vec<f64>,
    m2_diag: Vec<f64>,
    m2_mat: Vec<f64>,
    delta: Vec<f64>,
}

impl WelfordCov {
    pub(crate) fn new(dim: usize, dense: bool) -> Self {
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

    pub(crate) fn reset(&mut self) {
        self.count = 0;
        self.mean.fill(0.0);
        self.m2_diag.fill(0.0);
        self.m2_mat.fill(0.0);
    }

    pub(crate) fn add_sample(&mut self, x: &[f64]) {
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
    pub(crate) fn regularized_var(&self) -> Option<Vec<f64>> {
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
    pub(crate) fn regularized_cov(&self) -> Option<Mat<f64>> {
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

/// Canonicalize each column sign of `mat` in place so the first entry with
/// `|v_i| > 1e-12` is strictly positive, ensuring deterministic `1T == 4T` and
/// cross-platform bases/eigenvectors.
fn canonicalize_mat_columns(mat: &mut Mat<f64>) {
    let nrows = mat.nrows();
    let ncols = mat.ncols();
    for j in 0..ncols {
        let mut flip = false;
        for i in 0..nrows {
            let v = mat[(i, j)];
            if v.abs() > 1e-12 {
                flip = v < 0.0;
                break;
            }
        }
        if flip {
            for i in 0..nrows {
                mat[(i, j)] = -mat[(i, j)];
            }
        }
    }
}

/// Compute scale-equivariant Fisher-divergence diagonal inverse-mass $d_j$ from
/// $m \ge 2$ sample vectors `z_samples` (length $m \cdot d$, row-major `(sample, coord)`)
/// and exact score vectors `g_samples` (same layout), using coordinate-wise Cauchy–Schwarz
/// stabilization (never trace-averaging across heterogeneous scales).
fn compute_fisher_diag_from_slices(
    dim: usize,
    m: usize,
    z_samples: &[f64],
    g_samples: &[f64],
    prev_d: &[f64],
) -> SoResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let mut d_out = vec![1.0_f64; dim];
    let mut z_mean = vec![0.0_f64; dim];
    let mut g_mean = vec![0.0_f64; dim];
    if m < 2 {
        for (j, slot) in d_out.iter_mut().enumerate().take(dim) {
            *slot = prev_d.get(j).copied().unwrap_or(1.0).clamp(1e-200, 1e200);
        }
        return Ok((d_out, z_mean, g_mean));
    }

    let inv_m = 1.0 / (m as f64);
    let inv_sqrt_nm1 = 1.0 / ((m - 1) as f64).sqrt();
    let mut dz = vec![0.0_f64; m];
    let mut dg = vec![0.0_f64; m];

    for j in 0..dim {
        let z0 = z_samples[j];
        let g0 = g_samples[j];
        let mut g_max_abs = 0.0_f64;
        let mut sz = 0.0_f64;
        let mut sg = 0.0_f64;
        for t in 0..m {
            let g_t = g_samples[t * dim + j];
            g_max_abs = g_max_abs.max(g_t.abs());
            let dz_t = z_samples[t * dim + j] - z0;
            let dg_t = g_t - g0;
            dz[t] = dz_t;
            dg[t] = dg_t;
            sz += dz_t;
            sg += dg_t;
        }
        let mz_delta = sz * inv_m;
        let mg_delta = sg * inv_m;
        z_mean[j] = mz_delta;
        g_mean[j] = mg_delta;
        for t in 0..m {
            dz[t] -= mz_delta;
            dg[t] -= mg_delta;
        }
        let sd_z = so_linalg::l2_norm(&dz) * inv_sqrt_nm1;
        let sd_g = so_linalg::l2_norm(&dg) * inv_sqrt_nm1;
        let sd_g_eff = if sd_g <= 64.0 * f64::EPSILON * g_max_abs {
            0.0
        } else {
            sd_g
        };

        d_out[j] = if sd_z > 0.0 {
            if sd_g_eff == 0.0 {
                // Genuinely flat/constant-gradient coordinate: scale-equivariant
                // sample variance with zero per-window runaway.
                (sd_z * sd_z).clamp(1e-200, 1e200)
            } else if sd_z * sd_g_eff >= 1e-30 {
                (sd_z / sd_g_eff).clamp(1e-200, 1e200)
            } else {
                ((1e30 * sd_z) * sd_z)
                    .min(sd_z / sd_g_eff)
                    .clamp(1e-200, 1e200)
            }
        } else if sd_g_eff > 0.0 {
            let inv_g = 1.0 / sd_g_eff;
            (inv_g * inv_g).clamp(1e-200, 1e200)
        } else {
            prev_d.get(j).copied().unwrap_or(1.0).clamp(1e-200, 1e200)
        };
    }

    Ok((d_out, z_mean, g_mean))
}

/// Compute Low-Rank + Diagonal Riemannian Fisher metric in $O(d m^2)$ (zero $O(d^3)$ operations)
/// from $m$ window `(z, g)` pairs.
fn compute_fisher_low_rank_from_slices(
    dim: usize,
    m: usize,
    z_samples: &[f64],
    g_samples: &[f64],
    prev_d: &[f64],
    max_rank: usize,
) -> SoResult<EuclideanMetric> {
    let (d_diag, z_mean, g_mean) =
        compute_fisher_diag_from_slices(dim, m, z_samples, g_samples, prev_d)?;
    let max_rank = max_rank.min(dim);
    if max_rank == 0 || m < 3 {
        return Ok(EuclideanMetric::from_diagonal_var(&d_diag));
    }

    let inv_sqrt_nm1 = 1.0 / ((m - 1) as f64).sqrt();
    let sqrt_d: Vec<f64> = d_diag.iter().map(|&d| d.sqrt()).collect();
    let inv_sqrt_d: Vec<f64> = sqrt_d.iter().map(|&s| 1.0 / s).collect();

    // Form whitened Z_tilde (d x m), G_tilde (d x m), and W = [Z_tilde, G_tilde] (d x 2m).
    let mut z_tilde = Mat::<f64>::zeros(dim, m);
    let mut g_tilde = Mat::<f64>::zeros(dim, m);
    let mut w_mat = Mat::<f64>::zeros(dim, 2 * m);
    for t in 0..m {
        for j in 0..dim {
            let zt = ((z_samples[t * dim + j] - z_samples[j]) - z_mean[j])
                * inv_sqrt_d[j]
                * inv_sqrt_nm1;
            let gt =
                ((g_samples[t * dim + j] - g_samples[j]) - g_mean[j]) * sqrt_d[j] * inv_sqrt_nm1;
            let zt = if zt.is_finite() { zt } else { 0.0 };
            let gt = if gt.is_finite() { gt } else { 0.0 };
            z_tilde[(j, t)] = zt;
            g_tilde[(j, t)] = gt;
            w_mat[(j, t)] = zt;
            w_mat[(j, m + t)] = gt;
        }
    }

    // Thin SVD of W in O(d m^2) with Par::Seq for strict 1T == 4T determinism.
    let svd = SvdSolver::factor_thin_with_par(w_mat.as_ref(), Par::Seq)?;
    let sv = svd.singular_values();
    let s_max = sv.first().copied().unwrap_or(0.0);
    if !s_max.is_finite() || s_max <= 0.0 {
        return Ok(EuclideanMetric::from_diagonal_var(&d_diag));
    }
    let rank_r = sv.iter().take_while(|&&s| s > 1e-12 * s_max).count();
    if rank_r == 0 {
        return Ok(EuclideanMetric::from_diagonal_var(&d_diag));
    }

    let u_full = svd.u();
    let mut q = Mat::from_fn(dim, rank_r, |i, j| u_full[(i, j)]);
    canonicalize_mat_columns(&mut q);

    // Project onto Q: P_z = Q^T Z_tilde, P_g = Q^T G_tilde (r x m).
    let p_z = mat_mul_with_par(q.as_ref().transpose(), z_tilde.as_ref(), Par::Seq)?;
    let p_g = mat_mul_with_par(q.as_ref().transpose(), g_tilde.as_ref(), Par::Seq)?;

    let alpha = 5.0 / ((m as f64) + 5.0);
    let one_minus_alpha = 1.0 - alpha;

    let mut a_z = mat_mul_with_par(p_z.as_ref(), p_z.as_ref().transpose(), Par::Seq)?;
    let mut a_g = mat_mul_with_par(p_g.as_ref(), p_g.as_ref().transpose(), Par::Seq)?;
    so_linalg::mat_scal_in_place(one_minus_alpha, a_z.as_mut())?;
    so_linalg::mat_scal_in_place(one_minus_alpha, a_g.as_mut())?;
    for i in 0..rank_r {
        a_z[(i, i)] += alpha;
        a_g[(i, i)] += alpha;
    }
    so_linalg::symmetrize(&mut a_z)?;
    so_linalg::symmetrize(&mut a_g)?;

    // Closed-form r x r Riccati geometric mean S* = A_g^{-1} # A_z:
    // A_g = L_g L_g^T, B = L_g^T A_z L_g = V Omega V^T, X = L_g^{-T} V,
    // S* = X Omega^{1/2} X^T = W_S diag(sigma) W_S^T.
    let chol_g = CholeskySolver::factor_with_par(a_g.as_ref(), Par::Seq)?;
    let l_g = chol_g.lower_factor();
    let t_mat = mat_mul_with_par(a_z.as_ref(), l_g, Par::Seq)?;
    let mut b_mat = mat_mul_with_par(l_g.transpose(), t_mat.as_ref(), Par::Seq)?;
    so_linalg::symmetrize(&mut b_mat)?;

    let eig_b = SymEigSolver::factor_with_par(b_mat.as_ref(), Par::Seq)?;
    let omega = eig_b.eigenvalues();
    let v_b = eig_b.eigenvectors();

    let mut x_scaled = Mat::<f64>::zeros(rank_r, rank_r);
    let mut col_buf = vec![0.0_f64; rank_r];
    for j in 0..rank_r {
        for i in 0..rank_r {
            col_buf[i] = v_b[(i, j)];
        }
        so_linalg::solve_lower_transpose_in_place(l_g, &mut col_buf)?;
        let w_quarter = omega[j].max(1e-24).powf(0.25);
        for i in 0..rank_r {
            x_scaled[(i, j)] = col_buf[i] * w_quarter;
        }
    }

    let mut s_star = mat_mul_with_par(x_scaled.as_ref(), x_scaled.as_ref().transpose(), Par::Seq)?;
    so_linalg::symmetrize(&mut s_star)?;

    let eig_s = SymEigSolver::factor_with_par(s_star.as_ref(), Par::Seq)?;
    let sigmas = eig_s.eigenvalues();
    let w_s = eig_s.eigenvectors();

    let mut ranked: Vec<(usize, f64)> = sigmas
        .iter()
        .enumerate()
        .filter_map(|(idx, &sig)| {
            if sig.is_finite() && sig > 0.0 {
                let dist = sig.ln().abs();
                if dist > 1e-3 {
                    return Some((idx, dist));
                }
            }
            None
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let k = max_rank.min(ranked.len());
    if k == 0 {
        return Ok(EuclideanMetric::from_diagonal_var(&d_diag));
    }

    let mut w_top = Mat::<f64>::zeros(rank_r, k);
    let mut sigma_sel = Vec::with_capacity(k);
    let mut gamma = Vec::with_capacity(k);
    let mut beta = Vec::with_capacity(k);
    for (col_idx, &(eig_idx, _)) in ranked.iter().take(k).enumerate() {
        let sig = sigmas[eig_idx].clamp(1e-12, 1e12);
        sigma_sel.push(sig);
        gamma.push(sig - 1.0);
        beta.push(sig.sqrt().recip() - 1.0);
        for i in 0..rank_r {
            w_top[(i, col_idx)] = w_s[(i, eig_idx)];
        }
    }

    let mut u_mat = mat_mul_with_par(q.as_ref(), w_top.as_ref(), Par::Seq)?;
    canonicalize_mat_columns(&mut u_mat);
    let u = PrevalidatedMat::from_mat(u_mat.as_ref())?;

    Ok(EuclideanMetric::LowRank {
        inv_mass_diag: d_diag,
        sqrt_inv_mass: sqrt_d,
        inv_sqrt_inv_mass: inv_sqrt_d,
        u,
        gamma,
        beta,
        sigma: sigma_sel,
    })
}

/// Rolling ring buffer storing up to `m_max` `(q, grad)` pairs per warmup window
/// for `FisherDiag` and `LowRank { max_rank }` adaptation (`O(d * m_max)` RAM).
#[derive(Debug, Clone)]
pub(crate) struct FisherWindowBuffer {
    dim: usize,
    max_samples: usize,
    count: usize,
    cursor: usize,
    z_ring: Vec<f64>,
    g_ring: Vec<f64>,
}

impl FisherWindowBuffer {
    pub(crate) fn new(dim: usize, max_samples: usize) -> Self {
        let cap = max_samples.max(2);
        Self {
            dim,
            max_samples: cap,
            count: 0,
            cursor: 0,
            z_ring: vec![0.0_f64; cap * dim],
            g_ring: vec![0.0_f64; cap * dim],
        }
    }

    pub(crate) fn reset(&mut self) {
        self.count = 0;
        self.cursor = 0;
    }

    pub(crate) fn push(&mut self, z: &[f64], g: &[f64]) {
        if !z.iter().all(|v| v.is_finite()) || !g.iter().all(|v| v.is_finite()) {
            return;
        }
        let start = self.cursor * self.dim;
        self.z_ring[start..start + self.dim].copy_from_slice(z);
        self.g_ring[start..start + self.dim].copy_from_slice(g);
        self.cursor = (self.cursor + 1) % self.max_samples;
        if self.count < self.max_samples {
            self.count += 1;
        }
    }

    pub(crate) fn fit_fisher_diag(&self, prev_d: &[f64]) -> SoResult<Option<Vec<f64>>> {
        if self.count < 2 {
            return Ok(None);
        }
        let (d, _, _) = compute_fisher_diag_from_slices(
            self.dim,
            self.count,
            &self.z_ring[..self.count * self.dim],
            &self.g_ring[..self.count * self.dim],
            prev_d,
        )?;
        Ok(Some(d))
    }

    pub(crate) fn fit_low_rank(
        &self,
        prev_d: &[f64],
        max_rank: usize,
    ) -> SoResult<Option<EuclideanMetric>> {
        if self.count < 2 {
            return Ok(None);
        }
        let metric = compute_fisher_low_rank_from_slices(
            self.dim,
            self.count,
            &self.z_ring[..self.count * self.dim],
            &self.g_ring[..self.count * self.dim],
            prev_d,
            max_rank,
        )?;
        Ok(Some(metric))
    }
}

/// Compute $\operatorname{median}_j \sqrt{d_{j,\text{old}} / d_{j,\text{new}}}$ for smooth
/// window-boundary step-size coupling.
pub(crate) fn median_diag_scale_ratio(d_old: &[f64], d_new: &[f64]) -> f64 {
    let mut ratios: Vec<f64> = d_old
        .iter()
        .zip(d_new.iter())
        .filter_map(|(&o, &n)| {
            if o.is_finite() && n.is_finite() && o > 0.0 && n > 0.0 {
                let r = o.sqrt() / n.sqrt();
                r.is_finite().then_some(r)
            } else {
                None
            }
        })
        .collect();
    if ratios.is_empty() {
        return 1.0;
    }
    ratios.sort_by(f64::total_cmp);
    let mid = ratios.len() / 2;
    let med = if ratios.len().is_multiple_of(2) {
        0.5 * (ratios[mid - 1] + ratios[mid])
    } else {
        ratios[mid]
    };
    med.clamp(1e-200, 1e200)
}

/// Build slow adaptation windows `(start, end)` inside `0..n_warmup`.
///
/// - `Unit`: no windows.
/// - `Diagonal` / `Dense`: Stan 3-stage schedule (`init_buf = 75`, `base_win = 25`, `term_buf = 50`).
/// - `FisherDiag` / `LowRank`: shortened Fisher schedule (`init_buf = 20`, `base_win = 20`,
///   `term_buf = 50` for `n_warmup >= 100`; proportional `10% / 80% / 10%` fallback for
///   `20 <= n_warmup < 100`).
pub(crate) fn stan_slow_windows(n_warmup: usize, kind: MassMatrixKind) -> Vec<(usize, usize)> {
    if kind == MassMatrixKind::Unit || n_warmup < 20 {
        return Vec::new();
    }
    let is_fisher = matches!(
        kind,
        MassMatrixKind::FisherDiag | MassMatrixKind::LowRank { .. }
    );
    let (init_buf, term_buf, base_win) = if is_fisher {
        if n_warmup >= 100 {
            (20usize, 50usize, 20usize)
        } else {
            let init = ((0.10 * n_warmup as f64).floor() as usize).max(2);
            let term = ((0.10 * n_warmup as f64).floor() as usize).max(2);
            let avail = n_warmup.saturating_sub(init + term).max(2);
            let base = (avail / 3).max(4).min(avail);
            (init, term, base)
        }
    } else {
        let mut init = 75usize;
        let mut term = 50usize;
        let mut base = 25usize;
        if init + term + base > n_warmup {
            init = ((0.15 * n_warmup as f64).floor() as usize).max(1);
            term = ((0.10 * n_warmup as f64).floor() as usize).max(1);
            base = n_warmup.saturating_sub(init + term).max(1);
        }
        (init, term, base)
    };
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

pub(crate) fn metric_max_rank(kind: MassMatrixKind, dim: usize) -> usize {
    match kind {
        MassMatrixKind::LowRank { max_rank } => max_rank.min(dim),
        MassMatrixKind::Unit
        | MassMatrixKind::Diagonal
        | MassMatrixKind::Dense
        | MassMatrixKind::FisherDiag => 0,
    }
}

/// Update metric at a slow-window boundary, returning whether the metric changed.
#[allow(
    clippy::too_many_arguments,
    reason = "shared window-boundary adaptation helper for NUTS, HMC, and WALNUTS"
)]
fn finalize_metric_window(
    kind: MassMatrixKind,
    welford: &mut WelfordCov,
    fisher_buf: &mut FisherWindowBuffer,
    metric: &mut EuclideanMetric,
    eval: &mut dyn LogDensityEval,
    q: &[f64],
    lp: f64,
    grad: &[f64],
    da: &mut DualAveraging,
    eps: &mut f64,
    tmp_k: &mut [f64],
    rng: &mut SoRng,
) -> SoResult<()> {
    let old_diag = metric.diag_scales();
    let is_fisher = matches!(
        kind,
        MassMatrixKind::FisherDiag | MassMatrixKind::LowRank { .. }
    );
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

    if is_fisher {
        let new_diag = metric.diag_scales();
        let med_ratio = median_diag_scale_ratio(&old_diag, &new_diag);
        let eps_seed = (da.final_step_size() * med_ratio).clamp(1e-7, 10.0);
        *eps = find_reasonable_epsilon_from(eval, metric, q, lp, grad, eps_seed, 32, tmp_k, rng)?;
    } else {
        *eps = find_reasonable_epsilon_from(eval, metric, q, lp, grad, 1.0, 80, tmp_k, rng)?;
    }
    da.reset(*eps);
    Ok(())
}

// =============================================================================
// Zero-Allocation Leapfrog & Heuristic Initial Step Size
// =============================================================================

/// Execute a single Symplectic Velocity-Verlet (leapfrog) step in place with zero heap allocation.
///
/// Updates `(q, p, grad)` and returns `Ok(logp)` or `Err` if evaluation fails/diverges.
#[allow(
    clippy::too_many_arguments,
    reason = "Zero-allocation symplectic leapfrog kernel"
)]
fn leapfrog_step(
    eval: &mut dyn LogDensityEval,
    metric: &EuclideanMetric,
    q: &mut [f64],
    p: &mut [f64],
    grad: &mut [f64],
    v_scratch: &mut [f64],
    tmp_k: &mut [f64],
    step: f64,
) -> SoResult<f64> {
    let half = 0.5 * step;
    for (pi, &gi) in p.iter_mut().zip(grad.iter()) {
        *pi += half * gi;
    }
    metric.velocity_into(p, v_scratch, tmp_k)?;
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

/// Hoffman–Gelman (2014) Algorithm 4 heuristic initial step-size finder starting from `init_eps`
/// with at most `max_steps` doubling/halving refinements.
#[allow(
    clippy::too_many_arguments,
    reason = "reusable scratch for initial and window-boundary step-size search"
)]
pub(crate) fn find_reasonable_epsilon_from(
    eval: &mut dyn LogDensityEval,
    metric: &EuclideanMetric,
    q0: &[f64],
    lp0: f64,
    grad0: &[f64],
    init_eps: f64,
    max_steps: usize,
    tmp_k: &mut [f64],
    rng: &mut SoRng,
) -> SoResult<f64> {
    let d = metric.dim();
    let mut p0 = vec![0.0_f64; d];
    let mut q = vec![0.0_f64; d];
    let mut p = vec![0.0_f64; d];
    let mut grad = vec![0.0_f64; d];
    let mut v_scratch = vec![0.0_f64; d];

    metric.sample_momentum_into(rng, &mut p0, tmp_k)?;
    let h0 = -lp0 + metric.kinetic_energy(&p0, &mut v_scratch, tmp_k)?;

    let mut eps = init_eps.clamp(1e-7, 10.0);
    q.copy_from_slice(q0);
    p.copy_from_slice(&p0);
    grad.copy_from_slice(grad0);
    let log_accept_init = match leapfrog_step(
        eval,
        metric,
        &mut q,
        &mut p,
        &mut grad,
        &mut v_scratch,
        tmp_k,
        eps,
    ) {
        Ok(lp1) => {
            let h1 = -lp1 + metric.trial_energy(&p, &mut v_scratch, tmp_k)?;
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

    for _ in 0..max_steps {
        let next_eps = if a > 0.0 { eps * 2.0 } else { eps * 0.5 };
        if !(1e-8..=1e2).contains(&next_eps) {
            break;
        }
        eps = next_eps;
        q.copy_from_slice(q0);
        p.copy_from_slice(&p0);
        grad.copy_from_slice(grad0);
        let log_acc = match leapfrog_step(
            eval,
            metric,
            &mut q,
            &mut p,
            &mut grad,
            &mut v_scratch,
            tmp_k,
            eps,
        ) {
            Ok(lp1) => {
                let h1 = -lp1 + metric.trial_energy(&p, &mut v_scratch, tmp_k)?;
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
    Ok(eps.clamp(1e-7, 10.0))
}

pub(crate) fn find_reasonable_epsilon(
    eval: &mut dyn LogDensityEval,
    metric: &EuclideanMetric,
    q0: &[f64],
    lp0: f64,
    grad0: &[f64],
    tmp_k: &mut [f64],
    rng: &mut SoRng,
) -> SoResult<f64> {
    find_reasonable_epsilon_from(eval, metric, q0, lp0, grad0, 1.0, 80, tmp_k, rng)
}

/// Choose a valid finite starting point for a chain, shrinking jitter if needed.
pub(crate) fn initialize_chain_point(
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
pub(crate) struct NutsWorkspace {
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
    // Low-rank metric projection scratch (length = max_rank)
    pub(crate) tmp_k: Vec<f64>,
}

impl NutsWorkspace {
    pub(crate) fn new(dim: usize, max_treedepth: usize, max_rank: usize) -> Self {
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
            tmp_k: vec![0.0_f64; max_rank],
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
    tmp_k: &mut [f64],
) -> SoResult<bool> {
    metric.velocity_into(p_left, v_a, tmp_k)?;
    if so_linalg::dot(v_a, rho)? <= 0.0 {
        return Ok(true);
    }
    metric.velocity_into(p_right, v_b, tmp_k)?;
    Ok(so_linalg::dot(v_b, rho)? <= 0.0)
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
    tmp_k: &mut [f64],
) -> SoResult<bool> {
    // 1. Full span: rho = left_rho + right_rho
    for ((rt, &lr), &rr) in rho_tmp
        .iter_mut()
        .zip(left_rho.iter())
        .zip(right_rho.iter())
    {
        *rt = lr + rr;
    }
    if check_uturn_pair(metric, left_first, right_last, rho_tmp, v_a, v_b, tmp_k)? {
        return Ok(true);
    }
    // 2. Cross-span A: (left_first .. right_first) with rho = left_rho + right_first
    for ((rt, &lr), &rf) in rho_tmp
        .iter_mut()
        .zip(left_rho.iter())
        .zip(right_first.iter())
    {
        *rt = lr + rf;
    }
    if check_uturn_pair(metric, left_first, right_first, rho_tmp, v_a, v_b, tmp_k)? {
        return Ok(true);
    }
    // 3. Cross-span B: (left_last .. right_last) with rho = left_last + right_rho
    for ((rt, &ll), &rr) in rho_tmp
        .iter_mut()
        .zip(left_last.iter())
        .zip(right_rho.iter())
    {
        *rt = ll + rr;
    }
    check_uturn_pair(metric, left_last, right_last, rho_tmp, v_a, v_b, tmp_k)
}

pub(crate) struct NutsTransitionStats {
    pub(crate) lp: f64,
    pub(crate) energy: f64,
    pub(crate) diverging: bool,
    pub(crate) tree_depth: usize,
    pub(crate) accept_stat: f64,
    pub(crate) n_leapfrog: usize,
}

/// Perform one dynamic multinomial NUTS transition updating `(q, lp, grad)` in place.
#[allow(
    clippy::too_many_arguments,
    reason = "Zero-allocation NUTS transition kernel"
)]
pub(crate) fn nuts_transition(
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
) -> SoResult<NutsTransitionStats> {
    let dim = q.len();
    metric.sample_momentum_into(rng, &mut ws.p_minus, &mut ws.tmp_k)?;
    ws.p_plus.copy_from_slice(&ws.p_minus);
    ws.q_minus.copy_from_slice(q);
    ws.q_plus.copy_from_slice(q);
    ws.g_minus.copy_from_slice(grad);
    ws.g_plus.copy_from_slice(grad);
    ws.rho_tree.copy_from_slice(&ws.p_minus);

    ws.q_prop.copy_from_slice(q);
    ws.g_prop.copy_from_slice(grad);
    let mut lp_prop = *lp;
    let h0 = -(*lp) + metric.kinetic_energy(&ws.p_minus, &mut ws.v_a, &mut ws.tmp_k)?;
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
                &mut ws.tmp_k,
                signed_eps,
            );
            let Ok(lp_cur) = step_res else {
                sub_diverging = true;
                n_alpha += 1;
                break;
            };
            let h_cur = -lp_cur + metric.trial_energy(&ws.p_cur, &mut ws.v_a, &mut ws.tmp_k)?;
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
                        &mut ws.tmp_k,
                    )?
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
                        &mut ws.tmp_k,
                    )?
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
                &mut ws.tmp_k,
            )?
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
                &mut ws.tmp_k,
            )?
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
    Ok(NutsTransitionStats {
        lp: lp_prop,
        energy: energy_prop,
        diverging,
        tree_depth,
        accept_stat,
        n_leapfrog,
    })
}

/// Per-chain flat parameter-major trace buffers (zero per-draw `Vec` allocations).
struct ChainOutput {
    /// Flat parameter-major constrained draws `[param][draw]` (`n_params * n_draws`).
    param_major_draws: Vec<f64>,
    /// Flat coordinate-major unconstrained draws `[coord][draw]` (`dim * n_draws`).
    param_major_unconstrained: Vec<f64>,
    n_draws: usize,
    lp: Vec<f64>,
    energy: Vec<f64>,
    diverging: Vec<bool>,
    tree_depth: Vec<usize>,
    step_size: Vec<f64>,
    accept_stat: Vec<f64>,
    n_leapfrog: Vec<usize>,
}

/// Record one constrained + unconstrained draw into flat per-chain parameter-major storage
/// using [`LogDensityEval::try_constrain_into`] / [`LogDensity::constrain_into`] with zero
/// per-draw heap allocation.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "zero-allocation columnar draw recorder shared across MCMC samplers"
)]
fn record_chain_draw<D: LogDensity + ?Sized>(
    target: &D,
    eval: &mut dyn LogDensityEval,
    z: &[f64],
    constrain_buf: &mut [f64],
    param_major_draws: &mut [f64],
    param_major_unconstrained: &mut [f64],
    draw_idx: usize,
    n_draws: usize,
) -> SoResult<()> {
    if !eval.try_constrain_into(z, constrain_buf)? {
        target.constrain_into(z, constrain_buf)?;
    }
    for (p, &val) in constrain_buf.iter().enumerate() {
        param_major_draws[p * n_draws + draw_idx] = val;
    }
    for (u, &val) in z.iter().enumerate() {
        param_major_unconstrained[u * n_draws + draw_idx] = val;
    }
    Ok(())
}

fn assemble_inference_data<D: LogDensity + ?Sized>(
    target: &D,
    chains: Vec<ChainOutput>,
    n_warmup: usize,
    compute_log_lik: bool,
    mclmc_diagnostics: Option<MclmcDiagnostics>,
    seed: Option<u64>,
    sampler_name: &str,
) -> SoResult<InferenceData> {
    let n_chains = chains.len();
    let n_draws = chains.first().map_or(0, |c| c.n_draws);
    let param_names = target.param_names();
    let n_params = param_names.len();
    let dim = target.dim();
    let stride = n_chains * n_draws;

    let mut param_major_draws = vec![0.0_f64; n_params * stride];
    let mut param_major_unconstrained = vec![0.0_f64; dim * stride];
    let mut lp = Vec::with_capacity(n_chains);
    let mut energy = Vec::with_capacity(n_chains);
    let mut diverging = Vec::with_capacity(n_chains);
    let mut tree_depth = Vec::with_capacity(n_chains);
    let mut step_size = Vec::with_capacity(n_chains);
    let mut accept_stat = Vec::with_capacity(n_chains);
    let mut n_leapfrog = Vec::with_capacity(n_chains);

    for (c, ch) in chains.into_iter().enumerate() {
        for p in 0..n_params {
            let src = &ch.param_major_draws[p * n_draws..(p + 1) * n_draws];
            let dst_start = p * stride + c * n_draws;
            param_major_draws[dst_start..dst_start + n_draws].copy_from_slice(src);
        }
        for u in 0..dim {
            let src = &ch.param_major_unconstrained[u * n_draws..(u + 1) * n_draws];
            let dst_start = u * stride + c * n_draws;
            param_major_unconstrained[dst_start..dst_start + n_draws].copy_from_slice(src);
        }
        lp.push(ch.lp);
        energy.push(ch.energy);
        diverging.push(ch.diverging);
        tree_depth.push(ch.tree_depth);
        step_size.push(ch.step_size);
        accept_stat.push(ch.accept_stat);
        n_leapfrog.push(ch.n_leapfrog);
    }

    let mut idata = InferenceData::from_columnar(
        param_names,
        dim,
        n_chains,
        n_draws,
        n_warmup,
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
        mclmc_diagnostics,
        seed,
        sampler_name,
    )?;

    if compute_log_lik {
        idata.log_likelihood = target.pointwise_log_lik(&idata.unconstrained_draws)?;
    }

    Ok(idata)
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
    let n_params = target.output_dim();
    let max_rank = metric_max_rank(config.mass_matrix, dim);
    let m_max = max_rank.saturating_mul(2).max(80);
    let use_fisher = matches!(
        config.mass_matrix,
        MassMatrixKind::FisherDiag | MassMatrixKind::LowRank { .. }
    );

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
            let mut ws = NutsWorkspace::new(dim, config.max_treedepth, max_rank);
            let init_eps = match config.init_step_size {
                Some(e) => e,
                None => find_reasonable_epsilon(
                    eval.as_mut(),
                    &metric,
                    &q,
                    lp,
                    &grad,
                    &mut ws.tmp_k,
                    &mut rng,
                )?,
            };
            let mut eps = init_eps;
            let mut da = DualAveraging::new(eps, config.target_accept);
            let mut welford = WelfordCov::new(dim, config.mass_matrix == MassMatrixKind::Dense);
            let mut fisher_buf = if use_fisher {
                FisherWindowBuffer::new(dim, m_max)
            } else {
                FisherWindowBuffer::new(0, 2)
            };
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
                )?;
                eps = da.update(stats.accept_stat);

                if let Some(&(w_start, w_end)) = windows.get(win_idx) {
                    if iter >= w_start && iter < w_end {
                        if use_fisher {
                            fisher_buf.push(&q, &grad);
                        } else {
                            welford.add_sample(&q);
                        }
                    }
                    if iter + 1 == w_end {
                        finalize_metric_window(
                            config.mass_matrix,
                            &mut welford,
                            &mut fisher_buf,
                            &mut metric,
                            eval.as_mut(),
                            &q,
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

            let mut param_major_draws = vec![0.0_f64; n_params * config.n_draws];
            let mut param_major_unconstrained = vec![0.0_f64; dim * config.n_draws];
            let mut constrain_buf = vec![0.0_f64; n_params];
            let mut lps = Vec::with_capacity(config.n_draws);
            let mut energies = Vec::with_capacity(config.n_draws);
            let mut divergings = Vec::with_capacity(config.n_draws);
            let mut depths = Vec::with_capacity(config.n_draws);
            let mut step_sizes = Vec::with_capacity(config.n_draws);
            let mut accept_stats = Vec::with_capacity(config.n_draws);
            let mut n_leapfrogs = Vec::with_capacity(config.n_draws);

            for draw_idx in 0..config.n_draws {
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
                )?;
                record_chain_draw(
                    target,
                    eval.as_mut(),
                    &q,
                    &mut constrain_buf,
                    &mut param_major_draws,
                    &mut param_major_unconstrained,
                    draw_idx,
                    config.n_draws,
                )?;
                lps.push(stats.lp);
                energies.push(stats.energy);
                divergings.push(stats.diverging);
                depths.push(stats.tree_depth);
                step_sizes.push(fixed_eps);
                accept_stats.push(stats.accept_stat);
                n_leapfrogs.push(stats.n_leapfrog);
            }

            Ok(ChainOutput {
                param_major_draws,
                param_major_unconstrained,
                n_draws: config.n_draws,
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
        None,
        Some(config.seed),
        "nuts",
    )
}

// =============================================================================
// 1b. Within-Orbit Adaptive Leapfrog NUTS (WALNUTS — Bou-Rabee et al. 2024)
// =============================================================================

/// Smooth $C^\infty$ rational micro-step stopping probability
/// $\alpha(e) = p_{\max} / (1 + (e / \tau_{\text{micro}})^4) \in (0, p_{\max}]$.
#[inline]
fn walnuts_stop_prob(energy_err: f64, tau_micro: f64, p_max: f64) -> f64 {
    if !energy_err.is_finite() {
        return 0.0;
    }
    let r = energy_err / tau_micro;
    let r2 = r * r;
    let r4 = r2 * r2;
    p_max / (1.0 + r4)
}

/// Pre-allocated per-chain workspace for zero-allocation WALNUTS trajectories.
struct WalnutsWorkspace {
    nuts: NutsWorkspace,
    q_trial: Vec<f64>,
    p_trial: Vec<f64>,
    g_trial: Vec<f64>,
    q_bwd: Vec<f64>,
    p_bwd: Vec<f64>,
    g_bwd: Vec<f64>,
}

impl WalnutsWorkspace {
    fn new(dim: usize, max_treedepth: usize, max_rank: usize) -> Self {
        Self {
            nuts: NutsWorkspace::new(dim, max_treedepth, max_rank),
            q_trial: vec![0.0_f64; dim],
            p_trial: vec![0.0_f64; dim],
            g_trial: vec![0.0_f64; dim],
            q_bwd: vec![0.0_f64; dim],
            p_bwd: vec![0.0_f64; dim],
            g_bwd: vec![0.0_f64; dim],
        }
    }
}

enum WalnutsMacroStepOutcome {
    Accepted {
        lp: f64,
        energy: f64,
        log_weight_delta: f64,
        alpha_level0: f64,
        n_evals: usize,
    },
    Diverged {
        alpha_level0: f64,
        n_evals: usize,
    },
}

/// Execute one exact reversible WALNUTS randomized dyadic micro-step macro-transition
/// from `(q_cur, p_cur, g_cur, lp_cur, h_cur)` with zero heap allocations.
#[allow(
    clippy::too_many_arguments,
    reason = "Zero-allocation WALNUTS reversible micro-step kernel"
)]
fn walnuts_macro_step(
    eval: &mut dyn LogDensityEval,
    metric: &EuclideanMetric,
    q_cur: &mut [f64],
    p_cur: &mut [f64],
    g_cur: &mut [f64],
    h_cur: f64,
    signed_eps: f64,
    max_halving_level: usize,
    micro_energy_tol: f64,
    max_stop_prob: f64,
    max_delta_h: f64,
    q_trial: &mut [f64],
    p_trial: &mut [f64],
    g_trial: &mut [f64],
    q_bwd: &mut [f64],
    p_bwd: &mut [f64],
    g_bwd: &mut [f64],
    v_scratch: &mut [f64],
    tmp_k: &mut [f64],
    rng: &mut SoRng,
) -> SoResult<WalnutsMacroStepOutcome> {
    let mut log_surv_fwd = 0.0_f64;
    let mut n_evals = 0usize;
    let mut alpha_level0 = 0.0_f64;
    let mut chosen: Option<(usize, f64, f64)> = None;

    for ell in 0..=max_halving_level {
        let n_sub = 1usize << ell;
        let h_sub = signed_eps / (n_sub as f64);
        q_trial.copy_from_slice(q_cur);
        p_trial.copy_from_slice(p_cur);
        g_trial.copy_from_slice(g_cur);

        let mut step_ok = true;
        let mut lp_trial = f64::NEG_INFINITY;
        for _ in 0..n_sub {
            n_evals += 1;
            match leapfrog_step(
                eval, metric, q_trial, p_trial, g_trial, v_scratch, tmp_k, h_sub,
            ) {
                Ok(v) => lp_trial = v,
                Err(_) => {
                    step_ok = false;
                    break;
                }
            }
        }

        let (h_trial, err) = if step_ok {
            let h_t = -lp_trial + metric.trial_energy(p_trial, v_scratch, tmp_k)?;
            if h_t.is_finite() {
                (h_t, (h_t - h_cur).abs())
            } else {
                (f64::INFINITY, f64::INFINITY)
            }
        } else {
            (f64::INFINITY, f64::INFINITY)
        };

        if ell == 0 {
            alpha_level0 = if err.is_finite() {
                (-err).exp().min(1.0)
            } else {
                0.0
            };
        }

        let stop_p = walnuts_stop_prob(err, micro_energy_tol, max_stop_prob);
        if ell < max_halving_level {
            let u = rng.next_f64();
            if step_ok && h_trial.is_finite() && stop_p > 0.0 && u < stop_p {
                chosen = Some((ell, lp_trial, h_trial));
                break;
            }
            log_surv_fwd += (-stop_p).ln_1p();
        } else if step_ok && h_trial.is_finite() && err <= max_delta_h {
            chosen = Some((ell, lp_trial, h_trial));
        } else {
            return Ok(WalnutsMacroStepOutcome::Diverged {
                alpha_level0,
                n_evals,
            });
        }
    }

    let Some((ell, lp_next, h_next)) = chosen else {
        return Ok(WalnutsMacroStepOutcome::Diverged {
            alpha_level0,
            n_evals,
        });
    };

    // Zero-overhead fast path: when ell == 0, ln P(0 | S(z')) - ln P(0 | z) == 0 identically.
    // Only when ell >= 1 do we evaluate coarser backward levels k = 0..ell-1 from S(z') = (q', -p').
    let mut log_surv_bwd = 0.0_f64;
    for k in 0..ell {
        let n_sub = 1usize << k;
        let h_sub = signed_eps / (n_sub as f64);
        q_bwd.copy_from_slice(q_trial);
        for (pb, &pt) in p_bwd.iter_mut().zip(p_trial.iter()) {
            *pb = -pt;
        }
        g_bwd.copy_from_slice(g_trial);

        let mut bwd_ok = true;
        let mut lp_b = f64::NEG_INFINITY;
        for _ in 0..n_sub {
            n_evals += 1;
            match leapfrog_step(eval, metric, q_bwd, p_bwd, g_bwd, v_scratch, tmp_k, h_sub) {
                Ok(v) => lp_b = v,
                Err(_) => {
                    bwd_ok = false;
                    break;
                }
            }
        }
        let err_bwd = if bwd_ok {
            let h_b = -lp_b + metric.trial_energy(p_bwd, v_scratch, tmp_k)?;
            if h_b.is_finite() {
                (h_b - h_next).abs()
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };
        let stop_p_bwd = walnuts_stop_prob(err_bwd, micro_energy_tol, max_stop_prob);
        log_surv_bwd += (-stop_p_bwd).ln_1p();
    }

    let log_weight_delta = -(h_next - h_cur) + (log_surv_bwd - log_surv_fwd);
    if !log_weight_delta.is_finite() {
        return Ok(WalnutsMacroStepOutcome::Diverged {
            alpha_level0,
            n_evals,
        });
    }

    q_cur.copy_from_slice(q_trial);
    p_cur.copy_from_slice(p_trial);
    g_cur.copy_from_slice(g_trial);

    Ok(WalnutsMacroStepOutcome::Accepted {
        lp: lp_next,
        energy: h_next,
        log_weight_delta,
        alpha_level0,
        n_evals,
    })
}

/// Perform one dynamic multinomial WALNUTS transition updating `(q, lp, grad)` in place.
#[allow(
    clippy::too_many_arguments,
    reason = "Zero-allocation WALNUTS transition kernel"
)]
fn walnuts_transition(
    eval: &mut dyn LogDensityEval,
    metric: &EuclideanMetric,
    q: &mut [f64],
    lp: &mut f64,
    grad: &mut [f64],
    eps: f64,
    config: &WalnutsConfig,
    ws: &mut WalnutsWorkspace,
    rng: &mut SoRng,
) -> SoResult<NutsTransitionStats> {
    let dim = q.len();
    let nuts = &mut ws.nuts;
    metric.sample_momentum_into(rng, &mut nuts.p_minus, &mut nuts.tmp_k)?;
    nuts.p_plus.copy_from_slice(&nuts.p_minus);
    nuts.q_minus.copy_from_slice(q);
    nuts.q_plus.copy_from_slice(q);
    nuts.g_minus.copy_from_slice(grad);
    nuts.g_plus.copy_from_slice(grad);
    nuts.rho_tree.copy_from_slice(&nuts.p_minus);

    nuts.q_prop.copy_from_slice(q);
    nuts.g_prop.copy_from_slice(grad);
    let mut lp_prop = *lp;
    let h0 = -(*lp) + metric.kinetic_energy(&nuts.p_minus, &mut nuts.v_a, &mut nuts.tmp_k)?;
    let mut energy_prop = h0;

    let mut h_minus = h0;
    let mut h_plus = h0;
    let mut log_w_minus = 0.0_f64;
    let mut log_w_plus = 0.0_f64;

    let mut log_sum_weight = 0.0_f64;
    let mut alpha_sum = 0.0_f64;
    let mut n_alpha = 0usize;
    let mut n_leapfrog = 0usize;
    let mut tree_depth = 0usize;
    let mut diverging = false;

    for depth in 0..config.max_treedepth {
        let go_forward = rng.next_f64() >= 0.5;
        let signed_eps = if go_forward { eps } else { -eps };
        let (mut h_cur, mut log_w_cur) = if go_forward {
            ws.nuts.q_cur.copy_from_slice(&ws.nuts.q_plus);
            ws.nuts.p_cur.copy_from_slice(&ws.nuts.p_plus);
            ws.nuts.g_cur.copy_from_slice(&ws.nuts.g_plus);
            (h_plus, log_w_plus)
        } else {
            ws.nuts.q_cur.copy_from_slice(&ws.nuts.q_minus);
            ws.nuts.p_cur.copy_from_slice(&ws.nuts.p_minus);
            ws.nuts.g_cur.copy_from_slice(&ws.nuts.g_minus);
            (h_minus, log_w_minus)
        };

        let n_steps = 1usize << depth;
        let mut sub_log_weight = f64::NEG_INFINITY;
        let mut sub_lp_prop = lp_prop;
        let mut sub_energy_prop = h0;
        let mut sub_diverging = false;
        let mut sub_turning = false;

        for step in 0..n_steps {
            let outcome = walnuts_macro_step(
                eval,
                metric,
                &mut ws.nuts.q_cur,
                &mut ws.nuts.p_cur,
                &mut ws.nuts.g_cur,
                h_cur,
                signed_eps,
                config.max_halving_level,
                config.micro_energy_tol,
                config.max_stop_prob,
                config.max_delta_h,
                &mut ws.q_trial,
                &mut ws.p_trial,
                &mut ws.g_trial,
                &mut ws.q_bwd,
                &mut ws.p_bwd,
                &mut ws.g_bwd,
                &mut ws.nuts.v_a,
                &mut ws.nuts.tmp_k,
                rng,
            )?;

            let (lp_next, h_next, log_w_delta, alpha_l0) = match outcome {
                WalnutsMacroStepOutcome::Accepted {
                    lp: lp_n,
                    energy: h_n,
                    log_weight_delta,
                    alpha_level0,
                    n_evals,
                    ..
                } => {
                    n_leapfrog += n_evals;
                    (lp_n, h_n, log_weight_delta, alpha_level0)
                }
                WalnutsMacroStepOutcome::Diverged {
                    alpha_level0,
                    n_evals,
                } => {
                    n_leapfrog += n_evals;
                    alpha_sum += alpha_level0;
                    n_alpha += 1;
                    sub_diverging = true;
                    break;
                }
            };

            h_cur = h_next;
            log_w_cur += log_w_delta;
            if !log_w_cur.is_finite() || -log_w_cur > config.max_delta_h {
                alpha_sum += alpha_l0;
                n_alpha += 1;
                sub_diverging = true;
                break;
            }

            alpha_sum += alpha_l0;
            n_alpha += 1;

            let leaf_log_w = log_w_cur;
            let next_sub_log_w = logaddexp(sub_log_weight, leaf_log_w);
            if sub_log_weight == f64::NEG_INFINITY
                || rng.next_f64().ln() < (leaf_log_w - next_sub_log_w)
            {
                ws.nuts.sub_q_prop.copy_from_slice(&ws.nuts.q_cur);
                ws.nuts.sub_g_prop.copy_from_slice(&ws.nuts.g_cur);
                sub_lp_prop = lp_next;
                sub_energy_prop = h_next;
            }
            sub_log_weight = next_sub_log_w;

            ws.nuts.cur_node.p_first.copy_from_slice(&ws.nuts.p_cur);
            ws.nuts.cur_node.p_last.copy_from_slice(&ws.nuts.p_cur);
            ws.nuts.cur_node.rho.copy_from_slice(&ws.nuts.p_cur);

            let n_merges = step.trailing_ones() as usize;
            for lvl in 0..n_merges {
                let st = &ws.nuts.stack[lvl];
                let turned = if go_forward {
                    check_merged_uturn(
                        metric,
                        &st.p_first,
                        &st.p_last,
                        &st.rho,
                        &ws.nuts.cur_node.p_first,
                        &ws.nuts.cur_node.p_last,
                        &ws.nuts.cur_node.rho,
                        &mut ws.nuts.rho_tmp,
                        &mut ws.nuts.v_a,
                        &mut ws.nuts.v_b,
                        &mut ws.nuts.tmp_k,
                    )?
                } else {
                    check_merged_uturn(
                        metric,
                        &ws.nuts.cur_node.p_first,
                        &ws.nuts.cur_node.p_last,
                        &ws.nuts.cur_node.rho,
                        &st.p_first,
                        &st.p_last,
                        &st.rho,
                        &mut ws.nuts.rho_tmp,
                        &mut ws.nuts.v_a,
                        &mut ws.nuts.v_b,
                        &mut ws.nuts.tmp_k,
                    )?
                };
                if turned {
                    sub_turning = true;
                    break;
                }
                if go_forward {
                    ws.nuts.cur_node.p_first.copy_from_slice(&st.p_first);
                } else {
                    ws.nuts.cur_node.p_last.copy_from_slice(&st.p_last);
                }
                for (r, &sr) in ws.nuts.cur_node.rho.iter_mut().zip(st.rho.iter()) {
                    *r += sr;
                }
            }

            if sub_turning {
                break;
            }

            if step + 1 < n_steps {
                let slot = &mut ws.nuts.stack[n_merges];
                slot.p_first.copy_from_slice(&ws.nuts.cur_node.p_first);
                slot.p_last.copy_from_slice(&ws.nuts.cur_node.p_last);
                slot.rho.copy_from_slice(&ws.nuts.cur_node.rho);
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

        let accept_sub = (sub_log_weight - log_sum_weight).min(0.0);
        if rng.next_f64().ln() < accept_sub {
            ws.nuts.q_prop.copy_from_slice(&ws.nuts.sub_q_prop);
            ws.nuts.g_prop.copy_from_slice(&ws.nuts.sub_g_prop);
            lp_prop = sub_lp_prop;
            energy_prop = sub_energy_prop;
        }
        log_sum_weight = logaddexp(log_sum_weight, sub_log_weight);

        let full_turned = if go_forward {
            check_merged_uturn(
                metric,
                &ws.nuts.p_minus,
                &ws.nuts.p_plus,
                &ws.nuts.rho_tree,
                &ws.nuts.cur_node.p_first,
                &ws.nuts.cur_node.p_last,
                &ws.nuts.cur_node.rho,
                &mut ws.nuts.rho_tmp,
                &mut ws.nuts.v_a,
                &mut ws.nuts.v_b,
                &mut ws.nuts.tmp_k,
            )?
        } else {
            check_merged_uturn(
                metric,
                &ws.nuts.cur_node.p_first,
                &ws.nuts.cur_node.p_last,
                &ws.nuts.cur_node.rho,
                &ws.nuts.p_minus,
                &ws.nuts.p_plus,
                &ws.nuts.rho_tree,
                &mut ws.nuts.rho_tmp,
                &mut ws.nuts.v_a,
                &mut ws.nuts.v_b,
                &mut ws.nuts.tmp_k,
            )?
        };

        if go_forward {
            ws.nuts.q_plus.copy_from_slice(&ws.nuts.q_cur);
            ws.nuts.p_plus.copy_from_slice(&ws.nuts.p_cur);
            ws.nuts.g_plus.copy_from_slice(&ws.nuts.g_cur);
            h_plus = h_cur;
            log_w_plus = log_w_cur;
        } else {
            ws.nuts.q_minus.copy_from_slice(&ws.nuts.q_cur);
            ws.nuts.p_minus.copy_from_slice(&ws.nuts.p_cur);
            ws.nuts.g_minus.copy_from_slice(&ws.nuts.g_cur);
            h_minus = h_cur;
            log_w_minus = log_w_cur;
        }
        for i in 0..dim {
            ws.nuts.rho_tree[i] += ws.nuts.cur_node.rho[i];
        }

        if full_turned {
            break;
        }
    }

    q.copy_from_slice(&ws.nuts.q_prop);
    grad.copy_from_slice(&ws.nuts.g_prop);
    *lp = lp_prop;

    let accept_stat = if n_alpha > 0 {
        (alpha_sum / (n_alpha as f64)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Ok(NutsTransitionStats {
        lp: lp_prop,
        energy: energy_prop,
        diverging,
        tree_depth,
        accept_stat,
        n_leapfrog,
    })
}

/// Sample from any differentiable [`LogDensity`] using multi-chain Rayon-parallel
/// Within-Orbit Adaptive Leapfrog NUTS (WALNUTS; Bou-Rabee, Carpenter, Kleppe & Liu 2024).
///
/// Embeds an exact $C^\infty$ randomized dyadic micro-step kernel inside dynamic
/// multinomial NUTS so multiscale / funnel geometries automatically refine locally
/// without collapsing the global macro step size or breaking detailed balance.
///
/// # Errors
///
/// Returns validation errors for invalid `config` or numerical instability if
/// initialization fails.
pub fn sample_walnuts<D: LogDensity + ?Sized>(
    target: &D,
    config: &WalnutsConfig,
) -> SoResult<InferenceData> {
    let dim = target.dim();
    config.validate(dim)?;
    let n_params = target.output_dim();
    let max_rank = metric_max_rank(config.mass_matrix, dim);
    let m_max = max_rank.saturating_mul(2).max(80);
    let use_fisher = matches!(
        config.mass_matrix,
        MassMatrixKind::FisherDiag | MassMatrixKind::LowRank { .. }
    );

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
            let mut ws = WalnutsWorkspace::new(dim, config.max_treedepth, max_rank);
            let init_eps = match config.init_step_size {
                Some(e) => e,
                None => find_reasonable_epsilon(
                    eval.as_mut(),
                    &metric,
                    &q,
                    lp,
                    &grad,
                    &mut ws.nuts.tmp_k,
                    &mut rng,
                )?,
            };
            let mut eps = init_eps;
            let mut da = DualAveraging::new(eps, config.target_accept);
            let mut welford = WelfordCov::new(dim, config.mass_matrix == MassMatrixKind::Dense);
            let mut fisher_buf = if use_fisher {
                FisherWindowBuffer::new(dim, m_max)
            } else {
                FisherWindowBuffer::new(0, 2)
            };
            let mut win_idx = 0usize;

            for iter in 0..config.n_warmup {
                let stats = walnuts_transition(
                    eval.as_mut(),
                    &metric,
                    &mut q,
                    &mut lp,
                    &mut grad,
                    eps,
                    config,
                    &mut ws,
                    &mut rng,
                )?;
                eps = da.update(stats.accept_stat);

                if let Some(&(w_start, w_end)) = windows.get(win_idx) {
                    if iter >= w_start && iter < w_end {
                        if use_fisher {
                            fisher_buf.push(&q, &grad);
                        } else {
                            welford.add_sample(&q);
                        }
                    }
                    if iter + 1 == w_end {
                        finalize_metric_window(
                            config.mass_matrix,
                            &mut welford,
                            &mut fisher_buf,
                            &mut metric,
                            eval.as_mut(),
                            &q,
                            lp,
                            &grad,
                            &mut da,
                            &mut eps,
                            &mut ws.nuts.tmp_k,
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

            let mut param_major_draws = vec![0.0_f64; n_params * config.n_draws];
            let mut param_major_unconstrained = vec![0.0_f64; dim * config.n_draws];
            let mut constrain_buf = vec![0.0_f64; n_params];
            let mut lps = Vec::with_capacity(config.n_draws);
            let mut energies = Vec::with_capacity(config.n_draws);
            let mut divergings = Vec::with_capacity(config.n_draws);
            let mut depths = Vec::with_capacity(config.n_draws);
            let mut step_sizes = Vec::with_capacity(config.n_draws);
            let mut accept_stats = Vec::with_capacity(config.n_draws);
            let mut n_leapfrogs = Vec::with_capacity(config.n_draws);

            for draw_idx in 0..config.n_draws {
                let stats = walnuts_transition(
                    eval.as_mut(),
                    &metric,
                    &mut q,
                    &mut lp,
                    &mut grad,
                    fixed_eps,
                    config,
                    &mut ws,
                    &mut rng,
                )?;
                record_chain_draw(
                    target,
                    eval.as_mut(),
                    &q,
                    &mut constrain_buf,
                    &mut param_major_draws,
                    &mut param_major_unconstrained,
                    draw_idx,
                    config.n_draws,
                )?;
                lps.push(stats.lp);
                energies.push(stats.energy);
                divergings.push(stats.diverging);
                depths.push(stats.tree_depth);
                step_sizes.push(fixed_eps);
                accept_stats.push(stats.accept_stat);
                n_leapfrogs.push(stats.n_leapfrog);
            }

            Ok(ChainOutput {
                param_major_draws,
                param_major_unconstrained,
                n_draws: config.n_draws,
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
        None,
        Some(config.seed),
        "walnuts",
    )
}

// =============================================================================
// 1c. Unadjusted Microcanonical Langevin Monte Carlo (MCLMC — Robnik et al. 2023)
// =============================================================================

/// Draw a uniform Haar-distributed unit vector $u \in \mathbb{S}^{d-1}$ via `SoRng`.
fn sample_haar_unit_into(rng: &mut SoRng, u: &mut [f64]) -> SoResult<()> {
    for _ in 0..16 {
        for ui in u.iter_mut() {
            *ui = rng.standard_normal();
        }
        let nrm = so_linalg::l2_norm(u);
        if nrm.is_finite() && nrm > 0.0 {
            so_linalg::scal(1.0 / nrm, u);
            return Ok(());
        }
    }
    u.fill(0.0);
    u[0] = 1.0;
    Ok(())
}

/// Overflow-free, cancellation-free isokinetic ESH kick of half-step `half_eps` with exact
/// Sundman measure $c = d - 1$. Updates `u` in place on $\mathbb{S}^{d-1}$ and returns $\Delta K$.
fn esh_kick_in_place(
    u: &mut [f64],
    g_tilde: &[f64],
    half_eps: f64,
    e_buf: &mut [f64],
    u_perp: &mut [f64],
) -> SoResult<f64> {
    let dim = u.len();
    let c = (dim - 1) as f64;
    let g_norm = so_linalg::l2_norm(g_tilde);
    if !g_norm.is_finite() {
        return Err(SoError::NumericalInstability(
            "non-finite preconditioned gradient norm in MCLMC ESH kick".to_owned(),
        ));
    }
    if g_norm == 0.0 {
        return Ok(0.0);
    }

    let inv_gnorm = 1.0 / g_norm;
    for (ej, &gj) in e_buf.iter_mut().zip(g_tilde.iter()) {
        *ej = gj * inv_gnorm;
    }

    let delta = half_eps * g_norm / c;
    let u_par = so_linalg::dot_gradual(u, e_buf)?.clamp(-1.0, 1.0);
    for ((up, &uj), &ej) in u_perp.iter_mut().zip(u.iter()).zip(e_buf.iter()) {
        *up = uj - u_par * ej;
    }
    // Use hypot-scaled l2_norm rather than dot(u_perp, u_perp) to avoid
    // linearspan long_dot subnormal underflow aborts at dim >= 512.
    let rho_perp = so_linalg::l2_norm(u_perp);
    if !rho_perp.is_finite() {
        return Err(SoError::NumericalInstability(
            "non-finite perpendicular velocity norm in MCLMC ESH kick".to_owned(),
        ));
    }

    let (one_plus, one_minus) = if u_par < 0.0 {
        if rho_perp == 0.0 {
            for (uj, &ej) in u.iter_mut().zip(e_buf.iter()) {
                *uj = -ej;
            }
            return Ok(-c * delta);
        }
        let om = 1.0 - u_par;
        let r = rho_perp / om.sqrt();
        let op = r * r;
        if op == 0.0 {
            for (uj, &ej) in u.iter_mut().zip(e_buf.iter()) {
                *uj = -ej;
            }
            return Ok(-c * delta);
        }
        (op, om)
    } else {
        let op = 1.0 + u_par;
        let r = rho_perp / op.sqrt();
        let om = r * r;
        (op, om)
    };

    let exp_neg_delta = (-delta).exp();
    let exp_neg_2delta = exp_neg_delta * exp_neg_delta;
    let denom = one_plus + one_minus * exp_neg_2delta;
    if !denom.is_finite() || denom <= 0.0 {
        return Err(SoError::NumericalInstability(
            "degenerate ESH denominator in MCLMC kick".to_owned(),
        ));
    }

    let coeff_perp = (2.0 * exp_neg_delta) / denom;
    let coeff_par = (one_plus - one_minus * exp_neg_2delta) / denom;
    for ((uj, &up), &ej) in u.iter_mut().zip(u_perp.iter()).zip(e_buf.iter()) {
        *uj = coeff_perp * up + coeff_par * ej;
    }
    let u_norm = so_linalg::l2_norm(u);
    if !u_norm.is_finite() || u_norm <= 0.0 {
        return Err(SoError::NumericalInstability(
            "degenerate unit velocity after MCLMC ESH kick".to_owned(),
        ));
    }
    so_linalg::scal(1.0 / u_norm, u);

    let delta_k = c * (delta + (0.5 * denom).ln());
    if !delta_k.is_finite() {
        return Err(SoError::NumericalInstability(
            "non-finite kinetic energy increment in MCLMC ESH kick".to_owned(),
        ));
    }
    Ok(delta_k)
}

/// Pre-allocated per-chain scratch for zero-allocation MCLMC steps.
struct MclmcWorkspace {
    q_tilde: Vec<f64>,
    q_tilde_next: Vec<f64>,
    q_next: Vec<f64>,
    g_tilde: Vec<f64>,
    g_next: Vec<f64>,
    u: Vec<f64>,
    u_trial: Vec<f64>,
    e_buf: Vec<f64>,
    u_perp: Vec<f64>,
}

impl MclmcWorkspace {
    fn new(dim: usize) -> Self {
        Self {
            q_tilde: vec![0.0_f64; dim],
            q_tilde_next: vec![0.0_f64; dim],
            q_next: vec![0.0_f64; dim],
            g_tilde: vec![0.0_f64; dim],
            g_next: vec![0.0_f64; dim],
            u: vec![0.0_f64; dim],
            u_trial: vec![0.0_f64; dim],
            e_buf: vec![0.0_f64; dim],
            u_perp: vec![0.0_f64; dim],
        }
    }
}

/// Execute one ESH leapfrog step (`Kick(eps/2) -> Drift(eps) -> Kick(eps/2)`) plus
/// Haar-preserving partial refreshment with dimension-scaled $\nu = \sqrt{(e^{2\epsilon/L} - 1)/d}$.
///
/// When `warmup_max_abs_de` is `Some(limit)` (strictly during warmup), steps whose
/// energy error exceeds `limit` or whose `eevpd` overflows are rejected *before*
/// committing `q_next`, preventing unpreconditioned warmup jumps from stranding the chain.
/// Post-warmup sampling always passes `None` (100% unadjusted).
#[allow(
    clippy::too_many_arguments,
    reason = "Zero-allocation MCLMC ESH leapfrog + partial refreshment step"
)]
fn mclmc_step(
    eval: &mut dyn LogDensityEval,
    q: &mut [f64],
    lp: &mut f64,
    grad: &mut [f64],
    sqrt_d: &[f64],
    eps: f64,
    l_scale: f64,
    warmup_max_abs_de: Option<f64>,
    ws: &mut MclmcWorkspace,
    rng: &mut SoRng,
) -> SoResult<f64> {
    let dim = q.len();
    let half_eps = 0.5 * eps;

    ws.u_trial.copy_from_slice(&ws.u);
    let dk1 = esh_kick_in_place(
        &mut ws.u_trial,
        &ws.g_tilde,
        half_eps,
        &mut ws.e_buf,
        &mut ws.u_perp,
    )?;

    for j in 0..dim {
        let qt = ws.q_tilde[j] + eps * ws.u_trial[j];
        ws.q_tilde_next[j] = qt;
        ws.q_next[j] = sqrt_d[j] * qt;
    }

    let lp_new = eval.eval_logp_and_grad(&ws.q_next, &mut ws.g_next)?;
    if !lp_new.is_finite() || !ws.g_next.iter().all(|g| g.is_finite()) {
        return Err(SoError::NumericalInstability(
            "non-finite log-density or gradient during MCLMC drift".to_owned(),
        ));
    }

    for j in 0..dim {
        ws.g_tilde[j] = sqrt_d[j] * ws.g_next[j];
    }

    let dk2 = esh_kick_in_place(
        &mut ws.u_trial,
        &ws.g_tilde,
        half_eps,
        &mut ws.e_buf,
        &mut ws.u_perp,
    )?;

    let delta_e = (*lp - lp_new) + (dk1 + dk2);
    if !delta_e.is_finite() {
        return Err(SoError::NumericalInstability(
            "non-finite virtual energy error in MCLMC".to_owned(),
        ));
    }
    if let Some(limit) = warmup_max_abs_de {
        let scaled = delta_e / (dim as f64).sqrt();
        if !(scaled * scaled).is_finite() || delta_e.abs() > limit {
            return Err(SoError::NumericalInstability(
                "warmup energy error explosion in MCLMC".to_owned(),
            ));
        }
    }

    // Commit state.
    q.copy_from_slice(&ws.q_next);
    grad.copy_from_slice(&ws.g_next);
    *lp = lp_new;
    ws.q_tilde.copy_from_slice(&ws.q_tilde_next);
    ws.u.copy_from_slice(&ws.u_trial);

    // Haar-preserving partial momentum refreshment with dimension-scaled nu.
    let exp_arg = (2.0 * eps / l_scale).min(500.0);
    let nu = (exp_arg.exp_m1() / (dim as f64)).max(0.0).sqrt();
    if nu > 0.0 {
        for uj in ws.u.iter_mut() {
            *uj += nu * rng.standard_normal();
        }
        let u_norm = so_linalg::l2_norm(&ws.u);
        if u_norm.is_finite() && u_norm > 0.0 {
            so_linalg::scal(1.0 / u_norm, &mut ws.u);
        } else {
            sample_haar_unit_into(rng, &mut ws.u)?;
        }
    }

    Ok(delta_e)
}

/// Sample from any differentiable [`LogDensity`] with `dim >= 2` using multi-chain
/// Rayon-parallel unadjusted Microcanonical Langevin Monte Carlo (MCLMC; Robnik,
/// De Luca, Silverstein & Seljak 2023).
///
/// MCLMC is an **unadjusted** kinetic sampler ($O(\epsilon^2)$ discretization bias, zero
/// Metropolis–Hastings correction). The returned [`InferenceData`] always attaches
/// [`MclmcDiagnostics`] (`unadjusted: true`, per-chain `eevpd`, `l_adapted`, `step_size`).
/// If any chain's post-warmup energy error variance per dimension exceeds
/// `config.max_eevpd`, returns [`SoError::ConvergenceFailure`].
///
/// # Errors
///
/// - Returns [`SoError::InvalidInput`] if `target.dim() < 2` or `config` is invalid.
/// - Returns [`SoError::ConvergenceFailure`] if post-warmup `eevpd > config.max_eevpd`.
/// - Returns [`SoError::NumericalInstability`] if initialization fails.
pub fn sample_mclmc<D: LogDensity + ?Sized>(
    target: &D,
    config: &MclmcConfig,
) -> SoResult<InferenceData> {
    let dim = target.dim();
    config.validate(dim)?;
    let n_params = target.output_dim();
    let df = dim as f64;
    let streams = SoRng::seed(config.seed).split_streams(config.n_chains);

    let chain_results: SoResult<Vec<(ChainOutput, f64, f64, f64)>> = streams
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

            let mut d_diag = vec![1.0_f64; dim];
            let mut sqrt_d = vec![1.0_f64; dim];
            let mut ws = MclmcWorkspace::new(dim);
            ws.q_tilde.copy_from_slice(&q);
            ws.g_tilde.copy_from_slice(&grad);
            sample_haar_unit_into(&mut rng, &mut ws.u)?;

            let mut eps = config
                .init_step_size
                .unwrap_or_else(|| (0.25 * df.powf(0.25)).clamp(0.05, 1.0));
            let mut l_scale = config.init_l.unwrap_or_else(|| df.sqrt());

            // Warmup phases:
            // Phase 1 [0 .. p1): adapt diagonal Fisher preconditioner D & step size eps
            // Phase 2 [p1 .. p2): refine eps & estimate momentum decoherence scale L
            // Phase 3 [p2 .. n_warmup): fine-tune eps with frozen D and L
            let p1 = if config.adapt_mass_matrix {
                config.n_warmup / 2
            } else {
                0
            };
            let p2 = p1 + (config.n_warmup.saturating_sub(p1) * 3) / 5;
            let p1_mid = p1 / 2;

            let mut fisher_buf = if config.adapt_mass_matrix && p1 >= 4 {
                FisherWindowBuffer::new(dim, p1.min(200))
            } else {
                FisherWindowBuffer::new(0, 2)
            };
            let mut qt_welford = WelfordCov::new(dim, false);
            let mut eevpd_ema = config.target_eevpd;

            let sqrt_df = df.sqrt();
            for iter in 0..config.n_warmup {
                let step_res = mclmc_step(
                    eval.as_mut(),
                    &mut q,
                    &mut lp,
                    &mut grad,
                    &sqrt_d,
                    eps,
                    l_scale,
                    Some(1000.0),
                    &mut ws,
                    &mut rng,
                );
                match step_res {
                    Ok(de) => {
                        let scaled = de / sqrt_df;
                        let inst_eevpd = scaled * scaled;
                        let eta = if iter < p2 { 0.15 } else { 0.05 };
                        eevpd_ema = (1.0 - eta) * eevpd_ema + eta * inst_eevpd;
                        if (iter + 1).is_multiple_of(4) && eevpd_ema.is_finite() {
                            let ratio =
                                (config.target_eevpd / eevpd_ema.max(1e-18)).powf(1.0 / 6.0);
                            let damped = ratio.clamp(0.75, 1.35);
                            eps = (eps * damped).clamp(1e-12, 1e6);
                        }
                    }
                    Err(_) => {
                        // Restore preconditioned g_tilde and shrink step size cleanly without committing q_next.
                        for j in 0..dim {
                            ws.g_tilde[j] = sqrt_d[j] * grad[j];
                        }
                        sample_haar_unit_into(&mut rng, &mut ws.u)?;
                        eps = (0.5 * eps).clamp(1e-12, 1e6);
                    }
                }

                if config.adapt_mass_matrix && iter < p1 && iter >= 4 {
                    fisher_buf.push(&q, &grad);
                    if (iter + 1 == p1_mid && p1_mid >= 20) || iter + 1 == p1 {
                        if let Some(new_d) = fisher_buf.fit_fisher_diag(&d_diag)? {
                            let med_ratio = median_diag_scale_ratio(&d_diag, &new_d);
                            d_diag = new_d;
                            for j in 0..dim {
                                sqrt_d[j] = d_diag[j].sqrt();
                                ws.q_tilde[j] = q[j] / sqrt_d[j];
                                ws.g_tilde[j] = sqrt_d[j] * grad[j];
                            }
                            eps = (eps * med_ratio).clamp(1e-12, 1e6);
                            eevpd_ema = config.target_eevpd;
                        }
                        fisher_buf.reset();
                    }
                }

                if config.init_l.is_none() && iter >= p1 && iter < p2 {
                    qt_welford.add_sample(&ws.q_tilde);
                    if iter + 1 == p2
                        && let Some(vars) = qt_welford.regularized_var()
                    {
                        let mean_var = vars.iter().sum::<f64>() / df;
                        if mean_var.is_finite() && mean_var > 0.0 {
                            l_scale = (df.sqrt() * mean_var.sqrt())
                                .max(eps)
                                .clamp(1e-12, 1e6 * df.sqrt());
                        }
                    }
                }
            }

            let mut param_major_draws = vec![0.0_f64; n_params * config.n_draws];
            let mut param_major_unconstrained = vec![0.0_f64; dim * config.n_draws];
            let mut constrain_buf = vec![0.0_f64; n_params];
            let mut lps = Vec::with_capacity(config.n_draws);
            let mut energies = Vec::with_capacity(config.n_draws);
            let mut divergings = Vec::with_capacity(config.n_draws);
            let mut depths = Vec::with_capacity(config.n_draws);
            let mut step_sizes = Vec::with_capacity(config.n_draws);
            let mut accept_stats = Vec::with_capacity(config.n_draws);
            let mut n_leapfrogs = Vec::with_capacity(config.n_draws);

            let mut de_mean = 0.0_f64;
            let mut de_m2 = 0.0_f64;
            let mut de_count = 0usize;
            let mut any_diverged = false;

            for draw_idx in 0..config.n_draws {
                match mclmc_step(
                    eval.as_mut(),
                    &mut q,
                    &mut lp,
                    &mut grad,
                    &sqrt_d,
                    eps,
                    l_scale,
                    None,
                    &mut ws,
                    &mut rng,
                ) {
                    Ok(de) => {
                        de_count += 1;
                        let n = de_count as f64;
                        let delta = de - de_mean;
                        de_mean += delta / n;
                        let delta2 = de - de_mean;
                        de_m2 += delta * delta2;
                        divergings.push(false);
                    }
                    Err(_) => {
                        any_diverged = true;
                        for j in 0..dim {
                            ws.g_tilde[j] = sqrt_d[j] * grad[j];
                        }
                        divergings.push(true);
                    }
                }

                record_chain_draw(
                    target,
                    eval.as_mut(),
                    &q,
                    &mut constrain_buf,
                    &mut param_major_draws,
                    &mut param_major_unconstrained,
                    draw_idx,
                    config.n_draws,
                )?;
                lps.push(lp);
                energies.push(-lp);
                depths.push(0);
                step_sizes.push(eps);
                accept_stats.push(1.0);
                n_leapfrogs.push(1);
            }

            let eevpd_chain = if any_diverged || de_count == 0 {
                f64::INFINITY
            } else if de_count == 1 {
                (de_mean * de_mean) / df
            } else {
                (de_m2 / ((de_count - 1) as f64)) / df
            };

            Ok((
                ChainOutput {
                    param_major_draws,
                    param_major_unconstrained,
                    n_draws: config.n_draws,
                    lp: lps,
                    energy: energies,
                    diverging: divergings,
                    tree_depth: depths,
                    step_size: step_sizes,
                    accept_stat: accept_stats,
                    n_leapfrog: n_leapfrogs,
                },
                eevpd_chain,
                l_scale,
                eps,
            ))
        })
        .collect();

    let results = chain_results?;
    let mut chains = Vec::with_capacity(results.len());
    let mut eevpds = Vec::with_capacity(results.len());
    let mut l_adapted = Vec::with_capacity(results.len());
    let mut adapted_eps = Vec::with_capacity(results.len());

    for (c_idx, (ch, ev, l_val, e_val)) in results.into_iter().enumerate() {
        if !ev.is_finite() || ev > config.max_eevpd {
            return Err(SoError::ConvergenceFailure {
                algorithm: "sample_mclmc".to_owned(),
                iterations: config.n_warmup + config.n_draws,
                detail: format!(
                    "chain {c_idx} post-warmup eevpd={ev:.4e} exceeded max_eevpd={:.4e}; decrease step size or use adjusted NUTS/WALNUTS",
                    config.max_eevpd
                ),
            });
        }
        chains.push(ch);
        eevpds.push(ev);
        l_adapted.push(l_val);
        adapted_eps.push(e_val);
    }

    let diag = MclmcDiagnostics {
        unadjusted: true,
        eevpd: eevpds,
        l_adapted,
        step_size: adapted_eps,
    };

    assemble_inference_data(
        target,
        chains,
        config.n_warmup,
        config.compute_log_lik,
        Some(diag),
        Some(config.seed),
        "mclmc",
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
    if !config.init_radius.is_finite() || config.init_radius < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "HmcConfig::init_radius must be finite and non-negative, got {}",
            config.init_radius
        )));
    }
    if let Some(ref z0) = config.init {
        if z0.len() != dim {
            return Err(SoError::DimensionMismatch {
                context: "HmcConfig::init".to_owned(),
                expected: dim,
                actual: z0.len(),
            });
        }
        validate_finite_slice("init", z0)?;
    }

    let streams = SoRng::seed(config.seed).split_streams(config.n_chains);
    let windows = stan_slow_windows(config.n_warmup, config.mass_matrix);
    let n_params = target.output_dim();
    let max_rank = metric_max_rank(config.mass_matrix, dim);
    let m_max = max_rank.saturating_mul(2).max(80);
    let use_fisher = matches!(
        config.mass_matrix,
        MassMatrixKind::FisherDiag | MassMatrixKind::LowRank { .. }
    );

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
            let mut tmp_k = vec![0.0_f64; max_rank];
            let init_eps = match config.init_step_size {
                Some(e) => e,
                None => find_reasonable_epsilon(
                    eval.as_mut(),
                    &metric,
                    &q,
                    lp,
                    &grad,
                    &mut tmp_k,
                    &mut rng,
                )?,
            };
            let mut eps = init_eps;
            let mut da = DualAveraging::new(eps, config.target_accept);
            let mut welford = WelfordCov::new(dim, config.mass_matrix == MassMatrixKind::Dense);
            let mut fisher_buf = if use_fisher {
                FisherWindowBuffer::new(dim, m_max)
            } else {
                FisherWindowBuffer::new(0, 2)
            };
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
                                 tk: &mut [f64],
                                 r: &mut SoRng|
             -> SoResult<(f64, bool, f64)> {
                met.sample_momentum_into(r, &mut p, tk)?;
                let h0 = -(*lp_st) + met.kinetic_energy(&p, &mut v_scratch, tk)?;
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
                        tk,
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
                    return Ok((h0, true, 0.0));
                }
                let h1 = -lp_prop + met.trial_energy(&p, &mut v_scratch, tk)?;
                let delta_h = h1 - h0;
                if !h1.is_finite() || !delta_h.is_finite() || delta_h > config.max_delta_h {
                    return Ok((h0, true, 0.0));
                }
                let log_acc = (-delta_h).min(0.0);
                let acc_prob = log_acc.exp();
                if r.next_f64().ln() < log_acc {
                    q_st.copy_from_slice(&q_prop);
                    g_st.copy_from_slice(&g_prop);
                    *lp_st = lp_prop;
                    Ok((h1, false, acc_prob))
                } else {
                    Ok((h0, false, acc_prob))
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
                    &mut tmp_k,
                    &mut rng,
                )?;
                eps = da.update(acc);
                if let Some(&(w_start, w_end)) = windows.get(win_idx) {
                    if iter >= w_start && iter < w_end {
                        if use_fisher {
                            fisher_buf.push(&q, &grad);
                        } else {
                            welford.add_sample(&q);
                        }
                    }
                    if iter + 1 == w_end {
                        finalize_metric_window(
                            config.mass_matrix,
                            &mut welford,
                            &mut fisher_buf,
                            &mut metric,
                            eval.as_mut(),
                            &q,
                            lp,
                            &grad,
                            &mut da,
                            &mut eps,
                            &mut tmp_k,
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

            let mut param_major_draws = vec![0.0_f64; n_params * config.n_draws];
            let mut param_major_unconstrained = vec![0.0_f64; dim * config.n_draws];
            let mut constrain_buf = vec![0.0_f64; n_params];
            let mut lps = Vec::with_capacity(config.n_draws);
            let mut energies = Vec::with_capacity(config.n_draws);
            let mut divergings = Vec::with_capacity(config.n_draws);
            let mut depths = Vec::with_capacity(config.n_draws);
            let mut step_sizes = Vec::with_capacity(config.n_draws);
            let mut accept_stats = Vec::with_capacity(config.n_draws);
            let mut n_leapfrogs = Vec::with_capacity(config.n_draws);

            for draw_idx in 0..config.n_draws {
                let (energy, div, acc) = step_once(
                    eval.as_mut(),
                    fixed_eps,
                    &mut q,
                    &mut lp,
                    &mut grad,
                    &metric,
                    &mut tmp_k,
                    &mut rng,
                )?;
                record_chain_draw(
                    target,
                    eval.as_mut(),
                    &q,
                    &mut constrain_buf,
                    &mut param_major_draws,
                    &mut param_major_unconstrained,
                    draw_idx,
                    config.n_draws,
                )?;
                lps.push(lp);
                energies.push(energy);
                divergings.push(div);
                depths.push(0);
                step_sizes.push(fixed_eps);
                accept_stats.push(acc);
                n_leapfrogs.push(config.n_leapfrog);
            }

            Ok(ChainOutput {
                param_major_draws,
                param_major_unconstrained,
                n_draws: config.n_draws,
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
        None,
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

    let n_params = target.output_dim();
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

            let mut param_major_draws = vec![0.0_f64; n_params * config.n_draws];
            let mut param_major_unconstrained = vec![0.0_f64; dim * config.n_draws];
            let mut constrain_buf = vec![0.0_f64; n_params];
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
                    let draw_idx = iter - config.n_warmup;
                    let mean_w = widths.iter().sum::<f64>() / (dim as f64);
                    record_chain_draw(
                        target,
                        eval.as_mut(),
                        &z,
                        &mut constrain_buf,
                        &mut param_major_draws,
                        &mut param_major_unconstrained,
                        draw_idx,
                        config.n_draws,
                    )?;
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
                param_major_draws,
                param_major_unconstrained,
                n_draws: config.n_draws,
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
        None,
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

    let n_params = target.output_dim();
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
            let mut param_major_draws = vec![0.0_f64; n_params * config.n_draws];
            let mut param_major_unconstrained = vec![0.0_f64; dim * config.n_draws];
            let mut constrain_buf = vec![0.0_f64; n_params];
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
                so_linalg::trmv_lower_in_place(chol_l.as_ref(), &mut xi)?;
                z_prop.copy_from_slice(&z);
                so_linalg::axpy(scale, &xi, &mut z_prop)?;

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
                    let draw_idx = iter - config.n_warmup;
                    record_chain_draw(
                        target,
                        eval.as_mut(),
                        &z,
                        &mut constrain_buf,
                        &mut param_major_draws,
                        &mut param_major_unconstrained,
                        draw_idx,
                        config.n_draws,
                    )?;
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
                param_major_draws,
                param_major_unconstrained,
                n_draws: config.n_draws,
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
        None,
        Some(config.seed),
        "metropolis",
    )
}

// =============================================================================
// Internal Mathematical Verification Hooks (Test-Only)
// =============================================================================

#[cfg(test)]
pub(crate) struct LowRankProbe {
    pub(crate) d_diag: Vec<f64>,
    pub(crate) sigma: Vec<f64>,
    pub(crate) velocity: Vec<f64>,
    pub(crate) kinetic_energy: f64,
}

#[cfg(test)]
pub(crate) fn probe_fisher_diag(
    dim: usize,
    m: usize,
    z_samples: &[f64],
    g_samples: &[f64],
    prev_d: &[f64],
) -> SoResult<Vec<f64>> {
    let (d, _, _) = compute_fisher_diag_from_slices(dim, m, z_samples, g_samples, prev_d)?;
    Ok(d)
}

#[cfg(test)]
pub(crate) fn probe_median_diag_scale_ratio(d_old: &[f64], d_new: &[f64]) -> f64 {
    median_diag_scale_ratio(d_old, d_new)
}

#[cfg(test)]
pub(crate) fn probe_esh_kick(u: &mut [f64], g_tilde: &[f64], half_eps: f64) -> SoResult<f64> {
    let dim = u.len();
    let mut e_buf = vec![0.0_f64; dim];
    let mut u_perp = vec![0.0_f64; dim];
    esh_kick_in_place(u, g_tilde, half_eps, &mut e_buf, &mut u_perp)
}

#[cfg(test)]
pub(crate) fn probe_fisher_low_rank(
    dim: usize,
    m: usize,
    z_samples: &[f64],
    g_samples: &[f64],
    prev_d: &[f64],
    max_rank: usize,
    p: &[f64],
) -> SoResult<LowRankProbe> {
    let metric =
        compute_fisher_low_rank_from_slices(dim, m, z_samples, g_samples, prev_d, max_rank)?;
    let mut v = vec![0.0_f64; dim];
    let mut tmp_k = vec![0.0_f64; max_rank];
    metric.velocity_into(p, &mut v, &mut tmp_k)?;
    let ke = metric.kinetic_energy(p, &mut vec![0.0_f64; dim], &mut tmp_k)?;
    let (d_diag, sigma) = match metric {
        EuclideanMetric::LowRank {
            inv_mass_diag,
            sigma,
            ..
        } => (inv_mass_diag, sigma),
        EuclideanMetric::Diagonal { inv_mass, .. } => (inv_mass, Vec::new()),
        _ => (vec![1.0; dim], Vec::new()),
    };
    Ok(LowRankProbe {
        d_diag,
        sigma,
        velocity: v,
        kinetic_energy: ke,
    })
}

/// Evaluate exact forward/backward probability balance of a single WALNUTS macro-step
/// at fixed level `ell` on any target, returning the maximum relative discrepancy
/// `|(H(z') - H(z)) - (ln P(ell|S(z')) - ln P(ell|z)) - (-log_w_delta)|` and
/// the explicit symplectic reversibility discrepancy `|E_ell(S(z')) - E_ell(z)|`.
#[cfg(test)]
#[allow(
    clippy::too_many_arguments,
    reason = "test-only WALNUTS pointwise detailed-balance probe"
)]
pub(crate) fn probe_walnuts_detailed_balance<D: LogDensity + ?Sized>(
    target: &D,
    q0: &[f64],
    p0: &[f64],
    eps: f64,
    ell: usize,
    max_halving_level: usize,
    tau_micro: f64,
    p_max: f64,
) -> SoResult<(f64, f64)> {
    type LeapfrogState = (Vec<f64>, Vec<f64>, Vec<f64>, f64);
    let dim = target.dim();
    let metric = EuclideanMetric::unit(dim);
    let mut eval = target.make_evaluator();
    let mut g0 = vec![0.0_f64; dim];
    let lp0 = eval.eval_logp_and_grad(q0, &mut g0)?;
    let mut v_scratch = vec![0.0_f64; dim];
    let mut tmp_k = Vec::new();
    let h0 = -lp0 + metric.kinetic_energy(p0, &mut v_scratch, &mut tmp_k)?;

    let run_level = |ev: &mut dyn LogDensityEval,
                     q_in: &[f64],
                     p_in: &[f64],
                     g_in: &[f64],
                     level: usize|
     -> SoResult<LeapfrogState> {
        let mut q = q_in.to_vec();
        let mut p = p_in.to_vec();
        let mut g = g_in.to_vec();
        let mut vs = vec![0.0_f64; dim];
        let mut tk = Vec::new();
        let n_sub = 1usize << level;
        let h_sub = eps / (n_sub as f64);
        let mut lp_out = 0.0_f64;
        for _ in 0..n_sub {
            lp_out = leapfrog_step(ev, &metric, &mut q, &mut p, &mut g, &mut vs, &mut tk, h_sub)?;
        }
        let h_out = -lp_out + metric.kinetic_energy(&p, &mut vs, &mut tk)?;
        Ok((q, p, g, h_out))
    };

    // Forward probabilities for k = 0..=ell from z0.
    let mut log_p_fwd = 0.0_f64;
    for k in 0..ell {
        let (_, _, _, h_k) = run_level(eval.as_mut(), q0, p0, &g0, k)?;
        let sp = walnuts_stop_prob((h_k - h0).abs(), tau_micro, p_max);
        log_p_fwd += (-sp).ln_1p();
    }
    let (q1, p1, g1, h1) = run_level(eval.as_mut(), q0, p0, &g0, ell)?;
    let e_fwd = (h1 - h0).abs();
    if ell < max_halving_level {
        log_p_fwd += walnuts_stop_prob(e_fwd, tau_micro, p_max).ln();
    }

    // Backward probabilities for k = 0..=ell from S(z1) = (q1, -p1).
    let neg_p1: Vec<f64> = p1.iter().map(|&v| -v).collect();
    let mut log_p_bwd = 0.0_f64;
    for k in 0..ell {
        let (_, _, _, h_k) = run_level(eval.as_mut(), &q1, &neg_p1, &g1, k)?;
        let sp = walnuts_stop_prob((h_k - h1).abs(), tau_micro, p_max);
        log_p_bwd += (-sp).ln_1p();
    }
    let (_, _, _, h_back) = run_level(eval.as_mut(), &q1, &neg_p1, &g1, ell)?;
    let e_bwd = (h_back - h1).abs();
    if ell < max_halving_level {
        log_p_bwd += walnuts_stop_prob(e_bwd, tau_micro, p_max).ln();
    }

    // Exact detailed-balance check: pi(z0) P(ell|z0) * exp(log_w_delta) == pi(S(z1)) P(ell|S(z1)).
    // Since log_w_delta = -(h1 - h0) + (log_p_bwd - log_p_fwd), compare directly against
    // the telescoping survival-only formula used in walnuts_macro_step:
    let mut log_surv_fwd = 0.0_f64;
    let mut log_surv_bwd = 0.0_f64;
    for k in 0..ell {
        let (_, _, _, hf) = run_level(eval.as_mut(), q0, p0, &g0, k)?;
        let (_, _, _, hb) = run_level(eval.as_mut(), &q1, &neg_p1, &g1, k)?;
        log_surv_fwd += (-walnuts_stop_prob((hf - h0).abs(), tau_micro, p_max)).ln_1p();
        log_surv_bwd += (-walnuts_stop_prob((hb - h1).abs(), tau_micro, p_max)).ln_1p();
    }
    let log_lhs = -h0 + log_p_fwd + (-(h1 - h0) + (log_surv_bwd - log_surv_fwd));
    let log_rhs = -h1 + log_p_bwd;
    let db_err = (log_lhs - log_rhs).abs();
    let sym_err = (e_bwd - e_fwd).abs();
    Ok((db_err, sym_err))
}
