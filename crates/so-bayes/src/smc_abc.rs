//! Adaptive Sequential Monte Carlo Approximate Bayesian Computation (SMC-ABC)
//! following Del Moral, Doucet & Jasra (2012), *An adaptive sequential Monte Carlo
//! method for approximate Bayesian computation*, Statistics and Computing 22(5): 1009–1020.
//!
//! Features:
//! - Likelihood-free simulator interface ([`AbcTarget`] and [`ClosureAbcTarget`]) supporting
//!   $M \ge 1$ replicates per particle (`n_replicates`) for alive-count pseudo-marginal weights.
//! - Calibrated summary distances ([`AbcDistance::Euclidean`],
//!   [`AbcDistance::WeightedEuclidean`] with consistent MAD/SD Stage-0 calibration, and
//!   [`AbcDistance::Mahalanobis`] with Stage-0 shrinkage-regularized Cholesky whitening).
//! - Underflow-free log-space importance weights and MH ratios for
//!   [`AbcKernel::UniformIndicator`], [`AbcKernel::Gaussian`], and
//!   [`AbcKernel::Epanechnikov`].
//! - Exact ESS-bisected adaptive tolerance schedule $\epsilon_0 > \epsilon_1 > \dots \ge \epsilon_{\text{target}}$,
//!   conditional systematic resampling with consistent kernel-cache telescoping, adaptive
//!   empirical-covariance pseudo-marginal MH rejuvenation, and bit-reproducible multi-chain
//!   Rayon parallelism via [`SoRng::split_streams`].

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfigBuilder, SoError, SoResult, SoRng, validate_finite_slice, validate_positive};
use so_linalg::{CholeskySolver, Mat, l2_norm, solve_lower_in_place, validate_finite_mat};
use so_special::logsumexp;

use crate::mcmc::{InferenceData, SampleStats, proposal_factor};

/// Normal-consistent MAD scaling factor $1 / \Phi^{-1}(0.75)$.
const MAD_SCALE: f64 = 1.482_602_218_505_601_8;

// =============================================================================
// Likelihood-Free Simulator Target Trait & Closure Wrapper
// =============================================================================

/// Likelihood-free Bayesian target exposing prior sampling/density and forward summary
/// simulation for [`sample_smc_abc`].
pub trait AbcTarget: Sync {
    /// Unconstrained parameter dimension $d \ge 1$.
    fn dim(&self) -> usize;

    /// Constrained output parameter names.
    fn param_names(&self) -> Vec<String> {
        (0..self.dim()).map(|i| format!("z[{i}]")).collect()
    }

    /// Map an unconstrained parameter vector $z \in \mathbb{R}^d$ to constrained output space.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `z.len() != self.dim()`.
    fn constrain(&self, z: &[f64]) -> SoResult<Vec<f64>> {
        if z.len() != self.dim() {
            return Err(SoError::DimensionMismatch {
                context: "AbcTarget::constrain".to_owned(),
                expected: self.dim(),
                actual: z.len(),
            });
        }
        Ok(z.to_vec())
    }

    /// Draw an exact sample from the unconstrained prior $z \sim p_0(z)$.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if prior sampling fails.
    fn sample_prior_unconstrained(&self, rng: &mut SoRng) -> SoResult<Vec<f64>>;

    /// Evaluate the unconstrained prior log-density $\ln p_0(z)$ (may return `f64::NEG_INFINITY`
    /// outside prior support to trigger immediate MH rejection).
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on dimension mismatch or evaluation failure.
    fn log_prior_unconstrained(&self, z: &[f64]) -> SoResult<f64>;

    /// Observed summary statistic vector $s_{\text{obs}} \in \mathbb{R}^{d_s}$.
    fn observed_summary(&self) -> &[f64];

    /// Simulate one summary statistic vector $s \sim p(s \mid z)$ into `out`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on invalid inputs or simulation failure.
    fn simulate_summary(&self, z: &[f64], rng: &mut SoRng, out: &mut [f64]) -> SoResult<()>;
}

/// Ergonomic closure-backed [`AbcTarget`] for rapid likelihood-free inference.
pub struct ClosureAbcTarget<FS, FL, FSim> {
    dim: usize,
    names: Vec<String>,
    observed_summary: Vec<f64>,
    sample_prior: FS,
    log_prior: FL,
    simulate: FSim,
}

impl<FS, FL, FSim> ClosureAbcTarget<FS, FL, FSim>
where
    FS: Fn(&mut SoRng) -> SoResult<Vec<f64>> + Sync,
    FL: Fn(&[f64]) -> SoResult<f64> + Sync,
    FSim: Fn(&[f64], &mut SoRng, &mut [f64]) -> SoResult<()> + Sync,
{
    /// Construct a closure-backed [`AbcTarget`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `dim == 0` or `observed_summary` is empty, or
    /// [`SoError::NonFiniteInput`] if `observed_summary` contains non-finite values.
    pub fn new(
        dim: usize,
        observed_summary: Vec<f64>,
        sample_prior: FS,
        log_prior: FL,
        simulate: FSim,
    ) -> SoResult<Self> {
        if dim == 0 {
            return Err(SoError::InvalidInput(
                "ClosureAbcTarget requires dim >= 1".to_owned(),
            ));
        }
        if observed_summary.is_empty() {
            return Err(SoError::InvalidInput(
                "ClosureAbcTarget requires non-empty observed_summary".to_owned(),
            ));
        }
        validate_finite_slice("observed_summary", &observed_summary)?;
        let names = (0..dim).map(|i| format!("theta[{i}]")).collect();
        Ok(Self {
            dim,
            names,
            observed_summary,
            sample_prior,
            log_prior,
            simulate,
        })
    }

    /// Override output parameter names.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `names.len() != self.dim`.
    pub fn with_names(mut self, names: Vec<String>) -> SoResult<Self> {
        if names.len() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "ClosureAbcTarget::with_names".to_owned(),
                expected: self.dim,
                actual: names.len(),
            });
        }
        self.names = names;
        Ok(self)
    }
}

impl<FS, FL, FSim> AbcTarget for ClosureAbcTarget<FS, FL, FSim>
where
    FS: Fn(&mut SoRng) -> SoResult<Vec<f64>> + Sync,
    FL: Fn(&[f64]) -> SoResult<f64> + Sync,
    FSim: Fn(&[f64], &mut SoRng, &mut [f64]) -> SoResult<()> + Sync,
{
    fn dim(&self) -> usize {
        self.dim
    }

    fn param_names(&self) -> Vec<String> {
        self.names.clone()
    }

    fn sample_prior_unconstrained(&self, rng: &mut SoRng) -> SoResult<Vec<f64>> {
        (self.sample_prior)(rng)
    }

    fn log_prior_unconstrained(&self, z: &[f64]) -> SoResult<f64> {
        (self.log_prior)(z)
    }

    fn observed_summary(&self) -> &[f64] {
        &self.observed_summary
    }

    fn simulate_summary(&self, z: &[f64], rng: &mut SoRng, out: &mut [f64]) -> SoResult<()> {
        (self.simulate)(z, rng, out)
    }
}

// =============================================================================
// Distance Metrics, Kernels, Configuration & Result Structures
// =============================================================================

/// Discrepancy metric $\rho(s, s_{\text{obs}})$ on summary statistics.
#[derive(Debug, Clone)]
pub enum AbcDistance {
    /// Unweighted Euclidean distance $\|s - s_{\text{obs}}\|_2$.
    Euclidean,
    /// Coordinate-weighted Euclidean distance $\sqrt{\sum_k ((s_k - s_{\text{obs}, k}) / \sigma_k)^2}$.
    ///
    /// When `scales` is `None`, scales are calibrated automatically from Stage-0 prior predictive
    /// summaries using consistent MAD (`use_mad = true`, falling back to sample SD if MAD is zero)
    /// or sample SD (`use_mad = false`), floored at `1e-12`.
    WeightedEuclidean {
        /// Optional explicit positive per-summary scale vector of length $d_s$.
        scales: Option<Vec<f64>>,
        /// Use consistent MAD (`1.4826 * median(|s - med|)`) when calibrating `scales` from Stage-0.
        use_mad: bool,
    },
    /// Mahalanobis distance $\|L_s^{-1}(s - s_{\text{obs}})\|_2$ where $S = L_s L_s^\top$.
    ///
    /// When `cov` is `None`, estimates a shrinkage-regularized empirical covariance from
    /// Stage-0 prior predictive summaries.
    Mahalanobis {
        /// Optional explicit SPD covariance matrix of shape `(d_s, d_s)`.
        cov: Option<Mat<f64>>,
    },
}

/// Discrepancy kernel $K_\epsilon(d)$ weighting simulated summary distances.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AbcKernel {
    /// Hard-threshold indicator $K_\epsilon(d) = \mathbf{1}\{d \le \epsilon\}$.
    UniformIndicator,
    /// Smooth Gaussian kernel $K_\epsilon(d) = \exp(-\frac{1}{2}(d / \epsilon)^2)$ evaluated
    /// strictly in log-space for both $M = 1$ and $M > 1$.
    Gaussian,
    /// Compactly supported Epanechnikov kernel $K_\epsilon(d) = \max(0, 1 - (d / \epsilon)^2)\,\mathbf{1}\{d \le \epsilon\}$.
    Epanechnikov,
}

/// Reason an SMC-ABC chain terminated its adaptive tolerance schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SmcAbcStopReason {
    /// Reached $\epsilon_t \le \epsilon_{\text{target}}$.
    ReachedTargetTolerance,
    /// Rejuvenation MH acceptance rate fell below `min_accept_rate`.
    LowAcceptanceRate,
    /// Adaptive tolerance reduction stalled ($|\epsilon_{t-1} - \epsilon_t| \le 10^{-12}\epsilon_{t-1}$).
    ToleranceStalled,
    /// Reached `max_stages` before hitting `eps_target`.
    MaxStagesReached,
}

/// Configuration for Del Moral–Doucet–Jasra (2012) adaptive SMC-ABC ([`sample_smc_abc`]).
#[derive(Debug, Clone)]
pub struct SmcAbcConfig {
    /// Number of independent parallel SMC-ABC chains (default `2`).
    pub n_chains: usize,
    /// Number of particles per chain (default `500`).
    pub n_particles: usize,
    /// Number of simulated summary replicates $M \ge 1$ per particle (default `1`).
    pub n_replicates: usize,
    /// Target ESS retention fraction $\alpha_{\text{ess}} \in \[0.05, 0.99\]$ per stage (default `0.5`).
    pub ess_reduction_factor: f64,
    /// Conditional systematic resampling threshold $\beta_{\text{resamp}} \in (0, 1\]$ (default `0.5`).
    pub resample_threshold: f64,
    /// Target final discrepancy tolerance $\epsilon_{\text{target}} > 0$ (default `1e-2`).
    pub eps_target: f64,
    /// Number of pseudo-marginal RW-MH rejuvenation steps per alive particle per stage (default `5`).
    pub n_rejuvenation_steps: usize,
    /// Early-stopping minimum MH acceptance rate threshold in `\[0, 1)` (default `0.01`).
    pub min_accept_rate: f64,
    /// Maximum number of adaptive tolerance stages (default `100`).
    pub max_stages: usize,
    /// Summary discrepancy distance metric (default [`AbcDistance::Euclidean`]).
    pub distance: AbcDistance,
    /// Discrepancy kernel (default [`AbcKernel::UniformIndicator`]).
    pub kernel: AbcKernel,
    /// Explicit deterministic seed for bit-reproducible parallel execution (default `42`).
    pub seed: u64,
}

impl Default for SmcAbcConfig {
    fn default() -> Self {
        Self {
            n_chains: 2,
            n_particles: 500,
            n_replicates: 1,
            ess_reduction_factor: 0.5,
            resample_threshold: 0.5,
            eps_target: 1e-2,
            n_rejuvenation_steps: 5,
            min_accept_rate: 0.01,
            max_stages: 100,
            distance: AbcDistance::Euclidean,
            kernel: AbcKernel::UniformIndicator,
            seed: 42,
        }
    }
}

impl SmcAbcConfig {
    /// Create a fluent [`SmcAbcConfigBuilder`] starting from [`SmcAbcConfig::default`].
    #[must_use]
    pub fn builder() -> SmcAbcConfigBuilder {
        SmcAbcConfigBuilder {
            config: Self::default(),
        }
    }

    /// Validate all SMC-ABC configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid settings.
    pub fn validate(&self) -> SoResult<()> {
        if self.n_chains == 0 || self.n_particles < 10 || self.n_replicates == 0 {
            return Err(SoError::InvalidInput(
                "SmcAbcConfig requires n_chains >= 1, n_particles >= 10, n_replicates >= 1"
                    .to_owned(),
            ));
        }
        if self.n_rejuvenation_steps == 0 || self.max_stages == 0 {
            return Err(SoError::InvalidInput(
                "SmcAbcConfig requires n_rejuvenation_steps >= 1 and max_stages >= 1".to_owned(),
            ));
        }
        if !self.ess_reduction_factor.is_finite()
            || !(0.05..=0.99).contains(&self.ess_reduction_factor)
        {
            return Err(SoError::InvalidInput(format!(
                "SmcAbcConfig::ess_reduction_factor must lie in [0.05, 0.99], got {}",
                self.ess_reduction_factor
            )));
        }
        if !self.resample_threshold.is_finite()
            || self.resample_threshold <= 0.0
            || self.resample_threshold > 1.0
        {
            return Err(SoError::InvalidInput(format!(
                "SmcAbcConfig::resample_threshold must lie in (0, 1], got {}",
                self.resample_threshold
            )));
        }
        validate_positive("SmcAbcConfig::eps_target", self.eps_target)?;
        if !self.min_accept_rate.is_finite() || !(0.0..1.0).contains(&self.min_accept_rate) {
            return Err(SoError::InvalidInput(format!(
                "SmcAbcConfig::min_accept_rate must lie in [0, 1), got {}",
                self.min_accept_rate
            )));
        }
        Ok(())
    }
}

/// Fluent builder for [`SmcAbcConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone)]
pub struct SmcAbcConfigBuilder {
    config: SmcAbcConfig,
}

impl SmcAbcConfigBuilder {
    /// Set number of parallel chains.
    #[must_use]
    pub const fn with_n_chains(mut self, n_chains: usize) -> Self {
        self.config.n_chains = n_chains;
        self
    }

    /// Set number of particles per chain.
    #[must_use]
    pub const fn with_n_particles(mut self, n_particles: usize) -> Self {
        self.config.n_particles = n_particles;
        self
    }

    /// Set number of simulated summary replicates $M \ge 1$ per particle.
    #[must_use]
    pub const fn with_n_replicates(mut self, n_replicates: usize) -> Self {
        self.config.n_replicates = n_replicates;
        self
    }

    /// Set ESS retention factor $\alpha_{\text{ess}} \in \[0.05, 0.99\]$.
    #[must_use]
    pub const fn with_ess_reduction_factor(mut self, factor: f64) -> Self {
        self.config.ess_reduction_factor = factor;
        self
    }

    /// Set conditional resampling threshold $\beta_{\text{resamp}} \in (0, 1\]$.
    #[must_use]
    pub const fn with_resample_threshold(mut self, threshold: f64) -> Self {
        self.config.resample_threshold = threshold;
        self
    }

    /// Set target tolerance $\epsilon_{\text{target}} > 0$.
    #[must_use]
    pub const fn with_eps_target(mut self, eps_target: f64) -> Self {
        self.config.eps_target = eps_target;
        self
    }

    /// Set number of MH rejuvenation moves per particle per stage.
    #[must_use]
    pub const fn with_n_rejuvenation_steps(mut self, steps: usize) -> Self {
        self.config.n_rejuvenation_steps = steps;
        self
    }

    /// Set early-stopping minimum MH acceptance rate.
    #[must_use]
    pub const fn with_min_accept_rate(mut self, min_accept_rate: f64) -> Self {
        self.config.min_accept_rate = min_accept_rate;
        self
    }

    /// Set maximum adaptive stages.
    #[must_use]
    pub const fn with_max_stages(mut self, max_stages: usize) -> Self {
        self.config.max_stages = max_stages;
        self
    }

    /// Set summary distance metric.
    #[must_use]
    pub fn with_distance(mut self, distance: AbcDistance) -> Self {
        self.config.distance = distance;
        self
    }

    /// Set discrepancy kernel.
    #[must_use]
    pub const fn with_kernel(mut self, kernel: AbcKernel) -> Self {
        self.config.kernel = kernel;
        self
    }

    /// Set deterministic PRNG seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for SmcAbcConfigBuilder {
    type Config = SmcAbcConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Output of [`sample_smc_abc`] wrapping posterior draws in standard [`InferenceData`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmcAbcResult {
    /// Posterior particle draws across chains (`[chain][particle][param]`), directly
    /// compatible with [`crate::r_hat`], [`crate::ess_bulk`], [`crate::hdi`], and [`crate::summarize`].
    pub draws: InferenceData,
    /// Adaptive tolerance sequence $\epsilon_0, \epsilon_1, \dots, \epsilon_T$ per chain.
    pub epsilon_schedule: Vec<Vec<f64>>,
    /// Particle ESS recorded at each adaptive stage per chain.
    pub ess_history: Vec<Vec<f64>>,
    /// Mean pseudo-marginal MH rejuvenation acceptance rate at each stage per chain.
    pub accept_rate_history: Vec<Vec<f64>>,
    /// Final per-particle mean replicate distance (`[chain][particle]`).
    pub final_distances: Vec<Vec<f64>>,
    /// Normalized particle weights at termination prior to optional final resampling (`[chain][particle]`).
    pub final_weights: Vec<Vec<f64>>,
    /// Termination reason recorded for each chain.
    pub stop_reason: Vec<SmcAbcStopReason>,
}

// =============================================================================
// Internal Calibrated Distance, Log-Space Kernels & Weighted Covariance
// =============================================================================

enum CalibratedDistance {
    Euclidean,
    Weighted { inv_scales: Vec<f64> },
    Mahalanobis { chol_lower: Mat<f64> },
}

impl CalibratedDistance {
    fn eval(&self, sim: &[f64], obs: &[f64], buf: &mut [f64]) -> SoResult<f64> {
        let d_s = obs.len();
        for k in 0..d_s {
            let v = sim[k];
            if !v.is_finite() {
                return Ok(f64::INFINITY);
            }
            buf[k] = v - obs[k];
        }
        match self {
            Self::Euclidean => Ok(l2_norm(buf)),
            Self::Weighted { inv_scales } => {
                for (b, &inv_s) in buf.iter_mut().zip(inv_scales.iter()) {
                    *b *= inv_s;
                }
                Ok(l2_norm(buf))
            }
            Self::Mahalanobis { chol_lower } => {
                solve_lower_in_place(chol_lower.as_ref(), buf)?;
                Ok(l2_norm(buf))
            }
        }
    }
}

fn median_in_place(vals: &mut [f64]) -> f64 {
    vals.sort_by(f64::total_cmp);
    let n = vals.len();
    let mid = n / 2;
    if n.is_multiple_of(2) {
        0.5 * (vals[mid - 1] + vals[mid])
    } else {
        vals[mid]
    }
}

fn calibrate_distance(
    spec: &AbcDistance,
    stage0_summaries: &[Vec<f64>],
    d_s: usize,
) -> SoResult<CalibratedDistance> {
    match spec {
        AbcDistance::Euclidean => Ok(CalibratedDistance::Euclidean),
        AbcDistance::WeightedEuclidean { scales, use_mad } => {
            if let Some(sc) = scales {
                if sc.len() != d_s {
                    return Err(SoError::DimensionMismatch {
                        context: "AbcDistance::WeightedEuclidean scales".to_owned(),
                        expected: d_s,
                        actual: sc.len(),
                    });
                }
                validate_finite_slice("scales", sc)?;
                let mut inv_scales = Vec::with_capacity(d_s);
                for (idx, &s) in sc.iter().enumerate() {
                    if s <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "AbcDistance::WeightedEuclidean scale[{idx}] must be > 0, got {s}"
                        )));
                    }
                    inv_scales.push(1.0 / s);
                }
                return Ok(CalibratedDistance::Weighted { inv_scales });
            }
            let total = stage0_summaries.len();
            let mut inv_scales = Vec::with_capacity(d_s);
            let mut col = Vec::with_capacity(total);
            let mut devs = Vec::with_capacity(total);
            for k in 0..d_s {
                col.clear();
                for s in stage0_summaries {
                    if s[k].is_finite() {
                        col.push(s[k]);
                    }
                }
                let scale = if col.len() < 2 {
                    1.0
                } else {
                    let mean = col.iter().sum::<f64>() / (col.len() as f64);
                    let var = col
                        .iter()
                        .map(|&x| {
                            let d = x - mean;
                            d * d
                        })
                        .sum::<f64>()
                        / ((col.len() - 1) as f64);
                    let sd = var.sqrt();
                    if *use_mad {
                        let med = median_in_place(&mut col);
                        devs.clear();
                        devs.extend(col.iter().map(|&x| (x - med).abs()));
                        let mad = MAD_SCALE * median_in_place(&mut devs);
                        if mad > 0.0 { mad } else { sd }
                    } else {
                        sd
                    }
                };
                let safe_scale = if scale.is_finite() {
                    scale.max(1e-12)
                } else {
                    1.0
                };
                inv_scales.push(1.0 / safe_scale);
            }
            Ok(CalibratedDistance::Weighted { inv_scales })
        }
        AbcDistance::Mahalanobis { cov } => {
            if let Some(c) = cov {
                if c.nrows() != d_s || c.ncols() != d_s {
                    return Err(SoError::DimensionMismatch {
                        context: "AbcDistance::Mahalanobis cov".to_owned(),
                        expected: d_s,
                        actual: if c.nrows() != d_s {
                            c.nrows()
                        } else {
                            c.ncols()
                        },
                    });
                }
                validate_finite_mat("AbcDistance::Mahalanobis cov", c.as_ref())?;
                let chol = CholeskySolver::factor(c.as_ref())?;
                let l = chol.lower_factor();
                let chol_lower = Mat::from_fn(d_s, d_s, |i, j| l[(i, j)]);
                return Ok(CalibratedDistance::Mahalanobis { chol_lower });
            }
            let finite_rows: Vec<&Vec<f64>> = stage0_summaries
                .iter()
                .filter(|row| row.iter().all(|v| v.is_finite()))
                .collect();
            if finite_rows.len() < 2 {
                return Ok(CalibratedDistance::Mahalanobis {
                    chol_lower: Mat::<f64>::identity(d_s, d_s),
                });
            }
            let nf = finite_rows.len() as f64;
            let mut mean = vec![0.0_f64; d_s];
            for row in &finite_rows {
                for (m, &v) in mean.iter_mut().zip(row.iter()) {
                    *m += v;
                }
            }
            for m in &mut mean {
                *m /= nf;
            }
            let mut s_cov = Mat::<f64>::zeros(d_s, d_s);
            let inv_nm1 = 1.0 / (nf - 1.0);
            for row in &finite_rows {
                for i in 0..d_s {
                    let di = row[i] - mean[i];
                    for j in 0..=i {
                        s_cov[(i, j)] += di * (row[j] - mean[j]);
                    }
                }
            }
            for i in 0..d_s {
                for j in 0..=i {
                    let v = s_cov[(i, j)] * inv_nm1;
                    s_cov[(i, j)] = v;
                    s_cov[(j, i)] = v;
                }
            }
            let trace_avg = (0..d_s).map(|i| s_cov[(i, i)].max(0.0)).sum::<f64>() / (d_s as f64);
            if !trace_avg.is_finite() || trace_avg <= 0.0 {
                return Ok(CalibratedDistance::Mahalanobis {
                    chol_lower: Mat::<f64>::identity(d_s, d_s),
                });
            }
            let min_var = 1e-12 * trace_avg;
            let shrink = 5.0 / (nf + 5.0);
            for i in 0..d_s {
                for j in 0..=i {
                    if i == j {
                        let vi = s_cov[(i, i)].max(min_var);
                        s_cov[(i, i)] = (1.0 - shrink) * vi + shrink * (vi + 1e-6 * vi);
                    } else {
                        let v = (1.0 - shrink) * s_cov[(i, j)];
                        s_cov[(i, j)] = v;
                        s_cov[(j, i)] = v;
                    }
                }
            }
            let (_, chol_lower) = proposal_factor(s_cov, min_var)?;
            Ok(CalibratedDistance::Mahalanobis { chol_lower })
        }
    }
}

/// Evaluate $\ln \bar{K}_\epsilon(i) = \ln\bigl(\frac{1}{M}\sum_{m=1}^M K_\epsilon(d_{i,m})\bigr)$
/// strictly in log-space for [`AbcKernel::Gaussian`] (underflow-free for both $M = 1$ and $M > 1$).
#[inline]
fn log_avg_kernel(kernel: AbcKernel, dists: &[f64], eps: f64) -> f64 {
    let m = dists.len();
    if m == 0 || !eps.is_finite() || eps <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let inv_eps = 1.0 / eps;
    match kernel {
        AbcKernel::UniformIndicator => {
            let alive = dists.iter().filter(|&&d| d.is_finite() && d <= eps).count();
            if alive == 0 {
                f64::NEG_INFINITY
            } else {
                ((alive as f64) / (m as f64)).ln()
            }
        }
        AbcKernel::Epanechnikov => {
            let mut sum_k = 0.0_f64;
            for &d in dists {
                if d.is_finite() && d <= eps {
                    let u = d * inv_eps;
                    sum_k += (1.0 - u * u).max(0.0);
                }
            }
            if sum_k <= 0.0 {
                f64::NEG_INFINITY
            } else {
                (sum_k / (m as f64)).ln()
            }
        }
        AbcKernel::Gaussian => {
            if m == 1 {
                let d = dists[0];
                if !d.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let u = d * inv_eps;
                return -0.5 * u * u;
            }
            let mut terms = Vec::with_capacity(m);
            let mut any_finite = false;
            for &d in dists {
                if d.is_finite() {
                    let u = d * inv_eps;
                    terms.push(-0.5 * u * u);
                    any_finite = true;
                } else {
                    terms.push(f64::NEG_INFINITY);
                }
            }
            if !any_finite {
                return f64::NEG_INFINITY;
            }
            logsumexp(&terms) - (m as f64).ln()
        }
    }
}

/// Evaluate normalized log-weights and ESS at candidate tolerance `eps` strictly in log-space.
///
/// Returns `Some((ess, lse))` when at least one particle retains finite positive weight,
/// or `None` if all particles have zero weight at `eps`.
fn eval_stage_ess_and_log_weights(
    kernel: AbcKernel,
    dists: &[Vec<f64>],
    prev_log_w: &[f64],
    prev_log_k: &[f64],
    eps: f64,
    log_w_out: &mut [f64],
) -> Option<f64> {
    let n = dists.len();
    let mut any_alive = false;
    for i in 0..n {
        if !prev_log_w[i].is_finite() || !prev_log_k[i].is_finite() {
            log_w_out[i] = f64::NEG_INFINITY;
            continue;
        }
        let lk = log_avg_kernel(kernel, &dists[i], eps);
        if lk.is_finite() {
            log_w_out[i] = prev_log_w[i] + (lk - prev_log_k[i]);
            any_alive = true;
        } else {
            log_w_out[i] = f64::NEG_INFINITY;
        }
    }
    if !any_alive {
        return None;
    }
    let lse = logsumexp(log_w_out);
    if !lse.is_finite() {
        return None;
    }
    let mut double_lw = Vec::with_capacity(n);
    for lw in log_w_out.iter_mut() {
        if lw.is_finite() {
            *lw -= lse;
            double_lw.push(2.0 * *lw);
        } else {
            *lw = f64::NEG_INFINITY;
        }
    }
    let ess = (-logsumexp(&double_lw)).exp();
    if ess.is_finite() && ess > 0.0 {
        Some(ess)
    } else {
        None
    }
}

/// Exact ESS bisection selecting $\epsilon_t \in \[\epsilon_{\text{target}}, \epsilon_{t-1}\]$.
///
/// Always selects `hi` on convergence so step-function kernels (`UniformIndicator`) retain
/// strictly positive surviving weight and $\text{ESS}(\epsilon_t) \ge \text{ESS}_\star$.
#[allow(
    clippy::too_many_arguments,
    reason = "zero-allocation ESS bisection borrows particle distances, prior weights/kernels, and output buffer"
)]
fn bisect_next_epsilon(
    kernel: AbcKernel,
    dists: &[Vec<f64>],
    prev_log_w: &[f64],
    prev_log_k: &[f64],
    eps_prev: f64,
    eps_target: f64,
    ess_star: f64,
    log_w_out: &mut [f64],
) -> SoResult<(f64, f64)> {
    if let Some(ess_tgt) =
        eval_stage_ess_and_log_weights(kernel, dists, prev_log_w, prev_log_k, eps_target, log_w_out)
        && ess_tgt >= ess_star
    {
        return Ok((eps_target, ess_tgt));
    }

    let mut lo = eps_target.min(eps_prev);
    let mut hi = eps_prev;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        match eval_stage_ess_and_log_weights(kernel, dists, prev_log_w, prev_log_k, mid, log_w_out)
        {
            Some(ess_mid) if ess_mid >= ess_star => hi = mid,
            _ => lo = mid,
        }
    }

    let eps_chosen = hi;
    let ess = eval_stage_ess_and_log_weights(
        kernel, dists, prev_log_w, prev_log_k, eps_chosen, log_w_out,
    )
    .ok_or_else(|| {
        SoError::NumericalInstability(format!(
            "SMC-ABC: zero surviving particles at tolerance eps={eps_chosen:.3e}"
        ))
    })?;
    Ok((eps_chosen, ess))
}

/// Weighted empirical covariance and lower Cholesky factor $L_t$ for RW-MH rejuvenation.
fn weighted_proposal_chol(
    particles: &[Vec<f64>],
    weights: &[f64],
    dim: usize,
) -> SoResult<Mat<f64>> {
    let mut mean = vec![0.0_f64; dim];
    let sum_w2 = so_linalg::dot(weights, weights)?;
    for (p, &w) in particles.iter().zip(weights.iter()) {
        if w > 0.0 {
            so_linalg::axpy(w, p, &mut mean)?;
        }
    }
    let denom = (1.0 - sum_w2).max(1e-6);
    let centered = Mat::from_fn(particles.len(), dim, |i, j| particles[i][j] - mean[j]);
    let mut cov = so_linalg::gram_xtwx(centered.as_ref(), weights)?;
    so_linalg::mat_scal_in_place(1.0 / denom, cov.as_mut())?;
    validate_finite_mat("SMC-ABC weighted covariance", cov.as_ref())?;

    let trace_avg = (0..dim).map(|i| cov[(i, i)].max(0.0)).sum::<f64>() / (dim as f64);
    if !trace_avg.is_finite() {
        return Err(SoError::NumericalInstability(
            "SMC-ABC weighted proposal variance overflow".to_owned(),
        ));
    }
    if trace_avg <= 0.0 {
        return Ok(Mat::<f64>::identity(dim, dim));
    }
    let min_var = 1e-12 * trace_avg;
    for i in 0..dim {
        let vi = cov[(i, i)].max(min_var);
        cov[(i, i)] = vi + 1e-6 * vi;
    }
    let (_, chol_lower) = proposal_factor(cov, min_var)?;
    Ok(chol_lower)
}

/// Systematic resampling ancestor indices for normalized linear `weights` (`sum == 1`).
fn systematic_resample_indices(weights: &[f64], rng: &mut SoRng) -> Vec<usize> {
    let n = weights.len();
    let last_pos = weights.iter().rposition(|&w| w > 0.0).unwrap_or(n - 1);
    let u0 = rng.next_f64();
    let inv_n = 1.0 / (n as f64);
    let mut indices = Vec::with_capacity(n);
    let mut cdf = weights[0];
    let mut anc = 0usize;
    for i in 0..n {
        let thresh = ((i as f64) + u0) * inv_n;
        while thresh > cdf && anc < last_pos {
            anc += 1;
            cdf += weights[anc];
        }
        indices.push(anc);
    }
    indices
}

struct SmcAbcChainOutput {
    constrained: Vec<Vec<f64>>,
    unconstrained: Vec<Vec<f64>>,
    log_priors: Vec<f64>,
    eps_schedule: Vec<f64>,
    ess_history: Vec<f64>,
    accept_rate_history: Vec<f64>,
    final_distances: Vec<f64>,
    final_weights: Vec<f64>,
    stop_reason: SmcAbcStopReason,
}

fn run_smc_abc_chain<T: AbcTarget + ?Sized>(
    target: &T,
    config: &SmcAbcConfig,
    rng: &mut SoRng,
) -> SoResult<SmcAbcChainOutput> {
    let dim = target.dim();
    let obs = target.observed_summary();
    let d_s = obs.len();
    let n = config.n_particles;
    let m = config.n_replicates;

    // Stage 0: parallel prior draw + M summary simulations per particle.
    type Stage0Particle = (Vec<f64>, f64, Vec<Vec<f64>>);
    let stage0_seed = rng.next_u64();
    let stage0_streams = SoRng::seed(stage0_seed).split_streams(n);
    let stage0_res: SoResult<Vec<Stage0Particle>> = stage0_streams
        .into_par_iter()
        .map(|mut p_rng| {
            let z = target.sample_prior_unconstrained(&mut p_rng)?;
            if z.len() != dim {
                return Err(SoError::DimensionMismatch {
                    context: "AbcTarget::sample_prior_unconstrained".to_owned(),
                    expected: dim,
                    actual: z.len(),
                });
            }
            validate_finite_slice("prior sample z", &z)?;
            let lp = target.log_prior_unconstrained(&z)?;
            if !lp.is_finite() {
                return Err(SoError::NumericalInstability(
                    "SMC-ABC Stage-0 prior sample produced non-finite log-prior".to_owned(),
                ));
            }
            let mut sims = Vec::with_capacity(m);
            for _ in 0..m {
                let mut s = vec![0.0_f64; d_s];
                target.simulate_summary(&z, &mut p_rng, &mut s)?;
                sims.push(s);
            }
            Ok((z, lp, sims))
        })
        .collect();
    let stage0 = stage0_res?;

    let mut particles = Vec::with_capacity(n);
    let mut log_priors = Vec::with_capacity(n);
    let mut all_stage0_summaries = Vec::with_capacity(n * m);
    let mut per_particle_sims = Vec::with_capacity(n);
    for (z, lp, sims) in stage0 {
        particles.push(z);
        log_priors.push(lp);
        for s in &sims {
            all_stage0_summaries.push(s.clone());
        }
        per_particle_sims.push(sims);
    }

    let dist_metric = calibrate_distance(&config.distance, &all_stage0_summaries, d_s)?;
    let mut dists: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut d_buf = vec![0.0_f64; d_s];
    let mut max_d0 = 0.0_f64;
    for sims in &per_particle_sims {
        let mut row = Vec::with_capacity(m);
        for s in sims {
            let d = dist_metric.eval(s, obs, &mut d_buf)?;
            if d.is_finite() && d > max_d0 {
                max_d0 = d;
            }
            row.push(d);
        }
        dists.push(row);
    }
    if max_d0 <= 0.0 {
        max_d0 = config.eps_target;
    }

    let eps0 = match config.kernel {
        AbcKernel::Gaussian => (10.0 * max_d0).max(config.eps_target),
        AbcKernel::UniformIndicator | AbcKernel::Epanechnikov => {
            (max_d0 * (1.0 + 1e-9)).max(config.eps_target)
        }
    };

    let uniform_log_w = -(n as f64).ln();
    let mut log_w = vec![uniform_log_w; n];
    // Stage-0 particles come directly from the exact prior p_0(z), so K_{eps_0} = 1 => log_k = 0.
    let mut log_k_prev = vec![0.0_f64; n];
    let mut log_w_next = vec![0.0_f64; n];

    let mut eps_prev = eps0;
    let mut ess_prev = n as f64;
    let mut eps_schedule = vec![eps0];
    let mut ess_history = vec![n as f64];
    let mut accept_rate_history = Vec::new();
    let mut mh_scale_mult = 1.0_f64;
    let opt_rw_factor = 2.38_f64 / (dim as f64).sqrt();
    let mut stop_reason = SmcAbcStopReason::MaxStagesReached;

    for stage in 1..=config.max_stages {
        let ess_star = (config.ess_reduction_factor * ess_prev).max(1.0);
        let (eps_t, ess_t) = bisect_next_epsilon(
            config.kernel,
            &dists,
            &log_w,
            &log_k_prev,
            eps_prev,
            config.eps_target,
            ess_star,
            &mut log_w_next,
        )?;

        let weights: Vec<f64> = log_w_next
            .iter()
            .map(|&lw| if lw.is_finite() { lw.exp() } else { 0.0 })
            .collect();
        let chol_l = weighted_proposal_chol(&particles, &weights, dim)?;

        // Always update log_k_cur to eps_t even when conditional resampling is skipped!
        let mut log_k_cur: Vec<f64> = dists
            .iter()
            .map(|d_row| log_avg_kernel(config.kernel, d_row, eps_t))
            .collect();

        if ess_t < config.resample_threshold * (n as f64) {
            let ancestors = systematic_resample_indices(&weights, rng);
            let mut new_particles = Vec::with_capacity(n);
            let mut new_priors = Vec::with_capacity(n);
            let mut new_dists = Vec::with_capacity(n);
            let mut new_log_k = Vec::with_capacity(n);
            for &anc in &ancestors {
                new_particles.push(particles[anc].clone());
                new_priors.push(log_priors[anc]);
                new_dists.push(dists[anc].clone());
                new_log_k.push(log_k_cur[anc]);
            }
            particles = new_particles;
            log_priors = new_priors;
            dists = new_dists;
            log_k_cur = new_log_k;
            log_w.fill(uniform_log_w);
            ess_prev = n as f64;
        } else {
            log_w.copy_from_slice(&log_w_next);
            ess_prev = ess_t;
        }
        log_k_prev = log_k_cur;

        // Parallel pseudo-marginal MH rejuvenation over alive particles.
        let stage_seed = rng.next_u64();
        let p_streams = SoRng::seed(stage_seed).split_streams(n);
        let scale = opt_rw_factor * mh_scale_mult;
        let rej_res: SoResult<Vec<(usize, usize)>> = particles
            .par_iter_mut()
            .zip(log_priors.par_iter_mut())
            .zip(dists.par_iter_mut())
            .zip(log_k_prev.par_iter_mut())
            .zip(log_w.par_iter())
            .zip(p_streams.into_par_iter())
            .map(|(((((z_cur, lp_cur), d_cur), lk_cur), &lw_i), mut p_rng)| {
                if !lw_i.is_finite() || !lk_cur.is_finite() {
                    return Ok((0usize, 0usize));
                }
                let mut xi = vec![0.0_f64; dim];
                let mut z_prop = vec![0.0_f64; dim];
                let mut sim_buf = vec![0.0_f64; d_s];
                let mut diff_buf = vec![0.0_f64; d_s];
                let mut d_prop = vec![0.0_f64; m];
                let mut n_acc = 0usize;
                let mut n_prop = 0usize;

                for _ in 0..config.n_rejuvenation_steps {
                    n_prop += 1;
                    for x in &mut xi {
                        *x = p_rng.standard_normal();
                    }
                    so_linalg::trmv_lower_in_place(chol_l.as_ref(), &mut xi)?;
                    z_prop.copy_from_slice(z_cur);
                    so_linalg::axpy(scale, &xi, &mut z_prop)?;

                    let Ok(lp_prop) = target.log_prior_unconstrained(&z_prop) else {
                        continue;
                    };
                    if !lp_prop.is_finite() {
                        continue;
                    }

                    let mut sim_ok = true;
                    for slot in &mut d_prop {
                        if target
                            .simulate_summary(&z_prop, &mut p_rng, &mut sim_buf)
                            .is_err()
                        {
                            sim_ok = false;
                            break;
                        }
                        *slot = dist_metric.eval(&sim_buf, obs, &mut diff_buf)?;
                    }
                    if !sim_ok {
                        continue;
                    }

                    let lk_prop = log_avg_kernel(config.kernel, &d_prop, eps_t);
                    if !lk_prop.is_finite() {
                        continue;
                    }
                    let log_ratio = ((lp_prop - *lp_cur) + (lk_prop - *lk_cur)).min(0.0);
                    if p_rng.next_f64().ln() < log_ratio {
                        z_cur.copy_from_slice(&z_prop);
                        *lp_cur = lp_prop;
                        d_cur.copy_from_slice(&d_prop);
                        *lk_cur = lk_prop;
                        n_acc += 1;
                    }
                }
                Ok((n_acc, n_prop))
            })
            .collect();
        let counts = rej_res?;
        let mut total_acc = 0usize;
        let mut total_prop = 0usize;
        for (a, p) in counts {
            total_acc += a;
            total_prop += p;
        }
        let accept_rate = if total_prop > 0 {
            (total_acc as f64) / (total_prop as f64)
        } else {
            0.0
        };
        mh_scale_mult = (mh_scale_mult * (0.5 * (accept_rate - 0.234)).exp()).clamp(0.05, 4.0);

        eps_schedule.push(eps_t);
        ess_history.push(ess_t);
        accept_rate_history.push(accept_rate);

        // Check target tolerance BEFORE stall check so reaching eps_target always reports cleanly.
        if eps_t <= config.eps_target {
            stop_reason = SmcAbcStopReason::ReachedTargetTolerance;
            break;
        }
        if accept_rate < config.min_accept_rate {
            stop_reason = SmcAbcStopReason::LowAcceptanceRate;
            break;
        }
        if (eps_prev - eps_t).abs() <= 1e-12 * eps_prev.max(1e-300) {
            stop_reason = SmcAbcStopReason::ToleranceStalled;
            break;
        }
        if stage == config.max_stages {
            stop_reason = SmcAbcStopReason::MaxStagesReached;
            break;
        }
        eps_prev = eps_t;
    }

    let final_weights: Vec<f64> = log_w
        .iter()
        .map(|&lw| if lw.is_finite() { lw.exp() } else { 0.0 })
        .collect();
    let w_min = final_weights.iter().copied().fold(f64::INFINITY, f64::min);
    let w_max = final_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    // Terminal systematic resampling if weights are non-uniform so InferenceData draws are unweighted.
    if (w_max - w_min) > 1e-12 / (n as f64) {
        let ancestors = systematic_resample_indices(&final_weights, rng);
        let mut res_p = Vec::with_capacity(n);
        let mut res_lp = Vec::with_capacity(n);
        let mut res_d = Vec::with_capacity(n);
        for &anc in &ancestors {
            res_p.push(particles[anc].clone());
            res_lp.push(log_priors[anc]);
            res_d.push(dists[anc].clone());
        }
        particles = res_p;
        log_priors = res_lp;
        dists = res_d;
    }

    let mut constrained = Vec::with_capacity(n);
    for z in &particles {
        constrained.push(target.constrain(z)?);
    }
    let final_distances: Vec<f64> = dists
        .iter()
        .map(|row| row.iter().sum::<f64>() / (row.len() as f64))
        .collect();

    Ok(SmcAbcChainOutput {
        constrained,
        unconstrained: particles,
        log_priors,
        eps_schedule,
        ess_history,
        accept_rate_history,
        final_distances,
        final_weights,
        stop_reason,
    })
}

/// Run multi-chain Del Moral–Doucet–Jasra (2012) adaptive Sequential Monte Carlo
/// Approximate Bayesian Computation (SMC-ABC) on a likelihood-free [`AbcTarget`].
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] / [`SoError::NonFiniteInput`] on invalid `config` or
/// target dimensions, or [`SoError::NumericalInstability`] if all particles collapse.
pub fn sample_smc_abc<T: AbcTarget + ?Sized>(
    target: &T,
    config: &SmcAbcConfig,
) -> SoResult<SmcAbcResult> {
    config.validate()?;
    let dim = target.dim();
    if dim == 0 {
        return Err(SoError::InvalidInput(
            "sample_smc_abc requires target.dim() >= 1".to_owned(),
        ));
    }
    let obs = target.observed_summary();
    if obs.is_empty() {
        return Err(SoError::InvalidInput(
            "sample_smc_abc requires non-empty observed_summary".to_owned(),
        ));
    }
    validate_finite_slice("observed_summary", obs)?;

    let chain_streams = SoRng::seed(config.seed).split_streams(config.n_chains);
    let chains: SoResult<Vec<SmcAbcChainOutput>> = chain_streams
        .into_par_iter()
        .map(|mut rng| run_smc_abc_chain(target, config, &mut rng))
        .collect();
    let chains = chains?;

    let n_p = config.n_particles;
    let mut draws = Vec::with_capacity(config.n_chains);
    let mut unc_draws = Vec::with_capacity(config.n_chains);
    let mut lp_chains = Vec::with_capacity(config.n_chains);
    let mut energy_chains = Vec::with_capacity(config.n_chains);
    let mut epsilon_schedule = Vec::with_capacity(config.n_chains);
    let mut ess_history = Vec::with_capacity(config.n_chains);
    let mut accept_rate_history = Vec::with_capacity(config.n_chains);
    let mut final_distances = Vec::with_capacity(config.n_chains);
    let mut final_weights = Vec::with_capacity(config.n_chains);
    let mut stop_reason = Vec::with_capacity(config.n_chains);

    for ch in chains {
        let energies: Vec<f64> = ch.log_priors.iter().map(|&lp| -lp).collect();
        draws.push(ch.constrained);
        unc_draws.push(ch.unconstrained);
        lp_chains.push(ch.log_priors);
        energy_chains.push(energies);
        epsilon_schedule.push(ch.eps_schedule);
        ess_history.push(ch.ess_history);
        accept_rate_history.push(ch.accept_rate_history);
        final_distances.push(ch.final_distances);
        final_weights.push(ch.final_weights);
        stop_reason.push(ch.stop_reason);
    }

    let idata = InferenceData::from_parts(
        target.param_names(),
        dim,
        config.n_chains,
        n_p,
        0,
        draws,
        unc_draws,
        SampleStats {
            lp: lp_chains,
            energy: energy_chains,
            diverging: vec![vec![false; n_p]; config.n_chains],
            tree_depth: vec![vec![0; n_p]; config.n_chains],
            step_size: vec![vec![0.0; n_p]; config.n_chains],
            accept_stat: vec![vec![1.0; n_p]; config.n_chains],
            n_leapfrog: vec![vec![0; n_p]; config.n_chains],
        },
        None,
        Some(config.seed),
        "smc_abc",
    )?;

    Ok(SmcAbcResult {
        draws: idata,
        epsilon_schedule,
        ess_history,
        accept_rate_history,
        final_distances,
        final_weights,
        stop_reason,
    })
}
