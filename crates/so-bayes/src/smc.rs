//! Adaptive-tempering Sequential Monte Carlo (SMC) for multimodal Bayesian
//! posteriors and exact log marginal likelihood $\ln Z = \ln p(y)$ estimation
//! (Del Moral, Doucet & Jasra 2006; PyMC SMC).
//!
//! At each stage $t$, SMC bridges from the prior ($\beta_0 = 0$) to the full
//! posterior ($\beta_T = 1$) via tempered targets
//! $\ln p_{\beta}(z) = \ln p_{\text{prior}}(z) + \beta \ln p_{\text{lik}}(z)$,
//! selecting $\Delta\beta_t$ by exact bisection so particle ESS equals
//! `ess_threshold * n_particles`, accumulating the unbiased log marginal
//! likelihood increment $\ln \frac{1}{N}\sum_{i=1}^N e^{\Delta\beta_t \ell_i}$
//! in log-space, systematically resampling, and rejuvenating particles via
//! adaptive-covariance Random-Walk Metropolis-Hastings or tempered HMC.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_positive};
use so_linalg::{CholeskySolver, Mat, SymEigSolver};
use so_special::logsumexp;

use crate::mcmc::{InferenceData, SampleStats};
use crate::model::CompiledBayesModel;

// =============================================================================
// SMC Target Trait (Implemented Automatically for CompiledBayesModel)
// =============================================================================

/// Tempered Bayesian target separating prior and likelihood for [`sample_smc`].
///
/// Implemented automatically for [`CompiledBayesModel`] (using its compiled
/// `prior_graph` and `lik_graph` plus exact ancestral prior sampling).
pub trait SmcTarget: Sync {
    /// Unconstrained parameter dimension $d$.
    fn dim(&self) -> usize;

    /// Constrained output parameter names (including named deterministics).
    fn param_names(&self) -> Vec<String>;

    /// Map an unconstrained point $z \in \mathbb{R}^d$ to constrained output space.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on dimension mismatch or transform overflow.
    fn constrain(&self, z: &[f64]) -> SoResult<Vec<f64>>;

    /// Draw an exact sample from the unconstrained prior $z \sim p_{\text{prior}}(z)$.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if prior sampling or bijector inversion fails.
    fn sample_prior_unconstrained(&self, rng: &mut SoRng) -> SoResult<Vec<f64>>;

    /// Evaluate `(log_prior_unconstrained(z), log_likelihood(z))`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on invalid inputs or non-finite values.
    fn eval_prior_and_lik(&self, z: &[f64]) -> SoResult<(f64, f64)>;

    /// Evaluate `(log_prior, log_lik)` and their respective gradients wrt $z$.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on invalid inputs or non-finite derivatives.
    fn eval_prior_and_lik_grad(
        &self,
        z: &[f64],
        prior_grad: &mut [f64],
        lik_grad: &mut [f64],
    ) -> SoResult<(f64, f64)>;

    /// Optional pointwise observation log-likelihood `[chain][draw][obs]` for PSIS-LOO / WAIC.
    ///
    /// # Errors
    ///
    /// Returns evaluation errors if pointwise likelihood fails.
    fn pointwise_log_lik(
        &self,
        unconstrained_draws: &[Vec<Vec<f64>>],
    ) -> SoResult<Option<Vec<Vec<Vec<f64>>>>> {
        let _ = unconstrained_draws;
        Ok(None)
    }
}

impl SmcTarget for CompiledBayesModel {
    fn dim(&self) -> usize {
        self.unconstrained_dim()
    }

    fn param_names(&self) -> Vec<String> {
        self.param_names().to_vec()
    }

    fn constrain(&self, z: &[f64]) -> SoResult<Vec<f64>> {
        self.constrain_draw(z)
    }

    fn sample_prior_unconstrained(&self, rng: &mut SoRng) -> SoResult<Vec<f64>> {
        CompiledBayesModel::sample_prior_unconstrained(self, rng)
    }

    fn eval_prior_and_lik(&self, z: &[f64]) -> SoResult<(f64, f64)> {
        CompiledBayesModel::eval_prior_and_lik(self, z)
    }

    fn eval_prior_and_lik_grad(
        &self,
        z: &[f64],
        prior_grad: &mut [f64],
        lik_grad: &mut [f64],
    ) -> SoResult<(f64, f64)> {
        let mut ws_p = self.prior_graph().new_workspace();
        let mut ws_l = self.lik_graph().new_workspace();
        self.eval_prior_and_lik_grad_with_ws(z, prior_grad, lik_grad, &mut ws_p, &mut ws_l)
    }

    fn pointwise_log_lik(
        &self,
        unconstrained_draws: &[Vec<Vec<f64>>],
    ) -> SoResult<Option<Vec<Vec<Vec<f64>>>>> {
        if self.n_obs() == 0 {
            return Ok(None);
        }
        Ok(Some(self.eval_pointwise_log_lik(unconstrained_draws)?))
    }
}

// =============================================================================
// SMC Configuration & Output Structures
// =============================================================================

/// Particle rejuvenation (mutation) kernel used between tempering stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SmcKernel {
    /// Adaptive empirical-covariance Random-Walk Metropolis-Hastings (gradient-free).
    RandomWalkMh,
    /// Tempered Hamiltonian Monte Carlo using weighted empirical covariance metric.
    Hmc,
}

/// Configuration for adaptive-tempering Sequential Monte Carlo ([`sample_smc`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmcConfig {
    /// Number of independent parallel SMC chains (default `2`).
    pub n_chains: usize,
    /// Number of particles per chain (default `500`).
    pub n_particles: usize,
    /// Target fraction of particle ESS retained at each tempering step $\in (0.05, 0.99)$ (default `0.5`).
    pub ess_threshold: f64,
    /// Number of MCMC rejuvenation steps per particle at each stage (default `8`).
    pub n_rejuvenation_steps: usize,
    /// Rejuvenation transition kernel (default [`SmcKernel::RandomWalkMh`]).
    pub kernel: SmcKernel,
    /// Leapfrog steps per HMC rejuvenation move when `kernel == SmcKernel::Hmc` (default `5`).
    pub hmc_leapfrog: usize,
    /// Initial HMC step size when `kernel == SmcKernel::Hmc` (default `0.25`).
    pub hmc_step_size: f64,
    /// Maximum tempering stages before failing cleanly (default `200`).
    pub max_stages: usize,
    /// Automatically compute pointwise log-likelihoods if supported (default `true`).
    pub compute_log_lik: bool,
    /// Explicit deterministic seed for bit-reproducible parallel execution.
    pub seed: u64,
}

impl Default for SmcConfig {
    fn default() -> Self {
        Self {
            n_chains: 2,
            n_particles: 500,
            ess_threshold: 0.5,
            n_rejuvenation_steps: 8,
            kernel: SmcKernel::RandomWalkMh,
            hmc_leapfrog: 5,
            hmc_step_size: 0.25,
            max_stages: 200,
            compute_log_lik: true,
            seed: 42,
        }
    }
}

/// Output of [`sample_smc`] including posterior draws and exact log marginal likelihood.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmcResult {
    /// Posterior particle draws across chains (`[chain][particle][param]`).
    pub draws: InferenceData,
    /// Pooled log marginal likelihood $\ln \hat{Z} = \operatorname{logsumexp}_c(\ln \hat{Z}_c) - \ln C$.
    pub log_marginal_likelihood: f64,
    /// Per-chain log marginal likelihood estimates $\ln \hat{Z}_c$.
    pub chain_log_marginal_likelihoods: Vec<f64>,
    /// Inverse temperature schedule $\beta_0 = 0 < \beta_1 < \dots < \beta_T = 1$ (per chain).
    pub beta_schedule: Vec<Vec<f64>>,
    /// Particle ESS recorded at each tempering stage (per chain).
    pub ess_history: Vec<Vec<f64>>,
    /// Number of tempering stages executed (per chain).
    pub n_stages: Vec<usize>,
}

/// Qualitative Bayes factor interpretation (Kass & Raftery 1995) returned by [`bayes_factor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BayesFactorResult {
    /// Log Bayes factor $\ln \text{BF}_{10} = \ln Z_1 - \ln Z_0$.
    pub log_bf_10: f64,
    /// Bayes factor $\text{BF}_{10} = Z_1 / Z_0$.
    pub bf_10: f64,
    /// Inverse Bayes factor $\text{BF}_{01} = Z_0 / Z_1$.
    pub bf_01: f64,
    /// Kass & Raftery (1995) evidence strength label for $2 \ln \text{BF}_{10}$.
    pub evidence: String,
}

/// Compute the Bayes factor $\text{BF}_{10} = Z_1 / Z_0$ from two log marginal
/// likelihood estimates (e.g. from [`sample_smc`] or [`crate::vi::fit_laplace`]).
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if either log marginal likelihood is non-finite.
pub fn bayes_factor(log_z_1: f64, log_z_0: f64) -> SoResult<BayesFactorResult> {
    if !log_z_1.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "log_z_1".to_owned(),
            index: 0,
        });
    }
    if !log_z_0.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "log_z_0".to_owned(),
            index: 0,
        });
    }
    let log_bf_10 = log_z_1 - log_z_0;
    let two_ln_bf = 2.0 * log_bf_10.abs();
    let dir = if log_bf_10 >= 0.0 {
        "in favor of M1"
    } else {
        "in favor of M0"
    };
    let strength = if two_ln_bf < 2.0 {
        "not worth more than a bare mention"
    } else if two_ln_bf < 6.0 {
        "positive"
    } else if two_ln_bf < 10.0 {
        "strong"
    } else {
        "very strong"
    };
    Ok(BayesFactorResult {
        log_bf_10,
        bf_10: log_bf_10.exp(),
        bf_01: (-log_bf_10).exp(),
        evidence: format!("{strength} ({dir})"),
    })
}

// =============================================================================
// Adaptive Tempering & Rejuvenation Implementation
// =============================================================================

/// Compute normalized log-weights, linear weights, ESS, and log-mean-weight
/// $\ln \frac{1}{N} \sum_i \exp(\Delta\beta \ell_i)$ in overflow-free log space.
fn ess_and_weights(liks: &[f64], delta_beta: f64, scaled: &mut [f64]) -> (f64, f64) {
    let n = liks.len();
    for (dst, &ll) in scaled.iter_mut().zip(liks.iter()) {
        *dst = delta_beta * ll;
    }
    let lse = logsumexp(scaled);
    let log_mean_w = lse - (n as f64).ln();

    // log(sum_i w_i^2) = logsumexp(2 * (scaled_i - lse))
    let mut double_log_w = Vec::with_capacity(n);
    for &s in scaled.iter() {
        double_log_w.push(2.0 * (s - lse));
    }
    let ess = (-logsumexp(&double_log_w)).exp();
    (ess, log_mean_w)
}

/// Find $\Delta\beta \in (0, 1 - \beta]$ by exact bisection such that particle ESS
/// matches `target_ess` (or reaches $\beta = 1.0$ directly if ESS stays above threshold).
fn find_next_delta_beta(
    liks: &[f64],
    beta_cur: f64,
    target_ess: f64,
    scaled: &mut [f64],
) -> (f64, f64, f64) {
    let rem = (1.0 - beta_cur).max(0.0);
    let (ess_full, log_z_full) = ess_and_weights(liks, rem, scaled);
    if ess_full >= target_ess {
        return (rem, ess_full, log_z_full);
    }

    // Smallest representable step that strictly advances beta_cur (down to f64::MIN_POSITIVE at beta = 0).
    let min_step = if beta_cur > 0.0 {
        (beta_cur * f64::EPSILON).max(f64::MIN_POSITIVE).min(rem)
    } else {
        f64::MIN_POSITIVE.min(rem)
    };

    // Geometric bracketing down to min_step so steep likelihoods (delta_beta ~ 1e-19..1e-200)
    // find an exact ESS bracket without collapsing particles to a single clone.
    let mut hi = rem;
    let mut lo = (0.5 * rem).max(min_step);
    loop {
        let (ess_lo, log_z_lo) = ess_and_weights(liks, lo, scaled);
        if ess_lo >= target_ess {
            break;
        }
        if lo <= min_step {
            return (min_step, ess_lo, log_z_lo);
        }
        hi = lo;
        lo = (0.25 * lo).max(min_step);
    }

    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        let (ess_mid, _) = ess_and_weights(liks, mid, scaled);
        if ess_mid >= target_ess {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-12 * hi {
            break;
        }
    }
    let chosen = lo.max(min_step);
    let (ess, log_z_inc) = ess_and_weights(liks, chosen, scaled);
    (chosen, ess, log_z_inc)
}

/// Compute weighted empirical covariance $\hat{\Sigma}_w$ across particles and its SPD Cholesky factor
/// using trace-relative diagonal shrinkage and exact power-of-two equilibration.
fn weighted_covariance_and_chol(
    particles: &[Vec<f64>],
    weights: &[f64],
    dim: usize,
) -> (Mat<f64>, Mat<f64>) {
    let mut mean = vec![0.0_f64; dim];
    let mut sum_w2 = 0.0_f64;
    for (p, &w) in particles.iter().zip(weights.iter()) {
        sum_w2 += w * w;
        for (m, &pi) in mean.iter_mut().zip(p.iter()) {
            *m += w * pi;
        }
    }
    let denom = (1.0 - sum_w2).max(1e-6);
    let mut cov = Mat::<f64>::zeros(dim, dim);
    for (p, &w) in particles.iter().zip(weights.iter()) {
        for i in 0..dim {
            let di = p[i] - mean[i];
            for j in 0..=i {
                let inc = w * di * (p[j] - mean[j]);
                cov[(i, j)] += inc;
            }
        }
    }
    for i in 0..dim {
        for j in 0..=i {
            let v = cov[(i, j)] / denom;
            cov[(i, j)] = v;
            cov[(j, i)] = v;
        }
    }

    let trace_avg = (0..dim).map(|i| cov[(i, i)].max(0.0)).sum::<f64>() / (dim as f64);
    if !trace_avg.is_finite() || trace_avg <= 0.0 {
        let eye = Mat::<f64>::identity(dim, dim);
        return (eye.clone(), eye);
    }
    let min_var = 1e-12 * trace_avg;
    for i in 0..dim {
        let vi = cov[(i, i)].max(min_var);
        cov[(i, i)] = vi + 1e-6 * vi;
    }

    // Power-of-two diagonal equilibration so Cholesky never underflows at sub-1e-16 variances.
    let scales: Vec<f64> = (0..dim)
        .map(|i| {
            let sd = cov[(i, i)].sqrt();
            let exp = (sd.log2().round() as i32).clamp(-1022, 1023);
            2.0_f64.powi(-exp)
        })
        .collect();
    let c = Mat::from_fn(dim, dim, |i, j| scales[i] * cov[(i, j)] * scales[j]);
    let c_spd = if CholeskySolver::factor(c.as_ref()).is_ok() {
        c
    } else if let Ok(evd) = SymEigSolver::factor(c.as_ref()) {
        evd.nearest_psd(1e-12)
    } else {
        Mat::<f64>::identity(dim, dim)
    };

    if let Ok(ch) = CholeskySolver::factor(c_spd.as_ref()) {
        let lc = ch.lower_factor();
        let spd_cov = Mat::from_fn(dim, dim, |i, j| c_spd[(i, j)] / (scales[i] * scales[j]));
        let l_mat = Mat::from_fn(
            dim,
            dim,
            |i, j| {
                if j <= i { lc[(i, j)] / scales[i] } else { 0.0 }
            },
        );
        (spd_cov, l_mat)
    } else {
        let eye = Mat::<f64>::identity(dim, dim);
        (eye.clone(), eye)
    }
}

struct SmcChainOutput {
    constrained: Vec<Vec<f64>>,
    unconstrained: Vec<Vec<f64>>,
    lps: Vec<f64>,
    log_z: f64,
    beta_schedule: Vec<f64>,
    ess_history: Vec<f64>,
    n_stages: usize,
}

fn run_smc_chain<T: SmcTarget + ?Sized>(
    target: &T,
    config: &SmcConfig,
    rng: &mut SoRng,
) -> SoResult<SmcChainOutput> {
    let dim = target.dim();
    let n = config.n_particles;
    let target_ess = config.ess_threshold * (n as f64);

    let mut particles = Vec::with_capacity(n);
    let mut log_priors = Vec::with_capacity(n);
    let mut log_liks = Vec::with_capacity(n);

    for _ in 0..n {
        let z = target.sample_prior_unconstrained(rng)?;
        let (lp, ll) = target.eval_prior_and_lik(&z)?;
        particles.push(z);
        log_priors.push(lp);
        log_liks.push(ll);
    }

    let mut beta = 0.0_f64;
    let mut log_z = 0.0_f64;
    let mut beta_schedule = vec![0.0_f64];
    let mut ess_history = vec![n as f64];
    let mut scaled = vec![0.0_f64; n];
    let mut mh_scale_mult = 1.0_f64;
    let mut hmc_eps = config.hmc_step_size;
    let opt_rw_factor = 2.38_f64 / (dim as f64).sqrt();

    let mut xi = vec![0.0_f64; dim];
    let mut prop = vec![0.0_f64; dim];
    let mut p_mom = vec![0.0_f64; dim];
    let mut g_prior = vec![0.0_f64; dim];
    let mut g_lik = vec![0.0_f64; dim];
    let mut g_comb = vec![0.0_f64; dim];
    let mut vel = vec![0.0_f64; dim];

    let mut stages = 0usize;
    while beta < 1.0 {
        stages += 1;
        if stages > config.max_stages {
            return Err(SoError::ConvergenceFailure {
                algorithm: "SMC adaptive tempering".to_owned(),
                iterations: stages,
                detail: format!("failed to reach beta = 1.0 (stopped at beta = {beta:.6})"),
            });
        }

        let (delta_beta, ess, log_z_inc) =
            find_next_delta_beta(&log_liks, beta, target_ess, &mut scaled);
        log_z += log_z_inc;
        beta = (beta + delta_beta).min(1.0);
        beta_schedule.push(beta);
        ess_history.push(ess);

        // Normalized importance weights for this stage.
        let lse = logsumexp(&scaled);
        let weights: Vec<f64> = scaled.iter().map(|&s| (s - lse).exp()).collect();

        // Weighted proposal covariance computed before resampling.
        let (cov_w, chol_l) = weighted_covariance_and_chol(&particles, &weights, dim);

        // Systematic resampling of ancestor particles.
        let u0 = rng.next_f64();
        let inv_n = 1.0 / (n as f64);
        let mut new_particles = Vec::with_capacity(n);
        let mut new_priors = Vec::with_capacity(n);
        let mut new_liks = Vec::with_capacity(n);
        let mut cdf = weights[0];
        let mut anc = 0usize;
        for i in 0..n {
            let thresh = ((i as f64) + u0) * inv_n;
            while thresh > cdf && anc + 1 < n {
                anc += 1;
                cdf += weights[anc];
            }
            new_particles.push(particles[anc].clone());
            new_priors.push(log_priors[anc]);
            new_liks.push(log_liks[anc]);
        }
        particles = new_particles;
        log_priors = new_priors;
        log_liks = new_liks;

        // Rejuvenate each particle under tempered target log p_beta(z) = log p0(z) + beta * log lik(z).
        let mut acc_sum = 0.0_f64;
        let mut total_moves = 0usize;

        match config.kernel {
            SmcKernel::RandomWalkMh => {
                let scale = opt_rw_factor * mh_scale_mult;
                for idx in 0..n {
                    let mut cur_lp = log_priors[idx];
                    let mut cur_ll = log_liks[idx];
                    let mut cur_tempered = cur_lp + beta * cur_ll;
                    for _ in 0..config.n_rejuvenation_steps {
                        total_moves += 1;
                        for x in &mut xi {
                            *x = rng.standard_normal();
                        }
                        for i in 0..dim {
                            let mut delta = 0.0_f64;
                            for (j, &xj) in xi.iter().enumerate().take(i + 1) {
                                delta += chol_l[(i, j)] * xj;
                            }
                            prop[i] = particles[idx][i] + scale * delta;
                        }
                        if let Ok((p_lp, p_ll)) = target.eval_prior_and_lik(&prop) {
                            let p_temp = p_lp + beta * p_ll;
                            if p_temp.is_finite() {
                                let log_a = (p_temp - cur_tempered).min(0.0);
                                acc_sum += log_a.exp();
                                if rng.next_f64().ln() < log_a {
                                    particles[idx].copy_from_slice(&prop);
                                    cur_lp = p_lp;
                                    cur_ll = p_ll;
                                    cur_tempered = p_temp;
                                }
                            }
                        }
                    }
                    log_priors[idx] = cur_lp;
                    log_liks[idx] = cur_ll;
                }
                if total_moves > 0 {
                    let mean_acc = acc_sum / (total_moves as f64);
                    mh_scale_mult =
                        (mh_scale_mult * (0.5 * (mean_acc - 0.234)).exp()).clamp(0.05, 4.0);
                }
            }
            SmcKernel::Hmc => {
                for idx in 0..n {
                    for _ in 0..config.n_rejuvenation_steps {
                        total_moves += 1;
                        // Sample momentum p ~ N(0, Sigma^{-1}) via L^T p = xi.
                        for x in &mut p_mom {
                            *x = rng.standard_normal();
                        }
                        for i in (0..dim).rev() {
                            let mut acc = p_mom[i];
                            for k in (i + 1)..dim {
                                acc -= chol_l[(k, i)] * p_mom[k];
                            }
                            p_mom[i] = acc / chol_l[(i, i)];
                        }

                        // Initial kinetic energy 0.5 * p^T Sigma p
                        for (i, vi) in vel.iter_mut().enumerate().take(dim) {
                            let mut s = 0.0_f64;
                            for (j, &pj) in p_mom.iter().enumerate().take(dim) {
                                s += cov_w[(i, j)] * pj;
                            }
                            *vi = s;
                        }
                        let k0 = 0.5
                            * p_mom
                                .iter()
                                .zip(vel.iter())
                                .map(|(&a, &b)| a * b)
                                .sum::<f64>();

                        let Ok((lp0, ll0)) = target.eval_prior_and_lik_grad(
                            &particles[idx],
                            &mut g_prior,
                            &mut g_lik,
                        ) else {
                            continue;
                        };
                        let h0 = -(lp0 + beta * ll0) + k0;
                        for i in 0..dim {
                            g_comb[i] = g_prior[i] + beta * g_lik[i];
                        }
                        prop.copy_from_slice(&particles[idx]);

                        let mut cur_lp = lp0;
                        let mut cur_ll = ll0;
                        let mut ok = true;
                        for _ in 0..config.hmc_leapfrog {
                            for i in 0..dim {
                                p_mom[i] += 0.5 * hmc_eps * g_comb[i];
                            }
                            for (i, vi) in vel.iter_mut().enumerate().take(dim) {
                                let mut s = 0.0_f64;
                                for (j, &pj) in p_mom.iter().enumerate().take(dim) {
                                    s += cov_w[(i, j)] * pj;
                                }
                                *vi = s;
                            }
                            for i in 0..dim {
                                prop[i] += hmc_eps * vel[i];
                            }
                            match target.eval_prior_and_lik_grad(&prop, &mut g_prior, &mut g_lik) {
                                Ok((p_lp, p_ll))
                                    if p_lp.is_finite()
                                        && p_ll.is_finite()
                                        && g_prior.iter().all(|v| v.is_finite())
                                        && g_lik.iter().all(|v| v.is_finite()) =>
                                {
                                    cur_lp = p_lp;
                                    cur_ll = p_ll;
                                    for i in 0..dim {
                                        g_comb[i] = g_prior[i] + beta * g_lik[i];
                                        p_mom[i] += 0.5 * hmc_eps * g_comb[i];
                                    }
                                }
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if !ok {
                            continue;
                        }
                        for (i, vi) in vel.iter_mut().enumerate().take(dim) {
                            let mut s = 0.0_f64;
                            for (j, &pj) in p_mom.iter().enumerate().take(dim) {
                                s += cov_w[(i, j)] * pj;
                            }
                            *vi = s;
                        }
                        let k1 = 0.5
                            * p_mom
                                .iter()
                                .zip(vel.iter())
                                .map(|(&a, &b)| a * b)
                                .sum::<f64>();
                        let h1 = -(cur_lp + beta * cur_ll) + k1;
                        if h1.is_finite() {
                            let log_a = (h0 - h1).min(0.0);
                            acc_sum += log_a.exp();
                            if rng.next_f64().ln() < log_a {
                                particles[idx].copy_from_slice(&prop);
                                log_priors[idx] = cur_lp;
                                log_liks[idx] = cur_ll;
                            }
                        }
                    }
                }
                if total_moves > 0 {
                    let mean_acc = acc_sum / (total_moves as f64);
                    hmc_eps = (hmc_eps * (0.5 * (mean_acc - 0.65)).exp()).clamp(1e-4, 2.0);
                }
            }
        }
    }

    let mut constrained = Vec::with_capacity(n);
    let mut lps = Vec::with_capacity(n);
    for ((z, &lp), &ll) in particles.iter().zip(log_priors.iter()).zip(log_liks.iter()) {
        constrained.push(target.constrain(z)?);
        lps.push(lp + ll);
    }

    Ok(SmcChainOutput {
        constrained,
        unconstrained: particles,
        lps,
        log_z,
        beta_schedule,
        ess_history,
        n_stages: stages,
    })
}

/// Run multi-chain Rayon-parallel adaptive-tempering Sequential Monte Carlo (SMC).
///
/// # Errors
///
/// Returns validation errors for invalid configuration, prior sampling errors, or
/// [`SoError::ConvergenceFailure`] if `max_stages` is exceeded.
pub fn sample_smc<T: SmcTarget + ?Sized>(target: &T, config: &SmcConfig) -> SoResult<SmcResult> {
    let dim = target.dim();
    if dim == 0
        || config.n_chains == 0
        || config.n_particles < 10
        || config.n_rejuvenation_steps == 0
        || config.max_stages == 0
    {
        return Err(SoError::InvalidInput(
            "SmcConfig requires dim >= 1, n_chains >= 1, n_particles >= 10, n_rejuvenation_steps >= 1, max_stages >= 1"
                .to_owned(),
        ));
    }
    if !config.ess_threshold.is_finite() || !(0.05..=0.99).contains(&config.ess_threshold) {
        return Err(SoError::InvalidInput(format!(
            "SmcConfig::ess_threshold must lie in [0.05, 0.99], got {}",
            config.ess_threshold
        )));
    }
    validate_positive("hmc_step_size", config.hmc_step_size)?;

    let streams = SoRng::seed(config.seed).split_streams(config.n_chains);
    let chains: SoResult<Vec<SmcChainOutput>> = streams
        .into_par_iter()
        .map(|mut rng| run_smc_chain(target, config, &mut rng))
        .collect();
    let chains = chains?;

    let mut draws = Vec::with_capacity(config.n_chains);
    let mut unc_draws = Vec::with_capacity(config.n_chains);
    let mut lp_chains = Vec::with_capacity(config.n_chains);
    let mut energy_chains = Vec::with_capacity(config.n_chains);
    let mut chain_log_z = Vec::with_capacity(config.n_chains);
    let mut beta_schedule = Vec::with_capacity(config.n_chains);
    let mut ess_history = Vec::with_capacity(config.n_chains);
    let mut n_stages = Vec::with_capacity(config.n_chains);

    for ch in chains {
        let energies: Vec<f64> = ch.lps.iter().map(|&lp| -lp).collect();
        draws.push(ch.constrained);
        unc_draws.push(ch.unconstrained);
        lp_chains.push(ch.lps);
        energy_chains.push(energies);
        chain_log_z.push(ch.log_z);
        beta_schedule.push(ch.beta_schedule);
        ess_history.push(ch.ess_history);
        n_stages.push(ch.n_stages);
    }

    let log_marginal_likelihood = logsumexp(&chain_log_z) - (config.n_chains as f64).ln();
    let log_likelihood = if config.compute_log_lik {
        target.pointwise_log_lik(&unc_draws)?
    } else {
        None
    };

    let n_p = config.n_particles;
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
        log_likelihood,
        Some(config.seed),
        "smc",
    )?;

    Ok(SmcResult {
        draws: idata,
        log_marginal_likelihood,
        chain_log_marginal_likelihoods: chain_log_z,
        beta_schedule,
        ess_history,
        n_stages,
    })
}
