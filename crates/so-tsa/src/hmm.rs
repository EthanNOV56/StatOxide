//! Multivariate Hidden Markov Models (`HmmModel`) with Rabiner (1989) max-shifted
//! scaling, automatic log-domain `logsumexp` fallback, provably monotone Baum–Welch EM,
//! exact spectral covariance projection, and Viterbi decoding (`hmmlearn` parity).
//!
//! Supports four emission families across single or multiple variable-length sequences:
//! - [`HmmEmission::Discrete`] (categorical emissions over `0..n_symbols`, $D = 1$)
//! - [`HmmEmission::GaussianDiag`] (multivariate Gaussian with diagonal covariance)
//! - [`HmmEmission::GaussianFull`] (multivariate Gaussian with full SPD covariance and
//!   exact von Neumann spectral floor projection $\Sigma_k \succeq \tau_{\mathrm{cov}} I_D$)
//! - [`HmmEmission::Poisson`] (independent multivariate Poisson count emissions)

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_non_negative, validate_positive};
use so_linalg::{
    CholeskySolver, Mat, MatRef, SymEigSolver, mat_from_row_major, mat_to_row_major, symmetrize,
    validate_finite_mat,
};
use so_special::{NeumaierSum, lgamma, logsumexp};

use crate::utils::{HALF_LN_2PI, info_criteria, serde_mat, serde_vec_mat};

/// Minimum Poisson emission rate floor $\lambda_{\min} = 10^{-12}$.
const POISSON_RATE_FLOOR: f64 = 1e-12;
/// Minimum state responsibility threshold below which an unpopulated state keeps its prior params.
const MIN_STATE_WEIGHT: f64 = 1e-15;

/// Emission distribution family for [`HmmModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HmmEmission {
    /// Categorical discrete emission over `0..n_symbols` (`dim == 1`).
    Discrete {
        /// Number of discrete emission symbols $M \ge 2$.
        n_symbols: usize,
    },
    /// Multivariate Gaussian emission with diagonal covariance per hidden state.
    GaussianDiag {
        /// Observation feature dimension $D \ge 1$.
        dim: usize,
    },
    /// Multivariate Gaussian emission with full SPD covariance per hidden state.
    GaussianFull {
        /// Observation feature dimension $D \ge 1$.
        dim: usize,
    },
    /// Multivariate independent Poisson count emission per hidden state.
    Poisson {
        /// Observation count dimension $D \ge 1$.
        dim: usize,
    },
}

impl HmmEmission {
    /// Expected number of observation columns $D$.
    #[must_use]
    pub const fn obs_dim(self) -> usize {
        match self {
            Self::Discrete { .. } => 1,
            Self::GaussianDiag { dim } | Self::GaussianFull { dim } | Self::Poisson { dim } => dim,
        }
    }

    /// Number of free emission parameters across $K$ hidden states.
    #[must_use]
    pub const fn free_params(self, n_states: usize) -> usize {
        match self {
            Self::Discrete { n_symbols } => n_states * n_symbols.saturating_sub(1),
            Self::GaussianDiag { dim } => 2 * n_states * dim,
            Self::GaussianFull { dim } => n_states * dim + n_states * dim * (dim + 1) / 2,
            Self::Poisson { dim } => n_states * dim,
        }
    }

    fn validate(self) -> SoResult<()> {
        match self {
            Self::Discrete { n_symbols } => {
                if n_symbols < 2 {
                    return Err(SoError::InvalidInput(format!(
                        "HmmEmission::Discrete requires n_symbols >= 2, got {n_symbols}"
                    )));
                }
            }
            Self::GaussianDiag { dim } | Self::GaussianFull { dim } | Self::Poisson { dim } => {
                if dim == 0 {
                    return Err(SoError::InvalidInput(
                        "HmmEmission observation dimension must be at least 1".to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Initialization strategy for multi-start Baum–Welch EM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HmmInitMethod {
    /// Deterministic k-means++ seeding over pooled observations (default).
    #[default]
    KMeans,
    /// Quantile-partitioned state seeding along the first coordinate.
    Quantile,
    /// Random Dirichlet-style responsibility assignment per restart.
    Random,
}

/// Configuration for [`HmmModel::fit`] and [`HmmModel::fit_sequences`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HmmConfig {
    /// Number of hidden Markov states $K \ge 1$.
    pub n_states: usize,
    /// Emission distribution family.
    pub emission: HmmEmission,
    /// Maximum Baum–Welch EM iterations per restart (default `200`).
    pub max_iter: usize,
    /// Convergence tolerance on $\Delta \mathcal{L}_{\mathrm{MAP}}$ (default `1e-6`).
    pub tol: f64,
    /// Number of independent parallel multi-start restarts (default `5`).
    pub n_init: usize,
    /// Restart initialization strategy (default [`HmmInitMethod::KMeans`]).
    pub init_method: HmmInitMethod,
    /// Spectral eigenvalue / diagonal variance lower bound $\tau_{\mathrm{cov}} > 0$ (default `1e-6`).
    pub cov_reg: f64,
    /// Symmetric Dirichlet pseudo-count $\kappa \ge 0$ on $\pi$, $A$, and discrete $B$ (default `0.0` = MLE).
    pub dirichlet_prior: f64,
    /// Master deterministic seed for [`SoRng::split_streams`] (default `42`).
    pub seed: u64,
}

impl HmmConfig {
    /// Construct a default configuration for `n_states` hidden states and `emission`.
    #[must_use]
    pub fn new(n_states: usize, emission: HmmEmission) -> Self {
        Self {
            n_states,
            emission,
            max_iter: 200,
            tol: 1e-6,
            n_init: 5,
            init_method: HmmInitMethod::KMeans,
            cov_reg: 1e-6,
            dirichlet_prior: 0.0,
            seed: 42,
        }
    }

    /// Set the maximum number of EM iterations per restart.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the convergence tolerance on MAP log-likelihood improvement.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set the number of parallel random restarts.
    #[must_use]
    pub const fn with_n_init(mut self, n_init: usize) -> Self {
        self.n_init = n_init;
        self
    }

    /// Set the parameter initialization method.
    #[must_use]
    pub const fn with_init_method(mut self, init_method: HmmInitMethod) -> Self {
        self.init_method = init_method;
        self
    }

    /// Set the minimum covariance eigenvalue / variance floor $\tau_{\mathrm{cov}} > 0$.
    #[must_use]
    pub const fn with_cov_reg(mut self, cov_reg: f64) -> Self {
        self.cov_reg = cov_reg;
        self
    }

    /// Set the symmetric Dirichlet pseudo-count $\kappa \ge 0$.
    #[must_use]
    pub const fn with_dirichlet_prior(mut self, dirichlet_prior: f64) -> Self {
        self.dirichlet_prior = dirichlet_prior;
        self
    }

    /// Set the deterministic master RNG seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validate all configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid settings.
    pub fn validate(&self) -> SoResult<()> {
        if self.n_states == 0 {
            return Err(SoError::InvalidInput(
                "HmmConfig::n_states must be at least 1".to_owned(),
            ));
        }
        self.emission.validate()?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "HmmConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("HmmConfig::tol", self.tol)?;
        if self.n_init == 0 {
            return Err(SoError::InvalidInput(
                "HmmConfig::n_init must be at least 1".to_owned(),
            ));
        }
        validate_positive("HmmConfig::cov_reg", self.cov_reg)?;
        validate_non_negative("HmmConfig::dirichlet_prior", self.dirichlet_prior)?;
        Ok(())
    }
}

/// Fitted state-conditional emission parameters for [`HmmFit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HmmEmissionParams {
    /// Discrete emission probability matrix $B \in \mathbb{R}^{K \times M}$ with unit row sums.
    Discrete {
        /// Row-stochastic emission probabilities (`n_states x n_symbols`).
        #[serde(with = "serde_mat")]
        probs: Mat<f64>,
    },
    /// Diagonal multivariate Gaussian parameters per hidden state.
    GaussianDiag {
        /// State means $\mu_k \in \mathbb{R}^D$ (`n_states x dim`).
        #[serde(with = "serde_mat")]
        means: Mat<f64>,
        /// State diagonal variances $\sigma_{kd}^2 \ge \tau_{\mathrm{cov}}$ (`n_states x dim`).
        #[serde(with = "serde_mat")]
        variances: Mat<f64>,
    },
    /// Full-covariance multivariate Gaussian parameters per hidden state.
    GaussianFull {
        /// State means $\mu_k \in \mathbb{R}^D$ (`n_states x dim`).
        #[serde(with = "serde_mat")]
        means: Mat<f64>,
        /// State SPD covariance matrices $\Sigma_k \succeq \tau_{\mathrm{cov}} I_D$ (length `n_states`).
        #[serde(with = "serde_vec_mat")]
        covariances: Vec<Mat<f64>>,
    },
    /// Independent multivariate Poisson emission rates $\lambda_{kd} \ge 10^{-12}$.
    Poisson {
        /// State Poisson rates (`n_states x dim`).
        #[serde(with = "serde_mat")]
        rates: Mat<f64>,
    },
}

/// Fitted Hidden Markov Model returned by [`HmmModel::fit`] and [`HmmModel::fit_sequences`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HmmFit {
    /// Number of hidden states $K$.
    pub n_states: usize,
    /// Emission family specification.
    pub emission: HmmEmission,
    /// Initial state distribution $\pi \in \Delta^{K-1}$ (length `n_states`).
    pub start_prob: Vec<f64>,
    /// Row-stochastic state transition matrix $A \in \mathbb{R}^{K \times K}$.
    #[serde(with = "serde_mat")]
    pub trans_mat: Mat<f64>,
    /// Fitted state-conditional emission parameters.
    pub emission_params: HmmEmissionParams,
    /// Total observed data log-likelihood $\sum_{r=1}^R \ell(Y^{(r)})$.
    pub log_likelihood: f64,
    /// Maximized MAP objective $\mathcal{L}_{\mathrm{MAP}}$ (equals `log_likelihood` when `dirichlet_prior == 0.0`).
    pub map_objective: f64,
    /// Total number of free parameters $p_{\mathrm{free}}$.
    pub n_free_params: usize,
    /// Total observations $N_{\mathrm{tot}} = \sum_{r=1}^R T_r$.
    pub n_obs: usize,
    /// Number of independent training sequences $R$.
    pub n_sequences: usize,
    /// Akaike Information Criterion $-2\ell + 2 p_{\mathrm{free}}$.
    pub aic: f64,
    /// Bayesian Information Criterion $-2\ell + p_{\mathrm{free}} \ln N_{\mathrm{tot}}$.
    pub bic: f64,
    /// Number of Baum–Welch EM iterations completed on the winning restart.
    pub n_iter: usize,
    /// Whether the winning restart satisfied the convergence tolerance.
    pub converged: bool,
    /// Monotone $\mathcal{L}_{\mathrm{MAP}}$ trace across EM iterations on the winning restart.
    pub log_likelihood_history: Vec<f64>,
}

/// Multivariate Hidden Markov Model estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct HmmModel;

/// Validated, pre-extracted sequence buffer used internally during EM and decoding.
struct PreparedSeq {
    t_len: usize,
    dim: usize,
    /// Row-major `t_len * dim` observations.
    data_rm: Vec<f64>,
    /// Discrete symbol indices (populated only for `HmmEmission::Discrete`).
    symbols: Vec<usize>,
    /// Precomputed $\sum_{d=0}^{D-1} \ln(y_{td}!)$ per time step (populated only for `HmmEmission::Poisson`).
    poisson_const: Vec<f64>,
}

/// Internal parameter state mutated across Baum–Welch EM iterations.
#[derive(Clone)]
struct HmmState {
    start_prob: Vec<f64>,
    trans_mat: Mat<f64>,
    emission: HmmEmissionParams,
}

/// Per-sequence forward–backward posterior outputs.
struct FbResult {
    log_lik: f64,
    /// Row-major `T x K` state posteriors $\gamma_t(k)$.
    gamma: Vec<f64>,
    /// Summed transition posteriors $\sum_{t=0}^{T-2} \xi_t(i, j)$ in row-major `K x K`
    /// (all zeros when `T == 1`).
    xi_sum: Vec<f64>,
}

/// Result of one independent Baum–Welch restart.
struct RestartResult {
    state: HmmState,
    log_lik: f64,
    map_obj: f64,
    n_iter: usize,
    converged: bool,
    history: Vec<f64>,
}

#[inline]
fn safe_ln(x: f64) -> f64 {
    if x > 0.0 { x.ln() } else { f64::NEG_INFINITY }
}

fn prepare_sequence(seq: MatRef<'_, f64>, emission: HmmEmission) -> SoResult<PreparedSeq> {
    let t_len = seq.nrows();
    let dim = seq.ncols();
    if t_len == 0 {
        return Err(SoError::InsufficientObservations {
            context: "HmmModel sequence length".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let expected_dim = emission.obs_dim();
    if dim != expected_dim {
        return Err(SoError::DimensionMismatch {
            context: "HmmModel sequence columns".to_owned(),
            expected: expected_dim,
            actual: dim,
        });
    }
    validate_finite_mat("sequence", seq)?;

    let data_rm = mat_to_row_major(seq);
    let mut symbols = Vec::new();
    let mut poisson_const = Vec::new();

    match emission {
        HmmEmission::Discrete { n_symbols } => {
            symbols.reserve(t_len);
            for (t, &v) in data_rm.iter().enumerate() {
                let rounded = v.round();
                if (v - rounded).abs() > 1e-9 || rounded < 0.0 || rounded >= (n_symbols as f64) {
                    return Err(SoError::InvalidInput(format!(
                        "Discrete HMM observation at t={t} must be an integer in 0..{n_symbols}, got {v}"
                    )));
                }
                symbols.push(rounded as usize);
            }
        }
        HmmEmission::Poisson { .. } => {
            poisson_const.reserve(t_len);
            for t in 0..t_len {
                let mut c = 0.0_f64;
                let base = t * dim;
                for d in 0..dim {
                    let v = data_rm[base + d];
                    let rounded = v.round();
                    if (v - rounded).abs() > 1e-9 || rounded < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "Poisson HMM observation at (t={t}, d={d}) must be a non-negative integer, got {v}"
                        )));
                    }
                    c += lgamma(rounded + 1.0);
                }
                poisson_const.push(c);
            }
        }
        HmmEmission::GaussianDiag { .. } | HmmEmission::GaussianFull { .. } => {}
    }

    Ok(PreparedSeq {
        t_len,
        dim,
        data_rm,
        symbols,
        poisson_const,
    })
}

/// Evaluate the `T x K` row-major log-emission matrix $\ell_{t, k} = \ln b_k(y_t)$.
fn compute_log_emissions(
    seq: &PreparedSeq,
    n_states: usize,
    params: &HmmEmissionParams,
) -> SoResult<Vec<f64>> {
    let t_len = seq.t_len;
    let d_dim = seq.dim;
    let mut log_b = vec![0.0_f64; t_len * n_states];

    match params {
        HmmEmissionParams::Discrete { probs } => {
            let m = probs.ncols();
            let mut log_probs = vec![f64::NEG_INFINITY; n_states * m];
            for k in 0..n_states {
                for s in 0..m {
                    log_probs[k * m + s] = safe_ln(probs[(k, s)]);
                }
            }
            for (t, &sym) in seq.symbols.iter().enumerate() {
                let row_off = t * n_states;
                for k in 0..n_states {
                    log_b[row_off + k] = log_probs[k * m + sym];
                }
            }
        }
        HmmEmissionParams::GaussianDiag { means, variances } => {
            let mut const_k = vec![0.0_f64; n_states];
            let mut inv_var = vec![0.0_f64; n_states * d_dim];
            let mut mu_rm = vec![0.0_f64; n_states * d_dim];
            for k in 0..n_states {
                let mut sum_ln = 0.0_f64;
                for d in 0..d_dim {
                    let v = variances[(k, d)];
                    if !v.is_finite() || v <= 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "GaussianDiag HMM variance non-positive at state {k}, dim {d}"
                        )));
                    }
                    sum_ln += v.ln();
                    inv_var[k * d_dim + d] = 1.0 / v;
                    mu_rm[k * d_dim + d] = means[(k, d)];
                }
                const_k[k] = -(d_dim as f64) * HALF_LN_2PI - 0.5 * sum_ln;
            }
            for t in 0..t_len {
                let y = &seq.data_rm[t * d_dim..(t + 1) * d_dim];
                let out = &mut log_b[t * n_states..(t + 1) * n_states];
                for k in 0..n_states {
                    let mu_k = &mu_rm[k * d_dim..(k + 1) * d_dim];
                    let iv_k = &inv_var[k * d_dim..(k + 1) * d_dim];
                    let mut quad = 0.0_f64;
                    for d in 0..d_dim {
                        let diff = y[d] - mu_k[d];
                        quad += diff * diff * iv_k[d];
                    }
                    out[k] = const_k[k] - 0.5 * quad;
                }
            }
        }
        HmmEmissionParams::GaussianFull { means, covariances } => {
            let mut diff_buf = vec![0.0_f64; d_dim];
            let mut z_buf = vec![0.0_f64; d_dim];
            for (k, cov) in covariances.iter().enumerate() {
                let chol = CholeskySolver::factor(cov.as_ref())?;
                let lower = chol.lower_factor();
                let log_det = chol.log_det();
                let c_k = -(d_dim as f64) * HALF_LN_2PI - 0.5 * log_det;
                let mut mu_k = vec![0.0_f64; d_dim];
                for d in 0..d_dim {
                    mu_k[d] = means[(k, d)];
                }
                // Copy lower triangular rows into contiguous row-major buffer for fast L1 solve.
                let mut l_rm = vec![0.0_f64; d_dim * d_dim];
                let mut inv_l_diag = vec![0.0_f64; d_dim];
                for r in 0..d_dim {
                    inv_l_diag[r] = 1.0 / lower[(r, r)];
                    for c in 0..=r {
                        l_rm[r * d_dim + c] = lower[(r, c)];
                    }
                }
                for t in 0..t_len {
                    let y = &seq.data_rm[t * d_dim..(t + 1) * d_dim];
                    for d in 0..d_dim {
                        diff_buf[d] = y[d] - mu_k[d];
                    }
                    let mut quad = 0.0_f64;
                    for r in 0..d_dim {
                        let mut acc = diff_buf[r];
                        let l_row = &l_rm[r * d_dim..r * d_dim + r];
                        for c in 0..r {
                            acc -= l_row[c] * z_buf[c];
                        }
                        let zr = acc * inv_l_diag[r];
                        z_buf[r] = zr;
                        quad += zr * zr;
                    }
                    log_b[t * n_states + k] = c_k - 0.5 * quad;
                }
            }
        }
        HmmEmissionParams::Poisson { rates } => {
            let mut sum_lam = vec![0.0_f64; n_states];
            let mut ln_lam = vec![0.0_f64; n_states * d_dim];
            for k in 0..n_states {
                let mut s = 0.0_f64;
                for d in 0..d_dim {
                    let lam = rates[(k, d)].max(POISSON_RATE_FLOOR);
                    s += lam;
                    ln_lam[k * d_dim + d] = lam.ln();
                }
                sum_lam[k] = s;
            }
            for t in 0..t_len {
                let y = &seq.data_rm[t * d_dim..(t + 1) * d_dim];
                let c_t = seq.poisson_const[t];
                let out = &mut log_b[t * n_states..(t + 1) * n_states];
                for k in 0..n_states {
                    let ll_k = &ln_lam[k * d_dim..(k + 1) * d_dim];
                    let mut dot_yl = 0.0_f64;
                    for d in 0..d_dim {
                        if y[d] > 0.0 {
                            dot_yl += y[d] * ll_k[d];
                        }
                    }
                    out[k] = dot_yl - sum_lam[k] - c_t;
                }
            }
        }
    }

    Ok(log_b)
}

/// Exact log-domain forward–backward fallback using `logsumexp`.
///
/// Triggered whenever max-shifted Rabiner scaling encounters any zero or non-finite
/// normalization (`c_t <= 0`, `!c_t.is_finite()`, `b_t <= 0`, `gamma_denom <= 0`, or
/// `xi_denom <= 0`), preventing `0.0 / 0.0 = NaN` on cyclic/sparse transition topologies.
fn forward_backward_log_domain(
    log_b: &[f64],
    t_len: usize,
    k_states: usize,
    start_prob: &[f64],
    trans_rm: &[f64],
) -> SoResult<FbResult> {
    let log_pi: Vec<f64> = start_prob.iter().map(|&p| safe_ln(p)).collect();
    let log_a: Vec<f64> = trans_rm.iter().map(|&a| safe_ln(a)).collect();

    let mut log_alpha = vec![f64::NEG_INFINITY; t_len * k_states];
    for k in 0..k_states {
        log_alpha[k] = log_pi[k] + log_b[k];
    }

    let mut tmp = vec![f64::NEG_INFINITY; k_states];
    for t in 1..t_len {
        let prev_off = (t - 1) * k_states;
        let cur_off = t * k_states;
        for j in 0..k_states {
            for i in 0..k_states {
                tmp[i] = log_alpha[prev_off + i] + log_a[i * k_states + j];
            }
            log_alpha[cur_off + j] = log_b[cur_off + j] + logsumexp(&tmp);
        }
    }

    let last_off = (t_len - 1) * k_states;
    let log_lik = logsumexp(&log_alpha[last_off..last_off + k_states]);
    if !log_lik.is_finite() {
        return Err(SoError::NumericalInstability(
            "HMM sequence has zero likelihood (-inf) under current parameters".to_owned(),
        ));
    }

    let mut log_beta = vec![f64::NEG_INFINITY; t_len * k_states];
    log_beta[last_off..last_off + k_states].fill(0.0);
    for t in (0..t_len.saturating_sub(1)).rev() {
        let cur_off = t * k_states;
        let next_off = (t + 1) * k_states;
        for i in 0..k_states {
            for j in 0..k_states {
                tmp[j] = log_a[i * k_states + j] + log_b[next_off + j] + log_beta[next_off + j];
            }
            log_beta[cur_off + i] = logsumexp(&tmp);
        }
    }

    let mut gamma = vec![0.0_f64; t_len * k_states];
    for t in 0..t_len {
        let off = t * k_states;
        for k in 0..k_states {
            tmp[k] = log_alpha[off + k] + log_beta[off + k];
        }
        let lse = logsumexp(&tmp);
        if !lse.is_finite() {
            return Err(SoError::NumericalInstability(
                "HMM log-domain posterior normalization failed".to_owned(),
            ));
        }
        for k in 0..k_states {
            gamma[off + k] = (tmp[k] - lse).exp();
        }
    }

    let mut xi_sum = vec![0.0_f64; k_states * k_states];
    if t_len >= 2 {
        let mut xi_buf = vec![f64::NEG_INFINITY; k_states * k_states];
        for t in 0..(t_len - 1) {
            let off = t * k_states;
            let next_off = (t + 1) * k_states;
            for i in 0..k_states {
                let la_i = log_alpha[off + i];
                for j in 0..k_states {
                    xi_buf[i * k_states + j] = la_i
                        + log_a[i * k_states + j]
                        + log_b[next_off + j]
                        + log_beta[next_off + j];
                }
            }
            let lse_xi = logsumexp(&xi_buf);
            if !lse_xi.is_finite() {
                return Err(SoError::NumericalInstability(
                    "HMM log-domain transition posterior normalization failed".to_owned(),
                ));
            }
            for idx in 0..(k_states * k_states) {
                xi_sum[idx] += (xi_buf[idx] - lse_xi).exp();
            }
        }
    }

    Ok(FbResult {
        log_lik,
        gamma,
        xi_sum,
    })
}

/// Max-shifted Rabiner-scaled forward–backward with automatic log-domain fallback.
fn forward_backward(
    log_b: &[f64],
    t_len: usize,
    k_states: usize,
    start_prob: &[f64],
    trans_rm: &[f64],
    need_xi: bool,
) -> SoResult<FbResult> {
    let mut m_shift = vec![0.0_f64; t_len];
    let mut b_tilde = vec![0.0_f64; t_len * k_states];
    for (t, mt_slot) in m_shift.iter_mut().enumerate() {
        let off = t * k_states;
        let row = &log_b[off..off + k_states];
        let mut mt = f64::NEG_INFINITY;
        for &v in row {
            if v > mt {
                mt = v;
            }
        }
        if !mt.is_finite() {
            return forward_backward_log_domain(log_b, t_len, k_states, start_prob, trans_rm);
        }
        *mt_slot = mt;
        for (dst, &val) in b_tilde[off..off + k_states].iter_mut().zip(row.iter()) {
            *dst = (val - mt).exp();
        }
    }

    // Forward pass.
    let mut alpha_hat = vec![0.0_f64; t_len * k_states];
    let mut ll_acc = NeumaierSum::new();

    let mut c0 = 0.0_f64;
    for k in 0..k_states {
        let v = start_prob[k] * b_tilde[k];
        alpha_hat[k] = v;
        c0 += v;
    }
    if c0 <= 0.0 || !c0.is_finite() {
        return forward_backward_log_domain(log_b, t_len, k_states, start_prob, trans_rm);
    }
    let inv_c0 = 1.0 / c0;
    for v in alpha_hat.iter_mut().take(k_states) {
        *v *= inv_c0;
    }
    ll_acc.add(m_shift[0] + c0.ln());

    if t_len == 1 {
        let xi_sum = vec![0.0_f64; k_states * k_states];
        return Ok(FbResult {
            log_lik: ll_acc.sum(),
            gamma: alpha_hat,
            xi_sum,
        });
    }

    for (t, &mt) in m_shift.iter().enumerate().skip(1) {
        let prev_off = (t - 1) * k_states;
        let cur_off = t * k_states;
        let mut ct = 0.0_f64;
        for j in 0..k_states {
            let mut sum_i = 0.0_f64;
            for i in 0..k_states {
                sum_i += alpha_hat[prev_off + i] * trans_rm[i * k_states + j];
            }
            let val = b_tilde[cur_off + j] * sum_i;
            alpha_hat[cur_off + j] = val;
            ct += val;
        }
        if ct <= 0.0 || !ct.is_finite() {
            return forward_backward_log_domain(log_b, t_len, k_states, start_prob, trans_rm);
        }
        let inv_ct = 1.0 / ct;
        for v in &mut alpha_hat[cur_off..cur_off + k_states] {
            *v *= inv_ct;
        }
        ll_acc.add(mt + ct.ln());
    }

    // Self-normalized backward pass.
    let mut beta_hat = vec![0.0_f64; t_len * k_states];
    let inv_k = 1.0 / (k_states as f64);
    let last_off = (t_len - 1) * k_states;
    beta_hat[last_off..last_off + k_states].fill(inv_k);

    let mut b_beta = vec![0.0_f64; k_states];
    for t in (0..(t_len - 1)).rev() {
        let cur_off = t * k_states;
        let next_off = (t + 1) * k_states;
        for j in 0..k_states {
            b_beta[j] = b_tilde[next_off + j] * beta_hat[next_off + j];
        }
        let mut bt = 0.0_f64;
        for i in 0..k_states {
            let a_row = &trans_rm[i * k_states..(i + 1) * k_states];
            let mut sum_j = 0.0_f64;
            for j in 0..k_states {
                sum_j += a_row[j] * b_beta[j];
            }
            beta_hat[cur_off + i] = sum_j;
            bt += sum_j;
        }
        if bt <= 0.0 || !bt.is_finite() {
            return forward_backward_log_domain(log_b, t_len, k_states, start_prob, trans_rm);
        }
        let inv_bt = 1.0 / bt;
        for v in &mut beta_hat[cur_off..cur_off + k_states] {
            *v *= inv_bt;
        }
    }

    // Exact state posteriors gamma_t(i) with full fallback guard.
    let mut gamma = vec![0.0_f64; t_len * k_states];
    for t in 0..t_len {
        let off = t * k_states;
        let mut gamma_denom = 0.0_f64;
        for i in 0..k_states {
            let v = alpha_hat[off + i] * beta_hat[off + i];
            gamma[off + i] = v;
            gamma_denom += v;
        }
        if gamma_denom <= 0.0 || !gamma_denom.is_finite() {
            return forward_backward_log_domain(log_b, t_len, k_states, start_prob, trans_rm);
        }
        let inv_g = 1.0 / gamma_denom;
        for v in &mut gamma[off..off + k_states] {
            *v *= inv_g;
        }
    }

    // Exact transition posteriors xi_t(i, j) with full fallback guard.
    let mut xi_sum = vec![0.0_f64; k_states * k_states];
    if need_xi {
        let mut xi_t = vec![0.0_f64; k_states * k_states];
        for t in 0..(t_len - 1) {
            let off = t * k_states;
            let next_off = (t + 1) * k_states;
            for j in 0..k_states {
                b_beta[j] = b_tilde[next_off + j] * beta_hat[next_off + j];
            }
            let mut xi_denom = 0.0_f64;
            for i in 0..k_states {
                let ai = alpha_hat[off + i];
                let a_row = &trans_rm[i * k_states..(i + 1) * k_states];
                let xi_row = &mut xi_t[i * k_states..(i + 1) * k_states];
                for j in 0..k_states {
                    let v = ai * a_row[j] * b_beta[j];
                    xi_row[j] = v;
                    xi_denom += v;
                }
            }
            if xi_denom <= 0.0 || !xi_denom.is_finite() {
                return forward_backward_log_domain(log_b, t_len, k_states, start_prob, trans_rm);
            }
            let inv_xi = 1.0 / xi_denom;
            for idx in 0..(k_states * k_states) {
                xi_sum[idx] += xi_t[idx] * inv_xi;
            }
        }
    }

    Ok(FbResult {
        log_lik: ll_acc.sum(),
        gamma,
        xi_sum,
    })
}

/// Forward-only log-likelihood evaluation for `score`.
fn forward_log_likelihood(
    log_b: &[f64],
    t_len: usize,
    k_states: usize,
    start_prob: &[f64],
    trans_rm: &[f64],
) -> SoResult<f64> {
    let mut alpha = vec![0.0_f64; k_states];
    let mut next_alpha = vec![0.0_f64; k_states];
    let mut b_tilde = vec![0.0_f64; k_states];
    let mut ll_acc = NeumaierSum::new();

    for t in 0..t_len {
        let off = t * k_states;
        let row = &log_b[off..off + k_states];
        let mut mt = f64::NEG_INFINITY;
        for &v in row {
            if v > mt {
                mt = v;
            }
        }
        if !mt.is_finite() {
            return forward_log_likelihood_log_domain(log_b, t_len, k_states, start_prob, trans_rm);
        }
        for k in 0..k_states {
            b_tilde[k] = (row[k] - mt).exp();
        }
        let mut ct = 0.0_f64;
        if t == 0 {
            for k in 0..k_states {
                let v = start_prob[k] * b_tilde[k];
                alpha[k] = v;
                ct += v;
            }
        } else {
            for j in 0..k_states {
                let mut sum_i = 0.0_f64;
                for i in 0..k_states {
                    sum_i += alpha[i] * trans_rm[i * k_states + j];
                }
                let v = b_tilde[j] * sum_i;
                next_alpha[j] = v;
                ct += v;
            }
            alpha.copy_from_slice(&next_alpha);
        }
        if ct <= 0.0 || !ct.is_finite() {
            return forward_log_likelihood_log_domain(log_b, t_len, k_states, start_prob, trans_rm);
        }
        let inv_ct = 1.0 / ct;
        for v in &mut alpha {
            *v *= inv_ct;
        }
        ll_acc.add(mt + ct.ln());
    }
    Ok(ll_acc.sum())
}

fn forward_log_likelihood_log_domain(
    log_b: &[f64],
    t_len: usize,
    k_states: usize,
    start_prob: &[f64],
    trans_rm: &[f64],
) -> SoResult<f64> {
    let log_pi: Vec<f64> = start_prob.iter().map(|&p| safe_ln(p)).collect();
    let log_a: Vec<f64> = trans_rm.iter().map(|&a| safe_ln(a)).collect();
    let mut prev: Vec<f64> = (0..k_states).map(|k| log_pi[k] + log_b[k]).collect();
    let mut cur = vec![f64::NEG_INFINITY; k_states];
    let mut tmp = vec![f64::NEG_INFINITY; k_states];

    for t in 1..t_len {
        let off = t * k_states;
        for j in 0..k_states {
            for i in 0..k_states {
                tmp[i] = prev[i] + log_a[i * k_states + j];
            }
            cur[j] = log_b[off + j] + logsumexp(&tmp);
        }
        prev.copy_from_slice(&cur);
    }
    let ll = logsumexp(&prev);
    if !ll.is_finite() {
        return Err(SoError::NumericalInstability(
            "HMM sequence has zero likelihood (-inf) under current parameters".to_owned(),
        ));
    }
    Ok(ll)
}

/// Exact MAP log-prior contribution for symmetric Dirichlet pseudo-count $\kappa \ge 0$.
fn map_prior_penalty(state: &HmmState, kappa: f64) -> f64 {
    if kappa <= 0.0 {
        return 0.0;
    }
    let mut acc = NeumaierSum::new();
    for &p in &state.start_prob {
        acc.add(safe_ln(p));
    }
    let k = state.start_prob.len();
    for i in 0..k {
        for j in 0..k {
            acc.add(safe_ln(state.trans_mat[(i, j)]));
        }
    }
    if let HmmEmissionParams::Discrete { ref probs } = state.emission {
        for i in 0..probs.nrows() {
            for j in 0..probs.ncols() {
                acc.add(safe_ln(probs[(i, j)]));
            }
        }
    }
    kappa * acc.sum()
}

/// Initialize an HMM parameter state for a single restart.
fn initialize_state(
    seqs: &[PreparedSeq],
    config: &HmmConfig,
    rng: &mut SoRng,
    restart_idx: usize,
) -> SoResult<HmmState> {
    let k = config.n_states;
    let d_dim = config.emission.obs_dim();
    let n_tot: usize = seqs.iter().map(|s| s.t_len).sum();

    // Initial start distribution and slightly sticky transition matrix.
    let mut start_prob = vec![0.0_f64; k];
    let mut pi_sum = 0.0_f64;
    for slot in &mut start_prob {
        let v = if restart_idx == 0 && config.init_method != HmmInitMethod::Random {
            1.0
        } else {
            0.5 + rng.next_f64()
        };
        *slot = v;
        pi_sum += v;
    }
    for slot in &mut start_prob {
        *slot /= pi_sum;
    }

    let mut trans_mat = Mat::<f64>::zeros(k, k);
    for i in 0..k {
        let mut row_sum = 0.0_f64;
        for j in 0..k {
            let base = if i == j {
                0.7
            } else {
                0.3 / ((k.saturating_sub(1)).max(1) as f64)
            };
            let jitter = if restart_idx == 0 && config.init_method != HmmInitMethod::Random {
                1.0
            } else {
                0.6 + 0.8 * rng.next_f64()
            };
            let v = if k == 1 { 1.0 } else { base * jitter };
            trans_mat[(i, j)] = v;
            row_sum += v;
        }
        for j in 0..k {
            trans_mat[(i, j)] /= row_sum;
        }
    }

    // Pool all observations row-major for emission seeding.
    let mut pooled = Vec::with_capacity(n_tot * d_dim);
    for s in seqs {
        pooled.extend_from_slice(&s.data_rm);
    }

    // Assign each observation to an initial cluster in 0..k.
    let assignments: Vec<usize> = if k == 1 {
        vec![0usize; n_tot]
    } else {
        match config.init_method {
            HmmInitMethod::KMeans => kmeans_pp_assign(&pooled, n_tot, d_dim, k, rng)?,
            HmmInitMethod::Quantile => {
                let mut order: Vec<usize> = (0..n_tot).collect();
                order.sort_by(|&a, &b| {
                    pooled[a * d_dim]
                        .total_cmp(&pooled[b * d_dim])
                        .then_with(|| a.cmp(&b))
                });
                let mut lab = vec![0usize; n_tot];
                for (pos, &idx) in order.iter().enumerate() {
                    let mut st = (pos * k) / n_tot;
                    if restart_idx > 0 && rng.next_f64() < 0.15 {
                        st = rng.gen_range_usize(k)?;
                    }
                    lab[idx] = st.min(k - 1);
                }
                lab
            }
            HmmInitMethod::Random => {
                let mut lab = Vec::with_capacity(n_tot);
                for _ in 0..n_tot {
                    lab.push(rng.gen_range_usize(k)?);
                }
                lab
            }
        }
    };

    let emission = match config.emission {
        HmmEmission::Discrete { n_symbols } => {
            let mut probs = Mat::<f64>::zeros(k, n_symbols);
            let mut counts = vec![0.0_f64; k * n_symbols];
            let mut pos = 0usize;
            for s in seqs {
                for &sym in &s.symbols {
                    let st = assignments[pos];
                    counts[st * n_symbols + sym] += 1.0;
                    pos += 1;
                }
            }
            let smooth = 0.5_f64;
            for st in 0..k {
                let mut rsum = 0.0_f64;
                for m in 0..n_symbols {
                    let v = counts[st * n_symbols + m] + smooth + 0.1 * rng.next_f64();
                    probs[(st, m)] = v;
                    rsum += v;
                }
                for m in 0..n_symbols {
                    probs[(st, m)] /= rsum;
                }
            }
            HmmEmissionParams::Discrete { probs }
        }
        HmmEmission::GaussianDiag { dim } => {
            let (means, _global_mean, global_var) =
                compute_cluster_means_and_global(&pooled, n_tot, dim, k, &assignments);
            let mut variances = Mat::<f64>::zeros(k, dim);
            let mut counts = vec![0.0_f64; k];
            let mut sq = vec![0.0_f64; k * dim];
            for i in 0..n_tot {
                let st = assignments[i];
                counts[st] += 1.0;
                for d in 0..dim {
                    let diff = pooled[i * dim + d] - means[(st, d)];
                    sq[st * dim + d] += diff * diff;
                }
            }
            for st in 0..k {
                for d in 0..dim {
                    let v = if counts[st] > 1.0 {
                        sq[st * dim + d] / counts[st]
                    } else {
                        global_var[d]
                    };
                    variances[(st, d)] = v.max(config.cov_reg);
                }
            }
            HmmEmissionParams::GaussianDiag { means, variances }
        }
        HmmEmission::GaussianFull { dim } => {
            let (means, _global_mean, global_var) =
                compute_cluster_means_and_global(&pooled, n_tot, dim, k, &assignments);
            let mut counts = vec![0.0_f64; k];
            let mut scatters: Vec<Mat<f64>> = (0..k).map(|_| Mat::<f64>::zeros(dim, dim)).collect();
            for i in 0..n_tot {
                let st = assignments[i];
                counts[st] += 1.0;
                let row = &pooled[i * dim..(i + 1) * dim];
                for a in 0..dim {
                    let da = row[a] - means[(st, a)];
                    for b in a..dim {
                        let db = row[b] - means[(st, b)];
                        scatters[st][(a, b)] += da * db;
                    }
                }
            }
            let mut covariances = Vec::with_capacity(k);
            for st in 0..k {
                let mut cov = Mat::<f64>::zeros(dim, dim);
                if counts[st] > (dim as f64) {
                    let inv_c = 1.0 / counts[st];
                    for a in 0..dim {
                        for b in a..dim {
                            let val = scatters[st][(a, b)] * inv_c;
                            cov[(a, b)] = val;
                            cov[(b, a)] = val;
                        }
                    }
                    let eig = SymEigSolver::factor(cov.as_ref())?;
                    cov = eig.nearest_psd(config.cov_reg)?;
                    symmetrize(&mut cov)?;
                } else {
                    for d in 0..dim {
                        cov[(d, d)] = global_var[d].max(config.cov_reg);
                    }
                }
                covariances.push(cov);
            }
            HmmEmissionParams::GaussianFull { means, covariances }
        }
        HmmEmission::Poisson { dim } => {
            let (means, global_mean, _) =
                compute_cluster_means_and_global(&pooled, n_tot, dim, k, &assignments);
            let mut rates = Mat::<f64>::zeros(k, dim);
            for st in 0..k {
                for d in 0..dim {
                    let base = if means[(st, d)] > 0.0 {
                        means[(st, d)]
                    } else {
                        global_mean[d]
                    };
                    rates[(st, d)] = base.max(0.05).max(POISSON_RATE_FLOOR);
                }
            }
            HmmEmissionParams::Poisson { rates }
        }
    };

    Ok(HmmState {
        start_prob,
        trans_mat,
        emission,
    })
}

fn compute_cluster_means_and_global(
    pooled: &[f64],
    n_tot: usize,
    dim: usize,
    k: usize,
    assignments: &[usize],
) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let mut global_mean = vec![0.0_f64; dim];
    for i in 0..n_tot {
        for d in 0..dim {
            global_mean[d] += pooled[i * dim + d];
        }
    }
    let inv_n = 1.0 / (n_tot.max(1) as f64);
    for v in &mut global_mean {
        *v *= inv_n;
    }

    let mut global_var = vec![0.0_f64; dim];
    for i in 0..n_tot {
        for d in 0..dim {
            let diff = pooled[i * dim + d] - global_mean[d];
            global_var[d] += diff * diff;
        }
    }
    for v in &mut global_var {
        *v = (*v * inv_n).max(1e-3);
    }

    let mut means = Mat::<f64>::zeros(k, dim);
    let mut counts = vec![0.0_f64; k];
    for i in 0..n_tot {
        let st = assignments[i];
        counts[st] += 1.0;
        for d in 0..dim {
            means[(st, d)] += pooled[i * dim + d];
        }
    }
    for st in 0..k {
        if counts[st] > 0.0 {
            let inv_c = 1.0 / counts[st];
            for d in 0..dim {
                means[(st, d)] *= inv_c;
            }
        } else {
            for d in 0..dim {
                means[(st, d)] = global_mean[d];
            }
        }
    }
    (means, global_mean, global_var)
}

/// Deterministic k-means++ seeding + 10 Lloyd refinement passes.
fn kmeans_pp_assign(
    pooled: &[f64],
    n_tot: usize,
    dim: usize,
    k: usize,
    rng: &mut SoRng,
) -> SoResult<Vec<usize>> {
    let mut centers = vec![0.0_f64; k * dim];
    let first = rng.gen_range_usize(n_tot)?;
    centers[0..dim].copy_from_slice(&pooled[first * dim..(first + 1) * dim]);

    let mut min_dist_sq = vec![f64::INFINITY; n_tot];
    for c in 1..k {
        let prev_center = &centers[(c - 1) * dim..c * dim];
        let mut total_d = 0.0_f64;
        for i in 0..n_tot {
            let row = &pooled[i * dim..(i + 1) * dim];
            let mut d2 = 0.0_f64;
            for d in 0..dim {
                let diff = row[d] - prev_center[d];
                d2 += diff * diff;
            }
            if d2 < min_dist_sq[i] {
                min_dist_sq[i] = d2;
            }
            total_d += min_dist_sq[i];
        }
        let chosen = if total_d > 0.0 && total_d.is_finite() {
            let target = rng.next_f64() * total_d;
            let mut cum = 0.0_f64;
            let mut idx = n_tot - 1;
            for (i, &d2) in min_dist_sq.iter().enumerate() {
                cum += d2;
                if cum >= target {
                    idx = i;
                    break;
                }
            }
            idx
        } else {
            rng.gen_range_usize(n_tot)?
        };
        centers[c * dim..(c + 1) * dim].copy_from_slice(&pooled[chosen * dim..(chosen + 1) * dim]);
    }

    let mut labels = vec![0usize; n_tot];
    let mut sums = vec![0.0_f64; k * dim];
    let mut counts = vec![0usize; k];

    for _ in 0..10 {
        let mut changed = false;
        sums.fill(0.0);
        counts.fill(0);
        for i in 0..n_tot {
            let row = &pooled[i * dim..(i + 1) * dim];
            let mut best_c = 0usize;
            let mut best_d2 = f64::INFINITY;
            for c in 0..k {
                let ctr = &centers[c * dim..(c + 1) * dim];
                let mut d2 = 0.0_f64;
                for d in 0..dim {
                    let diff = row[d] - ctr[d];
                    d2 += diff * diff;
                }
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_c = c;
                }
            }
            if labels[i] != best_c {
                labels[i] = best_c;
                changed = true;
            }
            counts[best_c] += 1;
            for d in 0..dim {
                sums[best_c * dim + d] += row[d];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv_c = 1.0 / (counts[c] as f64);
                for d in 0..dim {
                    centers[c * dim + d] = sums[c * dim + d] * inv_c;
                }
            }
        }
        if !changed {
            break;
        }
    }

    Ok(labels)
}

/// Execute one full Baum–Welch EM restart on `seqs`.
fn run_em_restart(
    seqs: &[PreparedSeq],
    config: &HmmConfig,
    rng: &mut SoRng,
    restart_idx: usize,
) -> SoResult<RestartResult> {
    let k = config.n_states;
    let d_dim = config.emission.obs_dim();
    let kappa = config.dirichlet_prior;
    let mut state = initialize_state(seqs, config, rng, restart_idx)?;

    let mut history = Vec::with_capacity(config.max_iter + 1);
    let mut prev_map = f64::NEG_INFINITY;
    let mut last_ll = f64::NEG_INFINITY;
    let mut converged = false;
    let mut n_iter = 0usize;

    let mut gamma0_sum = vec![0.0_f64; k];
    let mut gamma_tot = vec![0.0_f64; k];
    let mut xi_tot = vec![0.0_f64; k * k];

    for iter in 0..config.max_iter {
        let trans_rm = mat_to_row_major(state.trans_mat.as_ref());
        gamma0_sum.fill(0.0);
        gamma_tot.fill(0.0);
        xi_tot.fill(0.0);

        let mut ll_sum = NeumaierSum::new();
        let mut seq_gammas: Vec<Vec<f64>> = Vec::with_capacity(seqs.len());

        for seq in seqs {
            let log_b = compute_log_emissions(seq, k, &state.emission)?;
            let fb = forward_backward(&log_b, seq.t_len, k, &state.start_prob, &trans_rm, true)?;
            ll_sum.add(fb.log_lik);
            for st in 0..k {
                gamma0_sum[st] += fb.gamma[st];
            }
            for t in 0..seq.t_len {
                let off = t * k;
                for st in 0..k {
                    gamma_tot[st] += fb.gamma[off + st];
                }
            }
            for idx in 0..(k * k) {
                xi_tot[idx] += fb.xi_sum[idx];
            }
            seq_gammas.push(fb.gamma);
        }

        let cur_ll = ll_sum.sum();
        let cur_map = cur_ll + map_prior_penalty(&state, kappa);
        history.push(cur_map);
        last_ll = cur_ll;

        if iter > 0 {
            let delta = cur_map - prev_map;
            if delta.abs() <= config.tol {
                converged = true;
                n_iter = iter;
                break;
            }
        }
        prev_map = cur_map;
        n_iter = iter + 1;

        // --- M-Step ---
        // 1. Start probabilities pi.
        let r_f = seqs.len() as f64;
        let pi_denom = r_f + (k as f64) * kappa;
        for st in 0..k {
            state.start_prob[st] = (gamma0_sum[st] + kappa) / pi_denom;
        }
        // Renormalize to guard rounding drift.
        let pi_norm: f64 = state.start_prob.iter().sum();
        if pi_norm > 0.0 {
            for p in &mut state.start_prob {
                *p /= pi_norm;
            }
        }

        // 2. Transition matrix A.
        for i in 0..k {
            let mut row_xi = 0.0_f64;
            for j in 0..k {
                row_xi += xi_tot[i * k + j];
            }
            let denom = row_xi + (k as f64) * kappa;
            if denom > MIN_STATE_WEIGHT {
                let mut rsum = 0.0_f64;
                for j in 0..k {
                    let v = (xi_tot[i * k + j] + kappa) / denom;
                    state.trans_mat[(i, j)] = v;
                    rsum += v;
                }
                if rsum > 0.0 {
                    for j in 0..k {
                        state.trans_mat[(i, j)] /= rsum;
                    }
                }
            }
        }

        // 3. Emission parameters.
        match &mut state.emission {
            HmmEmissionParams::Discrete { probs } => {
                let n_sym = probs.ncols();
                let mut num = vec![0.0_f64; k * n_sym];
                for (seq, g) in seqs.iter().zip(seq_gammas.iter()) {
                    for (t, &sym) in seq.symbols.iter().enumerate() {
                        let off = t * k;
                        for st in 0..k {
                            num[st * n_sym + sym] += g[off + st];
                        }
                    }
                }
                for st in 0..k {
                    let denom = gamma_tot[st] + (n_sym as f64) * kappa;
                    if denom > MIN_STATE_WEIGHT {
                        let mut rsum = 0.0_f64;
                        for m in 0..n_sym {
                            let v = (num[st * n_sym + m] + kappa) / denom;
                            probs[(st, m)] = v;
                            rsum += v;
                        }
                        if rsum > 0.0 {
                            for m in 0..n_sym {
                                probs[(st, m)] /= rsum;
                            }
                        }
                    }
                }
            }
            HmmEmissionParams::GaussianDiag { means, variances } => {
                let mut mean_num = vec![0.0_f64; k * d_dim];
                for (seq, g) in seqs.iter().zip(seq_gammas.iter()) {
                    for t in 0..seq.t_len {
                        let y = &seq.data_rm[t * d_dim..(t + 1) * d_dim];
                        let g_row = &g[t * k..(t + 1) * k];
                        for st in 0..k {
                            let w = g_row[st];
                            let dst = &mut mean_num[st * d_dim..(st + 1) * d_dim];
                            for d in 0..d_dim {
                                dst[d] += w * y[d];
                            }
                        }
                    }
                }
                for st in 0..k {
                    if gamma_tot[st] > MIN_STATE_WEIGHT {
                        let inv_g = 1.0 / gamma_tot[st];
                        for d in 0..d_dim {
                            means[(st, d)] = mean_num[st * d_dim + d] * inv_g;
                        }
                    }
                }
                let mut var_num = vec![0.0_f64; k * d_dim];
                for (seq, g) in seqs.iter().zip(seq_gammas.iter()) {
                    for t in 0..seq.t_len {
                        let y = &seq.data_rm[t * d_dim..(t + 1) * d_dim];
                        let g_row = &g[t * k..(t + 1) * k];
                        for st in 0..k {
                            let w = g_row[st];
                            let dst = &mut var_num[st * d_dim..(st + 1) * d_dim];
                            for d in 0..d_dim {
                                let diff = y[d] - means[(st, d)];
                                dst[d] += w * diff * diff;
                            }
                        }
                    }
                }
                for st in 0..k {
                    if gamma_tot[st] > MIN_STATE_WEIGHT {
                        let inv_g = 1.0 / gamma_tot[st];
                        for d in 0..d_dim {
                            variances[(st, d)] =
                                (var_num[st * d_dim + d] * inv_g).max(config.cov_reg);
                        }
                    }
                }
            }
            HmmEmissionParams::GaussianFull { means, covariances } => {
                let mut mean_num = vec![0.0_f64; k * d_dim];
                for (seq, g) in seqs.iter().zip(seq_gammas.iter()) {
                    for t in 0..seq.t_len {
                        let y = &seq.data_rm[t * d_dim..(t + 1) * d_dim];
                        let g_row = &g[t * k..(t + 1) * k];
                        for st in 0..k {
                            let w = g_row[st];
                            let dst = &mut mean_num[st * d_dim..(st + 1) * d_dim];
                            for d in 0..d_dim {
                                dst[d] += w * y[d];
                            }
                        }
                    }
                }
                for st in 0..k {
                    if gamma_tot[st] > MIN_STATE_WEIGHT {
                        let inv_g = 1.0 / gamma_tot[st];
                        for d in 0..d_dim {
                            means[(st, d)] = mean_num[st * d_dim + d] * inv_g;
                        }
                    }
                }
                let mut scatters: Vec<Vec<f64>> =
                    (0..k).map(|_| vec![0.0_f64; d_dim * d_dim]).collect();
                let mut diff_buf = vec![0.0_f64; d_dim];
                for (seq, g) in seqs.iter().zip(seq_gammas.iter()) {
                    for t in 0..seq.t_len {
                        let y = &seq.data_rm[t * d_dim..(t + 1) * d_dim];
                        let g_row = &g[t * k..(t + 1) * k];
                        for st in 0..k {
                            let w = g_row[st];
                            if w == 0.0 {
                                continue;
                            }
                            for d in 0..d_dim {
                                diff_buf[d] = y[d] - means[(st, d)];
                            }
                            let sc = &mut scatters[st];
                            for a in 0..d_dim {
                                let wda = w * diff_buf[a];
                                let row_off = a * d_dim;
                                for b in a..d_dim {
                                    sc[row_off + b] += wda * diff_buf[b];
                                }
                            }
                        }
                    }
                }
                for (st, cov_slot) in covariances.iter_mut().enumerate() {
                    if gamma_tot[st] > MIN_STATE_WEIGHT {
                        let inv_g = 1.0 / gamma_tot[st];
                        let mut s_k = Mat::<f64>::zeros(d_dim, d_dim);
                        let sc = &scatters[st];
                        for a in 0..d_dim {
                            for b in a..d_dim {
                                let val = sc[a * d_dim + b] * inv_g;
                                s_k[(a, b)] = val;
                                s_k[(b, a)] = val;
                            }
                        }
                        // Exact von Neumann spectral projection onto {Sigma >= cov_reg * I_D}.
                        let eig = SymEigSolver::factor(s_k.as_ref())?;
                        let mut projected = eig.nearest_psd(config.cov_reg)?;
                        symmetrize(&mut projected)?;
                        *cov_slot = projected;
                    }
                }
            }
            HmmEmissionParams::Poisson { rates } => {
                let mut num = vec![0.0_f64; k * d_dim];
                for (seq, g) in seqs.iter().zip(seq_gammas.iter()) {
                    for t in 0..seq.t_len {
                        let y = &seq.data_rm[t * d_dim..(t + 1) * d_dim];
                        let g_row = &g[t * k..(t + 1) * k];
                        for st in 0..k {
                            let w = g_row[st];
                            let dst = &mut num[st * d_dim..(st + 1) * d_dim];
                            for d in 0..d_dim {
                                dst[d] += w * y[d];
                            }
                        }
                    }
                }
                for st in 0..k {
                    if gamma_tot[st] > MIN_STATE_WEIGHT {
                        let inv_g = 1.0 / gamma_tot[st];
                        for d in 0..d_dim {
                            rates[(st, d)] = (num[st * d_dim + d] * inv_g).max(POISSON_RATE_FLOOR);
                        }
                    }
                }
            }
        }
    }

    // Final exact evaluation after the last M-step if max_iter was reached without early break.
    if !converged {
        let trans_rm = mat_to_row_major(state.trans_mat.as_ref());
        let mut ll_sum = NeumaierSum::new();
        for seq in seqs {
            let log_b = compute_log_emissions(seq, k, &state.emission)?;
            let ll = forward_log_likelihood(&log_b, seq.t_len, k, &state.start_prob, &trans_rm)?;
            ll_sum.add(ll);
        }
        last_ll = ll_sum.sum();
        let final_map = last_ll + map_prior_penalty(&state, kappa);
        history.push(final_map);
        if (final_map - prev_map).abs() <= config.tol {
            converged = true;
        }
        prev_map = final_map;
    }

    let final_map = if converged {
        *history.last().unwrap_or(&prev_map)
    } else {
        prev_map
    };

    Ok(RestartResult {
        state,
        log_lik: last_ll,
        map_obj: final_map,
        n_iter,
        converged,
        history,
    })
}

impl HmmModel {
    /// Fit a Hidden Markov Model to a single observation sequence `x` (`T x D`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid configuration, dimension mismatch, non-finite inputs,
    /// invalid discrete/Poisson values, or numerical instability.
    pub fn fit(x: MatRef<'_, f64>, config: &HmmConfig) -> SoResult<HmmFit> {
        Self::fit_sequences(&[x], config)
    }

    /// Fit a Hidden Markov Model jointly across `seqs` independent variable-length sequences.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `seqs` is empty or any sequence fails validation or EM fitting.
    pub fn fit_sequences(seqs: &[MatRef<'_, f64>], config: &HmmConfig) -> SoResult<HmmFit> {
        config.validate()?;
        if seqs.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: "HmmModel::fit_sequences".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        let prepared: Vec<PreparedSeq> = seqs
            .iter()
            .map(|&s| prepare_sequence(s, config.emission))
            .collect::<SoResult<Vec<_>>>()?;

        let n_obs: usize = prepared.iter().map(|s| s.t_len).sum();
        let streams = SoRng::seed(config.seed).split_streams(config.n_init);

        let restart_results: Vec<SoResult<RestartResult>> = if config.n_init == 1 {
            let mut rng = streams[0].clone();
            vec![run_em_restart(&prepared, config, &mut rng, 0)]
        } else {
            streams
                .into_par_iter()
                .enumerate()
                .map(|(idx, mut rng)| run_em_restart(&prepared, config, &mut rng, idx))
                .collect()
        };

        let mut best: Option<RestartResult> = None;
        let mut last_err: Option<SoError> = None;
        for res in restart_results {
            match res {
                Ok(cand) => {
                    let take = match &best {
                        None => true,
                        Some(cur) => cand.map_obj > cur.map_obj,
                    };
                    if take {
                        best = Some(cand);
                    }
                }
                Err(e) => last_err = Some(e),
            }
        }

        let winner = match best {
            Some(w) => w,
            None => {
                return Err(last_err.unwrap_or_else(|| {
                    SoError::NumericalInstability("all HMM EM restarts failed".to_owned())
                }));
            }
        };

        let k = config.n_states;
        let n_free_params = (k - 1) + k * (k - 1) + config.emission.free_params(k);
        let (aic, _aicc, bic) = info_criteria(winner.log_lik, n_free_params, n_obs);

        Ok(HmmFit {
            n_states: k,
            emission: config.emission,
            start_prob: winner.state.start_prob,
            trans_mat: winner.state.trans_mat,
            emission_params: winner.state.emission,
            log_likelihood: winner.log_lik,
            map_objective: winner.map_obj,
            n_free_params,
            n_obs,
            n_sequences: prepared.len(),
            aic,
            bic,
            n_iter: winner.n_iter,
            converged: winner.converged,
            log_likelihood_history: winner.history,
        })
    }

    /// Fit a Hidden Markov Model on a concatenated matrix `x` (`sum(lengths) x D`) partitioned
    /// into independent sequences of lengths `lengths` (`hmmlearn` calling convention).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `lengths` is empty, contains a zero length, or does not sum to `x.nrows()`.
    pub fn fit_concatenated(
        x: MatRef<'_, f64>,
        lengths: &[usize],
        config: &HmmConfig,
    ) -> SoResult<HmmFit> {
        if lengths.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: "HmmModel::fit_concatenated lengths".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        let mut total = 0usize;
        for (idx, &len) in lengths.iter().enumerate() {
            if len == 0 {
                return Err(SoError::InvalidInput(format!(
                    "HmmModel::fit_concatenated length at index {idx} must be >= 1"
                )));
            }
            total = total.checked_add(len).ok_or_else(|| {
                SoError::InvalidInput("sum of sequence lengths overflowed usize".to_owned())
            })?;
        }
        if total != x.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "HmmModel::fit_concatenated sum(lengths)".to_owned(),
                expected: x.nrows(),
                actual: total,
            });
        }
        let d = x.ncols();
        let mut owned_seqs = Vec::with_capacity(lengths.len());
        let mut start = 0usize;
        for &len in lengths {
            let sub = Mat::from_fn(len, d, |r, c| x[(start + r, c)]);
            owned_seqs.push(sub);
            start += len;
        }
        let refs: Vec<MatRef<'_, f64>> = owned_seqs.iter().map(Mat::as_ref).collect();
        Self::fit_sequences(&refs, config)
    }
}

impl HmmFit {
    /// Compute the exact marginal log-likelihood $\ell(Y)$ of a single sequence `seq`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `seq` fails validation or has zero likelihood under the fitted model.
    pub fn score(&self, seq: MatRef<'_, f64>) -> SoResult<f64> {
        let prep = prepare_sequence(seq, self.emission)?;
        let log_b = compute_log_emissions(&prep, self.n_states, &self.emission_params)?;
        let trans_rm = mat_to_row_major(self.trans_mat.as_ref());
        forward_log_likelihood(
            &log_b,
            prep.t_len,
            self.n_states,
            &self.start_prob,
            &trans_rm,
        )
    }

    /// Compute the exact total log-likelihood $\sum_{r=1}^R \ell(Y^{(r)})$ across `seqs`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `seqs` is empty or any sequence fails scoring.
    pub fn score_sequences(&self, seqs: &[MatRef<'_, f64>]) -> SoResult<f64> {
        if seqs.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: "HmmFit::score_sequences".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        let mut sum = NeumaierSum::new();
        for &s in seqs {
            sum.add(self.score(s)?);
        }
        Ok(sum.sum())
    }

    /// Compute smoothed state posterior probabilities $\gamma_t(k) = \mathbb{P}(s_t = k \mid Y)$
    /// as a `T x K` matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `seq` fails validation or forward–backward fails.
    pub fn predict_proba(&self, seq: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let prep = prepare_sequence(seq, self.emission)?;
        let log_b = compute_log_emissions(&prep, self.n_states, &self.emission_params)?;
        let trans_rm = mat_to_row_major(self.trans_mat.as_ref());
        let fb = forward_backward(
            &log_b,
            prep.t_len,
            self.n_states,
            &self.start_prob,
            &trans_rm,
            false,
        )?;
        mat_from_row_major(&fb.gamma, prep.t_len, self.n_states)
    }

    /// Decode the globally most likely hidden state sequence $s^*_{0:T-1}$ via exact
    /// log-space Viterbi dynamic programming (lowest-index tie breaking).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `seq` fails validation or no path has finite log-probability.
    pub fn predict(&self, seq: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        let prep = prepare_sequence(seq, self.emission)?;
        let log_b = compute_log_emissions(&prep, self.n_states, &self.emission_params)?;
        let k = self.n_states;
        let t_len = prep.t_len;

        let log_pi: Vec<f64> = self.start_prob.iter().map(|&p| safe_ln(p)).collect();
        let trans_rm = mat_to_row_major(self.trans_mat.as_ref());
        let log_a: Vec<f64> = trans_rm.iter().map(|&a| safe_ln(a)).collect();

        let mut delta = vec![0.0_f64; k];
        let mut next_delta = vec![0.0_f64; k];
        let mut psi = vec![0usize; t_len * k];

        for st in 0..k {
            delta[st] = log_pi[st] + log_b[st];
        }

        for t in 1..t_len {
            let off = t * k;
            for j in 0..k {
                let mut best_val = f64::NEG_INFINITY;
                let mut best_i = 0usize;
                for i in 0..k {
                    let cand = delta[i] + log_a[i * k + j];
                    if cand > best_val {
                        best_val = cand;
                        best_i = i;
                    }
                }
                next_delta[j] = best_val + log_b[off + j];
                psi[off + j] = best_i;
            }
            delta.copy_from_slice(&next_delta);
        }

        let mut best_last = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (st, &val) in delta.iter().enumerate() {
            if val > best_score {
                best_score = val;
                best_last = st;
            }
        }
        if !best_score.is_finite() {
            return Err(SoError::NumericalInstability(
                "Viterbi decoding found no state path with finite probability".to_owned(),
            ));
        }

        let mut path = vec![0usize; t_len];
        path[t_len - 1] = best_last;
        for t in (1..t_len).rev() {
            path[t - 1] = psi[t * k + path[t]];
        }
        Ok(path)
    }

    /// Deterministically simulate a synthetic sequence `(observations, states)` of length `n_steps`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `n_steps == 0` or covariance factorization fails.
    pub fn sample(&self, n_steps: usize, seed: u64) -> SoResult<(Mat<f64>, Vec<usize>)> {
        if n_steps == 0 {
            return Err(SoError::InvalidInput(
                "HmmFit::sample requires n_steps >= 1".to_owned(),
            ));
        }
        let k = self.n_states;
        let d = self.emission.obs_dim();
        let mut rng = SoRng::seed(seed);

        // Pre-factor full covariance Cholesky factors if needed.
        let full_chol: Option<Vec<Mat<f64>>> = match &self.emission_params {
            HmmEmissionParams::GaussianFull { covariances, .. } => {
                let mut factors = Vec::with_capacity(k);
                for cov in covariances {
                    let chol = CholeskySolver::factor(cov.as_ref())?;
                    factors.push(chol.lower_factor().to_owned_mat());
                }
                Some(factors)
            }
            _ => None,
        };

        let mut states = Vec::with_capacity(n_steps);
        let mut obs = Mat::<f64>::zeros(n_steps, d);

        let mut cur_state = sample_categorical(&self.start_prob, &mut rng);
        for t in 0..n_steps {
            if t > 0 {
                let mut row_p = vec![0.0_f64; k];
                for j in 0..k {
                    row_p[j] = self.trans_mat[(cur_state, j)];
                }
                cur_state = sample_categorical(&row_p, &mut rng);
            }
            states.push(cur_state);

            match &self.emission_params {
                HmmEmissionParams::Discrete { probs } => {
                    let m = probs.ncols();
                    let mut p_row = vec![0.0_f64; m];
                    for s in 0..m {
                        p_row[s] = probs[(cur_state, s)];
                    }
                    obs[(t, 0)] = sample_categorical(&p_row, &mut rng) as f64;
                }
                HmmEmissionParams::GaussianDiag { means, variances } => {
                    for j in 0..d {
                        obs[(t, j)] = means[(cur_state, j)]
                            + variances[(cur_state, j)].sqrt() * rng.standard_normal();
                    }
                }
                HmmEmissionParams::GaussianFull { means, .. } => {
                    if let Some(ref factors) = full_chol {
                        let l_mat = &factors[cur_state];
                        let z: Vec<f64> = (0..d).map(|_| rng.standard_normal()).collect();
                        for r in 0..d {
                            let mut val = means[(cur_state, r)];
                            for c in 0..=r {
                                val += l_mat[(r, c)] * z[c];
                            }
                            obs[(t, r)] = val;
                        }
                    }
                }
                HmmEmissionParams::Poisson { rates } => {
                    for j in 0..d {
                        obs[(t, j)] = sample_poisson(rates[(cur_state, j)], &mut rng) as f64;
                    }
                }
            }
        }

        Ok((obs, states))
    }
}

fn sample_categorical(probs: &[f64], rng: &mut SoRng) -> usize {
    let u = rng.next_f64();
    let mut cum = 0.0_f64;
    for (idx, &p) in probs.iter().enumerate() {
        cum += p;
        if u < cum {
            return idx;
        }
    }
    probs.len().saturating_sub(1)
}

/// Exact Poisson sampler using Knuth's method for small rates and PTRS (Hörmann 1993) for large rates.
fn sample_poisson(lambda: f64, rng: &mut SoRng) -> u64 {
    if !lambda.is_finite() || lambda <= 0.0 {
        return 0;
    }
    if lambda < 30.0 {
        let limit = (-lambda).exp();
        let mut prod = 1.0_f64;
        let mut k = 0u64;
        loop {
            k += 1;
            prod *= rng.next_f64_open01();
            if prod <= limit {
                return k - 1;
            }
        }
    }
    // PTRS rejection algorithm (Hörmann 1993) for lambda >= 30.
    let slam = lambda.sqrt();
    let log_lam = lambda.ln();
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = rng.next_f64() - 0.5;
        let v = rng.next_f64_open01();
        let us = 0.5 - u.abs();
        let kf = ((2.0 * a / us + b) * u + lambda + 0.43).floor();
        if kf < 0.0 {
            continue;
        }
        let k = kf as u64;
        if us >= 0.07 && v <= vr {
            return k;
        }
        if kf < 10.0 && u.abs() > 0.458 {
            continue;
        }
        let lhs = (v * inv_alpha / (a / (us * us) + b)).ln();
        let rhs = -lambda + kf * log_lam - lgamma(kf + 1.0);
        if lhs <= rhs {
            return k;
        }
    }
}
