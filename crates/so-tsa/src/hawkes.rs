//! Univariate and $D$-variate exponential / sum-of-exponentials Hawkes self-exciting
//! point processes ([`HawkesProcess`]) with exact $O(N D^2 M)$ recursive log-likelihood
//! and analytic gradient, cancellation-free small-$\beta$ Taylor accumulation, spectral
//! branching ratio diagnostics, Ogata (1988) time-rescaling Kolmogorov–Smirnov
//! goodness-of-fit testing, and $O(N_{\mathrm{sim}} D M)$ Markov-state Ogata thinning.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{Alternative, HypothesisTest, SoError, SoResult, SoRng, validate_positive};
use so_linalg::{Mat, mat_mul};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_lbfgs_b,
};
use so_special::{NeumaierSum, lgamma};

use crate::utils::{
    info_criteria, median_slice, real_matrix_eigenvalues, serde_mat, serde_vec_mat,
};

/// Lower bound for baseline intensities $\mu_i > 0$.
const MU_LOWER: f64 = 1e-10;
/// Lower bound for the smallest estimated exponential decay rate $\beta_1 > 0$.
const BETA1_LOWER: f64 = 1e-6;
/// Minimum positive gap $\delta_r = \beta_r - \beta_{r-1}$ preventing label switching when $M > 1$.
const BETA_GAP_LOWER: f64 = 1e-5;

/// Specification of exponential decay rates $\{\beta_m\}_{m=1}^M$ in [`HawkesProcess`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HawkesDecaySpec {
    /// Jointly estimate $M \ge 1$ strictly ordered decay rates $0 < \beta_1 < \dots < \beta_M$.
    Estimated {
        /// Number of exponential kernel components $M \ge 1$ (default `1`).
        n_exp: usize,
    },
    /// Hold decay rates fixed at caller-supplied strictly positive finite values.
    Fixed(Vec<f64>),
}

impl Default for HawkesDecaySpec {
    fn default() -> Self {
        Self::Estimated { n_exp: 1 }
    }
}

impl HawkesDecaySpec {
    /// Number of exponential kernel components $M$.
    #[must_use]
    pub fn n_exp(&self) -> usize {
        match self {
            Self::Estimated { n_exp } => *n_exp,
            Self::Fixed(betas) => betas.len(),
        }
    }

    fn validate(&self) -> SoResult<()> {
        match self {
            Self::Estimated { n_exp } => {
                if *n_exp == 0 {
                    return Err(SoError::InvalidInput(
                        "HawkesDecaySpec::Estimated requires n_exp >= 1".to_owned(),
                    ));
                }
            }
            Self::Fixed(betas) => {
                if betas.is_empty() {
                    return Err(SoError::InvalidInput(
                        "HawkesDecaySpec::Fixed requires at least one decay rate".to_owned(),
                    ));
                }
                for (m, &b) in betas.iter().enumerate() {
                    if !b.is_finite() {
                        return Err(SoError::NonFiniteInput {
                            name: "HawkesDecaySpec::Fixed".to_owned(),
                            index: m,
                        });
                    }
                    if b <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "HawkesDecaySpec::Fixed[{m}] must be strictly positive, got {b}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Configuration for [`HawkesProcess::fit`] and [`HawkesProcess::fit_univariate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HawkesConfig {
    /// Decay kernel specification (default `Estimated { n_exp: 1 }`).
    pub decay: HawkesDecaySpec,
    /// Maximum L-BFGS-B iterations per restart (default `500`).
    pub max_iter: usize,
    /// Projected-gradient KKT convergence tolerance (default `1e-8`).
    pub tol: f64,
    /// Number of multi-start initializations (default `3`).
    pub n_restarts: usize,
    /// Deterministic master seed for multi-start jittering (default `42`).
    pub seed: u64,
}

impl Default for HawkesConfig {
    fn default() -> Self {
        Self {
            decay: HawkesDecaySpec::default(),
            max_iter: 500,
            tol: 1e-8,
            n_restarts: 3,
            seed: 42,
        }
    }
}

impl HawkesConfig {
    /// Set the exponential decay specification.
    #[must_use]
    pub fn with_decay(mut self, decay: HawkesDecaySpec) -> Self {
        self.decay = decay;
        self
    }

    /// Set the maximum number of L-BFGS-B iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the projected-gradient convergence tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set the number of parallel multi-start restarts.
    #[must_use]
    pub const fn with_n_restarts(mut self, n_restarts: usize) -> Self {
        self.n_restarts = n_restarts;
        self
    }

    /// Set the deterministic seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validate all configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid decay spec, non-positive tolerance, or zero budgets.
    pub fn validate(&self) -> SoResult<()> {
        self.decay.validate()?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "HawkesConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("HawkesConfig::tol", self.tol)?;
        if self.n_restarts == 0 {
            return Err(SoError::InvalidInput(
                "HawkesConfig::n_restarts must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Result of Ogata (1988) time-rescaling Kolmogorov–Smirnov goodness-of-fit diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HawkesGoodnessOfFit {
    /// Pooled two-sided KS test across all $N$ rescaled inter-arrival transforms $u = 1 - e^{-\tau}$.
    pub pooled: HypothesisTest,
    /// Per-dimension two-sided KS tests for $i = 0 \dots D-1$.
    pub per_dim: Vec<HypothesisTest>,
    /// Per-dimension compensator inter-arrival increments $\tau_{i, r} \sim \mathrm{Exp}(1)$ under correct specification.
    pub rescaled_interarrivals: Vec<Vec<f64>>,
}

/// Synthetic event stream produced by Ogata thinning simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HawkesSimulation {
    /// Strictly increasing simulated event timestamps in `(0, t_end]`.
    pub times: Vec<f64>,
    /// Event dimension indices in `0..n_dims`.
    pub dims: Vec<usize>,
    /// Horizon $T$ over which the process was simulated.
    pub t_end: f64,
    /// `true` if simulation stopped early upon reaching `max_events`.
    pub truncated: bool,
}

/// Analytic log-likelihood and gradient bundle `(ll, grad_mu, grad_alpha, grad_beta)`.
pub type HawkesLogLikGrad = (f64, Vec<f64>, Vec<Mat<f64>>, Vec<f64>);

/// Fitted univariate or $D$-variate exponential Hawkes process returned by [`HawkesProcess::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HawkesFit {
    /// Number of event dimensions $D$.
    pub n_dims: usize,
    /// Number of exponential kernel components $M$.
    pub n_exp: usize,
    /// Total observed event count $N$.
    pub n_events: usize,
    /// Observation horizon $T \ge t_N$.
    pub t_end: f64,
    /// Estimated baseline intensities $\hat{\mu} \in \mathbb{R}_{>0}^D$.
    pub baseline: Vec<f64>,
    /// Estimated excitation matrices $\hat{\alpha}^{(m)} \in \mathbb{R}_{\ge 0}^{D \times D}$ for $m = 0 \dots M-1$.
    #[serde(with = "serde_vec_mat")]
    pub alpha: Vec<Mat<f64>>,
    /// Decay rates $\hat{\beta} \in \mathbb{R}_{>0}^M$.
    pub beta: Vec<f64>,
    /// Branching matrix $G \in \mathbb{R}_{\ge 0}^{D \times D}$ with $G_{ij} = \sum_{m=1}^M \hat{\alpha}_{ij, m} / \hat{\beta}_m$.
    #[serde(with = "serde_mat")]
    pub branching_matrix: Mat<f64>,
    /// Spectral radius $\rho(G) = \max_{\lambda \in \operatorname{spec}(G)} |\lambda|$.
    pub branching_ratio: f64,
    /// Subcritical stationarity flag (`branching_ratio < 1.0`).
    pub is_stable: bool,
    /// Maximized point-process log-likelihood $\ell(\hat{\mu}, \hat{\alpha}, \hat{\beta})$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion $-2\ell + 2 p_{\mathrm{free}}$.
    pub aic: f64,
    /// Bayesian Information Criterion $-2\ell + p_{\mathrm{free}} \ln N$.
    pub bic: f64,
    /// Number of estimated free parameters $p_{\mathrm{free}}$.
    pub n_free_params: usize,
    /// Whether L-BFGS-B reached projected-gradient KKT convergence.
    pub converged: bool,
    /// Number of L-BFGS-B iterations completed on the winning restart.
    pub iterations: usize,
    /// Terminal projected-gradient infinity norm.
    pub grad_norm: f64,
}

/// Univariate and multivariate exponential / sum-of-exponentials Hawkes process estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct HawkesProcess;

/// Cancellation-free $\phi_1(x) = (1 - e^{-x}) / x = -\operatorname{expm1}(-x) / x$ for $x \ge 0$.
#[inline]
fn phi1(x: f64) -> f64 {
    if x < 1e-4 {
        let x2 = x * x;
        let x3 = x2 * x;
        let x4 = x2 * x2;
        1.0 - 0.5 * x + x2 / 6.0 - x3 / 24.0 + x4 / 120.0
    } else {
        -(-x).exp_m1() / x
    }
}

/// Cancellation-free $\psi(x) = \bigl(-\operatorname{expm1}(-x) - x e^{-x}\bigr) / x^2$ for $x \ge 0$,
/// satisfying $-\frac{\partial}{\partial \beta}\bigl(\frac{1 - e^{-\beta\Delta}}{\beta}\bigr) = \Delta^2 \psi(\beta\Delta)$.
#[inline]
fn psi_beta(x: f64) -> f64 {
    if x < 1e-3 {
        let x2 = x * x;
        let x3 = x2 * x;
        let x4 = x2 * x2;
        let x5 = x4 * x;
        0.5 - x / 3.0 + x2 / 8.0 - x3 / 30.0 + x4 / 144.0 - x5 / 840.0
    } else {
        let emx = (-x).exp();
        (-(-x).exp_m1() - x * emx) / (x * x)
    }
}

fn validate_events(
    times: &[f64],
    dims: &[usize],
    n_dims: usize,
    t_end: Option<f64>,
) -> SoResult<f64> {
    if n_dims == 0 {
        return Err(SoError::InvalidInput(
            "HawkesProcess requires n_dims >= 1".to_owned(),
        ));
    }
    if times.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "HawkesProcess event times".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if dims.len() != times.len() {
        return Err(SoError::DimensionMismatch {
            context: "HawkesProcess dims".to_owned(),
            expected: times.len(),
            actual: dims.len(),
        });
    }
    for (k, (&tk, &dk)) in times.iter().zip(dims.iter()).enumerate() {
        if !tk.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "times".to_owned(),
                index: k,
            });
        }
        if tk < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "event timestamp times[{k}] must be non-negative, got {tk}"
            )));
        }
        if k > 0 && tk <= times[k - 1] {
            return Err(SoError::InvalidInput(format!(
                "event timestamps must be strictly increasing, found times[{}]={} <= times[{}]={}",
                k,
                tk,
                k - 1,
                times[k - 1]
            )));
        }
        if dk >= n_dims {
            return Err(SoError::InvalidInput(format!(
                "event dimension dims[{k}]={dk} out of bounds for n_dims={n_dims}"
            )));
        }
    }
    let last_t = times[times.len() - 1];
    let horizon = match t_end {
        Some(t) => {
            if !t.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "t_end".to_owned(),
                    index: 0,
                });
            }
            if t <= 0.0 || t < last_t {
                return Err(SoError::InvalidInput(format!(
                    "t_end={t} must be strictly positive and >= last event time {last_t}"
                )));
            }
            t
        }
        None => {
            if last_t <= 0.0 {
                return Err(SoError::InvalidInput(
                    "t_end must be provided when the last event time is 0.0".to_owned(),
                ));
            }
            last_t
        }
    };
    Ok(horizon)
}

/// Borrowed event stream metadata passed to the recursive log-likelihood evaluator.
struct HawkesEvalInput<'a> {
    times: &'a [f64],
    dims: &'a [usize],
    n_dims: usize,
    n_exp: usize,
    t_end: f64,
}

/// Internal flat `(ll, grad_mu, grad_alpha_flat, grad_beta)` evaluation bundle.
type FlatHawkesLlGrad = (f64, Vec<f64>, Vec<f64>, Vec<f64>);

/// Core $O(N D^2 M)$ exact recursive log-likelihood and analytic gradient evaluation.
///
/// Uses cancellation-free direct accumulation via $\phi_1(x)$ and $\psi(x)$ so derivatives
/// remain accurate to full precision even at $\beta_m = 10^{-6}$ and small $T$.
fn eval_ll_and_grad_flat(
    data: &HawkesEvalInput<'_>,
    mu: &[f64],
    alpha_flat: &[f64],
    beta: &[f64],
    compute_grad: bool,
) -> SoResult<FlatHawkesLlGrad> {
    let times = data.times;
    let dims = data.dims;
    let n_dims = data.n_dims;
    let n_exp = data.n_exp;
    let t_end = data.t_end;
    let n = times.len();
    let dm = n_dims * n_exp;
    let d2 = n_dims * n_dims;

    let mut r_state = vec![0.0_f64; dm];
    let mut d_state = if compute_grad {
        vec![0.0_f64; dm]
    } else {
        Vec::new()
    };

    let mut int_mass = vec![NeumaierSum::new(); dm];
    let mut neg_di_dbeta = if compute_grad {
        vec![NeumaierSum::new(); dm]
    } else {
        Vec::new()
    };

    let mut grad_mu = if compute_grad {
        vec![-t_end; n_dims]
    } else {
        Vec::new()
    };
    let mut grad_alpha = if compute_grad {
        vec![0.0_f64; n_exp * d2]
    } else {
        Vec::new()
    };
    let mut grad_beta = if compute_grad {
        vec![0.0_f64; n_exp]
    } else {
        Vec::new()
    };

    let mut log_lam_sum = NeumaierSum::new();
    let mut decays = vec![0.0_f64; n_exp];

    for k in 0..n {
        let tk = times[k];
        let dk = dims[k];

        if k > 0 {
            let dt = tk - times[k - 1];
            let prev_d = dims[k - 1];
            for m in 0..n_exp {
                decays[m] = (-beta[m] * dt).exp();
            }
            for j in 0..n_dims {
                let jump = if j == prev_d { 1.0 } else { 0.0 };
                let base = j * n_exp;
                for m in 0..n_exp {
                    let em = decays[m];
                    let r_new = em * (r_state[base + m] + jump);
                    if compute_grad {
                        d_state[base + m] = em * d_state[base + m] - dt * r_new;
                    }
                    r_state[base + m] = r_new;
                }
            }
        }

        // Direct cancellation-free integral accumulation over Delta_k = T - t_k.
        let delta_end = t_end - tk;
        if delta_end > 0.0 {
            let base = dk * n_exp;
            for m in 0..n_exp {
                let x = beta[m] * delta_end;
                int_mass[base + m].add(delta_end * phi1(x));
                if compute_grad {
                    neg_di_dbeta[base + m].add(delta_end * delta_end * psi_beta(x));
                }
            }
        }

        // Evaluate conditional intensity lambda_{d_k}(t_k^-).
        let mut lam = mu[dk];
        for m in 0..n_exp {
            let a_row_off = m * d2 + dk * n_dims;
            for j in 0..n_dims {
                lam += alpha_flat[a_row_off + j] * r_state[j * n_exp + m];
            }
        }
        if !lam.is_finite() || lam <= 0.0 {
            return Err(SoError::NumericalInstability(format!(
                "Hawkes intensity became non-positive ({lam}) at event index {k}"
            )));
        }
        log_lam_sum.add(lam.ln());

        if compute_grad {
            let inv_lam = 1.0 / lam;
            grad_mu[dk] += inv_lam;
            for (m, gb_slot) in grad_beta.iter_mut().enumerate().take(n_exp) {
                let a_row_off = m * d2 + dk * n_dims;
                let mut beta_num = 0.0_f64;
                for j in 0..n_dims {
                    let jm = j * n_exp + m;
                    grad_alpha[a_row_off + j] += inv_lam * r_state[jm];
                    beta_num += alpha_flat[a_row_off + j] * d_state[jm];
                }
                *gb_slot += inv_lam * beta_num;
            }
        }
    }

    // Subtract compensator integral sum_i mu_i T + sum_{i,j,m} alpha_{ij,m} I_{j,m}(T).
    let mut comp_sum = NeumaierSum::new();
    for &mu_i in mu {
        comp_sum.add(mu_i * t_end);
    }

    let i_vals: Vec<f64> = int_mass.iter().map(NeumaierSum::sum).collect();
    for m in 0..n_exp {
        let m_off = m * d2;
        for j in 0..n_dims {
            let i_jm = i_vals[j * n_exp + m];
            let mut alpha_col_sum = 0.0_f64;
            for i in 0..n_dims {
                let a_ijm = alpha_flat[m_off + i * n_dims + j];
                alpha_col_sum += a_ijm;
                if compute_grad {
                    grad_alpha[m_off + i * n_dims + j] -= i_jm;
                }
            }
            comp_sum.add(alpha_col_sum * i_jm);
            if compute_grad {
                grad_beta[m] += alpha_col_sum * neg_di_dbeta[j * n_exp + m].sum();
            }
        }
    }

    let ll = log_lam_sum.sum() - comp_sum.sum();
    if !ll.is_finite() {
        return Err(SoError::NumericalInstability(
            "Hawkes log-likelihood became non-finite".to_owned(),
        ));
    }

    Ok((ll, grad_mu, grad_alpha, grad_beta))
}

/// Negative log-likelihood objective over packed box-constrained parameters for `minimize_lbfgs_b`.
struct HawkesNegLogLik<'a> {
    times: &'a [f64],
    dims: &'a [usize],
    n_dims: usize,
    n_exp: usize,
    t_end: f64,
    fixed_beta: Option<Vec<f64>>,
}

impl HawkesNegLogLik<'_> {
    fn unpack(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let d = self.n_dims;
        let m = self.n_exp;
        let d2 = d * d;
        let mu = x[0..d].to_vec();
        let alpha_flat = x[d..d + m * d2].to_vec();
        let beta = match &self.fixed_beta {
            Some(fb) => fb.clone(),
            None => {
                let b_off = d + m * d2;
                let mut out = Vec::with_capacity(m);
                let mut acc = x[b_off];
                out.push(acc);
                for r in 1..m {
                    acc += x[b_off + r];
                    out.push(acc);
                }
                out
            }
        };
        (mu, alpha_flat, beta)
    }
}

impl ScalarObjective for HawkesNegLogLik<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        let (mu, alpha_flat, beta) = self.unpack(x);
        let input = HawkesEvalInput {
            times: self.times,
            dims: self.dims,
            n_dims: self.n_dims,
            n_exp: self.n_exp,
            t_end: self.t_end,
        };
        let (ll, _, _, _) = eval_ll_and_grad_flat(&input, &mu, &alpha_flat, &beta, false)?;
        Ok(-ll)
    }
}

impl DiffObjective for HawkesNegLogLik<'_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let d = self.n_dims;
        let m = self.n_exp;
        let d2 = d * d;
        let (mu, alpha_flat, beta) = self.unpack(x);
        let input = HawkesEvalInput {
            times: self.times,
            dims: self.dims,
            n_dims: d,
            n_exp: m,
            t_end: self.t_end,
        };
        let (ll, g_mu, g_alpha, g_beta) =
            eval_ll_and_grad_flat(&input, &mu, &alpha_flat, &beta, true)?;

        for i in 0..d {
            grad[i] = -g_mu[i];
        }
        for idx in 0..(m * d2) {
            grad[d + idx] = -g_alpha[idx];
        }
        if self.fixed_beta.is_none() {
            let b_off = d + m * d2;
            // Chain rule for beta_1 and positive gaps delta_r = beta_r - beta_{r-1}:
            // d(-ll)/d(delta_r) = sum_{s=r}^{M-1} (-d(ll)/d(beta_s)).
            let mut suffix = 0.0_f64;
            for r in (0..m).rev() {
                suffix += -g_beta[r];
                grad[b_off + r] = suffix;
            }
        }
        Ok(-ll)
    }
}

fn compute_branching_matrix_and_ratio(
    n_dims: usize,
    alpha: &[Mat<f64>],
    beta: &[f64],
) -> SoResult<(Mat<f64>, f64)> {
    let mut g = Mat::<f64>::zeros(n_dims, n_dims);
    for (a_m, &b_m) in alpha.iter().zip(beta.iter()) {
        for i in 0..n_dims {
            for j in 0..n_dims {
                g[(i, j)] += a_m[(i, j)] / b_m;
            }
        }
    }
    let ratio = if n_dims == 1 {
        g[(0, 0)].abs()
    } else {
        let eigs = real_matrix_eigenvalues(g.as_ref())?;
        eigs.iter()
            .map(|z| z.re.hypot(z.im))
            .fold(0.0_f64, f64::max)
    };
    Ok((g, ratio))
}

fn flatten_alpha(alpha: &[Mat<f64>], n_dims: usize) -> SoResult<Vec<f64>> {
    let mut flat = Vec::with_capacity(alpha.len() * n_dims * n_dims);
    for (m, a_m) in alpha.iter().enumerate() {
        if a_m.nrows() != n_dims || a_m.ncols() != n_dims {
            return Err(SoError::DimensionMismatch {
                context: format!("alpha[{m}]"),
                expected: n_dims,
                actual: if a_m.nrows() != n_dims {
                    a_m.nrows()
                } else {
                    a_m.ncols()
                },
            });
        }
        for i in 0..n_dims {
            for j in 0..n_dims {
                let v = a_m[(i, j)];
                if !v.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: format!("alpha[{m}]"),
                        index: i * n_dims + j,
                    });
                }
                if v < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "alpha[{m}]({i}, {j}) must be non-negative, got {v}"
                    )));
                }
                flat.push(v);
            }
        }
    }
    Ok(flat)
}

fn unflatten_alpha(flat: &[f64], n_dims: usize, n_exp: usize) -> Vec<Mat<f64>> {
    let d2 = n_dims * n_dims;
    (0..n_exp)
        .map(|m| Mat::from_fn(n_dims, n_dims, |i, j| flat[m * d2 + i * n_dims + j]))
        .collect()
}

fn validate_params(baseline: &[f64], alpha: &[Mat<f64>], beta: &[f64]) -> SoResult<Vec<f64>> {
    let n_dims = baseline.len();
    if n_dims == 0 {
        return Err(SoError::InvalidInput(
            "HawkesProcess baseline must be non-empty".to_owned(),
        ));
    }
    for (i, &m) in baseline.iter().enumerate() {
        if !m.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "baseline".to_owned(),
                index: i,
            });
        }
        if m <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "baseline[{i}] must be strictly positive, got {m}"
            )));
        }
    }
    if beta.is_empty() {
        return Err(SoError::InvalidInput(
            "HawkesProcess beta must be non-empty".to_owned(),
        ));
    }
    if alpha.len() != beta.len() {
        return Err(SoError::DimensionMismatch {
            context: "alpha kernel count".to_owned(),
            expected: beta.len(),
            actual: alpha.len(),
        });
    }
    for (m, &b) in beta.iter().enumerate() {
        if !b.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "beta".to_owned(),
                index: m,
            });
        }
        if b <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "beta[{m}] must be strictly positive, got {b}"
            )));
        }
    }
    flatten_alpha(alpha, n_dims)
}

impl HawkesProcess {
    /// Fit a univariate ($D = 1$) exponential or sum-of-exponentials Hawkes process.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid event times, invalid configuration, or optimization failure.
    pub fn fit_univariate(
        times: &[f64],
        t_end: Option<f64>,
        config: &HawkesConfig,
    ) -> SoResult<HawkesFit> {
        let dims = vec![0usize; times.len()];
        Self::fit(times, &dims, 1, t_end, config)
    }

    /// Fit a $D$-variate $M$-sum-of-exponentials Hawkes process via box-constrained L-BFGS-B
    /// with exact $O(N D^2 M)$ recursive log-likelihood and analytic gradient.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid timestamps/dimensions, invalid config, or optimization failure.
    pub fn fit(
        times: &[f64],
        dims: &[usize],
        n_dims: usize,
        t_end: Option<f64>,
        config: &HawkesConfig,
    ) -> SoResult<HawkesFit> {
        config.validate()?;
        let horizon = validate_events(times, dims, n_dims, t_end)?;
        let n_events = times.len();
        let n_exp = config.decay.n_exp();
        let d2 = n_dims * n_dims;

        let fixed_beta = match &config.decay {
            HawkesDecaySpec::Estimated { .. } => None,
            HawkesDecaySpec::Fixed(v) => Some(v.clone()),
        };
        let n_free_params = n_dims + n_exp * d2 + if fixed_beta.is_none() { n_exp } else { 0 };

        // Build box bounds: mu >= 1e-10, alpha >= 0.0, beta_1 >= 1e-6, delta_r >= 1e-5.
        let mut bound_pairs = Vec::with_capacity(n_free_params);
        for _ in 0..n_dims {
            bound_pairs.push((Some(MU_LOWER), None));
        }
        for _ in 0..(n_exp * d2) {
            bound_pairs.push((Some(0.0), None));
        }
        if fixed_beta.is_none() {
            bound_pairs.push((Some(BETA1_LOWER), None));
            for _ in 1..n_exp {
                bound_pairs.push((Some(BETA_GAP_LOWER), None));
            }
        }
        let bounds = Bounds::new(bound_pairs)?;

        // Empirical rate and characteristic decay scale from median inter-arrival time.
        let mut counts = vec![0usize; n_dims];
        for &dk in dims {
            counts[dk] += 1;
        }
        let base_mu: Vec<f64> = counts
            .iter()
            .map(|&c| (0.5 * (c.max(1) as f64) / horizon).max(1e-4))
            .collect();

        let base_beta_scale = if n_events >= 2 {
            let dts: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
            let med_dt = median_slice(&dts);
            if med_dt > 0.0 && med_dt.is_finite() {
                (1.0 / med_dt).clamp(1e-3, 1e4)
            } else {
                (n_events as f64 / horizon).clamp(1e-3, 1e4)
            }
        } else {
            (1.0 / horizon).clamp(1e-3, 1e4)
        };

        let obj = HawkesNegLogLik {
            times,
            dims,
            n_dims,
            n_exp,
            t_end: horizon,
            fixed_beta: fixed_beta.clone(),
        };

        let lbfgs_cfg = LbfgsConfig {
            optim: OptimConfig {
                max_iter: config.max_iter,
                grad_tol: config.tol,
                f_tol: 1e-13,
                x_tol: 1e-13,
            },
            ..LbfgsConfig::default()
        };

        let streams = SoRng::seed(config.seed).split_streams(config.n_restarts);
        let restarts: Vec<SoResult<so_optim::OptimResult>> = if config.n_restarts == 1 {
            let x0 = build_initial_point(
                &base_mu,
                base_beta_scale,
                n_dims,
                n_exp,
                fixed_beta.as_deref(),
                0,
                &mut streams[0].clone(),
            );
            vec![minimize_lbfgs_b(&obj, &x0, &bounds, &lbfgs_cfg)]
        } else {
            streams
                .into_par_iter()
                .enumerate()
                .map(|(r_idx, mut rng)| {
                    let x0 = build_initial_point(
                        &base_mu,
                        base_beta_scale,
                        n_dims,
                        n_exp,
                        fixed_beta.as_deref(),
                        r_idx,
                        &mut rng,
                    );
                    minimize_lbfgs_b(&obj, &x0, &bounds, &lbfgs_cfg)
                })
                .collect()
        };

        let mut best: Option<so_optim::OptimResult> = None;
        let mut last_err: Option<SoError> = None;
        for res in restarts {
            match res {
                Ok(cand) => {
                    let better = match &best {
                        None => true,
                        Some(cur) => cand.value < cur.value,
                    };
                    if better {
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
                    SoError::NumericalInstability("all Hawkes L-BFGS-B restarts failed".to_owned())
                }));
            }
        };

        let (baseline, alpha_flat, beta) = obj.unpack(&winner.x);
        let alpha = unflatten_alpha(&alpha_flat, n_dims, n_exp);
        let (branching_matrix, branching_ratio) =
            compute_branching_matrix_and_ratio(n_dims, &alpha, &beta)?;
        let log_likelihood = -winner.value;
        let (aic, _aicc, bic) = info_criteria(log_likelihood, n_free_params, n_events);

        Ok(HawkesFit {
            n_dims,
            n_exp,
            n_events,
            t_end: horizon,
            baseline,
            alpha,
            beta,
            branching_matrix,
            branching_ratio,
            is_stable: branching_ratio < 1.0,
            log_likelihood,
            aic,
            bic,
            n_free_params,
            converged: winner.converged,
            iterations: winner.iterations,
            grad_norm: winner.grad_norm,
        })
    }

    /// Evaluate the exact $O(N D^2 M)$ log-likelihood and analytic gradient at arbitrary parameters.
    ///
    /// Returns `(log_likelihood, grad_baseline, grad_alpha, grad_beta)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid timestamps, dimensions, or parameter domains.
    pub fn log_likelihood_and_grad(
        times: &[f64],
        dims: &[usize],
        t_end: f64,
        baseline: &[f64],
        alpha: &[Mat<f64>],
        beta: &[f64],
    ) -> SoResult<HawkesLogLikGrad> {
        let n_dims = baseline.len();
        let n_exp = beta.len();
        let alpha_flat = validate_params(baseline, alpha, beta)?;
        let horizon = validate_events(times, dims, n_dims, Some(t_end))?;
        let input = HawkesEvalInput {
            times,
            dims,
            n_dims,
            n_exp,
            t_end: horizon,
        };
        let (ll, g_mu, g_alpha_flat, g_beta) =
            eval_ll_and_grad_flat(&input, baseline, &alpha_flat, beta, true)?;
        let g_alpha = unflatten_alpha(&g_alpha_flat, n_dims, n_exp);
        Ok((ll, g_mu, g_alpha, g_beta))
    }

    /// Simulate a $D$-variate $M$-exponential Hawkes process on `(0, t_end]` via exact
    /// $O(N_{\mathrm{sim}} D M)$ Markov-state Ogata thinning.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid parameters or non-positive `t_end` / `max_events`.
    pub fn simulate(
        baseline: &[f64],
        alpha: &[Mat<f64>],
        beta: &[f64],
        t_end: f64,
        max_events: usize,
        seed: u64,
    ) -> SoResult<HawkesSimulation> {
        validate_positive("t_end", t_end)?;
        if max_events == 0 {
            return Err(SoError::InvalidInput(
                "HawkesProcess::simulate requires max_events >= 1".to_owned(),
            ));
        }
        let n_dims = baseline.len();
        let n_exp = beta.len();
        let alpha_flat = validate_params(baseline, alpha, beta)?;
        let d2 = n_dims * n_dims;

        let mut rng = SoRng::seed(seed);
        let mut s_state = vec![0.0_f64; n_dims * n_exp];
        let mut lam_cur = vec![0.0_f64; n_dims];
        let mut times = Vec::new();
        let mut dims = Vec::new();
        let mut t = 0.0_f64;
        let mut truncated = false;

        loop {
            // Upper bound lambda_bar_i = mu_i + sum_{j,m} alpha_{ij,m} S_{j,m}(t) since beta_m > 0.
            let mut lam_bar_total = 0.0_f64;
            for (i, &mu_i) in baseline.iter().enumerate() {
                let mut lb = mu_i;
                for m in 0..n_exp {
                    let row_off = m * d2 + i * n_dims;
                    for j in 0..n_dims {
                        lb += alpha_flat[row_off + j] * s_state[j * n_exp + m];
                    }
                }
                lam_bar_total += lb;
            }
            if !lam_bar_total.is_finite() || lam_bar_total <= 0.0 {
                break;
            }

            let dt = rng.standard_exponential() / lam_bar_total;
            t += dt;
            if t > t_end {
                break;
            }

            // Decay Markov excitation state across dt.
            for m in 0..n_exp {
                let em = (-beta[m] * dt).exp();
                for j in 0..n_dims {
                    s_state[j * n_exp + m] *= em;
                }
            }

            // Evaluate exact conditional intensities at t^-.
            let mut lam_total = 0.0_f64;
            for (i, (&mu_i, lam_slot)) in baseline.iter().zip(lam_cur.iter_mut()).enumerate() {
                let mut li = mu_i;
                for m in 0..n_exp {
                    let row_off = m * d2 + i * n_dims;
                    for j in 0..n_dims {
                        li += alpha_flat[row_off + j] * s_state[j * n_exp + m];
                    }
                }
                *lam_slot = li;
                lam_total += li;
            }

            let u = rng.next_f64() * lam_bar_total;
            if u < lam_total {
                // Accept event and pick dimension d* via cumulative scan.
                let mut acc = 0.0_f64;
                let mut chosen = n_dims - 1;
                for (i, &li) in lam_cur.iter().enumerate() {
                    acc += li;
                    if u < acc {
                        chosen = i;
                        break;
                    }
                }
                times.push(t);
                dims.push(chosen);
                for m in 0..n_exp {
                    s_state[chosen * n_exp + m] += 1.0;
                }
                if times.len() >= max_events {
                    truncated = true;
                    break;
                }
            }
        }

        Ok(HawkesSimulation {
            times,
            dims,
            t_end,
            truncated,
        })
    }
}

fn build_initial_point(
    base_mu: &[f64],
    base_beta_scale: f64,
    n_dims: usize,
    n_exp: usize,
    fixed_beta: Option<&[f64]>,
    restart_idx: usize,
    rng: &mut SoRng,
) -> Vec<f64> {
    let d2 = n_dims * n_dims;
    let total = n_dims + n_exp * d2 + if fixed_beta.is_none() { n_exp } else { 0 };
    let mut x0 = Vec::with_capacity(total);

    let scale_mult = match restart_idx {
        0 => 1.0,
        1 => 0.35,
        2 => 2.8,
        _ => 0.25 + 3.0 * rng.next_f64(),
    };

    for &m_i in base_mu {
        let jit = if restart_idx == 0 {
            1.0
        } else {
            0.6 + 0.8 * rng.next_f64()
        };
        x0.push((m_i * jit).max(MU_LOWER * 10.0));
    }

    let betas: Vec<f64> = match fixed_beta {
        Some(fb) => fb.to_vec(),
        None => {
            if n_exp == 1 {
                vec![(base_beta_scale * scale_mult).max(BETA1_LOWER * 10.0)]
            } else {
                let lo = (0.25 * base_beta_scale * scale_mult).max(BETA1_LOWER * 10.0);
                let hi = (4.0 * base_beta_scale * scale_mult).max(lo + (n_exp as f64) * 1e-2);
                let log_lo = lo.ln();
                let log_hi = hi.ln();
                (0..n_exp)
                    .map(|m| {
                        let frac = (m as f64) / ((n_exp - 1) as f64);
                        (log_lo + frac * (log_hi - log_lo)).exp()
                    })
                    .collect()
            }
        }
    };

    // Initialize excitation so initial branching ratio is ~0.35 / (n_dims * n_exp) subcritical.
    let target_branch = 0.35 / ((n_dims * n_exp) as f64);
    for &b_m in &betas {
        for i in 0..n_dims {
            for j in 0..n_dims {
                let diag_w = if i == j { 1.2 } else { 0.4 };
                let jit = if restart_idx == 0 {
                    1.0
                } else {
                    0.4 + 1.2 * rng.next_f64()
                };
                x0.push((target_branch * diag_w * b_m * jit).max(1e-4));
            }
        }
    }

    if fixed_beta.is_none() {
        x0.push(betas[0].max(BETA1_LOWER));
        for r in 1..n_exp {
            x0.push((betas[r] - betas[r - 1]).max(BETA_GAP_LOWER * 10.0));
        }
    }

    x0
}

impl HawkesFit {
    /// Evaluate the exact log-likelihood of a new event stream `(times, dims)` under this fitted model.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid event inputs or numerical instability.
    pub fn log_likelihood_at(
        &self,
        times: &[f64],
        dims: &[usize],
        t_end: Option<f64>,
    ) -> SoResult<f64> {
        let horizon = validate_events(times, dims, self.n_dims, t_end)?;
        let alpha_flat = flatten_alpha(&self.alpha, self.n_dims)?;
        let input = HawkesEvalInput {
            times,
            dims,
            n_dims: self.n_dims,
            n_exp: self.n_exp,
            t_end: horizon,
        };
        let (ll, _, _, _) =
            eval_ll_and_grad_flat(&input, &self.baseline, &alpha_flat, &self.beta, false)?;
        Ok(ll)
    }

    /// Evaluate the left-continuous conditional intensity vector $\lambda(t^-)$ at sorted or unsorted
    /// `query_times` given an observed event history `(history_times, history_dims)`.
    ///
    /// Returns a `query_times.len() x n_dims` matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid history or non-finite/negative `query_times`.
    pub fn intensity_at(
        &self,
        query_times: &[f64],
        history_times: &[f64],
        history_dims: &[usize],
    ) -> SoResult<Mat<f64>> {
        if query_times.is_empty() {
            return Ok(Mat::<f64>::zeros(0, self.n_dims));
        }
        for (i, &qt) in query_times.iter().enumerate() {
            if !qt.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "query_times".to_owned(),
                    index: i,
                });
            }
            if qt < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "query_times[{i}] must be non-negative, got {qt}"
                )));
            }
        }
        if !history_times.is_empty() {
            let _ = validate_events(history_times, history_dims, self.n_dims, None)?;
        } else if !history_dims.is_empty() {
            return Err(SoError::DimensionMismatch {
                context: "history_dims".to_owned(),
                expected: 0,
                actual: history_dims.len(),
            });
        }

        let d = self.n_dims;
        let m_exp = self.n_exp;
        let d2 = d * d;
        let alpha_flat = flatten_alpha(&self.alpha, d)?;

        // Sort query indices so we sweep history once in O((N + Q) D M).
        let mut q_order: Vec<usize> = (0..query_times.len()).collect();
        q_order.sort_by(|&a, &b| query_times[a].total_cmp(&query_times[b]));

        let mut out = Mat::<f64>::zeros(query_times.len(), d);
        let mut r_state = vec![0.0_f64; d * m_exp];
        let mut t_cur = 0.0_f64;
        let mut h_ptr = 0usize;

        for &q_idx in &q_order {
            let tq = query_times[q_idx];
            // Advance through all strictly preceding history events t_h < tq.
            while h_ptr < history_times.len() && history_times[h_ptr] < tq {
                let th = history_times[h_ptr];
                let dt = th - t_cur;
                if dt > 0.0 {
                    for m in 0..m_exp {
                        let em = (-self.beta[m] * dt).exp();
                        for j in 0..d {
                            r_state[j * m_exp + m] *= em;
                        }
                    }
                }
                let dh = history_dims[h_ptr];
                for m in 0..m_exp {
                    r_state[dh * m_exp + m] += 1.0;
                }
                t_cur = th;
                h_ptr += 1;
            }
            let dt = tq - t_cur;
            if dt > 0.0 {
                for m in 0..m_exp {
                    let em = (-self.beta[m] * dt).exp();
                    for j in 0..d {
                        r_state[j * m_exp + m] *= em;
                    }
                }
                t_cur = tq;
            }
            for i in 0..d {
                let mut lam = self.baseline[i];
                for m in 0..m_exp {
                    let row_off = m * d2 + i * d;
                    for j in 0..d {
                        lam += alpha_flat[row_off + j] * r_state[j * m_exp + m];
                    }
                }
                out[(q_idx, i)] = lam;
            }
        }
        Ok(out)
    }

    /// Compute exact Ogata (1988) time-rescaled compensator inter-arrival increments
    /// $\tau_{i, r} = \Lambda_i(t_{i, r}) - \Lambda_i(t_{i, r-1})$ for each dimension $i = 0 \dots D-1$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if event timestamps or dimensions are invalid.
    pub fn compensator(&self, times: &[f64], dims: &[usize]) -> SoResult<Vec<Vec<f64>>> {
        let _ = validate_events(times, dims, self.n_dims, None)?;
        let d = self.n_dims;
        let m_exp = self.n_exp;
        let d2 = d * d;
        let alpha_flat = flatten_alpha(&self.alpha, d)?;

        let mut r_plus = vec![0.0_f64; d * m_exp];
        let mut comp_cur = vec![0.0_f64; d];
        let mut comp_last = vec![0.0_f64; d];
        let mut out: Vec<Vec<f64>> = (0..d).map(|_| Vec::new()).collect();
        let mut t_prev = 0.0_f64;

        for (&tk, &dk) in times.iter().zip(dims.iter()) {
            let dt = tk - t_prev;
            if dt > 0.0 {
                // Exact cancellation-free integral over (t_prev, tk] using phi1(beta_m * dt).
                for i in 0..d {
                    let mut inc = self.baseline[i] * dt;
                    for m in 0..m_exp {
                        let mass_m = dt * phi1(self.beta[m] * dt);
                        let row_off = m * d2 + i * d;
                        for j in 0..d {
                            inc += alpha_flat[row_off + j] * r_plus[j * m_exp + m] * mass_m;
                        }
                    }
                    comp_cur[i] += inc;
                }
                // Decay R^+ from t_prev to tk^-.
                for m in 0..m_exp {
                    let em = (-self.beta[m] * dt).exp();
                    for j in 0..d {
                        r_plus[j * m_exp + m] *= em;
                    }
                }
            }
            let tau = (comp_cur[dk] - comp_last[dk]).max(0.0);
            out[dk].push(tau);
            comp_last[dk] = comp_cur[dk];

            // Record jump into R^+(tk).
            for m in 0..m_exp {
                r_plus[dk * m_exp + m] += 1.0;
            }
            t_prev = tk;
        }
        Ok(out)
    }

    /// Run Ogata (1988) time-rescaling Kolmogorov–Smirnov goodness-of-fit diagnostics
    /// (both pooled across all $N$ events and per dimension).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if event inputs are invalid.
    pub fn ks_goodness_of_fit(
        &self,
        times: &[f64],
        dims: &[usize],
    ) -> SoResult<HawkesGoodnessOfFit> {
        let taus = self.compensator(times, dims)?;
        let mut pooled_u = Vec::with_capacity(times.len());
        let mut per_dim = Vec::with_capacity(self.n_dims);

        for (i, tau_i) in taus.iter().enumerate() {
            let u_i: Vec<f64> = tau_i.iter().map(|&t| -(-t).exp_m1()).collect();
            pooled_u.extend_from_slice(&u_i);
            let test_i = ks_uniform01_test(&u_i, format!("Ogata time-rescaling KS (dim {i})"))?;
            per_dim.push(test_i);
        }

        let pooled = ks_uniform01_test(&pooled_u, "Ogata time-rescaling KS (pooled)".to_owned())?;
        Ok(HawkesGoodnessOfFit {
            pooled,
            per_dim,
            rescaled_interarrivals: taus,
        })
    }

    /// Simulate a fresh trajectory from the fitted Hawkes parameters on `(0, t_end]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `t_end <= 0` or `max_events == 0`.
    pub fn simulate(&self, t_end: f64, max_events: usize, seed: u64) -> SoResult<HawkesSimulation> {
        HawkesProcess::simulate(
            &self.baseline,
            &self.alpha,
            &self.beta,
            t_end,
            max_events,
            seed,
        )
    }
}

/// Exact two-sided one-sample Kolmogorov–Smirnov test against $\mathcal{U}(0, 1)$.
fn ks_uniform01_test(u_vals: &[f64], test_name: String) -> SoResult<HypothesisTest> {
    let n = u_vals.len();
    if n == 0 {
        return Ok(HypothesisTest {
            test_name,
            statistic: f64::NAN,
            p_value: f64::NAN,
            df: None,
            alternative: Alternative::TwoSided,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        });
    }
    let mut sorted = u_vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let nf = n as f64;
    let mut d_stat = 0.0_f64;
    for (idx, &u) in sorted.iter().enumerate() {
        let uc = u.clamp(0.0, 1.0);
        let d_plus = ((idx + 1) as f64) / nf - uc;
        let d_minus = uc - (idx as f64) / nf;
        d_stat = d_stat.max(d_plus).max(d_minus);
    }
    let p_value = kolmogorov_two_sided_sf(n, d_stat)?;
    Ok(HypothesisTest {
        test_name,
        statistic: d_stat,
        p_value,
        df: Some(nf),
        alternative: Alternative::TwoSided,
        estimate: Some(d_stat),
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Exact Marsaglia–Tsang–Wang (2003) / Durbin matrix-power ($n \le 2000$) and
/// Jacobi-theta asymptotic ($n > 2000$) two-sided Kolmogorov survival probability
/// $\mathbb{P}(D_n \ge d)$.
fn kolmogorov_two_sided_sf(n: usize, d: f64) -> SoResult<f64> {
    if !d.is_finite() || d <= 0.0 {
        return Ok(1.0);
    }
    if d >= 1.0 {
        return Ok(0.0);
    }
    if n == 1 {
        let p = if d >= 0.5 { 2.0 * (1.0 - d) } else { 1.0 };
        return Ok(p.clamp(0.0, 1.0));
    }

    let nf = n as f64;
    let s = nf * d * d;

    // Marsaglia-Tsang-Wang right-tail fast path (accurate to < 1e-7).
    if s > 7.24 || (s > 3.76 && n > 99) {
        let p = 2.0 * (-(2.000_071 + 0.331 / nf.sqrt() + 1.409 / nf) * s).exp();
        return Ok(p.clamp(0.0, 1.0));
    }

    if n > 2000 {
        let z = (nf.sqrt() + 0.12 + 0.11 / nf.sqrt()) * d;
        return Ok(kolmogorov_asymptotic_sf(z));
    }

    // Exact Durbin (1973) / Marsaglia–Tsang–Wang (2003) matrix power H^n.
    let k = (nf * d).floor() as usize + 1;
    let m = 2 * k - 1;
    let h = (k as f64) - nf * d;

    let mut h_mat = Mat::<f64>::zeros(m, m);
    for i in 0..m {
        for j in 0..m {
            if i + 1 >= j {
                let idx = i + 1 - j;
                h_mat[(i, j)] = (-lgamma((idx + 1) as f64)).exp();
            }
        }
    }
    let mut h_pow = h;
    for i in 0..m {
        let inv_fact = (-lgamma((i + 2) as f64)).exp();
        h_mat[(i, 0)] -= h_pow * inv_fact;
        h_mat[(m - 1, m - 1 - i)] -= h_pow * inv_fact;
        h_pow *= h;
    }
    if 2.0 * h - 1.0 > 0.0 {
        h_mat[(m - 1, 0)] += (2.0 * h - 1.0).powi(m as i32) * (-lgamma((m + 1) as f64)).exp();
    }

    let (q_mat, q_exp10) = mat_pow_scaled(h_mat, n)?;
    let mut prob = q_mat[(k - 1, k - 1)];
    let mut exp10 = q_exp10;
    for i in 1..=n {
        prob *= (i as f64) / nf;
        if prob > 0.0 && prob < 1e-140 {
            prob *= 1e140;
            exp10 -= 140;
        }
    }
    let cdf = prob * 10.0_f64.powi(exp10);
    Ok((1.0 - cdf).clamp(0.0, 1.0))
}

fn mat_pow_scaled(mut base: Mat<f64>, mut exp: usize) -> SoResult<(Mat<f64>, i32)> {
    let m = base.nrows();
    let mut acc = Mat::<f64>::identity(m, m);
    let mut acc_exp: i32 = 0;
    let mut base_exp: i32 = 0;

    while exp > 0 {
        if exp & 1 == 1 {
            acc = mat_mul(acc.as_ref(), base.as_ref())?;
            acc_exp += base_exp;
            rescale_mat_1e140(&mut acc, &mut acc_exp);
        }
        exp >>= 1;
        if exp > 0 {
            base = mat_mul(base.as_ref(), base.as_ref())?;
            base_exp *= 2;
            rescale_mat_1e140(&mut base, &mut base_exp);
        }
    }
    Ok((acc, acc_exp))
}

fn rescale_mat_1e140(mat: &mut Mat<f64>, exp10: &mut i32) {
    let m = mat.nrows();
    let center = mat[(m / 2, m / 2)].abs();
    if center > 1e140 {
        for i in 0..m {
            for j in 0..m {
                mat[(i, j)] *= 1e-140;
            }
        }
        *exp10 += 140;
    } else if center > 0.0 && center < 1e-140 {
        for i in 0..m {
            for j in 0..m {
                mat[(i, j)] *= 1e140;
            }
        }
        *exp10 -= 140;
    }
}

fn kolmogorov_asymptotic_sf(z: f64) -> f64 {
    if z <= 0.0 {
        return 1.0;
    }
    if z < 0.27 {
        let pi2 = std::f64::consts::PI * std::f64::consts::PI;
        let mut sum = 0.0_f64;
        for j in 1..=20 {
            let odd = (2 * j - 1) as f64;
            let term = (-odd * odd * pi2 / (8.0 * z * z)).exp();
            sum += term;
            if term < 1e-16 * sum {
                break;
            }
        }
        let cdf = ((2.0 * std::f64::consts::PI).sqrt() / z) * sum;
        return (1.0 - cdf).clamp(0.0, 1.0);
    }
    let mut sum = 0.0_f64;
    let mut sign = 1.0_f64;
    for j in 1..=100 {
        let jf = j as f64;
        let term = (-2.0 * jf * jf * z * z).exp();
        sum += sign * term;
        if term < 1e-16 {
            break;
        }
        sign = -sign;
    }
    (2.0 * sum).clamp(0.0, 1.0)
}
