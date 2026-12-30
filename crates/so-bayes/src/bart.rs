//! Chipman–George–McCulloch (2010) Bayesian Additive Regression Trees (**BART**)
//! for continuous regression and Albert–Chib (1993) binary probit classification.
//!
//! `BartModel` implements the full Bayesian backfitting MCMC sampler:
//!
//! - **Quantized empirical/quantile cutpoint grid**: precomputes up to `numcut`
//!   cutpoints per predictor and quantizes training covariates to L1-resident `u8`
//!   (when `numcut <= 254`) or `u16` bin indices for branch-fast integer tree routing.
//! - **Incremental zero-allocation backfitting**: maintains per-tree leaf assignments
//!   and global residuals incrementally, executing `PRUNE` in $O(1)$ observation work,
//!   `GROW` and nog-`CHANGE` strictly over the affected leaf/nog observations, and
//!   all MH tree proposals with zero heap allocations inside the Gibbs loop.
//! - **Conjugate leaf and variance updates**: exact marginalized tree log-likelihood
//!   integrating out $\mu_{m\ell} \sim \mathcal{N}(0, \sigma_\mu^2)$, conjugate Normal
//!   leaf draws, and conjugate scaled-inverse-$\chi^2$ noise-variance draws calibrated
//!   to $\mathbb{P}(\sigma < \hat{\sigma}_{\text{rough}}) = q$ via
//!   $\lambda = 2 \hat{\sigma}_{\text{rough}}^2 \operatorname{gammainccinv}(\nu / 2, q) / \nu$.
//! - **Exact detailed-balance Metropolis–Hastings tree proposals**: `GROW`, `PRUNE`,
//!   `CHANGE`, and `SWAP` with boundary-exact move probabilities normalized over
//!   currently valid moves and box-availability priors $p_{\text{split}}(v; T) =
//!   \alpha (1 + d_v)^{-\beta}$ strictly separated from the `min_leaf_obs` acceptance
//!   constraint.
//! - **Tail-safe Albert–Chib probit augmentation**: zero-rejection inverse-CDF
//!   truncated-Normal draws using `log_ndtr` and `ndtri_exp`, accurate even deep in
//!   the $|f_i| \gg 10$ tails.
//! - **Bit-reproducible multi-chain Rayon parallelism**: independent chains via
//!   [`SoRng::split_streams`], emitting a unified [`InferenceData`] container with
//!   original-scale pointwise `log_likelihood` directly compatible with
//!   [`crate::psis_loo`], [`crate::waic`], [`crate::r_hat`], and [`crate::summarize`].

use std::f64::consts::PI;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    ConfigBuilder, Predictable, SoError, SoResult, SoRng, validate_finite_slice,
    validate_non_empty, validate_positive,
};
use so_dist::{ChiSquared, ContinuousDist};
use so_linalg::{ColPivQrSolver, Mat, MatRef, col_ref_from_slice, validate_finite_mat};
use so_special::{NeumaierSum, gammainccinv, log_ndtr, ndtri_exp, norm_cdf, norm_ppf};

use crate::diagnostics::eti;
use crate::mcmc::{InferenceData, SampleStats};

// =============================================================================
// Public Configuration & Output Types
// =============================================================================

/// Response family for [`BartModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum BartKind {
    /// Continuous Gaussian regression $y_i = f(x_i) + \varepsilon_i$,
    /// $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$.
    #[default]
    Regression,
    /// Binary probit classification $\mathbb{P}(Y_i = 1 \mid x_i) = \Phi(f_0 + f(x_i))$
    /// via Albert–Chib (1993) truncated-Normal latent augmentation.
    Probit,
}

/// Configuration for Chipman–George–McCulloch [`BartModel`] MCMC sampling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BartConfig {
    /// Response family (`Regression` or `Probit`).
    pub kind: BartKind,
    /// Number of trees $M$ in the sum-of-trees ensemble (default `200`).
    pub n_trees: usize,
    /// Number of independent parallel MCMC chains (default `4`).
    pub n_chains: usize,
    /// Number of burn-in / warmup Gibbs sweeps discarded per chain (default `500`).
    pub n_warmup: usize,
    /// Number of retained post-warmup draws per chain (default `500`).
    pub n_draws: usize,
    /// Thinning interval between retained draws (default `1`).
    pub thin: usize,
    /// Tree split-prior base probability $\alpha \in (0, 1)$ (default `0.95`).
    pub alpha: f64,
    /// Tree split-prior depth penalty $\beta > 0$ (default `2.0`).
    pub beta: f64,
    /// Leaf prior shrinkage parameter $k > 0$ (default `2.0`).
    pub k: f64,
    /// Inverse-$\chi^2$ prior degrees of freedom $\nu > 0$ for `Regression` (default `3.0`).
    pub nu: f64,
    /// Prior quantile $q \in (0, 1)$ satisfying $\mathbb{P}(\sigma < \hat{\sigma}_{\text{rough}}) = q$
    /// for `Regression` (default `0.90`).
    pub q: f64,
    /// Maximum number of candidate cutpoints per predictor (default `100`).
    pub numcut: usize,
    /// Minimum training observations required in every terminal leaf (default `5`).
    pub min_leaf_obs: usize,
    /// Whether to store pointwise original-scale `log_likelihood` inside [`InferenceData`]
    /// for [`crate::psis_loo`] and [`crate::waic`] (default `true`).
    pub compute_log_lik: bool,
    /// Base deterministic PRNG seed (default `42`).
    pub seed: u64,
}

impl Default for BartConfig {
    fn default() -> Self {
        Self {
            kind: BartKind::Regression,
            n_trees: 200,
            n_chains: 4,
            n_warmup: 500,
            n_draws: 500,
            thin: 1,
            alpha: 0.95,
            beta: 2.0,
            k: 2.0,
            nu: 3.0,
            q: 0.90,
            numcut: 100,
            min_leaf_obs: 5,
            compute_log_lik: true,
            seed: 42,
        }
    }
}

impl BartConfig {
    /// Start a fluent [`BartConfigBuilder`] initialized from [`BartConfig::default`].
    #[must_use]
    pub fn builder() -> BartConfigBuilder {
        BartConfigBuilder {
            inner: Self::default(),
        }
    }

    /// Validate all hyperparameter domains.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if any parameter
    /// is out of domain or non-finite.
    pub fn validate(&self) -> SoResult<()> {
        if self.n_trees == 0 {
            return Err(SoError::InvalidInput(
                "bart: n_trees must be >= 1".to_owned(),
            ));
        }
        if self.n_chains == 0 {
            return Err(SoError::InvalidInput(
                "bart: n_chains must be >= 1".to_owned(),
            ));
        }
        if self.n_draws == 0 {
            return Err(SoError::InvalidInput(
                "bart: n_draws must be >= 1".to_owned(),
            ));
        }
        if self.thin == 0 {
            return Err(SoError::InvalidInput("bart: thin must be >= 1".to_owned()));
        }
        if self.numcut == 0 {
            return Err(SoError::InvalidInput(
                "bart: numcut must be >= 1".to_owned(),
            ));
        }
        if self.min_leaf_obs == 0 {
            return Err(SoError::InvalidInput(
                "bart: min_leaf_obs must be >= 1".to_owned(),
            ));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "bart: alpha must lie strictly in (0, 1), got {}",
                self.alpha
            )));
        }
        validate_positive("bart.beta", self.beta)?;
        validate_positive("bart.k", self.k)?;
        validate_positive("bart.nu", self.nu)?;
        if !self.q.is_finite() || self.q <= 0.0 || self.q >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "bart: q must lie strictly in (0, 1), got {}",
                self.q
            )));
        }
        Ok(())
    }
}

/// Fluent builder for [`BartConfig`].
#[derive(Debug, Clone, Default)]
pub struct BartConfigBuilder {
    inner: BartConfig,
}

impl BartConfigBuilder {
    /// Set the response family (`Regression` or `Probit`).
    #[must_use]
    pub fn with_kind(mut self, kind: BartKind) -> Self {
        self.inner.kind = kind;
        self
    }

    /// Set the number of trees $M$.
    #[must_use]
    pub fn with_n_trees(mut self, n_trees: usize) -> Self {
        self.inner.n_trees = n_trees;
        self
    }

    /// Set the number of parallel MCMC chains.
    #[must_use]
    pub fn with_n_chains(mut self, n_chains: usize) -> Self {
        self.inner.n_chains = n_chains;
        self
    }

    /// Set the number of warmup sweeps discarded per chain.
    #[must_use]
    pub fn with_n_warmup(mut self, n_warmup: usize) -> Self {
        self.inner.n_warmup = n_warmup;
        self
    }

    /// Set the number of retained posterior draws per chain.
    #[must_use]
    pub fn with_n_draws(mut self, n_draws: usize) -> Self {
        self.inner.n_draws = n_draws;
        self
    }

    /// Set the thinning factor.
    #[must_use]
    pub fn with_thin(mut self, thin: usize) -> Self {
        self.inner.thin = thin;
        self
    }

    /// Set the tree split-prior base probability $\alpha \in (0, 1)$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.inner.alpha = alpha;
        self
    }

    /// Set the tree split-prior depth penalty $\beta > 0$.
    #[must_use]
    pub fn with_beta(mut self, beta: f64) -> Self {
        self.inner.beta = beta;
        self
    }

    /// Set the leaf prior shrinkage factor $k > 0$.
    #[must_use]
    pub fn with_k(mut self, k: f64) -> Self {
        self.inner.k = k;
        self
    }

    /// Set the inverse-$\chi^2$ prior degrees of freedom $\nu > 0$.
    #[must_use]
    pub fn with_nu(mut self, nu: f64) -> Self {
        self.inner.nu = nu;
        self
    }

    /// Set the variance prior calibration quantile $q \in (0, 1)$.
    #[must_use]
    pub fn with_q(mut self, q: f64) -> Self {
        self.inner.q = q;
        self
    }

    /// Set the maximum number of cutpoints per predictor.
    #[must_use]
    pub fn with_numcut(mut self, numcut: usize) -> Self {
        self.inner.numcut = numcut;
        self
    }

    /// Set the minimum number of training observations per leaf.
    #[must_use]
    pub fn with_min_leaf_obs(mut self, min_leaf_obs: usize) -> Self {
        self.inner.min_leaf_obs = min_leaf_obs;
        self
    }

    /// Toggle pointwise original-scale `log_likelihood` recording inside [`InferenceData`].
    #[must_use]
    pub fn with_compute_log_lik(mut self, compute_log_lik: bool) -> Self {
        self.inner.compute_log_lik = compute_log_lik;
        self
    }

    /// Set the base PRNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.inner.seed = seed;
        self
    }
}

impl ConfigBuilder for BartConfigBuilder {
    type Config = BartConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.inner.validate()?;
        Ok(self.inner)
    }
}

/// Compact serializable node inside a retained posterior BART decision tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BartNode {
    /// Whether this node is a terminal leaf.
    pub is_leaf: bool,
    /// Splitting predictor index (meaningful when `!is_leaf`).
    pub var: u32,
    /// Cutpoint index into `cutpoints[var]` (meaningful when `!is_leaf`).
    pub cut: u16,
    /// Left child index (`x <= cutpoint`) when `!is_leaf`.
    pub left: u32,
    /// Right child index (`x > cutpoint`) when `!is_leaf`.
    pub right: u32,
    /// Terminal leaf parameter $\mu_{m\ell}$ on the scaled/latent scale.
    pub mu: f64,
}

/// Compact serializable decision tree retained from a single posterior MCMC draw.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BartTree {
    /// Flat node arena with root at index `0`.
    pub nodes: Vec<BartNode>,
}

impl BartTree {
    #[inline]
    fn eval_row(&self, x: MatRef<'_, f64>, row: usize, cutpoints: &[Vec<f64>]) -> f64 {
        let mut idx = 0usize;
        while idx < self.nodes.len() {
            let node = &self.nodes[idx];
            if node.is_leaf {
                return node.mu;
            }
            let var = node.var as usize;
            let cut = node.cut as usize;
            let thresh = cutpoints[var][cut];
            idx = if x[(row, var)] <= thresh {
                node.left as usize
            } else {
                node.right as usize
            };
        }
        0.0
    }
}

/// Posterior predictive summary returned by [`BartFit::predict`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BartPrediction {
    /// Posterior mean prediction per test point:
    /// - `Regression`: $\mathbb{E}\[f(x_*) \mid y\]$ on the original response scale.
    /// - `Probit`: $\mathbb{E}\[\Phi(f_0 + f(x_*)) \mid y\] \in (0, 1)$.
    pub mean: Vec<f64>,
    /// Posterior mean latent predictor ($\mathbb{E}\[f_0 + f(x_*) \mid y\]$ for `Probit`,
    /// equal to `mean` for `Regression`).
    pub latent_mean: Vec<f64>,
    /// Posterior standard deviation of the mean function (`Regression`) or probability (`Probit`).
    pub sd: Vec<f64>,
    /// Lower endpoint of the equal-tailed $1 - \alpha$ credible interval for $f(x_*)$ (or probability).
    pub credible_lower: Vec<f64>,
    /// Upper endpoint of the equal-tailed $1 - \alpha$ credible interval for $f(x_*)$ (or probability).
    pub credible_upper: Vec<f64>,
    /// Lower endpoint of the $1 - \alpha$ posterior predictive interval for $y_*$
    /// (for `Regression`, incorporates residual noise draws $\sigma^{(s)} Z$; for `Probit`,
    /// equals `credible_lower`).
    pub pred_lower: Vec<f64>,
    /// Upper endpoint of the $1 - \alpha$ posterior predictive interval for $y_*$.
    pub pred_upper: Vec<f64>,
    /// Nominal two-sided significance level $\alpha \in (0, 1)$ used for the intervals.
    pub alpha: f64,
}

/// Fitted Bayesian Additive Regression Trees posterior ensemble.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BartFit {
    /// Response family (`Regression` or `Probit`).
    pub kind: BartKind,
    /// Configuration used during sampling.
    pub config: BartConfig,
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Number of predictors $p$.
    pub n_features: usize,
    /// Strictly ascending candidate cutpoints $\mathcal{C}_j$ per predictor.
    pub cutpoints: Vec<Vec<f64>>,
    /// Response shift ($y_{\text{shift}} = \frac{y_{\min} + y_{\max}}{2}$ for `Regression`,
    /// probit offset $f_0 = \Phi^{-1}(\bar{y}_{\text{clamped}})$ for `Probit`).
    pub y_shift: f64,
    /// Response range scale ($y_{\max} - y_{\min}$ for `Regression`, `1.0` for `Probit`).
    pub y_scale: f64,
    /// Leaf prior standard deviation $\sigma_\mu$.
    pub sigma_mu: f64,
    /// Rough OLS/sample residual SD $\hat{\sigma}_{\text{rough}}$ on the scaled response (`Regression`).
    pub sigma_hat_rough: f64,
    /// Calibrated inverse-$\chi^2$ scale hyperparameter $\lambda$ (`Regression`).
    pub lambda: f64,
    /// `true` when `Regression` received a constant target ($y_{\max} == y_{\min}$).
    pub constant_y: bool,
    /// Unified `ArviZ`-compatible posterior inference container with unscaled `"sigma"`,
    /// `"f_mean"`, `"vip[0]"`..`"vip[p-1]"`, and original-scale pointwise `log_likelihood`.
    pub inference_data: InferenceData,
    /// Posterior mean variable inclusion proportions $\text{VIP}_j \in \[0, 1\]$ summing to $1$
    /// whenever trees contain splits.
    pub vip: Vec<f64>,
    /// Per-chain Metropolis–Hastings acceptance rate over post-warmup draws.
    pub accept_rate: Vec<f64>,
    /// Posterior mean fitted values on the training data (original scale for `Regression`,
    /// predicted probabilities for `Probit`).
    pub f_hat_train: Vec<f64>,
    /// Retained forests indexed as `[draw_index][tree_index]` where
    /// `draw_index = chain * n_draws + draw`.
    pub forests: Vec<Vec<BartTree>>,
    /// Retained unscaled noise standard deviations $\sigma_{\text{orig}}^{(s)}$ aligned with `forests`.
    pub sigma_draws: Vec<f64>,
}

/// Entry-point estimator for Chipman–George–McCulloch (2010) BART.
#[derive(Debug, Clone, Copy, Default)]
pub struct BartModel;

impl BartModel {
    /// Start a fluent [`BartConfigBuilder`].
    #[must_use]
    pub fn builder() -> BartConfigBuilder {
        BartConfig::builder()
    }

    /// Fit a BART regression or probit model via multi-chain Bayesian backfitting MCMC.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if hyperparameters are invalid, `x` or `y` is empty or
    /// non-finite, dimensions mismatch, or `Probit` receives non-binary targets.
    pub fn fit(x: MatRef<'_, f64>, y: &[f64], cfg: &BartConfig) -> SoResult<BartFit> {
        cfg.validate()?;
        validate_non_empty("y", y)?;
        validate_finite_slice("y", y)?;
        validate_finite_mat("x", x)?;
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 || p == 0 {
            return Err(SoError::InvalidInput(format!(
                "bart: design matrix must have non-zero rows and columns, got ({n}, {p})"
            )));
        }
        if n != y.len() {
            return Err(SoError::DimensionMismatch {
                context: "bart: x rows vs y length".to_owned(),
                expected: n,
                actual: y.len(),
            });
        }

        // Build cutpoint grid & compact column-major quantized design matrix (`u8` when <= 254 cuts).
        let cutpoints = build_cutpoints(x, cfg.numcut);
        let x_bin = QuantizedX::from_mat(x, &cutpoints);

        match cfg.kind {
            BartKind::Regression => fit_regression(x, &x_bin, &cutpoints, y, cfg),
            BartKind::Probit => fit_probit(&x_bin, &cutpoints, y, cfg),
        }
    }
}

impl BartFit {
    /// Evaluate posterior mean predictions on `x_new` without requiring an RNG.
    ///
    /// Returns $\mathbb{E}\[f(x_*) \mid y\]$ on the original scale for `Regression`,
    /// or $\mathbb{E}\[\Phi(f_0 + f(x_*)) \mid y\]$ for `Probit`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] on invalid `x_new`.
    pub fn predict_mean(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        self.validate_x_new(x_new)?;
        let n_new = x_new.nrows();
        if n_new == 0 {
            return Ok(Vec::new());
        }
        if self.constant_y {
            return Ok(vec![self.y_shift; n_new]);
        }
        let n_total = self.forests.len();
        let inv_s = 1.0 / (n_total as f64);
        let mut out = vec![0.0_f64; n_new];
        for (i, slot) in out.iter_mut().enumerate() {
            let mut acc = NeumaierSum::new();
            for forest in &self.forests {
                let mut f_sum = 0.0_f64;
                for tree in forest {
                    f_sum += tree.eval_row(x_new, i, &self.cutpoints);
                }
                let val = match self.kind {
                    BartKind::Regression => self.y_shift + self.y_scale * f_sum,
                    BartKind::Probit => norm_cdf(self.y_shift + f_sum),
                };
                acc.add(val);
            }
            *slot = acc.sum() * inv_s;
        }
        Ok(out)
    }

    /// Evaluate all retained posterior predictive draws on `x_new`, returning a matrix of
    /// shape `(n_chains * n_draws, x_new.nrows())`.
    ///
    /// Entry `(s, i)` holds the $s$-th posterior draw of $f^{(s)}(x_{*,i})$ on the original
    /// response scale (`Regression`) or $\Phi(f_0 + f^{(s)}(x_{*,i}))$ (`Probit`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] on invalid `x_new`.
    pub fn predict_draws(&self, x_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        self.validate_x_new(x_new)?;
        let n_new = x_new.nrows();
        let n_total = self.forests.len();
        let mut draws = Mat::<f64>::zeros(n_total, n_new);
        if self.constant_y {
            for i in 0..n_new {
                for s in 0..n_total {
                    draws[(s, i)] = self.y_shift;
                }
            }
            return Ok(draws);
        }
        for (s, forest) in self.forests.iter().enumerate() {
            for i in 0..n_new {
                let mut f_sum = 0.0_f64;
                for tree in forest {
                    f_sum += tree.eval_row(x_new, i, &self.cutpoints);
                }
                draws[(s, i)] = match self.kind {
                    BartKind::Regression => self.y_shift + self.y_scale * f_sum,
                    BartKind::Probit => norm_cdf(self.y_shift + f_sum),
                };
            }
        }
        Ok(draws)
    }

    /// Compute posterior predictive means, standard deviations, $1 - \alpha$ credible intervals,
    /// and $1 - \alpha$ posterior predictive intervals for `x_new`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x_new` has wrong column count or non-finite entries, or if
    /// `alpha` is outside `(0, 1)`.
    pub fn predict(
        &self,
        x_new: MatRef<'_, f64>,
        alpha: f64,
        rng: &mut SoRng,
    ) -> SoResult<BartPrediction> {
        self.validate_x_new(x_new)?;
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "bart predict: alpha must lie strictly in (0, 1), got {alpha}"
            )));
        }
        let prob = 1.0 - alpha;
        let n_new = x_new.nrows();
        if n_new == 0 {
            return Ok(BartPrediction {
                mean: Vec::new(),
                latent_mean: Vec::new(),
                sd: Vec::new(),
                credible_lower: Vec::new(),
                credible_upper: Vec::new(),
                pred_lower: Vec::new(),
                pred_upper: Vec::new(),
                alpha,
            });
        }
        if self.constant_y {
            return Ok(BartPrediction {
                mean: vec![self.y_shift; n_new],
                latent_mean: vec![self.y_shift; n_new],
                sd: vec![0.0; n_new],
                credible_lower: vec![self.y_shift; n_new],
                credible_upper: vec![self.y_shift; n_new],
                pred_lower: vec![self.y_shift; n_new],
                pred_upper: vec![self.y_shift; n_new],
                alpha,
            });
        }

        let n_total = self.forests.len();
        let inv_s = 1.0 / (n_total as f64);
        let mut mean = Vec::with_capacity(n_new);
        let mut latent_mean = Vec::with_capacity(n_new);
        let mut sd = Vec::with_capacity(n_new);
        let mut credible_lower = Vec::with_capacity(n_new);
        let mut credible_upper = Vec::with_capacity(n_new);
        let mut pred_lower = Vec::with_capacity(n_new);
        let mut pred_upper = Vec::with_capacity(n_new);

        let mut f_samples = vec![0.0_f64; n_total];
        let mut y_samples = vec![0.0_f64; n_total];

        for i in 0..n_new {
            let mut sum_val = NeumaierSum::new();
            let mut sum_lat = NeumaierSum::new();
            for (s, forest) in self.forests.iter().enumerate() {
                let mut f_sum = 0.0_f64;
                for tree in forest {
                    f_sum += tree.eval_row(x_new, i, &self.cutpoints);
                }
                match self.kind {
                    BartKind::Regression => {
                        let f_orig = self.y_shift + self.y_scale * f_sum;
                        f_samples[s] = f_orig;
                        y_samples[s] = f_orig + self.sigma_draws[s] * rng.standard_normal();
                        sum_val.add(f_orig);
                        sum_lat.add(f_orig);
                    }
                    BartKind::Probit => {
                        let lat = self.y_shift + f_sum;
                        let p_val = norm_cdf(lat);
                        f_samples[s] = p_val;
                        y_samples[s] = p_val;
                        sum_val.add(p_val);
                        sum_lat.add(lat);
                    }
                }
            }
            let mu_val = sum_val.sum() * inv_s;
            let mu_lat = sum_lat.sum() * inv_s;
            let mut ss = NeumaierSum::new();
            for &v in &f_samples {
                let d = v - mu_val;
                ss.add(d * d);
            }
            let denom = (n_total.saturating_sub(1).max(1)) as f64;
            let sd_i = (ss.sum() / denom).max(0.0).sqrt();

            let (c_lo, c_hi) = eti(&f_samples, prob)?;
            let (p_lo, p_hi) = match self.kind {
                BartKind::Regression => eti(&y_samples, prob)?,
                BartKind::Probit => (c_lo, c_hi),
            };

            mean.push(mu_val);
            latent_mean.push(mu_lat);
            sd.push(sd_i);
            credible_lower.push(c_lo);
            credible_upper.push(c_hi);
            pred_lower.push(p_lo);
            pred_upper.push(p_hi);
        }

        Ok(BartPrediction {
            mean,
            latent_mean,
            sd,
            credible_lower,
            credible_upper,
            pred_lower,
            pred_upper,
            alpha,
        })
    }

    fn validate_x_new(&self, x_new: MatRef<'_, f64>) -> SoResult<()> {
        validate_finite_mat("x_new", x_new)?;
        if x_new.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "bart predict: x_new feature count".to_owned(),
                expected: self.n_features,
                actual: x_new.ncols(),
            });
        }
        Ok(())
    }
}

impl Predictable<MatRef<'_, f64>> for BartFit {
    type Output = BartPrediction;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        let mut rng = SoRng::seed(self.config.seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
        Self::predict(self, *input, 0.05, &mut rng)
    }
}

// =============================================================================
// Cutpoint Grid & Compact L1-Resident Quantized Design Matrix
// =============================================================================

fn build_cutpoints(x: MatRef<'_, f64>, numcut: usize) -> Vec<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let mut grid = Vec::with_capacity(p);
    let mut col_vals = vec![0.0_f64; n];
    for j in 0..p {
        for (i, slot) in col_vals.iter_mut().enumerate() {
            *slot = x[(i, j)];
        }
        col_vals.sort_by(f64::total_cmp);
        let mut uniq = Vec::with_capacity(n);
        for &v in &col_vals {
            if uniq.last().is_none_or(|&prev: &f64| v > prev) {
                uniq.push(v);
            }
        }
        let m = uniq.len();
        if m <= 1 {
            grid.push(Vec::new());
            continue;
        }
        let max_cuts = numcut.min(u16::MAX as usize - 1);
        let mut cuts = Vec::with_capacity((m - 1).min(max_cuts));
        if m - 1 <= max_cuts {
            for idx in 0..(m - 1) {
                let mid = uniq[idx].midpoint(uniq[idx + 1]);
                if cuts.last().is_none_or(|&prev: &f64| mid > prev) {
                    cuts.push(mid);
                }
            }
        } else {
            for r in 1..=max_cuts {
                let frac = (r as f64) / ((max_cuts + 1) as f64);
                let pos = (frac * ((m - 1) as f64)).floor() as usize;
                let idx = pos.min(m - 2);
                let mid = uniq[idx].midpoint(uniq[idx + 1]);
                if cuts.last().is_none_or(|&prev: &f64| mid > prev) {
                    cuts.push(mid);
                }
            }
        }
        grid.push(cuts);
    }
    grid
}

/// Column-major quantized covariate bins (`U8` when max cutpoints `<= 254`, else `U16`).
///
/// Satisfies `x[(i, j)] <= cutpoints[j][c]` if and only if `bin(j, i) <= c`.
enum QuantizedX {
    U8 { data: Vec<u8>, n: usize },
    U16 { data: Vec<u16>, n: usize },
}

impl QuantizedX {
    fn from_mat(x: MatRef<'_, f64>, cutpoints: &[Vec<f64>]) -> Self {
        let n = x.nrows();
        let p = x.ncols();
        let max_cuts = cutpoints.iter().map(Vec::len).max().unwrap_or(0);
        if max_cuts <= 254 {
            let mut data = vec![0_u8; n * p];
            for (j, cuts) in cutpoints.iter().enumerate() {
                if cuts.is_empty() {
                    continue;
                }
                let col = &mut data[j * n..(j + 1) * n];
                for (i, slot) in col.iter_mut().enumerate() {
                    let val = x[(i, j)];
                    *slot = cuts.partition_point(|&c| c < val) as u8;
                }
            }
            Self::U8 { data, n }
        } else {
            let mut data = vec![0_u16; n * p];
            for (j, cuts) in cutpoints.iter().enumerate() {
                if cuts.is_empty() {
                    continue;
                }
                let col = &mut data[j * n..(j + 1) * n];
                for (i, slot) in col.iter_mut().enumerate() {
                    let val = x[(i, j)];
                    *slot = cuts.partition_point(|&c| c < val) as u16;
                }
            }
            Self::U16 { data, n }
        }
    }

    #[inline]
    fn get(&self, var: usize, row: usize) -> u16 {
        match self {
            Self::U8 { data, n } => u16::from(data[var * (*n) + row]),
            Self::U16 { data, n } => data[var * (*n) + row],
        }
    }

    /// Accumulate `(n_left, sum_left, n_right, sum_right)` for all observations whose
    /// `leaf_idx[i] == target_leaf` under split `(var, cut)`.
    #[inline]
    fn split_leaf_stats(
        &self,
        var: usize,
        cut: u16,
        target_leaf: u16,
        leaf_idx: &[u16],
        residuals: &[f64],
    ) -> (usize, f64, usize, f64) {
        let mut n_l = 0usize;
        let mut s_l = 0.0_f64;
        let mut n_r = 0usize;
        let mut s_r = 0.0_f64;
        match self {
            Self::U8 { data, n } => {
                let col = &data[var * (*n)..(var + 1) * (*n)];
                let cut_u8 = cut as u8;
                for ((&lf, &bin), &r) in leaf_idx.iter().zip(col.iter()).zip(residuals.iter()) {
                    if lf == target_leaf {
                        if bin <= cut_u8 {
                            n_l += 1;
                            s_l += r;
                        } else {
                            n_r += 1;
                            s_r += r;
                        }
                    }
                }
            }
            Self::U16 { data, n } => {
                let col = &data[var * (*n)..(var + 1) * (*n)];
                for ((&lf, &bin), &r) in leaf_idx.iter().zip(col.iter()).zip(residuals.iter()) {
                    if lf == target_leaf {
                        if bin <= cut {
                            n_l += 1;
                            s_l += r;
                        } else {
                            n_r += 1;
                            s_r += r;
                        }
                    }
                }
            }
        }
        (n_l, s_l, n_r, s_r)
    }

    /// Reassign observations in `target_leaf` to `left_leaf` or `right_leaf`.
    #[inline]
    fn apply_leaf_split(
        &self,
        var: usize,
        cut: u16,
        target_leaf: u16,
        left_leaf: u16,
        right_leaf: u16,
        leaf_idx: &mut [u16],
    ) {
        match self {
            Self::U8 { data, n } => {
                let col = &data[var * (*n)..(var + 1) * (*n)];
                let cut_u8 = cut as u8;
                for (lf, &bin) in leaf_idx.iter_mut().zip(col.iter()) {
                    if *lf == target_leaf {
                        *lf = if bin <= cut_u8 { left_leaf } else { right_leaf };
                    }
                }
            }
            Self::U16 { data, n } => {
                let col = &data[var * (*n)..(var + 1) * (*n)];
                for (lf, &bin) in leaf_idx.iter_mut().zip(col.iter()) {
                    if *lf == target_leaf {
                        *lf = if bin <= cut { left_leaf } else { right_leaf };
                    }
                }
            }
        }
    }

    /// Accumulate `(n_left, sum_left, n_right, sum_right)` for all observations currently in
    /// either `left_leaf` or `right_leaf` under a new nog split `(var, cut)`.
    #[inline]
    fn split_nog_stats(
        &self,
        var: usize,
        cut: u16,
        left_leaf: u16,
        right_leaf: u16,
        leaf_idx: &[u16],
        residuals: &[f64],
    ) -> (usize, f64, usize, f64) {
        let mut n_l = 0usize;
        let mut s_l = 0.0_f64;
        let mut n_r = 0usize;
        let mut s_r = 0.0_f64;
        match self {
            Self::U8 { data, n } => {
                let col = &data[var * (*n)..(var + 1) * (*n)];
                let cut_u8 = cut as u8;
                for ((&lf, &bin), &r) in leaf_idx.iter().zip(col.iter()).zip(residuals.iter()) {
                    if lf == left_leaf || lf == right_leaf {
                        if bin <= cut_u8 {
                            n_l += 1;
                            s_l += r;
                        } else {
                            n_r += 1;
                            s_r += r;
                        }
                    }
                }
            }
            Self::U16 { data, n } => {
                let col = &data[var * (*n)..(var + 1) * (*n)];
                for ((&lf, &bin), &r) in leaf_idx.iter().zip(col.iter()).zip(residuals.iter()) {
                    if lf == left_leaf || lf == right_leaf {
                        if bin <= cut {
                            n_l += 1;
                            s_l += r;
                        } else {
                            n_r += 1;
                            s_r += r;
                        }
                    }
                }
            }
        }
        (n_l, s_l, n_r, s_r)
    }

    /// Reassign observations in `left_leaf | right_leaf` under a new nog split `(var, cut)`.
    #[inline]
    fn apply_nog_split(
        &self,
        var: usize,
        cut: u16,
        left_leaf: u16,
        right_leaf: u16,
        leaf_idx: &mut [u16],
    ) {
        match self {
            Self::U8 { data, n } => {
                let col = &data[var * (*n)..(var + 1) * (*n)];
                let cut_u8 = cut as u8;
                for (lf, &bin) in leaf_idx.iter_mut().zip(col.iter()) {
                    if *lf == left_leaf || *lf == right_leaf {
                        *lf = if bin <= cut_u8 { left_leaf } else { right_leaf };
                    }
                }
            }
            Self::U16 { data, n } => {
                let col = &data[var * (*n)..(var + 1) * (*n)];
                for (lf, &bin) in leaf_idx.iter_mut().zip(col.iter()) {
                    if *lf == left_leaf || *lf == right_leaf {
                        *lf = if bin <= cut { left_leaf } else { right_leaf };
                    }
                }
            }
        }
    }
}

// =============================================================================
// Internal Copy-able Tree Arena & Zero-Allocation Exact MH Machinery
// =============================================================================

const NO_PARENT: u16 = u16::MAX;

#[derive(Debug, Clone, Copy)]
struct WorkNode {
    parent: u16,
    is_left_child: bool,
    depth: u16,
    is_leaf: bool,
    var: u32,
    cut: u16,
    left: u16,
    right: u16,
    mu: f64,
}

#[derive(Debug, Clone)]
struct WorkTree {
    nodes: Vec<WorkNode>,
}

impl WorkTree {
    fn single_root() -> Self {
        let mut nodes = Vec::with_capacity(8);
        nodes.push(WorkNode {
            parent: NO_PARENT,
            is_left_child: false,
            depth: 0,
            is_leaf: true,
            var: 0,
            cut: 0,
            left: 0,
            right: 0,
            mu: 0.0,
        });
        Self { nodes }
    }

    fn to_bart_tree(&self) -> BartTree {
        let nodes = self
            .nodes
            .iter()
            .map(|nd| BartNode {
                is_leaf: nd.is_leaf,
                var: nd.var,
                cut: nd.cut,
                left: u32::from(nd.left),
                right: u32::from(nd.right),
                mu: nd.mu,
            })
            .collect();
        BartTree { nodes }
    }
}

/// Valid cutpoint interval `[lo, hi)` for feature `var` at `node_idx` imposed strictly by
/// the ancestral split rules above `node_idx`.
#[inline]
fn box_bounds(
    nodes: &[WorkNode],
    node_idx: usize,
    var: usize,
    n_cuts_var: usize,
) -> (usize, usize) {
    let mut lo = 0usize;
    let mut hi = n_cuts_var;
    let mut cur = node_idx;
    while nodes[cur].parent != NO_PARENT {
        let parent_idx = nodes[cur].parent as usize;
        let parent = &nodes[parent_idx];
        if parent.var as usize == var {
            let c = parent.cut as usize;
            if nodes[cur].is_left_child {
                hi = hi.min(c);
            } else {
                lo = lo.max(c + 1);
            }
        }
        cur = parent_idx;
    }
    if lo > hi { (hi, hi) } else { (lo, hi) }
}

/// Exact count of features with at least 1 valid cutpoint in `node_idx`'s ancestral box.
///
/// Runs in $O(\text{depth}^2)$ (typically 1–4 ops) instead of $O(p \cdot \text{depth})$
/// because only features appearing on the ancestral path can have tightened cutpoints.
#[inline]
fn p_avail_fast(
    nodes: &[WorkNode],
    node_idx: usize,
    n_cuts: &[usize],
    n_nonempty_features: usize,
) -> usize {
    if nodes[node_idx].parent == NO_PARENT {
        return n_nonempty_features;
    }
    // Collect distinct ancestor variables on stack (up to 32; fallback for ultra-deep trees).
    let mut seen = [0_u32; 32];
    let mut n_seen = 0usize;
    let mut cur = node_idx;
    while nodes[cur].parent != NO_PARENT {
        let p_idx = nodes[cur].parent as usize;
        let v = nodes[p_idx].var;
        let mut dup = false;
        for &s in &seen[..n_seen] {
            if s == v {
                dup = true;
                break;
            }
        }
        if !dup {
            if n_seen < 32 {
                seen[n_seen] = v;
                n_seen += 1;
            } else {
                return p_avail_full(nodes, node_idx, n_cuts);
            }
        }
        cur = p_idx;
    }
    let mut count = n_nonempty_features;
    for &v in &seen[..n_seen] {
        let vj = v as usize;
        let nc = n_cuts[vj];
        if nc > 0 {
            let (lo, hi) = box_bounds(nodes, node_idx, vj, nc);
            if hi <= lo {
                count = count.saturating_sub(1);
            }
        }
    }
    count
}

fn p_avail_full(nodes: &[WorkNode], node_idx: usize, n_cuts: &[usize]) -> usize {
    let mut count = 0usize;
    for (j, &nc) in n_cuts.iter().enumerate() {
        if nc == 0 {
            continue;
        }
        let (lo, hi) = box_bounds(nodes, node_idx, j, nc);
        if hi > lo {
            count += 1;
        }
    }
    count
}

/// Precomputed depth-based split probabilities $\alpha (1 + d)^{-\beta}$.
struct DepthPriorCache {
    p_split_table: [f64; 64],
    alpha: f64,
    beta: f64,
}

impl DepthPriorCache {
    fn new(alpha: f64, beta: f64) -> Self {
        let mut p_split_table = [0.0_f64; 64];
        for (d, slot) in p_split_table.iter_mut().enumerate() {
            *slot = alpha * (1.0 + d as f64).powf(-beta);
        }
        Self {
            p_split_table,
            alpha,
            beta,
        }
    }

    #[inline]
    fn p_split_at_depth(&self, depth: usize, p_avail: usize) -> f64 {
        if p_avail == 0 {
            0.0
        } else if depth < 64 {
            self.p_split_table[depth]
        } else {
            self.alpha * (1.0 + depth as f64).powf(-self.beta)
        }
    }
}

/// Verify every internal node inside the subtree rooted at `root_idx` obeys its
/// ancestral box constraints (`lo <= cut < hi`), reusing `stack`.
fn subtree_rules_valid(
    nodes: &[WorkNode],
    root_idx: usize,
    n_cuts: &[usize],
    stack: &mut Vec<usize>,
) -> bool {
    stack.clear();
    stack.push(root_idx);
    while let Some(u) = stack.pop() {
        let nd = &nodes[u];
        if !nd.is_leaf {
            let var = nd.var as usize;
            let (lo, hi) = box_bounds(nodes, u, var, n_cuts[var]);
            let c = nd.cut as usize;
            if c < lo || c >= hi {
                return false;
            }
            stack.push(nd.left as usize);
            stack.push(nd.right as usize);
        }
    }
    true
}

/// Exact subtree log-prior $\ln p_{\text{sub}}(\eta; T)$, reusing `stack`.
fn subtree_log_prior(
    nodes: &[WorkNode],
    root_idx: usize,
    n_cuts: &[usize],
    n_nonempty: usize,
    prior: &DepthPriorCache,
    stack: &mut Vec<usize>,
) -> f64 {
    let mut lp = 0.0_f64;
    stack.clear();
    stack.push(root_idx);
    while let Some(u) = stack.pop() {
        let nd = &nodes[u];
        let p_av = p_avail_fast(nodes, u, n_cuts, n_nonempty);
        let p_sp = prior.p_split_at_depth(nd.depth as usize, p_av);
        if nd.is_leaf {
            lp += (1.0 - p_sp).ln();
        } else {
            let var = nd.var as usize;
            let (lo, hi) = box_bounds(nodes, u, var, n_cuts[var]);
            let nc = hi.saturating_sub(lo);
            if p_av == 0 || nc == 0 || p_sp <= 0.0 {
                return f64::NEG_INFINITY;
            }
            lp += p_sp.ln() - (p_av as f64).ln() - (nc as f64).ln();
            stack.push(nd.left as usize);
            stack.push(nd.right as usize);
        }
    }
    lp
}

const BASE_MOVE_WEIGHTS: [f64; 4] = [0.25, 0.25, 0.40, 0.10];

/// Boundary-exact move probabilities `[q(GROW), q(PRUNE), q(CHANGE), q(SWAP)]` from counts.
#[inline]
fn move_probs_from_counts(b_spl: usize, w2: usize, n_int: usize, n_swap: usize) -> [f64; 4] {
    let avail = [b_spl > 0, w2 > 0, n_int > 0, n_swap > 0];
    let mut total = 0.0_f64;
    let mut w = [0.0_f64; 4];
    for i in 0..4 {
        if avail[i] {
            w[i] = BASE_MOVE_WEIGHTS[i];
            total += w[i];
        }
    }
    if total > 0.0 {
        let inv_tot = 1.0 / total;
        for slot in &mut w {
            *slot *= inv_tot;
        }
    }
    w
}

struct MoveSets {
    splittable_leaves: Vec<usize>,
    nog_nodes: Vec<usize>,
    internal_nodes: Vec<usize>,
    swap_pairs: Vec<(usize, usize)>,
}

impl MoveSets {
    fn new() -> Self {
        Self {
            splittable_leaves: Vec::with_capacity(16),
            nog_nodes: Vec::with_capacity(8),
            internal_nodes: Vec::with_capacity(16),
            swap_pairs: Vec::with_capacity(16),
        }
    }

    fn populate(&mut self, nodes: &[WorkNode], n_cuts: &[usize], n_nonempty: usize) {
        self.splittable_leaves.clear();
        self.nog_nodes.clear();
        self.internal_nodes.clear();
        self.swap_pairs.clear();

        for (idx, nd) in nodes.iter().enumerate() {
            if nd.is_leaf {
                if p_avail_fast(nodes, idx, n_cuts, n_nonempty) >= 1 {
                    self.splittable_leaves.push(idx);
                }
            } else {
                self.internal_nodes.push(idx);
                let l_idx = nd.left as usize;
                let r_idx = nd.right as usize;
                let l_leaf = nodes[l_idx].is_leaf;
                let r_leaf = nodes[r_idx].is_leaf;
                if l_leaf && r_leaf {
                    self.nog_nodes.push(idx);
                } else {
                    if !l_leaf {
                        self.swap_pairs.push((idx, l_idx));
                    }
                    if !r_leaf {
                        self.swap_pairs.push((idx, r_idx));
                    }
                }
            }
        }
    }

    #[inline]
    fn move_probs(&self) -> [f64; 4] {
        move_probs_from_counts(
            self.splittable_leaves.len(),
            self.nog_nodes.len(),
            self.internal_nodes.len(),
            self.swap_pairs.len(),
        )
    }
}

/// Exact single-leaf contribution to marginalized tree log-likelihood.
#[inline]
fn leaf_marg_ll(n_l: usize, s_l: f64, sigma2: f64, sigma_mu2: f64, inv_2sigma2: f64) -> f64 {
    let nf = n_l as f64;
    let denom = sigma2 + nf * sigma_mu2;
    -0.5 * (denom / sigma2).ln() + (sigma_mu2 * s_l * s_l * inv_2sigma2) / denom
}

/// Draw `(var, cut, lo, hi)` uniformly from `node_idx`'s ancestral box availability,
/// reusing `avail_vars` with zero allocations.
#[inline]
fn sample_box_rule(
    nodes: &[WorkNode],
    node_idx: usize,
    n_cuts: &[usize],
    avail_vars: &mut Vec<(usize, usize, usize)>,
    rng: &mut SoRng,
) -> Option<(usize, u16, usize, usize)> {
    avail_vars.clear();
    for (j, &nc) in n_cuts.iter().enumerate() {
        if nc == 0 {
            continue;
        }
        let (lo, hi) = box_bounds(nodes, node_idx, j, nc);
        if hi > lo {
            avail_vars.push((j, lo, hi));
        }
    }
    if avail_vars.is_empty() {
        return None;
    }
    let pick = rng.gen_range_usize(avail_vars.len()).ok()?;
    let (var, lo, hi) = avail_vars[pick];
    let offset = rng.gen_range_usize(hi - lo).ok()?;
    Some((var, (lo + offset) as u16, lo, hi))
}

struct MhContext<'a> {
    x_bin: &'a QuantizedX,
    n_cuts: &'a [usize],
    n_nonempty: usize,
    n: usize,
    residuals: &'a [f64],
    sigma2: f64,
    inv_2sigma2: f64,
    sigma_mu2: f64,
    prior: &'a DepthPriorCache,
    min_leaf_obs: usize,
}

struct TreeWorkspace {
    counts: Vec<usize>,
    sums: Vec<f64>,
    counts_prop: Vec<usize>,
    sums_prop: Vec<f64>,
    leaf_prop: Vec<u16>,
    sets_cur: MoveSets,
    sets_prop: MoveSets,
    avail_vars: Vec<(usize, usize, usize)>,
    stack: Vec<usize>,
    prop_nodes: Vec<WorkNode>,
    remap: Vec<u16>,
    in_sub: Vec<bool>,
}

impl TreeWorkspace {
    fn new(n: usize) -> Self {
        Self {
            counts: Vec::with_capacity(32),
            sums: Vec::with_capacity(32),
            counts_prop: Vec::with_capacity(32),
            sums_prop: Vec::with_capacity(32),
            leaf_prop: vec![0_u16; n],
            sets_cur: MoveSets::new(),
            sets_prop: MoveSets::new(),
            avail_vars: Vec::with_capacity(32),
            stack: Vec::with_capacity(32),
            prop_nodes: Vec::with_capacity(32),
            remap: Vec::with_capacity(32),
            in_sub: Vec::with_capacity(32),
        }
    }
}

/// Perform one zero-allocation exact MH tree update + conjugate Normal leaf draw for `tree`,
/// keeping `leaf_idx` synchronized with `tree.nodes` at all times.
fn update_single_tree(
    tree: &mut WorkTree,
    leaf_idx: &mut [u16],
    ctx: &MhContext<'_>,
    ws: &mut TreeWorkspace,
    rng: &mut SoRng,
) -> bool {
    ws.sets_cur
        .populate(&tree.nodes, ctx.n_cuts, ctx.n_nonempty);
    let q_cur = ws.sets_cur.move_probs();
    let q_sum = q_cur[0] + q_cur[1] + q_cur[2] + q_cur[3];

    let mut accepted = false;
    if q_sum > 0.0 {
        let u_move = rng.next_f64();
        let move_idx = if u_move < q_cur[0] {
            0usize
        } else if u_move < q_cur[0] + q_cur[1] {
            1usize
        } else if u_move < q_cur[0] + q_cur[1] + q_cur[2] {
            2usize
        } else {
            3usize
        };

        accepted = match move_idx {
            0 => try_grow(tree, leaf_idx, q_cur[0], ctx, ws, rng),
            1 => try_prune(tree, leaf_idx, q_cur[1], ctx, ws, rng),
            2 => try_change(tree, leaf_idx, q_cur[2], ctx, ws, rng),
            _ => try_swap(tree, leaf_idx, q_cur[3], ctx, ws, rng),
        };
    }

    // Conjugate Normal posterior draw for every leaf parameter mu_{m,l}.
    for (idx, nd) in tree.nodes.iter_mut().enumerate() {
        if !nd.is_leaf {
            continue;
        }
        let n_l = ws.counts[idx] as f64;
        let s_l = ws.sums[idx];
        let denom = ctx.sigma2 + n_l * ctx.sigma_mu2;
        let post_mean = (ctx.sigma_mu2 * s_l) / denom;
        let post_sd = ((ctx.sigma2 * ctx.sigma_mu2) / denom).max(0.0).sqrt();
        nd.mu = post_mean + post_sd * rng.standard_normal();
    }

    accepted
}

/// Incremental zero-allocation `GROW` move touching ONLY observations inside leaf `eta`.
fn try_grow(
    tree: &mut WorkTree,
    leaf_idx: &mut [u16],
    q_grow_cur: f64,
    ctx: &MhContext<'_>,
    ws: &mut TreeWorkspace,
    rng: &mut SoRng,
) -> bool {
    let b_spl_cur = ws.sets_cur.splittable_leaves.len();
    if b_spl_cur == 0 || q_grow_cur <= 0.0 || tree.nodes.len() + 2 >= u16::MAX as usize {
        return false;
    }
    let Ok(pick) = rng.gen_range_usize(b_spl_cur) else {
        return false;
    };
    let eta = ws.sets_cur.splittable_leaves[pick];

    // Sample rule from eta's ancestral box (strictly independent of observation counts).
    let Some((var, cut, lo, hi)) =
        sample_box_rule(&tree.nodes, eta, ctx.n_cuts, &mut ws.avail_vars, rng)
    else {
        return false;
    };
    let p_av_eta = ws.avail_vars.len();

    // Early reject on min_leaf_obs before computing logs or touching tree structure!
    let (n_l, s_l, n_r, s_r) =
        ctx.x_bin
            .split_leaf_stats(var, cut, eta as u16, leaf_idx, ctx.residuals);
    if n_l < ctx.min_leaf_obs || n_r < ctx.min_leaf_obs {
        return false;
    }

    let d_eta = tree.nodes[eta].depth as usize;
    let p_sp_eta = ctx.prior.p_split_at_depth(d_eta, p_av_eta);
    if p_sp_eta <= 0.0 || p_sp_eta >= 1.0 {
        return false;
    }

    // Exact O(1) child box availability and T* move counts!
    let p_av_l = p_av_eta - usize::from(cut as usize == lo);
    let p_av_r = p_av_eta - usize::from(cut as usize + 1 == hi);
    let p_sp_l = ctx.prior.p_split_at_depth(d_eta + 1, p_av_l);
    let p_sp_r = ctx.prior.p_split_at_depth(d_eta + 1, p_av_r);

    let b_spl_prop = b_spl_cur - 1 + usize::from(p_av_l >= 1) + usize::from(p_av_r >= 1);
    let par = tree.nodes[eta].parent;
    let par_was_nog = if par != NO_PARENT {
        let p_nd = &tree.nodes[par as usize];
        let sib = if tree.nodes[eta].is_left_child {
            p_nd.right as usize
        } else {
            p_nd.left as usize
        };
        tree.nodes[sib].is_leaf
    } else {
        false
    };
    let w2_prop = ws.sets_cur.nog_nodes.len() + 1 - usize::from(par_was_nog);
    let n_int_prop = ws.sets_cur.internal_nodes.len() + 1;
    let n_swap_prop = ws.sets_cur.swap_pairs.len() + usize::from(par != NO_PARENT);
    let q_prop = move_probs_from_counts(b_spl_prop, w2_prop, n_int_prop, n_swap_prop);
    if w2_prop == 0 || q_prop[1] <= 0.0 {
        return false;
    }

    let delta_ll = leaf_marg_ll(n_l, s_l, ctx.sigma2, ctx.sigma_mu2, ctx.inv_2sigma2)
        + leaf_marg_ll(n_r, s_r, ctx.sigma2, ctx.sigma_mu2, ctx.inv_2sigma2)
        - leaf_marg_ll(
            ws.counts[eta],
            ws.sums[eta],
            ctx.sigma2,
            ctx.sigma_mu2,
            ctx.inv_2sigma2,
        );
    let log_prior_ratio = ((p_sp_eta * (1.0 - p_sp_l) * (1.0 - p_sp_r)) / (1.0 - p_sp_eta)).ln();
    let log_trans_ratio = ((q_prop[1] * (b_spl_cur as f64)) / (q_grow_cur * (w2_prop as f64))).ln();
    let log_alpha = delta_ll + log_prior_ratio + log_trans_ratio;

    if log_alpha.is_finite() && (log_alpha >= 0.0 || rng.next_f64_open01().ln() < log_alpha) {
        let left_idx = tree.nodes.len();
        let right_idx = left_idx + 1;
        let child_depth = (d_eta + 1) as u16;
        tree.nodes[eta].is_leaf = false;
        tree.nodes[eta].var = var as u32;
        tree.nodes[eta].cut = cut;
        tree.nodes[eta].left = left_idx as u16;
        tree.nodes[eta].right = right_idx as u16;
        tree.nodes.push(WorkNode {
            parent: eta as u16,
            is_left_child: true,
            depth: child_depth,
            is_leaf: true,
            var: 0,
            cut: 0,
            left: 0,
            right: 0,
            mu: 0.0,
        });
        tree.nodes.push(WorkNode {
            parent: eta as u16,
            is_left_child: false,
            depth: child_depth,
            is_leaf: true,
            var: 0,
            cut: 0,
            left: 0,
            right: 0,
            mu: 0.0,
        });
        ws.counts[eta] = 0;
        ws.sums[eta] = 0.0;
        ws.counts.push(n_l);
        ws.counts.push(n_r);
        ws.sums.push(s_l);
        ws.sums.push(s_r);
        ctx.x_bin.apply_leaf_split(
            var,
            cut,
            eta as u16,
            left_idx as u16,
            right_idx as u16,
            leaf_idx,
        );
        true
    } else {
        false
    }
}

/// Exact $O(1)$-observation-work zero-allocation `PRUNE` move!
fn try_prune(
    tree: &mut WorkTree,
    leaf_idx: &mut [u16],
    q_prune_cur: f64,
    ctx: &MhContext<'_>,
    ws: &mut TreeWorkspace,
    rng: &mut SoRng,
) -> bool {
    let w2_cur = ws.sets_cur.nog_nodes.len();
    if w2_cur == 0 || q_prune_cur <= 0.0 {
        return false;
    }
    let Ok(pick) = rng.gen_range_usize(w2_cur) else {
        return false;
    };
    let eta = ws.sets_cur.nog_nodes[pick];
    let nd_eta = tree.nodes[eta];
    let eta_l = nd_eta.left as usize;
    let eta_r = nd_eta.right as usize;
    let var = nd_eta.var as usize;
    let cut = nd_eta.cut as usize;

    let p_av_eta = p_avail_fast(&tree.nodes, eta, ctx.n_cuts, ctx.n_nonempty);
    let d_eta = nd_eta.depth as usize;
    let p_sp_eta = ctx.prior.p_split_at_depth(d_eta, p_av_eta);
    if p_sp_eta <= 0.0 || p_sp_eta >= 1.0 {
        return false;
    }

    let (lo, hi) = box_bounds(&tree.nodes, eta, var, ctx.n_cuts[var]);
    let p_av_l = p_av_eta - usize::from(cut == lo);
    let p_av_r = p_av_eta - usize::from(cut + 1 == hi);
    let p_sp_l = ctx.prior.p_split_at_depth(d_eta + 1, p_av_l);
    let p_sp_r = ctx.prior.p_split_at_depth(d_eta + 1, p_av_r);

    let b_spl_prop =
        ws.sets_cur.splittable_leaves.len() - usize::from(p_av_l >= 1) - usize::from(p_av_r >= 1)
            + 1;
    let par = nd_eta.parent;
    let par_becomes_nog = if par != NO_PARENT {
        let p_nd = &tree.nodes[par as usize];
        let sib = if nd_eta.is_left_child {
            p_nd.right as usize
        } else {
            p_nd.left as usize
        };
        tree.nodes[sib].is_leaf
    } else {
        false
    };
    let w2_prop = w2_cur - 1 + usize::from(par_becomes_nog);
    let n_int_prop = ws.sets_cur.internal_nodes.len() - 1;
    let n_swap_prop = ws.sets_cur.swap_pairs.len() - usize::from(par != NO_PARENT);
    let q_prop = move_probs_from_counts(b_spl_prop, w2_prop, n_int_prop, n_swap_prop);
    if b_spl_prop == 0 || q_prop[0] <= 0.0 {
        return false;
    }

    let n_merged = ws.counts[eta_l] + ws.counts[eta_r];
    let s_merged = ws.sums[eta_l] + ws.sums[eta_r];
    let delta_ll = leaf_marg_ll(
        n_merged,
        s_merged,
        ctx.sigma2,
        ctx.sigma_mu2,
        ctx.inv_2sigma2,
    ) - leaf_marg_ll(
        ws.counts[eta_l],
        ws.sums[eta_l],
        ctx.sigma2,
        ctx.sigma_mu2,
        ctx.inv_2sigma2,
    ) - leaf_marg_ll(
        ws.counts[eta_r],
        ws.sums[eta_r],
        ctx.sigma2,
        ctx.sigma_mu2,
        ctx.inv_2sigma2,
    );
    let log_prior_ratio = -((p_sp_eta * (1.0 - p_sp_l) * (1.0 - p_sp_r)) / (1.0 - p_sp_eta)).ln();
    let log_trans_ratio =
        ((q_prop[0] * (w2_cur as f64)) / (q_prune_cur * (b_spl_prop as f64))).ln();
    let log_alpha = delta_ll + log_prior_ratio + log_trans_ratio;

    if log_alpha.is_finite() && (log_alpha >= 0.0 || rng.next_f64_open01().ln() < log_alpha) {
        let old_len = tree.nodes.len();
        ws.remap.clear();
        ws.remap.resize(old_len, 0);
        let mut next = 0_u16;
        for (old, slot) in ws.remap.iter_mut().enumerate() {
            if old != eta_l && old != eta_r {
                *slot = next;
                next += 1;
            }
        }
        let new_eta = ws.remap[eta];
        ws.remap[eta_l] = new_eta;
        ws.remap[eta_r] = new_eta;

        ws.prop_nodes.clear();
        ws.counts_prop.clear();
        ws.sums_prop.clear();
        for (old, nd) in tree.nodes.iter().enumerate() {
            if old == eta_l || old == eta_r {
                continue;
            }
            let parent = if nd.parent == NO_PARENT {
                NO_PARENT
            } else {
                ws.remap[nd.parent as usize]
            };
            if old == eta {
                ws.prop_nodes.push(WorkNode {
                    parent,
                    is_left_child: nd.is_left_child,
                    depth: nd.depth,
                    is_leaf: true,
                    var: 0,
                    cut: 0,
                    left: 0,
                    right: 0,
                    mu: 0.0,
                });
                ws.counts_prop.push(n_merged);
                ws.sums_prop.push(s_merged);
            } else {
                ws.prop_nodes.push(WorkNode {
                    parent,
                    is_left_child: nd.is_left_child,
                    depth: nd.depth,
                    is_leaf: nd.is_leaf,
                    var: nd.var,
                    cut: nd.cut,
                    left: if nd.is_leaf {
                        0
                    } else {
                        ws.remap[nd.left as usize]
                    },
                    right: if nd.is_leaf {
                        0
                    } else {
                        ws.remap[nd.right as usize]
                    },
                    mu: nd.mu,
                });
                ws.counts_prop.push(ws.counts[old]);
                ws.sums_prop.push(ws.sums[old]);
            }
        }
        std::mem::swap(&mut tree.nodes, &mut ws.prop_nodes);
        std::mem::swap(&mut ws.counts, &mut ws.counts_prop);
        std::mem::swap(&mut ws.sums, &mut ws.sums_prop);
        for slot in leaf_idx.iter_mut() {
            *slot = ws.remap[*slot as usize];
        }
        true
    } else {
        false
    }
}

/// Zero-allocation `CHANGE` move with an $O(n_\eta)$ nog-node fast path and subtree-scoped
/// general internal-node path.
fn try_change(
    tree: &mut WorkTree,
    leaf_idx: &mut [u16],
    q_change_cur: f64,
    ctx: &MhContext<'_>,
    ws: &mut TreeWorkspace,
    rng: &mut SoRng,
) -> bool {
    let n_int = ws.sets_cur.internal_nodes.len();
    if n_int == 0 || q_change_cur <= 0.0 {
        return false;
    }
    let Ok(pick) = rng.gen_range_usize(n_int) else {
        return false;
    };
    let eta = ws.sets_cur.internal_nodes[pick];
    let nd_eta = tree.nodes[eta];
    let old_var = nd_eta.var as usize;
    let old_cut = nd_eta.cut as usize;
    let (old_lo, old_hi) = box_bounds(&tree.nodes, eta, old_var, ctx.n_cuts[old_var]);
    let old_nc = old_hi.saturating_sub(old_lo);
    if old_nc == 0 {
        return false;
    }

    let Some((new_var, new_cut, new_lo, new_hi)) =
        sample_box_rule(&tree.nodes, eta, ctx.n_cuts, &mut ws.avail_vars, rng)
    else {
        return false;
    };
    let p_av_eta = ws.avail_vars.len();
    let new_nc = new_hi.saturating_sub(new_lo);
    if new_nc == 0 {
        return false;
    }

    let eta_l = nd_eta.left as usize;
    let eta_r = nd_eta.right as usize;

    // Fast path: nog node (both children are leaves — >80% of CHANGE proposals in BART!).
    if tree.nodes[eta_l].is_leaf && tree.nodes[eta_r].is_leaf {
        let (n_l, s_l, n_r, s_r) = ctx.x_bin.split_nog_stats(
            new_var,
            new_cut,
            eta_l as u16,
            eta_r as u16,
            leaf_idx,
            ctx.residuals,
        );
        if n_l < ctx.min_leaf_obs || n_r < ctx.min_leaf_obs {
            return false;
        }
        let child_depth = (nd_eta.depth + 1) as usize;
        let old_av_l = p_av_eta - usize::from(old_cut == old_lo);
        let old_av_r = p_av_eta - usize::from(old_cut + 1 == old_hi);
        let new_av_l = p_av_eta - usize::from(new_cut as usize == new_lo);
        let new_av_r = p_av_eta - usize::from(new_cut as usize + 1 == new_hi);

        let b_spl_prop = ws.sets_cur.splittable_leaves.len()
            - usize::from(old_av_l >= 1)
            - usize::from(old_av_r >= 1)
            + usize::from(new_av_l >= 1)
            + usize::from(new_av_r >= 1);
        let q_prop = move_probs_from_counts(
            b_spl_prop,
            ws.sets_cur.nog_nodes.len(),
            n_int,
            ws.sets_cur.swap_pairs.len(),
        );
        if q_prop[2] <= 0.0 {
            return false;
        }

        let old_p_l = ctx.prior.p_split_at_depth(child_depth, old_av_l);
        let old_p_r = ctx.prior.p_split_at_depth(child_depth, old_av_r);
        let new_p_l = ctx.prior.p_split_at_depth(child_depth, new_av_l);
        let new_p_r = ctx.prior.p_split_at_depth(child_depth, new_av_r);

        // Rule prior -ln(new_nc) cancels +ln(new_nc / old_nc) at eta identically!
        let log_prior_trans =
            (((1.0 - new_p_l) * (1.0 - new_p_r)) / ((1.0 - old_p_l) * (1.0 - old_p_r))).ln()
                + (q_prop[2] / q_change_cur).ln();
        let delta_ll = leaf_marg_ll(n_l, s_l, ctx.sigma2, ctx.sigma_mu2, ctx.inv_2sigma2)
            + leaf_marg_ll(n_r, s_r, ctx.sigma2, ctx.sigma_mu2, ctx.inv_2sigma2)
            - leaf_marg_ll(
                ws.counts[eta_l],
                ws.sums[eta_l],
                ctx.sigma2,
                ctx.sigma_mu2,
                ctx.inv_2sigma2,
            )
            - leaf_marg_ll(
                ws.counts[eta_r],
                ws.sums[eta_r],
                ctx.sigma2,
                ctx.sigma_mu2,
                ctx.inv_2sigma2,
            );
        let log_alpha = delta_ll + log_prior_trans;
        if log_alpha.is_finite() && (log_alpha >= 0.0 || rng.next_f64_open01().ln() < log_alpha) {
            tree.nodes[eta].var = new_var as u32;
            tree.nodes[eta].cut = new_cut;
            ws.counts[eta_l] = n_l;
            ws.sums[eta_l] = s_l;
            ws.counts[eta_r] = n_r;
            ws.sums[eta_r] = s_r;
            ctx.x_bin
                .apply_nog_split(new_var, new_cut, eta_l as u16, eta_r as u16, leaf_idx);
            return true;
        }
        return false;
    }

    // General internal node: copy nodes into reusable ws.prop_nodes, check descendant box rules,
    // and re-route ONLY observations inside subtree(eta).
    ws.prop_nodes.clear();
    ws.prop_nodes.extend_from_slice(&tree.nodes);
    ws.prop_nodes[eta].var = new_var as u32;
    ws.prop_nodes[eta].cut = new_cut;

    if !subtree_rules_valid(&ws.prop_nodes, eta, ctx.n_cuts, &mut ws.stack) {
        return false;
    }

    let Some(delta_ll) = reroute_subtree_and_delta_ll(&tree.nodes, eta, leaf_idx, ctx, ws) else {
        return false;
    };

    let lp_sub_cur = subtree_log_prior(
        &tree.nodes,
        eta,
        ctx.n_cuts,
        ctx.n_nonempty,
        ctx.prior,
        &mut ws.stack,
    );
    let lp_sub_prop = subtree_log_prior(
        &ws.prop_nodes,
        eta,
        ctx.n_cuts,
        ctx.n_nonempty,
        ctx.prior,
        &mut ws.stack,
    );
    if !lp_sub_cur.is_finite() || !lp_sub_prop.is_finite() {
        return false;
    }

    ws.sets_prop
        .populate(&ws.prop_nodes, ctx.n_cuts, ctx.n_nonempty);
    let q_prop = ws.sets_prop.move_probs();
    if q_prop[2] <= 0.0 {
        return false;
    }

    let log_alpha = delta_ll
        + (lp_sub_prop - lp_sub_cur)
        + ((new_nc as f64) / (old_nc as f64)).ln()
        + (q_prop[2] / q_change_cur).ln();
    if log_alpha.is_finite() && (log_alpha >= 0.0 || rng.next_f64_open01().ln() < log_alpha) {
        std::mem::swap(&mut tree.nodes, &mut ws.prop_nodes);
        commit_subtree_reroute(leaf_idx, ws);
        true
    } else {
        false
    }
}

/// Zero-allocation subtree-scoped `SWAP` move.
fn try_swap(
    tree: &mut WorkTree,
    leaf_idx: &mut [u16],
    q_swap_cur: f64,
    ctx: &MhContext<'_>,
    ws: &mut TreeWorkspace,
    rng: &mut SoRng,
) -> bool {
    let n_swap = ws.sets_cur.swap_pairs.len();
    if n_swap == 0 || q_swap_cur <= 0.0 {
        return false;
    }
    let Ok(pick) = rng.gen_range_usize(n_swap) else {
        return false;
    };
    let (eta, chi) = ws.sets_cur.swap_pairs[pick];

    ws.prop_nodes.clear();
    ws.prop_nodes.extend_from_slice(&tree.nodes);
    let eta_var = ws.prop_nodes[eta].var;
    let eta_cut = ws.prop_nodes[eta].cut;
    ws.prop_nodes[eta].var = ws.prop_nodes[chi].var;
    ws.prop_nodes[eta].cut = ws.prop_nodes[chi].cut;
    ws.prop_nodes[chi].var = eta_var;
    ws.prop_nodes[chi].cut = eta_cut;

    if !subtree_rules_valid(&ws.prop_nodes, eta, ctx.n_cuts, &mut ws.stack) {
        return false;
    }

    let Some(delta_ll) = reroute_subtree_and_delta_ll(&tree.nodes, eta, leaf_idx, ctx, ws) else {
        return false;
    };

    let lp_sub_cur = subtree_log_prior(
        &tree.nodes,
        eta,
        ctx.n_cuts,
        ctx.n_nonempty,
        ctx.prior,
        &mut ws.stack,
    );
    let lp_sub_prop = subtree_log_prior(
        &ws.prop_nodes,
        eta,
        ctx.n_cuts,
        ctx.n_nonempty,
        ctx.prior,
        &mut ws.stack,
    );
    if !lp_sub_cur.is_finite() || !lp_sub_prop.is_finite() {
        return false;
    }

    ws.sets_prop
        .populate(&ws.prop_nodes, ctx.n_cuts, ctx.n_nonempty);
    let q_prop = ws.sets_prop.move_probs();
    if q_prop[3] <= 0.0 {
        return false;
    }

    let log_alpha = delta_ll + (lp_sub_prop - lp_sub_cur) + (q_prop[3] / q_swap_cur).ln();
    if log_alpha.is_finite() && (log_alpha >= 0.0 || rng.next_f64_open01().ln() < log_alpha) {
        std::mem::swap(&mut tree.nodes, &mut ws.prop_nodes);
        commit_subtree_reroute(leaf_idx, ws);
        true
    } else {
        false
    }
}

/// Re-route ONLY observations residing in the subtree rooted at `eta` through `ws.prop_nodes`,
/// check `min_leaf_obs` on subtree leaves, and return exact $\Delta \tilde{\ell}$ (or `None` on violation).
fn reroute_subtree_and_delta_ll(
    cur_nodes: &[WorkNode],
    eta: usize,
    leaf_idx: &[u16],
    ctx: &MhContext<'_>,
    ws: &mut TreeWorkspace,
) -> Option<f64> {
    let m = cur_nodes.len();
    ws.in_sub.clear();
    ws.in_sub.resize(m, false);
    ws.counts_prop.clear();
    ws.counts_prop.resize(m, 0);
    ws.sums_prop.clear();
    ws.sums_prop.resize(m, 0.0);

    ws.stack.clear();
    ws.stack.push(eta);
    while let Some(u) = ws.stack.pop() {
        ws.in_sub[u] = true;
        if !cur_nodes[u].is_leaf {
            ws.stack.push(cur_nodes[u].left as usize);
            ws.stack.push(cur_nodes[u].right as usize);
        }
    }

    for i in 0..ctx.n {
        let cur_lf = leaf_idx[i] as usize;
        if ws.in_sub[cur_lf] {
            let mut u = eta;
            while !ws.prop_nodes[u].is_leaf {
                let nd = &ws.prop_nodes[u];
                let bin = ctx.x_bin.get(nd.var as usize, i);
                u = if bin <= nd.cut {
                    nd.left as usize
                } else {
                    nd.right as usize
                };
            }
            ws.leaf_prop[i] = u as u16;
            ws.counts_prop[u] += 1;
            ws.sums_prop[u] += ctx.residuals[i];
        }
    }

    let mut delta_ll = 0.0_f64;
    for u in 0..m {
        if ws.in_sub[u] && ws.prop_nodes[u].is_leaf {
            if ws.counts_prop[u] < ctx.min_leaf_obs {
                return None;
            }
            delta_ll += leaf_marg_ll(
                ws.counts_prop[u],
                ws.sums_prop[u],
                ctx.sigma2,
                ctx.sigma_mu2,
                ctx.inv_2sigma2,
            ) - leaf_marg_ll(
                ws.counts[u],
                ws.sums[u],
                ctx.sigma2,
                ctx.sigma_mu2,
                ctx.inv_2sigma2,
            );
        }
    }
    Some(delta_ll)
}

fn commit_subtree_reroute(leaf_idx: &mut [u16], ws: &mut TreeWorkspace) {
    for (slot, &prop_lf) in leaf_idx.iter_mut().zip(ws.leaf_prop.iter()) {
        if ws.in_sub[*slot as usize] {
            *slot = prop_lf;
        }
    }
    for (u, &in_s) in ws.in_sub.iter().enumerate() {
        if in_s {
            ws.counts[u] = ws.counts_prop[u];
            ws.sums[u] = ws.sums_prop[u];
        }
    }
}

// =============================================================================
// Rough Sigma Calibration & Multi-Chain Execution
// =============================================================================

fn compute_rough_sigma(x: MatRef<'_, f64>, y_tilde: &[f64]) -> f64 {
    let n = x.nrows();
    let p = x.ncols();

    let mean_y = y_tilde.iter().sum::<f64>() / (n as f64);
    let ss_y: f64 = y_tilde.iter().map(|&v| (v - mean_y) * (v - mean_y)).sum();
    let sample_sd = if n > 1 {
        (ss_y / ((n - 1) as f64)).max(0.0).sqrt()
    } else {
        0.25
    };

    if n > p + 1 {
        let mut design = Mat::<f64>::zeros(n, p + 1);
        for i in 0..n {
            design[(i, 0)] = 1.0;
            for j in 0..p {
                design[(i, j + 1)] = x[(i, j)];
            }
        }
        if let Ok(qr) = ColPivQrSolver::factor_equilibrated(design.as_ref()) {
            let rank = qr.rank();
            if rank < n
                && let Ok(beta) = qr.solve_ls(col_ref_from_slice(y_tilde))
            {
                let mut rss = NeumaierSum::new();
                for (i, &yi) in y_tilde.iter().enumerate() {
                    let mut fit_i = beta[0];
                    for j in 0..p {
                        fit_i += x[(i, j)] * beta[j + 1];
                    }
                    let r = yi - fit_i;
                    rss.add(r * r);
                }
                let df = (n - rank) as f64;
                let ols_sd = (rss.sum().max(0.0) / df).sqrt();
                if ols_sd.is_finite() && ols_sd > 1e-10 * sample_sd.max(1e-6) {
                    return ols_sd;
                }
            }
        }
    }

    sample_sd.max(1e-6)
}

struct ChainOutput {
    param_draws: Vec<Vec<f64>>,
    lp: Vec<f64>,
    accept_stat: Vec<f64>,
    log_lik: Option<Vec<Vec<f64>>>,
    forests: Vec<Vec<BartTree>>,
    sigma_draws: Vec<f64>,
    f_train_sum: Vec<f64>,
    vip_sum: Vec<f64>,
    accept_rate: f64,
}

struct ChainShared<'a> {
    x_bin: &'a QuantizedX,
    n_cuts: &'a [usize],
    n_nonempty: usize,
    y_orig: &'a [f64],
    y_tilde_init: &'a [f64],
    y_shift: f64,
    y_scale: f64,
    sigma_mu2: f64,
    sigma_init: f64,
    lambda: f64,
    prior: DepthPriorCache,
    cfg: &'a BartConfig,
}

fn run_single_chain(shared: &ChainShared<'_>, mut rng: SoRng) -> SoResult<ChainOutput> {
    let cfg = shared.cfg;
    let n = shared.y_orig.len();
    let p = shared.n_cuts.len();
    let m = cfg.n_trees;

    let mut trees: Vec<WorkTree> = (0..m).map(|_| WorkTree::single_root()).collect();
    // Compact per-tree observation leaf assignment: 2 * n bytes per tree (100% L1/L2 resident).
    let mut tree_leaves: Vec<Vec<u16>> = (0..m).map(|_| vec![0_u16; n]).collect();
    let mut y_work = shared.y_tilde_init.to_vec();
    // Global residual r_cur[i] = y_work[i] - sum_h tree_h(x_i) maintained incrementally!
    let mut r_cur = y_work.clone();
    let mut r_partial = vec![0.0_f64; n];

    let mut sigma2 = match cfg.kind {
        BartKind::Regression => shared.sigma_init * shared.sigma_init,
        BartKind::Probit => 1.0,
    };
    let mut ws = TreeWorkspace::new(n);

    let chi2_dist = match cfg.kind {
        BartKind::Regression => Some(ChiSquared::new(cfg.nu + (n as f64))?),
        BartKind::Probit => None,
    };

    let n_draws = cfg.n_draws;
    let total_sweeps = cfg.n_warmup + n_draws * cfg.thin;

    let mut param_draws = Vec::with_capacity(n_draws);
    let mut lp_vec = Vec::with_capacity(n_draws);
    let mut accept_vec = Vec::with_capacity(n_draws);
    let mut ll_vec = if cfg.compute_log_lik {
        Some(Vec::with_capacity(n_draws))
    } else {
        None
    };
    let mut retained_forests = Vec::with_capacity(n_draws);
    let mut sigma_draws = Vec::with_capacity(n_draws);
    let mut f_train_sum = vec![0.0_f64; n];
    let mut vip_sum = vec![0.0_f64; p];
    let mut split_counts = vec![0usize; p];

    let mut post_accept_sum = 0.0_f64;
    let mut post_sweep_count = 0usize;

    let half_ln_2pi = 0.5 * (2.0 * PI).ln();

    for sweep in 0..total_sweeps {
        // 1. For Probit, draw tail-safe Albert-Chib latent variables Z_i and update r_cur.
        if cfg.kind == BartKind::Probit {
            for i in 0..n {
                let f_hat_i = y_work[i] - r_cur[i];
                let f_i = shared.y_shift + f_hat_i;
                let e_i = rng.standard_exponential();
                let z_i = if shared.y_orig[i] > 0.5 {
                    (f_i - ndtri_exp(log_ndtr(f_i) - e_i)).max(1e-300)
                } else {
                    (f_i + ndtri_exp(log_ndtr(-f_i) - e_i)).min(-1e-300)
                };
                let new_y = z_i - shared.y_shift;
                y_work[i] = new_y;
                r_cur[i] = new_y - f_hat_i;
            }
        }

        // 2. Zero-allocation incremental backfitting Gibbs sweep over all M trees.
        let inv_2sigma2 = 0.5 / sigma2;
        let mut accepted_in_sweep = 0usize;
        for h in 0..m {
            let tree = &mut trees[h];
            let leaf_idx = &mut tree_leaves[h];
            let n_nodes = tree.nodes.len();
            ws.counts.clear();
            ws.counts.resize(n_nodes, 0);
            ws.sums.clear();
            ws.sums.resize(n_nodes, 0.0);

            // Single sequential L1 pass: form partial residual AND leaf sufficient stats (n_l, S_l)!
            for ((&lf, &rc), rp) in leaf_idx.iter().zip(r_cur.iter()).zip(r_partial.iter_mut()) {
                let idx = lf as usize;
                let r_i = rc + tree.nodes[idx].mu;
                *rp = r_i;
                ws.counts[idx] += 1;
                ws.sums[idx] += r_i;
            }

            let ctx = MhContext {
                x_bin: shared.x_bin,
                n_cuts: shared.n_cuts,
                n_nonempty: shared.n_nonempty,
                n,
                residuals: &r_partial,
                sigma2,
                inv_2sigma2,
                sigma_mu2: shared.sigma_mu2,
                prior: &shared.prior,
                min_leaf_obs: cfg.min_leaf_obs,
            };
            if update_single_tree(tree, leaf_idx, &ctx, &mut ws, &mut rng) {
                accepted_in_sweep += 1;
            }

            // Single sequential L1 pass: update global residual r_cur[i] = r_partial[i] - new_mu.
            for ((&lf, &rp), rc) in leaf_idx.iter().zip(r_partial.iter()).zip(r_cur.iter_mut()) {
                *rc = rp - tree.nodes[lf as usize].mu;
            }
        }

        // Periodic exact residual refresh every 64 sweeps to prevent cumulative rounding drift.
        if (sweep + 1).is_multiple_of(64) {
            r_cur.copy_from_slice(&y_work);
            for h in 0..m {
                let nodes = &trees[h].nodes;
                for (rc, &lf) in r_cur.iter_mut().zip(tree_leaves[h].iter()) {
                    *rc -= nodes[lf as usize].mu;
                }
            }
        }

        // 3. Conjugate variance draw for Regression.
        if let Some(ref chi2) = chi2_dist {
            let mut sse = 0.0_f64;
            for &r in &r_cur {
                sse += r * r;
            }
            let w_draw = chi2.sample(&mut rng).max(1e-300);
            sigma2 = (cfg.nu * shared.lambda + sse.max(0.0)) / w_draw;
        }

        // 4. Record post-warmup thinned draw.
        if sweep >= cfg.n_warmup {
            let post_idx = sweep - cfg.n_warmup;
            let acc_frac = (accepted_in_sweep as f64) / (m as f64);
            post_accept_sum += acc_frac;
            post_sweep_count += 1;

            if (post_idx + 1).is_multiple_of(cfg.thin) {
                split_counts.fill(0);
                let mut total_splits = 0usize;
                for tree in &trees {
                    for nd in &tree.nodes {
                        if !nd.is_leaf {
                            split_counts[nd.var as usize] += 1;
                            total_splits += 1;
                        }
                    }
                }
                let denom_splits = total_splits.max(1) as f64;

                let sigma_orig = match cfg.kind {
                    BartKind::Regression => sigma2.sqrt() * shared.y_scale,
                    BartKind::Probit => 1.0,
                };

                let mut ll_sum = NeumaierSum::new();
                let mut f_mean_sum = NeumaierSum::new();
                let mut row_ll = if cfg.compute_log_lik {
                    Some(Vec::with_capacity(n))
                } else {
                    None
                };

                match cfg.kind {
                    BartKind::Regression => {
                        let inv_sig = 1.0 / sigma_orig.max(1e-300);
                        let log_norm = -half_ln_2pi - sigma_orig.max(1e-300).ln();
                        for (i, &yi) in shared.y_orig.iter().enumerate() {
                            let f_i = y_work[i] - r_cur[i];
                            let mu_orig = shared.y_shift + shared.y_scale * f_i;
                            f_train_sum[i] += mu_orig;
                            f_mean_sum.add(mu_orig);
                            let z = (yi - mu_orig) * inv_sig;
                            let lli = log_norm - 0.5 * z * z;
                            ll_sum.add(lli);
                            if let Some(ref mut v) = row_ll {
                                v.push(lli);
                            }
                        }
                    }
                    BartKind::Probit => {
                        for (i, &yi) in shared.y_orig.iter().enumerate() {
                            let f_i = y_work[i] - r_cur[i];
                            let lat = shared.y_shift + f_i;
                            let prob = norm_cdf(lat);
                            f_train_sum[i] += prob;
                            f_mean_sum.add(lat);
                            let sign = if yi > 0.5 { 1.0 } else { -1.0 };
                            let lli = log_ndtr(sign * lat);
                            ll_sum.add(lli);
                            if let Some(ref mut v) = row_ll {
                                v.push(lli);
                            }
                        }
                    }
                }

                let mut params = Vec::with_capacity(2 + p);
                params.push(sigma_orig);
                params.push(f_mean_sum.sum() / (n as f64));
                for (j, &cnt) in split_counts.iter().enumerate() {
                    let prop = (cnt as f64) / denom_splits;
                    vip_sum[j] += prop;
                    params.push(prop);
                }

                param_draws.push(params);
                lp_vec.push(ll_sum.sum());
                accept_vec.push(acc_frac);
                if let (Some(dst), Some(src)) = (ll_vec.as_mut(), row_ll) {
                    dst.push(src);
                }
                retained_forests.push(trees.iter().map(WorkTree::to_bart_tree).collect());
                sigma_draws.push(sigma_orig);
            }
        }
    }

    let accept_rate = if post_sweep_count > 0 {
        post_accept_sum / (post_sweep_count as f64)
    } else {
        0.0
    };

    Ok(ChainOutput {
        param_draws,
        lp: lp_vec,
        accept_stat: accept_vec,
        log_lik: ll_vec,
        forests: retained_forests,
        sigma_draws,
        f_train_sum,
        vip_sum,
        accept_rate,
    })
}

fn fit_regression(
    x: MatRef<'_, f64>,
    x_bin: &QuantizedX,
    cutpoints: &[Vec<f64>],
    y: &[f64],
    cfg: &BartConfig,
) -> SoResult<BartFit> {
    let n = y.len();
    let p = cutpoints.len();

    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for &yi in y {
        y_min = y_min.min(yi);
        y_max = y_max.max(yi);
    }

    let y_scale = y_max - y_min;
    let y_shift = y_min.midpoint(y_max);
    let sigma_mu = 0.5 / (cfg.k * (cfg.n_trees as f64).sqrt());

    if y_scale <= 0.0 {
        return build_constant_regression_fit(n, p, cutpoints.to_vec(), y_min, sigma_mu, cfg);
    }

    let y_tilde: Vec<f64> = y.iter().map(|&yi| (yi - y_min) / y_scale - 0.5).collect();
    let sigma_hat_rough = compute_rough_sigma(x, &y_tilde);
    let q_chi2_half = gammainccinv(0.5 * cfg.nu, cfg.q);
    if !q_chi2_half.is_finite() || q_chi2_half <= 0.0 {
        return Err(SoError::NumericalInstability(
            "bart: failed to calibrate inverse-chi2 variance prior".to_owned(),
        ));
    }
    let lambda = (2.0 * sigma_hat_rough * sigma_hat_rough * q_chi2_half) / cfg.nu;
    let n_cuts: Vec<usize> = cutpoints.iter().map(Vec::len).collect();
    let n_nonempty = n_cuts.iter().filter(|&&c| c > 0).count();

    let shared = ChainShared {
        x_bin,
        n_cuts: &n_cuts,
        n_nonempty,
        y_orig: y,
        y_tilde_init: &y_tilde,
        y_shift,
        y_scale,
        sigma_mu2: sigma_mu * sigma_mu,
        sigma_init: sigma_hat_rough,
        lambda,
        prior: DepthPriorCache::new(cfg.alpha, cfg.beta),
        cfg,
    };

    assemble_chains(
        &shared,
        cutpoints.to_vec(),
        sigma_mu,
        sigma_hat_rough,
        lambda,
    )
}

fn fit_probit(
    x_bin: &QuantizedX,
    cutpoints: &[Vec<f64>],
    y: &[f64],
    cfg: &BartConfig,
) -> SoResult<BartFit> {
    let n = y.len();
    let mut n_pos = 0usize;
    for (idx, &yi) in y.iter().enumerate() {
        if yi == 1.0 {
            n_pos += 1;
        } else if yi != 0.0 {
            return Err(SoError::InvalidInput(format!(
                "bart probit: y[{idx}] must be 0.0 or 1.0, got {yi}"
            )));
        }
    }

    let nf = n as f64;
    let lo = 0.5 / (nf + 1.0);
    let p_bar = ((n_pos as f64) / nf).clamp(lo, 1.0 - lo);
    let f0 = norm_ppf(p_bar);
    let sigma_mu = 3.0 / (cfg.k * (cfg.n_trees as f64).sqrt());
    let y_tilde_init = vec![0.0_f64; n];
    let n_cuts: Vec<usize> = cutpoints.iter().map(Vec::len).collect();
    let n_nonempty = n_cuts.iter().filter(|&&c| c > 0).count();

    let shared = ChainShared {
        x_bin,
        n_cuts: &n_cuts,
        n_nonempty,
        y_orig: y,
        y_tilde_init: &y_tilde_init,
        y_shift: f0,
        y_scale: 1.0,
        sigma_mu2: sigma_mu * sigma_mu,
        sigma_init: 1.0,
        lambda: 0.0,
        prior: DepthPriorCache::new(cfg.alpha, cfg.beta),
        cfg,
    };

    assemble_chains(&shared, cutpoints.to_vec(), sigma_mu, 1.0, 0.0)
}

fn build_constant_regression_fit(
    n: usize,
    p: usize,
    cutpoints: Vec<Vec<f64>>,
    y_const: f64,
    sigma_mu: f64,
    cfg: &BartConfig,
) -> SoResult<BartFit> {
    let mut param_names = Vec::with_capacity(2 + p);
    param_names.push("sigma".to_owned());
    param_names.push("f_mean".to_owned());
    for j in 0..p {
        param_names.push(format!("vip[{j}]"));
    }
    let n_params = param_names.len();
    let mut row = vec![0.0_f64; n_params];
    row[1] = y_const;

    let draws = vec![vec![row; cfg.n_draws]; cfg.n_chains];
    let sample_stats = SampleStats {
        lp: vec![vec![0.0; cfg.n_draws]; cfg.n_chains],
        energy: vec![vec![0.0; cfg.n_draws]; cfg.n_chains],
        diverging: vec![vec![false; cfg.n_draws]; cfg.n_chains],
        tree_depth: vec![vec![0; cfg.n_draws]; cfg.n_chains],
        step_size: vec![vec![1.0; cfg.n_draws]; cfg.n_chains],
        accept_stat: vec![vec![0.0; cfg.n_draws]; cfg.n_chains],
        n_leapfrog: vec![vec![cfg.n_trees; cfg.n_draws]; cfg.n_chains],
    };
    let inference_data = InferenceData::from_parts(
        param_names,
        n_params,
        cfg.n_chains,
        cfg.n_draws,
        cfg.n_warmup,
        draws.clone(),
        draws,
        sample_stats,
        None,
        Some(cfg.seed),
        "bart",
    )?;
    let n_total = cfg.n_chains * cfg.n_draws;
    let empty_tree = WorkTree::single_root().to_bart_tree();
    let forests = vec![vec![empty_tree; cfg.n_trees]; n_total];

    Ok(BartFit {
        kind: BartKind::Regression,
        config: cfg.clone(),
        n_obs: n,
        n_features: p,
        cutpoints,
        y_shift: y_const,
        y_scale: 0.0,
        sigma_mu,
        sigma_hat_rough: 0.0,
        lambda: 0.0,
        constant_y: true,
        inference_data,
        vip: vec![0.0; p],
        accept_rate: vec![0.0; cfg.n_chains],
        f_hat_train: vec![y_const; n],
        forests,
        sigma_draws: vec![0.0; n_total],
    })
}

fn assemble_chains(
    shared: &ChainShared<'_>,
    cutpoints: Vec<Vec<f64>>,
    sigma_mu: f64,
    sigma_hat_rough: f64,
    lambda: f64,
) -> SoResult<BartFit> {
    let cfg = shared.cfg;
    let n = shared.y_orig.len();
    let p = cutpoints.len();
    let streams = SoRng::seed(cfg.seed).split_streams(cfg.n_chains);

    let chain_results: SoResult<Vec<ChainOutput>> = if cfg.n_chains == 1 {
        streams
            .into_iter()
            .map(|rng| run_single_chain(shared, rng))
            .collect()
    } else {
        streams
            .into_par_iter()
            .map(|rng| run_single_chain(shared, rng))
            .collect()
    };
    let chains = chain_results?;

    let mut param_names = Vec::with_capacity(2 + p);
    param_names.push("sigma".to_owned());
    param_names.push("f_mean".to_owned());
    for j in 0..p {
        param_names.push(format!("vip[{j}]"));
    }
    let n_params = param_names.len();
    let n_total = cfg.n_chains * cfg.n_draws;
    let inv_total = 1.0 / (n_total as f64);

    let mut all_draws = Vec::with_capacity(cfg.n_chains);
    let mut all_lp = Vec::with_capacity(cfg.n_chains);
    let mut all_energy = Vec::with_capacity(cfg.n_chains);
    let mut all_accept = Vec::with_capacity(cfg.n_chains);
    let mut all_ll = if cfg.compute_log_lik {
        Some(Vec::with_capacity(cfg.n_chains))
    } else {
        None
    };
    let mut forests = Vec::with_capacity(n_total);
    let mut sigma_draws = Vec::with_capacity(n_total);
    let mut f_hat_train = vec![0.0_f64; n];
    let mut vip = vec![0.0_f64; p];
    let mut accept_rate = Vec::with_capacity(cfg.n_chains);

    for ch in chains {
        let energy: Vec<f64> = ch.lp.iter().map(|&v| -v).collect();
        all_draws.push(ch.param_draws);
        all_lp.push(ch.lp);
        all_energy.push(energy);
        all_accept.push(ch.accept_stat);
        if let (Some(dst), Some(src)) = (all_ll.as_mut(), ch.log_lik) {
            dst.push(src);
        }
        forests.extend(ch.forests);
        sigma_draws.extend(ch.sigma_draws);
        for (dst, &val) in f_hat_train.iter_mut().zip(ch.f_train_sum.iter()) {
            *dst += val;
        }
        for (dst, &val) in vip.iter_mut().zip(ch.vip_sum.iter()) {
            *dst += val;
        }
        accept_rate.push(ch.accept_rate);
    }

    for v in &mut f_hat_train {
        *v *= inv_total;
    }
    for v in &mut vip {
        *v *= inv_total;
    }

    let sample_stats = SampleStats {
        lp: all_lp,
        energy: all_energy,
        diverging: vec![vec![false; cfg.n_draws]; cfg.n_chains],
        tree_depth: vec![vec![0; cfg.n_draws]; cfg.n_chains],
        step_size: vec![vec![1.0; cfg.n_draws]; cfg.n_chains],
        accept_stat: all_accept,
        n_leapfrog: vec![vec![cfg.n_trees; cfg.n_draws]; cfg.n_chains],
    };

    let inference_data = InferenceData::from_parts(
        param_names,
        n_params,
        cfg.n_chains,
        cfg.n_draws,
        cfg.n_warmup,
        all_draws.clone(),
        all_draws,
        sample_stats,
        all_ll,
        Some(cfg.seed),
        "bart",
    )?;

    Ok(BartFit {
        kind: cfg.kind,
        config: cfg.clone(),
        n_obs: n,
        n_features: p,
        cutpoints,
        y_shift: shared.y_shift,
        y_scale: shared.y_scale,
        sigma_mu,
        sigma_hat_rough,
        lambda,
        constant_y: false,
        inference_data,
        vip,
        accept_rate,
        f_hat_train,
        forests,
        sigma_draws,
    })
}
