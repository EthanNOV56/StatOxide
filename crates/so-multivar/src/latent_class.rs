//! Latent Class Analysis (**LCA**) and Latent Profile Analysis (**LPA**) for StatOxide.
//!
//! Provides R `poLCA` and `tidyLPA` parity:
//!
//! - [`LcaModel`]: polytomous log-space EM with multi-start Rayon parallelism via
//!   [`SoRng::split_streams`], optional Dirichlet pseudo-count prior, relative entropy
//!   $E_{\text{rel}}$, AIC/BIC/aBIC, pattern deviance $G^2$, exact $O(N)$ all-cells
//!   Pearson $\chi^2 = \bigl(\sum_{\text{obs } p} \frac{n_p^2}{N \hat{P}(p)}\bigr) - N$,
//!   and parallel parametric Bootstrap Likelihood Ratio Test ([`LcaModel::blrt`]).
//! - [`LpaModel`]: Gaussian latent profile EM with $k$-means++ multi-start initialization
//!   across all four covariance structures ([`LpaCovProfile::EqualDiag`] `EEI`,
//!   [`LpaCovProfile::FreeDiag`] `VVI`, [`LpaCovProfile::EqualFull`] `EEE`,
//!   [`LpaCovProfile::FreeFull`] `VVV`), spectral eigenvalue floor $\tau_{\text{cov}}$,
//!   AIC/BIC/aBIC, relative entropy, and parametric [`LpaModel::blrt`].

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfigBuilder, HypothesisTest, Predictable, SoError, SoResult, SoRng,
    validate_non_negative, validate_positive,
};
use so_linalg::{
    CholeskySolver, Mat, MatMut, MatRef, Par, ProductWorkspace, SymEigSolver, Workspace,
    gram_xtx_with_par, map_error, mat_axpy_in_place, mat_ref_col_major, mat_ref_row_major,
    mat_scal_in_place, mirror_lower_to_upper_in_place, validate_finite_mat, vml::vml_exp_into,
};
use so_special::{NeumaierSum, logsumexp, xlogy};

use crate::utils::{HALF_LN_2PI, aic_bic, serde_mat, serde_vec_mat, symmetrize, validate_data_mat};

// =============================================================================
// Shared BLRT Output Contract
// =============================================================================

/// Result of a parametric Bootstrap Likelihood Ratio Test (BLRT) comparing
/// $H_0$: `c_null` classes/profiles against $H_1$: `c_alt = c_null + 1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlrtResult {
    /// Number of classes/profiles under $H_0$.
    pub c_null: usize,
    /// Number of classes/profiles under $H_1$ (`c_null + 1`).
    pub c_alt: usize,
    /// Maximized log-likelihood under $H_0$.
    pub ll_null: f64,
    /// Maximized log-likelihood under $H_1$.
    pub ll_alt: f64,
    /// Observed likelihood ratio statistic $\text{LR}_{\text{obs}} = 2(\ell_1 - \ell_0) \ge 0$.
    pub lr_stat: f64,
    /// Parametric bootstrap $p$-value
    /// $\frac{1 + \sum_{b=1}^B \mathbf{1}\{\text{LR}^{(b)} \ge \text{LR}_{\text{obs}}\}}{B + 1}$.
    pub p_value: f64,
    /// Number of bootstrap replicates $B$.
    pub n_boot: usize,
    /// Bootstrap distribution of $\text{LR}^{(b)}$ across all $B$ replicates.
    pub boot_lr_stats: Vec<f64>,
    /// Standardized [`HypothesisTest`] summary record.
    pub test: HypothesisTest,
}

#[inline]
fn compute_abic(log_lik: f64, n_params: usize, n_obs: usize) -> f64 {
    let adj_n = ((n_obs as f64) + 2.0) / 24.0;
    -2.0 * log_lik + (n_params as f64) * adj_n.max(1e-300).ln()
}

/// Relative classification entropy $E_{\text{rel}} = 1 - \frac{-\sum_{i,c} \gamma_{ic}\ln\gamma_{ic}}{N \ln C}$.
fn compute_relative_entropy(resp: MatRef<'_, f64>) -> f64 {
    let n = resp.nrows();
    let c = resp.ncols();
    if c <= 1 || n == 0 {
        return 1.0;
    }
    let mut neg_ent = NeumaierSum::new();
    for i in 0..n {
        for k in 0..c {
            let g = resp[(i, k)];
            if g > 0.0 {
                neg_ent.add(xlogy(g, g));
            }
        }
    }
    let raw = 1.0 + neg_ent.sum() / ((n as f64) * (c as f64).ln());
    raw.clamp(0.0, 1.0)
}

// =============================================================================
// 1. Polytomous Latent Class Analysis (`LcaModel`)
// =============================================================================

/// Configuration for polytomous [`LcaModel`] EM estimation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LcaConfig {
    /// Number of latent classes $C \ge 1$ (default `2`).
    pub n_classes: usize,
    /// Optional explicit category counts $K_j \ge 2$ per manifest item $j$.
    /// When `None`, inferred as `max_i(y_ij) + 1` (requiring $\ge 2$).
    pub n_categories: Option<Vec<usize>>,
    /// Symmetric Dirichlet smoothing pseudo-count $\kappa \ge 0$ (default `0.0`).
    pub dirichlet_prior: f64,
    /// Number of independent random EM restarts run in parallel (default `10`).
    pub n_init: usize,
    /// Maximum EM iterations per restart (default `500`).
    pub max_iter: usize,
    /// Absolute log-likelihood convergence tolerance (default `1e-8`).
    pub tol: f64,
    /// Base deterministic PRNG seed (default `42`).
    pub seed: u64,
}

impl Default for LcaConfig {
    fn default() -> Self {
        Self {
            n_classes: 2,
            n_categories: None,
            dirichlet_prior: 0.0,
            n_init: 10,
            max_iter: 500,
            tol: 1e-8,
            seed: 42,
        }
    }
}

impl LcaConfig {
    /// Start a fluent [`LcaConfigBuilder`].
    #[must_use]
    pub fn builder() -> LcaConfigBuilder {
        LcaConfigBuilder {
            inner: Self::default(),
        }
    }

    /// Validate all LCA hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if any parameter is out of domain.
    pub fn validate(&self) -> SoResult<()> {
        if self.n_classes == 0 {
            return Err(SoError::InvalidInput(
                "lca: n_classes must be >= 1".to_owned(),
            ));
        }
        if self.n_init == 0 {
            return Err(SoError::InvalidInput("lca: n_init must be >= 1".to_owned()));
        }
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "lca: max_iter must be >= 1".to_owned(),
            ));
        }
        validate_non_negative("lca.dirichlet_prior", self.dirichlet_prior)?;
        validate_positive("lca.tol", self.tol)?;
        if let Some(ref cats) = self.n_categories {
            if cats.is_empty() {
                return Err(SoError::InvalidInput(
                    "lca: n_categories cannot be empty".to_owned(),
                ));
            }
            for (j, &kj) in cats.iter().enumerate() {
                if kj < 2 {
                    return Err(SoError::InvalidInput(format!(
                        "lca: n_categories[{j}] must be >= 2, got {kj}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Fluent builder for [`LcaConfig`].
#[derive(Debug, Clone, Default)]
pub struct LcaConfigBuilder {
    inner: LcaConfig,
}

impl LcaConfigBuilder {
    /// Set the number of latent classes $C$.
    #[must_use]
    pub fn with_n_classes(mut self, n_classes: usize) -> Self {
        self.inner.n_classes = n_classes;
        self
    }

    /// Set explicit category counts $K_j$ per manifest item.
    #[must_use]
    pub fn with_n_categories(mut self, n_categories: Vec<usize>) -> Self {
        self.inner.n_categories = Some(n_categories);
        self
    }

    /// Set the symmetric Dirichlet prior pseudo-count $\kappa \ge 0$.
    #[must_use]
    pub fn with_dirichlet_prior(mut self, dirichlet_prior: f64) -> Self {
        self.inner.dirichlet_prior = dirichlet_prior;
        self
    }

    /// Set the number of random EM starts.
    #[must_use]
    pub fn with_n_init(mut self, n_init: usize) -> Self {
        self.inner.n_init = n_init;
        self
    }

    /// Set the maximum number of EM iterations.
    #[must_use]
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.inner.max_iter = max_iter;
        self
    }

    /// Set the log-likelihood convergence tolerance.
    #[must_use]
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.inner.tol = tol;
        self
    }

    /// Set the base PRNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.inner.seed = seed;
        self
    }
}

impl ConfigBuilder for LcaConfigBuilder {
    type Config = LcaConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.inner.validate()?;
        Ok(self.inner)
    }
}

/// Fitted polytomous Latent Class Analysis model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LcaFit {
    /// Number of observations $N$.
    pub n_obs: usize,
    /// Number of manifest categorical items $J$.
    pub n_items: usize,
    /// Number of latent classes $C$.
    pub n_classes: usize,
    /// Number of categories $K_j$ per manifest item.
    pub n_categories: Vec<usize>,
    /// Class mixing proportions $\pi_c$ summing to $1$ (sorted descending).
    pub class_probs: Vec<f64>,
    /// Item-response probability matrices $\rho_j \in \[0, 1\]^{C \times K_j}$ per item $j$.
    #[serde(with = "serde_vec_mat")]
    pub item_probs: Vec<Mat<f64>>,
    /// Posterior class membership probabilities $\gamma_{ic}$ ($N \times C$).
    #[serde(with = "serde_mat")]
    pub responsibilities: Mat<f64>,
    /// Modal predicted class index $\arg\max_c \gamma_{ic}$ per observation.
    pub predicted_class: Vec<usize>,
    /// Maximized observed-data log-likelihood $\ell(\hat{\theta})$.
    pub log_likelihood: f64,
    /// Number of free model parameters $p_{\text{free}} = (C - 1) + C \sum_j (K_j - 1)$.
    pub n_params: usize,
    /// Akaike Information Criterion $-2\ell + 2 p_{\text{free}}$.
    pub aic: f64,
    /// Bayesian Information Criterion $-2\ell + p_{\text{free}} \ln N$.
    pub bic: f64,
    /// Sample-size-adjusted BIC $-2\ell + p_{\text{free}} \ln\bigl(\frac{N + 2}{24}\bigr)$.
    pub abic: f64,
    /// Relative classification entropy $E_{\text{rel}} \in \[0, 1\]$ (`1.0` when $C = 1$).
    pub entropy: f64,
    /// Likelihood-ratio goodness-of-fit statistic $G^2 = 2 \sum_{\text{obs } p} n_p \ln\bigl(\frac{n_p}{N \hat{P}(p)}\bigr)$.
    pub g2_stat: f64,
    /// Exact all-cells Pearson goodness-of-fit statistic
    /// $\chi^2 = \bigl(\sum_{\text{obs } p} \frac{n_p^2}{N \hat{P}(p)}\bigr) - N$
    /// including all unobserved zero-count cells in $O(N)$ time.
    pub pearson_chi2: f64,
    /// Goodness-of-fit degrees of freedom $\bigl(\prod_j K_j\bigr) - 1 - p_{\text{free}}$
    /// (saturating at `0` if underidentified).
    pub df_gof: usize,
    /// Whether the best EM restart converged within `max_iter`.
    pub converged: bool,
    /// Number of EM iterations executed by the winning restart.
    pub iterations: usize,
}

/// Entry-point estimator for polytomous Latent Class Analysis (`poLCA` parity).
#[derive(Debug, Clone, Copy, Default)]
pub struct LcaModel;

impl LcaModel {
    /// Start a fluent [`LcaConfigBuilder`].
    #[must_use]
    pub fn builder() -> LcaConfigBuilder {
        LcaConfig::builder()
    }

    /// Fit a polytomous LCA model on a matrix of non-negative integer category codes
    /// `0..K_j` stored as finite `f64` values (`N x J`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `y` contains non-integer, negative, or out-of-range codes,
    /// or if `cfg` is invalid.
    pub fn fit(y: MatRef<'_, f64>, cfg: &LcaConfig) -> SoResult<LcaFit> {
        let (rows, n_items) = parse_category_matrix("lca::fit", y)?;
        Self::fit_categories_inner(&rows, n_items, cfg, None)
    }

    /// Fit a polytomous LCA model on owned integer category rows `y` (`N` rows of length `J`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `y` is empty, ragged, or incompatible with `cfg`.
    pub fn fit_categories(y: &[Vec<usize>], cfg: &LcaConfig) -> SoResult<LcaFit> {
        let n_items = validate_category_rows("lca::fit_categories", y)?;
        Self::fit_categories_inner(y, n_items, cfg, None)
    }

    /// Run a parallel parametric Bootstrap Likelihood Ratio Test (BLRT) comparing
    /// `c_null` classes ($H_0$) against `c_null + 1` classes ($H_1$) on `y`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `c_null == 0`, `n_boot == 0`, `y` is invalid, or `cfg` is invalid.
    pub fn blrt(
        y: MatRef<'_, f64>,
        c_null: usize,
        n_boot: usize,
        cfg: &LcaConfig,
    ) -> SoResult<BlrtResult> {
        let (rows, n_items) = parse_category_matrix("lca::blrt", y)?;
        Self::blrt_categories_inner(&rows, n_items, c_null, n_boot, cfg)
    }

    /// Run a parallel parametric BLRT on integer category rows `y`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are invalid.
    pub fn blrt_categories(
        y: &[Vec<usize>],
        c_null: usize,
        n_boot: usize,
        cfg: &LcaConfig,
    ) -> SoResult<BlrtResult> {
        let n_items = validate_category_rows("lca::blrt_categories", y)?;
        Self::blrt_categories_inner(y, n_items, c_null, n_boot, cfg)
    }

    fn fit_categories_inner(
        rows: &[Vec<usize>],
        n_items: usize,
        cfg: &LcaConfig,
        warm_start: Option<LcaParams>,
    ) -> SoResult<LcaFit> {
        cfg.validate()?;
        let n_obs = rows.len();
        let n_cats = resolve_n_categories(rows, n_items, cfg.n_categories.as_deref())?;
        let c = cfg.n_classes;

        let streams = SoRng::seed(cfg.seed).split_streams(cfg.n_init);
        let mut init_jobs: Vec<(Option<LcaParams>, SoRng)> =
            streams.into_iter().map(|rng| (None, rng)).collect();
        if let Some(ws) = warm_start {
            init_jobs.push((Some(ws), SoRng::seed(cfg.seed.wrapping_add(0x5A5A_1234))));
        }

        let runs: Vec<LcaEmRun> = init_jobs
            .into_par_iter()
            .map(|(ws, mut rng)| {
                let init = match ws {
                    Some(p) => p,
                    None => random_lca_init(c, &n_cats, &mut rng),
                };
                run_lca_em(rows, &n_cats, init, cfg)
            })
            .collect();

        // Pick best finite log-likelihood (deterministic tie-break by earliest index).
        let mut best_idx = 0usize;
        let mut best_ll = f64::NEG_INFINITY;
        for (idx, run) in runs.iter().enumerate() {
            if run.log_lik.is_finite() && run.log_lik > best_ll {
                best_ll = run.log_lik;
                best_idx = idx;
            }
        }
        let best = runs
            .into_iter()
            .nth(best_idx)
            .ok_or_else(|| SoError::NumericalInstability("lca: no EM runs completed".to_owned()))?;

        Ok(finalize_lca_fit(rows, &n_cats, best, n_obs, n_items))
    }

    fn blrt_categories_inner(
        rows: &[Vec<usize>],
        n_items: usize,
        c_null: usize,
        n_boot: usize,
        cfg: &LcaConfig,
    ) -> SoResult<BlrtResult> {
        if c_null == 0 {
            return Err(SoError::InvalidInput(
                "lca::blrt: c_null must be >= 1".to_owned(),
            ));
        }
        if n_boot == 0 {
            return Err(SoError::InvalidInput(
                "lca::blrt: n_boot must be >= 1".to_owned(),
            ));
        }
        cfg.validate()?;
        let n_cats = resolve_n_categories(rows, n_items, cfg.n_categories.as_deref())?;
        let c_alt = c_null + 1;

        let mut cfg_null = cfg.clone();
        cfg_null.n_classes = c_null;
        cfg_null.n_categories = Some(n_cats.clone());

        let mut cfg_alt = cfg.clone();
        cfg_alt.n_classes = c_alt;
        cfg_alt.n_categories = Some(n_cats.clone());

        let fit_null = Self::fit_categories_inner(rows, n_items, &cfg_null, None)?;
        let null_params = LcaParams::from_fit(&fit_null);
        let alt_warm = split_lca_params(&null_params, &n_cats);
        let fit_alt = Self::fit_categories_inner(rows, n_items, &cfg_alt, Some(alt_warm))?;

        let lr_obs = (2.0 * (fit_alt.log_likelihood - fit_null.log_likelihood)).max(0.0);

        let streams = SoRng::seed(cfg.seed.wrapping_add(0xB1A7_0001)).split_streams(n_boot);
        let boot_lr_stats: Vec<f64> = streams
            .into_par_iter()
            .enumerate()
            .map(|(b, mut rng)| {
                let sim_rows = simulate_lca_data(&null_params, &n_cats, rows.len(), &mut rng);

                let mut b_cfg_null = cfg_null.clone();
                b_cfg_null.seed = cfg.seed.wrapping_add(((b + 1) as u64).wrapping_mul(7919));
                let mut b_cfg_alt = cfg_alt.clone();
                b_cfg_alt.seed = b_cfg_null.seed.wrapping_add(104_729);

                let null_run = run_lca_em_multistart(
                    &sim_rows,
                    &n_cats,
                    &b_cfg_null,
                    Some(null_params.clone()),
                );
                let alt_warm_b = split_lca_params(&null_run.params, &n_cats);
                let alt_run =
                    run_lca_em_multistart(&sim_rows, &n_cats, &b_cfg_alt, Some(alt_warm_b));
                (2.0 * (alt_run.log_lik - null_run.log_lik)).max(0.0)
            })
            .collect();

        let exceed = boot_lr_stats.iter().filter(|&&lr| lr >= lr_obs).count();
        let p_value = ((1 + exceed) as f64) / ((n_boot + 1) as f64);

        let test = HypothesisTest {
            test_name: format!("LCA Parametric Bootstrap LRT ({c_null} vs {c_alt} classes)"),
            statistic: lr_obs,
            p_value,
            df: None,
            alternative: Alternative::Greater,
            estimate: Some(fit_alt.log_likelihood - fit_null.log_likelihood),
            null_value: Some(0.0),
            conf_int: None,
        };

        Ok(BlrtResult {
            c_null,
            c_alt,
            ll_null: fit_null.log_likelihood,
            ll_alt: fit_alt.log_likelihood,
            lr_stat: lr_obs,
            p_value,
            n_boot,
            boot_lr_stats,
            test,
        })
    }
}

impl LcaFit {
    /// Compute posterior class probabilities ($N_* \times C$) for new categorical observations.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `y_new` has wrong item count or invalid category codes.
    pub fn predict_proba(&self, y_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let (rows, n_items) = parse_category_matrix("LcaFit::predict_proba", y_new)?;
        if n_items != self.n_items {
            return Err(SoError::DimensionMismatch {
                context: "LcaFit::predict_proba item count".to_owned(),
                expected: self.n_items,
                actual: n_items,
            });
        }
        for (i, row) in rows.iter().enumerate() {
            for (j, &cat) in row.iter().enumerate() {
                if cat >= self.n_categories[j] {
                    return Err(SoError::InvalidInput(format!(
                        "LcaFit::predict_proba: category {cat} at ({i}, {j}) exceeds K_{j} = {}",
                        self.n_categories[j]
                    )));
                }
            }
        }
        let params = LcaParams::from_fit(self);
        let (resp, _) = lca_e_step(&rows, &params);
        Ok(resp)
    }

    /// Predict the modal latent class for each row of `y_new`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `y_new` is invalid.
    pub fn predict(&self, y_new: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        let resp = self.predict_proba(y_new)?;
        Ok(argmax_rows(resp.as_ref()))
    }
}

impl Predictable<MatRef<'_, f64>> for LcaFit {
    type Output = Vec<usize>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        Self::predict(self, *input)
    }
}

#[derive(Debug, Clone)]
struct LcaParams {
    pi: Vec<f64>,
    rho: Vec<Vec<Vec<f64>>>, // [item][class][category]
}

impl LcaParams {
    fn from_fit(fit: &LcaFit) -> Self {
        let mut rho = Vec::with_capacity(fit.n_items);
        for (j, mat) in fit.item_probs.iter().enumerate() {
            let kj = fit.n_categories[j];
            let mut item_mat = vec![vec![0.0_f64; kj]; fit.n_classes];
            for c in 0..fit.n_classes {
                for k in 0..kj {
                    item_mat[c][k] = mat[(c, k)];
                }
            }
            rho.push(item_mat);
        }
        Self {
            pi: fit.class_probs.clone(),
            rho,
        }
    }
}

struct LcaEmRun {
    params: LcaParams,
    resp: Mat<f64>,
    log_lik: f64,
    converged: bool,
    iterations: usize,
}

fn parse_category_matrix(context: &str, y: MatRef<'_, f64>) -> SoResult<(Vec<Vec<usize>>, usize)> {
    validate_data_mat(context, y, 1, 1)?;
    let n = y.nrows();
    let j_cnt = y.ncols();
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = Vec::with_capacity(j_cnt);
        for j in 0..j_cnt {
            let v = y[(i, j)];
            if v < 0.0 || v.fract() != 0.0 || v > (usize::MAX as f64) {
                return Err(SoError::InvalidInput(format!(
                    "{context}: entry ({i}, {j}) = {v} must be a non-negative integer category code"
                )));
            }
            row.push(v as usize);
        }
        rows.push(row);
    }
    Ok((rows, j_cnt))
}

fn validate_category_rows(context: &str, y: &[Vec<usize>]) -> SoResult<usize> {
    if y.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let j_cnt = y[0].len();
    if j_cnt == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: rows must have at least 1 manifest item"
        )));
    }
    for (i, row) in y.iter().enumerate() {
        if row.len() != j_cnt {
            return Err(SoError::DimensionMismatch {
                context: format!("{context} row {i} length"),
                expected: j_cnt,
                actual: row.len(),
            });
        }
    }
    Ok(j_cnt)
}

fn resolve_n_categories(
    rows: &[Vec<usize>],
    n_items: usize,
    explicit: Option<&[usize]>,
) -> SoResult<Vec<usize>> {
    if let Some(cats) = explicit {
        if cats.len() != n_items {
            return Err(SoError::DimensionMismatch {
                context: "lca: n_categories length vs manifest items".to_owned(),
                expected: n_items,
                actual: cats.len(),
            });
        }
        for (i, row) in rows.iter().enumerate() {
            for (j, &cat) in row.iter().enumerate() {
                if cat >= cats[j] {
                    return Err(SoError::InvalidInput(format!(
                        "lca: observed category {cat} at ({i}, {j}) >= n_categories[{j}] = {}",
                        cats[j]
                    )));
                }
            }
        }
        Ok(cats.to_vec())
    } else {
        let mut max_cat = vec![0usize; n_items];
        for row in rows {
            for (j, &cat) in row.iter().enumerate() {
                if cat > max_cat[j] {
                    max_cat[j] = cat;
                }
            }
        }
        let mut cats = Vec::with_capacity(n_items);
        for (j, &m) in max_cat.iter().enumerate() {
            let kj = m + 1;
            if kj < 2 {
                return Err(SoError::InvalidInput(format!(
                    "lca: manifest item {j} has only 1 observed category (need >= 2)"
                )));
            }
            cats.push(kj);
        }
        Ok(cats)
    }
}

fn random_lca_init(n_classes: usize, n_cats: &[usize], rng: &mut SoRng) -> LcaParams {
    let mut pi = Vec::with_capacity(n_classes);
    let mut sum_pi = 0.0_f64;
    for _ in 0..n_classes {
        let w = rng.standard_exponential() + 0.1;
        pi.push(w);
        sum_pi += w;
    }
    for v in &mut pi {
        *v /= sum_pi;
    }

    let mut rho = Vec::with_capacity(n_cats.len());
    for &kj in n_cats {
        let mut item = Vec::with_capacity(n_classes);
        for _ in 0..n_classes {
            let mut probs = Vec::with_capacity(kj);
            let mut s = 0.0_f64;
            for _ in 0..kj {
                let w = rng.standard_exponential() + 0.1;
                probs.push(w);
                s += w;
            }
            for v in &mut probs {
                *v /= s;
            }
            item.push(probs);
        }
        rho.push(item);
    }
    LcaParams { pi, rho }
}

fn split_lca_params(null: &LcaParams, n_cats: &[usize]) -> LcaParams {
    let c0 = null.pi.len();
    // Split the largest mixing-weight class into two slightly perturbed copies.
    let mut split_idx = 0usize;
    let mut best_pi = -1.0_f64;
    for (c, &w) in null.pi.iter().enumerate() {
        if w > best_pi {
            best_pi = w;
            split_idx = c;
        }
    }

    let mut pi = Vec::with_capacity(c0 + 1);
    for (c, &w) in null.pi.iter().enumerate() {
        if c == split_idx {
            pi.push(0.5 * w);
        } else {
            pi.push(w);
        }
    }
    pi.push(0.5 * null.pi[split_idx]);

    let mut rho = Vec::with_capacity(n_cats.len());
    for (j, &kj) in n_cats.iter().enumerate() {
        let mut item = null.rho[j].clone();
        let mut copy_a = item[split_idx].clone();
        let mut copy_b = item[split_idx].clone();
        let eps = 0.05;
        let uniform = 1.0 / (kj as f64);
        for k in 0..kj {
            let shift = if k.is_multiple_of(2) { eps } else { -eps };
            copy_a[k] = (copy_a[k] * (1.0 - eps) + uniform * eps + shift * 0.25).max(1e-6);
            copy_b[k] = (copy_b[k] * (1.0 - eps) + uniform * eps - shift * 0.25).max(1e-6);
        }
        let sa: f64 = copy_a.iter().sum();
        let sb: f64 = copy_b.iter().sum();
        for v in &mut copy_a {
            *v /= sa;
        }
        for v in &mut copy_b {
            *v /= sb;
        }
        item[split_idx] = copy_a;
        item.push(copy_b);
        rho.push(item);
    }

    LcaParams { pi, rho }
}

fn lca_e_step(rows: &[Vec<usize>], params: &LcaParams) -> (Mat<f64>, f64) {
    let n = rows.len();
    let c = params.pi.len();
    let n_items = params.rho.len();

    let log_pi: Vec<f64> = params
        .pi
        .iter()
        .map(|&p| if p > 0.0 { p.ln() } else { f64::NEG_INFINITY })
        .collect();
    let log_rho: Vec<Vec<Vec<f64>>> = params
        .rho
        .iter()
        .map(|item| {
            item.iter()
                .map(|cls| {
                    cls.iter()
                        .map(|&p| if p > 0.0 { p.ln() } else { f64::NEG_INFINITY })
                        .collect()
                })
                .collect()
        })
        .collect();

    let mut resp = Mat::<f64>::zeros(n, c);
    let mut ll = NeumaierSum::new();
    let mut log_w = vec![0.0_f64; c];

    for (i, row) in rows.iter().enumerate() {
        for k in 0..c {
            let mut acc = log_pi[k];
            for (j, &cat) in row.iter().enumerate().take(n_items) {
                acc += log_rho[j][k][cat];
            }
            log_w[k] = acc;
        }
        let s_i = logsumexp(&log_w);
        if s_i.is_finite() {
            ll.add(s_i);
            for (k, &lw) in log_w.iter().enumerate() {
                resp[(i, k)] = (lw - s_i).exp();
            }
        } else {
            // Degenerate zero-likelihood fallback: uniform responsibility so EM can recover.
            let u = 1.0 / (c as f64);
            for k in 0..c {
                resp[(i, k)] = u;
            }
            ll.add(-700.0);
        }
    }

    (resp, ll.sum())
}

fn run_lca_em(
    rows: &[Vec<usize>],
    n_cats: &[usize],
    mut params: LcaParams,
    cfg: &LcaConfig,
) -> LcaEmRun {
    let n = rows.len();
    let c = cfg.n_classes;
    let n_items = n_cats.len();
    let kappa = cfg.dirichlet_prior;

    let (mut resp, mut prev_ll) = lca_e_step(rows, &params);
    let mut converged = false;
    let mut iterations = 0usize;

    let mut nk = vec![0.0_f64; c];

    for iter in 1..=cfg.max_iter {
        iterations = iter;
        // M-step.
        for (k, slot) in nk.iter_mut().enumerate() {
            let mut s = NeumaierSum::new();
            for i in 0..n {
                s.add(resp[(i, k)]);
            }
            *slot = s.sum();
        }
        let pi_denom = (n as f64) + (c as f64) * kappa;
        for (k, &n_c) in nk.iter().enumerate() {
            params.pi[k] = (n_c + kappa) / pi_denom;
        }

        for (j, &kj) in n_cats.iter().enumerate().take(n_items) {
            for cls_probs in &mut params.rho[j] {
                cls_probs.fill(kappa);
            }
            for (i, row) in rows.iter().enumerate() {
                let cat = row[j];
                for k in 0..c {
                    params.rho[j][k][cat] += resp[(i, k)];
                }
            }
            for (k, &n_c) in nk.iter().enumerate() {
                let denom = n_c + (kj as f64) * kappa;
                if denom > 0.0 {
                    for slot in &mut params.rho[j][k] {
                        *slot /= denom;
                    }
                } else {
                    let u = 1.0 / (kj as f64);
                    params.rho[j][k].fill(u);
                }
            }
        }

        let (new_resp, new_ll) = lca_e_step(rows, &params);
        resp = new_resp;
        let diff = (new_ll - prev_ll).abs();
        prev_ll = new_ll;
        if diff <= cfg.tol * (1.0 + new_ll.abs()) {
            converged = true;
            break;
        }
    }

    LcaEmRun {
        params,
        resp,
        log_lik: prev_ll,
        converged,
        iterations,
    }
}

fn run_lca_em_multistart(
    rows: &[Vec<usize>],
    n_cats: &[usize],
    cfg: &LcaConfig,
    warm_start: Option<LcaParams>,
) -> LcaEmRun {
    let streams = SoRng::seed(cfg.seed).split_streams(cfg.n_init);
    let mut best: Option<LcaEmRun> = None;
    for mut rng in streams {
        let init = random_lca_init(cfg.n_classes, n_cats, &mut rng);
        let run = run_lca_em(rows, n_cats, init, cfg);
        if best.as_ref().is_none_or(|b| run.log_lik > b.log_lik) {
            best = Some(run);
        }
    }
    if let Some(ws) = warm_start {
        let run = run_lca_em(rows, n_cats, ws, cfg);
        if best.as_ref().is_none_or(|b| run.log_lik > b.log_lik) {
            best = Some(run);
        }
    }
    match best {
        Some(run) => run,
        None => {
            let mut rng = SoRng::seed(cfg.seed);
            let init = random_lca_init(cfg.n_classes, n_cats, &mut rng);
            run_lca_em(rows, n_cats, init, cfg)
        }
    }
}

fn simulate_lca_data(
    params: &LcaParams,
    n_cats: &[usize],
    n_obs: usize,
    rng: &mut SoRng,
) -> Vec<Vec<usize>> {
    let n_items = n_cats.len();
    let mut out = Vec::with_capacity(n_obs);
    for _ in 0..n_obs {
        let cls = sample_categorical(&params.pi, rng);
        let mut row = Vec::with_capacity(n_items);
        for item_probs in params.rho.iter().take(n_items) {
            row.push(sample_categorical(&item_probs[cls], rng));
        }
        out.push(row);
    }
    out
}

#[inline]
fn sample_categorical(probs: &[f64], rng: &mut SoRng) -> usize {
    let u = rng.next_f64();
    let mut cdf = 0.0_f64;
    for (idx, &p) in probs.iter().enumerate() {
        cdf += p;
        if u < cdf {
            return idx;
        }
    }
    probs.len().saturating_sub(1)
}

fn finalize_lca_fit(
    rows: &[Vec<usize>],
    n_cats: &[usize],
    run: LcaEmRun,
    n_obs: usize,
    n_items: usize,
) -> LcaFit {
    let c = run.params.pi.len();
    // Canonical ordering: descending class mixing weight (tie-break by item 0 cat 0 prob).
    let mut order: Vec<usize> = (0..c).collect();
    order.sort_by(|&a, &b| {
        run.params.pi[b]
            .total_cmp(&run.params.pi[a])
            .then_with(|| run.params.rho[0][b][0].total_cmp(&run.params.rho[0][a][0]))
    });

    let class_probs: Vec<f64> = order.iter().map(|&k| run.params.pi[k]).collect();
    let mut item_probs = Vec::with_capacity(n_items);
    for (j, &kj) in n_cats.iter().enumerate() {
        let mut m = Mat::<f64>::zeros(c, kj);
        for (new_c, &old_c) in order.iter().enumerate() {
            for cat in 0..kj {
                m[(new_c, cat)] = run.params.rho[j][old_c][cat];
            }
        }
        item_probs.push(m);
    }

    let mut responsibilities = Mat::<f64>::zeros(n_obs, c);
    for i in 0..n_obs {
        for (new_c, &old_c) in order.iter().enumerate() {
            responsibilities[(i, new_c)] = run.resp[(i, old_c)];
        }
    }
    let predicted_class = argmax_rows(responsibilities.as_ref());

    let sum_km1: usize = n_cats.iter().map(|&kj| kj - 1).sum();
    let n_params = (c - 1) + c * sum_km1;
    let (aic, bic) = aic_bic(run.log_lik, n_params, n_obs);
    let abic = compute_abic(run.log_lik, n_params, n_obs);
    let entropy = compute_relative_entropy(responsibilities.as_ref());

    // Exact pattern G^2 and O(N) all-cells Pearson chi^2 = sum_{obs p} n_p^2 / (N * P_hat(p)) - N.
    let mut pattern_counts: BTreeMap<&[usize], usize> = BTreeMap::new();
    for row in rows {
        *pattern_counts.entry(row.as_slice()).or_insert(0) += 1;
    }

    let nf = n_obs as f64;
    let mut g2_sum = NeumaierSum::new();
    let mut chi2_sum = NeumaierSum::new();
    for (pattern, count) in pattern_counts {
        let mut p_hat = 0.0_f64;
        for cls in 0..c {
            let mut prod = class_probs[cls];
            for (j, &cat) in pattern.iter().enumerate() {
                prod *= item_probs[j][(cls, cat)];
            }
            p_hat += prod;
        }
        let expected = nf * p_hat;
        let obs = count as f64;
        if expected > 0.0 {
            g2_sum.add(2.0 * obs * (obs / expected).ln());
            chi2_sum.add((obs * obs) / expected);
        }
    }
    let g2_stat = g2_sum.sum().max(0.0);
    let pearson_chi2 = (chi2_sum.sum() - nf).max(0.0);

    let total_cells = n_cats.iter().copied().fold(1usize, usize::saturating_mul);
    let df_gof = total_cells.saturating_sub(1).saturating_sub(n_params);

    LcaFit {
        n_obs,
        n_items,
        n_classes: c,
        n_categories: n_cats.to_vec(),
        class_probs,
        item_probs,
        responsibilities,
        predicted_class,
        log_likelihood: run.log_lik,
        n_params,
        aic,
        bic,
        abic,
        entropy,
        g2_stat,
        pearson_chi2,
        df_gof,
        converged: run.converged,
        iterations: run.iterations,
    }
}

fn argmax_rows(m: MatRef<'_, f64>) -> Vec<usize> {
    let n = m.nrows();
    let c = m.ncols();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut best_k = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for k in 0..c {
            let v = m[(i, k)];
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        out.push(best_k);
    }
    out
}

// =============================================================================
// 2. Gaussian Latent Profile Analysis (`LpaModel`)
// =============================================================================

/// Covariance structure parameterization for Gaussian [`LpaModel`] (`tidyLPA` / `mclust` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LpaCovProfile {
    /// Equal variances across profiles, zero covariances (`EEI`, tidyLPA Model 1).
    #[default]
    EqualDiag,
    /// Varying variances across profiles, zero covariances (`VVI`, tidyLPA Model 2).
    FreeDiag,
    /// Equal full covariance matrix across profiles (`EEE`, tidyLPA Model 3).
    EqualFull,
    /// Varying full covariance matrices across profiles (`VVV`, tidyLPA Model 6).
    FreeFull,
}

/// Configuration for Gaussian [`LpaModel`] EM estimation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LpaConfig {
    /// Number of latent profiles $C \ge 1$ (default `2`).
    pub n_profiles: usize,
    /// Covariance structure parameterization (default [`LpaCovProfile::EqualDiag`]).
    pub profile: LpaCovProfile,
    /// Spectral / variance floor $\tau_{\text{cov}} > 0$ ensuring SPD covariances (default `1e-6`).
    pub reg_covar: f64,
    /// Number of $k$-means++ random EM restarts run in parallel (default `10`).
    pub n_init: usize,
    /// Maximum EM iterations per restart (default `300`).
    pub max_iter: usize,
    /// Relative log-likelihood convergence tolerance (default `1e-6`).
    pub tol: f64,
    /// Base deterministic PRNG seed (default `42`).
    pub seed: u64,
}

impl Default for LpaConfig {
    fn default() -> Self {
        Self {
            n_profiles: 2,
            profile: LpaCovProfile::EqualDiag,
            reg_covar: 1e-6,
            n_init: 10,
            max_iter: 300,
            tol: 1e-6,
            seed: 42,
        }
    }
}

impl LpaConfig {
    /// Start a fluent [`LpaConfigBuilder`].
    #[must_use]
    pub fn builder() -> LpaConfigBuilder {
        LpaConfigBuilder {
            inner: Self::default(),
        }
    }

    /// Validate all LPA hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if any parameter is out of domain.
    pub fn validate(&self) -> SoResult<()> {
        if self.n_profiles == 0 {
            return Err(SoError::InvalidInput(
                "lpa: n_profiles must be >= 1".to_owned(),
            ));
        }
        if self.n_init == 0 {
            return Err(SoError::InvalidInput("lpa: n_init must be >= 1".to_owned()));
        }
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "lpa: max_iter must be >= 1".to_owned(),
            ));
        }
        validate_positive("lpa.reg_covar", self.reg_covar)?;
        validate_positive("lpa.tol", self.tol)?;
        Ok(())
    }
}

/// Fluent builder for [`LpaConfig`].
#[derive(Debug, Clone, Default)]
pub struct LpaConfigBuilder {
    inner: LpaConfig,
}

impl LpaConfigBuilder {
    /// Set the number of latent profiles $C$.
    #[must_use]
    pub fn with_n_profiles(mut self, n_profiles: usize) -> Self {
        self.inner.n_profiles = n_profiles;
        self
    }

    /// Set the covariance structure parameterization.
    #[must_use]
    pub fn with_profile(mut self, profile: LpaCovProfile) -> Self {
        self.inner.profile = profile;
        self
    }

    /// Set the variance / spectral floor $\tau_{\text{cov}} > 0$.
    #[must_use]
    pub fn with_reg_covar(mut self, reg_covar: f64) -> Self {
        self.inner.reg_covar = reg_covar;
        self
    }

    /// Set the number of parallel $k$-means++ restarts.
    #[must_use]
    pub fn with_n_init(mut self, n_init: usize) -> Self {
        self.inner.n_init = n_init;
        self
    }

    /// Set the maximum EM iterations.
    #[must_use]
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.inner.max_iter = max_iter;
        self
    }

    /// Set the log-likelihood convergence tolerance.
    #[must_use]
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.inner.tol = tol;
        self
    }

    /// Set the base PRNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.inner.seed = seed;
        self
    }
}

impl ConfigBuilder for LpaConfigBuilder {
    type Config = LpaConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.inner.validate()?;
        Ok(self.inner)
    }
}

/// Fitted Gaussian Latent Profile Analysis model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LpaFit {
    /// Number of observations $N$.
    pub n_obs: usize,
    /// Number of continuous indicators $D$.
    pub n_features: usize,
    /// Number of latent profiles $C$.
    pub n_profiles: usize,
    /// Covariance parameterization (`EqualDiag`/`FreeDiag`/`EqualFull`/`FreeFull`).
    pub profile: LpaCovProfile,
    /// Profile mixing weights $\pi_c$ summing to $1$ (sorted descending).
    pub weights: Vec<f64>,
    /// Profile mean matrix $\mu \in \mathbb{R}^{C \times D}$.
    #[serde(with = "serde_mat")]
    pub means: Mat<f64>,
    /// Per-profile $D \times D$ covariance matrices (identical across profiles for `Equal*`).
    #[serde(with = "serde_vec_mat")]
    pub covariances: Vec<Mat<f64>>,
    /// Posterior profile membership responsibilities $\gamma_{ic}$ ($N \times C$).
    #[serde(with = "serde_mat")]
    pub responsibilities: Mat<f64>,
    /// Modal predicted profile index per observation.
    pub predicted_profile: Vec<usize>,
    /// Maximized log-likelihood $\ell(\hat{\theta})$.
    pub log_likelihood: f64,
    /// Number of free parameters $p_{\text{free}}$.
    pub n_params: usize,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Sample-size-adjusted BIC.
    pub abic: f64,
    /// Relative classification entropy $E_{\text{rel}} \in \[0, 1\]$.
    pub entropy: f64,
    /// Whether the winning EM restart converged within `max_iter`.
    pub converged: bool,
    /// Number of EM iterations executed by the winning restart.
    pub iterations: usize,
}

/// Entry-point estimator for Gaussian Latent Profile Analysis (`tidyLPA` parity).
#[derive(Debug, Clone, Copy, Default)]
pub struct LpaModel;

impl LpaModel {
    /// Start a fluent [`LpaConfigBuilder`].
    #[must_use]
    pub fn builder() -> LpaConfigBuilder {
        LpaConfig::builder()
    }

    /// Fit a Gaussian Latent Profile model on continuous indicators `x` ($N \times D$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x` is empty, non-finite, has fewer rows than `n_profiles`,
    /// or `cfg` is invalid.
    pub fn fit(x: MatRef<'_, f64>, cfg: &LpaConfig) -> SoResult<LpaFit> {
        cfg.validate()?;
        validate_data_mat("lpa::fit", x, cfg.n_profiles, 1)?;
        Self::fit_inner(x, cfg, None)
    }

    /// Run a parallel parametric Bootstrap Likelihood Ratio Test (BLRT) comparing
    /// `c_null` latent profiles ($H_0$) against `c_null + 1` profiles ($H_1$) on `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are invalid.
    pub fn blrt(
        x: MatRef<'_, f64>,
        c_null: usize,
        n_boot: usize,
        cfg: &LpaConfig,
    ) -> SoResult<BlrtResult> {
        if c_null == 0 {
            return Err(SoError::InvalidInput(
                "lpa::blrt: c_null must be >= 1".to_owned(),
            ));
        }
        if n_boot == 0 {
            return Err(SoError::InvalidInput(
                "lpa::blrt: n_boot must be >= 1".to_owned(),
            ));
        }
        cfg.validate()?;
        let c_alt = c_null + 1;
        validate_data_mat("lpa::blrt", x, c_alt, 1)?;

        let mut cfg_null = cfg.clone();
        cfg_null.n_profiles = c_null;
        let mut cfg_alt = cfg.clone();
        cfg_alt.n_profiles = c_alt;

        let fit_null = Self::fit_inner(x, &cfg_null, None)?;
        let null_params = LpaParams::from_fit(&fit_null);
        let alt_warm = split_lpa_params(&null_params, cfg.reg_covar);
        let fit_alt = Self::fit_inner(x, &cfg_alt, Some(alt_warm))?;
        let lr_obs = (2.0 * (fit_alt.log_likelihood - fit_null.log_likelihood)).max(0.0);

        // Pre-factor Cholesky of each null profile covariance for exact MVN simulation.
        let chols: Vec<Mat<f64>> = fit_null
            .covariances
            .iter()
            .map(|cov| {
                let chol = CholeskySolver::factor(cov.as_ref())?;
                Ok(chol.lower_factor().to_owned_mat())
            })
            .collect::<SoResult<Vec<_>>>()?;

        let n = x.nrows();
        let d = x.ncols();
        let streams = SoRng::seed(cfg.seed.wrapping_add(0xB1A7_0002)).split_streams(n_boot);
        let boot_res: SoResult<Vec<f64>> = streams
            .into_par_iter()
            .enumerate()
            .map(|(b, mut rng)| {
                let mut sim = Mat::<f64>::zeros(n, d);
                let mut z = vec![0.0_f64; d];
                for i in 0..n {
                    let cls = sample_categorical(&fit_null.weights, &mut rng);
                    for slot in &mut z {
                        *slot = rng.standard_normal();
                    }
                    let l_mat = &chols[cls];
                    for a in 0..d {
                        let mut val = fit_null.means[(cls, a)];
                        for col in 0..=a {
                            val += l_mat[(a, col)] * z[col];
                        }
                        sim[(i, a)] = val;
                    }
                }

                let mut b_cfg_null = cfg_null.clone();
                b_cfg_null.seed = cfg.seed.wrapping_add(((b + 1) as u64).wrapping_mul(7919));
                let mut b_cfg_alt = cfg_alt.clone();
                b_cfg_alt.seed = b_cfg_null.seed.wrapping_add(104_729);

                let null_run =
                    run_lpa_multistart(sim.as_ref(), &b_cfg_null, Some(null_params.clone()))?;
                let alt_warm_b = split_lpa_params(&null_run.params, cfg.reg_covar);
                let alt_run = run_lpa_multistart(sim.as_ref(), &b_cfg_alt, Some(alt_warm_b))?;
                Ok((2.0 * (alt_run.log_lik - null_run.log_lik)).max(0.0))
            })
            .collect();
        let boot_lr_stats = boot_res?;

        let exceed = boot_lr_stats.iter().filter(|&&lr| lr >= lr_obs).count();
        let p_value = ((1 + exceed) as f64) / ((n_boot + 1) as f64);

        let test = HypothesisTest {
            test_name: format!("LPA Parametric Bootstrap LRT ({c_null} vs {c_alt} profiles)"),
            statistic: lr_obs,
            p_value,
            df: None,
            alternative: Alternative::Greater,
            estimate: Some(fit_alt.log_likelihood - fit_null.log_likelihood),
            null_value: Some(0.0),
            conf_int: None,
        };

        Ok(BlrtResult {
            c_null,
            c_alt,
            ll_null: fit_null.log_likelihood,
            ll_alt: fit_alt.log_likelihood,
            lr_stat: lr_obs,
            p_value,
            n_boot,
            boot_lr_stats,
            test,
        })
    }

    fn fit_inner(
        x: MatRef<'_, f64>,
        cfg: &LpaConfig,
        warm_start: Option<LpaParams>,
    ) -> SoResult<LpaFit> {
        let n = x.nrows();
        let d = x.ncols();
        let x_rm = LpaRowMajor::from_mat_ref(x);
        let (x_data, x_stride) = x_rm.as_parts();
        let max_x_span_sq = compute_max_span_sq(x_data, x_stride, n, d);

        let streams = SoRng::seed(cfg.seed).split_streams(cfg.n_init);
        let mut jobs: Vec<(Option<LpaParams>, SoRng)> =
            streams.into_iter().map(|rng| (None, rng)).collect();
        if let Some(ws) = warm_start {
            jobs.push((Some(ws), SoRng::seed(cfg.seed.wrapping_add(0x5A5A_5678))));
        }

        let runs = if jobs.len() == 1 {
            let allow_inner_par = n >= 1024 && n.saturating_mul(d) >= 16_384;
            let ctx = LpaDataCtx {
                x_data,
                x_stride,
                n,
                d,
                max_x_span_sq,
                allow_inner_par,
            };
            jobs.into_iter()
                .map(|(ws, mut rng)| run_lpa_em(&ctx, ws, cfg, &mut rng))
                .collect::<SoResult<Vec<_>>>()?
        } else {
            let ctx = LpaDataCtx {
                x_data,
                x_stride,
                n,
                d,
                max_x_span_sq,
                allow_inner_par: false,
            };
            jobs.into_par_iter()
                .map(|(ws, mut rng)| run_lpa_em(&ctx, ws, cfg, &mut rng))
                .collect::<SoResult<Vec<_>>>()?
        };

        let mut best_idx = 0usize;
        let mut best_ll = f64::NEG_INFINITY;
        for (idx, run) in runs.iter().enumerate() {
            if run.log_lik.is_finite() && run.log_lik > best_ll {
                best_ll = run.log_lik;
                best_idx = idx;
            }
        }
        let best = runs
            .into_iter()
            .nth(best_idx)
            .ok_or_else(|| SoError::NumericalInstability("lpa: no EM runs completed".to_owned()))?;

        finalize_lpa_fit(best, n, d, cfg.profile)
    }
}

impl LpaFit {
    /// Compute posterior profile membership probabilities ($N_* \times C$) for `x_new`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x_new` has wrong feature count or non-finite entries.
    pub fn predict_proba(&self, x_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        validate_finite_mat("x_new", x_new)?;
        if x_new.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "LpaFit::predict_proba feature count".to_owned(),
                expected: self.n_features,
                actual: x_new.ncols(),
            });
        }
        let n = x_new.nrows();
        let d = self.n_features;
        let c = self.n_profiles;
        if n == 0 {
            return Ok(Mat::<f64>::zeros(0, c));
        }
        let x_rm = LpaRowMajor::from_mat_ref(x_new);
        let (x_data, x_stride) = x_rm.as_parts();
        let max_x_span_sq = compute_max_span_sq(x_data, x_stride, n, d);
        let allow_fast_inv = (1e-100..=1e100).contains(&max_x_span_sq);
        let params = LpaParams::from_fit(self);
        let needs_mat = matches!(
            self.profile,
            LpaCovProfile::EqualFull | LpaCovProfile::FreeFull
        );
        let eye_d = if needs_mat {
            Some(Mat::<f64>::identity(d, d))
        } else {
            None
        };
        let prepared = LpaPreparedCovs::prepare(
            &params.weights,
            &params.covs,
            self.profile,
            d,
            eye_d.as_ref().map(Mat::as_ref),
            allow_fast_inv,
        )?;
        let mut resp_row = vec![0.0_f64; n * c];
        let mut scratches = vec![LpaEstepScratch::new(LPA_ESTEP_TILE_ROWS, d, c, needs_mat)];
        let _ = lpa_e_step_fused(
            x_data,
            x_stride,
            d,
            c,
            &params.means_row,
            &prepared,
            &mut resp_row,
            &mut scratches,
            n,
        )?;
        Mat::from_row_major_vec(resp_row, n, c).map_err(map_error)
    }

    /// Predict modal latent profile index per row of `x_new`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x_new` is invalid.
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        let resp = self.predict_proba(x_new)?;
        Ok(argmax_rows(resp.as_ref()))
    }
}

impl Predictable<MatRef<'_, f64>> for LpaFit {
    type Output = Vec<usize>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        Self::predict(self, *input)
    }
}

enum LpaRowMajor<'a> {
    Borrowed { data: &'a [f64], stride: usize },
    Owned { data: Vec<f64>, stride: usize },
}

impl<'a> LpaRowMajor<'a> {
    fn from_mat_ref(x: MatRef<'a, f64>) -> Self {
        if let Some((data, stride)) = x.try_strided_row_major() {
            Self::Borrowed { data, stride }
        } else {
            let n = x.nrows();
            let d = x.ncols();
            let mut data = vec![0.0_f64; n * d];
            for i in 0..n {
                let row = &mut data[i * d..(i + 1) * d];
                for (j, slot) in row.iter_mut().enumerate() {
                    *slot = x[(i, j)];
                }
            }
            Self::Owned { data, stride: d }
        }
    }

    #[inline]
    fn as_parts(&self) -> (&[f64], usize) {
        match self {
            Self::Borrowed { data, stride } => (data, *stride),
            Self::Owned { data, stride } => (data.as_slice(), *stride),
        }
    }
}

fn compute_max_span_sq(x_data: &[f64], x_stride: usize, n: usize, d: usize) -> f64 {
    if n == 0 || d == 0 {
        return 0.0;
    }
    let first = &x_data[..d];
    let mut c_min = first.to_vec();
    let mut c_max = first.to_vec();
    for i in 1..n {
        let row = &x_data[i * x_stride..i * x_stride + d];
        for ((mn, mx), &v) in c_min.iter_mut().zip(c_max.iter_mut()).zip(row.iter()) {
            if v < *mn {
                *mn = v;
            }
            if v > *mx {
                *mx = v;
            }
        }
    }
    let mut max_span = 0.0_f64;
    for (&mn, &mx) in c_min.iter().zip(c_max.iter()) {
        let sp = mx - mn;
        if sp > max_span {
            max_span = sp;
        }
    }
    max_span * max_span
}

#[derive(Debug, Clone)]
struct LpaParams {
    weights: Vec<f64>,
    means_row: Vec<f64>, // flat C * D
    covs: Vec<Mat<f64>>, // [C] of D x D
}

impl LpaParams {
    fn from_fit(fit: &LpaFit) -> Self {
        let c = fit.n_profiles;
        let d = fit.n_features;
        let mut means_row = vec![0.0_f64; c * d];
        for k in 0..c {
            for j in 0..d {
                means_row[k * d + j] = fit.means[(k, j)];
            }
        }
        Self {
            weights: fit.weights.clone(),
            means_row,
            covs: fit.covariances.clone(),
        }
    }
}

struct LpaEmRun {
    params: LpaParams,
    resp_row: Vec<f64>,
    log_lik: f64,
    converged: bool,
    iterations: usize,
}

struct LpaDataCtx<'a> {
    x_data: &'a [f64],
    x_stride: usize,
    n: usize,
    d: usize,
    max_x_span_sq: f64,
    allow_inner_par: bool,
}

fn split_lpa_params(null: &LpaParams, reg_covar: f64) -> LpaParams {
    let c0 = null.weights.len();
    let d = null.means_row.len() / c0;
    let mut split_idx = 0usize;
    let mut best_w = -1.0_f64;
    for (c, &w) in null.weights.iter().enumerate() {
        if w > best_w {
            best_w = w;
            split_idx = c;
        }
    }

    let mut weights = Vec::with_capacity(c0 + 1);
    for (c, &w) in null.weights.iter().enumerate() {
        if c == split_idx {
            weights.push(0.5 * w);
        } else {
            weights.push(w);
        }
    }
    weights.push(0.5 * null.weights[split_idx]);

    let mut means_row = Vec::with_capacity((c0 + 1) * d);
    means_row.extend_from_slice(&null.means_row);
    let mut m_b = null.means_row[split_idx * d..(split_idx + 1) * d].to_vec();
    for j in 0..d {
        let sd = null.covs[split_idx][(j, j)].max(reg_covar).sqrt();
        means_row[split_idx * d + j] -= 0.25 * sd;
        m_b[j] += 0.25 * sd;
    }
    means_row.extend_from_slice(&m_b);

    let mut covs = null.covs.clone();
    covs.push(null.covs[split_idx].clone());

    LpaParams {
        weights,
        means_row,
        covs,
    }
}

fn run_lpa_multistart(
    x: MatRef<'_, f64>,
    cfg: &LpaConfig,
    warm_start: Option<LpaParams>,
) -> SoResult<LpaEmRun> {
    let n = x.nrows();
    let d = x.ncols();
    let x_rm = LpaRowMajor::from_mat_ref(x);
    let (x_data, x_stride) = x_rm.as_parts();
    let max_x_span_sq = compute_max_span_sq(x_data, x_stride, n, d);
    let ctx = LpaDataCtx {
        x_data,
        x_stride,
        n,
        d,
        max_x_span_sq,
        allow_inner_par: false,
    };

    let streams = SoRng::seed(cfg.seed).split_streams(cfg.n_init);
    let mut best: Option<LpaEmRun> = None;
    for mut rng in streams {
        let run = run_lpa_em(&ctx, None, cfg, &mut rng)?;
        if best.as_ref().is_none_or(|b| run.log_lik > b.log_lik) {
            best = Some(run);
        }
    }
    if let Some(ws) = warm_start {
        let mut rng = SoRng::seed(cfg.seed.wrapping_add(0x5A5A_5678));
        let run = run_lpa_em(&ctx, Some(ws), cfg, &mut rng)?;
        if best.as_ref().is_none_or(|b| run.log_lik > b.log_lik) {
            best = Some(run);
        }
    }
    best.ok_or_else(|| SoError::NumericalInstability("lpa: no EM runs completed".to_owned()))
}

fn kmeans_pp_centers_rm(
    x_data: &[f64],
    x_stride: usize,
    n: usize,
    d: usize,
    c: usize,
    rng: &mut SoRng,
) -> SoResult<Vec<f64>> {
    let mut means_row = vec![0.0_f64; c * d];
    let first = rng.gen_range_usize(n)?;
    means_row[..d].copy_from_slice(&x_data[first * x_stride..first * x_stride + d]);

    let mut min_dist2 = vec![f64::INFINITY; n];
    for k in 1..c {
        let prev = &means_row[(k - 1) * d..k * d];
        let mut total_d2 = 0.0_f64;
        for (i, slot) in min_dist2.iter_mut().enumerate() {
            let row = &x_data[i * x_stride..i * x_stride + d];
            let mut dist2 = 0.0_f64;
            for (&xv, &mv) in row.iter().zip(prev.iter()) {
                let diff = xv - mv;
                dist2 += diff * diff;
            }
            if dist2 < *slot {
                *slot = dist2;
            }
            total_d2 += *slot;
        }
        let next_idx = if total_d2 > 0.0 && total_d2.is_finite() {
            let target = rng.next_f64() * total_d2;
            let mut acc = 0.0_f64;
            let mut chosen = n - 1;
            for (i, &d2) in min_dist2.iter().enumerate() {
                acc += d2;
                if acc >= target {
                    chosen = i;
                    break;
                }
            }
            chosen
        } else {
            rng.gen_range_usize(n)?
        };
        means_row[k * d..(k + 1) * d]
            .copy_from_slice(&x_data[next_idx * x_stride..next_idx * x_stride + d]);
    }
    Ok(means_row)
}

/// Multiple of `NR = 6` keeping L2-resident `d x TILE_ROWS` BLAS-3 whitening panels.
const LPA_ESTEP_TILE_ROWS: usize = 192;

#[inline]
fn sq_norm_contiguous(v: &[f64]) -> f64 {
    let mut q0 = 0.0_f64;
    let mut q1 = 0.0_f64;
    let mut q2 = 0.0_f64;
    let mut q3 = 0.0_f64;
    let (chunks, rem) = v.as_chunks::<4>();
    for ch in chunks {
        q0 += ch[0] * ch[0];
        q1 += ch[1] * ch[1];
        q2 += ch[2] * ch[2];
        q3 += ch[3] * ch[3];
    }
    let mut tail = 0.0_f64;
    for &x in rem {
        tail += x * x;
    }
    ((q0 + q1) + (q2 + q3)) + tail
}

struct LpaEstepScratch {
    d_buf: Vec<f64>,
    z_buf: Vec<f64>,
    tile_lw: Vec<f64>,
    prod_ws: ProductWorkspace,
}

impl LpaEstepScratch {
    fn new(tile_rows: usize, d: usize, c: usize, needs_mat: bool) -> Self {
        Self {
            d_buf: if needs_mat {
                vec![0.0_f64; tile_rows * d]
            } else {
                Vec::new()
            },
            z_buf: if needs_mat {
                vec![0.0_f64; tile_rows * d]
            } else {
                Vec::new()
            },
            tile_lw: vec![0.0_f64; tile_rows * c],
            prod_ws: ProductWorkspace::default(),
        }
    }
}

enum LpaCholFactor {
    FastInv {
        inv_l: Mat<f64>,
        chol: CholeskySolver,
    },
    Fallback(CholeskySolver),
}

impl LpaCholFactor {
    fn build(
        cov: MatRef<'_, f64>,
        eye_d: MatRef<'_, f64>,
        allow_fast_inv: bool,
    ) -> SoResult<(Self, f64)> {
        let chol = CholeskySolver::factor_with_par(cov, Par::Seq)?;
        let log_det = chol.log_det();
        if allow_fast_inv
            && let Ok(inv_l) = chol.solve_lower_mat(eye_d)
            && validate_finite_mat("inv_l", inv_l.as_ref()).is_ok()
        {
            return Ok((Self::FastInv { inv_l, chol }, log_det));
        }
        Ok((Self::Fallback(chol), log_det))
    }

    fn whiten_tile_into(
        &self,
        d_slice: &[f64],
        z_dst: &mut [f64],
        d: usize,
        kb: usize,
        prod_ws: &mut ProductWorkspace,
    ) -> SoResult<()> {
        let d_ref = mat_ref_col_major(d_slice, d, kb)?;
        let chol_fb = match self {
            Self::FastInv { inv_l, chol } => {
                let z_mut = MatMut::from_col_major_slice_mut(z_dst, d, kb).map_err(map_error)?;
                match prod_ws.mul_into(0.0, z_mut, 1.0, inv_l.as_ref(), d_ref) {
                    Ok(()) => return Ok(()),
                    Err(SoError::NumericalInstability(_)) => chol,
                    Err(e) => return Err(e),
                }
            }
            Self::Fallback(chol) => chol,
        };
        let z_mat = chol_fb.solve_lower_mat(d_ref)?;
        if let Some(src) = z_mat.try_as_col_major_slice() {
            z_dst.copy_from_slice(src);
        } else {
            for col in 0..kb {
                let dst_col = &mut z_dst[col * d..(col + 1) * d];
                for (j, slot) in dst_col.iter_mut().enumerate() {
                    *slot = z_mat[(j, col)];
                }
            }
        }
        Ok(())
    }
}

enum LpaPreparedCovs {
    Diag {
        inv_vars: Vec<Vec<f64>>,
        bases: Vec<f64>,
    },
    EqualFull {
        factor: LpaCholFactor,
        bases: Vec<f64>,
    },
    FreeFull {
        factors: Vec<LpaCholFactor>,
        bases: Vec<f64>,
    },
}

impl LpaPreparedCovs {
    fn prepare(
        weights: &[f64],
        covs: &[Mat<f64>],
        profile: LpaCovProfile,
        d: usize,
        eye_d: Option<MatRef<'_, f64>>,
        allow_fast_inv: bool,
    ) -> SoResult<Self> {
        let c = weights.len();
        let const_term = -(d as f64) * HALF_LN_2PI;
        match profile {
            LpaCovProfile::EqualDiag | LpaCovProfile::FreeDiag => {
                let mut inv_vars = Vec::with_capacity(c);
                let mut bases = Vec::with_capacity(c);
                for (&wk, cov_k) in weights.iter().zip(covs.iter()) {
                    let mut ld = 0.0_f64;
                    let mut iv = vec![0.0_f64; d];
                    for (j, slot) in iv.iter_mut().enumerate() {
                        let v = cov_k[(j, j)].max(1e-300);
                        ld += v.ln();
                        *slot = 1.0 / v;
                    }
                    bases.push(wk.max(1e-300).ln() + const_term - 0.5 * ld);
                    inv_vars.push(iv);
                }
                Ok(Self::Diag { inv_vars, bases })
            }
            LpaCovProfile::EqualFull => {
                let owned_eye;
                let eye_ref = match eye_d {
                    Some(r) => r,
                    None => {
                        owned_eye = Mat::<f64>::identity(d, d);
                        owned_eye.as_ref()
                    }
                };
                let (factor, log_det) =
                    LpaCholFactor::build(covs[0].as_ref(), eye_ref, allow_fast_inv)?;
                let shared_tail = const_term - 0.5 * log_det;
                let bases = weights
                    .iter()
                    .map(|&wk| wk.max(1e-300).ln() + shared_tail)
                    .collect();
                Ok(Self::EqualFull { factor, bases })
            }
            LpaCovProfile::FreeFull => {
                let owned_eye;
                let eye_ref = match eye_d {
                    Some(r) => r,
                    None => {
                        owned_eye = Mat::<f64>::identity(d, d);
                        owned_eye.as_ref()
                    }
                };
                let mut factors = Vec::with_capacity(c);
                let mut bases = Vec::with_capacity(c);
                for (&wk, cov_k) in weights.iter().zip(covs.iter()) {
                    let (fac, log_det) =
                        LpaCholFactor::build(cov_k.as_ref(), eye_ref, allow_fast_inv)?;
                    bases.push(wk.max(1e-300).ln() + const_term - 0.5 * log_det);
                    factors.push(fac);
                }
                Ok(Self::FreeFull { factors, bases })
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation tiled BLAS-3 E-step chunk kernel"
)]
fn lpa_e_step_chunk(
    x_data: &[f64],
    x_stride: usize,
    chunk_start: usize,
    d: usize,
    c: usize,
    means_row: &[f64],
    prepared: &LpaPreparedCovs,
    resp_chunk: &mut [f64],
    scratch: &mut LpaEstepScratch,
) -> SoResult<f64> {
    let chunk_len = resp_chunk.len() / c;
    let mut ll = NeumaierSum::new();
    let mut local_r = 0usize;

    while local_r < chunk_len {
        let kb = (chunk_len - local_r).min(LPA_ESTEP_TILE_ROWS);
        let global_r0 = chunk_start + local_r;
        let tile_lw = &mut scratch.tile_lw[..kb * c];

        match prepared {
            LpaPreparedCovs::Diag { inv_vars, bases } => {
                for (k, (iv_k, &base_k)) in inv_vars.iter().zip(bases.iter()).enumerate() {
                    let mu_k = &means_row[k * d..(k + 1) * d];
                    for row_i in 0..kb {
                        let x_row = &x_data
                            [(global_r0 + row_i) * x_stride..(global_r0 + row_i) * x_stride + d];
                        let mut quad = 0.0_f64;
                        for ((&xv, &mv), &iv) in x_row.iter().zip(mu_k.iter()).zip(iv_k.iter()) {
                            let diff = xv - mv;
                            quad += (diff * diff) * iv;
                        }
                        tile_lw[row_i * c + k] = base_k - 0.5 * quad;
                    }
                }
            }
            LpaPreparedCovs::EqualFull { factor, bases } => {
                let d_slice = &mut scratch.d_buf[..kb * d];
                let z_slice = &mut scratch.z_buf[..kb * d];
                for (k, &base_k) in bases.iter().enumerate() {
                    let mu_k = &means_row[k * d..(k + 1) * d];
                    for row_i in 0..kb {
                        let x_row = &x_data
                            [(global_r0 + row_i) * x_stride..(global_r0 + row_i) * x_stride + d];
                        let d_col = &mut d_slice[row_i * d..(row_i + 1) * d];
                        for ((dst, &xv), &mv) in d_col.iter_mut().zip(x_row.iter()).zip(mu_k.iter())
                        {
                            *dst = xv - mv;
                        }
                    }
                    factor.whiten_tile_into(d_slice, z_slice, d, kb, &mut scratch.prod_ws)?;
                    for row_i in 0..kb {
                        let quad = sq_norm_contiguous(&z_slice[row_i * d..(row_i + 1) * d]);
                        tile_lw[row_i * c + k] = base_k - 0.5 * quad;
                    }
                }
            }
            LpaPreparedCovs::FreeFull { factors, bases } => {
                let d_slice = &mut scratch.d_buf[..kb * d];
                let z_slice = &mut scratch.z_buf[..kb * d];
                for (k, (fac, &base_k)) in factors.iter().zip(bases.iter()).enumerate() {
                    let mu_k = &means_row[k * d..(k + 1) * d];
                    for row_i in 0..kb {
                        let x_row = &x_data
                            [(global_r0 + row_i) * x_stride..(global_r0 + row_i) * x_stride + d];
                        let d_col = &mut d_slice[row_i * d..(row_i + 1) * d];
                        for ((dst, &xv), &mv) in d_col.iter_mut().zip(x_row.iter()).zip(mu_k.iter())
                        {
                            *dst = xv - mv;
                        }
                    }
                    fac.whiten_tile_into(d_slice, z_slice, d, kb, &mut scratch.prod_ws)?;
                    for row_i in 0..kb {
                        let quad = sq_norm_contiguous(&z_slice[row_i * d..(row_i + 1) * d]);
                        tile_lw[row_i * c + k] = base_k - 0.5 * quad;
                    }
                }
            }
        }

        // Subtract per-row logsumexp in place, then vectorized VML exp into resp_chunk.
        for row_i in 0..kb {
            let lw_row = &mut tile_lw[row_i * c..(row_i + 1) * c];
            let s_i = logsumexp(lw_row);
            ll.add(s_i);
            for slot in lw_row.iter_mut() {
                *slot -= s_i;
            }
        }
        let r_dst = &mut resp_chunk[local_r * c..(local_r + kb) * c];
        vml_exp_into(tile_lw, r_dst)?;
        local_r += kb;
    }

    Ok(ll.sum())
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation tiled E-step dispatcher"
)]
fn lpa_e_step_fused(
    x_data: &[f64],
    x_stride: usize,
    d: usize,
    c: usize,
    means_row: &[f64],
    prepared: &LpaPreparedCovs,
    resp_row: &mut [f64],
    scratches: &mut [LpaEstepScratch],
    chunk_rows: usize,
) -> SoResult<f64> {
    if scratches.len() <= 1 {
        return lpa_e_step_chunk(
            x_data,
            x_stride,
            0,
            d,
            c,
            means_row,
            prepared,
            resp_row,
            &mut scratches[0],
        );
    }
    let partials: Vec<SoResult<f64>> = resp_row
        .par_chunks_mut(chunk_rows * c)
        .zip(scratches.par_iter_mut())
        .enumerate()
        .map(|(idx, (r_ch, scr))| {
            lpa_e_step_chunk(
                x_data,
                x_stride,
                idx * chunk_rows,
                d,
                c,
                means_row,
                prepared,
                r_ch,
                scr,
            )
        })
        .collect();
    let mut total = NeumaierSum::new();
    for res in partials {
        total.add(res?);
    }
    Ok(total.sum())
}

/// Exact spectral projection $\mathcal{P}_{\succeq \tau}(S)$ with a fast $O(D^3/3)$ Cholesky
/// certification path: whenever $S - \tau I$ is SPD, $\lambda_{\min}(S) > \tau$ and
/// $\mathcal{P}_{\succeq \tau}(S) \equiv S$ bit-exactly without calling `SymEigSolver`!
fn enforce_spd_floor_in_place(
    cov: &mut Mat<f64>,
    floor: f64,
    shifted_scratch: &mut Mat<f64>,
    eig_ws: &mut Workspace,
) -> SoResult<()> {
    let d = cov.nrows();
    let mut diag_ok = true;
    for a in 0..d {
        if cov[(a, a)] <= floor {
            diag_ok = false;
            break;
        }
    }
    if diag_ok {
        for j in 0..d {
            for i in 0..d {
                shifted_scratch[(i, j)] = if i == j {
                    cov[(i, i)] - floor
                } else {
                    cov[(i, j)]
                };
            }
        }
        if CholeskySolver::factor_with_par(shifted_scratch.as_ref(), Par::Seq).is_ok() {
            return Ok(());
        }
    }
    symmetrize(cov)?;
    SymEigSolver::nearest_psd_in_place(cov.as_mut(), floor, eig_ws)?;
    symmetrize(cov)?;
    Ok(())
}

/// BLAS-3 `gram_xtx_with_par` tiled weighted scatter matrix $W_k = \sum_i \gamma_{ik}(x_i - \mu_k)(x_i - \mu_k)^\top$.
#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation tiled BLAS-3 scatter accumulator"
)]
fn lpa_m_step_scatter_component(
    ctx: &LpaDataCtx<'_>,
    k: usize,
    nk: f64,
    mu_k: &[f64],
    resp_row: &[f64],
    c: usize,
    reg: f64,
    y_tile: &mut [f64],
    tile_cap: usize,
) -> SoResult<Mat<f64>> {
    let n = ctx.n;
    let d = ctx.d;
    let nf = n as f64;
    let x_data = ctx.x_data;
    let x_stride = ctx.x_stride;

    let r_skip = if ctx.max_x_span_sq.is_finite() && ctx.max_x_span_sq > 0.0 {
        (1e-20 * reg * nk / (nf * ctx.max_x_span_sq)).min(1e-24 * nk)
    } else {
        0.0
    };
    let r_gemm_min = r_skip.max(1e-40);

    let mut acc = Mat::<f64>::zeros(d, d);
    let mut tile_count = 0usize;
    let mut tiny_rows: Vec<usize> = Vec::new();

    for i in 0..n {
        let r = resp_row[i * c + k];
        if r <= r_skip {
            continue;
        }
        if r < r_gemm_min {
            tiny_rows.push(i);
            continue;
        }
        let sw = r.sqrt();
        let x_row = &x_data[i * x_stride..i * x_stride + d];
        let dst = &mut y_tile[tile_count * d..(tile_count + 1) * d];
        for ((slot, &xv), &mv) in dst.iter_mut().zip(x_row.iter()).zip(mu_k.iter()) {
            *slot = sw * (xv - mv);
        }
        tile_count += 1;
        if tile_count == tile_cap {
            let y_ref = mat_ref_row_major(&y_tile[..tile_count * d], tile_count, d)?;
            let g = gram_xtx_with_par(y_ref, Par::Seq)?;
            mat_axpy_in_place(1.0, g.as_ref(), acc.as_mut())?;
            tile_count = 0;
        }
    }
    if tile_count > 0 {
        let y_ref = mat_ref_row_major(&y_tile[..tile_count * d], tile_count, d)?;
        let g = gram_xtx_with_par(y_ref, Par::Seq)?;
        mat_axpy_in_place(1.0, g.as_ref(), acc.as_mut())?;
    }
    if !tiny_rows.is_empty() {
        let mut diff = vec![0.0_f64; d];
        for &i in &tiny_rows {
            let r = resp_row[i * c + k];
            let x_row = &x_data[i * x_stride..i * x_stride + d];
            for ((slot, &xv), &mv) in diff.iter_mut().zip(x_row.iter()).zip(mu_k.iter()) {
                *slot = xv - mv;
            }
            for b in 0..d {
                let rb = r * diff[b];
                for a in b..d {
                    acc[(a, b)] += diff[a] * rb;
                }
            }
        }
        mirror_lower_to_upper_in_place(acc.as_mut())?;
    }
    Ok(acc)
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal zero-allocation M-step sharing preallocated tile & spectral workspaces"
)]
fn lpa_m_step_fast(
    ctx: &LpaDataCtx<'_>,
    resp_row: &[f64],
    cfg: &LpaConfig,
    weights: &mut [f64],
    means_row: &mut [f64],
    covs: &mut [Mat<f64>],
    nk_vec: &mut [f64],
    m_tile_bufs: &mut [Vec<f64>],
    tile_cap: usize,
    shifted_scratch: &mut Mat<f64>,
    eig_ws: &mut Workspace,
) -> SoResult<()> {
    let n = ctx.n;
    let d = ctx.d;
    let c = cfg.n_profiles;
    let nf = n as f64;
    let x_data = ctx.x_data;
    let x_stride = ctx.x_stride;
    let par_comp = ctx.allow_inner_par && c > 1 && n.saturating_mul(d) >= 16_384;

    // 1. Weights & means (skipping zero responsibilities).
    if par_comp {
        nk_vec
            .par_iter_mut()
            .zip(means_row.par_chunks_exact_mut(d))
            .enumerate()
            .for_each(|(k, (nk_slot, mean_k))| {
                let mut sum_r = 0.0_f64;
                for i in 0..n {
                    sum_r += resp_row[i * c + k];
                }
                *nk_slot = sum_r;
                if sum_r > 1e-12 {
                    mean_k.fill(0.0);
                    for i in 0..n {
                        let r = resp_row[i * c + k];
                        if r > 0.0 {
                            let x_row = &x_data[i * x_stride..i * x_stride + d];
                            for (m_slot, &xv) in mean_k.iter_mut().zip(x_row.iter()) {
                                *m_slot += r * xv;
                            }
                        }
                    }
                    let inv_nk = 1.0 / sum_r;
                    for m_slot in mean_k.iter_mut() {
                        *m_slot *= inv_nk;
                    }
                }
            });
    } else {
        for (k, (nk_slot, mean_k)) in nk_vec
            .iter_mut()
            .zip(means_row.chunks_exact_mut(d))
            .enumerate()
        {
            let mut sum_r = 0.0_f64;
            for i in 0..n {
                sum_r += resp_row[i * c + k];
            }
            *nk_slot = sum_r;
            if sum_r > 1e-12 {
                mean_k.fill(0.0);
                for i in 0..n {
                    let r = resp_row[i * c + k];
                    if r > 0.0 {
                        let x_row = &x_data[i * x_stride..i * x_stride + d];
                        for (m_slot, &xv) in mean_k.iter_mut().zip(x_row.iter()) {
                            *m_slot += r * xv;
                        }
                    }
                }
                let inv_nk = 1.0 / sum_r;
                for m_slot in mean_k.iter_mut() {
                    *m_slot *= inv_nk;
                }
            }
        }
    }

    let mut w_sum = 0.0_f64;
    for (w_slot, &nk) in weights.iter_mut().zip(nk_vec.iter()) {
        let w = (nk / nf).max(1e-12);
        *w_slot = w;
        w_sum += w;
    }
    for w_slot in weights.iter_mut() {
        *w_slot /= w_sum;
    }

    // 2. Covariances per LpaCovProfile.
    match cfg.profile {
        LpaCovProfile::EqualDiag => {
            let mut diag = vec![0.0_f64; d];
            for k in 0..c {
                let mu_k = &means_row[k * d..(k + 1) * d];
                for i in 0..n {
                    let r = resp_row[i * c + k];
                    if r > 0.0 {
                        let x_row = &x_data[i * x_stride..i * x_stride + d];
                        for ((acc, &xv), &mv) in diag.iter_mut().zip(x_row.iter()).zip(mu_k.iter())
                        {
                            let diff = xv - mv;
                            *acc += r * (diff * diff);
                        }
                    }
                }
            }
            let mut shared = Mat::<f64>::zeros(d, d);
            for (j, &s) in diag.iter().enumerate() {
                shared[(j, j)] = (s / nf).max(cfg.reg_covar);
            }
            for cov_k in covs.iter_mut() {
                *cov_k = shared.clone();
            }
        }
        LpaCovProfile::FreeDiag => {
            for (k, cov_k) in covs.iter_mut().enumerate() {
                let denom = nk_vec[k].max(1e-12);
                let mu_k = &means_row[k * d..(k + 1) * d];
                let mut diag = vec![0.0_f64; d];
                for i in 0..n {
                    let r = resp_row[i * c + k];
                    if r > 0.0 {
                        let x_row = &x_data[i * x_stride..i * x_stride + d];
                        for ((acc, &xv), &mv) in diag.iter_mut().zip(x_row.iter()).zip(mu_k.iter())
                        {
                            let diff = xv - mv;
                            *acc += r * (diff * diff);
                        }
                    }
                }
                let mut m = Mat::<f64>::zeros(d, d);
                for (j, &s) in diag.iter().enumerate() {
                    m[(j, j)] = (s / denom).max(cfg.reg_covar);
                }
                *cov_k = m;
            }
        }
        LpaCovProfile::EqualFull => {
            let mut pooled = Mat::<f64>::zeros(d, d);
            if par_comp {
                let partials: Vec<SoResult<Mat<f64>>> = (0..c)
                    .into_par_iter()
                    .zip(m_tile_bufs.par_iter_mut())
                    .map(|(k, y_tile)| {
                        let mu_k = &means_row[k * d..(k + 1) * d];
                        lpa_m_step_scatter_component(
                            ctx,
                            k,
                            nk_vec[k].max(1e-12),
                            mu_k,
                            resp_row,
                            c,
                            cfg.reg_covar,
                            y_tile,
                            tile_cap,
                        )
                    })
                    .collect();
                for part in partials {
                    let w_k = part?;
                    mat_axpy_in_place(1.0, w_k.as_ref(), pooled.as_mut())?;
                }
            } else {
                for (k, y_tile) in m_tile_bufs.iter_mut().enumerate() {
                    let mu_k = &means_row[k * d..(k + 1) * d];
                    let w_k = lpa_m_step_scatter_component(
                        ctx,
                        k,
                        nk_vec[k].max(1e-12),
                        mu_k,
                        resp_row,
                        c,
                        cfg.reg_covar,
                        y_tile,
                        tile_cap,
                    )?;
                    mat_axpy_in_place(1.0, w_k.as_ref(), pooled.as_mut())?;
                }
            }
            mat_scal_in_place(1.0 / nf, pooled.as_mut())?;
            enforce_spd_floor_in_place(&mut pooled, cfg.reg_covar, shifted_scratch, eig_ws)?;
            for cov_k in covs.iter_mut() {
                *cov_k = pooled.clone();
            }
        }
        LpaCovProfile::FreeFull => {
            if par_comp {
                let results: Vec<SoResult<Mat<f64>>> = (0..c)
                    .into_par_iter()
                    .zip(m_tile_bufs.par_iter_mut())
                    .map(|(k, y_tile)| {
                        let denom = nk_vec[k].max(1e-12);
                        let mu_k = &means_row[k * d..(k + 1) * d];
                        let mut cov_k = lpa_m_step_scatter_component(
                            ctx,
                            k,
                            denom,
                            mu_k,
                            resp_row,
                            c,
                            cfg.reg_covar,
                            y_tile,
                            tile_cap,
                        )?;
                        mat_scal_in_place(1.0 / denom, cov_k.as_mut())?;
                        let mut sh = Mat::<f64>::zeros(d, d);
                        let mut local_ws = Workspace::new();
                        enforce_spd_floor_in_place(
                            &mut cov_k,
                            cfg.reg_covar,
                            &mut sh,
                            &mut local_ws,
                        )?;
                        Ok(cov_k)
                    })
                    .collect();
                for (cov_k, res) in covs.iter_mut().zip(results) {
                    *cov_k = res?;
                }
            } else {
                for (k, (cov_k, y_tile)) in covs.iter_mut().zip(m_tile_bufs.iter_mut()).enumerate()
                {
                    let denom = nk_vec[k].max(1e-12);
                    let mu_k = &means_row[k * d..(k + 1) * d];
                    let mut m = lpa_m_step_scatter_component(
                        ctx,
                        k,
                        denom,
                        mu_k,
                        resp_row,
                        c,
                        cfg.reg_covar,
                        y_tile,
                        tile_cap,
                    )?;
                    mat_scal_in_place(1.0 / denom, m.as_mut())?;
                    enforce_spd_floor_in_place(&mut m, cfg.reg_covar, shifted_scratch, eig_ws)?;
                    *cov_k = m;
                }
            }
        }
    }

    Ok(())
}

fn run_lpa_em(
    ctx: &LpaDataCtx<'_>,
    warm_start: Option<LpaParams>,
    cfg: &LpaConfig,
    rng: &mut SoRng,
) -> SoResult<LpaEmRun> {
    let n = ctx.n;
    let d = ctx.d;
    let c = cfg.n_profiles;
    let x_data = ctx.x_data;
    let x_stride = ctx.x_stride;

    let needs_mat = matches!(
        cfg.profile,
        LpaCovProfile::EqualFull | LpaCovProfile::FreeFull
    );
    let req_chunks = if ctx.allow_inner_par { 4 } else { 1 };
    let chunk_rows = n.div_ceil(req_chunks);
    let actual_chunks = n.div_ceil(chunk_rows);

    let mut scratches: Vec<LpaEstepScratch> = (0..actual_chunks)
        .map(|_| LpaEstepScratch::new(LPA_ESTEP_TILE_ROWS, d, c, needs_mat))
        .collect();
    let eye_d = if needs_mat {
        Some(Mat::<f64>::identity(d, d))
    } else {
        None
    };
    let tile_cap = if needs_mat {
        (16_384 / d.max(1)).clamp(256, 512)
    } else {
        0
    };
    let mut m_tile_bufs: Vec<Vec<f64>> = (0..c).map(|_| vec![0.0_f64; tile_cap * d]).collect();
    let mut shifted_scratch = Mat::<f64>::zeros(d, d);
    let mut eig_ws = Workspace::new();
    let mut nk_vec = vec![0.0_f64; c];
    let mut resp_row = vec![0.0_f64; n * c];
    let allow_fast_inv = (1e-100..=1e100).contains(&ctx.max_x_span_sq);

    let (mut weights, mut means_row, mut covs) = match warm_start {
        Some(ws) => (ws.weights, ws.means_row, ws.covs),
        None => {
            // k-means++ seeding + nearest-center hard assignment + initial M-step!
            let mut means = kmeans_pp_centers_rm(x_data, x_stride, n, d, c, rng)?;
            for i in 0..n {
                let x_row = &x_data[i * x_stride..i * x_stride + d];
                let mut best_k = 0usize;
                let mut best_d2 = f64::INFINITY;
                for k in 0..c {
                    let c_row = &means[k * d..(k + 1) * d];
                    let mut d2 = 0.0_f64;
                    for (&xv, &cv) in x_row.iter().zip(c_row.iter()) {
                        let diff = xv - cv;
                        d2 += diff * diff;
                    }
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_k = k;
                    }
                }
                resp_row[i * c + best_k] = 1.0;
            }
            let mut w = vec![1.0 / (c as f64); c];
            let mut cv = vec![Mat::<f64>::identity(d, d); c];
            lpa_m_step_fast(
                ctx,
                &resp_row,
                cfg,
                &mut w,
                &mut means,
                &mut cv,
                &mut nk_vec,
                &mut m_tile_bufs,
                tile_cap,
                &mut shifted_scratch,
                &mut eig_ws,
            )?;
            (w, means, cv)
        }
    };

    let mut prev_ll = f64::NEG_INFINITY;
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 1..=cfg.max_iter {
        iterations = iter;
        let prepared = LpaPreparedCovs::prepare(
            &weights,
            &covs,
            cfg.profile,
            d,
            eye_d.as_ref().map(Mat::as_ref),
            allow_fast_inv,
        )?;
        let new_ll = lpa_e_step_fused(
            x_data,
            x_stride,
            d,
            c,
            &means_row,
            &prepared,
            &mut resp_row,
            &mut scratches,
            chunk_rows,
        )?;

        if iter > 1 && (new_ll - prev_ll).abs() <= cfg.tol * (1.0 + new_ll.abs()) {
            prev_ll = new_ll;
            converged = true;
            break;
        }
        prev_ll = new_ll;

        lpa_m_step_fast(
            ctx,
            &resp_row,
            cfg,
            &mut weights,
            &mut means_row,
            &mut covs,
            &mut nk_vec,
            &mut m_tile_bufs,
            tile_cap,
            &mut shifted_scratch,
            &mut eig_ws,
        )?;
    }

    Ok(LpaEmRun {
        params: LpaParams {
            weights,
            means_row,
            covs,
        },
        resp_row,
        log_lik: prev_ll,
        converged,
        iterations,
    })
}

fn finalize_lpa_fit(
    run: LpaEmRun,
    n_obs: usize,
    d: usize,
    profile: LpaCovProfile,
) -> SoResult<LpaFit> {
    let c = run.params.weights.len();
    let mut order: Vec<usize> = (0..c).collect();
    order.sort_by(|&a, &b| {
        run.params.weights[b]
            .total_cmp(&run.params.weights[a])
            .then_with(|| run.params.means_row[b * d].total_cmp(&run.params.means_row[a * d]))
    });

    let weights: Vec<f64> = order.iter().map(|&k| run.params.weights[k]).collect();
    let mut means = Mat::<f64>::zeros(c, d);
    let mut covariances = Vec::with_capacity(c);
    for (new_c, &old_c) in order.iter().enumerate() {
        for j in 0..d {
            means[(new_c, j)] = run.params.means_row[old_c * d + j];
        }
        covariances.push(run.params.covs[old_c].clone());
    }

    let mut reordered_resp = vec![0.0_f64; n_obs * c];
    for i in 0..n_obs {
        let src = &run.resp_row[i * c..(i + 1) * c];
        let dst = &mut reordered_resp[i * c..(i + 1) * c];
        for (new_c, &old_c) in order.iter().enumerate() {
            dst[new_c] = src[old_c];
        }
    }
    let responsibilities = Mat::from_row_major_vec(reordered_resp, n_obs, c).map_err(map_error)?;
    let predicted_profile = argmax_rows(responsibilities.as_ref());

    let n_params = match profile {
        LpaCovProfile::EqualDiag => (c - 1) + c * d + d,
        LpaCovProfile::FreeDiag => (c - 1) + 2 * c * d,
        LpaCovProfile::EqualFull => (c - 1) + c * d + (d * (d + 1)) / 2,
        LpaCovProfile::FreeFull => (c - 1) + c * d + (c * d * (d + 1)) / 2,
    };
    let (aic, bic) = aic_bic(run.log_lik, n_params, n_obs);
    let abic = compute_abic(run.log_lik, n_params, n_obs);
    let entropy = compute_relative_entropy(responsibilities.as_ref());

    Ok(LpaFit {
        n_obs,
        n_features: d,
        n_profiles: c,
        profile,
        weights,
        means,
        covariances,
        responsibilities,
        predicted_profile,
        log_likelihood: run.log_lik,
        n_params,
        aic,
        bic,
        abic,
        entropy,
        converged: run.converged,
        iterations: run.iterations,
    })
}
