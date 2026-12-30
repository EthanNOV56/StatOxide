//! Multiple Imputation by Chained Equations (MICE / FCS) built strictly on StatOxide
//! kernel crates (`so-linalg`, `so-optim`, `so-dist`, `so-special`, `so-infer`) with
//! deterministic Rayon parallelism across $m$ chains, zero-leakage out-of-sample
//! [`MiceResult::impute_new_data`], convergence tracing, and direct [`RubinPool`] pooling.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfigBuilder, SoError, SoResult, SoRng};
use so_dist::{ChiSquared, ContinuousDist};
use so_infer::{RubinConfig, RubinMultivarResult, RubinPool, RubinScalarResult};
use so_linalg::{
    Col, ColPivQrSolver, Mat, MatRef, cholesky_with_jitter, col_ref_from_slice, col_to_vec,
    gram_xtwx, gram_xtx, mat_vec_mul, solve_lower_transpose_in_place,
};
use so_optim::{IrlsConfig, IrlsModel, solve_irls};
use so_special::{NeumaierSum, expit};

/// Predictive Mean Matching (PMM) distance matching rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PmmMatchType {
    /// Type 1 (Little 1988 / R `mice` default): match posterior predictions $Z_{\text{mis}}\beta^*$
    /// against OLS predictions $Z_{\text{obs}}\hat{\beta}$.
    #[default]
    Type1,
    /// Type 2: match $Z_{\text{mis}}\beta^*$ against $Z_{\text{obs}}\beta^*$.
    Type2,
}

/// Built-in univariate conditional imputation method for a column in [`MiceEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum MiceMethod {
    /// Predictive Mean Matching with $k$ nearest donors (`donors >= 1`).
    Pmm {
        /// Donor pool size $k$ (default `5`).
        donors: usize,
        /// Type-1 or Type-2 linear-predictor matching rule (default `Type1`).
        match_type: PmmMatchType,
    },
    /// Normal-Inverse-$\chi^2$ Bayesian linear regression (`mice.impute.norm`).
    BayesianLinear,
    /// Penalized Bayesian logistic regression for binary columns (`mice.impute.logreg`).
    BayesianLogit,
    /// Breiman bootstrap CART donor-leaf random forest (`mice.impute.rf`).
    RandomForest {
        /// Number of bootstrap CART trees (default `10`).
        n_trees: usize,
        /// Minimum observations per terminal leaf (default `5`).
        min_leaf: usize,
    },
    /// Simple random bootstrap draw from observed values (`mice.impute.sample`).
    Sample,
}

impl Default for MiceMethod {
    fn default() -> Self {
        Self::Pmm {
            donors: 5,
            match_type: PmmMatchType::Type1,
        }
    }
}

/// Column traversal order within each chained-equations Gibbs sweep.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "order", content = "columns", rename_all = "snake_case")]
pub enum VisitSequence {
    /// Columns in ascending index order `0..p`.
    #[default]
    LeftToRight,
    /// Columns sorted ascending by missingness count `(n_mis[j], j)`.
    Monotone,
    /// Uniformly shuffled column order at each iteration.
    Random,
    /// Explicit custom column visit sequence (each index `< p`).
    Custom(Vec<usize>),
}

/// Configuration for [`MiceEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MiceConfig {
    /// Number of independent imputed datasets $m \ge 1$ (default `5`).
    pub m: usize,
    /// Number of chained-equations Gibbs iterations per chain (`>= 1`, default `10`).
    pub max_iter: usize,
    /// Deterministic 64-bit seed split across chains via `SoRng::seed(seed).split_streams(m)`.
    pub seed: u64,
    /// Default univariate imputation method applied to columns not overridden in `column_methods`.
    pub default_method: MiceMethod,
    /// Per-column method overrides keyed by zero-based column index.
    pub column_methods: BTreeMap<usize, MiceMethod>,
    /// Optional $p \times p$ binary predictor matrix (`predictor_matrix[target][pred]`).
    /// Diagonal entries are always forced to `false`.
    pub predictor_matrix: Option<Vec<Vec<bool>>>,
    /// Column visit order within each sweep (default [`VisitSequence::LeftToRight`]).
    pub visit_sequence: VisitSequence,
}

impl Default for MiceConfig {
    fn default() -> Self {
        Self {
            m: 5,
            max_iter: 10,
            seed: 42,
            default_method: MiceMethod::default(),
            column_methods: BTreeMap::new(),
            predictor_matrix: None,
            visit_sequence: VisitSequence::LeftToRight,
        }
    }
}

impl MiceConfig {
    /// Start a fluent [`MiceConfigBuilder`].
    #[inline]
    #[must_use]
    pub fn builder() -> MiceConfigBuilder {
        MiceConfigBuilder::default()
    }

    /// Validate method and hyperparameter settings.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `m == 0`, `max_iter == 0`, or any method
    /// hyperparameter (`donors`, `n_trees`, `min_leaf`) is zero.
    pub fn validate(&self) -> SoResult<()> {
        if self.m == 0 {
            return Err(SoError::InvalidInput(
                "MiceConfig::m must be >= 1".to_owned(),
            ));
        }
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "MiceConfig::max_iter must be >= 1".to_owned(),
            ));
        }
        validate_method("default_method", self.default_method)?;
        for (&col, &method) in &self.column_methods {
            validate_method(&format!("column_methods[{col}]"), method)?;
        }
        Ok(())
    }
}

fn validate_method(ctx: &str, method: MiceMethod) -> SoResult<()> {
    match method {
        MiceMethod::Pmm { donors: 0, .. } => Err(SoError::InvalidInput(format!(
            "MiceConfig {ctx}: Pmm donors must be >= 1"
        ))),
        MiceMethod::RandomForest { n_trees, min_leaf } if n_trees == 0 || min_leaf == 0 => {
            Err(SoError::InvalidInput(format!(
                "MiceConfig {ctx}: RandomForest n_trees and min_leaf must be >= 1"
            )))
        }
        _ => Ok(()),
    }
}

/// Fluent builder for [`MiceConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, Default)]
pub struct MiceConfigBuilder {
    config: MiceConfig,
}

impl MiceConfigBuilder {
    /// Set the number of imputed datasets $m \ge 1$.
    #[inline]
    #[must_use]
    pub const fn with_m(mut self, m: usize) -> Self {
        self.config.m = m;
        self
    }

    /// Set the number of Gibbs iterations per chain (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.config.max_iter = max_iter;
        self
    }

    /// Set the deterministic 64-bit RNG seed.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Set the default imputation method.
    #[inline]
    #[must_use]
    pub const fn with_default_method(mut self, method: MiceMethod) -> Self {
        self.config.default_method = method;
        self
    }

    /// Set an explicit imputation method for column `col`.
    #[must_use]
    pub fn with_column_method(mut self, col: usize, method: MiceMethod) -> Self {
        self.config.column_methods.insert(col, method);
        self
    }

    /// Set the binary $p \times p$ predictor matrix (`predictor_matrix[target][pred]`).
    #[must_use]
    pub fn with_predictor_matrix(mut self, predictor_matrix: Vec<Vec<bool>>) -> Self {
        self.config.predictor_matrix = Some(predictor_matrix);
        self
    }

    /// Set the column visit order.
    #[must_use]
    pub fn with_visit_sequence(mut self, visit_sequence: VisitSequence) -> Self {
        self.config.visit_sequence = visit_sequence;
        self
    }
}

impl ConfigBuilder for MiceConfigBuilder {
    type Config = MiceConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Internal CART donor-leaf tree node for [`MiceMethod::RandomForest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RfDonorNode {
    feature: Option<usize>,
    threshold: f64,
    left: usize,
    right: usize,
    donors: Vec<f64>,
}

/// Frozen terminal-iteration column imputer used for zero-leakage [`MiceResult::impute_new_data`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FittedColumnImputer {
    /// Frozen Predictive Mean Matching state with sorted training donor pool.
    Pmm {
        /// Posterior coefficient draw $\beta^*$ (with intercept at index 0).
        beta_star: Vec<f64>,
        /// Donor pool size $k$.
        donors: usize,
        /// Sorted training reference `(eta_obs, orig_row_idx, y_obs)`.
        sorted_obs: Vec<(f64, usize, f64)>,
    },
    /// Frozen Normal-Inverse-$\chi^2$ linear regression posterior draw.
    BayesianLinear {
        /// Posterior coefficient draw $\beta^*$.
        beta_star: Vec<f64>,
        /// Posterior residual standard deviation $\sigma^*$.
        sigma_star: f64,
    },
    /// Frozen Bayesian logistic regression posterior draw.
    BayesianLogit {
        /// Posterior coefficient draw $\beta^*$.
        beta_star: Vec<f64>,
        /// Sorted binary class labels `\[v0, v1\]`.
        classes: [f64; 2],
    },
    /// Frozen Breiman bootstrap CART donor-leaf ensemble.
    RandomForest {
        /// Forest of pruned training-donor trees.
        trees: Vec<Vec<RfDonorNode>>,
    },
    /// Frozen observed training pool for simple random sampling.
    Sample {
        /// Training observed values.
        observed_pool: Vec<f64>,
    },
}

impl FittedColumnImputer {
    /// Impute rows whose predictor submatrix is `x_mis` (columns aligned with training predictors)
    /// without refitting or using any test-row response values.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::DimensionMismatch`] on incompatible
    /// predictor dimensions or empty donor pools.
    pub fn impute(&self, x_mis: MatRef<'_, f64>, rng: &mut SoRng) -> SoResult<Vec<f64>> {
        let n_mis = x_mis.nrows();
        let p_pred = x_mis.ncols();
        if n_mis == 0 {
            return Ok(Vec::new());
        }
        match self {
            Self::Pmm {
                beta_star,
                donors,
                sorted_obs,
            } => {
                if beta_star.len() != p_pred + 1 {
                    return Err(SoError::DimensionMismatch {
                        context: "FittedColumnImputer::Pmm predictors".to_owned(),
                        expected: beta_star.len().saturating_sub(1),
                        actual: p_pred,
                    });
                }
                let eta_mis = eval_linear_predictor(x_mis, beta_star);
                pmm_match_donors(sorted_obs, &eta_mis, *donors, rng)
            }
            Self::BayesianLinear {
                beta_star,
                sigma_star,
            } => {
                if beta_star.len() != p_pred + 1 {
                    return Err(SoError::DimensionMismatch {
                        context: "FittedColumnImputer::BayesianLinear predictors".to_owned(),
                        expected: beta_star.len().saturating_sub(1),
                        actual: p_pred,
                    });
                }
                let eta_mis = eval_linear_predictor(x_mis, beta_star);
                let mut out = Vec::with_capacity(n_mis);
                for &mu in &eta_mis {
                    out.push(mu + *sigma_star * rng.standard_normal());
                }
                Ok(out)
            }
            Self::BayesianLogit { beta_star, classes } => {
                if beta_star.len() != p_pred + 1 {
                    return Err(SoError::DimensionMismatch {
                        context: "FittedColumnImputer::BayesianLogit predictors".to_owned(),
                        expected: beta_star.len().saturating_sub(1),
                        actual: p_pred,
                    });
                }
                let eta_mis = eval_linear_predictor(x_mis, beta_star);
                let mut out = Vec::with_capacity(n_mis);
                for &e in &eta_mis {
                    let p1 = expit(e);
                    out.push(if rng.next_f64() < p1 {
                        classes[1]
                    } else {
                        classes[0]
                    });
                }
                Ok(out)
            }
            Self::RandomForest { trees } => {
                if trees.is_empty() {
                    return Err(SoError::InvalidInput(
                        "FittedColumnImputer::RandomForest has zero trees".to_owned(),
                    ));
                }
                let mut out = Vec::with_capacity(n_mis);
                for r in 0..n_mis {
                    let t_idx = rng.gen_range_usize(trees.len())?;
                    let leaf_donors = route_rf_row(&trees[t_idx], x_mis, r);
                    let d_idx = rng.gen_range_usize(leaf_donors.len())?;
                    out.push(leaf_donors[d_idx]);
                }
                Ok(out)
            }
            Self::Sample { observed_pool } => {
                if observed_pool.is_empty() {
                    return Err(SoError::InvalidInput(
                        "FittedColumnImputer::Sample has empty observed pool".to_owned(),
                    ));
                }
                let mut out = Vec::with_capacity(n_mis);
                for _ in 0..n_mis {
                    let idx = rng.gen_range_usize(observed_pool.len())?;
                    out.push(observed_pool[idx]);
                }
                Ok(out)
            }
        }
    }
}

/// Pluggable custom univariate conditional imputer hook for [`MiceEngine::fit_with_custom_imputers`].
pub trait MiceImputer: Send + Sync {
    /// Fit a conditional imputation model on observed rows `(x_obs, y_obs)` and return
    /// `(imputed_values_for_x_mis, frozen_column_imputer)`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on invalid data or numerical failure.
    fn fit_and_impute(
        &self,
        x_obs: MatRef<'_, f64>,
        y_obs: &[f64],
        x_mis: MatRef<'_, f64>,
        rng: &mut SoRng,
    ) -> SoResult<(Vec<f64>, FittedColumnImputer)>;
}

/// Per-chain, per-iteration convergence trace of imputed-cell means and standard deviations.
///
/// Entries are `None` whenever a column has 0 missing cells (or `< 2` for SD), ensuring
/// strict JSON finiteness with zero `NaN`s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MiceTrace {
    /// `chain_means\[chain\]\[iter\]\[col\]`: mean of imputed values in column `col`.
    pub chain_means: Vec<Vec<Vec<Option<f64>>>>,
    /// `chain_sds\[chain\]\[iter\]\[col\]`: sample SD (`ddof = 1`) of imputed values in column `col`.
    pub chain_sds: Vec<Vec<Vec<Option<f64>>>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FrozenColumnStep {
    predictors: Vec<usize>,
    imputer: FittedColumnImputer,
}

/// Completed multiple-imputation result returned by [`MiceEngine::fit`].
#[derive(Debug, Clone)]
pub struct MiceResult {
    /// $m$ completed $n \times p$ matrices with all `NaN` cells imputed.
    pub imputed_datasets: Vec<Mat<f64>>,
    /// Per-chain, per-iteration convergence trace.
    pub trace: MiceTrace,
    /// Number of missing (`NaN`) cells observed in each column of the training matrix.
    pub missing_counts: Vec<usize>,
    /// Number of training rows $n$.
    pub n_obs: usize,
    /// Number of columns $p$.
    pub n_cols: usize,
    /// Number of imputed datasets $m$.
    pub m: usize,
    /// Number of Gibbs iterations executed per chain.
    pub max_iter: usize,
    /// Deterministic RNG seed used during fitting.
    pub seed: u64,
    visit_order: Vec<usize>,
    training_obs_pools: Vec<Vec<f64>>,
    chain_imputers: Vec<Vec<FrozenColumnStep>>,
}

impl MiceResult {
    /// Impute missing (`NaN`) entries in an unseen dataset `x_new` strictly using the
    /// frozen terminal-iteration per-chain imputers and training observed pools (zero
    /// refitting and zero test-row donor leakage).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x_new.ncols() != self.n_cols`,
    /// [`SoError::InsufficientObservations`] if `x_new.nrows() == 0`, or
    /// [`SoError::NonFiniteInput`] if `x_new` contains `±Inf`.
    pub fn impute_new_data(&self, x_new: MatRef<'_, f64>, seed: u64) -> SoResult<Vec<Mat<f64>>> {
        let n_new = x_new.nrows();
        let p = x_new.ncols();
        if n_new == 0 {
            return Err(SoError::InsufficientObservations {
                context: "MiceResult::impute_new_data".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if p != self.n_cols {
            return Err(SoError::DimensionMismatch {
                context: "MiceResult::impute_new_data".to_owned(),
                expected: self.n_cols,
                actual: p,
            });
        }

        let mut mis_rows: Vec<Vec<usize>> = vec![Vec::new(); p];
        for i in 0..n_new {
            for j in 0..p {
                let v = x_new[(i, j)];
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "x_new".to_owned(),
                        index: i * p + j,
                    });
                }
                if v.is_nan() {
                    mis_rows[j].push(i);
                }
            }
        }

        let streams = SoRng::seed(seed).split_streams(self.m);
        let chain_results: Vec<Mat<f64>> = streams
            .into_par_iter()
            .enumerate()
            .map(|(chain_idx, mut rng)| -> SoResult<Mat<f64>> {
                let mut cur = Mat::from_fn(n_new, p, |i, j| x_new[(i, j)]);
                // Initialize missing entries strictly from training observed pools.
                for (j, rows) in mis_rows.iter().enumerate() {
                    let pool = &self.training_obs_pools[j];
                    for &r in rows {
                        let pick = rng.gen_range_usize(pool.len())?;
                        cur[(r, j)] = pool[pick];
                    }
                }
                for _iter in 0..self.max_iter {
                    for &j in &self.visit_order {
                        if mis_rows[j].is_empty() {
                            continue;
                        }
                        let step = &self.chain_imputers[chain_idx][j];
                        let x_mis = extract_submatrix(cur.as_ref(), &mis_rows[j], &step.predictors);
                        let draws = step.imputer.impute(x_mis.as_ref(), &mut rng)?;
                        for (&r, &val) in mis_rows[j].iter().zip(draws.iter()) {
                            cur[(r, j)] = val;
                        }
                    }
                }
                Ok(cur)
            })
            .collect::<SoResult<Vec<_>>>()?;

        Ok(chain_results)
    }

    /// Analyze each completed dataset with `analyze` returning `(estimate, variance)` and
    /// pool via [`RubinPool::pool_scalar`].
    ///
    /// # Errors
    ///
    /// Propagates errors from `analyze` or [`RubinPool::pool_scalar`].
    pub fn pool_rubin<F>(&self, analyze: F, cfg: &RubinConfig) -> SoResult<RubinScalarResult>
    where
        F: Fn(MatRef<'_, f64>) -> SoResult<(f64, f64)>,
    {
        let mut qs = Vec::with_capacity(self.m);
        let mut us = Vec::with_capacity(self.m);
        for ds in &self.imputed_datasets {
            let (q, u) = analyze(ds.as_ref())?;
            qs.push(q);
            us.push(u);
        }
        RubinPool::pool_scalar(&qs, &us, cfg)
    }

    /// Alias for [`Self::pool_rubin`] pooling scalar `(estimate, variance)` outputs.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::pool_rubin`].
    pub fn pool_scalar<F>(&self, analyze: F, cfg: &RubinConfig) -> SoResult<RubinScalarResult>
    where
        F: Fn(MatRef<'_, f64>) -> SoResult<(f64, f64)>,
    {
        self.pool_rubin(analyze, cfg)
    }

    /// Analyze each completed dataset with `analyze` returning `(beta, vcov)` and pool
    /// via [`RubinPool::pool_multivar`].
    ///
    /// # Errors
    ///
    /// Propagates errors from `analyze` or [`RubinPool::pool_multivar`].
    pub fn pool_multivar<F>(
        &self,
        analyze: F,
        names: Option<&[String]>,
        cfg: &RubinConfig,
    ) -> SoResult<RubinMultivarResult>
    where
        F: Fn(MatRef<'_, f64>) -> SoResult<(Col<f64>, Mat<f64>)>,
    {
        let mut qs = Vec::with_capacity(self.m);
        let mut us = Vec::with_capacity(self.m);
        for ds in &self.imputed_datasets {
            let (q, u) = analyze(ds.as_ref())?;
            qs.push(q);
            us.push(u);
        }
        RubinPool::pool_multivar(&qs, &us, names, cfg)
    }
}

/// Multiple Imputation by Chained Equations (MICE) fitting engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct MiceEngine;

impl MiceEngine {
    /// Run $m$ parallel deterministic MICE chains on `x` (`NaN` = missing; `±Inf` rejected).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `x.nrows() < 3`,
    /// [`SoError::InvalidInput`] if `x.ncols() == 0`, an incomplete column lacks sufficient
    /// observed rows/classes, or `cfg` is invalid, or [`SoError::NonFiniteInput`] if `x`
    /// contains `±Inf`.
    pub fn fit(x: MatRef<'_, f64>, cfg: &MiceConfig) -> SoResult<MiceResult> {
        let empty: BTreeMap<usize, &dyn MiceImputer> = BTreeMap::new();
        Self::fit_with_custom_imputers(x, cfg, &empty)
    }

    /// Run $m$ parallel deterministic MICE chains with optional per-column custom
    /// [`MiceImputer`] overrides.
    ///
    /// # Errors
    ///
    /// Same validation and numerical error conditions as [`Self::fit`], plus errors
    /// propagated from custom imputers.
    pub fn fit_with_custom_imputers(
        x: MatRef<'_, f64>,
        cfg: &MiceConfig,
        custom: &BTreeMap<usize, &dyn MiceImputer>,
    ) -> SoResult<MiceResult> {
        cfg.validate()?;
        let n = x.nrows();
        let p = x.ncols();
        if n < 3 {
            return Err(SoError::InsufficientObservations {
                context: "MiceEngine::fit".to_owned(),
                required: 3,
                actual: n,
            });
        }
        if p == 0 {
            return Err(SoError::InvalidInput(
                "MiceEngine::fit requires at least 1 column".to_owned(),
            ));
        }

        // Scan missingness and reject ±Inf immediately.
        let mut obs_rows: Vec<Vec<usize>> = vec![Vec::new(); p];
        let mut mis_rows: Vec<Vec<usize>> = vec![Vec::new(); p];
        let mut obs_pools: Vec<Vec<f64>> = vec![Vec::new(); p];
        for i in 0..n {
            for j in 0..p {
                let v = x[(i, j)];
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "x".to_owned(),
                        index: i * p + j,
                    });
                }
                if v.is_nan() {
                    mis_rows[j].push(i);
                } else {
                    obs_rows[j].push(i);
                    obs_pools[j].push(v);
                }
            }
        }

        for &col in cfg.column_methods.keys() {
            if col >= p {
                return Err(SoError::InvalidInput(format!(
                    "MiceConfig::column_methods contains out-of-range column {col} for p={p}"
                )));
            }
        }
        for &col in custom.keys() {
            if col >= p {
                return Err(SoError::InvalidInput(format!(
                    "custom imputer contains out-of-range column {col} for p={p}"
                )));
            }
        }

        let col_methods: Vec<MiceMethod> = (0..p)
            .map(|j| {
                cfg.column_methods
                    .get(&j)
                    .copied()
                    .unwrap_or(cfg.default_method)
            })
            .collect();

        // Validate per-column observed counts.
        for j in 0..p {
            let n_obs_j = obs_rows[j].len();
            if n_obs_j == 0 {
                return Err(SoError::InvalidInput(format!(
                    "MiceEngine::fit: column {j} is 100% missing"
                )));
            }
            if !mis_rows[j].is_empty() && !custom.contains_key(&j) {
                match col_methods[j] {
                    MiceMethod::Pmm { .. } | MiceMethod::BayesianLinear => {
                        if n_obs_j < 2 {
                            return Err(SoError::InsufficientObservations {
                                context: format!("MiceEngine::fit column {j}"),
                                required: 2,
                                actual: n_obs_j,
                            });
                        }
                    }
                    MiceMethod::BayesianLogit => {
                        let _ = extract_binary_classes(&obs_pools[j], j)?;
                    }
                    MiceMethod::RandomForest { .. } | MiceMethod::Sample => {}
                }
            }
        }

        // Resolve predictor matrix P (force P[j][j] = false).
        let predictors: Vec<Vec<usize>> = match &cfg.predictor_matrix {
            Some(pm) => {
                if pm.len() != p || pm.iter().any(|row| row.len() != p) {
                    return Err(SoError::DimensionMismatch {
                        context: "MiceConfig::predictor_matrix".to_owned(),
                        expected: p,
                        actual: pm.len(),
                    });
                }
                (0..p)
                    .map(|j| {
                        (0..p)
                            .filter(|&k| k != j && pm[j][k])
                            .collect::<Vec<usize>>()
                    })
                    .collect()
            }
            None => (0..p)
                .map(|j| (0..p).filter(|&k| k != j).collect::<Vec<usize>>())
                .collect(),
        };

        // Resolve base visit order.
        let base_visit: Vec<usize> = match &cfg.visit_sequence {
            VisitSequence::LeftToRight | VisitSequence::Random => (0..p).collect(),
            VisitSequence::Monotone => {
                let mut ord: Vec<usize> = (0..p).collect();
                ord.sort_by_key(|&j| (mis_rows[j].len(), j));
                ord
            }
            VisitSequence::Custom(seq) => {
                if seq.is_empty() {
                    return Err(SoError::InvalidInput(
                        "VisitSequence::Custom must be non-empty".to_owned(),
                    ));
                }
                for &c in seq {
                    if c >= p {
                        return Err(SoError::InvalidInput(format!(
                            "VisitSequence::Custom contains out-of-range column {c} for p={p}"
                        )));
                    }
                }
                seq.clone()
            }
        };

        type ChainRunOutput = (
            Mat<f64>,
            Vec<Vec<Option<f64>>>,
            Vec<Vec<Option<f64>>>,
            Vec<FrozenColumnStep>,
        );
        let streams = SoRng::seed(cfg.seed).split_streams(cfg.m);
        let chain_outputs = streams
            .into_par_iter()
            .map(|mut rng| -> SoResult<ChainRunOutput> {
                let mut cur = Mat::from_fn(n, p, |i, j| x[(i, j)]);
                // t = 0: initialize missing cells by uniform draw with replacement from observed pool.
                for j in 0..p {
                    let pool = &obs_pools[j];
                    for &r in &mis_rows[j] {
                        let pick = rng.gen_range_usize(pool.len())?;
                        cur[(r, j)] = pool[pick];
                    }
                }

                let mut iter_means = Vec::with_capacity(cfg.max_iter);
                let mut iter_sds = Vec::with_capacity(cfg.max_iter);
                let mut frozen: Vec<Option<FrozenColumnStep>> = vec![None; p];

                for iter in 0..cfg.max_iter {
                    let is_last = iter + 1 == cfg.max_iter;
                    let mut visit = base_visit.clone();
                    if matches!(cfg.visit_sequence, VisitSequence::Random) {
                        rng.shuffle(&mut visit);
                    }

                    for &j in &visit {
                        if mis_rows[j].is_empty() {
                            continue;
                        }
                        let x_obs = extract_submatrix(cur.as_ref(), &obs_rows[j], &predictors[j]);
                        let x_mis = extract_submatrix(cur.as_ref(), &mis_rows[j], &predictors[j]);
                        let y_obs = &obs_pools[j];

                        let (imputed, fitted) = if let Some(custom_imp) = custom.get(&j) {
                            custom_imp.fit_and_impute(
                                x_obs.as_ref(),
                                y_obs,
                                x_mis.as_ref(),
                                &mut rng,
                            )?
                        } else {
                            run_builtin_imputer(
                                col_methods[j],
                                x_obs.as_ref(),
                                y_obs,
                                x_mis.as_ref(),
                                j,
                                &mut rng,
                            )?
                        };

                        if imputed.len() != mis_rows[j].len() {
                            return Err(SoError::DimensionMismatch {
                                context: format!("MiceEngine column {j} imputer output"),
                                expected: mis_rows[j].len(),
                                actual: imputed.len(),
                            });
                        }
                        for (&r, &val) in mis_rows[j].iter().zip(imputed.iter()) {
                            if !val.is_finite() {
                                return Err(SoError::NumericalInstability(format!(
                                    "MiceEngine column {j} produced non-finite imputed value"
                                )));
                            }
                            cur[(r, j)] = val;
                        }
                        if is_last {
                            frozen[j] = Some(FrozenColumnStep {
                                predictors: predictors[j].clone(),
                                imputer: fitted,
                            });
                        }
                    }

                    // Record convergence trace for this iteration (zero NaNs).
                    let mut m_row = Vec::with_capacity(p);
                    let mut s_row = Vec::with_capacity(p);
                    for j in 0..p {
                        let k_mis = mis_rows[j].len();
                        if k_mis == 0 {
                            m_row.push(None);
                            s_row.push(None);
                        } else {
                            let mut sum = NeumaierSum::new();
                            for &r in &mis_rows[j] {
                                sum.add(cur[(r, j)]);
                            }
                            let mu = sum.sum() / (k_mis as f64);
                            m_row.push(Some(mu));
                            if k_mis < 2 {
                                s_row.push(None);
                            } else {
                                let mut ss = NeumaierSum::new();
                                for &r in &mis_rows[j] {
                                    let d = cur[(r, j)] - mu;
                                    ss.add(d * d);
                                }
                                s_row.push(Some((ss.sum() / ((k_mis - 1) as f64)).max(0.0).sqrt()));
                            }
                        }
                    }
                    iter_means.push(m_row);
                    iter_sds.push(s_row);
                }

                // Freeze terminal imputers for any complete training columns so `impute_new_data`
                // can handle unseen missingness in ANY column.
                let mut frozen_all = Vec::with_capacity(p);
                for j in 0..p {
                    if let Some(step) = frozen[j].take() {
                        frozen_all.push(step);
                    } else {
                        let x_obs = extract_submatrix(cur.as_ref(), &obs_rows[j], &predictors[j]);
                        let x_empty = Mat::<f64>::zeros(0, predictors[j].len());
                        let fitted = if let Some(custom_imp) = custom.get(&j) {
                            custom_imp
                                .fit_and_impute(
                                    x_obs.as_ref(),
                                    &obs_pools[j],
                                    x_empty.as_ref(),
                                    &mut rng,
                                )?
                                .1
                        } else {
                            fit_complete_column_imputer(
                                col_methods[j],
                                x_obs.as_ref(),
                                &obs_pools[j],
                                j,
                                &mut rng,
                            )?
                        };
                        frozen_all.push(FrozenColumnStep {
                            predictors: predictors[j].clone(),
                            imputer: fitted,
                        });
                    }
                }

                Ok((cur, iter_means, iter_sds, frozen_all))
            })
            .collect::<SoResult<Vec<_>>>()?;

        let mut imputed_datasets = Vec::with_capacity(cfg.m);
        let mut chain_means = Vec::with_capacity(cfg.m);
        let mut chain_sds = Vec::with_capacity(cfg.m);
        let mut chain_imputers = Vec::with_capacity(cfg.m);

        for (ds, cm, cs, fi) in chain_outputs {
            imputed_datasets.push(ds);
            chain_means.push(cm);
            chain_sds.push(cs);
            chain_imputers.push(fi);
        }

        let missing_counts: Vec<usize> = mis_rows.iter().map(Vec::len).collect();
        Ok(MiceResult {
            imputed_datasets,
            trace: MiceTrace {
                chain_means,
                chain_sds,
            },
            missing_counts,
            n_obs: n,
            n_cols: p,
            m: cfg.m,
            max_iter: cfg.max_iter,
            seed: cfg.seed,
            visit_order: base_visit,
            training_obs_pools: obs_pools,
            chain_imputers,
        })
    }
}

// ============================================================================
// Internal Posterior-Draw & Donor-Matching Kernels
// ============================================================================

fn extract_submatrix(x: MatRef<'_, f64>, rows: &[usize], cols: &[usize]) -> Mat<f64> {
    Mat::from_fn(rows.len(), cols.len(), |r, c| x[(rows[r], cols[c])])
}

fn build_design_with_intercept(x: MatRef<'_, f64>) -> Mat<f64> {
    let n = x.nrows();
    let p = x.ncols();
    Mat::from_fn(n, p + 1, |i, j| if j == 0 { 1.0 } else { x[(i, j - 1)] })
}

fn eval_linear_predictor(x: MatRef<'_, f64>, beta: &[f64]) -> Vec<f64> {
    let n = x.nrows();
    let p = x.ncols();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut acc = NeumaierSum::new();
        acc.add(beta[0]);
        for j in 0..p {
            acc.add(x[(i, j)] * beta[j + 1]);
        }
        out.push(acc.sum());
    }
    out
}

/// Shared Normal-Inverse-$\chi^2$ posterior draw `(beta_hat, beta_star, sigma_star)`.
fn draw_normal_posterior(
    x_obs: MatRef<'_, f64>,
    y_obs: &[f64],
    rng: &mut SoRng,
) -> SoResult<(Vec<f64>, Vec<f64>, f64)> {
    let n_obs = x_obs.nrows();
    let z = build_design_with_intercept(x_obs);
    let d = z.ncols();

    let qr = ColPivQrSolver::factor_equilibrated(z.as_ref())?;
    let rank = qr.rank();

    if rank == d && n_obs > d {
        let beta_hat = col_to_vec(qr.solve_ls(col_ref_from_slice(y_obs))?.as_ref());
        let eta_hat = eval_linear_predictor(x_obs, &beta_hat);
        let mut rss_sum = NeumaierSum::new();
        for (&yi, &eh) in y_obs.iter().zip(eta_hat.iter()) {
            let r = yi - eh;
            rss_sum.add(r * r);
        }
        let rss = rss_sum.sum().max(1e-30);
        let nu = (n_obs - d) as f64;
        let g = ChiSquared::new(nu)?.sample(rng).max(1e-30);
        let sigma_star = (rss / g).sqrt();

        // M = R^{-T} Pi^T => delta = M^T z = Pi R^{-1} z has exact Cov(delta) = (Z^T Z)^{-1}.
        let m_mat = qr.r_inv_transpose()?;
        let z_std: Vec<f64> = (0..d).map(|_| rng.standard_normal()).collect();
        let delta = mat_vec_mul(m_mat.as_ref().transpose(), &z_std)?;
        let beta_star: Vec<f64> = beta_hat
            .iter()
            .zip(delta.iter())
            .map(|(&bh, &dl)| bh + sigma_star * dl)
            .collect();
        Ok((beta_hat, beta_star, sigma_star))
    } else {
        // Rank-deficient or n_obs <= d ridge fallback (ridge = 1e-5 matching R `mice.norm.draw`).
        let mut gram = gram_xtx(z.as_ref())?;
        if gram[(0, 0)] <= 0.0 {
            gram[(0, 0)] = 1e-5;
        }
        for k in 1..d {
            gram[(k, k)] += 1e-5 * gram[(k, k)].max(1.0);
        }
        let chol = cholesky_with_jitter(gram.as_ref(), 1e-10)?;
        let zty = mat_vec_mul(z.as_ref().transpose(), y_obs)?;
        let beta_hat = col_to_vec(chol.solve(col_ref_from_slice(&zty))?.as_ref());

        let eta_hat = eval_linear_predictor(x_obs, &beta_hat);
        let mut rss_sum = NeumaierSum::new();
        for (&yi, &eh) in y_obs.iter().zip(eta_hat.iter()) {
            let r = yi - eh;
            rss_sum.add(r * r);
        }
        let rss = rss_sum.sum().max(1e-30);
        let nu = ((n_obs as isize - rank as isize).max(1)) as f64;
        let g = ChiSquared::new(nu)?.sample(rng).max(1e-30);
        let sigma_star = (rss / g).sqrt();

        let mut delta: Vec<f64> = (0..d).map(|_| rng.standard_normal()).collect();
        solve_lower_transpose_in_place(chol.lower_factor(), &mut delta)?;
        let beta_star: Vec<f64> = beta_hat
            .iter()
            .zip(delta.iter())
            .map(|(&bh, &dl)| bh + sigma_star * dl)
            .collect();
        Ok((beta_hat, beta_star, sigma_star))
    }
}

/// Deterministic two-pointer $O(\log n_{\text{obs}} + k)$ PMM donor matching.
fn pmm_match_donors(
    sorted_obs: &[(f64, usize, f64)],
    eta_mis: &[f64],
    donors: usize,
    rng: &mut SoRng,
) -> SoResult<Vec<f64>> {
    let n_obs = sorted_obs.len();
    if n_obs == 0 {
        return Err(SoError::InvalidInput("PMM donor pool is empty".to_owned()));
    }
    let k_eff = donors.min(n_obs);
    let mut out = Vec::with_capacity(eta_mis.len());
    let mut cands: Vec<f64> = Vec::with_capacity(k_eff);

    for &target in eta_mis {
        let pos = sorted_obs.partition_point(|&(eta, _, _)| eta < target);
        let mut left: Option<usize> = pos.checked_sub(1);
        let mut right: Option<usize> = (pos < n_obs).then_some(pos);
        cands.clear();

        for _ in 0..k_eff {
            let pick_left = match (left, right) {
                (Some(l), Some(r)) => {
                    let dl = (sorted_obs[l].0 - target).abs();
                    let dr = (sorted_obs[r].0 - target).abs();
                    match dl.total_cmp(&dr) {
                        Ordering::Less => true,
                        Ordering::Greater => false,
                        Ordering::Equal => sorted_obs[l].1 <= sorted_obs[r].1,
                    }
                }
                (Some(_), None) => true,
                (None, Some(_)) => false,
                (None, None) => break,
            };
            if pick_left {
                if let Some(l) = left {
                    cands.push(sorted_obs[l].2);
                    left = l.checked_sub(1);
                }
            } else if let Some(r) = right {
                cands.push(sorted_obs[r].2);
                right = if r + 1 < n_obs { Some(r + 1) } else { None };
            }
        }
        let chosen = rng.gen_range_usize(cands.len())?;
        out.push(cands[chosen]);
    }
    Ok(out)
}

fn extract_binary_classes(y_obs: &[f64], col: usize) -> SoResult<[f64; 2]> {
    let mut vals: Vec<f64> = y_obs.to_vec();
    vals.sort_by(f64::total_cmp);
    vals.dedup();
    if vals.len() != 2 {
        return Err(SoError::InvalidInput(format!(
            "MiceMethod::BayesianLogit requires exactly 2 distinct observed classes in column {col}, found {}",
            vals.len()
        )));
    }
    Ok([vals[0], vals[1]])
}

struct MiceLogisticModel {
    y: Vec<f64>,
}

impl IrlsModel for MiceLogisticModel {
    fn working_weights_and_response(&self, eta: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)> {
        let mut w = Vec::with_capacity(eta.len());
        let mut z = Vec::with_capacity(eta.len());
        for (&e, &yi) in eta.iter().zip(self.y.iter()) {
            let mu = expit(e).clamp(1e-15, 1.0 - 1e-15);
            let wi = (mu * (1.0 - mu)).max(1e-15);
            w.push(wi);
            z.push(e + (yi - mu) / wi);
        }
        Ok((w, z))
    }

    fn deviance(&self, eta: &[f64]) -> SoResult<f64> {
        let mut dev = NeumaierSum::new();
        for (&e, &yi) in eta.iter().zip(self.y.iter()) {
            let mu = expit(e).clamp(1e-15, 1.0 - 1e-15);
            if yi > 0.0 {
                dev.add(2.0 * yi * (yi / mu).ln());
            }
            if yi < 1.0 {
                dev.add(2.0 * (1.0 - yi) * ((1.0 - yi) / (1.0 - mu)).ln());
            }
        }
        Ok(dev.sum())
    }

    fn is_valid_eta(&self, eta: &[f64]) -> bool {
        eta.iter().all(|&e| e.is_finite() && e.abs() < 60.0)
    }
}

fn fit_bayesian_logit(
    x_obs: MatRef<'_, f64>,
    y_obs: &[f64],
    col: usize,
    rng: &mut SoRng,
) -> SoResult<(Vec<f64>, [f64; 2])> {
    let classes = extract_binary_classes(y_obs, col)?;
    let y_bin: Vec<f64> = y_obs
        .iter()
        .map(|&v| if v == classes[1] { 1.0 } else { 0.0 })
        .collect();
    let z = build_design_with_intercept(x_obs);
    let d = z.ncols();
    let p_bar = (y_bin.iter().sum::<f64>() / (y_bin.len() as f64)).clamp(1e-4, 1.0 - 1e-4);
    let mut beta_init = vec![0.0_f64; d];
    beta_init[0] = (p_bar / (1.0 - p_bar)).ln();

    let irls_cfg = IrlsConfig {
        max_iter: 25,
        tol: 1e-8,
        max_step_halving: 10,
        ridge: 1e-5,
        penalize_first: false,
    };
    let model = MiceLogisticModel { y: y_bin };
    let fit = solve_irls(&model, z.as_ref(), &beta_init, None, None, &irls_cfg)?;

    let mut info = gram_xtwx(z.as_ref(), &fit.working_weights)?;
    for k in 1..d {
        info[(k, k)] += 1e-5;
    }
    let chol = cholesky_with_jitter(info.as_ref(), 1e-10)?;
    let mut delta: Vec<f64> = (0..d).map(|_| rng.standard_normal()).collect();
    solve_lower_transpose_in_place(chol.lower_factor(), &mut delta)?;
    let beta_star: Vec<f64> = fit
        .beta
        .iter()
        .zip(delta.iter())
        .map(|(&bh, &dl)| bh + dl)
        .collect();
    Ok((beta_star, classes))
}

/// Self-contained Breiman bootstrap CART donor-leaf forest (`mice::mice.impute.rf`).
fn fit_rf_donor_forest(
    x_obs: MatRef<'_, f64>,
    y_obs: &[f64],
    n_trees: usize,
    min_leaf: usize,
    rng: &mut SoRng,
) -> SoResult<Vec<Vec<RfDonorNode>>> {
    let n_obs = x_obs.nrows();
    let p_pred = x_obs.ncols();
    let m_try = (p_pred / 3).max(1);
    let mut trees = Vec::with_capacity(n_trees);

    for _ in 0..n_trees {
        let mut nodes: Vec<RfDonorNode> = Vec::new();
        if p_pred == 0 || n_obs < 2 * min_leaf {
            nodes.push(RfDonorNode {
                feature: None,
                threshold: 0.0,
                left: 0,
                right: 0,
                donors: y_obs.to_vec(),
            });
            trees.push(nodes);
            continue;
        }

        let boot_idx = rng.sample_indices_with_replacement(n_obs, n_obs)?;
        build_rf_node(&mut nodes, x_obs, y_obs, &boot_idx, m_try, min_leaf, 0, rng)?;

        // Route all original training rows into leaves and prune any empty child branch.
        let mut train_buckets: Vec<Vec<f64>> = vec![Vec::new(); nodes.len()];
        for (r, &y_val) in y_obs.iter().enumerate() {
            let leaf = route_rf_node_index(&nodes, x_obs, r);
            train_buckets[leaf].push(y_val);
        }
        let _ = populate_and_prune_rf(&mut nodes, 0, &train_buckets);
        trees.push(nodes);
    }

    Ok(trees)
}

#[allow(
    clippy::too_many_arguments,
    reason = "recursive CART node builder passes matrix, target, subset, and RNG cleanly"
)]
fn build_rf_node(
    nodes: &mut Vec<RfDonorNode>,
    x_obs: MatRef<'_, f64>,
    y_obs: &[f64],
    indices: &[usize],
    m_try: usize,
    min_leaf: usize,
    depth: usize,
    rng: &mut SoRng,
) -> SoResult<usize> {
    let my_id = nodes.len();
    nodes.push(RfDonorNode {
        feature: None,
        threshold: 0.0,
        left: 0,
        right: 0,
        donors: Vec::new(),
    });

    let n = indices.len();
    let p = x_obs.ncols();
    if n < 2 * min_leaf || depth >= 16 || p == 0 {
        return Ok(my_id);
    }

    let total_sum: f64 = indices.iter().map(|&r| y_obs[r]).sum();
    let parent_score = (total_sum * total_sum) / (n as f64);

    let feat_candidates = rng.sample_indices_without_replacement(p, m_try.min(p))?;
    let mut best_gain = 0.0_f64;
    let mut best_feat = None;
    let mut best_thresh = 0.0_f64;

    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(n);
    for &feat in &feat_candidates {
        pairs.clear();
        for &r in indices {
            pairs.push((x_obs[(r, feat)], y_obs[r]));
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut left_sum = 0.0_f64;
        for split_idx in 0..(n - 1) {
            left_sum += pairs[split_idx].1;
            let n_left = split_idx + 1;
            let n_right = n - n_left;
            if n_left < min_leaf || n_right < min_leaf {
                continue;
            }
            if pairs[split_idx].0 == pairs[split_idx + 1].0 {
                continue;
            }
            let right_sum = total_sum - left_sum;
            let gain = (left_sum * left_sum) / (n_left as f64)
                + (right_sum * right_sum) / (n_right as f64)
                - parent_score;
            if gain > best_gain {
                best_gain = gain;
                best_feat = Some(feat);
                best_thresh = 0.5 * (pairs[split_idx].0 + pairs[split_idx + 1].0);
            }
        }
    }

    let Some(feat) = best_feat else {
        return Ok(my_id);
    };

    let mut left_idx = Vec::new();
    let mut right_idx = Vec::new();
    for &r in indices {
        if x_obs[(r, feat)] <= best_thresh {
            left_idx.push(r);
        } else {
            right_idx.push(r);
        }
    }
    if left_idx.len() < min_leaf || right_idx.len() < min_leaf {
        return Ok(my_id);
    }

    let left_id = build_rf_node(
        nodes,
        x_obs,
        y_obs,
        &left_idx,
        m_try,
        min_leaf,
        depth + 1,
        rng,
    )?;
    let right_id = build_rf_node(
        nodes,
        x_obs,
        y_obs,
        &right_idx,
        m_try,
        min_leaf,
        depth + 1,
        rng,
    )?;
    nodes[my_id].feature = Some(feat);
    nodes[my_id].threshold = best_thresh;
    nodes[my_id].left = left_id;
    nodes[my_id].right = right_id;
    Ok(my_id)
}

fn route_rf_node_index(nodes: &[RfDonorNode], x: MatRef<'_, f64>, row: usize) -> usize {
    let mut cur = 0usize;
    while let Some(feat) = nodes[cur].feature {
        cur = if x[(row, feat)] <= nodes[cur].threshold {
            nodes[cur].left
        } else {
            nodes[cur].right
        };
    }
    cur
}

fn route_rf_row<'a>(nodes: &'a [RfDonorNode], x: MatRef<'_, f64>, row: usize) -> &'a [f64] {
    let leaf = route_rf_node_index(nodes, x, row);
    &nodes[leaf].donors
}

fn populate_and_prune_rf(
    nodes: &mut [RfDonorNode],
    id: usize,
    train_buckets: &[Vec<f64>],
) -> Vec<f64> {
    if nodes[id].feature.is_none() {
        nodes[id].donors = train_buckets[id].clone();
        return nodes[id].donors.clone();
    }
    let left_id = nodes[id].left;
    let right_id = nodes[id].right;
    let left_vals = populate_and_prune_rf(nodes, left_id, train_buckets);
    let right_vals = populate_and_prune_rf(nodes, right_id, train_buckets);
    if left_vals.is_empty() || right_vals.is_empty() {
        let mut merged = left_vals;
        merged.extend(right_vals);
        nodes[id].feature = None;
        nodes[id].donors = merged.clone();
        merged
    } else {
        let mut merged = Vec::with_capacity(left_vals.len() + right_vals.len());
        merged.extend(left_vals);
        merged.extend(right_vals);
        merged
    }
}

fn run_builtin_imputer(
    method: MiceMethod,
    x_obs: MatRef<'_, f64>,
    y_obs: &[f64],
    x_mis: MatRef<'_, f64>,
    col: usize,
    rng: &mut SoRng,
) -> SoResult<(Vec<f64>, FittedColumnImputer)> {
    match method {
        MiceMethod::Pmm { donors, match_type } => {
            let (beta_hat, beta_star, _) = draw_normal_posterior(x_obs, y_obs, rng)?;
            let eta_obs = match match_type {
                PmmMatchType::Type1 => eval_linear_predictor(x_obs, &beta_hat),
                PmmMatchType::Type2 => eval_linear_predictor(x_obs, &beta_star),
            };
            let mut sorted_obs: Vec<(f64, usize, f64)> = eta_obs
                .iter()
                .zip(y_obs.iter())
                .enumerate()
                .map(|(r, (&eta, &y))| (eta, r, y))
                .collect();
            sorted_obs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let fitted = FittedColumnImputer::Pmm {
                beta_star,
                donors,
                sorted_obs,
            };
            let vals = fitted.impute(x_mis, rng)?;
            Ok((vals, fitted))
        }
        MiceMethod::BayesianLinear => {
            let (_, beta_star, sigma_star) = draw_normal_posterior(x_obs, y_obs, rng)?;
            let fitted = FittedColumnImputer::BayesianLinear {
                beta_star,
                sigma_star,
            };
            let vals = fitted.impute(x_mis, rng)?;
            Ok((vals, fitted))
        }
        MiceMethod::BayesianLogit => {
            let (beta_star, classes) = fit_bayesian_logit(x_obs, y_obs, col, rng)?;
            let fitted = FittedColumnImputer::BayesianLogit { beta_star, classes };
            let vals = fitted.impute(x_mis, rng)?;
            Ok((vals, fitted))
        }
        MiceMethod::RandomForest { n_trees, min_leaf } => {
            let trees = fit_rf_donor_forest(x_obs, y_obs, n_trees, min_leaf, rng)?;
            let fitted = FittedColumnImputer::RandomForest { trees };
            let vals = fitted.impute(x_mis, rng)?;
            Ok((vals, fitted))
        }
        MiceMethod::Sample => {
            let fitted = FittedColumnImputer::Sample {
                observed_pool: y_obs.to_vec(),
            };
            let vals = fitted.impute(x_mis, rng)?;
            Ok((vals, fitted))
        }
    }
}

fn fit_complete_column_imputer(
    method: MiceMethod,
    x_obs: MatRef<'_, f64>,
    y_obs: &[f64],
    col: usize,
    rng: &mut SoRng,
) -> SoResult<FittedColumnImputer> {
    let x_empty = Mat::<f64>::zeros(0, x_obs.ncols());
    match method {
        MiceMethod::BayesianLogit => {
            if extract_binary_classes(y_obs, col).is_ok() {
                Ok(run_builtin_imputer(method, x_obs, y_obs, x_empty.as_ref(), col, rng)?.1)
            } else {
                Ok(FittedColumnImputer::Sample {
                    observed_pool: y_obs.to_vec(),
                })
            }
        }
        MiceMethod::Pmm { .. } | MiceMethod::BayesianLinear => {
            if y_obs.len() >= 2 {
                Ok(run_builtin_imputer(method, x_obs, y_obs, x_empty.as_ref(), col, rng)?.1)
            } else {
                Ok(FittedColumnImputer::Sample {
                    observed_pool: y_obs.to_vec(),
                })
            }
        }
        MiceMethod::RandomForest { .. } | MiceMethod::Sample => {
            Ok(run_builtin_imputer(method, x_obs, y_obs, x_empty.as_ref(), col, rng)?.1)
        }
    }
}
