//! Histogram Gradient Boosted Decision Trees backed by the pure-Rust `arborsum-gbdt` engine.
//!
//! [`HistGbdtRegressor`] and [`HistGbdtClassifier`] are thin adapters over
//! `arborsum_gbdt::GbdtBooster` running in native `f64` (`GradHessPrecision::F64`). All histogram
//! quantization, leaf-wise best-first growth, second-order Newton split search, histogram
//! subtraction, monotone bound propagation, quantile leaf renewal, relative-tolerance early
//! stopping, and tree traversal execute inside `arborsum-core` / `arborsum-gbdt`.
//!
//! The adapter owns only:
//!
//! - strict `f64` input validation (`NaN`/`±inf` rejection, weight and target domains);
//! - lossless power-of-two target/weight conditioning (identity inside `[1e-100, 1e100]` when
//!   `max_abs_y <= 1e6 * y_span`, and exact anchor shift + `2^k` exponent scaling outside that
//!   regime so extreme targets up to `±1.5e308` and subnormals `5e-324` stay overflow- and
//!   underflow-free);
//! - deterministic early-stopping holdout splitting;
//! - serde persistence of the fitted ensemble through `.arbor` binary bytes.

use arborsum_core::config::{MAX_LEAF_WISE_DEPTH, MAX_LEAF_WISE_LEAVES};
use arborsum_core::{
    BinningConfig, BoostingConfig, DeterminismConfig, GradHessPrecision, ObjectiveSpec,
    ParallelismConfig, PostTransform, RegularizationConfig, ThreadPool, TreeEnsemble,
    TreeGrowthConfig, TreeGrowthPolicy,
};
use arborsum_gbdt::{EvalSet, FitOptions, GbdtBooster};
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_non_negative, validate_positive};
use so_linalg::{MatRef, scale_by_pow2_exp};
use so_special::expit;

use crate::arbor::{
    ConditionedWeights, TargetConditioner, arbor_ensemble_serde, arbor_err, arbor_threads,
    condition_weights_pow2, feature_block, predict_ensemble_raw, scale_nonneg_pow2,
};
use crate::traits::{ClassifierFactory, Predictor, ProbPredictor, RegressorFactory};
use crate::utils::{
    clip_prob, normalize_importances, validate_binary_targets, validate_predict_x, validate_xyw,
};

/// Loss function for [`HistGbdtRegressor`] and [`HistGbdtClassifier`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum GbdtLoss {
    /// Mean squared error $\frac{1}{2}(y - f)^2$.
    #[default]
    Squared,
    /// Binary logistic cross-entropy $-[y \ln \sigma(f) + (1 - y) \ln(1 - \sigma(f))]$.
    LogLoss,
    /// Robust Huber loss with transition threshold `delta > 0` (in target units).
    Huber {
        /// Quadratic-to-linear transition radius $\delta > 0$.
        delta: f64,
    },
    /// Pinball (check) loss $\rho_\tau(y - f)$ for conditional quantile $\tau \in (0, 1)$.
    Quantile {
        /// Target quantile level $\tau \in (0, 1)$.
        tau: f64,
    },
}

impl GbdtLoss {
    fn validate(&self) -> SoResult<()> {
        match *self {
            Self::Squared | Self::LogLoss => Ok(()),
            Self::Huber { delta } => validate_positive("GbdtLoss::Huber::delta", delta),
            Self::Quantile { tau } => {
                if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
                    return Err(SoError::InvalidInput(format!(
                        "GbdtLoss::Quantile::tau must lie strictly in (0, 1), got {tau}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Hyperparameter configuration for [`HistGbdtRegressor`] and [`HistGbdtClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GbdtConfig {
    /// Loss function (`Squared`, `LogLoss`, `Huber`, `Quantile`; default `Squared`).
    pub loss: GbdtLoss,
    /// Number of boosting iterations / trees (default `100`).
    pub n_estimators: usize,
    /// Shrinkage learning rate $\eta > 0$ (default `0.1`).
    pub learning_rate: f64,
    /// Maximum tree depth (default `6`; `0` fits root-only stumps, i.e. a boosted constant).
    pub max_depth: usize,
    /// Maximum terminal leaves per tree under leaf-wise growth in `2..=131072` (default `31`).
    pub max_leaves: usize,
    /// Minimum observations per child leaf (default `20`).
    pub min_child_samples: usize,
    /// Minimum sum of Hessians per child leaf (default `1e-3`).
    pub min_child_weight: f64,
    /// L2 leaf weight regularization $\lambda \ge 0$ (default `1.0`).
    pub reg_lambda: f64,
    /// L1 leaf weight soft-thresholding regularization $\alpha \ge 0$ (default `0.0`).
    pub reg_alpha: f64,
    /// Minimum loss reduction $\gamma \ge 0$ required to split a leaf (default `0.0`).
    pub min_split_gain: f64,
    /// Maximum histogram bins per feature in `2..=255` (default `255`).
    pub max_bins: usize,
    /// Feature subsampling ratio per tree in `(0, 1]` (default `1.0`).
    pub colsample_bytree: f64,
    /// Row subsampling ratio per tree in `(0, 1]` (default `1.0`).
    pub subsample: f64,
    /// Optional per-feature monotone split constraints (`-1` decreasing, `0` unconstrained, `+1` increasing).
    pub monotone_constraints: Option<Vec<i8>>,
    /// Optional patience rounds on an internal holdout split for early stopping (`None` disables).
    pub early_stopping_rounds: Option<usize>,
    /// Holdout validation fraction in `(0, 0.5)` used when `early_stopping_rounds` is `Some` (default `0.1`).
    pub validation_fraction: f64,
    /// Deterministic master RNG seed (default `42`).
    pub seed: u64,
}

impl Default for GbdtConfig {
    fn default() -> Self {
        Self {
            loss: GbdtLoss::Squared,
            n_estimators: 100,
            learning_rate: 0.1,
            max_depth: 6,
            max_leaves: 31,
            min_child_samples: 20,
            min_child_weight: 1e-3,
            reg_lambda: 1.0,
            reg_alpha: 0.0,
            min_split_gain: 0.0,
            max_bins: 255,
            colsample_bytree: 1.0,
            subsample: 1.0,
            monotone_constraints: None,
            early_stopping_rounds: None,
            validation_fraction: 0.1,
            seed: 42,
        }
    }
}

impl GbdtConfig {
    fn validate(&self, n_features: usize, for_classification: bool) -> SoResult<()> {
        self.loss.validate()?;
        if !for_classification && matches!(self.loss, GbdtLoss::LogLoss) {
            return Err(SoError::InvalidInput(
                "HistGbdtRegressor requires Squared, Huber, or Quantile loss (use HistGbdtClassifier for LogLoss)"
                    .to_owned(),
            ));
        }
        if self.n_estimators == 0 || u32::try_from(self.n_estimators).is_err() {
            return Err(SoError::InvalidInput(format!(
                "GbdtConfig::n_estimators must lie in 1..={}, got {}",
                u32::MAX,
                self.n_estimators
            )));
        }
        validate_positive("GbdtConfig::learning_rate", self.learning_rate)?;
        if self.max_leaves < 2 || self.max_leaves > MAX_LEAF_WISE_LEAVES as usize {
            return Err(SoError::InvalidInput(format!(
                "GbdtConfig::max_leaves must lie in 2..={MAX_LEAF_WISE_LEAVES}, got {}",
                self.max_leaves
            )));
        }
        if self.min_child_samples == 0 {
            return Err(SoError::InvalidInput(
                "GbdtConfig::min_child_samples must be >= 1".to_owned(),
            ));
        }
        validate_non_negative("GbdtConfig::min_child_weight", self.min_child_weight)?;
        validate_non_negative("GbdtConfig::reg_lambda", self.reg_lambda)?;
        validate_non_negative("GbdtConfig::reg_alpha", self.reg_alpha)?;
        validate_non_negative("GbdtConfig::min_split_gain", self.min_split_gain)?;
        if self.max_bins < 2 || self.max_bins > 255 {
            return Err(SoError::InvalidInput(format!(
                "GbdtConfig::max_bins must lie in 2..=255, got {}",
                self.max_bins
            )));
        }
        if !self.colsample_bytree.is_finite()
            || self.colsample_bytree <= 0.0
            || self.colsample_bytree > 1.0
        {
            return Err(SoError::InvalidInput(format!(
                "GbdtConfig::colsample_bytree must lie in (0, 1], got {}",
                self.colsample_bytree
            )));
        }
        if !self.subsample.is_finite() || self.subsample <= 0.0 || self.subsample > 1.0 {
            return Err(SoError::InvalidInput(format!(
                "GbdtConfig::subsample must lie in (0, 1], got {}",
                self.subsample
            )));
        }
        if let Some(ref mc) = self.monotone_constraints {
            if mc.len() != n_features {
                return Err(SoError::DimensionMismatch {
                    context: "GbdtConfig::monotone_constraints".to_owned(),
                    expected: n_features,
                    actual: mc.len(),
                });
            }
            for (j, &c) in mc.iter().enumerate() {
                if !(-1..=1).contains(&c) {
                    return Err(SoError::InvalidInput(format!(
                        "GbdtConfig::monotone_constraints[{j}] must be -1, 0, or +1, got {c}"
                    )));
                }
            }
        }
        if let Some(es) = self.early_stopping_rounds {
            if es == 0 {
                return Err(SoError::InvalidInput(
                    "GbdtConfig::early_stopping_rounds must be >= 1 when enabled".to_owned(),
                ));
            }
            if !self.validation_fraction.is_finite()
                || self.validation_fraction <= 0.0
                || self.validation_fraction >= 0.5
            {
                return Err(SoError::InvalidInput(format!(
                    "GbdtConfig::validation_fraction must lie strictly in (0, 0.5), got {}",
                    self.validation_fraction
                )));
            }
        }
        Ok(())
    }
}

// ============================================================================
// Adapter helpers
// ============================================================================

/// Gather `values[rows]` (or clone `values` when `rows` is `None`).
fn gather<T: Copy>(values: &[T], rows: Option<&[usize]>) -> Vec<T> {
    match rows {
        Some(r) => r.iter().map(|&i| values[i]).collect(),
        None => values.to_vec(),
    }
}

/// Build the validated `arborsum` configuration in conditioned `f64` target and weight units.
fn boosting_config(
    config: &GbdtConfig,
    cond: TargetConditioner,
    w_exp: i32,
    n_train: usize,
    threads: usize,
    early_stopping: bool,
) -> SoResult<BoostingConfig> {
    const CTX: &str = "HistGbdt::fit";
    let (objective, grad_y_exp) = match config.loss {
        GbdtLoss::Squared => (ObjectiveSpec::L2, cond.y_exp),
        GbdtLoss::LogLoss => (ObjectiveSpec::BinaryLogLoss, 0),
        GbdtLoss::Huber { delta } => {
            let delta_n = scale_by_pow2_exp(delta, cond.y_exp);
            if !delta_n.is_finite() || delta_n <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{CTX}: Huber delta {delta} underflows or overflows relative to the target scale"
                )));
            }
            (ObjectiveSpec::Huber { delta: delta_n }, cond.y_exp)
        }
        GbdtLoss::Quantile { tau } => (ObjectiveSpec::Quantile { alpha: tau }, 0),
    };

    let n_estimators = u32::try_from(config.n_estimators).map_err(|_| {
        SoError::InvalidInput(format!(
            "{CTX}: n_estimators {} exceeds u32::MAX",
            config.n_estimators
        ))
    })?;
    let num_leaves = u32::try_from(config.max_leaves).map_err(|_| {
        SoError::InvalidInput(format!(
            "{CTX}: max_leaves {} exceeds u32::MAX",
            config.max_leaves
        ))
    })?;
    // Split-stage units: gradients scale with `2^grad_y_exp`, Hessians/weights with `2^w_exp`;
    // `arborsum` gains are `-2 * delta_obj`, hence `+1` in the exponent on `min_split_gain`.
    let min_split_gain = scale_nonneg_pow2(
        config.min_split_gain,
        1_i32
            .saturating_add(w_exp)
            .saturating_add(grad_y_exp.saturating_mul(2)),
    );
    let policy = TreeGrowthPolicy::LeafWise {
        num_leaves,
        max_depth: u32::try_from(config.max_depth)
            .ok()
            .filter(|&d| d <= MAX_LEAF_WISE_DEPTH),
    };
    let growth = TreeGrowthConfig::new()
        .with_policy(policy)
        .with_min_child_samples(u32::try_from(config.min_child_samples).unwrap_or(u32::MAX))
        .with_min_child_weight(scale_nonneg_pow2(config.min_child_weight, w_exp))
        .with_min_split_gain(min_split_gain);
    let regularization = RegularizationConfig::new()
        .with_reg_alpha(scale_nonneg_pow2(
            config.reg_alpha,
            w_exp.saturating_add(grad_y_exp),
        ))
        .with_reg_lambda(scale_nonneg_pow2(config.reg_lambda, w_exp));
    let binning = BinningConfig::new()
        .with_max_bin(u16::try_from(config.max_bins).unwrap_or(255))
        .with_min_data_in_bin(1)
        .with_subsample_for_bin(n_train.max(1))
        .with_efb(false);
    let early_stopping_rounds = if early_stopping {
        config
            .early_stopping_rounds
            .map(|r| u32::try_from(r).unwrap_or(u32::MAX))
    } else {
        None
    };

    Ok(BoostingConfig::default()
        .with_objective(objective)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_n_estimators(n_estimators)
        .with_learning_rate(config.learning_rate)
        .with_subsample(config.subsample)
        .with_colsample_bytree(config.colsample_bytree)
        .with_binning(binning)
        .with_growth(growth)
        .with_regularization(regularization)
        .with_parallelism(ParallelismConfig::new().with_threads(threads))
        .with_determinism(
            DeterminismConfig::new()
                .with_seed(config.seed)
                .with_deterministic(true),
        )
        .with_monotone_constraints(config.monotone_constraints.clone())
        .with_early_stopping_rounds(early_stopping_rounds))
}

/// Split indices into deterministic `(train_rows, val_rows)` when early stopping is active.
fn split_train_val(
    n: usize,
    y: &[f64],
    for_classification: bool,
    val_frac: f64,
    rng: &mut SoRng,
) -> (Vec<usize>, Vec<usize>) {
    let n_val = (((n as f64) * val_frac).round() as usize).clamp(1, n / 2);
    if for_classification {
        let mut pos: Vec<usize> = (0..n).filter(|&i| y[i] >= 0.5).collect();
        let mut neg: Vec<usize> = (0..n).filter(|&i| y[i] < 0.5).collect();
        if pos.len() >= 2 && neg.len() >= 2 {
            rng.shuffle(&mut pos);
            rng.shuffle(&mut neg);
            let val_pos =
                (((pos.len() as f64) * val_frac).round() as usize).clamp(1, pos.len() - 1);
            let val_neg =
                (((neg.len() as f64) * val_frac).round() as usize).clamp(1, neg.len() - 1);
            let mut val = Vec::with_capacity(val_pos + val_neg);
            val.extend_from_slice(&pos[..val_pos]);
            val.extend_from_slice(&neg[..val_neg]);
            let mut tr = Vec::with_capacity(n - val.len());
            tr.extend_from_slice(&pos[val_pos..]);
            tr.extend_from_slice(&neg[val_neg..]);
            tr.sort_unstable();
            val.sort_unstable();
            return (tr, val);
        }
    }
    let mut perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut perm);
    let mut val = perm.split_off(n - n_val);
    perm.sort_unstable();
    val.sort_unstable();
    (perm, val)
}

#[derive(Deserialize)]
struct RawGbdtEnsembleCore {
    n_features: usize,
    #[serde(with = "arbor_ensemble_serde")]
    ensemble: TreeEnsemble,
    cond: TargetConditioner,
    feature_importances: Vec<f64>,
    best_iteration: usize,
    config: GbdtConfig,
}

/// Fitted boosted ensemble shared by the regressor and the classifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawGbdtEnsembleCore")]
struct GbdtEnsembleCore {
    n_features: usize,
    /// Kept trees (truncated to the selected best iteration) with raw (identity) margins in
    /// conditioned target units.
    #[serde(with = "arbor_ensemble_serde")]
    ensemble: TreeEnsemble,
    cond: TargetConditioner,
    feature_importances: Vec<f64>,
    best_iteration: usize,
    config: GbdtConfig,
}

impl TryFrom<RawGbdtEnsembleCore> for GbdtEnsembleCore {
    type Error = String;

    fn try_from(raw: RawGbdtEnsembleCore) -> Result<Self, Self::Error> {
        if raw.ensemble.n_features() != raw.n_features {
            return Err(format!(
                "GbdtEnsembleCore: ensemble.n_features() ({}) != n_features ({})",
                raw.ensemble.n_features(),
                raw.n_features
            ));
        }
        if raw.feature_importances.len() != raw.n_features {
            return Err(format!(
                "GbdtEnsembleCore: feature_importances.len() ({}) != n_features ({})",
                raw.feature_importances.len(),
                raw.n_features
            ));
        }
        Ok(Self {
            n_features: raw.n_features,
            ensemble: raw.ensemble,
            cond: raw.cond,
            feature_importances: raw.feature_importances,
            best_iteration: raw.best_iteration,
            config: raw.config,
        })
    }
}

impl GbdtEnsembleCore {
    fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &GbdtConfig,
        for_classification: bool,
    ) -> SoResult<Self> {
        const CTX: &str = "HistGbdt::fit";
        let (n, p) = validate_xyw(CTX, x, y, weights)?;
        if for_classification {
            validate_binary_targets("HistGbdtClassifier::fit", y)?;
        }
        config.validate(p, for_classification)?;

        // Drop zero-weight rows upfront and apply exact power-of-two weight conditioning only
        // when weights lie outside `[1e-100, 1e100]`.
        let ConditionedWeights {
            w_exp,
            active_rows,
            weights: active_w,
        } = condition_weights_pow2(CTX, weights, n)?;
        let n_active = active_rows.as_ref().map_or(n, Vec::len);
        let y_active = gather(y, active_rows.as_deref());

        let mut rng = SoRng::seed(config.seed);
        let (tr_local, val_local) = match config.early_stopping_rounds {
            Some(_) if n_active >= 10 => {
                let (tr, va) = split_train_val(
                    n_active,
                    &y_active,
                    for_classification,
                    config.validation_fraction,
                    &mut rng,
                );
                (Some(tr), va)
            }
            _ => (None, Vec::new()),
        };
        let has_val = !val_local.is_empty();
        let tr_local_ref = tr_local.as_deref();
        let y_tr = gather(&y_active, tr_local_ref);
        let n_tr = y_tr.len();
        let w_tr = active_w.as_deref().map(|wf| gather(wf, tr_local_ref));

        let (cond, is_const) = if for_classification {
            (TargetConditioner::IDENTITY, false)
        } else {
            TargetConditioner::from_targets(&y_tr, w_tr.as_deref())
        };
        if is_const {
            // Constant regression targets: the exact fit is the constant `cond.shift`.
            let ensemble = TreeEnsemble::try_empty(p, vec![0.0], PostTransform::Identity)
                .map_err(|e| arbor_err(CTX, e))?;
            return Ok(Self {
                n_features: p,
                ensemble,
                cond,
                feature_importances: vec![0.0; p],
                best_iteration: 0,
                config: config.clone(),
            });
        }

        let threads = arbor_threads();
        let boost_cfg = boosting_config(config, cond, w_exp, n_tr, threads, has_val)?;
        let booster = GbdtBooster::new(boost_cfg).map_err(|e| arbor_err(CTX, e))?;
        let pool = ThreadPool::new(threads).map_err(|e| arbor_err(CTX, e))?;

        let map_to_orig = |local: &[usize]| -> Vec<usize> {
            match active_rows.as_deref() {
                Some(act) => local.iter().map(|&k| act[k]).collect(),
                None => local.to_vec(),
            }
        };
        let x_tr_rows = match tr_local_ref {
            Some(local) => Some(map_to_orig(local)),
            None => active_rows.clone(),
        };
        let x_val_rows = map_to_orig(&val_local);

        let mut train_buf = Vec::new();
        let train_view = feature_block(CTX, x, x_tr_rows.as_deref(), &mut train_buf)?;
        let t_tr: Vec<f64> = if cond.is_identity() {
            y_tr
        } else {
            y_tr.iter().map(|&v| cond.normalize(v)).collect()
        };

        let mut val_buf = Vec::new();
        let t_val: Vec<f64> = val_local
            .iter()
            .map(|&k| cond.normalize(y_active[k]))
            .collect();
        let w_val = active_w.as_deref().map(|wf| gather(wf, Some(&val_local)));

        let mut options = FitOptions::new().with_early_stopping_rtol(64.0 * f64::EPSILON);
        if let Some(w) = w_tr.as_deref() {
            options = options.with_sample_weight_f64(w);
        }
        if has_val {
            let val_view = feature_block(CTX, x, Some(&x_val_rows), &mut val_buf)?;
            let mut eval_set = EvalSet::from_block_f64(val_view, &t_val);
            if let Some(w) = w_val.as_deref() {
                eval_set = eval_set.with_sample_weight_f64(w);
            }
            options = options.with_eval_set(eval_set);
        }

        let model = booster
            .fit_block_f64_with_pool(train_view, &t_tr, options, &pool)
            .map_err(|e| arbor_err(CTX, e))?;

        let mut feature_importances = model.feature_importance_gain().to_vec();
        normalize_importances(&mut feature_importances);
        let ensemble = model.into_ensemble();
        let kept = ensemble.num_trees();

        Ok(Self {
            n_features: p,
            ensemble,
            cond,
            feature_importances,
            best_iteration: kept,
            config: config.clone(),
        })
    }

    fn predict_raw(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        const CTX: &str = "HistGbdt::predict";
        let mut preds = predict_ensemble_raw(CTX, &self.ensemble, x, true)?;
        for pred in &mut preds {
            *pred = self.cond.denormalize(*pred);
            if !pred.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "{CTX}: prediction overflowed finite f64 range"
                )));
            }
        }
        Ok(preds)
    }
}

// ============================================================================
// 1. HistGbdtRegressor
// ============================================================================

/// Histogram GBDT Regressor (`Squared`, `Huber`, `Quantile`) backed by `arborsum-gbdt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistGbdtRegressor {
    core: GbdtEnsembleCore,
}

impl HistGbdtRegressor {
    /// Fit a Histogram GBDT Regressor on `(x, y)` with optional observation `weights`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, dimensions, weights, or hyperparameters.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &GbdtConfig,
    ) -> SoResult<Self> {
        let core = GbdtEnsembleCore::fit(x, y, weights, config, false)?;
        Ok(Self { core })
    }

    /// Predict continuous responses for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("HistGbdtRegressor::predict", x, self.core.n_features)?;
        self.core.predict_raw(x)
    }

    /// Normalized total-gain feature importances (all zeros when no split was retained).
    #[must_use]
    pub fn feature_importances(&self) -> &[f64] {
        &self.core.feature_importances
    }

    /// Number of retained boosted trees (reflects early stopping if triggered).
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.core.ensemble.num_trees()
    }

    /// Best boosting iteration selected (equals `n_trees()` when early stopping is disabled).
    #[must_use]
    pub fn best_iteration(&self) -> usize {
        self.core.best_iteration
    }

    /// Hyperparameter configuration used to train this ensemble.
    #[must_use]
    pub fn config(&self) -> &GbdtConfig {
        &self.core.config
    }
}

impl Predictor for HistGbdtRegressor {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict(self, x)
    }
}

/// [`RegressorFactory`] wrapper for [`HistGbdtRegressor`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct HistGbdtRegressorFactory {
    /// GBDT hyperparameters (`seed` is overridden per `fit(..., seed)` call).
    pub config: GbdtConfig,
}

impl HistGbdtRegressorFactory {
    /// Construct a Histogram GBDT regressor factory.
    #[must_use]
    pub fn new(config: GbdtConfig) -> Self {
        Self { config }
    }
}

impl RegressorFactory for HistGbdtRegressorFactory {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn Predictor>> {
        let mut cfg = self.config.clone();
        cfg.seed = seed;
        Ok(Box::new(HistGbdtRegressor::fit(x, y, weights, &cfg)?))
    }
}

// ============================================================================
// 2. HistGbdtClassifier
// ============================================================================

/// Histogram GBDT Binary Classifier (`LogLoss`) backed by `arborsum-gbdt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistGbdtClassifier {
    core: GbdtEnsembleCore,
}

impl HistGbdtClassifier {
    /// Fit a Histogram GBDT binary classifier on `(x, y)` with `y` in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, non-binary targets, weights, or hyperparameters.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &GbdtConfig,
    ) -> SoResult<Self> {
        let mut cls_cfg = config.clone();
        cls_cfg.loss = GbdtLoss::LogLoss;
        let core = GbdtEnsembleCore::fit(x, y, weights, &cls_cfg, true)?;
        Ok(Self { core })
    }

    /// Predict raw log-odds margin scores for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_raw(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("HistGbdtClassifier::predict_raw", x, self.core.n_features)?;
        self.core.predict_raw(x)
    }

    /// Predict positive-class probabilities clipped safely to `[1e-12, 1 - 1e-12]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let raw = self.predict_raw(x)?;
        Ok(raw.into_iter().map(|eta| clip_prob(expit(eta))).collect())
    }

    /// Normalized total-gain feature importances (all zeros when no split was retained).
    #[must_use]
    pub fn feature_importances(&self) -> &[f64] {
        &self.core.feature_importances
    }

    /// Number of retained boosted trees.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.core.ensemble.num_trees()
    }

    /// Best boosting iteration selected.
    #[must_use]
    pub fn best_iteration(&self) -> usize {
        self.core.best_iteration
    }

    /// Hyperparameter configuration used to train this classifier.
    #[must_use]
    pub fn config(&self) -> &GbdtConfig {
        &self.core.config
    }
}

impl ProbPredictor for HistGbdtClassifier {
    fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict_proba(self, x)
    }
}

/// [`ClassifierFactory`] wrapper for [`HistGbdtClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistGbdtClassifierFactory {
    /// GBDT hyperparameters (`loss` is enforced as [`GbdtLoss::LogLoss`] and `seed` overridden per `fit`).
    pub config: GbdtConfig,
}

impl HistGbdtClassifierFactory {
    /// Construct a Histogram GBDT classifier factory.
    #[must_use]
    pub fn new(config: GbdtConfig) -> Self {
        Self { config }
    }
}

impl Default for HistGbdtClassifierFactory {
    fn default() -> Self {
        Self {
            config: GbdtConfig {
                loss: GbdtLoss::LogLoss,
                ..GbdtConfig::default()
            },
        }
    }
}

impl ClassifierFactory for HistGbdtClassifierFactory {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn ProbPredictor>> {
        let mut cfg = self.config.clone();
        cfg.loss = GbdtLoss::LogLoss;
        cfg.seed = seed;
        Ok(Box::new(HistGbdtClassifier::fit(x, y, weights, &cfg)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arborsum_core::RowBlockView;
    use so_linalg::Mat;

    #[test]
    fn native_layouts_borrow_and_predict_identically() -> SoResult<()> {
        let n = 80;
        let x = Mat::from_fn(n, 2, |i, j| ((i * (j + 1)) % 17) as f64);
        let y: Vec<_> = (0..n).map(|i| x[(i, 0)] - x[(i, 1)]).collect();
        let row = so_linalg::mat_to_row_major(x.as_ref());
        let row_view = so_linalg::mat_ref_row_major(&row, n, 2)?;
        let padded = Mat::from_fn(n + 3, 2, |i, j| if i < n { x[(i, j)] } else { f64::NAN });
        let padded_view = padded
            .as_ref()
            .subrows(0, n)
            .map_err(so_linalg::map_error)?;
        let mut scratch = Vec::new();
        assert!(
            matches!(feature_block("test", row_view, None, &mut scratch)?, RowBlockView::RowMajorF64(view) if view.data().as_ptr() == row.as_ptr())
        );
        assert!(
            matches!(feature_block("test", padded_view, None, &mut scratch)?, RowBlockView::ColMajorF64(view) if view.col_stride() == n + 3)
        );
        assert_eq!(scratch.capacity(), 0);
        let cfg = GbdtConfig {
            n_estimators: 5,
            min_child_samples: 3,
            ..Default::default()
        };
        let model = HistGbdtRegressor::fit(padded_view, &y, None, &cfg)?;
        let expected = model.predict(x.as_ref())?;
        assert!(expected.windows(2).any(|v| v[0] != v[1]));
        assert_eq!(model.predict(row_view)?, expected);
        assert_eq!(model.predict(padded_view)?, expected);
        assert_eq!(
            HistGbdtRegressor::fit(row_view, &y, None, &cfg)?.predict(row_view)?,
            expected
        );
        Ok(())
    }

    #[test]
    fn quantile_leaf_renewal_uses_residual_units() -> SoResult<()> {
        let x = Mat::from_fn(100, 1, |i, _| if i >= 50 { 1.0 } else { 0.0 });
        let y: Vec<_> = (0..100).map(|i| if i < 50 { -2.0 } else { 8.0 }).collect();
        let cfg = GbdtConfig {
            loss: GbdtLoss::Quantile { tau: 0.5 },
            n_estimators: 1,
            max_depth: 1,
            learning_rate: 1.0,
            reg_lambda: 100.0,
            monotone_constraints: Some(vec![1]),
            ..Default::default()
        };
        let model = HistGbdtRegressor::fit(x.as_ref(), &y, None, &cfg)?;
        assert_eq!(model.predict(x.as_ref())?, y);
        Ok(())
    }
}
