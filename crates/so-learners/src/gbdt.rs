//! Histogram Gradient Boosted Decision Trees backed by the pure-Rust `arborsum-gbdt` engine.
//!
//! [`HistGbdtRegressor`] and [`HistGbdtClassifier`] are thin adapters over
//! `arborsum_gbdt::GbdtBooster` running in native `f64` (`GradHessPrecision::F64`). All histogram
//! quantization, leaf-wise best-first growth, second-order Newton split search, histogram
//! subtraction, Fisher optimal native categorical splits, native `NaN` missing-value routing,
//! monotone bound propagation, whole-path interaction constraints, quantile/L1/MAPE leaf renewal,
//! relative-tolerance early stopping, warm-started `fit_continue`, and tree traversal execute
//! inside `arborsum-core` / `arborsum-gbdt`.

use std::f64::consts::LN_2;

use arborsum_core::config::{MAX_LEAF_WISE_DEPTH, MAX_LEAF_WISE_LEAVES};
use arborsum_core::{
    BinMapper, BinningConfig, BoostingConfig, DeterminismConfig, FeatureKind, FloatSlice,
    GradHessPrecision, ObjectiveSpec, ParallelismConfig, PostTransform, QuantizedDataset,
    RegularizationConfig, ThreadPool, TreeEnsemble, TreeGrowthConfig, TreeGrowthPolicy,
    exp_link_f64,
};
use arborsum_gbdt::{EvalSet, FitOptions, GbdtBooster};
use serde::{Deserialize, Serialize};
use so_core::{
    ConfigBuilder, Predictable, SoError, SoResult, SoRng, validate_non_negative, validate_positive,
};
use so_linalg::{Mat, MatRef, scale_by_pow2_exp};
use so_special::expit;

use crate::arbor::{
    ConditionedWeights, GbdtStorage, ShapChannelScale, TargetConditioner, arbor_err, arbor_threads,
    condition_weights_pow2, feature_block, predict_ensemble_raw, scale_nonneg_factor,
    scale_nonneg_pow2,
};
use crate::traits::{ClassifierFactory, Predictor, ProbPredictor, RegressorFactory};
use crate::utils::{
    PROB_EPS, build_categorical_mask, clip_prob, infer_feature_kinds, normalize_importances,
    validate_binary_targets, validate_multiclass_targets, validate_predict_x_with_policy,
    validate_xyw_with_nan_policy,
};

const NORMAL_NLL_LOG_SIGMA_MIN: f64 = -15.0;
const DEFAULT_POISSON_MAX_DELTA_STEP: f64 = 0.7;

const fn default_cat_smooth() -> f64 {
    10.0
}

const fn default_cat_l2() -> f64 {
    10.0
}

/// Loss function for [`HistGbdtRegressor`] and [`HistGbdtClassifier`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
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
    /// Poisson count deviance regression with log link $\mu = e^f$ ($y \ge 0$, $\sum w_i y_i > 0$).
    Poisson,
    /// Tweedie compound Poisson-Gamma deviance regression with log link and variance power $p \in (1, 2)$.
    Tweedie {
        /// Variance power strictly between `1.0` and `2.0`.
        variance_power: f64,
    },
    /// Gamma deviance regression with log link ($y > 0$).
    Gamma,
    /// Mean absolute error (L1) regression $|y - f|$.
    L1,
    /// Mean absolute percentage error regression $|f - y| / \max(1, |y|)$.
    Mape,
    /// Joint multi-quantile pinball regression for strictly ascending `alphas` in `(0, 1)`.
    MultiQuantile {
        /// Strictly ascending target quantiles in `(0, 1)`.
        alphas: Vec<f64>,
    },
    /// Heteroscedastic Gaussian negative log-likelihood predicting $[\mu, \ln \sigma]$.
    NormalNll,
    /// Multiclass softmax cross-entropy classification for $K = n_{\text{classes}} \ge 3$ classes.
    MulticlassSoftmax {
        /// Number of classes (`>= 3`; use `LogLoss` for binary classification).
        n_classes: usize,
    },
}

impl GbdtLoss {
    pub(crate) fn validate(&self) -> SoResult<()> {
        match self {
            Self::Squared
            | Self::LogLoss
            | Self::Poisson
            | Self::Gamma
            | Self::L1
            | Self::Mape
            | Self::NormalNll => Ok(()),
            Self::Huber { delta } => validate_positive("GbdtLoss::Huber::delta", *delta),
            Self::Quantile { tau } => {
                if !tau.is_finite() || *tau <= 0.0 || *tau >= 1.0 {
                    return Err(SoError::InvalidInput(format!(
                        "GbdtLoss::Quantile::tau must lie strictly in (0, 1), got {tau}"
                    )));
                }
                Ok(())
            }
            Self::Tweedie { variance_power } => {
                if !variance_power.is_finite() || *variance_power <= 1.0 || *variance_power >= 2.0 {
                    return Err(SoError::InvalidInput(format!(
                        "GbdtLoss::Tweedie::variance_power must lie strictly in (1, 2), got {variance_power}"
                    )));
                }
                Ok(())
            }
            Self::MultiQuantile { alphas } => {
                if alphas.is_empty() {
                    return Err(SoError::InvalidInput(
                        "GbdtLoss::MultiQuantile::alphas must be non-empty".to_owned(),
                    ));
                }
                for (idx, &alpha) in alphas.iter().enumerate() {
                    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
                        return Err(SoError::InvalidInput(format!(
                            "GbdtLoss::MultiQuantile::alphas[{idx}] must lie strictly in (0, 1), got {alpha}"
                        )));
                    }
                    if idx > 0 && alphas[idx - 1] >= alpha {
                        return Err(SoError::InvalidInput(format!(
                            "GbdtLoss::MultiQuantile::alphas must be strictly ascending: alphas[{}] ({}) >= alphas[{idx}] ({alpha})",
                            idx - 1,
                            alphas[idx - 1]
                        )));
                    }
                }
                Ok(())
            }
            Self::MulticlassSoftmax { n_classes } => {
                if *n_classes < 3 || u32::try_from(*n_classes).is_err() {
                    return Err(SoError::InvalidInput(format!(
                        "GbdtLoss::MulticlassSoftmax::n_classes must lie in 3..={}, got {n_classes}",
                        u32::MAX
                    )));
                }
                Ok(())
            }
        }
    }

    #[inline]
    fn is_classification(&self) -> bool {
        matches!(self, Self::LogLoss | Self::MulticlassSoftmax { .. })
    }

    #[inline]
    fn is_log_link(&self) -> bool {
        matches!(self, Self::Poisson | Self::Tweedie { .. } | Self::Gamma)
    }

    #[inline]
    fn num_outputs(&self) -> usize {
        match self {
            Self::MultiQuantile { alphas } => alphas.len(),
            Self::NormalNll => 2,
            Self::MulticlassSoftmax { n_classes } => *n_classes,
            _ => 1,
        }
    }
}

/// Hyperparameter configuration for [`HistGbdtRegressor`] and [`HistGbdtClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GbdtConfig {
    /// Loss function (default `Squared`).
    pub loss: GbdtLoss,
    /// Number of boosting iterations / trees per output channel (default `100`).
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
    /// Optional 0-based column indices treated as native Fisher-partitioned categorical features.
    #[serde(default)]
    pub categorical_features: Option<Vec<usize>>,
    /// Smoothing prior for categorical Fisher ordering ($\ge 0$, default `10.0`).
    #[serde(default = "default_cat_smooth")]
    pub cat_smooth: f64,
    /// Additional L2 regularization for categorical splits ($\ge 0$, default `10.0`).
    #[serde(default = "default_cat_l2")]
    pub cat_l2: f64,
    /// Allow `NaN` missing entries in feature matrix `x` with native learned missing-value routing (default `false`).
    #[serde(default)]
    pub allow_nan_features: bool,
    /// Optional whole-path feature interaction constraint groups (each inner group is non-empty).
    #[serde(default)]
    pub interaction_constraints: Option<Vec<Vec<usize>>>,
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
            categorical_features: None,
            cat_smooth: default_cat_smooth(),
            cat_l2: default_cat_l2(),
            allow_nan_features: false,
            interaction_constraints: None,
        }
    }
}

impl GbdtConfig {
    /// Start a fluent [`GbdtConfigBuilder`] initialized to [`GbdtConfig::default`].
    #[must_use]
    pub fn builder() -> GbdtConfigBuilder {
        GbdtConfigBuilder::default()
    }

    /// Set the boosting loss function.
    #[must_use]
    pub fn with_loss(mut self, loss: GbdtLoss) -> Self {
        self.loss = loss;
        self
    }

    /// Set the number of boosting rounds.
    #[must_use]
    pub fn with_n_estimators(mut self, n_estimators: usize) -> Self {
        self.n_estimators = n_estimators;
        self
    }

    /// Set the shrinkage learning rate.
    #[must_use]
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Set the maximum tree depth.
    #[must_use]
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Set the maximum leaves per tree.
    #[must_use]
    pub fn with_max_leaves(mut self, max_leaves: usize) -> Self {
        self.max_leaves = max_leaves;
        self
    }

    /// Set the minimum samples per child leaf.
    #[must_use]
    pub fn with_min_child_samples(mut self, min_child_samples: usize) -> Self {
        self.min_child_samples = min_child_samples;
        self
    }

    /// Set the minimum Hessian sum per child leaf.
    #[must_use]
    pub fn with_min_child_weight(mut self, min_child_weight: f64) -> Self {
        self.min_child_weight = min_child_weight;
        self
    }

    /// Set the L2 leaf weight regularization penalty.
    #[must_use]
    pub fn with_reg_lambda(mut self, reg_lambda: f64) -> Self {
        self.reg_lambda = reg_lambda;
        self
    }

    /// Set the L1 leaf weight regularization penalty.
    #[must_use]
    pub fn with_reg_alpha(mut self, reg_alpha: f64) -> Self {
        self.reg_alpha = reg_alpha;
        self
    }

    /// Set the minimum split gain threshold.
    #[must_use]
    pub fn with_min_split_gain(mut self, min_split_gain: f64) -> Self {
        self.min_split_gain = min_split_gain;
        self
    }

    /// Set the maximum histogram bin count per feature.
    #[must_use]
    pub fn with_max_bins(mut self, max_bins: usize) -> Self {
        self.max_bins = max_bins;
        self
    }

    /// Set the per-tree feature subsampling fraction.
    #[must_use]
    pub fn with_colsample_bytree(mut self, colsample_bytree: f64) -> Self {
        self.colsample_bytree = colsample_bytree;
        self
    }

    /// Set the per-tree row subsampling fraction.
    #[must_use]
    pub fn with_subsample(mut self, subsample: f64) -> Self {
        self.subsample = subsample;
        self
    }

    /// Set per-feature monotone split constraints (`-1`, `0`, `+1`).
    #[must_use]
    pub fn with_monotone_constraints(mut self, monotone_constraints: Option<Vec<i8>>) -> Self {
        self.monotone_constraints = monotone_constraints;
        self
    }

    /// Set internal holdout early-stopping patience rounds.
    #[must_use]
    pub fn with_early_stopping_rounds(mut self, early_stopping_rounds: Option<usize>) -> Self {
        self.early_stopping_rounds = early_stopping_rounds;
        self
    }

    /// Set the holdout validation fraction for early stopping.
    #[must_use]
    pub fn with_validation_fraction(mut self, validation_fraction: f64) -> Self {
        self.validation_fraction = validation_fraction;
        self
    }

    /// Set the deterministic master RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set 0-based column indices treated as native categorical features.
    #[must_use]
    pub fn with_categorical_features(mut self, categorical_features: Option<Vec<usize>>) -> Self {
        self.categorical_features = categorical_features;
        self
    }

    /// Set the categorical Fisher smoothing prior.
    #[must_use]
    pub fn with_cat_smooth(mut self, cat_smooth: f64) -> Self {
        self.cat_smooth = cat_smooth;
        self
    }

    /// Set the categorical L2 split regularization penalty.
    #[must_use]
    pub fn with_cat_l2(mut self, cat_l2: f64) -> Self {
        self.cat_l2 = cat_l2;
        self
    }

    /// Enable or disable native `NaN` feature routing in `x`.
    #[must_use]
    pub fn with_allow_nan_features(mut self, allow_nan_features: bool) -> Self {
        self.allow_nan_features = allow_nan_features;
        self
    }

    /// Set whole-path feature interaction constraint groups.
    #[must_use]
    pub fn with_interaction_constraints(
        mut self,
        interaction_constraints: Option<Vec<Vec<usize>>>,
    ) -> Self {
        self.interaction_constraints = interaction_constraints;
        self
    }

    pub(crate) fn validate_standalone(&self) -> SoResult<()> {
        self.loss.validate()?;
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
        validate_non_negative("GbdtConfig::cat_smooth", self.cat_smooth)?;
        validate_non_negative("GbdtConfig::cat_l2", self.cat_l2)?;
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
            for (j, &c) in mc.iter().enumerate() {
                if !(-1..=1).contains(&c) {
                    return Err(SoError::InvalidInput(format!(
                        "GbdtConfig::monotone_constraints[{j}] must be -1, 0, or +1, got {c}"
                    )));
                }
            }
        }
        if let Some(ref groups) = self.interaction_constraints {
            if groups.is_empty() {
                return Err(SoError::InvalidInput(
                    "GbdtConfig::interaction_constraints must contain at least one feature group"
                        .to_owned(),
                ));
            }
            for (g_idx, group) in groups.iter().enumerate() {
                if group.is_empty() {
                    return Err(SoError::InvalidInput(format!(
                        "GbdtConfig::interaction_constraints[{g_idx}] must be non-empty"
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

    fn validate(&self, n_features: usize, for_classification: bool) -> SoResult<Vec<bool>> {
        self.validate_standalone()?;
        if !for_classification && self.loss.is_classification() {
            return Err(SoError::InvalidInput(
                "HistGbdtRegressor requires a regression loss (use HistGbdtClassifier for LogLoss or MulticlassSoftmax)"
                    .to_owned(),
            ));
        }
        if for_classification && !self.loss.is_classification() {
            return Err(SoError::InvalidInput(
                "HistGbdtClassifier requires GbdtLoss::LogLoss or GbdtLoss::MulticlassSoftmax"
                    .to_owned(),
            ));
        }
        if let Some(ref mc) = self.monotone_constraints
            && mc.len() != n_features
        {
            return Err(SoError::DimensionMismatch {
                context: "GbdtConfig::monotone_constraints".to_owned(),
                expected: n_features,
                actual: mc.len(),
            });
        }
        if let Some(ref groups) = self.interaction_constraints {
            for (g_idx, group) in groups.iter().enumerate() {
                for &feat in group {
                    if feat >= n_features {
                        return Err(SoError::InvalidInput(format!(
                            "GbdtConfig::interaction_constraints[{g_idx}] contains feature {feat} >= n_features ({n_features})"
                        )));
                    }
                }
            }
        }
        build_categorical_mask(
            "GbdtConfig",
            n_features,
            self.categorical_features.as_deref(),
            self.monotone_constraints.as_deref(),
        )
    }
}

/// Fluent validated builder for [`GbdtConfig`] implementing [`so_core::ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GbdtConfigBuilder {
    config: GbdtConfig,
}

impl GbdtConfigBuilder {
    /// Set the boosting loss function.
    #[must_use]
    pub fn with_loss(mut self, loss: GbdtLoss) -> Self {
        self.config.loss = loss;
        self
    }

    /// Set the number of boosting rounds.
    #[must_use]
    pub fn with_n_estimators(mut self, n_estimators: usize) -> Self {
        self.config.n_estimators = n_estimators;
        self
    }

    /// Set the shrinkage learning rate.
    #[must_use]
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.config.learning_rate = learning_rate;
        self
    }

    /// Set the maximum tree depth.
    #[must_use]
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.config.max_depth = max_depth;
        self
    }

    /// Set the maximum leaves per tree.
    #[must_use]
    pub fn with_max_leaves(mut self, max_leaves: usize) -> Self {
        self.config.max_leaves = max_leaves;
        self
    }

    /// Set the minimum samples per child leaf.
    #[must_use]
    pub fn with_min_child_samples(mut self, min_child_samples: usize) -> Self {
        self.config.min_child_samples = min_child_samples;
        self
    }

    /// Set the minimum Hessian sum per child leaf.
    #[must_use]
    pub fn with_min_child_weight(mut self, min_child_weight: f64) -> Self {
        self.config.min_child_weight = min_child_weight;
        self
    }

    /// Set the L2 leaf weight regularization penalty.
    #[must_use]
    pub fn with_reg_lambda(mut self, reg_lambda: f64) -> Self {
        self.config.reg_lambda = reg_lambda;
        self
    }

    /// Set the L1 leaf weight regularization penalty.
    #[must_use]
    pub fn with_reg_alpha(mut self, reg_alpha: f64) -> Self {
        self.config.reg_alpha = reg_alpha;
        self
    }

    /// Set the minimum split gain threshold.
    #[must_use]
    pub fn with_min_split_gain(mut self, min_split_gain: f64) -> Self {
        self.config.min_split_gain = min_split_gain;
        self
    }

    /// Set the maximum histogram bin count per feature.
    #[must_use]
    pub fn with_max_bins(mut self, max_bins: usize) -> Self {
        self.config.max_bins = max_bins;
        self
    }

    /// Set the per-tree feature subsampling fraction.
    #[must_use]
    pub fn with_colsample_bytree(mut self, colsample_bytree: f64) -> Self {
        self.config.colsample_bytree = colsample_bytree;
        self
    }

    /// Set the per-tree row subsampling fraction.
    #[must_use]
    pub fn with_subsample(mut self, subsample: f64) -> Self {
        self.config.subsample = subsample;
        self
    }

    /// Set per-feature monotone split constraints.
    #[must_use]
    pub fn with_monotone_constraints(mut self, monotone_constraints: Option<Vec<i8>>) -> Self {
        self.config.monotone_constraints = monotone_constraints;
        self
    }

    /// Set internal holdout early-stopping patience rounds.
    #[must_use]
    pub fn with_early_stopping_rounds(mut self, early_stopping_rounds: Option<usize>) -> Self {
        self.config.early_stopping_rounds = early_stopping_rounds;
        self
    }

    /// Set the holdout validation fraction for early stopping.
    #[must_use]
    pub fn with_validation_fraction(mut self, validation_fraction: f64) -> Self {
        self.config.validation_fraction = validation_fraction;
        self
    }

    /// Set the deterministic master RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Set 0-based column indices treated as native categorical features.
    #[must_use]
    pub fn with_categorical_features(mut self, categorical_features: Option<Vec<usize>>) -> Self {
        self.config.categorical_features = categorical_features;
        self
    }

    /// Set the categorical Fisher smoothing prior.
    #[must_use]
    pub fn with_cat_smooth(mut self, cat_smooth: f64) -> Self {
        self.config.cat_smooth = cat_smooth;
        self
    }

    /// Set the categorical L2 split regularization penalty.
    #[must_use]
    pub fn with_cat_l2(mut self, cat_l2: f64) -> Self {
        self.config.cat_l2 = cat_l2;
        self
    }

    /// Enable or disable native `NaN` feature routing in `x`.
    #[must_use]
    pub fn with_allow_nan_features(mut self, allow_nan_features: bool) -> Self {
        self.config.allow_nan_features = allow_nan_features;
        self
    }

    /// Set whole-path feature interaction constraint groups.
    #[must_use]
    pub fn with_interaction_constraints(
        mut self,
        interaction_constraints: Option<Vec<Vec<usize>>>,
    ) -> Self {
        self.config.interaction_constraints = interaction_constraints;
        self
    }
}

impl ConfigBuilder for GbdtConfigBuilder {
    type Config = GbdtConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate_standalone()?;
        Ok(self.config)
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

/// Validate loss-specific target domain invariants over active targets (and training targets).
fn validate_loss_targets(
    context: &str,
    loss: &GbdtLoss,
    y_active: &[f64],
    y_tr: &[f64],
    w_tr: Option<&[f64]>,
) -> SoResult<()> {
    match loss {
        GbdtLoss::LogLoss => validate_binary_targets(context, y_active),
        GbdtLoss::MulticlassSoftmax { n_classes } => {
            validate_multiclass_targets(context, y_active, *n_classes)
        }
        GbdtLoss::Gamma => {
            for (idx, &v) in y_active.iter().enumerate() {
                if v <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "{context}: Gamma loss requires strictly positive targets (> 0), got y[{idx}] = {v}"
                    )));
                }
            }
            Ok(())
        }
        GbdtLoss::Poisson | GbdtLoss::Tweedie { .. } => {
            for (idx, &v) in y_active.iter().enumerate() {
                if v < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "{context}: Poisson/Tweedie loss requires non-negative targets (>= 0), got y[{idx}] = {v}"
                    )));
                }
            }
            let has_pos = match w_tr {
                Some(w) => y_tr
                    .iter()
                    .zip(w.iter())
                    .any(|(&yi, &wi)| wi > 0.0 && yi > 0.0),
                None => y_tr.iter().any(|&yi| yi > 0.0),
            };
            if !has_pos {
                return Err(SoError::InvalidInput(format!(
                    "{context}: Poisson/Tweedie loss requires strictly positive weighted training target sum"
                )));
            }
            Ok(())
        }
        GbdtLoss::Squared
        | GbdtLoss::Huber { .. }
        | GbdtLoss::Quantile { .. }
        | GbdtLoss::L1
        | GbdtLoss::Mape
        | GbdtLoss::MultiQuantile { .. }
        | GbdtLoss::NormalNll => Ok(()),
    }
}

/// Choose the exact equivalence-class [`TargetConditioner`] and optional 0-tree constant shortcut.
fn choose_conditioner_and_constant(
    loss: &GbdtLoss,
    y_tr: &[f64],
    w_tr: Option<&[f64]>,
    n_features: usize,
) -> SoResult<(TargetConditioner, Option<TreeEnsemble>)> {
    const CTX: &str = "HistGbdt::fit";
    match loss {
        GbdtLoss::Squared | GbdtLoss::Huber { .. } | GbdtLoss::L1 | GbdtLoss::Quantile { .. } => {
            let (cond, is_const) = TargetConditioner::from_targets(y_tr, w_tr);
            if is_const {
                let ens = TreeEnsemble::try_empty(n_features, vec![0.0], PostTransform::Identity)
                    .map_err(|e| arbor_err(CTX, e))?;
                return Ok((cond, Some(ens)));
            }
            Ok((cond, None))
        }
        GbdtLoss::MultiQuantile { alphas } => {
            let (cond, is_const) = TargetConditioner::from_targets(y_tr, w_tr);
            if is_const {
                let ens = TreeEnsemble::try_empty(
                    n_features,
                    vec![0.0; alphas.len()],
                    PostTransform::Identity,
                )
                .map_err(|e| arbor_err(CTX, e))?;
                return Ok((cond, Some(ens)));
            }
            Ok((cond, None))
        }
        GbdtLoss::Mape => {
            let first = y_tr[0];
            let is_const = y_tr.iter().all(|&v| v == first);
            if is_const {
                let ens = TreeEnsemble::try_empty(n_features, vec![first], PostTransform::Identity)
                    .map_err(|e| arbor_err(CTX, e))?;
                return Ok((TargetConditioner::IDENTITY, Some(ens)));
            }
            Ok((TargetConditioner::IDENTITY, None))
        }
        GbdtLoss::Poisson | GbdtLoss::Tweedie { .. } | GbdtLoss::Gamma => {
            let (cond, is_const, first) = TargetConditioner::from_positive_log_link(y_tr, w_tr);
            if is_const {
                let base_log = scale_by_pow2_exp(first, cond.y_exp).ln();
                if !base_log.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "{CTX}: constant positive target {first} produced non-finite log base score"
                    )));
                }
                let ens = TreeEnsemble::try_empty(n_features, vec![base_log], PostTransform::Exp)
                    .map_err(|e| arbor_err(CTX, e))?;
                return Ok((cond, Some(ens)));
            }
            Ok((cond, None))
        }
        GbdtLoss::NormalNll => {
            let (cond, is_const) = TargetConditioner::from_normal_nll(y_tr, w_tr);
            if is_const {
                let ens = TreeEnsemble::try_empty(
                    n_features,
                    vec![0.0, NORMAL_NLL_LOG_SIGMA_MIN],
                    PostTransform::Identity,
                )
                .map_err(|e| arbor_err(CTX, e))?;
                return Ok((cond, Some(ens)));
            }
            Ok((cond, None))
        }
        GbdtLoss::LogLoss | GbdtLoss::MulticlassSoftmax { .. } => {
            Ok((TargetConditioner::IDENTITY, None))
        }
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

    enum RegScaling {
        Dyadic { hess_exp: i32, grad_y_exp: i32 },
        Factor(f64),
    }

    let (objective, reg_scaling) = match &config.loss {
        GbdtLoss::Squared => (
            ObjectiveSpec::L2,
            RegScaling::Dyadic {
                hess_exp: w_exp,
                grad_y_exp: cond.y_exp,
            },
        ),
        GbdtLoss::LogLoss => (
            ObjectiveSpec::BinaryLogLoss,
            RegScaling::Dyadic {
                hess_exp: w_exp,
                grad_y_exp: 0,
            },
        ),
        GbdtLoss::Huber { delta } => {
            let delta_n = scale_by_pow2_exp(*delta, cond.y_exp);
            if !delta_n.is_finite() || delta_n <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{CTX}: Huber delta {delta} underflows or overflows relative to the target scale"
                )));
            }
            (
                ObjectiveSpec::Huber { delta: delta_n },
                RegScaling::Dyadic {
                    hess_exp: w_exp,
                    grad_y_exp: cond.y_exp,
                },
            )
        }
        GbdtLoss::Quantile { tau } => (
            ObjectiveSpec::Quantile { alpha: *tau },
            RegScaling::Dyadic {
                hess_exp: w_exp,
                grad_y_exp: 0,
            },
        ),
        GbdtLoss::L1 => (
            ObjectiveSpec::L1,
            RegScaling::Dyadic {
                hess_exp: w_exp,
                grad_y_exp: 0,
            },
        ),
        GbdtLoss::Mape => (
            ObjectiveSpec::Mape,
            RegScaling::Dyadic {
                hess_exp: w_exp,
                grad_y_exp: 0,
            },
        ),
        GbdtLoss::MultiQuantile { alphas } => (
            ObjectiveSpec::MultiQuantile {
                alphas: alphas.clone(),
            },
            RegScaling::Dyadic {
                hess_exp: w_exp,
                grad_y_exp: 0,
            },
        ),
        GbdtLoss::NormalNll => (
            ObjectiveSpec::NormalNLL,
            RegScaling::Dyadic {
                hess_exp: w_exp,
                grad_y_exp: 0,
            },
        ),
        GbdtLoss::Poisson => (
            ObjectiveSpec::Poisson {
                max_delta_step: DEFAULT_POISSON_MAX_DELTA_STEP,
            },
            RegScaling::Dyadic {
                hess_exp: w_exp.saturating_add(cond.y_exp),
                grad_y_exp: 0,
            },
        ),
        GbdtLoss::Gamma => (
            ObjectiveSpec::Gamma,
            RegScaling::Dyadic {
                hess_exp: w_exp,
                grad_y_exp: 0,
            },
        ),
        GbdtLoss::Tweedie { variance_power } => {
            let p = *variance_power;
            let scaling = if cond.y_exp == 0 {
                RegScaling::Dyadic {
                    hess_exp: w_exp,
                    grad_y_exp: 0,
                }
            } else {
                let raw_factor = ((2.0 - p) * (cond.y_exp as f64)).exp2();
                let factor = scale_by_pow2_exp(raw_factor, w_exp);
                if !factor.is_finite() || factor <= 0.0 {
                    return Err(SoError::NumericalInstability(format!(
                        "{CTX}: Tweedie regularization scale overflowed or underflowed for variance_power={p}, y_exp={}",
                        cond.y_exp
                    )));
                }
                RegScaling::Factor(factor)
            };
            (ObjectiveSpec::Tweedie { variance_power: p }, scaling)
        }
        GbdtLoss::MulticlassSoftmax { n_classes } => {
            let num_classes = u32::try_from(*n_classes).map_err(|_| {
                SoError::InvalidInput(format!("{CTX}: n_classes {n_classes} exceeds u32::MAX"))
            })?;
            (
                ObjectiveSpec::MulticlassSoftmax { num_classes },
                RegScaling::Dyadic {
                    hess_exp: w_exp,
                    grad_y_exp: 0,
                },
            )
        }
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

    let (min_child_weight, min_split_gain, reg_alpha, reg_lambda, cat_l2, cat_smooth) =
        match reg_scaling {
            RegScaling::Dyadic {
                hess_exp,
                grad_y_exp,
            } => (
                scale_nonneg_pow2(config.min_child_weight, hess_exp),
                scale_nonneg_pow2(
                    config.min_split_gain,
                    1_i32
                        .saturating_add(hess_exp)
                        .saturating_add(grad_y_exp.saturating_mul(2)),
                ),
                scale_nonneg_pow2(config.reg_alpha, hess_exp.saturating_add(grad_y_exp)),
                scale_nonneg_pow2(config.reg_lambda, hess_exp),
                scale_nonneg_pow2(config.cat_l2, hess_exp),
                scale_nonneg_pow2(config.cat_smooth, hess_exp),
            ),
            RegScaling::Factor(factor) => (
                scale_nonneg_factor(config.min_child_weight, factor),
                scale_nonneg_factor(config.min_split_gain, 2.0 * factor),
                scale_nonneg_factor(config.reg_alpha, factor),
                scale_nonneg_factor(config.reg_lambda, factor),
                scale_nonneg_factor(config.cat_l2, factor),
                scale_nonneg_factor(config.cat_smooth, factor),
            ),
        };

    let policy = TreeGrowthPolicy::LeafWise {
        num_leaves,
        max_depth: u32::try_from(config.max_depth)
            .ok()
            .filter(|&d| d <= MAX_LEAF_WISE_DEPTH),
    };
    let growth = TreeGrowthConfig::new()
        .with_policy(policy)
        .with_min_child_samples(u32::try_from(config.min_child_samples).unwrap_or(u32::MAX))
        .with_min_child_weight(min_child_weight)
        .with_min_split_gain(min_split_gain);
    let regularization = RegularizationConfig::new()
        .with_reg_alpha(reg_alpha)
        .with_reg_lambda(reg_lambda)
        .with_cat_l2(cat_l2)
        .with_cat_smooth(cat_smooth);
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
        .with_interaction_constraints(config.interaction_constraints.clone())
        .with_early_stopping_rounds(early_stopping_rounds))
}

/// Split indices into deterministic `(train_rows, val_rows)` when early stopping is active.
fn split_train_val(
    n: usize,
    y: &[f64],
    loss: &GbdtLoss,
    val_frac: f64,
    rng: &mut SoRng,
) -> (Vec<usize>, Vec<usize>) {
    let n_val = (((n as f64) * val_frac).round() as usize).clamp(1, n / 2);
    match loss {
        GbdtLoss::LogLoss => {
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
        GbdtLoss::MulticlassSoftmax { n_classes } => {
            let k = *n_classes;
            let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); k];
            for (i, &yi) in y.iter().enumerate() {
                let c = (yi as usize).min(k - 1);
                buckets[c].push(i);
            }
            if buckets.iter().any(|b| b.len() >= 2) {
                let mut val = Vec::with_capacity(n_val);
                let mut tr = Vec::with_capacity(n);
                for bucket in &mut buckets {
                    if bucket.len() >= 2 {
                        rng.shuffle(bucket);
                        let nv = (((bucket.len() as f64) * val_frac).round() as usize)
                            .clamp(1, bucket.len() - 1);
                        val.extend_from_slice(&bucket[..nv]);
                        tr.extend_from_slice(&bucket[nv..]);
                    } else {
                        tr.extend_from_slice(bucket);
                    }
                }
                if !val.is_empty() && !tr.is_empty() {
                    tr.sort_unstable();
                    val.sort_unstable();
                    return (tr, val);
                }
            }
        }
        _ => {}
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
    storage: GbdtStorage,
    cond: TargetConditioner,
    feature_importances: Vec<f64>,
    best_iteration: usize,
    config: GbdtConfig,
    #[serde(default)]
    categorical_mask: Vec<bool>,
}

/// Fitted boosted ensemble shared by the regressor and the classifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawGbdtEnsembleCore")]
struct GbdtEnsembleCore {
    n_features: usize,
    storage: GbdtStorage,
    cond: TargetConditioner,
    feature_importances: Vec<f64>,
    best_iteration: usize,
    config: GbdtConfig,
    categorical_mask: Vec<bool>,
}

impl TryFrom<RawGbdtEnsembleCore> for GbdtEnsembleCore {
    type Error = String;

    fn try_from(raw: RawGbdtEnsembleCore) -> Result<Self, Self::Error> {
        let ensemble = raw.storage.ensemble();
        if ensemble.n_features() != raw.n_features {
            return Err(format!(
                "GbdtEnsembleCore: ensemble.n_features() ({}) != n_features ({})",
                ensemble.n_features(),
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
        let categorical_mask = if raw.categorical_mask.is_empty() {
            build_categorical_mask(
                "GbdtEnsembleCore",
                raw.n_features,
                raw.config.categorical_features.as_deref(),
                raw.config.monotone_constraints.as_deref(),
            )
            .map_err(|e| e.to_string())?
        } else {
            if raw.categorical_mask.len() != raw.n_features {
                return Err(format!(
                    "GbdtEnsembleCore: categorical_mask.len() ({}) != n_features ({})",
                    raw.categorical_mask.len(),
                    raw.n_features
                ));
            }
            raw.categorical_mask
        };
        Ok(Self {
            n_features: raw.n_features,
            storage: raw.storage,
            cond: raw.cond,
            feature_importances: raw.feature_importances,
            best_iteration: raw.best_iteration,
            config: raw.config,
            categorical_mask,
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
        let (n, p) = validate_xyw_with_nan_policy(CTX, x, y, weights, config.allow_nan_features)?;
        let categorical_mask = config.validate(p, for_classification)?;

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
                    &config.loss,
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

        validate_loss_targets(CTX, &config.loss, &y_active, &y_tr, w_tr.as_deref())?;

        // Validate categorical columns across all active rows (train + validation).
        let feature_kinds = infer_feature_kinds(
            CTX,
            x,
            active_rows.as_deref(),
            &categorical_mask,
            config.allow_nan_features,
        )?;
        let has_categorical = categorical_mask.iter().any(|&c| c);

        let (cond, const_ensemble) =
            choose_conditioner_and_constant(&config.loss, &y_tr, w_tr.as_deref(), p)?;
        if let Some(ensemble) = const_ensemble {
            return Ok(Self {
                n_features: p,
                storage: GbdtStorage::Constant(ensemble),
                cond,
                feature_importances: vec![0.0; p],
                best_iteration: 0,
                config: config.clone(),
                categorical_mask,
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
        if has_categorical {
            options = options.with_feature_kinds(&feature_kinds);
        }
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
        let kept_iters = model.num_iterations();

        Ok(Self {
            n_features: p,
            storage: GbdtStorage::Fitted(Box::new(model)),
            cond,
            feature_importances,
            best_iteration: kept_iters,
            config: config.clone(),
            categorical_mask,
        })
    }

    fn fit_continue(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        additional_rounds: usize,
    ) -> SoResult<Self> {
        const CTX: &str = "HistGbdt::fit_continue";
        if additional_rounds == 0 || u32::try_from(additional_rounds).is_err() {
            return Err(SoError::InvalidInput(format!(
                "{CTX}: additional_rounds must lie in 1..={}, got {additional_rounds}",
                u32::MAX
            )));
        }
        let add_u32 = u32::try_from(additional_rounds).map_err(|_| {
            SoError::InvalidInput(format!("{CTX}: additional_rounds exceeds u32::MAX"))
        })?;
        let (n, p) =
            validate_xyw_with_nan_policy(CTX, x, y, weights, self.config.allow_nan_features)?;
        if p != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: format!("{CTX} columns"),
                expected: self.n_features,
                actual: p,
            });
        }
        validate_predict_x_with_policy(
            CTX,
            x,
            self.n_features,
            self.config.allow_nan_features,
            Some(&self.categorical_mask),
        )?;

        let ConditionedWeights {
            w_exp,
            active_rows,
            weights: active_w,
        } = condition_weights_pow2(CTX, weights, n)?;
        let n_active = active_rows.as_ref().map_or(n, Vec::len);
        let y_active = gather(y, active_rows.as_deref());

        let Some(prev_model) = self.storage.gbdt_model() else {
            // 0-tree constant-target shortcut: allow continuation only when targets remain
            // identically constant at the fitted constant value.
            let expected_const = match &self.config.loss {
                GbdtLoss::Mape => self.storage.ensemble().base_scores()[0],
                GbdtLoss::Poisson | GbdtLoss::Tweedie { .. } | GbdtLoss::Gamma => {
                    scale_by_pow2_exp(
                        exp_link_f64(self.storage.ensemble().base_scores()[0]),
                        -self.cond.y_exp,
                    )
                }
                _ => self.cond.shift,
            };
            if y_active.iter().all(|&v| v == expected_const) {
                let mut next = self.clone();
                next.config.n_estimators =
                    next.config.n_estimators.saturating_add(additional_rounds);
                return Ok(next);
            }
            return Err(SoError::InvalidInput(format!(
                "{CTX}: cannot continue a 0-tree constant-target model with non-constant targets; call fit() instead"
            )));
        };

        let mut rng = SoRng::seed(self.config.seed);
        let (tr_local, val_local) = match self.config.early_stopping_rounds {
            Some(_) if n_active >= 10 => {
                let (tr, va) = split_train_val(
                    n_active,
                    &y_active,
                    &self.config.loss,
                    self.config.validation_fraction,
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

        validate_loss_targets(CTX, &self.config.loss, &y_active, &y_tr, w_tr.as_deref())?;

        // Reuse the exact fitted FeatureKinds (including exact categorical cardinality) from
        // `prev_model.mappers()` so `from_block_with_mappers` never rejects smaller new batches.
        let feature_kinds: Vec<FeatureKind> = prev_model
            .mappers()
            .iter()
            .map(BinMapper::feature_kind)
            .collect();

        let threads = arbor_threads();
        let boost_cfg = boosting_config(&self.config, self.cond, w_exp, n_tr, threads, has_val)?;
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
        let qds = QuantizedDataset::from_block_with_mappers(
            train_view,
            &feature_kinds,
            prev_model.mappers(),
            &prev_model.config().binning,
            &pool,
        )
        .map_err(|e| arbor_err(CTX, e))?;

        let t_tr: Vec<f64> = if self.cond.is_identity() {
            y_tr
        } else {
            y_tr.iter().map(|&v| self.cond.normalize(v)).collect()
        };

        let mut val_buf = Vec::new();
        let t_val: Vec<f64> = val_local
            .iter()
            .map(|&k| self.cond.normalize(y_active[k]))
            .collect();
        let w_val = active_w.as_deref().map(|wf| gather(wf, Some(&val_local)));

        let mut options = FitOptions::new()
            .with_early_stopping_rtol(64.0 * f64::EPSILON)
            .with_feature_kinds(&feature_kinds);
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
            .fit_continue_targets_with_pool(
                prev_model,
                &qds,
                prev_model.mappers(),
                FloatSlice::F64(&t_tr),
                add_u32,
                options,
                &pool,
            )
            .map_err(|e| arbor_err(CTX, e))?;

        let mut feature_importances = model.feature_importance_gain().to_vec();
        normalize_importances(&mut feature_importances);
        let kept_iters = model.num_iterations();
        let mut next_config = self.config.clone();
        next_config.n_estimators = prev_model
            .num_iterations()
            .saturating_add(additional_rounds);

        Ok(Self {
            n_features: self.n_features,
            storage: GbdtStorage::Fitted(Box::new(model)),
            cond: self.cond,
            feature_importances,
            best_iteration: kept_iters,
            config: next_config,
            categorical_mask: self.categorical_mask.clone(),
        })
    }

    #[inline]
    fn ensemble(&self) -> &TreeEnsemble {
        self.storage.ensemble()
    }

    /// Evaluate internal raw additive margins (row-major `n_rows * num_outputs`) and denormalize
    /// every channel into user-facing raw margin units.
    fn predict_raw_flat(&self, context: &str, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let mut raw = predict_ensemble_raw(context, self.ensemble(), x, true)?;
        let num_outputs = self.ensemble().num_outputs();
        match &self.config.loss {
            GbdtLoss::Squared
            | GbdtLoss::Huber { .. }
            | GbdtLoss::Quantile { .. }
            | GbdtLoss::L1
            | GbdtLoss::MultiQuantile { .. } => {
                if !self.cond.is_identity() {
                    for v in &mut raw {
                        *v = self.cond.denormalize(*v);
                        if !v.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "{context}: prediction overflowed finite f64 range"
                            )));
                        }
                    }
                }
            }
            GbdtLoss::Poisson | GbdtLoss::Tweedie { .. } | GbdtLoss::Gamma => {
                if self.cond.y_exp != 0 {
                    let log_shift = (self.cond.y_exp as f64) * LN_2;
                    for v in &mut raw {
                        *v -= log_shift;
                    }
                }
            }
            GbdtLoss::NormalNll => {
                let log_shift = (self.cond.y_exp as f64) * LN_2;
                for chunk in raw.chunks_exact_mut(num_outputs) {
                    chunk[0] = self.cond.denormalize(chunk[0]);
                    if self.cond.y_exp != 0 {
                        chunk[1] -= log_shift;
                    }
                    if !chunk[0].is_finite() || !chunk[1].is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "{context}: NormalNll prediction overflowed finite f64 range"
                        )));
                    }
                }
            }
            GbdtLoss::Mape | GbdtLoss::LogLoss | GbdtLoss::MulticlassSoftmax { .. } => {}
        }
        for &v in &raw {
            if !v.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "{context}: prediction overflowed finite f64 range"
                )));
            }
        }
        Ok(raw)
    }

    /// Evaluate response-scale outputs (row-major `n_rows * num_outputs`) for regression losses.
    fn predict_reg_response_flat(&self, context: &str, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if self.config.loss.is_log_link() {
            let internal_raw = predict_ensemble_raw(context, self.ensemble(), x, true)?;
            let mut out = Vec::with_capacity(internal_raw.len());
            for r in internal_raw {
                let mu = scale_by_pow2_exp(exp_link_f64(r), -self.cond.y_exp);
                if !mu.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "{context}: log-link response overflowed finite f64 range"
                    )));
                }
                out.push(mu);
            }
            return Ok(out);
        }
        self.predict_raw_flat(context, x)
    }

    /// Per-output-channel TreeSHAP rescaling rules ensuring exact local accuracy against
    /// `predict_raw` / `predict_multi_raw` / `predict_raw_matrix`.
    fn shap_channels(&self) -> Vec<ShapChannelScale> {
        let k = self.ensemble().num_outputs();
        match &self.config.loss {
            GbdtLoss::Squared
            | GbdtLoss::Huber { .. }
            | GbdtLoss::Quantile { .. }
            | GbdtLoss::L1
            | GbdtLoss::MultiQuantile { .. } => vec![ShapChannelScale::from_affine(self.cond); k],
            GbdtLoss::Poisson | GbdtLoss::Tweedie { .. } | GbdtLoss::Gamma => {
                vec![ShapChannelScale::from_log_link(self.cond.y_exp); k]
            }
            GbdtLoss::NormalNll => vec![
                ShapChannelScale::from_affine(self.cond),
                ShapChannelScale::from_log_link(self.cond.y_exp),
            ],
            GbdtLoss::Mape | GbdtLoss::LogLoss | GbdtLoss::MulticlassSoftmax { .. } => {
                vec![ShapChannelScale::IDENTITY; k]
            }
        }
    }
}

/// Convert row-major flat buffer `flat` of length `n_rows * n_cols` into a `Mat<f64>`.
fn row_major_to_mat(flat: &[f64], n_rows: usize, n_cols: usize) -> Mat<f64> {
    Mat::from_fn(n_rows, n_cols, |r, c| flat[r * n_cols + c])
}

/// Stable max-shifted softmax over `logits`, clipped to `>= PROB_EPS` and renormalized so every
/// probability is strictly in `(0, 1)` and sums to `1.0`.
fn clipped_softmax_row(logits: &[f64], dst: &mut [f64]) {
    let max_z = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum_e = 0.0_f64;
    for (out, &z) in dst.iter_mut().zip(logits.iter()) {
        let e = (z - max_z).exp();
        *out = e;
        sum_e += e;
    }
    let inv_sum = 1.0 / sum_e;
    let mut sum_c = 0.0_f64;
    for out in dst.iter_mut() {
        let p = (*out * inv_sum).clamp(PROB_EPS, 1.0 - PROB_EPS);
        *out = p;
        sum_c += p;
    }
    let inv_c = 1.0 / sum_c;
    for out in dst.iter_mut() {
        *out *= inv_c;
    }
}

// ============================================================================
// 1. HistGbdtRegressor
// ============================================================================

/// Histogram GBDT Regressor supporting `Squared`, `Huber`, `Quantile`, `L1`, `Mape`,
/// `Poisson`, `Tweedie`, `Gamma`, `MultiQuantile`, and `NormalNll` backed by `arborsum-gbdt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistGbdtRegressor {
    core: GbdtEnsembleCore,
}

impl HistGbdtRegressor {
    /// Start a fluent [`GbdtConfigBuilder`] for configuring a regressor.
    #[must_use]
    pub fn builder() -> GbdtConfigBuilder {
        GbdtConfig::builder()
    }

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

    /// Warm-start continuation adding `additional_rounds` boosting iterations onto this fitted
    /// regressor, reusing the fitted `BinMappers` and `TargetConditioner` for `0`-ULP parity
    /// with a single monolithic fit.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid rounds, dimensions, targets, or incompatible 0-tree state.
    pub fn fit_continue(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        additional_rounds: usize,
    ) -> SoResult<Self> {
        let core = self.core.fit_continue(x, y, weights, additional_rounds)?;
        Ok(Self { core })
    }

    /// Predict continuous responses for every row of `x`.
    ///
    /// For `Poisson`, `Tweedie`, and `Gamma`, returns the positive mean $\hat{\mu}(x) = e^{\hat{f}(x)}$.
    /// For `NormalNll`, returns the conditional mean $\hat{\mu}(x)$ (channel 0; use [`Self::predict_multi`]
    /// for both $[\hat{\mu}(x), \widehat{\ln \sigma}(x)]$).
    /// For `MultiQuantile` with $K \ge 2$ quantiles, returns [`SoError::UnsupportedOperation`]
    /// directing callers to [`Self::predict_multi`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch, invalid inputs, or multi-quantile ($K \ge 2$) dispatch.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        const CTX: &str = "HistGbdtRegressor::predict";
        validate_predict_x_with_policy(
            CTX,
            x,
            self.core.n_features,
            self.core.config.allow_nan_features,
            Some(&self.core.categorical_mask),
        )?;
        match &self.core.config.loss {
            GbdtLoss::MultiQuantile { alphas } if alphas.len() >= 2 => {
                Err(SoError::UnsupportedOperation(
                    "HistGbdtRegressor::predict is scalar; use predict_multi() for MultiQuantile with >= 2 quantiles"
                        .to_owned(),
                ))
            }
            GbdtLoss::NormalNll => {
                let flat = self.core.predict_reg_response_flat(CTX, x)?;
                Ok(flat.as_chunks::<2>().0.iter().map(|row| row[0]).collect())
            }
            _ => self.core.predict_reg_response_flat(CTX, x),
        }
    }

    /// Predict scalar raw additive margins for every row of `x` (e.g. $\ln \hat{\mu}(x)$ for
    /// `Poisson`/`Tweedie`/`Gamma`, $\hat{\mu}(x)$ for `NormalNll`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch, invalid inputs, or multi-quantile ($K \ge 2$) dispatch.
    pub fn predict_raw(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        const CTX: &str = "HistGbdtRegressor::predict_raw";
        validate_predict_x_with_policy(
            CTX,
            x,
            self.core.n_features,
            self.core.config.allow_nan_features,
            Some(&self.core.categorical_mask),
        )?;
        match &self.core.config.loss {
            GbdtLoss::MultiQuantile { alphas } if alphas.len() >= 2 => {
                Err(SoError::UnsupportedOperation(
                    "HistGbdtRegressor::predict_raw is scalar; use predict_multi_raw() for MultiQuantile with >= 2 quantiles"
                        .to_owned(),
                ))
            }
            GbdtLoss::NormalNll => {
                let flat = self.core.predict_raw_flat(CTX, x)?;
                Ok(flat.as_chunks::<2>().0.iter().map(|row| row[0]).collect())
            }
            _ => self.core.predict_raw_flat(CTX, x),
        }
    }

    /// Predict `(n_rows, num_outputs)` response matrix for every row of `x` (e.g.
    /// $[\hat{q}_{\alpha_0}, \dots, \hat{q}_{\alpha_{K-1}}]$ for `MultiQuantile`,
    /// $[\hat{\mu}, \widehat{\ln \sigma}]$ for `NormalNll`, or `(n_rows, 1)` for scalar losses).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or invalid inputs.
    pub fn predict_multi(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        const CTX: &str = "HistGbdtRegressor::predict_multi";
        validate_predict_x_with_policy(
            CTX,
            x,
            self.core.n_features,
            self.core.config.allow_nan_features,
            Some(&self.core.categorical_mask),
        )?;
        let flat = self.core.predict_reg_response_flat(CTX, x)?;
        Ok(row_major_to_mat(&flat, x.nrows(), self.num_outputs()))
    }

    /// Predict `(n_rows, num_outputs)` raw additive margin matrix for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or invalid inputs.
    pub fn predict_multi_raw(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        const CTX: &str = "HistGbdtRegressor::predict_multi_raw";
        validate_predict_x_with_policy(
            CTX,
            x,
            self.core.n_features,
            self.core.config.allow_nan_features,
            Some(&self.core.categorical_mask),
        )?;
        let flat = self.core.predict_raw_flat(CTX, x)?;
        Ok(row_major_to_mat(&flat, x.nrows(), self.num_outputs()))
    }

    /// Normalized total-gain feature importances (all zeros when no split was retained).
    #[must_use]
    pub fn feature_importances(&self) -> &[f64] {
        &self.core.feature_importances
    }

    /// Number of retained boosted trees (equals `iterations * trees_per_iteration`).
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.core.ensemble().num_trees()
    }

    /// Number of expected input features.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.core.n_features
    }

    /// Number of outputs per observation (`1` for scalar losses, `alphas.len()` for `MultiQuantile`, `2` for `NormalNll`).
    #[must_use]
    pub fn num_outputs(&self) -> usize {
        self.core.config.loss.num_outputs()
    }

    /// Best boosting iteration count selected (equals retained iterations when early stopping is disabled).
    #[must_use]
    pub fn best_iteration(&self) -> usize {
        self.core.best_iteration
    }

    /// Hyperparameter configuration used to train this ensemble.
    #[must_use]
    pub fn config(&self) -> &GbdtConfig {
        &self.core.config
    }

    pub(crate) fn ensemble(&self) -> &TreeEnsemble {
        self.core.ensemble()
    }

    pub(crate) fn shap_channels(&self) -> Vec<ShapChannelScale> {
        self.core.shap_channels()
    }

    pub(crate) fn allow_nan_features(&self) -> bool {
        self.core.config.allow_nan_features
    }

    pub(crate) fn categorical_mask(&self) -> &[bool] {
        &self.core.categorical_mask
    }
}

impl Predictor for HistGbdtRegressor {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict(self, x)
    }
}

impl Predictable<MatRef<'_, f64>> for HistGbdtRegressor {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        Self::predict(self, *input)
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

/// Histogram GBDT Binary (`LogLoss`) & Multiclass (`MulticlassSoftmax`) Classifier backed by
/// `arborsum-gbdt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistGbdtClassifier {
    core: GbdtEnsembleCore,
}

impl HistGbdtClassifier {
    /// Start a fluent [`GbdtConfigBuilder`] initialized to binary [`GbdtLoss::LogLoss`].
    #[must_use]
    pub fn builder() -> GbdtConfigBuilder {
        GbdtConfig::builder().with_loss(GbdtLoss::LogLoss)
    }

    /// Fit a Histogram GBDT classifier on `(x, y)` using `LogLoss` (binary `y in [0, 1]`) or
    /// `MulticlassSoftmax { n_classes }` (integer `y in {0, ..., K-1}`).
    ///
    /// For backwards compatibility, passing `GbdtConfig::default()` (`loss: GbdtLoss::Squared`)
    /// is mapped to `GbdtLoss::LogLoss`; all other non-classification losses return
    /// [`SoError::InvalidInput`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, targets, weights, or hyperparameters.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &GbdtConfig,
    ) -> SoResult<Self> {
        let mut cls_cfg = config.clone();
        match &cls_cfg.loss {
            GbdtLoss::Squared | GbdtLoss::LogLoss => {
                cls_cfg.loss = GbdtLoss::LogLoss;
            }
            GbdtLoss::MulticlassSoftmax { .. } => {}
            _ => {
                return Err(SoError::InvalidInput(
                    "HistGbdtClassifier requires GbdtLoss::LogLoss or GbdtLoss::MulticlassSoftmax"
                        .to_owned(),
                ));
            }
        }
        let core = GbdtEnsembleCore::fit(x, y, weights, &cls_cfg, true)?;
        Ok(Self { core })
    }

    /// Warm-start continuation adding `additional_rounds` boosting iterations onto this fitted
    /// classifier.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid rounds, dimensions, or targets.
    pub fn fit_continue(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        additional_rounds: usize,
    ) -> SoResult<Self> {
        let core = self.core.fit_continue(x, y, weights, additional_rounds)?;
        Ok(Self { core })
    }

    /// Number of target classes (`2` for binary `LogLoss`, `K >= 3` for `MulticlassSoftmax`).
    #[must_use]
    pub fn n_classes(&self) -> usize {
        match &self.core.config.loss {
            GbdtLoss::MulticlassSoftmax { n_classes } => *n_classes,
            _ => 2,
        }
    }

    /// Number of expected input features.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.core.n_features
    }

    /// Predict binary raw log-odds margin scores for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for multiclass classifiers (`n_classes() >= 3`),
    /// or [`SoError`] on column mismatch / invalid inputs.
    pub fn predict_raw(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        const CTX: &str = "HistGbdtClassifier::predict_raw";
        if self.n_classes() >= 3 {
            return Err(SoError::UnsupportedOperation(
                "HistGbdtClassifier::predict_raw is binary-only; use predict_raw_matrix() for multiclass models"
                    .to_owned(),
            ));
        }
        validate_predict_x_with_policy(
            CTX,
            x,
            self.core.n_features,
            self.core.config.allow_nan_features,
            Some(&self.core.categorical_mask),
        )?;
        self.core.predict_raw_flat(CTX, x)
    }

    /// Predict binary positive-class probabilities clipped safely to `[1e-12, 1 - 1e-12]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for multiclass classifiers (`n_classes() >= 3`),
    /// or [`SoError`] on column mismatch / invalid inputs.
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let raw = self.predict_raw(x)?;
        Ok(raw.into_iter().map(|eta| clip_prob(expit(eta))).collect())
    }

    /// Predict raw margin matrix: `(n_rows, 1)` log-odds for binary `LogLoss` or
    /// `(n_rows, n_classes)` raw logits for `MulticlassSoftmax`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or invalid inputs.
    pub fn predict_raw_matrix(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        const CTX: &str = "HistGbdtClassifier::predict_raw_matrix";
        validate_predict_x_with_policy(
            CTX,
            x,
            self.core.n_features,
            self.core.config.allow_nan_features,
            Some(&self.core.categorical_mask),
        )?;
        let flat = self.core.predict_raw_flat(CTX, x)?;
        let k_raw = self.core.ensemble().num_outputs();
        Ok(row_major_to_mat(&flat, x.nrows(), k_raw))
    }

    /// Predict `(n_rows, n_classes)` class probability matrix on the probability simplex:
    /// `[1 - p, p]` for binary `LogLoss` and max-shifted clipped-renormalized softmax for
    /// `MulticlassSoftmax`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or invalid inputs.
    pub fn predict_proba_matrix(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        const CTX: &str = "HistGbdtClassifier::predict_proba_matrix";
        validate_predict_x_with_policy(
            CTX,
            x,
            self.core.n_features,
            self.core.config.allow_nan_features,
            Some(&self.core.categorical_mask),
        )?;
        let n = x.nrows();
        let k = self.n_classes();
        if k == 2 {
            let raw = self.core.predict_raw_flat(CTX, x)?;
            let mut mat = Mat::zeros(n, 2);
            for (r, &eta) in raw.iter().enumerate() {
                let p1 = clip_prob(expit(eta));
                mat[(r, 0)] = 1.0 - p1;
                mat[(r, 1)] = p1;
            }
            return Ok(mat);
        }
        let raw = self.core.predict_raw_flat(CTX, x)?;
        let mut mat = Mat::zeros(n, k);
        let mut row_buf = vec![0.0_f64; k];
        for (r, logits) in raw.chunks_exact(k).enumerate() {
            clipped_softmax_row(logits, &mut row_buf);
            for (c, &p) in row_buf.iter().enumerate() {
                mat[(r, c)] = p;
            }
        }
        Ok(mat)
    }

    /// Predict argmax class indices in `0..n_classes()`, tie-breaking strictly to the smallest
    /// class index.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or invalid inputs.
    pub fn predict_multiclass(&self, x: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        let proba = self.predict_proba_matrix(x)?;
        let n = proba.nrows();
        let k = proba.ncols();
        let mut preds = Vec::with_capacity(n);
        for r in 0..n {
            let mut best_c = 0usize;
            let mut best_p = proba[(r, 0)];
            for c in 1..k {
                let p = proba[(r, c)];
                if p > best_p {
                    best_p = p;
                    best_c = c;
                }
            }
            preds.push(best_c);
        }
        Ok(preds)
    }

    /// Normalized total-gain feature importances (all zeros when no split was retained).
    #[must_use]
    pub fn feature_importances(&self) -> &[f64] {
        &self.core.feature_importances
    }

    /// Number of retained boosted trees.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.core.ensemble().num_trees()
    }

    /// Best boosting iteration count selected.
    #[must_use]
    pub fn best_iteration(&self) -> usize {
        self.core.best_iteration
    }

    /// Hyperparameter configuration used to train this classifier.
    #[must_use]
    pub fn config(&self) -> &GbdtConfig {
        &self.core.config
    }

    pub(crate) fn ensemble(&self) -> &TreeEnsemble {
        self.core.ensemble()
    }

    pub(crate) fn shap_channels(&self) -> Vec<ShapChannelScale> {
        self.core.shap_channels()
    }

    pub(crate) fn allow_nan_features(&self) -> bool {
        self.core.config.allow_nan_features
    }

    pub(crate) fn categorical_mask(&self) -> &[bool] {
        &self.core.categorical_mask
    }
}

impl ProbPredictor for HistGbdtClassifier {
    fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict_proba(self, x)
    }
}

impl Predictable<MatRef<'_, f64>> for HistGbdtClassifier {
    type Output = Mat<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        Self::predict_proba_matrix(self, *input)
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
    fn native_layouts_borrow_and_predict_identically() {
        let n = 80;
        let x = Mat::from_fn(n, 2, |i, j| ((i * (j + 1)) % 17) as f64);
        let y: Vec<_> = (0..n).map(|i| x[(i, 0)] - x[(i, 1)]).collect();
        let row = so_linalg::mat_to_row_major(x.as_ref());
        let row_view = so_linalg::mat_ref_row_major(&row, n, 2);
        assert!(row_view.is_ok());
        let Ok(row_view) = row_view else {
            return;
        };
        let padded = Mat::from_fn(n + 3, 2, |i, j| if i < n { x[(i, j)] } else { f64::NAN });
        let padded_view = padded.as_ref().subrows(0, n).map_err(so_linalg::map_error);
        assert!(padded_view.is_ok());
        let Ok(padded_view) = padded_view else {
            return;
        };
        let mut scratch = Vec::new();
        let rb_row = feature_block("test", row_view, None, &mut scratch);
        assert!(
            matches!(rb_row, Ok(RowBlockView::RowMajorF64(view)) if view.data().as_ptr() == row.as_ptr())
        );
        let rb_pad = feature_block("test", padded_view, None, &mut scratch);
        assert!(
            matches!(rb_pad, Ok(RowBlockView::ColMajorF64(view)) if view.col_stride() == n + 3)
        );
        assert_eq!(scratch.capacity(), 0);
        let cfg = GbdtConfig {
            n_estimators: 5,
            min_child_samples: 3,
            ..Default::default()
        };
        let model = HistGbdtRegressor::fit(padded_view, &y, None, &cfg);
        assert!(model.is_ok());
        let Ok(model) = model else {
            return;
        };
        let expected = model.predict(x.as_ref());
        assert!(expected.is_ok());
        let Ok(expected) = expected else {
            return;
        };
        assert!(expected.windows(2).any(|v| v[0] != v[1]));
        assert_eq!(model.predict(row_view).ok(), Some(expected.clone()));
        assert_eq!(model.predict(padded_view).ok(), Some(expected.clone()));
        let row_model = HistGbdtRegressor::fit(row_view, &y, None, &cfg);
        assert!(row_model.is_ok());
        let Ok(row_model) = row_model else {
            return;
        };
        assert_eq!(row_model.predict(row_view).ok(), Some(expected));
    }

    #[test]
    fn quantile_leaf_renewal_uses_residual_units() {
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
        let model = HistGbdtRegressor::fit(x.as_ref(), &y, None, &cfg);
        assert!(model.is_ok());
        let Ok(model) = model else {
            return;
        };
        assert_eq!(model.predict(x.as_ref()).ok(), Some(y));
    }
}
