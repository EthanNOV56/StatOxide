//! Downstream Survival Histogram GBDT (`SurvivalCox` & `SurvivalAft`) built cleanly atop
//! `arborsum_gbdt::{Objective, Metric}` with zero-allocation scratch workspaces, overflow-free
//! Efron/Breslow Cox partial likelihood, interval-censored Normal/Logistic/Extreme AFT,
//! and $O(N \log N)$ Fenwick-tree Harrell concordance index evaluation.

use arborsum_core::config::{MAX_LEAF_WISE_DEPTH, MAX_LEAF_WISE_LEAVES};
use arborsum_core::{
    ArborError, BinMapper, BinningConfig, BoostingConfig, DeterminismConfig, FeatureKind,
    FloatSlice, GLM_HESS_FLOOR, GradHess, GradHessF64, GradHessPrecision, ParallelismConfig,
    PostTransform, QuantizedDataset, RegularizationConfig, Result as ArborResult, ThreadPool,
    TreeEnsemble, TreeGrowthConfig, TreeGrowthPolicy,
};
use arborsum_gbdt::{
    EvalScratch, EvalSet, EvalTargets, FitOptions, GbdtBooster, Metric, Objective,
    ObjectiveScratch, TrainingTargets,
};
use serde::{Deserialize, Serialize};
use so_core::{
    ConfigBuilder, Predictable, SoError, SoResult, SoRng, validate_finite_slice,
    validate_non_negative, validate_positive,
};
use so_linalg::{MatRef, pow2_exponent, scale_by_pow2_exp};
use so_special::{
    NeumaierSum, erfcx, expit, log_ndtr, log_norm_sf, norm_cdf, norm_pdf, norm_sf, softplus,
};

use crate::arbor::{
    ConditionedWeights, GbdtStorage, ShapChannelScale, arbor_err, arbor_threads,
    condition_weights_pow2, feature_block, predict_ensemble_raw, scale_nonneg_pow2,
};
use crate::utils::{
    build_categorical_mask, infer_feature_kinds, normalize_importances,
    validate_predict_x_with_policy, validate_xyw_with_nan_policy,
};

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

const fn default_cat_smooth() -> f64 {
    10.0
}

const fn default_cat_l2() -> f64 {
    10.0
}

#[inline]
fn canonicalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

/// Tie-handling approximation for Cox partial likelihood in [`HistGbdtSurvival`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurvivalTieMethod {
    /// Efron (1977) partial-likelihood tie approximation (default; more accurate under ties).
    #[default]
    Efron,
    /// Breslow (1974) partial-likelihood tie approximation.
    Breslow,
}

/// Parametric error distribution for Accelerated Failure Time (AFT) survival GBDT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurvivalAftDist {
    /// Log-normal AFT ($\ln T = \mu(x) + \sigma \varepsilon$, $\varepsilon \sim \mathcal{N}(0, 1)$).
    #[default]
    Normal,
    /// Log-logistic AFT ($\varepsilon \sim \text{Logistic}(0, 1)$).
    Logistic,
    /// Weibull / Min-Gumbel AFT ($S(z) = \exp(-e^z)$).
    Extreme,
}

/// Survival objective family for [`HistGbdtSurvival`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SurvivalGbdtLoss {
    /// Cox proportional hazards negative partial log-likelihood.
    Cox {
        /// Tie-handling method (`Efron` or `Breslow`).
        tie_method: SurvivalTieMethod,
    },
    /// Interval-censored Accelerated Failure Time negative log-likelihood.
    Aft {
        /// Parametric log-time error distribution (`Normal`, `Logistic`, or `Extreme`).
        dist: SurvivalAftDist,
        /// Fixed positive scale parameter $\sigma > 0$ (default `1.0`).
        scale: f64,
    },
}

impl Default for SurvivalGbdtLoss {
    fn default() -> Self {
        Self::Cox {
            tie_method: SurvivalTieMethod::Efron,
        }
    }
}

impl SurvivalGbdtLoss {
    fn validate(self) -> SoResult<()> {
        match self {
            Self::Cox { .. } => Ok(()),
            Self::Aft { scale, .. } => validate_positive("SurvivalGbdtLoss::Aft::scale", scale),
        }
    }
}

/// Hyperparameter configuration for [`HistGbdtSurvival`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurvivalGbdtConfig {
    /// Survival objective (`Cox` or `Aft`; default `Cox { tie_method: Efron }`).
    pub loss: SurvivalGbdtLoss,
    /// Number of boosting iterations / trees (default `100`).
    pub n_estimators: usize,
    /// Shrinkage learning rate $\eta > 0$ (default `0.1`).
    pub learning_rate: f64,
    /// Maximum tree depth (default `6`).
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
    /// Optional per-feature monotone split constraints (`-1`, `0`, `+1`).
    pub monotone_constraints: Option<Vec<i8>>,
    /// Optional patience rounds on an internal holdout split for early stopping (`None` disables).
    pub early_stopping_rounds: Option<usize>,
    /// Holdout validation fraction in `(0, 0.5)` used when `early_stopping_rounds` is `Some` (default `0.1`).
    pub validation_fraction: f64,
    /// Deterministic master RNG seed (default `42`).
    pub seed: u64,
    /// Optional 0-based column indices treated as native categorical features.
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
    /// Optional whole-path feature interaction constraint groups.
    #[serde(default)]
    pub interaction_constraints: Option<Vec<Vec<usize>>>,
}

impl Default for SurvivalGbdtConfig {
    fn default() -> Self {
        Self {
            loss: SurvivalGbdtLoss::default(),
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

impl SurvivalGbdtConfig {
    /// Start a fluent [`SurvivalGbdtConfigBuilder`] initialized to [`SurvivalGbdtConfig::default`].
    #[must_use]
    pub fn builder() -> SurvivalGbdtConfigBuilder {
        SurvivalGbdtConfigBuilder::default()
    }

    /// Set the survival objective (`Cox` or `Aft`).
    #[must_use]
    pub fn with_loss(mut self, loss: SurvivalGbdtLoss) -> Self {
        self.loss = loss;
        self
    }

    /// Set the number of boosting iterations.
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

    /// Set the maximum terminal leaves per tree.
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

    /// Set the maximum histogram bins per feature.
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

    /// Set per-feature monotone split constraints.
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

    fn validate_standalone(&self) -> SoResult<()> {
        self.loss.validate()?;
        if self.n_estimators == 0 || u32::try_from(self.n_estimators).is_err() {
            return Err(SoError::InvalidInput(format!(
                "SurvivalGbdtConfig::n_estimators must lie in 1..={}, got {}",
                u32::MAX,
                self.n_estimators
            )));
        }
        validate_positive("SurvivalGbdtConfig::learning_rate", self.learning_rate)?;
        if self.max_leaves < 2 || self.max_leaves > MAX_LEAF_WISE_LEAVES as usize {
            return Err(SoError::InvalidInput(format!(
                "SurvivalGbdtConfig::max_leaves must lie in 2..={MAX_LEAF_WISE_LEAVES}, got {}",
                self.max_leaves
            )));
        }
        if self.min_child_samples == 0 {
            return Err(SoError::InvalidInput(
                "SurvivalGbdtConfig::min_child_samples must be >= 1".to_owned(),
            ));
        }
        validate_non_negative(
            "SurvivalGbdtConfig::min_child_weight",
            self.min_child_weight,
        )?;
        validate_non_negative("SurvivalGbdtConfig::reg_lambda", self.reg_lambda)?;
        validate_non_negative("SurvivalGbdtConfig::reg_alpha", self.reg_alpha)?;
        validate_non_negative("SurvivalGbdtConfig::min_split_gain", self.min_split_gain)?;
        validate_non_negative("SurvivalGbdtConfig::cat_smooth", self.cat_smooth)?;
        validate_non_negative("SurvivalGbdtConfig::cat_l2", self.cat_l2)?;
        if self.max_bins < 2 || self.max_bins > 255 {
            return Err(SoError::InvalidInput(format!(
                "SurvivalGbdtConfig::max_bins must lie in 2..=255, got {}",
                self.max_bins
            )));
        }
        if !self.colsample_bytree.is_finite()
            || self.colsample_bytree <= 0.0
            || self.colsample_bytree > 1.0
        {
            return Err(SoError::InvalidInput(format!(
                "SurvivalGbdtConfig::colsample_bytree must lie in (0, 1], got {}",
                self.colsample_bytree
            )));
        }
        if !self.subsample.is_finite() || self.subsample <= 0.0 || self.subsample > 1.0 {
            return Err(SoError::InvalidInput(format!(
                "SurvivalGbdtConfig::subsample must lie in (0, 1], got {}",
                self.subsample
            )));
        }
        if let Some(ref mc) = self.monotone_constraints {
            for (j, &c) in mc.iter().enumerate() {
                if !(-1..=1).contains(&c) {
                    return Err(SoError::InvalidInput(format!(
                        "SurvivalGbdtConfig::monotone_constraints[{j}] must be -1, 0, or +1, got {c}"
                    )));
                }
            }
        }
        if let Some(ref groups) = self.interaction_constraints {
            if groups.is_empty() {
                return Err(SoError::InvalidInput(
                    "SurvivalGbdtConfig::interaction_constraints must contain at least one group"
                        .to_owned(),
                ));
            }
            for (g_idx, group) in groups.iter().enumerate() {
                if group.is_empty() {
                    return Err(SoError::InvalidInput(format!(
                        "SurvivalGbdtConfig::interaction_constraints[{g_idx}] must be non-empty"
                    )));
                }
            }
        }
        if let Some(es) = self.early_stopping_rounds {
            if es == 0 {
                return Err(SoError::InvalidInput(
                    "SurvivalGbdtConfig::early_stopping_rounds must be >= 1 when enabled"
                        .to_owned(),
                ));
            }
            if !self.validation_fraction.is_finite()
                || self.validation_fraction <= 0.0
                || self.validation_fraction >= 0.5
            {
                return Err(SoError::InvalidInput(format!(
                    "SurvivalGbdtConfig::validation_fraction must lie strictly in (0, 0.5), got {}",
                    self.validation_fraction
                )));
            }
        }
        Ok(())
    }

    fn validate(&self, n_features: usize) -> SoResult<Vec<bool>> {
        self.validate_standalone()?;
        if let Some(ref mc) = self.monotone_constraints
            && mc.len() != n_features
        {
            return Err(SoError::DimensionMismatch {
                context: "SurvivalGbdtConfig::monotone_constraints".to_owned(),
                expected: n_features,
                actual: mc.len(),
            });
        }
        if let Some(ref groups) = self.interaction_constraints {
            for (g_idx, group) in groups.iter().enumerate() {
                for &feat in group {
                    if feat >= n_features {
                        return Err(SoError::InvalidInput(format!(
                            "SurvivalGbdtConfig::interaction_constraints[{g_idx}] contains feature {feat} >= n_features ({n_features})"
                        )));
                    }
                }
            }
        }
        build_categorical_mask(
            "SurvivalGbdtConfig",
            n_features,
            self.categorical_features.as_deref(),
            self.monotone_constraints.as_deref(),
        )
    }
}

/// Fluent validated builder for [`SurvivalGbdtConfig`] implementing [`so_core::ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SurvivalGbdtConfigBuilder {
    config: SurvivalGbdtConfig,
}

impl SurvivalGbdtConfigBuilder {
    /// Set the survival objective (`Cox` or `Aft`).
    #[must_use]
    pub fn with_loss(mut self, loss: SurvivalGbdtLoss) -> Self {
        self.config.loss = loss;
        self
    }

    /// Set the number of boosting iterations.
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

    /// Set the maximum terminal leaves per tree.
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

    /// Set the maximum histogram bins per feature.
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

impl ConfigBuilder for SurvivalGbdtConfigBuilder {
    type Config = SurvivalGbdtConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate_standalone()?;
        Ok(self.config)
    }
}

// ============================================================================
// 1. SurvivalCoxObjective (Overflow-Free Reverse-Max + Forward-Prefix Efron/Breslow)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub(crate) struct SurvivalCoxObjective {
    pub(crate) tie_method: SurvivalTieMethod,
}

impl SurvivalCoxObjective {
    fn validate_packed_targets(
        context: &'static str,
        targets: FloatSlice<'_>,
        weights: Option<FloatSlice<'_>>,
        groups: Option<&[u32]>,
        n_rows: usize,
    ) -> ArborResult<()> {
        if groups.is_some() {
            return Err(ArborError::InvalidConfig {
                field: "groups",
                reason: "ranking groups are not supported by survival_cox".to_owned(),
            });
        }
        if n_rows == 0 {
            return Err(ArborError::InvalidData {
                context,
                reason: "survival targets must be non-empty".to_owned(),
            });
        }
        let expected_len = n_rows
            .checked_mul(2)
            .ok_or_else(|| ArborError::InvalidData {
                context,
                reason: "2 * n_rows overflows usize".to_owned(),
            })?;
        if targets.len() != expected_len {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: expected_len,
                actual: targets.len(),
            });
        }
        if let Some(ws) = weights
            && ws.len() != n_rows
        {
            return Err(ArborError::ShapeMismatch {
                context: "weights",
                expected: n_rows,
                actual: ws.len(),
            });
        }
        let mut total_w = 0.0_f64;
        let mut event_w = 0.0_f64;
        for i in 0..n_rows {
            let t = targets.at_f64(2 * i);
            let ev = targets.at_f64(2 * i + 1);
            if !t.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "survival_cox times",
                    index: i,
                    value: t,
                });
            }
            if t < 0.0 {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!("survival time must be >= 0.0, got {t} at index {i}"),
                });
            }
            if ev != 0.0 && ev != 1.0 {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!("event indicator must be 0.0 or 1.0, got {ev} at index {i}"),
                });
            }
            let w = match weights {
                Some(ws) => {
                    let wi = ws.at_f64(i);
                    if !wi.is_finite() || wi < 0.0 {
                        return Err(ArborError::InvalidFloat {
                            context: "weights",
                            index: i,
                            value: wi,
                        });
                    }
                    wi
                }
                None => 1.0,
            };
            if w > 0.0 {
                total_w += w;
                if ev == 1.0 {
                    event_w += w;
                }
            }
        }
        if total_w <= 0.0 {
            return Err(ArborError::InvalidData {
                context,
                reason: "total observation weight must be strictly positive".to_owned(),
            });
        }
        if event_w <= 0.0 {
            return Err(ArborError::InvalidData {
                context,
                reason: "SurvivalCox requires at least one uncensored event with positive weight"
                    .to_owned(),
            });
        }
        Ok(())
    }

    /// Execute the exact zero-alloc overflow-free 2-pass Cox partial likelihood calculation,
    /// returning `(nll_mean, w_eq_exp, n_blocks)` with block metadata written into `scratch`:
    /// - `u32_buf[0..n]` = sorted row indices `order`,
    /// - `u32_buf[n..n + 2*B]` = `(blk_start, blk_end)` pairs,
    /// - `f64_buf[0..5*B]` = `[M_b, alpha_b, beta_b, alpha_ev_b, beta_ev_b]`.
    fn run_pass1(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        scratch: &mut ObjectiveScratch,
    ) -> ArborResult<(f64, i32, usize)> {
        const CTX: &str = "SurvivalCoxObjective";
        let n = scores.len();
        if n == 0 || data.targets.len() != 2 * n {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: 2 * n,
                actual: data.targets.len(),
            });
        }
        for (i, &eta) in scores.iter().enumerate() {
            if !eta.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "scores",
                    index: i,
                    value: eta,
                });
            }
        }

        // Internal dyadic weight equilibration so A_l^2 never overflows even at w = 1e200.
        let mut w_max = 0.0_f64;
        if let Some(ws) = data.weights {
            for i in 0..n {
                let wi = ws.at_f64(i);
                if wi > w_max {
                    w_max = wi;
                }
            }
        } else {
            w_max = 1.0;
        }
        if !w_max.is_finite() || w_max <= 0.0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "SurvivalCox requires positive observation weights".to_owned(),
            });
        }
        let w_eq_exp = if (1e-70..=1e70).contains(&w_max) {
            0
        } else {
            -pow2_exponent(w_max)
        };
        let weight_eq = |i: usize| -> f64 {
            match data.weights {
                Some(ws) => {
                    let wi = ws.at_f64(i);
                    if wi <= 0.0 {
                        0.0
                    } else if w_eq_exp == 0 {
                        wi
                    } else {
                        scale_by_pow2_exp(wi, w_eq_exp)
                    }
                }
                None => 1.0,
            }
        };

        let u32_buf = scratch.ensure_u32_len(3 * n);
        let (order, block_bounds) = u32_buf.split_at_mut(n);
        for (idx, slot) in order.iter_mut().enumerate() {
            *slot = idx as u32;
        }
        order.sort_unstable_by(|&a, &b| {
            let ta = canonicalize_zero(data.targets.at_f64(2 * (a as usize)));
            let tb = canonicalize_zero(data.targets.at_f64(2 * (b as usize)));
            ta.total_cmp(&tb).then_with(|| a.cmp(&b))
        });

        let mut n_blocks = 0usize;
        let mut start = 0usize;
        while start < n {
            let t0 = canonicalize_zero(data.targets.at_f64(2 * (order[start] as usize)));
            let mut end = start + 1;
            while end < n {
                let te = canonicalize_zero(data.targets.at_f64(2 * (order[end] as usize)));
                if te != t0 {
                    break;
                }
                end += 1;
            }
            block_bounds[2 * n_blocks] = start as u32;
            block_bounds[2 * n_blocks + 1] = end as u32;
            n_blocks += 1;
            start = end;
        }

        let _ = scratch.ensure_f64_len(5 * n_blocks);
        // Disjoint field borrows on `scratch` after both buffers are sized.
        let (order_ref, bounds_ref) = scratch.u32_buf[..3 * n].split_at(n);
        let block_meta = &mut scratch.f64_buf[..5 * n_blocks];

        let mut m_run = f64::NEG_INFINITY;
        let mut s_after = 0.0_f64;
        let mut nll_sum = NeumaierSum::new();
        let mut sum_w_eq = NeumaierSum::new();

        for b in (0..n_blocks).rev() {
            let b_start = bounds_ref[2 * b] as usize;
            let b_end = bounds_ref[2 * b + 1] as usize;

            let mut m_blk = f64::NEG_INFINITY;
            let mut has_pos = false;
            for &row_u32 in &order_ref[b_start..b_end] {
                let i = row_u32 as usize;
                let wi = weight_eq(i);
                if wi > 0.0 {
                    has_pos = true;
                    let eta = scores[i];
                    if eta > m_blk {
                        m_blk = eta;
                    }
                    sum_w_eq.add(wi);
                }
            }
            if !has_pos {
                let base = 5 * b;
                block_meta[base] = m_run;
                block_meta[base + 1] = 0.0;
                block_meta[base + 2] = 0.0;
                block_meta[base + 3] = 0.0;
                block_meta[base + 4] = 0.0;
                continue;
            }

            let m_new = m_run.max(m_blk);
            if m_new > m_run {
                if m_run.is_finite() {
                    s_after *= (m_run - m_new).exp();
                }
                m_run = m_new;
            }

            let mut m_b = 0usize;
            let mut w_d = 0.0_f64;
            let mut e_d = 0.0_f64;
            let mut d_0 = 0.0_f64;
            for &row_u32 in &order_ref[b_start..b_end] {
                let i = row_u32 as usize;
                let wi = weight_eq(i);
                if wi <= 0.0 {
                    continue;
                }
                let delta = data.targets.at_f64(2 * i + 1);
                let shifted = scores[i] - m_run;
                let u_i = wi * shifted.exp();
                if delta == 1.0 {
                    m_b += 1;
                    w_d += wi;
                    e_d += wi * shifted;
                    d_0 += u_i;
                } else {
                    s_after += u_i;
                }
            }

            let base = 5 * b;
            block_meta[base] = m_run;
            if m_b == 0 {
                block_meta[base + 1] = 0.0;
                block_meta[base + 2] = 0.0;
                block_meta[base + 3] = 0.0;
                block_meta[base + 4] = 0.0;
                continue;
            }

            let (alpha_b, beta_b, alpha_ev_b, beta_ev_b) = match self.tie_method {
                SurvivalTieMethod::Efron => {
                    let m_f = m_b as f64;
                    let w_bar = w_d / m_f;
                    let mut sum_ln = 0.0_f64;
                    let mut a_acc = 0.0_f64;
                    let mut b_acc = 0.0_f64;
                    let mut ae_acc = 0.0_f64;
                    let mut be_acc = 0.0_f64;
                    for ell in 0..m_b {
                        let gamma = ((m_b - ell) as f64) / m_f;
                        let a_ell = s_after + gamma * d_0;
                        let inv_a = 1.0 / a_ell;
                        let inv_a2 = inv_a * inv_a;
                        sum_ln += a_ell.ln();
                        a_acc += inv_a;
                        b_acc += inv_a2;
                        ae_acc += gamma * inv_a;
                        be_acc += (gamma * gamma) * inv_a2;
                    }
                    nll_sum.add(-e_d + w_bar * sum_ln);
                    (w_bar * a_acc, w_bar * b_acc, w_bar * ae_acc, w_bar * be_acc)
                }
                SurvivalTieMethod::Breslow => {
                    let a_0 = s_after + d_0;
                    let inv_a = 1.0 / a_0;
                    let inv_a2 = inv_a * inv_a;
                    nll_sum.add(-e_d + w_d * a_0.ln());
                    let a_b = w_d * inv_a;
                    let b_b = w_d * inv_a2;
                    (a_b, b_b, a_b, b_b)
                }
            };

            block_meta[base + 1] = alpha_b;
            block_meta[base + 2] = beta_b;
            block_meta[base + 3] = alpha_ev_b;
            block_meta[base + 4] = beta_ev_b;
            s_after += d_0;
        }

        let total_w_eq = sum_w_eq.sum();
        if !total_w_eq.is_finite() || total_w_eq <= 0.0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "total positive weight sum is non-positive".to_owned(),
            });
        }
        let nll_mean = nll_sum.sum() / total_w_eq;
        if !nll_mean.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed SurvivalCox loss is non-finite: {nll_mean}"),
            });
        }
        Ok((nll_mean, w_eq_exp, n_blocks))
    }

    fn emit_pass2<F>(
        scores: &[f64],
        data: &TrainingTargets<'_>,
        scratch: &ObjectiveScratch,
        w_eq_exp: i32,
        n_blocks: usize,
        mut emit: F,
    ) where
        F: FnMut(usize, f64, f64),
    {
        let n = scores.len();
        let (order_ref, bounds_ref) = scratch.u32_buf[..3 * n].split_at(n);
        let block_meta = &scratch.f64_buf[..5 * n_blocks];

        let mut h1 = 0.0_f64;
        let mut h2 = 0.0_f64;
        let mut m_prev: Option<f64> = None;

        for b in 0..n_blocks {
            let b_start = bounds_ref[2 * b] as usize;
            let b_end = bounds_ref[2 * b + 1] as usize;
            let base = 5 * b;
            let m_b = block_meta[base];
            let alpha_b = block_meta[base + 1];
            let beta_b = block_meta[base + 2];
            let alpha_ev_b = block_meta[base + 3];
            let beta_ev_b = block_meta[base + 4];

            if !m_b.is_finite() {
                for &row_u32 in &order_ref[b_start..b_end] {
                    emit(row_u32 as usize, 0.0, 0.0);
                }
                continue;
            }

            if let Some(mp) = m_prev {
                let rho = (m_b - mp).exp();
                h1 *= rho;
                h2 *= rho * rho;
            }
            m_prev = Some(m_b);

            for &row_u32 in &order_ref[b_start..b_end] {
                let i = row_u32 as usize;
                let w_orig = match data.weights {
                    Some(ws) => ws.at_f64(i),
                    None => 1.0,
                };
                if w_orig <= 0.0 {
                    emit(i, 0.0, 0.0);
                    continue;
                }
                let w_eq = if w_eq_exp == 0 {
                    w_orig
                } else {
                    scale_by_pow2_exp(w_orig, w_eq_exp)
                };
                let delta = data.targets.at_f64(2 * i + 1);
                let u_tilde = (scores[i] - m_b).exp();
                let (h1_eff, h2_eff, g_tilde) = if delta == 1.0 {
                    let h1e = h1 + alpha_ev_b;
                    let h2e = h2 + beta_ev_b;
                    (h1e, h2e, -1.0 + u_tilde * h1e)
                } else {
                    let h1e = h1 + alpha_b;
                    let h2e = h2 + beta_b;
                    (h1e, h2e, u_tilde * h1e)
                };
                let h_tilde =
                    (u_tilde * h1_eff - w_eq * (u_tilde * u_tilde) * h2_eff).max(GLM_HESS_FLOOR);
                emit(i, w_orig * g_tilde, w_orig * h_tilde);
            }

            h1 += alpha_b;
            h2 += beta_b;
        }
    }
}

impl Objective for SurvivalCoxObjective {
    fn name(&self) -> &'static str {
        "survival_cox"
    }

    fn default_metric_name(&self) -> &'static str {
        "cox_partial_nll"
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn target_cols(&self) -> usize {
        2
    }

    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    fn validate_config(&self, config: &BoostingConfig) -> ArborResult<()> {
        if config.goss.is_some() {
            return Err(ArborError::InvalidConfig {
                field: "goss",
                reason: "GOSS is invalid for coupled risk-set SurvivalCox partial likelihood"
                    .to_owned(),
            });
        }
        Ok(())
    }

    fn prepare_scratch(&self, n_rows: usize, scratch: &mut ObjectiveScratch) {
        let _ = scratch.ensure_u32_len(3 * n_rows);
        let _ = scratch.ensure_f64_len(5 * n_rows);
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> ArborResult<()> {
        Self::validate_packed_targets(
            "SurvivalCoxObjective::validate_targets",
            data.targets,
            data.weights,
            data.groups,
            n_rows,
        )
    }

    fn init_scores(
        &self,
        _data: &TrainingTargets<'_>,
        _determinism: &DeterminismConfig,
        _pool: &ThreadPool,
    ) -> ArborResult<Vec<f64>> {
        Ok(vec![0.0])
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        pool: &ThreadPool,
    ) -> ArborResult<()> {
        if output_idx != 0 {
            return Err(ArborError::InvalidConfig {
                field: "output_idx",
                reason: format!("SurvivalCox is scalar (output_idx=0), got {output_idx}"),
            });
        }
        let mut scratch = ObjectiveScratch::new();
        self.prepare_scratch(scores.len(), &mut scratch);
        self.compute_all_gradients_with_scratch(scores, data, out_gh, &mut scratch, pool)
    }

    fn compute_all_gradients_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHess],
        scratch: &mut ObjectiveScratch,
        _pool: &ThreadPool,
    ) -> ArborResult<()> {
        if out_gh.len() != scores.len() {
            return Err(ArborError::ShapeMismatch {
                context: "SurvivalCoxObjective::compute_all_gradients_with_scratch",
                expected: scores.len(),
                actual: out_gh.len(),
            });
        }
        let (_, w_eq_exp, n_blocks) = self.run_pass1(scores, data, scratch)?;
        Self::emit_pass2(scores, data, scratch, w_eq_exp, n_blocks, |i, g, h| {
            out_gh[i] = GradHess::new(g as f32, h as f32);
        });
        Ok(())
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        pool: &ThreadPool,
    ) -> ArborResult<()> {
        if output_idx != 0 {
            return Err(ArborError::InvalidConfig {
                field: "output_idx",
                reason: format!("SurvivalCox is scalar (output_idx=0), got {output_idx}"),
            });
        }
        let mut scratch = ObjectiveScratch::new();
        self.prepare_scratch(scores.len(), &mut scratch);
        self.compute_all_gradients_f64_with_scratch(scores, data, out_gh, &mut scratch, pool)
    }

    fn compute_all_gradients_f64_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHessF64],
        scratch: &mut ObjectiveScratch,
        _pool: &ThreadPool,
    ) -> ArborResult<()> {
        if out_gh.len() != scores.len() {
            return Err(ArborError::ShapeMismatch {
                context: "SurvivalCoxObjective::compute_all_gradients_f64_with_scratch",
                expected: scores.len(),
                actual: out_gh.len(),
            });
        }
        let (_, w_eq_exp, n_blocks) = self.run_pass1(scores, data, scratch)?;
        Self::emit_pass2(scores, data, scratch, w_eq_exp, n_blocks, |i, g, h| {
            out_gh[i] = GradHessF64::new(g, h);
        });
        Ok(())
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> ArborResult<f64> {
        let mut scratch = ObjectiveScratch::new();
        self.prepare_scratch(scores.len(), &mut scratch);
        self.eval_loss_with_scratch(scores, data, determinism, &mut scratch, pool)
    }

    fn eval_loss_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        _determinism: &DeterminismConfig,
        scratch: &mut ObjectiveScratch,
        _pool: &ThreadPool,
    ) -> ArborResult<f64> {
        let (nll_mean, _, _) = self.run_pass1(scores, data, scratch)?;
        Ok(nll_mean)
    }
}

// ============================================================================
// 2. HarrellCIndexMetric (O(N log N) Zero-Alloc Fenwick Tree in EvalScratch)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub(crate) struct HarrellCIndexMetric {
    /// When `true` (Cox), higher raw score means higher risk so survival rank score is `-score`.
    /// When `false` (AFT), higher raw score means longer survival so survival rank score is `+score`.
    pub(crate) higher_score_is_risk: bool,
}

#[inline]
fn fenwick_add(bit: &mut [f64], mut idx: usize, delta: f64) {
    let n = bit.len();
    while idx < n {
        bit[idx] += delta;
        idx += idx.isolate_lowest_one();
    }
}

#[inline]
fn fenwick_sum(bit: &[f64], mut idx: usize) -> f64 {
    let mut acc = 0.0_f64;
    while idx > 0 {
        acc += bit[idx];
        idx -= idx.isolate_lowest_one();
    }
    acc
}

impl HarrellCIndexMetric {
    fn eval_impl(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        scratch: &mut EvalScratch,
    ) -> ArborResult<f64> {
        const CTX: &str = "HarrellCIndexMetric";
        let n = raw_scores.len();
        if n == 0 || eval.targets.len() != 2 * n {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: 2 * n,
                actual: eval.targets.len(),
            });
        }
        for (i, &s) in raw_scores.iter().enumerate() {
            if !s.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "raw_scores",
                    index: i,
                    value: s,
                });
            }
        }

        let mut w_max = 0.0_f64;
        let mut n_act = 0usize;
        if let Some(ws) = eval.weights {
            for i in 0..n {
                let wi = ws.at_f64(i);
                if wi > 0.0 {
                    n_act += 1;
                    if wi > w_max {
                        w_max = wi;
                    }
                }
            }
        } else {
            n_act = n;
            w_max = 1.0;
        }
        if n_act == 0 || !w_max.is_finite() || w_max <= 0.0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "Harrell C-index requires positive observation weights".to_owned(),
            });
        }
        let w_eq_exp = if (1e-70..=1e70).contains(&w_max) {
            0
        } else {
            -pow2_exponent(w_max)
        };
        let weight_eq = |i: usize| -> f64 {
            match eval.weights {
                Some(ws) => {
                    let wi = ws.at_f64(i);
                    if wi <= 0.0 {
                        0.0
                    } else if w_eq_exp == 0 {
                        wi
                    } else {
                        scale_by_pow2_exp(wi, w_eq_exp)
                    }
                }
                None => 1.0,
            }
        };

        // Ensure scratch capacities without allocating on steady-state calls.
        let _ = scratch.ensure_order_len(2 * n);
        let _ = scratch.ensure_pair_len(n);
        let _ = scratch.ensure_f64_len(2 * (n + 1));

        // 1. Compress survival-ordering scores into 1-based ranks `1..=u_ranks`.
        let pairs = &mut scratch.pair_buf[..n_act];
        let mut pos = 0usize;
        for (i, &raw_s) in raw_scores.iter().enumerate() {
            if weight_eq(i) > 0.0 {
                let s = if self.higher_score_is_risk {
                    -raw_s
                } else {
                    raw_s
                };
                pairs[pos] = (canonicalize_zero(s), f64::from_bits(i as u64));
                pos += 1;
            }
        }
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        let (active_order, ranks) = scratch.order_buf[..2 * n].split_at_mut(n);
        let mut u_ranks = 0usize;
        let mut prev_s = f64::NAN;
        for (k, &(s_val, idx_bits)) in pairs.iter().enumerate() {
            let orig_i = idx_bits.to_bits() as usize;
            if k == 0 || s_val != prev_s {
                u_ranks += 1;
                prev_s = s_val;
            }
            ranks[orig_i] = u_ranks as u32;
            active_order[k] = orig_i as u32;
        }

        // 2. Sort active rows by (time DESC, event ASC [censored before events], orig_idx ASC).
        let active = &mut active_order[..n_act];
        active.sort_unstable_by(|&a, &b| {
            let ta = canonicalize_zero(eval.targets.at_f64(2 * (a as usize)));
            let tb = canonicalize_zero(eval.targets.at_f64(2 * (b as usize)));
            let ea = eval.targets.at_f64(2 * (a as usize) + 1);
            let eb = eval.targets.at_f64(2 * (b as usize) + 1);
            tb.total_cmp(&ta)
                .then_with(|| ea.total_cmp(&eb))
                .then_with(|| a.cmp(&b))
        });

        let (bit_slot, point_slot) = scratch.f64_buf[..2 * (n + 1)].split_at_mut(n + 1);
        let bit = &mut bit_slot[..u_ranks + 1];
        let point_w = &mut point_slot[..u_ranks + 1];
        bit.fill(0.0);
        point_w.fill(0.0);

        let mut total_w = 0.0_f64;
        let mut num = NeumaierSum::new();
        let mut den = NeumaierSum::new();

        let mut blk_start = 0usize;
        while blk_start < n_act {
            let t0 = canonicalize_zero(eval.targets.at_f64(2 * (active[blk_start] as usize)));
            let mut blk_end = blk_start + 1;
            while blk_end < n_act {
                let te = canonicalize_zero(eval.targets.at_f64(2 * (active[blk_end] as usize)));
                if te != t0 {
                    break;
                }
                blk_end += 1;
            }

            // (1) Insert censored rows at time t0 (they have T_j >= t0 and are censored, so they
            // are strictly comparable with events at time t0!).
            for &row_u32 in &active[blk_start..blk_end] {
                let j = row_u32 as usize;
                if eval.targets.at_f64(2 * j + 1) == 0.0 {
                    let r_j = ranks[j] as usize;
                    let w_j = weight_eq(j);
                    fenwick_add(bit, r_j, w_j);
                    point_w[r_j] += w_j;
                    total_w += w_j;
                }
            }

            // (2) Query each event row at time t0 against all strictly-longer-lived rows (plus
            // censored rows at time t0).
            for &row_u32 in &active[blk_start..blk_end] {
                let i = row_u32 as usize;
                if eval.targets.at_f64(2 * i + 1) == 1.0 {
                    let r_i = ranks[i] as usize;
                    let w_i = weight_eq(i);
                    let less = fenwick_sum(bit, r_i - 1);
                    let eq = point_w[r_i];
                    let greater = (total_w - less - eq).max(0.0);
                    num.add(w_i * (greater + 0.5 * eq));
                    den.add(w_i * total_w);
                }
            }

            // (3) Insert event rows at time t0 into Fenwick tree for earlier-time events.
            for &row_u32 in &active[blk_start..blk_end] {
                let i = row_u32 as usize;
                if eval.targets.at_f64(2 * i + 1) == 1.0 {
                    let r_i = ranks[i] as usize;
                    let w_i = weight_eq(i);
                    fenwick_add(bit, r_i, w_i);
                    point_w[r_i] += w_i;
                    total_w += w_i;
                }
            }

            blk_start = blk_end;
        }

        let denom = den.sum();
        if !denom.is_finite() || denom <= 0.0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "no comparable event pairs exist for Harrell C-index".to_owned(),
            });
        }
        Ok((num.sum() / denom).clamp(0.0, 1.0))
    }
}

impl Metric for HarrellCIndexMetric {
    fn name(&self) -> &'static str {
        "c_index"
    }

    fn higher_is_better(&self) -> bool {
        true
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn target_cols(&self) -> usize {
        2
    }

    fn prepare_eval_scratch(&self, n_rows: usize, scratch: &mut EvalScratch) {
        let _ = scratch.ensure_order_len(2 * n_rows);
        let _ = scratch.ensure_pair_len(n_rows);
        let _ = scratch.ensure_f64_len(2 * (n_rows + 1));
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> ArborResult<()> {
        SurvivalCoxObjective::validate_packed_targets(
            "HarrellCIndexMetric::validate_targets",
            eval.targets,
            eval.weights,
            eval.groups,
            n_rows,
        )
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        _pool: &ThreadPool,
    ) -> ArborResult<f64> {
        let mut scratch = EvalScratch::new();
        self.prepare_eval_scratch(raw_scores.len(), &mut scratch);
        self.eval_impl(raw_scores, eval, &mut scratch)
    }

    fn evaluate_with_eval_scratch(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        scratch: &mut EvalScratch,
        _pool: &ThreadPool,
    ) -> ArborResult<f64> {
        self.eval_impl(raw_scores, eval, scratch)
    }
}

// ============================================================================
// 3. SurvivalAftObjective & SurvivalAftNllMetric (Normal, Logistic, Extreme)
// ============================================================================

/// Right-tail Normal Mills ratio triple `(M(z), delta(z), C(z))` where
/// $M(z) = \phi(z) / \Phi(-z) = z + \delta(z)$ and $C(z) = M(z)\delta(z) \in (0, 1)$,
/// overflow- and cancellation-free up to $z = +10^{300}$.
#[inline]
fn mills_right_normal(z: f64) -> (f64, f64, f64) {
    if z <= 0.0 {
        let m = norm_pdf(z) / norm_sf(z);
        let delta = m - z;
        (m, delta, m * delta)
    } else if z <= 5.0 {
        let m = SQRT_2_OVER_PI / erfcx(z * INV_SQRT_2);
        let delta = m - z;
        (m, delta, m * delta)
    } else if z > 1e8 {
        let delta = 1.0 / z;
        let m = z + delta;
        (m, delta, 1.0)
    } else {
        let mut cf = z;
        for k in (2..=28).rev() {
            cf = z + (k as f64) / cf;
        }
        let delta = 1.0 / cf;
        let m = z + delta;
        (m, delta, m * delta)
    }
}

#[inline]
fn ln_expm1_pos(d: f64) -> f64 {
    if d > 37.0 {
        d + (-(-d).exp()).ln_1p()
    } else {
        d.exp_m1().ln()
    }
}

/// Cancellation- and overflow-free `(ell, eta, c_eta)` for `Extreme` left/interval factor
/// $1 - \exp(-w)$ parameterized by $\ln w$ (`ln_w`).
#[inline]
fn extreme_left_from_ln_w(ln_w: f64) -> (f64, f64, f64) {
    if ln_w <= -37.0 {
        let w = if ln_w < -745.0 { 0.0 } else { ln_w.exp() };
        (-ln_w + 0.5 * w, 1.0 - 0.5 * w, 0.5 * w)
    } else if ln_w >= 6.6 {
        (0.0, 0.0, 0.0)
    } else {
        let w = ln_w.exp();
        let ell = if w < std::f64::consts::LN_2 {
            -(-(-w).exp_m1()).ln()
        } else {
            -(-(-w).exp()).ln_1p()
        };
        let (eta, c_eta) = if w < 1e-3 {
            let w2 = w * w;
            let w4 = w2 * w2;
            let eta = 1.0 - 0.5 * w + w2 / 12.0 - w4 / 720.0;
            let c_eta = eta * (0.5 * w + w2 / 12.0 - w4 / 720.0);
            (eta, c_eta)
        } else if w <= 50.0 {
            let eta = w / w.exp_m1();
            let c_eta = eta * (eta + w - 1.0);
            (eta, c_eta)
        } else {
            let emw = (-w).exp();
            let eta = w * emw;
            let c_eta = w * (w - 1.0) * emw;
            (eta, c_eta)
        };
        (ell, eta, c_eta)
    }
}

/// Evaluate Normal interval-censored `(ell, g_tilde, h_tilde)` in the right tail `0 <= z_l < z_u`.
#[inline]
fn normal_interval_wide_right(z_l: f64, z_u: f64, dz: f64, inv_sigma: f64) -> (f64, f64, f64) {
    let delta_sq = 0.5 * dz * (z_l + z_u);
    let r = (-delta_sq).exp();
    let e_m1 = (-delta_sq).exp_m1();
    let (m_l, delta_l, _) = mills_right_normal(z_l);
    let (m_u, delta_u, _) = mills_right_normal(z_u);
    let m_diff = dz + (delta_u - delta_l);
    let d_r = ((-e_m1) / m_u + m_diff / (m_l * m_u)).max(f64::MIN_POSITIVE);
    let ell = HALF_LN_2PI + 0.5 * z_l * z_l - d_r.ln();
    let g_over_s = e_m1 / d_r;
    let g_tilde = inv_sigma * g_over_s;
    let term_num = -(delta_l / m_l) + r * ((delta_u + dz) / m_u);
    let h_over_s2 = g_over_s * (term_num / d_r) + (dz * r) / d_r;
    let h_tilde = (inv_sigma * inv_sigma) * h_over_s2;
    (ell, g_tilde, h_tilde)
}

/// Exact per-observation AFT `(nll, g_tilde, h_tilde)` for precomputed log-time bounds `(y_l, y_u)`.
#[inline]
pub(crate) fn aft_sample_loss_grad_hess(
    dist: SurvivalAftDist,
    sigma: f64,
    mu: f64,
    y_l: f64,
    y_u: f64,
) -> (f64, f64, f64) {
    let s = 1.0 / sigma;
    let s2 = s * s;
    let ln_sigma = sigma.ln();

    match dist {
        SurvivalAftDist::Normal => {
            if y_l == y_u {
                let z = (y_l - mu) * s;
                (ln_sigma + HALF_LN_2PI + 0.5 * z * z, -s * z, s2)
            } else if y_u.is_infinite() {
                let z_l = (y_l - mu) * s;
                let (m, _, c) = mills_right_normal(z_l);
                (-log_norm_sf(z_l), -s * m, s2 * c)
            } else if y_l.is_infinite() {
                let z_u = (y_u - mu) * s;
                let (m, _, c) = mills_right_normal(-z_u);
                (-log_ndtr(z_u), s * m, s2 * c)
            } else {
                let z_l = (y_l - mu) * s;
                let z_u = (y_u - mu) * s;
                let dz = (y_u - y_l) * s;
                let z_m = 0.5 * (z_l + z_u);
                if dz.max(z_m.abs() * dz) < 2e-4 {
                    let eps = 0.5 * dz;
                    let eps2 = eps * eps;
                    let ell =
                        -dz.ln() + HALF_LN_2PI + 0.5 * z_m * z_m - (eps2 / 6.0) * (z_m * z_m - 1.0);
                    let factor = 1.0 - eps2 / 3.0;
                    (ell, -s * z_m * factor, s2 * factor)
                } else if z_l >= 0.0 {
                    normal_interval_wide_right(z_l, z_u, dz, s)
                } else if z_u <= 0.0 {
                    let (ell, g_r, h_r) = normal_interval_wide_right(-z_u, -z_l, dz, s);
                    (ell, -g_r, h_r)
                } else {
                    let dp = (1.0 - norm_sf(z_u) - norm_cdf(z_l)).max(f64::MIN_POSITIVE);
                    let phi_u = norm_pdf(z_u);
                    let phi_l = norm_pdf(z_l);
                    let dphi = phi_u - phi_l;
                    let dphi_p = -z_u * phi_u + z_l * phi_l;
                    let ratio = dphi / dp;
                    let ell = -dp.ln();
                    let g_tilde = s * ratio;
                    let h_tilde = s2 * (ratio * ratio - dphi_p / dp);
                    (ell, g_tilde, h_tilde)
                }
            }
        }
        SurvivalAftDist::Logistic => {
            if y_l == y_u {
                let z = (y_l - mu) * s;
                let p = expit(z);
                let q = expit(-z);
                (
                    ln_sigma + softplus(z) + softplus(-z),
                    s * (q - p),
                    2.0 * p * q * s2,
                )
            } else if y_u.is_infinite() {
                let z_l = (y_l - mu) * s;
                let p = expit(z_l);
                let q = expit(-z_l);
                (softplus(z_l), -s * p, p * q * s2)
            } else if y_l.is_infinite() {
                let z_u = (y_u - mu) * s;
                let p = expit(z_u);
                let q = expit(-z_u);
                (softplus(-z_u), s * q, p * q * s2)
            } else {
                let z_l = (y_l - mu) * s;
                let z_u = (y_u - mu) * s;
                let dz = (y_u - y_l) * s;
                let p_l = expit(z_l);
                let q_l = expit(-z_l);
                let p_u = expit(z_u);
                let q_u = expit(-z_u);
                let ell = softplus(-z_l) + softplus(z_u) - ln_expm1_pos(dz);
                let g_tilde = s * (q_l - p_u);
                let h_tilde = (p_l * q_l + p_u * q_u) * s2;
                (ell, g_tilde, h_tilde)
            }
        }
        SurvivalAftDist::Extreme => {
            if y_l == y_u {
                let z_c = ((y_l - mu) * s).clamp(-500.0, 50.0);
                let ez = z_c.exp();
                (ln_sigma + ez - z_c, s * (1.0 - ez), ez * s2)
            } else if y_u.is_infinite() {
                let z_c = ((y_l - mu) * s).clamp(-500.0, 50.0);
                let ez = z_c.exp();
                (ez, -s * ez, ez * s2)
            } else if y_l.is_infinite() {
                let z_u = (y_u - mu) * s;
                let (ell, eta, c_eta) = extreme_left_from_ln_w(z_u);
                (ell, s * eta, c_eta * s2)
            } else {
                let z_l = (y_l - mu) * s;
                let dz = (y_u - y_l) * s;
                let z_lc = z_l.clamp(-500.0, 50.0);
                let ez_l = z_lc.exp();
                let ln_w = z_l + ln_expm1_pos(dz);
                let (ell_l, eta, c_eta) = extreme_left_from_ln_w(ln_w);
                (ez_l + ell_l, s * (eta - ez_l), (ez_l + c_eta) * s2)
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SurvivalAftObjective {
    pub(crate) dist: SurvivalAftDist,
    pub(crate) scale: f64,
}

impl SurvivalAftObjective {
    fn validate_packed_log_bounds(
        context: &'static str,
        targets: FloatSlice<'_>,
        weights: Option<FloatSlice<'_>>,
        groups: Option<&[u32]>,
        n_rows: usize,
    ) -> ArborResult<()> {
        if groups.is_some() {
            return Err(ArborError::InvalidConfig {
                field: "groups",
                reason: "ranking groups are not supported by survival_aft".to_owned(),
            });
        }
        if n_rows == 0 {
            return Err(ArborError::InvalidData {
                context,
                reason: "survival AFT targets must be non-empty".to_owned(),
            });
        }
        let expected_len = n_rows
            .checked_mul(2)
            .ok_or_else(|| ArborError::InvalidData {
                context,
                reason: "2 * n_rows overflows usize".to_owned(),
            })?;
        if targets.len() != expected_len {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: expected_len,
                actual: targets.len(),
            });
        }
        if let Some(ws) = weights
            && ws.len() != n_rows
        {
            return Err(ArborError::ShapeMismatch {
                context: "weights",
                expected: n_rows,
                actual: ws.len(),
            });
        }
        let mut sum_w = 0.0_f64;
        let mut has_finite_upper = false;
        for i in 0..n_rows {
            let y_l = targets.at_f64(2 * i);
            let y_u = targets.at_f64(2 * i + 1);
            if y_l.is_nan() || y_l == f64::INFINITY {
                return Err(ArborError::InvalidFloat {
                    context: "survival_aft log_lower",
                    index: i,
                    value: y_l,
                });
            }
            if y_u.is_nan() || y_u == f64::NEG_INFINITY {
                return Err(ArborError::InvalidFloat {
                    context: "survival_aft log_upper",
                    index: i,
                    value: y_u,
                });
            }
            if y_l > y_u {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!("lower > upper at index {i} ({y_l} > {y_u})"),
                });
            }
            if y_l.is_infinite() && y_u.is_infinite() {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!("uninformative (-inf, +inf) interval at index {i}"),
                });
            }
            let w = match weights {
                Some(ws) => {
                    let wi = ws.at_f64(i);
                    if !wi.is_finite() || wi < 0.0 {
                        return Err(ArborError::InvalidFloat {
                            context: "weights",
                            index: i,
                            value: wi,
                        });
                    }
                    wi
                }
                None => 1.0,
            };
            if w > 0.0 {
                sum_w += w;
                if y_u.is_finite() {
                    has_finite_upper = true;
                }
            }
        }
        if sum_w <= 0.0 {
            return Err(ArborError::InvalidData {
                context,
                reason: "total observation weight must be strictly positive".to_owned(),
            });
        }
        if !has_finite_upper {
            return Err(ArborError::InvalidData {
                context,
                reason: "SurvivalAft requires at least one positive-weight observation with finite upper bound"
                    .to_owned(),
            });
        }
        Ok(())
    }

    fn eval_mean_nll(
        &self,
        scores: &[f64],
        targets: FloatSlice<'_>,
        weights: Option<FloatSlice<'_>>,
    ) -> ArborResult<f64> {
        const CTX: &str = "SurvivalAftObjective::eval_loss";
        let n = scores.len();
        if n == 0 || targets.len() != 2 * n {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: 2 * n,
                actual: targets.len(),
            });
        }
        let mut loss_sum = NeumaierSum::new();
        let mut w_sum = NeumaierSum::new();
        for (i, &mu) in scores.iter().enumerate() {
            if !mu.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "scores",
                    index: i,
                    value: mu,
                });
            }
            let w = match weights {
                Some(ws) => ws.at_f64(i),
                None => 1.0,
            };
            if w <= 0.0 {
                continue;
            }
            let y_l = targets.at_f64(2 * i);
            let y_u = targets.at_f64(2 * i + 1);
            let (ell, _, _) = aft_sample_loss_grad_hess(self.dist, self.scale, mu, y_l, y_u);
            loss_sum.add(w * ell);
            w_sum.add(w);
        }
        let denom = w_sum.sum();
        if !denom.is_finite() || denom <= 0.0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "total positive weight sum is non-positive".to_owned(),
            });
        }
        let mean = loss_sum.sum() / denom;
        if !mean.is_finite() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("computed SurvivalAft NLL is non-finite: {mean}"),
            });
        }
        Ok(mean)
    }
}

impl Objective for SurvivalAftObjective {
    fn name(&self) -> &'static str {
        "survival_aft"
    }

    fn default_metric_name(&self) -> &'static str {
        "aft_nll"
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn target_cols(&self) -> usize {
        2
    }

    fn post_transform(&self) -> PostTransform {
        PostTransform::Identity
    }

    fn validate_targets(&self, data: &TrainingTargets<'_>, n_rows: usize) -> ArborResult<()> {
        Self::validate_packed_log_bounds(
            "SurvivalAftObjective::validate_targets",
            data.targets,
            data.weights,
            data.groups,
            n_rows,
        )
    }

    fn init_scores(
        &self,
        data: &TrainingTargets<'_>,
        _determinism: &DeterminismConfig,
        _pool: &ThreadPool,
    ) -> ArborResult<Vec<f64>> {
        let n = data.targets.len() / 2;
        let mut num = NeumaierSum::new();
        let mut den = NeumaierSum::new();
        for i in 0..n {
            let w = match data.weights {
                Some(ws) => ws.at_f64(i),
                None => 1.0,
            };
            if w <= 0.0 {
                continue;
            }
            let y_l = data.targets.at_f64(2 * i);
            let y_u = data.targets.at_f64(2 * i + 1);
            let anchor = if y_u.is_infinite() {
                y_l
            } else if y_l.is_infinite() {
                y_u
            } else {
                0.5 * (y_l + y_u)
            };
            num.add(w * anchor);
            den.add(w);
        }
        let denom = den.sum();
        if !denom.is_finite() || denom <= 0.0 {
            return Err(ArborError::InvalidData {
                context: "SurvivalAftObjective::init_scores",
                reason: "total positive weight sum is non-positive".to_owned(),
            });
        }
        Ok(vec![num.sum() / denom])
    }

    fn compute_gradients(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHess],
        _pool: &ThreadPool,
    ) -> ArborResult<()> {
        if output_idx != 0 {
            return Err(ArborError::InvalidConfig {
                field: "output_idx",
                reason: format!("SurvivalAft is scalar (output_idx=0), got {output_idx}"),
            });
        }
        if out_gh.len() != scores.len() {
            return Err(ArborError::ShapeMismatch {
                context: "SurvivalAftObjective::compute_gradients",
                expected: scores.len(),
                actual: out_gh.len(),
            });
        }
        for (i, (&mu, dst)) in scores.iter().zip(out_gh.iter_mut()).enumerate() {
            if !mu.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "scores",
                    index: i,
                    value: mu,
                });
            }
            let w = match data.weights {
                Some(ws) => ws.at_f64(i),
                None => 1.0,
            };
            if w <= 0.0 {
                *dst = GradHess::new(0.0, 0.0);
                continue;
            }
            let y_l = data.targets.at_f64(2 * i);
            let y_u = data.targets.at_f64(2 * i + 1);
            let (_, gt, ht) = aft_sample_loss_grad_hess(self.dist, self.scale, mu, y_l, y_u);
            *dst = GradHess::new((w * gt) as f32, (w * ht.max(GLM_HESS_FLOOR)) as f32);
        }
        Ok(())
    }

    fn compute_all_gradients_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHess],
        _scratch: &mut ObjectiveScratch,
        pool: &ThreadPool,
    ) -> ArborResult<()> {
        self.compute_gradients(scores, data, 0, out_gh, pool)
    }

    fn compute_gradients_f64(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        output_idx: usize,
        out_gh: &mut [GradHessF64],
        _pool: &ThreadPool,
    ) -> ArborResult<()> {
        if output_idx != 0 {
            return Err(ArborError::InvalidConfig {
                field: "output_idx",
                reason: format!("SurvivalAft is scalar (output_idx=0), got {output_idx}"),
            });
        }
        if out_gh.len() != scores.len() {
            return Err(ArborError::ShapeMismatch {
                context: "SurvivalAftObjective::compute_gradients_f64",
                expected: scores.len(),
                actual: out_gh.len(),
            });
        }
        for (i, (&mu, dst)) in scores.iter().zip(out_gh.iter_mut()).enumerate() {
            if !mu.is_finite() {
                return Err(ArborError::InvalidFloat {
                    context: "scores",
                    index: i,
                    value: mu,
                });
            }
            let w = match data.weights {
                Some(ws) => ws.at_f64(i),
                None => 1.0,
            };
            if w <= 0.0 {
                *dst = GradHessF64::new(0.0, 0.0);
                continue;
            }
            let y_l = data.targets.at_f64(2 * i);
            let y_u = data.targets.at_f64(2 * i + 1);
            let (_, gt, ht) = aft_sample_loss_grad_hess(self.dist, self.scale, mu, y_l, y_u);
            *dst = GradHessF64::new(w * gt, w * ht.max(GLM_HESS_FLOOR));
        }
        Ok(())
    }

    fn compute_all_gradients_f64_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        out_gh: &mut [GradHessF64],
        _scratch: &mut ObjectiveScratch,
        pool: &ThreadPool,
    ) -> ArborResult<()> {
        self.compute_gradients_f64(scores, data, 0, out_gh, pool)
    }

    fn eval_loss(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        _determinism: &DeterminismConfig,
        _pool: &ThreadPool,
    ) -> ArborResult<f64> {
        self.eval_mean_nll(scores, data.targets, data.weights)
    }

    fn eval_loss_with_scratch(
        &self,
        scores: &[f64],
        data: &TrainingTargets<'_>,
        _determinism: &DeterminismConfig,
        _scratch: &mut ObjectiveScratch,
        _pool: &ThreadPool,
    ) -> ArborResult<f64> {
        self.eval_mean_nll(scores, data.targets, data.weights)
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SurvivalAftNllMetric {
    pub(crate) dist: SurvivalAftDist,
    pub(crate) scale: f64,
}

impl Metric for SurvivalAftNllMetric {
    fn name(&self) -> &'static str {
        "aft_nll"
    }

    fn higher_is_better(&self) -> bool {
        false
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn target_cols(&self) -> usize {
        2
    }

    fn validate_targets(&self, eval: &EvalTargets<'_>, n_rows: usize) -> ArborResult<()> {
        SurvivalAftObjective::validate_packed_log_bounds(
            "SurvivalAftNllMetric::validate_targets",
            eval.targets,
            eval.weights,
            eval.groups,
            n_rows,
        )
    }

    fn evaluate(
        &self,
        raw_scores: &[f64],
        eval: &EvalTargets<'_>,
        _pool: &ThreadPool,
    ) -> ArborResult<f64> {
        let obj = SurvivalAftObjective {
            dist: self.dist,
            scale: self.scale,
        };
        obj.eval_mean_nll(raw_scores, eval.targets, eval.weights)
    }
}

// ============================================================================
// 4. HistGbdtSurvival Public Model
// ============================================================================

fn build_survival_boosting_config(
    config: &SurvivalGbdtConfig,
    w_exp: i32,
    n_train: usize,
    threads: usize,
    early_stopping: bool,
) -> SoResult<BoostingConfig> {
    const CTX: &str = "HistGbdtSurvival::fit";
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
        .with_min_split_gain(scale_nonneg_pow2(
            config.min_split_gain,
            1_i32.saturating_add(w_exp),
        ));
    let regularization = RegularizationConfig::new()
        .with_reg_alpha(scale_nonneg_pow2(config.reg_alpha, w_exp))
        .with_reg_lambda(scale_nonneg_pow2(config.reg_lambda, w_exp))
        .with_cat_l2(scale_nonneg_pow2(config.cat_l2, w_exp))
        .with_cat_smooth(scale_nonneg_pow2(config.cat_smooth, w_exp));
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

fn split_train_val_stratified_bool(
    n: usize,
    flags: &[bool],
    val_frac: f64,
    rng: &mut SoRng,
) -> (Vec<usize>, Vec<usize>) {
    let mut pos: Vec<usize> = (0..n).filter(|&i| flags[i]).collect();
    let mut neg: Vec<usize> = (0..n).filter(|&i| !flags[i]).collect();
    if pos.len() >= 2 && neg.len() >= 2 {
        rng.shuffle(&mut pos);
        rng.shuffle(&mut neg);
        let val_pos = (((pos.len() as f64) * val_frac).round() as usize).clamp(1, pos.len() - 1);
        let val_neg = (((neg.len() as f64) * val_frac).round() as usize).clamp(1, neg.len() - 1);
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
    let n_val = (((n as f64) * val_frac).round() as usize).clamp(1, n / 2);
    let mut perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut perm);
    let mut val = perm.split_off(n - n_val);
    perm.sort_unstable();
    val.sort_unstable();
    (perm, val)
}

fn gather_packed_pairs(pairs: &[f64], rows: Option<&[usize]>) -> Vec<f64> {
    match rows {
        Some(rs) => {
            let mut out = Vec::with_capacity(2 * rs.len());
            for &i in rs {
                out.push(pairs[2 * i]);
                out.push(pairs[2 * i + 1]);
            }
            out
        }
        None => pairs.to_vec(),
    }
}

fn gather_opt_weights(weights: Option<&[f64]>, rows: Option<&[usize]>) -> Option<Vec<f64>> {
    weights.map(|w| match rows {
        Some(rs) => rs.iter().map(|&i| w[i]).collect(),
        None => w.to_vec(),
    })
}

fn pack_cox_targets(context: &str, times: &[f64], events: &[bool]) -> SoResult<Vec<f64>> {
    let n = times.len();
    if events.len() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} events"),
            expected: n,
            actual: events.len(),
        });
    }
    validate_finite_slice("times", times)?;
    let mut packed = Vec::with_capacity(2 * n);
    for (i, (&t, &ev)) in times.iter().zip(events.iter()).enumerate() {
        if t < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "{context}: survival time must be >= 0.0, got times[{i}] = {t}"
            )));
        }
        packed.push(t);
        packed.push(if ev { 1.0 } else { 0.0 });
    }
    Ok(packed)
}

fn pack_aft_log_targets(
    context: &str,
    lower: &[f64],
    upper: &[f64],
) -> SoResult<(Vec<f64>, Vec<bool>)> {
    let n = lower.len();
    if upper.len() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} upper bounds"),
            expected: n,
            actual: upper.len(),
        });
    }
    let mut packed = Vec::with_capacity(2 * n);
    let mut finite_upper = Vec::with_capacity(n);
    for i in 0..n {
        let t_l = lower[i];
        let t_u = upper[i];
        if t_l.is_nan() || t_l < 0.0 || t_l.is_infinite() {
            return Err(SoError::InvalidInput(format!(
                "{context}: AFT lower[{i}] must be finite and >= 0.0, got {t_l}"
            )));
        }
        if t_u.is_nan() || t_u <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "{context}: AFT upper[{i}] must be > 0.0 (or +inf), got {t_u}"
            )));
        }
        if t_l > t_u {
            return Err(SoError::InvalidInput(format!(
                "{context}: AFT lower[{i}] ({t_l}) > upper[{i}] ({t_u})"
            )));
        }
        if t_l == 0.0 && t_u.is_infinite() {
            return Err(SoError::InvalidInput(format!(
                "{context}: uninformative (0.0, +inf) interval at index {i}"
            )));
        }
        let y_l = if t_l == 0.0 {
            f64::NEG_INFINITY
        } else {
            t_l.ln()
        };
        let y_u = if t_u.is_infinite() {
            f64::INFINITY
        } else {
            t_u.ln()
        };
        packed.push(y_l);
        packed.push(y_u);
        finite_upper.push(y_u.is_finite());
    }
    Ok((packed, finite_upper))
}

/// Check if a Cox validation subset has at least one comparable pair.
fn has_cox_comparable_pair(packed: &[f64]) -> bool {
    let n = packed.len() / 2;
    let mut min_event_t = f64::INFINITY;
    let mut max_any_t = f64::NEG_INFINITY;
    let mut count_events = 0usize;
    let mut has_censored_at_or_above = false;
    for i in 0..n {
        let t = packed[2 * i];
        let ev = packed[2 * i + 1] == 1.0;
        if t > max_any_t {
            max_any_t = t;
        }
        if ev {
            count_events += 1;
            if t < min_event_t {
                min_event_t = t;
            }
        }
    }
    if count_events == 0 {
        return false;
    }
    if max_any_t > min_event_t {
        return true;
    }
    for i in 0..n {
        let t = packed[2 * i];
        let ev = packed[2 * i + 1] == 1.0;
        if !ev && t >= min_event_t {
            has_censored_at_or_above = true;
            break;
        }
    }
    has_censored_at_or_above
}

#[derive(Deserialize)]
struct RawHistGbdtSurvival {
    n_features: usize,
    storage: GbdtStorage,
    feature_importances: Vec<f64>,
    best_iteration: usize,
    config: SurvivalGbdtConfig,
    #[serde(default)]
    categorical_mask: Vec<bool>,
}

/// Histogram Gradient Boosted Survival Estimator supporting Cox proportional hazards
/// (`Efron`/`Breslow`) and interval-censored Accelerated Failure Time (`Normal`, `Logistic`,
/// `Extreme`) backed by `arborsum-gbdt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawHistGbdtSurvival")]
pub struct HistGbdtSurvival {
    n_features: usize,
    storage: GbdtStorage,
    feature_importances: Vec<f64>,
    best_iteration: usize,
    config: SurvivalGbdtConfig,
    categorical_mask: Vec<bool>,
}

impl TryFrom<RawHistGbdtSurvival> for HistGbdtSurvival {
    type Error = String;

    fn try_from(raw: RawHistGbdtSurvival) -> Result<Self, Self::Error> {
        let ens = raw.storage.ensemble();
        if ens.n_features() != raw.n_features {
            return Err(format!(
                "HistGbdtSurvival: ensemble.n_features() ({}) != n_features ({})",
                ens.n_features(),
                raw.n_features
            ));
        }
        if raw.feature_importances.len() != raw.n_features {
            return Err(format!(
                "HistGbdtSurvival: feature_importances.len() ({}) != n_features ({})",
                raw.feature_importances.len(),
                raw.n_features
            ));
        }
        let categorical_mask = if raw.categorical_mask.is_empty() {
            build_categorical_mask(
                "HistGbdtSurvival",
                raw.n_features,
                raw.config.categorical_features.as_deref(),
                raw.config.monotone_constraints.as_deref(),
            )
            .map_err(|e| e.to_string())?
        } else {
            if raw.categorical_mask.len() != raw.n_features {
                return Err(format!(
                    "HistGbdtSurvival: categorical_mask.len() ({}) != n_features ({})",
                    raw.categorical_mask.len(),
                    raw.n_features
                ));
            }
            raw.categorical_mask
        };
        Ok(Self {
            n_features: raw.n_features,
            storage: raw.storage,
            feature_importances: raw.feature_importances,
            best_iteration: raw.best_iteration,
            config: raw.config,
            categorical_mask,
        })
    }
}

impl HistGbdtSurvival {
    /// Start a fluent [`SurvivalGbdtConfigBuilder`] for configuring a survival GBDT.
    #[must_use]
    pub fn builder() -> SurvivalGbdtConfigBuilder {
        SurvivalGbdtConfig::builder()
    }

    /// Fit a Cox proportional hazards Histogram GBDT on `(x, times, events)` with optional
    /// non-negative observation `weights`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, dimensions, survival times/events, weights, or config.
    pub fn fit_cox(
        x: MatRef<'_, f64>,
        times: &[f64],
        events: &[bool],
        weights: Option<&[f64]>,
        config: &SurvivalGbdtConfig,
    ) -> SoResult<Self> {
        const CTX: &str = "HistGbdtSurvival::fit_cox";
        let tie_method = match config.loss {
            SurvivalGbdtLoss::Cox { tie_method } => tie_method,
            SurvivalGbdtLoss::Aft { .. } => {
                return Err(SoError::InvalidInput(format!(
                    "{CTX}: config.loss must be SurvivalGbdtLoss::Cox (use fit_aft for Aft)"
                )));
            }
        };
        let (n, p) =
            validate_xyw_with_nan_policy(CTX, x, times, weights, config.allow_nan_features)?;
        let categorical_mask = config.validate(p)?;
        let packed_all = pack_cox_targets(CTX, times, events)?;

        let ConditionedWeights {
            w_exp,
            active_rows,
            weights: active_w,
        } = condition_weights_pow2(CTX, weights, n)?;
        let n_active = active_rows.as_ref().map_or(n, Vec::len);
        let packed_active = gather_packed_pairs(&packed_all, active_rows.as_deref());
        let active_events: Vec<bool> = (0..n_active)
            .map(|k| packed_active[2 * k + 1] == 1.0)
            .collect();
        if !active_events.iter().any(|&e| e) {
            return Err(SoError::InvalidInput(format!(
                "{CTX}: at least one uncensored event with positive weight is required"
            )));
        }

        let feature_kinds = infer_feature_kinds(
            CTX,
            x,
            active_rows.as_deref(),
            &categorical_mask,
            config.allow_nan_features,
        )?;
        let has_categorical = categorical_mask.iter().any(|&c| c);

        let mut rng = SoRng::seed(config.seed);
        let (tr_local, val_local) = match config.early_stopping_rounds {
            Some(_) if n_active >= 10 => {
                let (tr, va) = split_train_val_stratified_bool(
                    n_active,
                    &active_events,
                    config.validation_fraction,
                    &mut rng,
                );
                let va_packed = gather_packed_pairs(&packed_active, Some(&va));
                let tr_has_ev = tr.iter().any(|&k| active_events[k]);
                if tr_has_ev && has_cox_comparable_pair(&va_packed) {
                    (Some(tr), va)
                } else {
                    (None, Vec::new())
                }
            }
            _ => (None, Vec::new()),
        };
        let has_val = !val_local.is_empty();
        let tr_local_ref = tr_local.as_deref();
        let y_tr = gather_packed_pairs(&packed_active, tr_local_ref);
        let n_tr = y_tr.len() / 2;
        let w_tr = gather_opt_weights(active_w.as_deref(), tr_local_ref);

        let threads = arbor_threads();
        let boost_cfg = build_survival_boosting_config(config, w_exp, n_tr, threads, has_val)?;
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
        let mut val_buf = Vec::new();
        let y_val = gather_packed_pairs(&packed_active, Some(&val_local));
        let w_val = gather_opt_weights(active_w.as_deref(), Some(&val_local));

        let objective = SurvivalCoxObjective { tie_method };
        let c_metric = HarrellCIndexMetric {
            higher_score_is_risk: true,
        };
        let mut options = FitOptions::new()
            .with_custom_objective(&objective)
            .with_early_stopping_rtol(64.0 * f64::EPSILON);
        if has_categorical {
            options = options.with_feature_kinds(&feature_kinds);
        }
        if let Some(w) = w_tr.as_deref() {
            options = options.with_sample_weight_f64(w);
        }
        if has_val {
            let val_view = feature_block(CTX, x, Some(&x_val_rows), &mut val_buf)?;
            let mut eval_set = EvalSet::from_block_f64(val_view, &y_val).with_metric(&c_metric);
            if let Some(w) = w_val.as_deref() {
                eval_set = eval_set.with_sample_weight_f64(w);
            }
            options = options.with_eval_set(eval_set);
        }

        let model = booster
            .fit_block_f64_with_pool(train_view, &y_tr, options, &pool)
            .map_err(|e| arbor_err(CTX, e))?;

        let mut feature_importances = model.feature_importance_gain().to_vec();
        normalize_importances(&mut feature_importances);
        let best_iteration = model.num_iterations();

        Ok(Self {
            n_features: p,
            storage: GbdtStorage::Fitted(Box::new(model)),
            feature_importances,
            best_iteration,
            config: config.clone(),
            categorical_mask,
        })
    }

    /// Fit an interval-censored Accelerated Failure Time (AFT) Histogram GBDT on
    /// `(x, lower, upper)` with optional non-negative observation `weights`.
    ///
    /// - Exact event time $t > 0$: `lower[i] == upper[i] == t`.
    /// - Right-censored at $t > 0$: `lower[i] = t`, `upper[i] = f64::INFINITY`.
    /// - Left-censored at $t > 0$: `lower[i] = 0.0`, `upper[i] = t`.
    /// - Interval-censored on $[a, b]$ ($0 < a < b < \infty$): `lower[i] = a`, `upper[i] = b`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid bounds, dimensions, weights, or configuration.
    pub fn fit_aft(
        x: MatRef<'_, f64>,
        lower: &[f64],
        upper: &[f64],
        weights: Option<&[f64]>,
        config: &SurvivalGbdtConfig,
    ) -> SoResult<Self> {
        const CTX: &str = "HistGbdtSurvival::fit_aft";
        let (dist, scale) = match config.loss {
            SurvivalGbdtLoss::Aft { dist, scale } => (dist, scale),
            SurvivalGbdtLoss::Cox { .. } => {
                return Err(SoError::InvalidInput(format!(
                    "{CTX}: config.loss must be SurvivalGbdtLoss::Aft (use fit_cox for Cox)"
                )));
            }
        };
        // Validate feature matrix & weights via dummy finite slice of length `lower.len()`
        // (`lower` itself is validated strictly finite >= 0.0 in `pack_aft_log_targets`).
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: CTX.to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if p == 0 {
            return Err(SoError::InvalidInput(format!(
                "{CTX}: feature matrix `x` must have at least 1 column"
            )));
        }
        if lower.len() != n {
            return Err(SoError::DimensionMismatch {
                context: format!("{CTX} lower bounds"),
                expected: n,
                actual: lower.len(),
            });
        }
        let dummy_y = vec![0.0_f64; n];
        let _ = validate_xyw_with_nan_policy(CTX, x, &dummy_y, weights, config.allow_nan_features)?;
        let categorical_mask = config.validate(p)?;
        let (packed_all, finite_upper_all) = pack_aft_log_targets(CTX, lower, upper)?;

        let ConditionedWeights {
            w_exp,
            active_rows,
            weights: active_w,
        } = condition_weights_pow2(CTX, weights, n)?;
        let n_active = active_rows.as_ref().map_or(n, Vec::len);
        let packed_active = gather_packed_pairs(&packed_all, active_rows.as_deref());
        let active_fin_u: Vec<bool> = match active_rows.as_deref() {
            Some(rs) => rs.iter().map(|&i| finite_upper_all[i]).collect(),
            None => finite_upper_all,
        };
        if !active_fin_u.iter().any(|&f| f) {
            return Err(SoError::InvalidInput(format!(
                "{CTX}: at least one positive-weight observation with finite upper bound is required"
            )));
        }

        let feature_kinds = infer_feature_kinds(
            CTX,
            x,
            active_rows.as_deref(),
            &categorical_mask,
            config.allow_nan_features,
        )?;
        let has_categorical = categorical_mask.iter().any(|&c| c);

        let mut rng = SoRng::seed(config.seed);
        let (tr_local, val_local) = match config.early_stopping_rounds {
            Some(_) if n_active >= 10 => {
                let (tr, va) = split_train_val_stratified_bool(
                    n_active,
                    &active_fin_u,
                    config.validation_fraction,
                    &mut rng,
                );
                let tr_ok = tr.iter().any(|&k| active_fin_u[k]);
                let va_ok = va.iter().any(|&k| active_fin_u[k]);
                if tr_ok && va_ok {
                    (Some(tr), va)
                } else {
                    (None, Vec::new())
                }
            }
            _ => (None, Vec::new()),
        };
        let has_val = !val_local.is_empty();
        let tr_local_ref = tr_local.as_deref();
        let y_tr = gather_packed_pairs(&packed_active, tr_local_ref);
        let n_tr = y_tr.len() / 2;
        let w_tr = gather_opt_weights(active_w.as_deref(), tr_local_ref);

        let threads = arbor_threads();
        let boost_cfg = build_survival_boosting_config(config, w_exp, n_tr, threads, has_val)?;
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
        let mut val_buf = Vec::new();
        let y_val = gather_packed_pairs(&packed_active, Some(&val_local));
        let w_val = gather_opt_weights(active_w.as_deref(), Some(&val_local));

        let objective = SurvivalAftObjective { dist, scale };
        let metric = SurvivalAftNllMetric { dist, scale };
        let mut options = FitOptions::new()
            .with_custom_objective(&objective)
            .with_early_stopping_rtol(64.0 * f64::EPSILON);
        if has_categorical {
            options = options.with_feature_kinds(&feature_kinds);
        }
        if let Some(w) = w_tr.as_deref() {
            options = options.with_sample_weight_f64(w);
        }
        if has_val {
            let val_view = feature_block(CTX, x, Some(&x_val_rows), &mut val_buf)?;
            let mut eval_set = EvalSet::from_block_f64(val_view, &y_val).with_metric(&metric);
            if let Some(w) = w_val.as_deref() {
                eval_set = eval_set.with_sample_weight_f64(w);
            }
            options = options.with_eval_set(eval_set);
        }

        let model = booster
            .fit_block_f64_with_pool(train_view, &y_tr, options, &pool)
            .map_err(|e| arbor_err(CTX, e))?;

        let mut feature_importances = model.feature_importance_gain().to_vec();
        normalize_importances(&mut feature_importances);
        let best_iteration = model.num_iterations();

        Ok(Self {
            n_features: p,
            storage: GbdtStorage::Fitted(Box::new(model)),
            feature_importances,
            best_iteration,
            config: config.clone(),
            categorical_mask,
        })
    }

    /// Warm-start continuation adding `additional_rounds` boosting iterations onto a fitted Cox
    /// survival GBDT (`0`-ULP identical to a monolithic fit when `early_stopping_rounds == None`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on mismatched loss, invalid rounds, dimensions, or survival targets.
    pub fn fit_continue_cox(
        &self,
        x: MatRef<'_, f64>,
        times: &[f64],
        events: &[bool],
        weights: Option<&[f64]>,
        additional_rounds: usize,
    ) -> SoResult<Self> {
        const CTX: &str = "HistGbdtSurvival::fit_continue_cox";
        let tie_method = match self.config.loss {
            SurvivalGbdtLoss::Cox { tie_method } => tie_method,
            SurvivalGbdtLoss::Aft { .. } => {
                return Err(SoError::InvalidInput(format!(
                    "{CTX}: cannot continue an AFT survival model with fit_continue_cox"
                )));
            }
        };
        let add_u32 = u32::try_from(additional_rounds)
            .ok()
            .filter(|&r| r >= 1)
            .ok_or_else(|| {
                SoError::InvalidInput(format!(
                    "{CTX}: additional_rounds must lie in 1..={}, got {additional_rounds}",
                    u32::MAX
                ))
            })?;
        let Some(prev_model) = self.storage.gbdt_model() else {
            return Err(SoError::InvalidInput(format!(
                "{CTX}: underlying GbdtModel missing"
            )));
        };
        let (n, p) =
            validate_xyw_with_nan_policy(CTX, x, times, weights, self.config.allow_nan_features)?;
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
        let packed_all = pack_cox_targets(CTX, times, events)?;
        let ConditionedWeights {
            w_exp,
            active_rows,
            weights: active_w,
        } = condition_weights_pow2(CTX, weights, n)?;
        let n_active = active_rows.as_ref().map_or(n, Vec::len);
        let packed_active = gather_packed_pairs(&packed_all, active_rows.as_deref());
        let active_events: Vec<bool> = (0..n_active)
            .map(|k| packed_active[2 * k + 1] == 1.0)
            .collect();

        let feature_kinds: Vec<FeatureKind> = prev_model
            .mappers()
            .iter()
            .map(BinMapper::feature_kind)
            .collect();

        let mut rng = SoRng::seed(self.config.seed);
        let (tr_local, val_local) = match self.config.early_stopping_rounds {
            Some(_) if n_active >= 10 => {
                let (tr, va) = split_train_val_stratified_bool(
                    n_active,
                    &active_events,
                    self.config.validation_fraction,
                    &mut rng,
                );
                let va_packed = gather_packed_pairs(&packed_active, Some(&va));
                let tr_has_ev = tr.iter().any(|&k| active_events[k]);
                if tr_has_ev && has_cox_comparable_pair(&va_packed) {
                    (Some(tr), va)
                } else {
                    (None, Vec::new())
                }
            }
            _ => (None, Vec::new()),
        };
        let has_val = !val_local.is_empty();
        let tr_local_ref = tr_local.as_deref();
        let y_tr = gather_packed_pairs(&packed_active, tr_local_ref);
        let n_tr = y_tr.len() / 2;
        let w_tr = gather_opt_weights(active_w.as_deref(), tr_local_ref);

        let threads = arbor_threads();
        let boost_cfg =
            build_survival_boosting_config(&self.config, w_exp, n_tr, threads, has_val)?;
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

        let mut val_buf = Vec::new();
        let y_val = gather_packed_pairs(&packed_active, Some(&val_local));
        let w_val = gather_opt_weights(active_w.as_deref(), Some(&val_local));

        let objective = SurvivalCoxObjective { tie_method };
        let c_metric = HarrellCIndexMetric {
            higher_score_is_risk: true,
        };
        let mut options = FitOptions::new()
            .with_custom_objective(&objective)
            .with_feature_kinds(&feature_kinds)
            .with_early_stopping_rtol(64.0 * f64::EPSILON);
        if let Some(w) = w_tr.as_deref() {
            options = options.with_sample_weight_f64(w);
        }
        if has_val {
            let val_view = feature_block(CTX, x, Some(&x_val_rows), &mut val_buf)?;
            let mut eval_set = EvalSet::from_block_f64(val_view, &y_val).with_metric(&c_metric);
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
                FloatSlice::F64(&y_tr),
                add_u32,
                options,
                &pool,
            )
            .map_err(|e| arbor_err(CTX, e))?;

        let mut feature_importances = model.feature_importance_gain().to_vec();
        normalize_importances(&mut feature_importances);
        let best_iteration = model.num_iterations();
        let mut next_config = self.config.clone();
        next_config.n_estimators = prev_model
            .num_iterations()
            .saturating_add(additional_rounds);

        Ok(Self {
            n_features: self.n_features,
            storage: GbdtStorage::Fitted(Box::new(model)),
            feature_importances,
            best_iteration,
            config: next_config,
            categorical_mask: self.categorical_mask.clone(),
        })
    }

    /// Warm-start continuation adding `additional_rounds` boosting iterations onto a fitted AFT
    /// survival GBDT (`0`-ULP identical to a monolithic fit when `early_stopping_rounds == None`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on mismatched loss, invalid rounds, dimensions, or interval bounds.
    pub fn fit_continue_aft(
        &self,
        x: MatRef<'_, f64>,
        lower: &[f64],
        upper: &[f64],
        weights: Option<&[f64]>,
        additional_rounds: usize,
    ) -> SoResult<Self> {
        const CTX: &str = "HistGbdtSurvival::fit_continue_aft";
        let (dist, scale) = match self.config.loss {
            SurvivalGbdtLoss::Aft { dist, scale } => (dist, scale),
            SurvivalGbdtLoss::Cox { .. } => {
                return Err(SoError::InvalidInput(format!(
                    "{CTX}: cannot continue a Cox survival model with fit_continue_aft"
                )));
            }
        };
        let add_u32 = u32::try_from(additional_rounds)
            .ok()
            .filter(|&r| r >= 1)
            .ok_or_else(|| {
                SoError::InvalidInput(format!(
                    "{CTX}: additional_rounds must lie in 1..={}, got {additional_rounds}",
                    u32::MAX
                ))
            })?;
        let Some(prev_model) = self.storage.gbdt_model() else {
            return Err(SoError::InvalidInput(format!(
                "{CTX}: underlying GbdtModel missing"
            )));
        };
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: CTX.to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if p != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: format!("{CTX} columns"),
                expected: self.n_features,
                actual: p,
            });
        }
        if lower.len() != n {
            return Err(SoError::DimensionMismatch {
                context: format!("{CTX} lower bounds"),
                expected: n,
                actual: lower.len(),
            });
        }
        let dummy_y = vec![0.0_f64; n];
        let _ = validate_xyw_with_nan_policy(
            CTX,
            x,
            &dummy_y,
            weights,
            self.config.allow_nan_features,
        )?;
        validate_predict_x_with_policy(
            CTX,
            x,
            self.n_features,
            self.config.allow_nan_features,
            Some(&self.categorical_mask),
        )?;
        let (packed_all, finite_upper_all) = pack_aft_log_targets(CTX, lower, upper)?;

        let ConditionedWeights {
            w_exp,
            active_rows,
            weights: active_w,
        } = condition_weights_pow2(CTX, weights, n)?;
        let n_active = active_rows.as_ref().map_or(n, Vec::len);
        let packed_active = gather_packed_pairs(&packed_all, active_rows.as_deref());
        let active_fin_u: Vec<bool> = match active_rows.as_deref() {
            Some(rs) => rs.iter().map(|&i| finite_upper_all[i]).collect(),
            None => finite_upper_all,
        };

        let feature_kinds: Vec<FeatureKind> = prev_model
            .mappers()
            .iter()
            .map(BinMapper::feature_kind)
            .collect();

        let mut rng = SoRng::seed(self.config.seed);
        let (tr_local, val_local) = match self.config.early_stopping_rounds {
            Some(_) if n_active >= 10 => {
                let (tr, va) = split_train_val_stratified_bool(
                    n_active,
                    &active_fin_u,
                    self.config.validation_fraction,
                    &mut rng,
                );
                let tr_ok = tr.iter().any(|&k| active_fin_u[k]);
                let va_ok = va.iter().any(|&k| active_fin_u[k]);
                if tr_ok && va_ok {
                    (Some(tr), va)
                } else {
                    (None, Vec::new())
                }
            }
            _ => (None, Vec::new()),
        };
        let has_val = !val_local.is_empty();
        let tr_local_ref = tr_local.as_deref();
        let y_tr = gather_packed_pairs(&packed_active, tr_local_ref);
        let n_tr = y_tr.len() / 2;
        let w_tr = gather_opt_weights(active_w.as_deref(), tr_local_ref);

        let threads = arbor_threads();
        let boost_cfg =
            build_survival_boosting_config(&self.config, w_exp, n_tr, threads, has_val)?;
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

        let mut val_buf = Vec::new();
        let y_val = gather_packed_pairs(&packed_active, Some(&val_local));
        let w_val = gather_opt_weights(active_w.as_deref(), Some(&val_local));

        let objective = SurvivalAftObjective { dist, scale };
        let metric = SurvivalAftNllMetric { dist, scale };
        let mut options = FitOptions::new()
            .with_custom_objective(&objective)
            .with_feature_kinds(&feature_kinds)
            .with_early_stopping_rtol(64.0 * f64::EPSILON);
        if let Some(w) = w_tr.as_deref() {
            options = options.with_sample_weight_f64(w);
        }
        if has_val {
            let val_view = feature_block(CTX, x, Some(&x_val_rows), &mut val_buf)?;
            let mut eval_set = EvalSet::from_block_f64(val_view, &y_val).with_metric(&metric);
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
                FloatSlice::F64(&y_tr),
                add_u32,
                options,
                &pool,
            )
            .map_err(|e| arbor_err(CTX, e))?;

        let mut feature_importances = model.feature_importance_gain().to_vec();
        normalize_importances(&mut feature_importances);
        let best_iteration = model.num_iterations();
        let mut next_config = self.config.clone();
        next_config.n_estimators = prev_model
            .num_iterations()
            .saturating_add(additional_rounds);

        Ok(Self {
            n_features: self.n_features,
            storage: GbdtStorage::Fitted(Box::new(model)),
            feature_importances,
            best_iteration,
            config: next_config,
            categorical_mask: self.categorical_mask.clone(),
        })
    }

    /// Predict raw additive ensemble margins ($\hat{\eta}(x)$ log partial hazard for Cox,
    /// $\hat{\mu}(x) = \widehat{\ln T}(x)$ for AFT). Matches TreeSHAP efficiency identically.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or invalid inputs.
    pub fn predict_raw(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        const CTX: &str = "HistGbdtSurvival::predict_raw";
        validate_predict_x_with_policy(
            CTX,
            x,
            self.n_features,
            self.config.allow_nan_features,
            Some(&self.categorical_mask),
        )?;
        let raw = predict_ensemble_raw(CTX, self.storage.ensemble(), x, true)?;
        for &v in &raw {
            if !v.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "{CTX}: prediction overflowed finite f64 range"
                )));
            }
        }
        Ok(raw)
    }

    /// Predict survival outputs: log partial hazard $\hat{\eta}(x)$ for Cox (higher = higher risk)
    /// and predicted characteristic survival time $\exp(\hat{\mu}(x))$ for AFT (higher = longer survival).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch, invalid inputs, or exponential overflow.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        const CTX: &str = "HistGbdtSurvival::predict";
        let raw = self.predict_raw(x)?;
        match self.config.loss {
            SurvivalGbdtLoss::Cox { .. } => Ok(raw),
            SurvivalGbdtLoss::Aft { .. } => {
                let mut out = Vec::with_capacity(raw.len());
                for r in raw {
                    let t = r.exp();
                    if !t.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "{CTX}: exp(mu) overflowed finite f64 range for mu = {r}"
                        )));
                    }
                    out.push(t);
                }
                Ok(out)
            }
        }
    }

    /// Predict unified risk scores (higher = higher event risk): hazard ratio $\exp(\hat{\eta}(x))$
    /// for Cox and negative log-time $-\hat{\mu}(x)$ for AFT.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch, invalid inputs, or overflow.
    pub fn predict_risk(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        const CTX: &str = "HistGbdtSurvival::predict_risk";
        let raw = self.predict_raw(x)?;
        match self.config.loss {
            SurvivalGbdtLoss::Cox { .. } => {
                let mut out = Vec::with_capacity(raw.len());
                for r in raw {
                    let hr = r.exp();
                    if !hr.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "{CTX}: exp(eta) overflowed finite f64 range for eta = {r}"
                        )));
                    }
                    out.push(hr);
                }
                Ok(out)
            }
            SurvivalGbdtLoss::Aft { .. } => Ok(raw.into_iter().map(|mu| -mu).collect()),
        }
    }

    /// Evaluate weighted Harrell concordance index ($C$-index) of this survival model on
    /// `(x, times, events)` with optional non-negative `weights` in $O(N \log N)$ via a Fenwick tree.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-positive weights, or zero comparable pairs.
    pub fn c_index(
        &self,
        x: MatRef<'_, f64>,
        times: &[f64],
        events: &[bool],
        weights: Option<&[f64]>,
    ) -> SoResult<f64> {
        const CTX: &str = "HistGbdtSurvival::c_index";
        let raw = self.predict_raw(x)?;
        if times.len() != raw.len() {
            return Err(SoError::DimensionMismatch {
                context: format!("{CTX} times"),
                expected: raw.len(),
                actual: times.len(),
            });
        }
        let packed = pack_cox_targets(CTX, times, events)?;
        if let Some(w) = weights {
            if w.len() != raw.len() {
                return Err(SoError::DimensionMismatch {
                    context: format!("{CTX} weights"),
                    expected: raw.len(),
                    actual: w.len(),
                });
            }
            validate_finite_slice("weights", w)?;
        }
        let metric = HarrellCIndexMetric {
            higher_score_is_risk: matches!(self.config.loss, SurvivalGbdtLoss::Cox { .. }),
        };
        let eval = EvalTargets {
            targets: FloatSlice::F64(&packed),
            weights: weights.map(FloatSlice::F64),
            groups: None,
            row_indices: None,
        };
        metric
            .validate_targets(&eval, raw.len())
            .map_err(|e| arbor_err(CTX, e))?;
        let mut scratch = EvalScratch::new();
        metric.prepare_eval_scratch(raw.len(), &mut scratch);
        metric
            .eval_impl(&raw, &eval, &mut scratch)
            .map_err(|e| arbor_err(CTX, e))
    }

    /// Normalized total-gain feature importances (all zeros when no split was retained).
    #[must_use]
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    /// Number of retained boosted trees.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.storage.ensemble().num_trees()
    }

    /// Number of expected input features.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Best boosting iteration count selected.
    #[must_use]
    pub fn best_iteration(&self) -> usize {
        self.best_iteration
    }

    /// Survival objective family used to train this model.
    #[must_use]
    pub fn loss(&self) -> SurvivalGbdtLoss {
        self.config.loss
    }

    /// Hyperparameter configuration used to train this model.
    #[must_use]
    pub fn config(&self) -> &SurvivalGbdtConfig {
        &self.config
    }

    pub(crate) fn ensemble(&self) -> &TreeEnsemble {
        self.storage.ensemble()
    }

    pub(crate) fn shap_channels() -> Vec<ShapChannelScale> {
        vec![ShapChannelScale::IDENTITY]
    }

    pub(crate) fn allow_nan_features(&self) -> bool {
        self.config.allow_nan_features
    }

    pub(crate) fn categorical_mask(&self) -> &[bool] {
        &self.categorical_mask
    }
}

impl Predictable<MatRef<'_, f64>> for HistGbdtSurvival {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        Self::predict(self, *input)
    }
}
