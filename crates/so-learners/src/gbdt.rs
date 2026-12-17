//! Histogram Gradient Boosted Decision Trees backed by the pure-Rust `arborsum-gbdt` engine.
//!
//! [`HistGbdtRegressor`] and [`HistGbdtClassifier`] are thin adapters over
//! `arborsum_gbdt::GbdtBooster`. All histogram quantization, leaf-wise best-first growth,
//! second-order Newton split search, histogram subtraction, monotone bound propagation,
//! quantile leaf renewal, and tree traversal execute inside `arborsum-core` / `arborsum-gbdt`.
//!
//! The adapter owns only:
//!
//! - strict `f64` input validation (`NaN`/`±inf` rejection, weight and target domains);
//! - the `f64` → `f32` target normalization `t_i = (y_i - a) / s` with a data anchor `a`
//!   (lower median of the training targets) and data scale `s = max_i |y_i - a|`, so that the
//!   `f32` targets handed to `arborsum` are bit-identical under positive rescaling and exact
//!   shifts of `y`, and predictions are mapped back in `f64` as `a + s * f`;
//! - unit-consistent mapping of `reg_alpha`, `min_split_gain`, `min_child_weight`, `reg_lambda`,
//!   and Huber `delta` into normalized target and weight units;
//! - the deterministic early-stopping holdout split and best-iteration selection (including the
//!   zero-tree baseline);
//! - serde persistence of the fitted ensemble through `.arbor` v1 bytes.

use arborsum_core::config::{MAX_LEAF_WISE_DEPTH, MAX_LEAF_WISE_LEAVES};
use arborsum_core::{
    ArborError, BinningConfig, BoostingConfig, ColMajorView, DeterminismConfig, MAX_POOL_THREADS,
    ObjectiveSpec, ParallelismConfig, PostTransform, RegularizationConfig, RowBlockView,
    ThreadPool, TreeEnsemble, TreeGrowthConfig, TreeGrowthPolicy,
};
use arborsum_gbdt::{
    BuiltinMetric, EvalSet, EvalTargets, FitOptions, GbdtBooster, Metric, TrainingMetric,
};
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_non_negative, validate_positive};
use so_linalg::MatRef;
use so_special::expit;

use crate::traits::{ClassifierFactory, Predictor, ProbPredictor, RegressorFactory};
use crate::utils::{
    clip_prob, normalize_importances, validate_binary_targets, validate_predict_x, validate_xyw,
};

/// Minimum `rows * trees` prediction work before spawning a multi-thread `arborsum` pool.
const PREDICT_PARALLEL_WORK: usize = 1 << 16;

/// Positive observation weights inside this closed range are passed to `arborsum` unchanged.
const WEIGHT_PASSTHROUGH_RANGE: (f64, f64) = (1e-18, 1e18);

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

/// Map a structured `arborsum` failure onto the closest [`SoError`] variant.
fn arbor_err(context: &str, err: ArborError) -> SoError {
    match err {
        ArborError::InvalidConfig { field, reason } => {
            SoError::InvalidInput(format!("{context}: invalid `{field}`: {reason}"))
        }
        ArborError::ShapeMismatch {
            context: inner,
            expected,
            actual,
        } => SoError::DimensionMismatch {
            context: format!("{context} ({inner})"),
            expected,
            actual,
        },
        ArborError::InvalidFloat {
            context: inner,
            index,
            value,
        } => SoError::NumericalInstability(format!(
            "{context}: invalid float in {inner} at index {index}: {value}"
        )),
        ArborError::InvalidData {
            context: inner,
            reason,
        } => SoError::InvalidInput(format!("{context} ({inner}): {reason}")),
        ArborError::Io {
            context: inner,
            message,
        } => SoError::InvalidInput(format!("{context} ({inner}): {message}")),
    }
}

/// Thread budget for an `arborsum` pool: `1` inside an outer Rayon worker (no nested
/// oversubscription), otherwise the current Rayon budget.
fn arbor_threads() -> usize {
    if rayon::current_thread_index().is_some() {
        1
    } else {
        rayon::current_num_threads().clamp(1, MAX_POOL_THREADS)
    }
}

/// Exact power of two `2^k` for `k` clamped into the normal binary64 exponent range.
fn pow2(k: i32) -> f64 {
    let biased = (k.clamp(-1022, 1023) + 1023) as u64;
    f64::from_bits(biased << 52)
}

/// Unbiased binary exponent of a finite positive normal or subnormal value.
fn binary_exponent(v: f64) -> i32 {
    let bits = v.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        63 - bits.leading_zeros() as i32 - 1074
    } else {
        biased - 1023
    }
}

/// Scale a validated non-negative hyperparameter `coeff * value * w_factor / grad_unit^power`
/// (with `grad_unit = unit * (2 if doubled else 1)`) without intermediate overflow/underflow
/// or silent `NaN -> 0.0` masking.
fn scale_nonneg_param(
    coeff: f64,
    value: f64,
    w_factor: f64,
    unit: f64,
    doubled: bool,
    power: u8,
) -> f64 {
    if value == 0.0 {
        return 0.0;
    }
    let div2 = if doubled { 0.5 } else { 1.0 };
    let direct = match power {
        0 => {
            let p = coeff * value * w_factor;
            p.is_normal().then_some(p)
        }
        1 => {
            let q1 = value / unit;
            let q2 = q1 * w_factor;
            let q3 = coeff * div2 * q2;
            (q1.is_normal() && q2.is_normal() && q3.is_normal()).then_some(q3)
        }
        _ => {
            let q1 = value / unit;
            let q2 = q1 * w_factor;
            let q3 = q2 / unit;
            let q4 = coeff * div2 * div2 * q3;
            (q1.is_normal() && q2.is_normal() && q3.is_normal() && q4.is_normal()).then_some(q4)
        }
    };
    if let Some(v) = direct {
        return v;
    }
    let ln_unit = unit.ln() + if doubled { std::f64::consts::LN_2 } else { 0.0 };
    let ln_val = coeff.ln() + value.ln() + w_factor.ln() - f64::from(power) * ln_unit;
    if ln_val >= f64::MAX.ln() {
        f64::MAX
    } else if ln_val < -745.0 {
        0.0
    } else {
        ln_val.exp().min(f64::MAX)
    }
}

/// Gather `values[rows]` (or clone `values` when `rows` is `None`).
fn gather<T: Copy>(values: &[T], rows: Option<&[usize]>) -> Vec<T> {
    match rows {
        Some(r) => r.iter().map(|&i| values[i]).collect(),
        None => values.to_vec(),
    }
}

/// Pack `x[rows, :]` into a contiguous column-major `f64` buffer for [`ColMajorView`].
fn pack_col_major(x: MatRef<'_, f64>, rows: Option<&[usize]>) -> Vec<f64> {
    let p = x.ncols();
    match rows {
        Some(r) => {
            let mut out = Vec::with_capacity(r.len() * p);
            for j in 0..p {
                out.extend(r.iter().map(|&i| x[(i, j)]));
            }
            out
        }
        None => {
            let n = x.nrows();
            let mut out = Vec::with_capacity(n * p);
            for j in 0..p {
                match x.col(j).try_as_col_major() {
                    Some(col) => out.extend_from_slice(col.as_slice()),
                    None => out.extend((0..n).map(|i| x[(i, j)])),
                }
            }
            out
        }
    }
}

/// Exact affine target normalization `t = (y - shift) / s`, where `s = unit_scale` normally
/// and `s = 2 * unit_scale` (`pre_halved = true`) when `max_i |y_i| > 1e307` so differences
/// never overflow binary64 while subnormal targets stay unhalved and exact.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct TargetScale {
    shift: f64,
    unit_scale: f64,
    pre_halved: bool,
}

impl TargetScale {
    /// Identity map (`t = y`), used for binary classification targets in `[0, 1]`.
    const IDENTITY: Self = Self {
        shift: 0.0,
        unit_scale: 1.0,
        pre_halved: false,
    };

    /// Anchor at the weighted lower median of the positive-weight training targets (the
    /// smallest `y` whose cumulative equilibrated weight reaches half the total) and scale by
    /// their maximum absolute deviation, so integer weights and replicated rows yield identical
    /// normalizations without cumulative-weight overflow.
    fn from_targets(y: &[f64], weights: Option<&[f32]>) -> Self {
        let mut pairs: Vec<(f64, f64)> = match weights {
            Some(w) => y
                .iter()
                .zip(w.iter())
                .filter(|&(_, &wi)| wi > 0.0)
                .map(|(&v, &wi)| (v, f64::from(wi)))
                .collect(),
            None => y.iter().map(|&v| (v, 1.0)).collect(),
        };
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let half_total = 0.5 * pairs.iter().map(|&(_, wi)| wi).sum::<f64>();
        let mut cum = 0.0_f64;
        let mut shift = pairs.last().map_or(0.0, |&(v, _)| v);
        for &(v, wi) in &pairs {
            cum += wi;
            if cum >= half_total {
                shift = v;
                break;
            }
        }
        let max_abs = pairs.iter().fold(0.0_f64, |acc, &(v, _)| acc.max(v.abs()));
        let pre_halved = max_abs > 1.0e307;
        let unit_scale = if pre_halved {
            let half_shift = 0.5 * shift;
            pairs.iter().fold(0.0_f64, |acc, &(v, _)| {
                acc.max((0.5 * v - half_shift).abs())
            })
        } else {
            pairs
                .iter()
                .fold(0.0_f64, |acc, &(v, _)| acc.max((v - shift).abs()))
        };
        Self {
            shift,
            unit_scale,
            pre_halved,
        }
    }

    /// Normalized `f32` target (extreme holdout targets outside the training span are clamped to
    /// the finite `f32` range).
    #[inline]
    fn normalize(self, y: f64) -> f32 {
        let t = if self.pre_halved {
            (0.5 * y - 0.5 * self.shift) / self.unit_scale
        } else {
            let diff = y - self.shift;
            if diff.is_finite() {
                diff / self.unit_scale
            } else {
                (0.5 * y - 0.5 * self.shift) / (0.5 * self.unit_scale)
            }
        };
        t.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
    }

    #[inline]
    fn denormalize(self, raw: f64) -> f64 {
        if self.pre_halved {
            let d = raw * self.unit_scale;
            (self.shift + d) + d
        } else {
            self.shift + raw * self.unit_scale
        }
    }
}

/// Scaling factor `c` applied to observation weights before the `f32` cast (`1.0` when every
/// positive weight already lies inside [`WEIGHT_PASSTHROUGH_RANGE`], exact `1 / hi` for uniform
/// extreme weights, and an exact power of two otherwise).
fn weight_factor(w: &[f64]) -> f64 {
    let (mut lo, mut hi) = (f64::INFINITY, 0.0_f64);
    for &v in w.iter().filter(|&&v| v > 0.0) {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if hi == 0.0 || (lo >= WEIGHT_PASSTHROUGH_RANGE.0 && hi <= WEIGHT_PASSTHROUGH_RANGE.1) {
        1.0
    } else if lo == hi {
        let inv = 1.0 / hi;
        if inv.is_finite() && inv > 0.0 {
            inv
        } else {
            pow2(-binary_exponent(hi))
        }
    } else {
        pow2(-binary_exponent(hi))
    }
}

/// Build the validated `arborsum` configuration in normalized target and weight units.
fn boosting_config(
    config: &GbdtConfig,
    scale: TargetScale,
    w_factor: f64,
    n_train: usize,
    threads: usize,
    early_stopping: bool,
) -> SoResult<(BoostingConfig, ObjectiveSpec)> {
    const CTX: &str = "HistGbdt::fit";
    let (objective, grad_unit, grad_doubled) = match config.loss {
        GbdtLoss::Squared => (ObjectiveSpec::L2, scale.unit_scale, scale.pre_halved),
        GbdtLoss::LogLoss => (ObjectiveSpec::BinaryLogLoss, 1.0, false),
        GbdtLoss::Huber { delta } => {
            let delta_n =
                scale_nonneg_param(1.0, delta, 1.0, scale.unit_scale, scale.pre_halved, 1);
            if delta_n <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{CTX}: Huber delta {delta} underflows relative to the target scale"
                )));
            }
            (
                ObjectiveSpec::Huber { delta: delta_n },
                scale.unit_scale,
                scale.pre_halved,
            )
        }
        GbdtLoss::Quantile { tau } => (ObjectiveSpec::Quantile { alpha: tau }, 1.0, false),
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
    // Split-stage units: gradients scale with `grad_unit`, Hessians and weights with `w_factor`;
    // `arborsum` gains are `-2 * delta_obj`, hence the factor `2` on `min_split_gain`.
    let mut min_split_gain = scale_nonneg_param(
        2.0,
        config.min_split_gain,
        w_factor,
        grad_unit,
        grad_doubled,
        2,
    );
    let policy = if config.max_depth == 0 {
        // Root-only stumps: arborsum requires `max_depth >= 1`, so forbid every split instead.
        min_split_gain = f64::MAX;
        TreeGrowthPolicy::LeafWise {
            num_leaves,
            max_depth: Some(1),
        }
    } else {
        TreeGrowthPolicy::LeafWise {
            num_leaves,
            max_depth: u32::try_from(config.max_depth)
                .ok()
                .filter(|&d| d <= MAX_LEAF_WISE_DEPTH),
        }
    };
    let growth = TreeGrowthConfig::new()
        .with_policy(policy)
        .with_min_child_samples(u32::try_from(config.min_child_samples).unwrap_or(u32::MAX))
        .with_min_child_weight(scale_nonneg_param(
            1.0,
            config.min_child_weight,
            w_factor,
            1.0,
            false,
            0,
        ))
        .with_min_split_gain(min_split_gain);
    let regularization = RegularizationConfig::new()
        .with_reg_alpha(scale_nonneg_param(
            1.0,
            config.reg_alpha,
            w_factor,
            grad_unit,
            grad_doubled,
            1,
        ))
        .with_reg_lambda(scale_nonneg_param(
            1.0,
            config.reg_lambda,
            w_factor,
            1.0,
            false,
            0,
        ));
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

    let cfg = BoostingConfig::default()
        .with_objective(objective)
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
        .with_early_stopping_rounds(early_stopping_rounds);
    Ok((cfg, objective))
}

/// Smallest tree count `k` (`0` = init score only) minimizing the holdout loss, using the
/// relative improvement tolerance `64 * EPS * |best|` and `patience` stale rounds.
fn select_best_tree_count(baseline: f64, history: &[TrainingMetric], patience: usize) -> usize {
    let mut best = baseline;
    let mut best_k = 0usize;
    let mut stale = 0usize;
    for (i, m) in history.iter().enumerate() {
        let tol = 64.0 * f64::EPSILON * best.abs();
        if m.loss < best - tol {
            best = m.loss;
            best_k = i + 1;
            stale = 0;
        } else {
            stale += 1;
            if stale >= patience {
                break;
            }
        }
    }
    best_k
}

/// Normalized total split-gain importances over every tree in `ensemble`.
fn gain_importances(ensemble: &TreeEnsemble, n_features: usize) -> Vec<f64> {
    let mut imp = vec![0.0_f64; n_features];
    for tree in ensemble.trees() {
        if let Some(stats) = tree.stats() {
            for (node, stat) in tree.nodes().iter().zip(stats.iter()) {
                if !node.is_leaf()
                    && let Some(slot) = imp.get_mut(node.feature as usize)
                {
                    *slot += stat.split_gain.max(0.0);
                }
            }
        }
    }
    normalize_importances(&mut imp);
    imp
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

/// Serde bridge persisting a [`TreeEnsemble`] as `.arbor` v1 bytes.
mod arbor_bytes {
    use arborsum_core::TreeEnsemble;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(
        ensemble: &TreeEnsemble,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        ensemble.to_arbor_bytes().serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<TreeEnsemble, D::Error> {
        let bytes = Vec::<u8>::deserialize(deserializer)?;
        TreeEnsemble::from_arbor_bytes(&bytes).map_err(serde::de::Error::custom)
    }
}

/// Fitted boosted ensemble shared by the regressor and the classifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GbdtEnsembleCore {
    n_features: usize,
    /// Kept trees (truncated to the selected best iteration) with raw (identity) margins in
    /// normalized target units.
    #[serde(with = "arbor_bytes")]
    ensemble: TreeEnsemble,
    scale: TargetScale,
    feature_importances: Vec<f64>,
    best_iteration: usize,
    config: GbdtConfig,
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

        // Equilibrate weights upfront and drop zero-weight (or `f32`-underflowed-weight) rows so
        // holdout splitting, normalization, binning, and `min_child_samples` operate strictly on
        // positive-weight observations.
        let (w_factor, active_rows, active_w_f32): (f64, Option<Vec<usize>>, Option<Vec<f32>>) =
            match weights {
                Some(w) => {
                    let factor = weight_factor(w);
                    let mut rows = Vec::with_capacity(n);
                    let mut wf = Vec::with_capacity(n);
                    for (i, &wi) in w.iter().enumerate() {
                        let scaled = (wi * factor) as f32;
                        if scaled > 0.0 {
                            rows.push(i);
                            wf.push(scaled);
                        }
                    }
                    if rows.is_empty() {
                        return Err(SoError::InvalidInput(format!(
                            "{CTX}: no observation retains positive weight after f32 equilibration"
                        )));
                    }
                    let subset = if rows.len() == n { None } else { Some(rows) };
                    (factor, subset, Some(wf))
                }
                None => (1.0, None, None),
            };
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
        let w_tr_f32 = active_w_f32.as_deref().map(|wf| gather(wf, tr_local_ref));

        let scale = if for_classification {
            TargetScale::IDENTITY
        } else {
            TargetScale::from_targets(&y_tr, w_tr_f32.as_deref())
        };
        if scale.unit_scale == 0.0 {
            // Constant regression targets: the exact fit is the constant `shift`.
            let ensemble = TreeEnsemble::try_empty(p, vec![0.0], PostTransform::Identity)
                .map_err(|e| arbor_err(CTX, e))?;
            return Ok(Self {
                n_features: p,
                ensemble,
                scale,
                feature_importances: vec![0.0; p],
                best_iteration: 0,
                config: config.clone(),
            });
        }

        let threads = arbor_threads();
        let (boost_cfg, objective) =
            boosting_config(config, scale, w_factor, n_tr, threads, has_val)?;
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

        let x_tr = pack_col_major(x, x_tr_rows.as_deref());
        let t_tr: Vec<f32> = y_tr.iter().map(|&v| scale.normalize(v)).collect();

        let x_val = pack_col_major(x, Some(&x_val_rows));
        let t_val: Vec<f32> = val_local
            .iter()
            .map(|&k| scale.normalize(y_active[k]))
            .collect();
        let w_val_f32 = active_w_f32
            .as_deref()
            .map(|wf| gather(wf, Some(&val_local)));

        let train_view = ColMajorView::try_new(&x_tr, n_tr, p).map_err(|e| arbor_err(CTX, e))?;
        let mut options = FitOptions::new();
        if let Some(w) = w_tr_f32.as_deref() {
            options = options.with_sample_weight(w);
        }
        if has_val {
            let val_view =
                ColMajorView::try_new(&x_val, val_local.len(), p).map_err(|e| arbor_err(CTX, e))?;
            let mut eval_set = EvalSet::from_block(RowBlockView::ColMajorF64(val_view), &t_val);
            if let Some(w) = w_val_f32.as_deref() {
                eval_set = eval_set.with_sample_weight(w);
            }
            options = options.with_eval_set(eval_set);
        }
        let model = booster
            .fit_block_with_pool(RowBlockView::ColMajorF64(train_view), &t_tr, options, &pool)
            .map_err(|e| arbor_err(CTX, e))?;

        let fitted = model.ensemble();
        let base = fitted.base_scores().first().copied().ok_or_else(|| {
            SoError::NumericalInstability(format!("{CTX}: fitted ensemble has no base score"))
        })?;
        let all_trees = fitted.trees();
        let kept = if has_val {
            let metric =
                BuiltinMetric::default_for_objective(&objective).map_err(|e| arbor_err(CTX, e))?;
            let mut targets = EvalTargets::new(&t_val);
            if let Some(w) = w_val_f32.as_deref() {
                targets = targets.with_weights(w);
            }
            let baseline = metric
                .evaluate(&vec![base; val_local.len()], &targets, &pool)
                .map_err(|e| arbor_err(CTX, e))?;
            let patience = config.early_stopping_rounds.unwrap_or(usize::MAX);
            select_best_tree_count(baseline, model.eval_metrics(), patience).min(all_trees.len())
        } else {
            all_trees.len()
        };
        let ensemble = TreeEnsemble::try_new(
            p,
            vec![base],
            PostTransform::Identity,
            all_trees[..kept].to_vec(),
        )
        .map_err(|e| arbor_err(CTX, e))?;
        let feature_importances = gain_importances(&ensemble, p);

        Ok(Self {
            n_features: p,
            ensemble,
            scale,
            feature_importances,
            best_iteration: kept,
            config: config.clone(),
        })
    }

    fn predict_raw(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        const CTX: &str = "HistGbdt::predict";
        let n = x.nrows();
        if n == 0 {
            return Ok(Vec::new());
        }
        let data = pack_col_major(x, None);
        let view =
            ColMajorView::try_new(&data, n, self.n_features).map_err(|e| arbor_err(CTX, e))?;
        let work = n.saturating_mul(self.ensemble.num_trees().max(1));
        let threads = if work < PREDICT_PARALLEL_WORK {
            1
        } else {
            arbor_threads()
        };
        let pool = ThreadPool::new(threads).map_err(|e| arbor_err(CTX, e))?;
        let raw = self
            .ensemble
            .predict_block(RowBlockView::ColMajorF64(view), true, &pool)
            .map_err(|e| arbor_err(CTX, e))?;
        let mut preds = Vec::with_capacity(raw.len());
        for r in raw {
            let pred = self.scale.denormalize(r);
            if !pred.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "{CTX}: prediction overflowed finite f64 range"
                )));
            }
            preds.push(pred);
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
