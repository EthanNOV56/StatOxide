//! Shared `arborsum` adapter utilities: zero-copy `MatRef` → `RowBlockView` borrowing,
//! pool-free sequential vs parallel ensemble prediction, `.arbor` binary serde, lossless
//! power-of-two target/weight conditioning, and validated CSR leaf membership storage.

use std::collections::BTreeMap;

use arborsum_core::{
    ArborError, ColMajorView, MAX_POOL_THREADS, RowBlockView, RowMajorView, ThreadPool,
    TreeEnsemble,
};
use arborsum_forest::ForestLeafMembership;
use arborsum_gbdt::GbdtModel;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult};
use so_linalg::{MatRef, pow2_exponent, scale_by_pow2_exp};

use crate::forest::SparseForestWeights;

/// Minimum `rows * trees` prediction work before spawning a multi-thread `arborsum` pool.
pub(crate) const PREDICT_PARALLEL_WORK: usize = 1 << 16;

/// Map a structured `arborsum` failure onto the closest [`SoError`] variant.
pub(crate) fn arbor_err(context: &str, err: ArborError) -> SoError {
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
pub(crate) fn arbor_threads() -> usize {
    if rayon::current_thread_index().is_some() {
        1
    } else {
        rayon::current_num_threads().clamp(1, MAX_POOL_THREADS)
    }
}

/// Borrow either native `MatRef` layout zero-copy, packing only selected rows or
/// unsupported strides into `scratch`.
pub(crate) fn feature_block<'a>(
    context: &str,
    x: MatRef<'a, f64>,
    rows: Option<&[usize]>,
    scratch: &'a mut Vec<f64>,
) -> SoResult<RowBlockView<'a>> {
    let p = x.ncols();
    let n = rows.map_or(x.nrows(), <[usize]>::len);
    let map_error = |e| arbor_err(context, e);
    if rows.is_none() {
        if let Some(data) = x.try_as_row_major_slice() {
            return RowMajorView::try_new(data, n, p)
                .map(RowBlockView::RowMajorF64)
                .map_err(map_error);
        }
        if let Some((data, stride)) = x.try_strided_col_major() {
            return ColMajorView::try_new_strided(data, n, p, stride)
                .map(RowBlockView::ColMajorF64)
                .map_err(map_error);
        }
    }
    scratch.clear();
    scratch.reserve(n * p);
    for j in 0..p {
        if let Some(indices) = rows {
            scratch.extend(indices.iter().map(|&i| x[(i, j)]));
        } else {
            scratch.extend((0..n).map(|i| x[(i, j)]));
        }
    }
    ColMajorView::try_new(scratch, n, p)
        .map(RowBlockView::ColMajorF64)
        .map_err(map_error)
}

/// Evaluate a scalar- or multi-output [`TreeEnsemble`] over `x`, using pool-free sequential
/// `predict_block_seq_into` when work is small or single-threaded (zero `ThreadPool::new(1)`).
pub(crate) fn predict_ensemble_raw(
    context: &str,
    ensemble: &TreeEnsemble,
    x: MatRef<'_, f64>,
    raw_margin: bool,
) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut scratch = Vec::new();
    let block = feature_block(context, x, None, &mut scratch)?;
    let num_outputs = ensemble.num_outputs();
    let work = n
        .saturating_mul(ensemble.num_trees().max(1))
        .saturating_mul(num_outputs.max(1));
    let threads = if work < PREDICT_PARALLEL_WORK {
        1
    } else {
        arbor_threads()
    };
    if threads == 1 {
        let len = n.checked_mul(num_outputs).ok_or_else(|| {
            SoError::InvalidInput(format!("{context}: n_rows * num_outputs overflow"))
        })?;
        let mut out = vec![0.0_f64; len];
        ensemble
            .predict_block_seq_into(block, raw_margin, &mut out)
            .map_err(|e| arbor_err(context, e))?;
        Ok(out)
    } else {
        let pool = ThreadPool::new(threads).map_err(|e| arbor_err(context, e))?;
        ensemble
            .predict_block(block, raw_margin, &pool)
            .map_err(|e| arbor_err(context, e))
    }
}

/// Route every row of `x` through every tree in `ensemble` via zero-copy
/// `FlatTree::visit_leaf_block_seq`, returning `leaves[tree_idx][row_idx]`.
pub(crate) fn route_forest_leaves(
    context: &str,
    ensemble: &TreeEnsemble,
    x: MatRef<'_, f64>,
) -> SoResult<Vec<Vec<u32>>> {
    let n_queries = x.nrows();
    let n_trees = ensemble.num_trees();
    if n_queries == 0 {
        return Ok(vec![Vec::new(); n_trees]);
    }
    let flat_trees = ensemble.flat_trees().ok_or_else(|| {
        SoError::InvalidInput(format!(
            "{context}: tree ensemble is not backed by flat trees"
        ))
    })?;
    let mut scratch = Vec::new();
    let block = feature_block(context, x, None, &mut scratch)?;
    let per_tree: Vec<SoResult<Vec<u32>>> = flat_trees
        .par_iter()
        .map(|tree| {
            let mut lids = vec![0u32; n_queries];
            tree.visit_leaf_block_seq(block, |q, lid| {
                lids[q] = lid;
            })
            .map_err(|e| arbor_err(context, e))?;
            Ok(lids)
        })
        .collect();
    let mut out = Vec::with_capacity(n_trees);
    for res in per_tree {
        out.push(res?);
    }
    Ok(out)
}

/// Exact power-of-two scaling of a non-negative hyperparameter in `f64`, saturating cleanly
/// to `f64::MAX` on overflow instead of producing `+inf` or `NaN`.
#[inline]
pub(crate) fn scale_nonneg_pow2(value: f64, exp: i32) -> f64 {
    if value == 0.0 || exp == 0 {
        return value;
    }
    let scaled = scale_by_pow2_exp(value, exp);
    if scaled.is_finite() { scaled } else { f64::MAX }
}

/// Scale a non-negative hyperparameter by a positive finite multiplier `factor`, preserving exact
/// `0.0` and saturating cleanly to `f64::MAX` on overflow.
#[inline]
pub(crate) fn scale_nonneg_factor(value: f64, factor: f64) -> f64 {
    if value == 0.0 {
        return 0.0;
    }
    let scaled = value * factor;
    if scaled.is_finite() { scaled } else { f64::MAX }
}

/// Per-output-channel affine rescaling rule mapping internal `arborsum-shap` attributions
/// (in conditioned target units) back into user-facing raw-margin units without losing
/// local accuracy (efficiency) or pairwise interaction symmetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ShapChannelScale {
    /// Dyadic exponent `-y_exp` applied to attributions, interactions, and base value (`0` for
    /// dimensionless log-link / classification / survival channels).
    pub(crate) pow2_exp: i32,
    /// Additive location shift `c` applied to `base_value` only (`0.0` for log-link / class / surv).
    pub(crate) shift: f64,
    /// Log-link exponent `k_y` subtracting `(k_y as f64) * LN_2` from `base_value` only.
    pub(crate) log_shift_exp: i32,
}

impl ShapChannelScale {
    pub(crate) const IDENTITY: Self = Self {
        pow2_exp: 0,
        shift: 0.0,
        log_shift_exp: 0,
    };

    #[inline]
    pub(crate) fn from_affine(cond: TargetConditioner) -> Self {
        Self {
            pow2_exp: -cond.y_exp,
            shift: cond.shift,
            log_shift_exp: 0,
        }
    }

    #[inline]
    pub(crate) fn from_log_link(y_exp: i32) -> Self {
        Self {
            pow2_exp: 0,
            shift: 0.0,
            log_shift_exp: y_exp,
        }
    }

    #[inline]
    pub(crate) fn scale_attribution(self, v: f64) -> f64 {
        if self.pow2_exp == 0 {
            v
        } else {
            scale_by_pow2_exp(v, self.pow2_exp)
        }
    }

    #[inline]
    pub(crate) fn scale_base_value(self, raw_base: f64) -> f64 {
        if self.log_shift_exp != 0 {
            raw_base - (self.log_shift_exp as f64) * std::f64::consts::LN_2
        } else if self.pow2_exp == 0 && self.shift == 0.0 {
            raw_base
        } else {
            let cond = TargetConditioner {
                shift: self.shift,
                y_exp: -self.pow2_exp,
            };
            cond.denormalize(raw_base)
        }
    }
}

/// Output of [`condition_weights_pow2`]: power-of-two weight exponent, optional active-row
/// index map (present only when zero-weight rows were dropped), and conditioned positive weights.
pub(crate) struct ConditionedWeights {
    pub(crate) w_exp: i32,
    pub(crate) active_rows: Option<Vec<usize>>,
    pub(crate) weights: Option<Vec<f64>>,
}

/// Compute exact power-of-two weight conditioning exponent `w_exp` and filter strictly
/// positive weights (`wi > 0.0`).
///
/// - `w_exp == 0` whenever the maximum positive weight lies in `[1e-100, 1e100]`.
/// - `active_rows == None` when every row retains positive weight (zero-copy `x`).
pub(crate) fn condition_weights_pow2(
    context: &str,
    weights: Option<&[f64]>,
    n: usize,
) -> SoResult<ConditionedWeights> {
    let Some(w) = weights else {
        return Ok(ConditionedWeights {
            w_exp: 0,
            active_rows: None,
            weights: None,
        });
    };
    let mut w_hi = 0.0_f64;
    let mut has_zero = false;
    for &wi in w {
        if wi > 0.0 {
            w_hi = w_hi.max(wi);
        } else {
            has_zero = true;
        }
    }
    if w_hi <= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: no observations with strictly positive weight remain"
        )));
    }
    let w_exp = if (1e-100..=1e100).contains(&w_hi) {
        0
    } else {
        -pow2_exponent(w_hi)
    };
    if !has_zero && w_exp == 0 {
        return Ok(ConditionedWeights {
            w_exp: 0,
            active_rows: None,
            weights: Some(w.to_vec()),
        });
    }
    let mut rows = Vec::with_capacity(n);
    let mut w_cond = Vec::with_capacity(n);
    for (i, &wi) in w.iter().enumerate() {
        if wi > 0.0 {
            let ws = scale_by_pow2_exp(wi, w_exp);
            if ws > 0.0 {
                rows.push(i);
                w_cond.push(ws);
            }
        }
    }
    if rows.is_empty() {
        return Err(SoError::InvalidInput(format!(
            "{context}: no observations with strictly positive weight remain"
        )));
    }
    let active_rows = if rows.len() == n { None } else { Some(rows) };
    Ok(ConditionedWeights {
        w_exp,
        active_rows,
        weights: Some(w_cond),
    })
}

/// Lossless `f64` shift + power-of-two target conditioner.
///
/// Identity `(shift = 0.0, y_exp = 0)` whenever `max_abs_y in [1e-100, 1e100]` and
/// `max_abs_y <= 1e6 * y_span`. Outside that regime, anchors by the weighted lower median
/// (only when shift cancellation threatens precision) and scales by an exact power of two
/// `2^y_exp` via [`scale_by_pow2_exp`], preserving all 53 significand bits.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct TargetConditioner {
    pub(crate) shift: f64,
    pub(crate) y_exp: i32,
}

impl TargetConditioner {
    /// Exact identity map (`t = y`).
    pub(crate) const IDENTITY: Self = Self {
        shift: 0.0,
        y_exp: 0,
    };

    /// Construct a lossless conditioner for non-empty regression targets `y` and optional
    /// conditioned positive `weights`. Returns `(conditioner, is_constant)`.
    pub(crate) fn from_targets(y: &[f64], weights: Option<&[f64]>) -> (Self, bool) {
        let first = y[0];
        let mut y_min = first;
        let mut y_max = first;
        let mut max_abs_y = first.abs();
        for &v in &y[1..] {
            if v < y_min {
                y_min = v;
            }
            if v > y_max {
                y_max = v;
            }
            let av = v.abs();
            if av > max_abs_y {
                max_abs_y = av;
            }
        }
        if y_min == y_max {
            return (
                Self {
                    shift: first,
                    y_exp: 0,
                },
                true,
            );
        }

        let huge_guard = max_abs_y > 0.25 * f64::MAX;
        let in_normal_range = (1e-100..=1e100).contains(&max_abs_y);
        let needs_shift = if huge_guard {
            let half_span = 0.5 * y_max - 0.5 * y_min;
            0.5 * max_abs_y > 1e6 * half_span
        } else {
            let span = y_max - y_min;
            max_abs_y > 1e6 * span
        };

        if in_normal_range && !needs_shift {
            return (Self::IDENTITY, false);
        }

        if !needs_shift {
            // Pure power-of-two scaling (no shift needed: zero cancellation risk).
            let y_exp = -pow2_exponent(max_abs_y);
            return (Self { shift: 0.0, y_exp }, false);
        }

        // Shift cancellation regime (e.g. `y + 1e13` or `[1e308, 1e308 + 1e295]`):
        // anchor at the weighted lower median so replicated rows match integer weights.
        let shift = weighted_lower_median(y, weights);
        let max_dev = if huge_guard {
            let half_shift = 0.5 * shift;
            let half_dev = y
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max((0.5 * v - half_shift).abs()));
            if half_dev == 0.0 {
                return (Self { shift, y_exp: 0 }, true);
            }
            let dev_exp = pow2_exponent(half_dev) + 1;
            let y_exp = if (-100..=100).contains(&dev_exp) {
                0
            } else {
                -dev_exp
            };
            return (Self { shift, y_exp }, false);
        } else {
            y.iter().fold(0.0_f64, |acc, &v| acc.max((v - shift).abs()))
        };
        if max_dev == 0.0 {
            return (Self { shift, y_exp: 0 }, true);
        }
        let y_exp = if (1e-100..=1e100).contains(&max_dev) {
            0
        } else {
            -pow2_exponent(max_dev)
        };
        (Self { shift, y_exp }, false)
    }

    /// Construct a zero-shift dyadic conditioner for Class C log-link GLMs (`Poisson`, `Tweedie`,
    /// `Gamma`). Identity whenever the weighted training mean lies in `[1e-15, 1e15]`, preventing
    /// `±50` clamp saturation only on extreme scales while preserving 0-ULP LightGBM/XGBoost parity.
    /// Returns `(conditioner, is_constant, y_first)`.
    pub(crate) fn from_positive_log_link(y: &[f64], weights: Option<&[f64]>) -> (Self, bool, f64) {
        let first = y[0];
        let mut is_const = true;
        let mut sum_wy = 0.0_f64;
        let mut sum_w = 0.0_f64;
        for (i, &v) in y.iter().enumerate() {
            if v != first {
                is_const = false;
            }
            let wi = weights.map_or(1.0, |w| w[i]);
            if wi > 0.0 {
                sum_wy += wi * v;
                sum_w += wi;
            }
        }
        let mean_y = if sum_w > 0.0 {
            let m = sum_wy / sum_w;
            if m.is_finite() && m > 0.0 {
                m
            } else {
                // Extreme target sum overflowed `sum_wy`; fall back to max positive target scale.
                y.iter().copied().fold(0.0_f64, f64::max)
            }
        } else {
            first.abs()
        };
        let y_exp = if (1e-15..=1e15).contains(&mean_y) {
            0
        } else if mean_y > 0.0 {
            -pow2_exponent(mean_y)
        } else {
            0
        };
        (Self { shift: 0.0, y_exp }, is_const, first)
    }

    /// Construct a variance-locked conditioner for Class D `NormalNll` (`[mu, log_sigma]`).
    /// Preserves location shift `c` (eliminating Sterbenz cancellation) while locking `y_exp = 0`
    /// whenever `max_i |y_i - c| in [1e-5, 1e5]` so shared scalar regularization has zero
    /// inter-channel distortion.
    pub(crate) fn from_normal_nll(y: &[f64], weights: Option<&[f64]>) -> (Self, bool) {
        let (base, is_const) = Self::from_targets(y, weights);
        if is_const {
            return (
                Self {
                    shift: base.shift,
                    y_exp: 0,
                },
                true,
            );
        }
        let shift = base.shift;
        let max_dev = y.iter().fold(0.0_f64, |acc, &v| {
            let d = (v - shift).abs();
            if d.is_finite() {
                acc.max(d)
            } else {
                acc.max((0.5 * v - 0.5 * shift).abs() * 2.0)
            }
        });
        if max_dev == 0.0 {
            return (Self { shift, y_exp: 0 }, true);
        }
        let y_exp = if (1e-5..=1e5).contains(&max_dev) {
            0
        } else if max_dev.is_finite() {
            -pow2_exponent(max_dev)
        } else {
            base.y_exp
        };
        (Self { shift, y_exp }, false)
    }

    #[inline]
    pub(crate) fn is_identity(self) -> bool {
        self.shift == 0.0 && self.y_exp == 0
    }

    /// Transform a raw target `y` into conditioned `f64` space.
    #[inline]
    pub(crate) fn normalize(self, y: f64) -> f64 {
        if self.is_identity() {
            return y;
        }
        let diff = y - self.shift;
        let scaled = if diff.is_finite() {
            scale_by_pow2_exp(diff, self.y_exp)
        } else {
            scale_by_pow2_exp(y, self.y_exp) - scale_by_pow2_exp(self.shift, self.y_exp)
        };
        scaled.clamp(-f64::MAX, f64::MAX)
    }

    /// Invert a conditioned prediction `raw` back into original target units without
    /// intermediate overflow.
    #[inline]
    pub(crate) fn denormalize(self, raw: f64) -> f64 {
        if self.is_identity() {
            return raw;
        }
        let delta = scale_by_pow2_exp(raw, -self.y_exp);
        if delta.is_finite() {
            self.shift + delta
        } else {
            let half = scale_by_pow2_exp(raw, -self.y_exp - 1);
            (self.shift + half) + half
        }
    }
}

/// Weighted lower median of `y` (exact for positive weights; replicated rows match integer weights).
fn weighted_lower_median(y: &[f64], weights: Option<&[f64]>) -> f64 {
    let mut pairs: Vec<(f64, f64)> = match weights {
        Some(w) => y
            .iter()
            .zip(w.iter())
            .filter(|&(_, &wi)| wi > 0.0)
            .map(|(&v, &wi)| (v, wi))
            .collect(),
        None => y.iter().map(|&v| (v, 1.0)).collect(),
    };
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let half_total = 0.5 * pairs.iter().map(|&(_, wi)| wi).sum::<f64>();
    let mut cum = 0.0_f64;
    for &(v, wi) in &pairs {
        cum += wi;
        if cum >= half_total {
            return v;
        }
    }
    pairs.last().map_or(0.0, |&(v, _)| v)
}

/// Shared serde bridge persisting any [`TreeEnsemble`] as `.arbor` binary bytes
/// (IEEE CRC-32 + full `FlatTree` topological/bounds validation on deserialize).
pub(crate) mod arbor_ensemble_serde {
    use arborsum_core::TreeEnsemble;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(crate) fn serialize<S: Serializer>(
        ensemble: &TreeEnsemble,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        ensemble.to_arbor_bytes().serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<TreeEnsemble, D::Error> {
        let bytes = Vec::<u8>::deserialize(deserializer)?;
        TreeEnsemble::from_arbor_bytes(&bytes).map_err(serde::de::Error::custom)
    }
}

/// Shared serde bridge persisting a boxed [`GbdtModel`] as `.arbor` v3 binary bytes (preserving
/// fitted [`arborsum_core::BinMappers`], config, and [`TreeEnsemble`] without duplication).
pub(crate) mod arbor_gbdt_model_serde {
    use arborsum_gbdt::GbdtModel;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(crate) fn serialize<S: Serializer>(
        model: &GbdtModel,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        model.to_arbor_bytes().serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Box<GbdtModel>, D::Error> {
        let bytes = Vec::<u8>::deserialize(deserializer)?;
        GbdtModel::from_arbor_bytes(&bytes)
            .map(Box::new)
            .map_err(serde::de::Error::custom)
    }
}

/// Single-copy storage for fitted GBDT models (preserving full [`GbdtModel`] with `BinMappers`
/// for `fit_continue`) vs 0-tree constant-target shortcuts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) enum GbdtStorage {
    /// Standard fitted `arborsum-gbdt` model (owns its [`TreeEnsemble`] and [`arborsum_core::BinMappers`]).
    Fitted(#[serde(with = "arbor_gbdt_model_serde")] Box<GbdtModel>),
    /// Zero-tree constant-target shortcut ensemble.
    Constant(#[serde(with = "arbor_ensemble_serde")] TreeEnsemble),
}

impl GbdtStorage {
    #[inline]
    pub(crate) fn ensemble(&self) -> &TreeEnsemble {
        match self {
            Self::Fitted(model) => model.ensemble(),
            Self::Constant(ensemble) => ensemble,
        }
    }

    #[inline]
    pub(crate) fn gbdt_model(&self) -> Option<&GbdtModel> {
        match self {
            Self::Fitted(model) => Some(model.as_ref()),
            Self::Constant(_) => None,
        }
    }
}

/// Compact serializable two-level CSR leaf membership mirrored from
/// [`arborsum_forest::ForestLeafMembership`], with strict deserialization validation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct CsrLeafMembership {
    pub(crate) n_trees: usize,
    pub(crate) n_train_rows: usize,
    pub(crate) tree_leaf_offsets: Vec<usize>,
    pub(crate) leaf_indptr: Vec<usize>,
    pub(crate) train_indices: Vec<u32>,
    pub(crate) leaf_weights: Vec<f64>,
}

impl CsrLeafMembership {
    /// Convert an `arborsum-forest` [`ForestLeafMembership`] into a serializable CSR mirror,
    /// optionally remapping local active-row indices back into original `0..full_n_train` IDs.
    pub(crate) fn from_forest_membership(
        mem: &ForestLeafMembership,
        active_rows: Option<&[usize]>,
        full_n_train: usize,
    ) -> SoResult<Self> {
        let train_indices = match active_rows {
            Some(act) => {
                let mut remapped = Vec::with_capacity(mem.train_indices().len());
                for &local in mem.train_indices() {
                    let orig = *act.get(local as usize).ok_or_else(|| {
                        SoError::InvalidInput(format!(
                            "CsrLeafMembership: local row index {local} out of bounds for {} active rows",
                            act.len()
                        ))
                    })?;
                    let orig_u32 = u32::try_from(orig).map_err(|_| {
                        SoError::InvalidInput(format!(
                            "CsrLeafMembership: training row index {orig} exceeds u32::MAX"
                        ))
                    })?;
                    remapped.push(orig_u32);
                }
                remapped
            }
            None => mem.train_indices().to_vec(),
        };
        Ok(Self {
            n_trees: mem.n_trees(),
            n_train_rows: full_n_train,
            tree_leaf_offsets: mem.tree_leaf_offsets().to_vec(),
            leaf_indptr: mem.leaf_indptr().to_vec(),
            train_indices,
            leaf_weights: mem.leaf_weights().to_vec(),
        })
    }

    /// Validate all structural, index-bound, sorting, and normalization invariants against
    /// `ensemble` (mandatory on untrusted deserialization to guarantee zero OOB panics).
    pub(crate) fn validate(&self, ensemble: &TreeEnsemble) -> Result<(), String> {
        if self.n_trees == 0 || self.n_trees != ensemble.num_trees() {
            return Err(format!(
                "CsrLeafMembership: n_trees ({}) does not match ensemble.num_trees() ({})",
                self.n_trees,
                ensemble.num_trees()
            ));
        }
        if self.tree_leaf_offsets.len() != self.n_trees + 1 {
            return Err(format!(
                "CsrLeafMembership: tree_leaf_offsets.len() ({}) != n_trees + 1 ({})",
                self.tree_leaf_offsets.len(),
                self.n_trees + 1
            ));
        }
        if self.tree_leaf_offsets[0] != 0 {
            return Err(format!(
                "CsrLeafMembership: tree_leaf_offsets[0] must be 0, got {}",
                self.tree_leaf_offsets[0]
            ));
        }
        let flat_trees = ensemble.flat_trees().ok_or_else(|| {
            "CsrLeafMembership: tree ensemble is not backed by flat trees".to_owned()
        })?;
        for (t, tree) in flat_trees.iter().enumerate() {
            let start = self.tree_leaf_offsets[t];
            let end = self.tree_leaf_offsets[t + 1];
            if end < start {
                return Err(format!(
                    "CsrLeafMembership: tree_leaf_offsets not monotone at tree {t} ({start} > {end})"
                ));
            }
            let expected_leaves = tree.num_leaves() as usize;
            if end - start != expected_leaves {
                return Err(format!(
                    "CsrLeafMembership: tree {t} leaf count mismatch (CSR={}, FlatTree={expected_leaves})",
                    end - start
                ));
            }
        }

        let total_leaves = self.tree_leaf_offsets[self.n_trees];
        if self.leaf_indptr.len() != total_leaves + 1 {
            return Err(format!(
                "CsrLeafMembership: leaf_indptr.len() ({}) != total_leaves + 1 ({})",
                self.leaf_indptr.len(),
                total_leaves + 1
            ));
        }
        if self.leaf_indptr[0] != 0 {
            return Err(format!(
                "CsrLeafMembership: leaf_indptr[0] must be 0, got {}",
                self.leaf_indptr[0]
            ));
        }
        if self.train_indices.len() != self.leaf_weights.len() {
            return Err(format!(
                "CsrLeafMembership: train_indices.len() ({}) != leaf_weights.len() ({})",
                self.train_indices.len(),
                self.leaf_weights.len()
            ));
        }
        if self.leaf_indptr[total_leaves] != self.train_indices.len() {
            return Err(format!(
                "CsrLeafMembership: leaf_indptr[total_leaves] ({}) != nnz ({})",
                self.leaf_indptr[total_leaves],
                self.train_indices.len()
            ));
        }

        for g in 0..total_leaves {
            let start = self.leaf_indptr[g];
            let end = self.leaf_indptr[g + 1];
            if end < start || end > self.train_indices.len() {
                return Err(format!(
                    "CsrLeafMembership: invalid leaf_indptr slice {start}..{end} at leaf {g}"
                ));
            }
            if self.n_train_rows > 0 && start == end {
                return Err(format!(
                    "CsrLeafMembership: empty leaf {g} when n_train_rows = {}",
                    self.n_train_rows
                ));
            }
            let mut prev: Option<u32> = None;
            let mut w_sum = 0.0_f64;
            for pos in start..end {
                let idx = self.train_indices[pos];
                if (idx as usize) >= self.n_train_rows {
                    return Err(format!(
                        "CsrLeafMembership: train_indices[{pos}] = {idx} >= n_train_rows ({})",
                        self.n_train_rows
                    ));
                }
                if let Some(p) = prev
                    && idx <= p
                {
                    return Err(format!(
                        "CsrLeafMembership: train_indices not strictly ascending at leaf {g} ({p} >= {idx})"
                    ));
                }
                prev = Some(idx);

                let w = self.leaf_weights[pos];
                if !w.is_finite() || w <= 0.0 {
                    return Err(format!(
                        "CsrLeafMembership: leaf_weights[{pos}] must be finite and > 0, got {w}"
                    ));
                }
                w_sum += w;
            }
            if self.n_train_rows > 0 && (w_sum - 1.0).abs() > 1e-12 {
                return Err(format!(
                    "CsrLeafMembership: leaf {g} weights sum to {w_sum}, expected 1.0"
                ));
            }
        }
        Ok(())
    }

    /// Borrow `(train_indices, leaf_weights)` for `(tree_idx, leaf_id)`.
    #[inline]
    pub(crate) fn leaf_members(&self, tree_idx: usize, leaf_id: u32) -> (&[u32], &[f64]) {
        let g = self.tree_leaf_offsets[tree_idx] + (leaf_id as usize);
        let start = self.leaf_indptr[g];
        let end = self.leaf_indptr[g + 1];
        (
            &self.train_indices[start..end],
            &self.leaf_weights[start..end],
        )
    }

    /// Compute exact sparse normalized observation weights
    /// $\alpha_i(x) = \frac{1}{B} \sum_b w_{b, \ell_b(x), i}$ across `ensemble` by routing
    /// queries via zero-copy `FlatTree::visit_leaf_block_seq`.
    pub(crate) fn compute_sparse_weights(
        &self,
        context: &str,
        ensemble: &TreeEnsemble,
        x_query: MatRef<'_, f64>,
    ) -> SoResult<SparseForestWeights> {
        let n_queries = x_query.nrows();
        let all_leaves = route_forest_leaves(context, ensemble, x_query)?;
        let n_trees = self.n_trees;
        let inv_b = 1.0 / (n_trees as f64);

        let rows: Vec<Vec<(usize, f64)>> = (0..n_queries)
            .into_par_iter()
            .map(|q| {
                let mut acc: BTreeMap<usize, f64> = BTreeMap::new();
                for (t, tree_lids) in all_leaves.iter().enumerate() {
                    let (idxs, ws) = self.leaf_members(t, tree_lids[q]);
                    for (&obs, &w_leaf) in idxs.iter().zip(ws.iter()) {
                        *acc.entry(obs as usize).or_insert(0.0) += w_leaf;
                    }
                }
                acc.into_iter().map(|(i, s)| (i, s * inv_b)).collect()
            })
            .collect();

        Ok(SparseForestWeights {
            n_queries,
            n_train: self.n_train_rows,
            rows,
        })
    }
}
