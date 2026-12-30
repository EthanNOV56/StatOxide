//! Distribution-free finite-sample conformal prediction for regression, classification,
//! covariate shift, time series, predictive distributions, and risk-controlling sets.
//!
//! - [`split_conformal_regression`]: Inductive split conformal intervals with exact
//!   $\lceil (n + 1)(1 - \alpha) \rceil$ finite-sample quantile calibration (Lei et al. 2018).
//! - [`cqr_intervals`]: Conformalized Quantile Regression (Romano, Patterson & Candès 2019).
//! - [`jackknife_plus_intervals`]: Out-of-fold Jackknife+ intervals guaranteeing
//!   $\ge 1 - 2\alpha$ coverage without data splitting (Barber et al. 2021).
//! - [`cv_plus_intervals`]: $K$-fold Cross-Validation+ intervals (Barber et al. 2021).
//! - [`jackknife_plus_after_bootstrap`]: Jackknife+-after-Bootstrap (Kim, Xu & Barber 2020).
//! - [`adaptive_prediction_sets`]: Multi-class Adaptive Prediction Sets (APS, Romano et al. 2020).
//! - [`raps_prediction_sets`]: Regularized Adaptive Prediction Sets (RAPS, Angelopoulos et al. 2021).
//! - [`mondrian_conformal_regression`] and [`mondrian_aps`]: Group-conditional Mondrian calibration.
//! - [`weighted_conformal_regression`]: Covariate-shift weighted conformal intervals with
//!   exact $+\infty$ point-mass calibration (Tibshirani et al. 2019).
//! - [`enbpi_intervals`]: Ensemble Batch Prediction Intervals for time series (Xu & Xie 2021).
//! - [`aci_conformal`]: Adaptive Conformal Inference (Gibbs & Candès 2021) and AgACI
//!   (Zaffran et al. 2022) with Bernstein Online Aggregation.
//! - [`conformal_predictive_system`]: Split Conformal Predictive Systems (Vovk et al. 2019).
//! - [`rcps_threshold`]: Risk-Controlling Prediction Sets (Bates et al. 2021) via
//!   Hoeffding–Bentkus and Waudby-Smith–Ramdas hedged betting upper confidence bounds.

use std::collections::{BTreeMap, VecDeque};
use std::f64::consts::E;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng};
use so_linalg::{Mat, MatRef, validate_finite_mat};
use so_optim::brent_root;
use so_special::{NeumaierSum, betainc, logsumexp, xlogy};

use crate::descriptive::{validate_alpha, validate_non_empty_finite, validate_same_len_finite};

/// Regression prediction intervals returned by [`split_conformal_regression`],
/// [`cqr_intervals`], and [`jackknife_plus_intervals`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConformalIntervals {
    /// Lower interval endpoints for each test observation.
    pub lower: Vec<f64>,
    /// Upper interval endpoints for each test observation.
    pub upper: Vec<f64>,
    /// Global finite-sample calibration quantile $\hat{q}$ (`None` for per-point Jackknife+).
    pub quantile: Option<f64>,
    /// Target miscoverage level $\alpha \in (0, 1)$ (nominal coverage $1 - \alpha$).
    pub alpha: f64,
}

impl ConformalIntervals {
    /// Number of test prediction intervals.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lower.len()
    }

    /// Returns `true` if there are no intervals.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lower.is_empty()
    }

    /// Mean interval width $\frac{1}{m}\sum_{j=1}^m (\mathrm{upper}_j - \mathrm{lower}_j)$.
    #[must_use]
    pub fn mean_width(&self) -> f64 {
        if self.lower.is_empty() {
            return 0.0;
        }
        let total: f64 = self
            .lower
            .iter()
            .zip(self.upper.iter())
            .map(|(&lo, &hi)| hi - lo)
            .sum();
        total / (self.lower.len() as f64)
    }

    /// Empirical coverage fraction $\frac{1}{m}\sum_{j=1}^m \mathbf{1}\{y_j \in [\mathrm{lower}_j, \mathrm{upper}_j]\}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `y_true.len() != self.len()`.
    pub fn coverage(&self, y_true: &[f64]) -> SoResult<f64> {
        if y_true.len() != self.lower.len() {
            return Err(SoError::DimensionMismatch {
                context: "ConformalIntervals::coverage".to_owned(),
                expected: self.lower.len(),
                actual: y_true.len(),
            });
        }
        if y_true.is_empty() {
            return Ok(0.0);
        }
        let covered = self
            .lower
            .iter()
            .zip(self.upper.iter())
            .zip(y_true.iter())
            .filter(|&((&lo, &hi), &y)| y >= lo && y <= hi)
            .count();
        Ok((covered as f64) / (y_true.len() as f64))
    }
}

/// Multi-class conformal prediction sets returned by [`adaptive_prediction_sets`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApsResult {
    /// Predicted label sets (0-based class indices ordered by descending model probability).
    pub sets: Vec<Vec<usize>>,
    /// Finite-sample APS nonconformity quantile $\hat{q}$.
    pub quantile: f64,
    /// Target miscoverage level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Whether randomized tie/boundary smoothing was applied.
    pub randomized: bool,
}

impl ApsResult {
    /// Average cardinality $\frac{1}{m}\sum_{j=1}^m |C(X_j)|$ across test points.
    #[must_use]
    pub fn mean_set_size(&self) -> f64 {
        if self.sets.is_empty() {
            return 0.0;
        }
        let total: usize = self.sets.iter().map(Vec::len).sum();
        (total as f64) / (self.sets.len() as f64)
    }

    /// Empirical coverage fraction $\frac{1}{m}\sum_{j=1}^m \mathbf{1}\{y_j \in C(X_j)\}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `y_true.len() != self.sets.len()`.
    pub fn coverage(&self, y_true: &[usize]) -> SoResult<f64> {
        if y_true.len() != self.sets.len() {
            return Err(SoError::DimensionMismatch {
                context: "ApsResult::coverage".to_owned(),
                expected: self.sets.len(),
                actual: y_true.len(),
            });
        }
        if y_true.is_empty() {
            return Ok(0.0);
        }
        let covered = self
            .sets
            .iter()
            .zip(y_true.iter())
            .filter(|(set, y)| set.contains(y))
            .count();
        Ok((covered as f64) / (y_true.len() as f64))
    }
}

/// Finite-sample exact conformal upper quantile: $\lceil (n + 1)(1 - \alpha) \rceil$-th
/// smallest score in `scores`, or `f64::INFINITY` if $\lceil (n + 1)(1 - \alpha) \rceil > n$.
fn finite_sample_conformal_quantile(scores: &mut [f64], alpha: f64) -> f64 {
    let n = scores.len();
    let raw = ((n + 1) as f64) * (1.0 - alpha);
    let k = ((raw - 1e-12 * raw).ceil().max(1.0)) as usize;
    if k > n {
        return f64::INFINITY;
    }
    scores.sort_unstable_by(f64::total_cmp);
    scores[k - 1]
}

/// Split conformal regression intervals with exact finite-sample marginal coverage
/// $P(Y_{\mathrm{test}} \in [\hat{y} - \hat{q}, \hat{y} + \hat{q}]) \ge 1 - \alpha$
/// under exchangeability (Lei et al. 2018).
///
/// Calibration nonconformity scores are $s_i = |y_i - \hat{y}_i|$, calibrated at order
/// statistic $k = \lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil$ (returning $(-\infty, +\infty)$
/// when $k > n_{\mathrm{cal}}$ so the finite-sample theorem holds unconditionally).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `cal_y.len() != cal_pred.len()`,
/// [`SoError::InsufficientObservations`] if calibration or test slices are empty,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if
/// `alpha` lies outside `(0, 1)`.
pub fn split_conformal_regression(
    cal_y: &[f64],
    cal_pred: &[f64],
    test_pred: &[f64],
    alpha: f64,
) -> SoResult<ConformalIntervals> {
    validate_same_len_finite(
        "split_conformal_regression calibration",
        "cal_y",
        cal_y,
        "cal_pred",
        cal_pred,
        1,
    )?;
    validate_non_empty_finite("test_pred", test_pred)?;
    validate_alpha("alpha", alpha)?;

    let mut scores: Vec<f64> = cal_y
        .iter()
        .zip(cal_pred.iter())
        .map(|(&y, &yh)| (y - yh).abs())
        .collect();
    let q = finite_sample_conformal_quantile(&mut scores, alpha);

    let lower: Vec<f64> = test_pred.iter().map(|&yh| yh - q).collect();
    let upper: Vec<f64> = test_pred.iter().map(|&yh| yh + q).collect();

    Ok(ConformalIntervals {
        lower,
        upper,
        quantile: Some(q),
        alpha,
    })
}

/// Conformalized Quantile Regression (CQR, Romano, Patterson & Candès 2019).
///
/// Calibrates signed nonconformity scores $E_i = \max(\hat{q}_{\mathrm{lo}}(X_i) - Y_i,\ Y_i - \hat{q}_{\mathrm{hi}}(X_i))$
/// at exact level $\lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil$ and outputs adaptive-width
/// heteroskedastic prediction intervals $[\hat{q}_{\mathrm{lo}}(X_{\mathrm{test}}) - \hat{q},\ \hat{q}_{\mathrm{hi}}(X_{\mathrm{test}}) + \hat{q}]$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] on mismatched calibration or test lengths,
/// [`SoError::InsufficientObservations`] if calibration or test sets are empty,
/// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`] if
/// `alpha` lies outside `(0, 1)`.
pub fn cqr_intervals(
    cal_y: &[f64],
    cal_q_lo: &[f64],
    cal_q_hi: &[f64],
    test_q_lo: &[f64],
    test_q_hi: &[f64],
    alpha: f64,
) -> SoResult<ConformalIntervals> {
    validate_same_len_finite(
        "cqr_intervals cal_y vs cal_q_lo",
        "cal_y",
        cal_y,
        "cal_q_lo",
        cal_q_lo,
        1,
    )?;
    validate_same_len_finite(
        "cqr_intervals cal_y vs cal_q_hi",
        "cal_y",
        cal_y,
        "cal_q_hi",
        cal_q_hi,
        1,
    )?;
    validate_same_len_finite(
        "cqr_intervals test_q_lo vs test_q_hi",
        "test_q_lo",
        test_q_lo,
        "test_q_hi",
        test_q_hi,
        1,
    )?;
    validate_alpha("alpha", alpha)?;

    let mut scores: Vec<f64> = cal_y
        .iter()
        .zip(cal_q_lo.iter())
        .zip(cal_q_hi.iter())
        .map(|((&y, &lo), &hi)| (lo - y).max(y - hi))
        .collect();
    let q = finite_sample_conformal_quantile(&mut scores, alpha);

    let lower: Vec<f64> = test_q_lo.iter().map(|&lo| lo - q).collect();
    let upper: Vec<f64> = test_q_hi.iter().map(|&hi| hi + q).collect();

    Ok(ConformalIntervals {
        lower,
        upper,
        quantile: Some(q),
        alpha,
    })
}

/// Jackknife+ distribution-free prediction intervals (Barber, Candès, Ramdas & Tibshirani 2021).
///
/// Given leave-one-out absolute training residuals `loo_residuals` ($R_i^{\mathrm{LOO}} = |Y_i - \hat{\mu}_{-i}(X_i)| \ge 0$,
/// length $n$) and the $m \times n$ matrix `loo_test_preds` whose entry `(j, i)` is
/// $\hat{\mu}_{-i}(X_{\mathrm{test}, j})$, computes for each test point $j$:
/// $$\left[q_{n,\alpha}^-\{\hat{\mu}_{-i}(X_{\mathrm{test},j}) - R_i^{\mathrm{LOO}}\},\ q_{n,\alpha}^+\{\hat{\mu}_{-i}(X_{\mathrm{test},j}) + R_i^{\mathrm{LOO}}\}\right],$$
/// guaranteeing finite-sample coverage $\ge 1 - 2\alpha$ without holding out a calibration split.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `loo_residuals` is empty or
/// `loo_test_preds.nrows() == 0`, [`SoError::DimensionMismatch`] if
/// `loo_test_preds.ncols() != loo_residuals.len()`, [`SoError::InvalidInput`] if any
/// residual is negative or `alpha` lies outside `(0, 1)`, or [`SoError::NonFiniteInput`]
/// on non-finite values.
pub fn jackknife_plus_intervals(
    loo_residuals: &[f64],
    loo_test_preds: MatRef<'_, f64>,
    alpha: f64,
) -> SoResult<ConformalIntervals> {
    validate_non_empty_finite("loo_residuals", loo_residuals)?;
    validate_alpha("alpha", alpha)?;
    for (idx, &r) in loo_residuals.iter().enumerate() {
        if r < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "jackknife_plus_intervals: residual at index {idx} must be non-negative, got {r}"
            )));
        }
    }

    let n = loo_residuals.len();
    let m = loo_test_preds.nrows();
    if m == 0 {
        return Err(SoError::InsufficientObservations {
            context: "jackknife_plus_intervals test points".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if loo_test_preds.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: "jackknife_plus_intervals loo_test_preds columns".to_owned(),
            expected: n,
            actual: loo_test_preds.ncols(),
        });
    }
    validate_finite_mat("loo_test_preds", loo_test_preds)?;

    let raw_lo = alpha * ((n + 1) as f64);
    let k_lo = (raw_lo + 1e-12 * raw_lo).floor() as usize; // 1-based; 0 => -inf
    let raw_hi = (1.0 - alpha) * ((n + 1) as f64);
    let k_hi = ((raw_hi - 1e-12 * raw_hi).ceil().max(1.0)) as usize; // 1-based; > n => +inf

    let mut lower = Vec::with_capacity(m);
    let mut upper = Vec::with_capacity(m);
    let mut lo_buf = vec![0.0_f64; n];
    let mut hi_buf = vec![0.0_f64; n];

    for j in 0..m {
        for (i, &ri) in loo_residuals.iter().enumerate() {
            let pred = loo_test_preds[(j, i)];
            lo_buf[i] = pred - ri;
            hi_buf[i] = pred + ri;
        }
        let lo_val = if k_lo == 0 {
            f64::NEG_INFINITY
        } else {
            lo_buf.sort_unstable_by(f64::total_cmp);
            lo_buf[(k_lo - 1).min(n - 1)]
        };
        let hi_val = if k_hi > n {
            f64::INFINITY
        } else {
            hi_buf.sort_unstable_by(f64::total_cmp);
            hi_buf[k_hi - 1]
        };
        lower.push(lo_val);
        upper.push(hi_val);
    }

    Ok(ConformalIntervals {
        lower,
        upper,
        quantile: None,
        alpha,
    })
}

/// Sort class indices `0..k` descending by row `row_idx` probabilities (deterministic tie-break).
fn sorted_class_order(probs: MatRef<'_, f64>, row_idx: usize) -> Vec<usize> {
    let k = probs.ncols();
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| {
        probs[(row_idx, b)]
            .total_cmp(&probs[(row_idx, a)])
            .then_with(|| a.cmp(&b))
    });
    order
}

/// Adaptive Prediction Sets (APS, Romano, Sesia & Candès 2020) for multi-class classification.
///
/// - When `randomized == false`: non-randomized conservative APS with exact coverage $\ge 1 - \alpha$.
/// - When `randomized == true`: randomized boundary smoothing using an explicit deterministic
///   [`SoRng`], achieving exact finite-sample coverage in $[1 - \alpha,\ 1 - \alpha + \frac{1}{n+1})$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if calibration/test rows are empty or
/// `num_classes < 2`, [`SoError::DimensionMismatch`] if row/column dimensions mismatch,
/// [`SoError::InvalidInput`] if any probability is negative, any label is out of range,
/// `alpha` is outside `(0, 1)`, or `randomized == true` with `rng.is_none()`, or
/// [`SoError::NonFiniteInput`] on non-finite probabilities.
pub fn adaptive_prediction_sets(
    cal_probs: MatRef<'_, f64>,
    cal_labels: &[usize],
    test_probs: MatRef<'_, f64>,
    alpha: f64,
    randomized: bool,
    mut rng: Option<&mut SoRng>,
) -> SoResult<ApsResult> {
    validate_alpha("alpha", alpha)?;
    let n_cal = cal_probs.nrows();
    let k = cal_probs.ncols();
    let n_test = test_probs.nrows();
    if n_cal == 0 {
        return Err(SoError::InsufficientObservations {
            context: "adaptive_prediction_sets calibration".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if n_test == 0 {
        return Err(SoError::InsufficientObservations {
            context: "adaptive_prediction_sets test".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if k < 2 {
        return Err(SoError::InvalidInput(format!(
            "adaptive_prediction_sets requires at least 2 classes, got {k}"
        )));
    }
    if cal_labels.len() != n_cal {
        return Err(SoError::DimensionMismatch {
            context: "adaptive_prediction_sets cal_labels".to_owned(),
            expected: n_cal,
            actual: cal_labels.len(),
        });
    }
    if test_probs.ncols() != k {
        return Err(SoError::DimensionMismatch {
            context: "adaptive_prediction_sets test_probs columns".to_owned(),
            expected: k,
            actual: test_probs.ncols(),
        });
    }
    validate_finite_mat("cal_probs", cal_probs)?;
    validate_finite_mat("test_probs", test_probs)?;

    for i in 0..n_cal {
        if cal_labels[i] >= k {
            return Err(SoError::InvalidInput(format!(
                "adaptive_prediction_sets: cal_labels[{i}] = {} >= num_classes ({k})",
                cal_labels[i]
            )));
        }
        for c in 0..k {
            if cal_probs[(i, c)] < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "adaptive_prediction_sets: negative cal_probs at ({i}, {c})"
                )));
            }
        }
    }
    for j in 0..n_test {
        for c in 0..k {
            if test_probs[(j, c)] < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "adaptive_prediction_sets: negative test_probs at ({j}, {c})"
                )));
            }
        }
    }
    if randomized && rng.is_none() {
        return Err(SoError::InvalidInput(
            "adaptive_prediction_sets: randomized APS requires an explicit SoRng".to_owned(),
        ));
    }

    // 1. Calibration APS scores.
    let mut scores = Vec::with_capacity(n_cal);
    for (i, &label) in cal_labels.iter().enumerate() {
        let order = sorted_class_order(cal_probs, i);
        let mut cum = 0.0_f64;
        for c in order {
            let p_c = cal_probs[(i, c)];
            if c == label {
                let score = if randomized {
                    let u = rng.as_deref_mut().map_or(1.0, SoRng::next_f64);
                    cum + u * p_c
                } else {
                    cum + p_c
                };
                scores.push(score);
                break;
            }
            cum += p_c;
        }
    }

    let q_hat = finite_sample_conformal_quantile(&mut scores, alpha);

    // 2. Test prediction sets.
    let mut sets = Vec::with_capacity(n_test);
    for j in 0..n_test {
        let order = sorted_class_order(test_probs, j);
        let u_test = if randomized {
            rng.as_deref_mut().map_or(1.0, SoRng::next_f64)
        } else {
            1.0
        };
        let mut pred_set = Vec::new();
        let mut cum = 0.0_f64;

        if !q_hat.is_finite() {
            pred_set.extend(order);
        } else if randomized {
            for c in order {
                let p_c = test_probs[(j, c)];
                let score_c = cum + u_test * p_c;
                if score_c <= q_hat {
                    pred_set.push(c);
                }
                cum += p_c;
                if cum > q_hat {
                    break;
                }
            }
        } else {
            for c in order {
                let p_c = test_probs[(j, c)];
                pred_set.push(c);
                cum += p_c;
                if cum >= q_hat {
                    break;
                }
            }
        }
        sets.push(pred_set);
    }

    Ok(ApsResult {
        sets,
        quantile: q_hat,
        alpha,
        randomized,
    })
}

// ============================================================================
// Wave B3 Full Conformal Delta
// ============================================================================

/// Ensemble aggregation operator for [`jackknife_plus_after_bootstrap`] and [`enbpi_intervals`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnsembleAggregation {
    /// Arithmetic mean across ensemble members.
    Mean,
    /// Empirical median across ensemble members.
    Median,
}

fn aggregate_values(vals: &mut [f64], agg: EnsembleAggregation) -> f64 {
    match agg {
        EnsembleAggregation::Mean => NeumaierSum::from_slice(vals).sum() / (vals.len() as f64),
        EnsembleAggregation::Median => {
            vals.sort_unstable_by(f64::total_cmp);
            let m = vals.len();
            if m.is_multiple_of(2) {
                0.5 * (vals[m / 2 - 1] + vals[m / 2])
            } else {
                vals[m / 2]
            }
        }
    }
}

/// Finite-sample order-statistic indices `(k_lo, k_hi)` (1-based; `k_lo == 0 => -inf`,
/// `k_hi > n => +inf`) matching Barber et al. (2021).
#[inline]
fn conformal_lo_hi_indices(n: usize, alpha: f64) -> (usize, usize) {
    let raw_lo = alpha * ((n + 1) as f64);
    let k_lo = (raw_lo + 1e-12 * raw_lo).floor() as usize;
    let raw_hi = (1.0 - alpha) * ((n + 1) as f64);
    let k_hi = ((raw_hi - 1e-12 * raw_hi).ceil().max(1.0)) as usize;
    (k_lo, k_hi)
}

/// $K$-fold Cross-Validation+ (CV+) prediction intervals (Barber, Candès, Ramdas & Tibshirani 2021).
///
/// Given out-of-fold absolute training residuals `oof_residuals` ($R_i^{\mathrm{CV}} \ge 0$,
/// length $n$), fold assignments `fold_ids` ($k(i) \in 0..K$, length $n$), and the $m \times K$
/// matrix `fold_test_preds` whose `(j, k)` entry is $\hat{\mu}_{-S_k}(X_{\mathrm{test}, j})$,
/// guarantees finite-sample coverage $\ge 1 - 2\alpha - \sqrt{2 / n}$ (and $\ge 1 - 2\alpha$
/// for leave-one-out $K = n$).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
pub fn cv_plus_intervals(
    oof_residuals: &[f64],
    fold_ids: &[usize],
    fold_test_preds: MatRef<'_, f64>,
    alpha: f64,
) -> SoResult<ConformalIntervals> {
    validate_non_empty_finite("oof_residuals", oof_residuals)?;
    validate_alpha("alpha", alpha)?;
    let n = oof_residuals.len();
    if fold_ids.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "cv_plus_intervals fold_ids".to_owned(),
            expected: n,
            actual: fold_ids.len(),
        });
    }
    for (idx, &r) in oof_residuals.iter().enumerate() {
        if r < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "cv_plus_intervals: residual at index {idx} must be non-negative, got {r}"
            )));
        }
    }
    let m = fold_test_preds.nrows();
    let k_folds = fold_test_preds.ncols();
    if m == 0 || k_folds == 0 {
        return Err(SoError::InsufficientObservations {
            context: "cv_plus_intervals fold_test_preds".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    validate_finite_mat("fold_test_preds", fold_test_preds)?;
    for (idx, &fid) in fold_ids.iter().enumerate() {
        if fid >= k_folds {
            return Err(SoError::InvalidInput(format!(
                "cv_plus_intervals: fold_ids[{idx}] = {fid} >= n_folds ({k_folds})"
            )));
        }
    }

    let (k_lo, k_hi) = conformal_lo_hi_indices(n, alpha);
    let mut lower = Vec::with_capacity(m);
    let mut upper = Vec::with_capacity(m);
    let mut lo_buf = vec![0.0_f64; n];
    let mut hi_buf = vec![0.0_f64; n];

    for j in 0..m {
        for (i, (&ri, &fid)) in oof_residuals.iter().zip(fold_ids.iter()).enumerate() {
            let pred = fold_test_preds[(j, fid)];
            lo_buf[i] = pred - ri;
            hi_buf[i] = pred + ri;
        }
        let lo_val = if k_lo == 0 {
            f64::NEG_INFINITY
        } else {
            lo_buf.sort_unstable_by(f64::total_cmp);
            lo_buf[(k_lo - 1).min(n - 1)]
        };
        let hi_val = if k_hi > n {
            f64::INFINITY
        } else {
            hi_buf.sort_unstable_by(f64::total_cmp);
            hi_buf[k_hi - 1]
        };
        lower.push(lo_val);
        upper.push(hi_val);
    }

    Ok(ConformalIntervals {
        lower,
        upper,
        quantile: None,
        alpha,
    })
}

fn validate_bootstrap_ensemble(
    context: &str,
    y_train: &[f64],
    in_bag_counts: MatRef<'_, f64>,
    boot_train_preds: MatRef<'_, f64>,
    boot_test_preds: MatRef<'_, f64>,
) -> SoResult<(usize, usize, usize, Vec<Vec<usize>>)> {
    validate_non_empty_finite("y_train", y_train)?;
    let n = y_train.len();
    let b_models = in_bag_counts.nrows();
    let m = boot_test_preds.ncols();
    if b_models == 0 || m == 0 {
        return Err(SoError::InsufficientObservations {
            context: format!("{context} ensemble dimensions"),
            required: 1,
            actual: 0,
        });
    }
    if in_bag_counts.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} in_bag_counts columns"),
            expected: n,
            actual: in_bag_counts.ncols(),
        });
    }
    if boot_train_preds.nrows() != b_models || boot_train_preds.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} boot_train_preds shape"),
            expected: b_models * n,
            actual: boot_train_preds.nrows() * boot_train_preds.ncols(),
        });
    }
    if boot_test_preds.nrows() != b_models {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} boot_test_preds rows"),
            expected: b_models,
            actual: boot_test_preds.nrows(),
        });
    }
    validate_finite_mat("in_bag_counts", in_bag_counts)?;
    validate_finite_mat("boot_train_preds", boot_train_preds)?;
    validate_finite_mat("boot_test_preds", boot_test_preds)?;

    let mut oob_sets = Vec::with_capacity(n);
    for i in 0..n {
        let mut oob = Vec::new();
        for b in 0..b_models {
            let cnt = in_bag_counts[(b, i)];
            if cnt < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{context}: negative in_bag_counts at ({b}, {i})"
                )));
            }
            if cnt == 0.0 {
                oob.push(b);
            }
        }
        if oob.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: format!("{context}: training sample {i} has 0 out-of-bag models"),
                required: 1,
                actual: 0,
            });
        }
        oob_sets.push(oob);
    }

    Ok((n, b_models, m, oob_sets))
}

/// Jackknife+-after-Bootstrap (J+aB, Kim, Xu & Barber 2020) prediction intervals.
///
/// Aggregates out-of-bag bootstrap models $\mathcal{B}_{-i} = \{b : \mathrm{in\_bag\_counts}[(b, i)] == 0\}$
/// using `aggregation` (`Mean` or `Median`) and delegates directly to [`jackknife_plus_intervals`].
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if any training sample has zero out-of-bag
/// bootstrap models, [`SoError::DimensionMismatch`], [`SoError::InvalidInput`], or
/// [`SoError::NonFiniteInput`].
pub fn jackknife_plus_after_bootstrap(
    y_train: &[f64],
    in_bag_counts: MatRef<'_, f64>,
    boot_train_preds: MatRef<'_, f64>,
    boot_test_preds: MatRef<'_, f64>,
    alpha: f64,
    aggregation: EnsembleAggregation,
) -> SoResult<ConformalIntervals> {
    validate_alpha("alpha", alpha)?;
    let (n, _, m, oob_sets) = validate_bootstrap_ensemble(
        "jackknife_plus_after_bootstrap",
        y_train,
        in_bag_counts,
        boot_train_preds,
        boot_test_preds,
    )?;

    let mut loo_residuals = Vec::with_capacity(n);
    let mut loo_test_preds = Mat::<f64>::zeros(m, n);
    let mut scratch = Vec::new();

    for (i, oob) in oob_sets.iter().enumerate() {
        scratch.clear();
        for &b in oob {
            scratch.push(boot_train_preds[(b, i)]);
        }
        let mu_i = aggregate_values(&mut scratch, aggregation);
        loo_residuals.push((y_train[i] - mu_i).abs());

        for j in 0..m {
            scratch.clear();
            for &b in oob {
                scratch.push(boot_test_preds[(b, j)]);
            }
            loo_test_preds[(j, i)] = aggregate_values(&mut scratch, aggregation);
        }
    }

    jackknife_plus_intervals(&loo_residuals, loo_test_preds.as_ref(), alpha)
}

/// Regularized Adaptive Prediction Sets (RAPS, Angelopoulos, Bates, Malik & Jordan 2021).
///
/// Penalizes class ranks beyond `k_reg` with weight `lambda_reg >= 0` to shrink prediction set
/// sizes while maintaining exact finite-sample marginal coverage $\ge 1 - \alpha$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
#[allow(
    clippy::too_many_arguments,
    reason = "RAPS exposes explicit regularization, randomization, and zero-set policy arguments"
)]
pub fn raps_prediction_sets(
    cal_probs: MatRef<'_, f64>,
    cal_labels: &[usize],
    test_probs: MatRef<'_, f64>,
    alpha: f64,
    lambda_reg: f64,
    k_reg: usize,
    randomized: bool,
    disallow_zero_sets: bool,
    mut rng: Option<&mut SoRng>,
) -> SoResult<ApsResult> {
    validate_alpha("alpha", alpha)?;
    if !lambda_reg.is_finite() || lambda_reg < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "raps_prediction_sets: lambda_reg must be finite and >= 0, got {lambda_reg}"
        )));
    }
    let n_cal = cal_probs.nrows();
    let k = cal_probs.ncols();
    let n_test = test_probs.nrows();
    if n_cal == 0 || n_test == 0 {
        return Err(SoError::InsufficientObservations {
            context: "raps_prediction_sets".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if k < 2 {
        return Err(SoError::InvalidInput(format!(
            "raps_prediction_sets requires at least 2 classes, got {k}"
        )));
    }
    if cal_labels.len() != n_cal {
        return Err(SoError::DimensionMismatch {
            context: "raps_prediction_sets cal_labels".to_owned(),
            expected: n_cal,
            actual: cal_labels.len(),
        });
    }
    if test_probs.ncols() != k {
        return Err(SoError::DimensionMismatch {
            context: "raps_prediction_sets test_probs columns".to_owned(),
            expected: k,
            actual: test_probs.ncols(),
        });
    }
    validate_finite_mat("cal_probs", cal_probs)?;
    validate_finite_mat("test_probs", test_probs)?;
    for i in 0..n_cal {
        if cal_labels[i] >= k {
            return Err(SoError::InvalidInput(format!(
                "raps_prediction_sets: cal_labels[{i}] = {} >= num_classes ({k})",
                cal_labels[i]
            )));
        }
        for c in 0..k {
            if cal_probs[(i, c)] < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "raps_prediction_sets: negative cal_probs at ({i}, {c})"
                )));
            }
        }
    }
    for j in 0..n_test {
        for c in 0..k {
            if test_probs[(j, c)] < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "raps_prediction_sets: negative test_probs at ({j}, {c})"
                )));
            }
        }
    }
    if randomized && rng.is_none() {
        return Err(SoError::InvalidInput(
            "raps_prediction_sets: randomized RAPS requires an explicit SoRng".to_owned(),
        ));
    }

    let mut scores = Vec::with_capacity(n_cal);
    for (i, &label) in cal_labels.iter().enumerate() {
        let order = sorted_class_order(cal_probs, i);
        let mut m_prev = 0.0_f64;
        for (pos, c) in order.into_iter().enumerate() {
            let rank = pos + 1;
            let p_c = cal_probs[(i, c)];
            let pen = if rank > k_reg { lambda_reg } else { 0.0 };
            let delta = p_c + pen;
            let m_cur = m_prev + delta;
            if c == label {
                let score = if randomized {
                    let u = rng.as_deref_mut().map_or(1.0, SoRng::next_f64);
                    m_prev + u * delta
                } else {
                    m_cur
                };
                scores.push(score);
                break;
            }
            m_prev = m_cur;
        }
    }

    let tau_hat = finite_sample_conformal_quantile(&mut scores, alpha);

    let mut sets = Vec::with_capacity(n_test);
    for j in 0..n_test {
        let order = sorted_class_order(test_probs, j);
        let u_test = if randomized {
            rng.as_deref_mut().map_or(1.0, SoRng::next_f64)
        } else {
            1.0
        };
        let mut pred_set = Vec::new();
        if !tau_hat.is_finite() {
            pred_set.extend(order);
        } else if randomized {
            let mut m_prev = 0.0_f64;
            for (pos, &c) in order.iter().enumerate() {
                let rank = pos + 1;
                let delta = test_probs[(j, c)] + if rank > k_reg { lambda_reg } else { 0.0 };
                let score_c = m_prev + u_test * delta;
                if score_c <= tau_hat {
                    pred_set.push(c);
                }
                m_prev += delta;
                if m_prev > tau_hat {
                    break;
                }
            }
            if disallow_zero_sets && pred_set.is_empty() {
                pred_set.push(order[0]);
            }
        } else {
            let mut m_cur = 0.0_f64;
            for (pos, &c) in order.iter().enumerate() {
                let rank = pos + 1;
                let delta = test_probs[(j, c)] + if rank > k_reg { lambda_reg } else { 0.0 };
                pred_set.push(c);
                m_cur += delta;
                if m_cur >= tau_hat {
                    break;
                }
            }
        }
        sets.push(pred_set);
    }

    Ok(ApsResult {
        sets,
        quantile: tau_hat,
        alpha,
        randomized,
    })
}

/// Output of [`mondrian_conformal_regression`], pairing intervals with per-group quantiles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MondrianIntervals {
    /// Group-calibrated prediction intervals for each test observation.
    pub intervals: ConformalIntervals,
    /// Calibrated finite-sample quantile $\hat{q}_g$ for each observed calibration group $g$.
    pub group_quantiles: BTreeMap<usize, f64>,
}

/// Output of [`mondrian_aps`], pairing prediction sets with per-group APS quantiles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MondrianApsResult {
    /// Group-calibrated multi-class prediction sets.
    pub aps: ApsResult,
    /// Calibrated finite-sample APS quantile $\hat{q}_g$ for each calibration group $g$.
    pub group_quantiles: BTreeMap<usize, f64>,
}

/// Group-conditional Mondrian split conformal regression.
///
/// Calibrates $\hat{q}_g$ independently within each group $g$ appearing in `cal_groups`
/// so finite-sample coverage $\ge 1 - \alpha$ holds conditionally within every group.
/// If a test point belongs to a group absent from `cal_groups`, returns [`SoError::InvalidInput`]
/// when `allow_unseen_groups == false` or $(-\infty, +\infty)$ when `allow_unseen_groups == true`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
pub fn mondrian_conformal_regression(
    cal_y: &[f64],
    cal_pred: &[f64],
    cal_groups: &[usize],
    test_pred: &[f64],
    test_groups: &[usize],
    alpha: f64,
    allow_unseen_groups: bool,
) -> SoResult<MondrianIntervals> {
    validate_same_len_finite(
        "mondrian_conformal_regression calibration",
        "cal_y",
        cal_y,
        "cal_pred",
        cal_pred,
        1,
    )?;
    validate_non_empty_finite("test_pred", test_pred)?;
    validate_alpha("alpha", alpha)?;
    if cal_groups.len() != cal_y.len() {
        return Err(SoError::DimensionMismatch {
            context: "mondrian_conformal_regression cal_groups".to_owned(),
            expected: cal_y.len(),
            actual: cal_groups.len(),
        });
    }
    if test_groups.len() != test_pred.len() {
        return Err(SoError::DimensionMismatch {
            context: "mondrian_conformal_regression test_groups".to_owned(),
            expected: test_pred.len(),
            actual: test_groups.len(),
        });
    }

    let mut buckets: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for ((&y, &yh), &g) in cal_y.iter().zip(cal_pred.iter()).zip(cal_groups.iter()) {
        buckets.entry(g).or_default().push((y - yh).abs());
    }
    let mut group_quantiles = BTreeMap::new();
    for (g, mut scores) in buckets {
        let qg = finite_sample_conformal_quantile(&mut scores, alpha);
        group_quantiles.insert(g, qg);
    }

    let mut lower = Vec::with_capacity(test_pred.len());
    let mut upper = Vec::with_capacity(test_pred.len());
    for (&yh, &g) in test_pred.iter().zip(test_groups.iter()) {
        let q = match group_quantiles.get(&g) {
            Some(&qg) => qg,
            None if allow_unseen_groups => f64::INFINITY,
            None => {
                return Err(SoError::InvalidInput(format!(
                    "mondrian_conformal_regression: unseen test group {g}"
                )));
            }
        };
        lower.push(yh - q);
        upper.push(yh + q);
    }

    Ok(MondrianIntervals {
        intervals: ConformalIntervals {
            lower,
            upper,
            quantile: None,
            alpha,
        },
        group_quantiles,
    })
}

/// Group-conditional Mondrian Adaptive Prediction Sets (`mondrian_aps`).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
#[allow(
    clippy::too_many_arguments,
    reason = "Mondrian APS takes calibration/test probabilities, labels, groups, and randomization options"
)]
pub fn mondrian_aps(
    cal_probs: MatRef<'_, f64>,
    cal_labels: &[usize],
    cal_groups: &[usize],
    test_probs: MatRef<'_, f64>,
    test_groups: &[usize],
    alpha: f64,
    randomized: bool,
    allow_unseen_groups: bool,
    mut rng: Option<&mut SoRng>,
) -> SoResult<MondrianApsResult> {
    validate_alpha("alpha", alpha)?;
    let n_cal = cal_probs.nrows();
    let k = cal_probs.ncols();
    let n_test = test_probs.nrows();
    if n_cal == 0 || n_test == 0 {
        return Err(SoError::InsufficientObservations {
            context: "mondrian_aps".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if k < 2 {
        return Err(SoError::InvalidInput(format!(
            "mondrian_aps requires at least 2 classes, got {k}"
        )));
    }
    if cal_labels.len() != n_cal || cal_groups.len() != n_cal {
        return Err(SoError::DimensionMismatch {
            context: "mondrian_aps calibration arrays".to_owned(),
            expected: n_cal,
            actual: if cal_labels.len() != n_cal {
                cal_labels.len()
            } else {
                cal_groups.len()
            },
        });
    }
    if test_probs.ncols() != k || test_groups.len() != n_test {
        return Err(SoError::DimensionMismatch {
            context: "mondrian_aps test arrays".to_owned(),
            expected: if test_probs.ncols() != k { k } else { n_test },
            actual: if test_probs.ncols() != k {
                test_probs.ncols()
            } else {
                test_groups.len()
            },
        });
    }
    validate_finite_mat("cal_probs", cal_probs)?;
    validate_finite_mat("test_probs", test_probs)?;
    if randomized && rng.is_none() {
        return Err(SoError::InvalidInput(
            "mondrian_aps: randomized APS requires an explicit SoRng".to_owned(),
        ));
    }
    for i in 0..n_cal {
        if cal_labels[i] >= k {
            return Err(SoError::InvalidInput(format!(
                "mondrian_aps: cal_labels[{i}] = {} >= num_classes ({k})",
                cal_labels[i]
            )));
        }
        for c in 0..k {
            if cal_probs[(i, c)] < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "mondrian_aps: negative cal_probs at ({i}, {c})"
                )));
            }
        }
    }
    for j in 0..n_test {
        for c in 0..k {
            if test_probs[(j, c)] < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "mondrian_aps: negative test_probs at ({j}, {c})"
                )));
            }
        }
    }

    let mut buckets: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for (i, (&label, &g)) in cal_labels.iter().zip(cal_groups.iter()).enumerate() {
        let order = sorted_class_order(cal_probs, i);
        let mut cum = 0.0_f64;
        for c in order {
            let p_c = cal_probs[(i, c)];
            if c == label {
                let score = if randomized {
                    let u = rng.as_deref_mut().map_or(1.0, SoRng::next_f64);
                    cum + u * p_c
                } else {
                    cum + p_c
                };
                buckets.entry(g).or_default().push(score);
                break;
            }
            cum += p_c;
        }
    }

    let mut group_quantiles = BTreeMap::new();
    for (g, mut scores) in buckets {
        group_quantiles.insert(g, finite_sample_conformal_quantile(&mut scores, alpha));
    }

    let mut sets = Vec::with_capacity(n_test);
    for (j, &g) in test_groups.iter().enumerate() {
        let q_hat = match group_quantiles.get(&g) {
            Some(&qg) => qg,
            None if allow_unseen_groups => f64::INFINITY,
            None => {
                return Err(SoError::InvalidInput(format!(
                    "mondrian_aps: unseen test group {g}"
                )));
            }
        };
        let order = sorted_class_order(test_probs, j);
        let u_test = if randomized {
            rng.as_deref_mut().map_or(1.0, SoRng::next_f64)
        } else {
            1.0
        };
        let mut pred_set = Vec::new();
        let mut cum = 0.0_f64;
        if !q_hat.is_finite() {
            pred_set.extend(order);
        } else if randomized {
            for c in order {
                let p_c = test_probs[(j, c)];
                if cum + u_test * p_c <= q_hat {
                    pred_set.push(c);
                }
                cum += p_c;
                if cum > q_hat {
                    break;
                }
            }
        } else {
            for c in order {
                let p_c = test_probs[(j, c)];
                pred_set.push(c);
                cum += p_c;
                if cum >= q_hat {
                    break;
                }
            }
        }
        sets.push(pred_set);
    }

    Ok(MondrianApsResult {
        aps: ApsResult {
            sets,
            quantile: f64::NAN,
            alpha,
            randomized,
        },
        group_quantiles,
    })
}

/// Covariate-shift weighted split conformal regression (Tibshirani, Barber, Candès & Ramdas 2019).
///
/// Accounts for exact probability mass $p_{n+1}(x) = \frac{w_{\mathrm{test}}(x)}{W_{\mathrm{cal}} + w_{\mathrm{test}}(x)}$
/// placed at $+\infty$: whenever $(1 - \alpha)(W_{\mathrm{cal}} + w_{\mathrm{test}, j}) > W_{\mathrm{cal}}$,
/// outputs $(-\infty, +\infty)$ so exact weighted exchangeability coverage $\ge 1 - \alpha$ holds.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
pub fn weighted_conformal_regression(
    cal_y: &[f64],
    cal_pred: &[f64],
    cal_weights: &[f64],
    test_pred: &[f64],
    test_weights: &[f64],
    alpha: f64,
) -> SoResult<ConformalIntervals> {
    validate_same_len_finite(
        "weighted_conformal_regression calibration",
        "cal_y",
        cal_y,
        "cal_pred",
        cal_pred,
        1,
    )?;
    validate_same_len_finite(
        "weighted_conformal_regression cal_weights",
        "cal_y",
        cal_y,
        "cal_weights",
        cal_weights,
        1,
    )?;
    validate_same_len_finite(
        "weighted_conformal_regression test",
        "test_pred",
        test_pred,
        "test_weights",
        test_weights,
        1,
    )?;
    validate_alpha("alpha", alpha)?;

    let mut w_sum = NeumaierSum::new();
    for (i, &w) in cal_weights.iter().enumerate() {
        if w < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "weighted_conformal_regression: negative cal_weights[{i}] = {w}"
            )));
        }
        w_sum.add(w);
    }
    let w_cal_total = w_sum.sum();
    if w_cal_total <= 0.0 {
        return Err(SoError::InvalidInput(
            "weighted_conformal_regression: sum of cal_weights must be strictly positive"
                .to_owned(),
        ));
    }
    for (j, &w) in test_weights.iter().enumerate() {
        if w < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "weighted_conformal_regression: negative test_weights[{j}] = {w}"
            )));
        }
    }

    let n = cal_y.len();
    let mut pairs: Vec<(f64, f64)> = cal_y
        .iter()
        .zip(cal_pred.iter())
        .zip(cal_weights.iter())
        .map(|((&y, &yh), &w)| ((y - yh).abs(), w))
        .collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut prefix = Vec::with_capacity(n);
    let mut acc = NeumaierSum::new();
    for &(_, w) in &pairs {
        acc.add(w);
        prefix.push(acc.sum());
    }

    let mut lower = Vec::with_capacity(test_pred.len());
    let mut upper = Vec::with_capacity(test_pred.len());
    for (&yh, &w_test) in test_pred.iter().zip(test_weights.iter()) {
        let thresh = (1.0 - alpha) * (w_cal_total + w_test);
        let q_j = if thresh > w_cal_total {
            f64::INFINITY
        } else {
            let target = thresh * (1.0 - 1e-12);
            let idx = prefix.partition_point(|&pk| pk < target);
            if idx >= n {
                f64::INFINITY
            } else {
                pairs[idx].0
            }
        };
        lower.push(yh - q_j);
        upper.push(yh + q_j);
    }

    Ok(ConformalIntervals {
        lower,
        upper,
        quantile: None,
        alpha,
    })
}

fn empirical_upper_quantile_slice(vals: &[f64], prob: f64) -> f64 {
    let mut sorted = vals.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let n = sorted.len();
    let raw = (n as f64) * prob;
    let idx = ((raw - 1e-12 * raw).ceil().max(1.0) as usize).min(n) - 1;
    sorted[idx]
}

fn empirical_lower_quantile_slice(vals: &[f64], prob: f64) -> f64 {
    let mut sorted = vals.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let n = sorted.len();
    let raw = (n as f64) * prob;
    let idx = ((raw + 1e-12 * raw).floor() as usize)
        .saturating_sub(1)
        .min(n - 1);
    sorted[idx]
}

/// Ensemble Batch Prediction Intervals (EnbPI, Xu & Xie 2021) for time-series forecasting.
///
/// Initializes a rolling residual queue $\mathcal{E}$ from leave-one-out OOB bootstrap
/// residuals on the training window and sequentially predicts the test stream, optionally
/// updating $\mathcal{E}$ every `stride` steps when `y_test` is revealed.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
#[allow(
    clippy::too_many_arguments,
    reason = "EnbPI takes bootstrap matrices, optional online labels, symmetry, window, and stride"
)]
pub fn enbpi_intervals(
    y_train: &[f64],
    in_bag_counts: MatRef<'_, f64>,
    boot_train_preds: MatRef<'_, f64>,
    boot_test_preds: MatRef<'_, f64>,
    y_test: Option<&[f64]>,
    alpha: f64,
    aggregation: EnsembleAggregation,
    symmetric: bool,
    window_size: Option<usize>,
    stride: usize,
) -> SoResult<ConformalIntervals> {
    validate_alpha("alpha", alpha)?;
    if stride == 0 {
        return Err(SoError::InvalidInput(
            "enbpi_intervals requires stride >= 1".to_owned(),
        ));
    }
    let (n_tr, b_models, n_te, oob_sets) = validate_bootstrap_ensemble(
        "enbpi_intervals",
        y_train,
        in_bag_counts,
        boot_train_preds,
        boot_test_preds,
    )?;
    if let Some(yt) = y_test {
        if yt.len() != n_te {
            return Err(SoError::DimensionMismatch {
                context: "enbpi_intervals y_test".to_owned(),
                expected: n_te,
                actual: yt.len(),
            });
        }
        validate_non_empty_finite("y_test", yt)?;
    }
    let win_cap = window_size.unwrap_or(n_tr);
    if win_cap == 0 {
        return Err(SoError::InvalidInput(
            "enbpi_intervals requires window_size >= 1".to_owned(),
        ));
    }

    let mut queue: VecDeque<f64> = VecDeque::with_capacity(win_cap.min(n_tr) + 1);
    let mut scratch = Vec::with_capacity(b_models);
    for (t, oob) in oob_sets.iter().enumerate() {
        scratch.clear();
        for &b in oob {
            scratch.push(boot_train_preds[(b, t)]);
        }
        let mu_t = aggregate_values(&mut scratch, aggregation);
        let r = if symmetric {
            (y_train[t] - mu_t).abs()
        } else {
            y_train[t] - mu_t
        };
        if queue.len() == win_cap {
            queue.pop_front();
        }
        queue.push_back(r);
    }

    let mut lower = Vec::with_capacity(n_te);
    let mut upper = Vec::with_capacity(n_te);
    let mut pending_updates: Vec<f64> = Vec::with_capacity(stride);
    let mut q_buf = Vec::with_capacity(win_cap);

    for t in 0..n_te {
        scratch.clear();
        for b in 0..b_models {
            scratch.push(boot_test_preds[(b, t)]);
        }
        let y_hat = aggregate_values(&mut scratch, aggregation);

        q_buf.clear();
        q_buf.extend(queue.iter().copied());
        if symmetric {
            let q = empirical_upper_quantile_slice(&q_buf, 1.0 - alpha);
            lower.push(y_hat - q);
            upper.push(y_hat + q);
        } else {
            let q_lo = empirical_lower_quantile_slice(&q_buf, 0.5 * alpha);
            let q_hi = empirical_upper_quantile_slice(&q_buf, 1.0 - 0.5 * alpha);
            lower.push(y_hat + q_lo);
            upper.push(y_hat + q_hi);
        }

        if let Some(yt) = y_test {
            let r_new = if symmetric {
                (yt[t] - y_hat).abs()
            } else {
                yt[t] - y_hat
            };
            pending_updates.push(r_new);
            if pending_updates.len() >= stride {
                for &rv in &pending_updates {
                    if queue.len() == win_cap {
                        queue.pop_front();
                    }
                    queue.push_back(rv);
                }
                pending_updates.clear();
            }
        }
    }

    Ok(ConformalIntervals {
        lower,
        upper,
        quantile: None,
        alpha,
    })
}

/// Online adaptive step-size method for [`aci_conformal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum AciMethod {
    /// Gibbs & Candès (2021) single-step-size Adaptive Conformal Inference.
    Aci {
        /// Adaptation step size $\gamma > 0$.
        gamma: f64,
    },
    /// Zaffran et al. (2022) Aggregated ACI combining multiple $\gamma$ experts via
    /// Bernstein Online Aggregation (BOA) on pinball losses.
    AgAci {
        /// Candidate expert step sizes $\gamma_1, \dots, \gamma_K > 0$.
        gammas: Vec<f64>,
    },
}

impl AciMethod {
    /// Default AgACI expert grid `[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]`.
    #[must_use]
    pub fn ag_aci_default() -> Self {
        Self::AgAci {
            gammas: vec![0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
        }
    }
}

/// Output of [`aci_conformal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AciResult {
    /// Online prediction intervals across the test stream.
    pub intervals: ConformalIntervals,
    /// Effective online $\alpha_t$ trajectory across $t = 0..T$.
    pub alpha_trajectory: Vec<f64>,
    /// Binary miscoverage indicators `err_t` (`1` = miss, `0` = covered).
    pub errors: Vec<u8>,
    /// Achieved empirical miscoverage $\frac{1}{T}\sum_{t=0}^{T-1} \mathrm{err}_t$.
    pub empirical_miscoverage: f64,
}

#[inline]
fn pinball_loss(resid: f64, tau: f64) -> f64 {
    if resid >= 0.0 {
        tau * resid
    } else {
        (tau - 1.0) * resid
    }
}

struct BoaAggregator {
    k: usize,
    log_w: Vec<f64>,
    cum_sq_regret: Vec<f64>,
    loss_scale: f64,
}

impl BoaAggregator {
    fn new(k: usize) -> Self {
        Self {
            k,
            log_w: vec![0.0; k],
            cum_sq_regret: vec![0.0; k],
            loss_scale: 1e-6,
        }
    }

    fn weights(&self) -> Vec<f64> {
        let lse = logsumexp(&self.log_w);
        self.log_w.iter().map(|&lw| (lw - lse).exp()).collect()
    }

    fn update(&mut self, losses: &[f64], weights: &[f64]) {
        let agg_loss: f64 = losses
            .iter()
            .zip(weights.iter())
            .map(|(&l, &w)| l * w)
            .sum();
        let ln_k = (self.k.max(2) as f64).ln();
        for (i, &li) in losses.iter().enumerate() {
            let reg = li - agg_loss;
            self.loss_scale = self.loss_scale.max(reg.abs());
            let r_norm = reg / self.loss_scale;
            self.cum_sq_regret[i] += r_norm * r_norm;
            let eta = 0.5_f64.min((ln_k / self.cum_sq_regret[i].max(1e-12)).sqrt());
            self.log_w[i] += -eta * r_norm - eta * eta * r_norm * r_norm;
        }
        // Keep log-weights centered for numerical stability.
        let shift = logsumexp(&self.log_w);
        for lw in &mut self.log_w {
            *lw -= shift;
        }
    }
}

/// Online Adaptive Conformal Inference (`ACI`, Gibbs & Candès 2021) and Aggregated ACI
/// (`AgACI`, Zaffran et al. 2022).
///
/// Internal $\alpha_t$ trajectories evolve strictly unclamped ($\alpha_{t+1} = \alpha_t + \gamma(\alpha - \mathrm{err}_t)$)
/// to preserve Gibbs–Candès Theorem 1 finite-sample long-run coverage bounds. In `AgACI`,
/// experts with $\alpha_{t,k} \le 0$ map to finite $\max(\mathcal{S}_t)$ prior to BOA pinball
/// aggregation so infinite endpoints never poison the weighted combination.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
pub fn aci_conformal(
    cal_scores: &[f64],
    test_preds: &[f64],
    test_y: &[f64],
    alpha: f64,
    method: AciMethod,
    window_size: Option<usize>,
) -> SoResult<AciResult> {
    validate_non_empty_finite("cal_scores", cal_scores)?;
    for (i, &s) in cal_scores.iter().enumerate() {
        if s < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "aci_conformal: negative cal_scores[{i}] = {s}"
            )));
        }
    }
    validate_same_len_finite(
        "aci_conformal test stream",
        "test_preds",
        test_preds,
        "test_y",
        test_y,
        1,
    )?;
    validate_alpha("alpha", alpha)?;
    if let Some(w) = window_size
        && w == 0
    {
        return Err(SoError::InvalidInput(
            "aci_conformal requires window_size >= 1".to_owned(),
        ));
    }

    let t_len = test_preds.len();
    let mut scores: VecDeque<f64> = VecDeque::new();
    for &s in cal_scores {
        if let Some(w) = window_size
            && scores.len() == w
        {
            scores.pop_front();
        }
        scores.push_back(s);
    }

    let mut lower = Vec::with_capacity(t_len);
    let mut upper = Vec::with_capacity(t_len);
    let mut alpha_trajectory = Vec::with_capacity(t_len);
    let mut errors = Vec::with_capacity(t_len);
    let mut s_buf = Vec::with_capacity(scores.len() + t_len);

    match method {
        AciMethod::Aci { gamma } => {
            if !gamma.is_finite() || gamma <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "aci_conformal: gamma must be finite and > 0, got {gamma}"
                )));
            }
            let mut alpha_t = alpha;
            for t in 0..t_len {
                alpha_trajectory.push(alpha_t);
                let pred = test_preds[t];
                let y = test_y[t];

                let (lo, hi, err) = if alpha_t <= 0.0 {
                    (f64::NEG_INFINITY, f64::INFINITY, 0u8)
                } else if alpha_t >= 1.0 {
                    (pred, pred, 1u8)
                } else {
                    s_buf.clear();
                    s_buf.extend(scores.iter().copied());
                    let q = finite_sample_conformal_quantile(&mut s_buf, alpha_t);
                    let lo_v = pred - q;
                    let hi_v = pred + q;
                    let miss = u8::from(!(y >= lo_v && y <= hi_v));
                    (lo_v, hi_v, miss)
                };

                lower.push(lo);
                upper.push(hi);
                errors.push(err);
                // Strictly unclamped update per Gibbs & Candes (2021) Theorem 1!
                alpha_t += gamma * (alpha - f64::from(err));

                if let Some(w) = window_size
                    && scores.len() == w
                {
                    scores.pop_front();
                }
                scores.push_back((y - pred).abs());
            }
        }

        AciMethod::AgAci { gammas } => {
            if gammas.is_empty() {
                return Err(SoError::InvalidInput(
                    "aci_conformal AgAci requires at least one gamma expert".to_owned(),
                ));
            }
            for (k, &g) in gammas.iter().enumerate() {
                if !g.is_finite() || g <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "aci_conformal AgAci: gammas[{k}] must be finite and > 0, got {g}"
                    )));
                }
            }
            let k_exp = gammas.len();
            let mut expert_alphas = vec![alpha; k_exp];
            let mut boa_lo = BoaAggregator::new(k_exp);
            let mut boa_hi = BoaAggregator::new(k_exp);
            let mut exp_lo = vec![0.0_f64; k_exp];
            let mut exp_hi = vec![0.0_f64; k_exp];
            let mut loss_lo = vec![0.0_f64; k_exp];
            let mut loss_hi = vec![0.0_f64; k_exp];

            for t in 0..t_len {
                let pred = test_preds[t];
                let y = test_y[t];
                s_buf.clear();
                s_buf.extend(scores.iter().copied());
                s_buf.sort_unstable_by(f64::total_cmp);
                let s_max = s_buf.last().copied().unwrap_or(0.0);
                let n_s = s_buf.len();

                let w_lo = boa_lo.weights();
                let w_hi = boa_hi.weights();

                let mut eff_alpha = 0.0_f64;
                for k in 0..k_exp {
                    let ak = expert_alphas[k];
                    eff_alpha += 0.5 * (w_lo[k] + w_hi[k]) * ak;

                    // Mandatory #142 #3 guard: map alpha_{t,k} <= 0 to finite max(S_t)
                    // before BOA aggregation while updating expert alpha unclamped.
                    let (q_fin, err_k) = if ak <= 0.0 {
                        (s_max, 0u8)
                    } else if ak >= 1.0 {
                        (0.0, 1u8)
                    } else {
                        let raw = ((n_s + 1) as f64) * (1.0 - ak);
                        let idx = ((raw - 1e-12 * raw).ceil().max(1.0)) as usize;
                        if idx > n_s {
                            (s_max, 0u8)
                        } else {
                            let qv = s_buf[idx - 1];
                            let miss_k = u8::from((y - pred).abs() > qv);
                            (qv, miss_k)
                        }
                    };
                    exp_lo[k] = pred - q_fin;
                    exp_hi[k] = pred + q_fin;
                    expert_alphas[k] += gammas[k] * (alpha - f64::from(err_k));
                }

                let mut bar_lo = 0.0_f64;
                let mut bar_hi = 0.0_f64;
                for k in 0..k_exp {
                    bar_lo += w_lo[k] * exp_lo[k];
                    bar_hi += w_hi[k] * exp_hi[k];
                    loss_lo[k] = pinball_loss(y - exp_lo[k], 0.5 * alpha);
                    loss_hi[k] = pinball_loss(y - exp_hi[k], 1.0 - 0.5 * alpha);
                }
                if bar_lo > bar_hi {
                    let mid = 0.5 * (bar_lo + bar_hi);
                    bar_lo = mid;
                    bar_hi = mid;
                }

                let err = u8::from(!(y >= bar_lo && y <= bar_hi));
                alpha_trajectory.push(eff_alpha);
                lower.push(bar_lo);
                upper.push(bar_hi);
                errors.push(err);

                boa_lo.update(&loss_lo, &w_lo);
                boa_hi.update(&loss_hi, &w_hi);

                if let Some(w) = window_size
                    && scores.len() == w
                {
                    scores.pop_front();
                }
                scores.push_back((y - pred).abs());
            }
        }
    }

    let miss_sum: usize = errors.iter().map(|&e| usize::from(e)).sum();
    let empirical_miscoverage = (miss_sum as f64) / (t_len as f64);

    Ok(AciResult {
        intervals: ConformalIntervals {
            lower,
            upper,
            quantile: None,
            alpha,
        },
        alpha_trajectory,
        errors,
        empirical_miscoverage,
    })
}

/// Split Conformal Predictive System (`CpsResult`, Vovk et al. 2019).
///
/// Represents calibrated predictive CDFs $\Pi_j(y; \tau)$ and exact quantile inverses $Q_j(p)$
/// for each test point $j \in 0..m$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CpsResult {
    /// Sorted ascending signed scaled calibration residuals $C_{(1)} \le \dots \le C_{(n)}$.
    pub sorted_residuals: Vec<f64>,
    /// Test point predictions $\hat{\mu}(X_{\mathrm{test}, j})$.
    pub test_preds: Vec<f64>,
    /// Strictly positive test point scales $\hat{\sigma}(X_{\mathrm{test}, j})$.
    pub test_scales: Vec<f64>,
}

impl CpsResult {
    /// Number of test observations.
    #[must_use]
    pub fn len(&self) -> usize {
        self.test_preds.len()
    }

    /// Returns `true` if there are no test observations.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.test_preds.is_empty()
    }

    fn count_lt_eq(&self, test_idx: usize, y: f64) -> SoResult<(usize, usize)> {
        if test_idx >= self.test_preds.len() {
            return Err(SoError::InvalidInput(format!(
                "CpsResult: test_idx {test_idx} out of bounds (len {})",
                self.test_preds.len()
            )));
        }
        if !y.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "y".to_owned(),
                index: 0,
            });
        }
        let c = (y - self.test_preds[test_idx]) / self.test_scales[test_idx];
        let n_lt = self.sorted_residuals.partition_point(|&v| v < c);
        let n_le = self.sorted_residuals.partition_point(|&v| v <= c);
        Ok((n_lt, n_le - n_lt))
    }

    /// Deterministic lower and upper predictive CDF bounds $(\Pi_j^-(y), \Pi_j^+(y))$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn cdf_bounds(&self, test_idx: usize, y: f64) -> SoResult<(f64, f64)> {
        let (n_lt, n_eq) = self.count_lt_eq(test_idx, y)?;
        let denom = (self.sorted_residuals.len() + 1) as f64;
        Ok(((n_lt as f64) / denom, ((n_lt + n_eq + 1) as f64) / denom))
    }

    /// Predictive CDF $\Pi_j(y; \tau) = \frac{N_<(y) + \tau (N_=(y) + 1)}{n + 1}$ for $\tau \in [0, 1]$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `tau` lies outside `[0, 1]` or `test_idx` is out of range.
    pub fn cdf(&self, test_idx: usize, y: f64, tau: f64) -> SoResult<f64> {
        if !tau.is_finite() || !(0.0..=1.0).contains(&tau) {
            return Err(SoError::InvalidInput(format!(
                "CpsResult::cdf tau must lie in [0, 1], got {tau}"
            )));
        }
        let (n_lt, n_eq) = self.count_lt_eq(test_idx, y)?;
        let denom = (self.sorted_residuals.len() + 1) as f64;
        Ok(((n_lt as f64) + tau * ((n_eq + 1) as f64)) / denom)
    }

    /// Randomized predictive CDF $\Pi_j(y; \tau_j)$ with $\tau_j \sim \mathrm{Unif}(0, 1)$
    /// yielding an exact finite-sample $\mathrm{Unif}(0, 1)$ PIT under exchangeability.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::cdf`].
    pub fn cdf_randomized(&self, test_idx: usize, y: f64, rng: &mut SoRng) -> SoResult<f64> {
        let tau = rng.next_f64();
        self.cdf(test_idx, y, tau)
    }

    /// Exact conformal predictive quantile inverse $Q_j(p) = \hat{\mu}_j + \hat{\sigma}_j C_{(\lceil p(n+1) \rceil)}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `p` is outside `(0, 1)` or `test_idx` is out of bounds.
    pub fn quantile(&self, test_idx: usize, p: f64) -> SoResult<f64> {
        if test_idx >= self.test_preds.len() {
            return Err(SoError::InvalidInput(format!(
                "CpsResult::quantile: test_idx {test_idx} out of bounds (len {})",
                self.test_preds.len()
            )));
        }
        validate_alpha("p", p)?;
        let n = self.sorted_residuals.len();
        let raw = p * ((n + 1) as f64);
        let k = ((raw - 1e-12 * raw).ceil().max(1.0)) as usize;
        if k > n {
            return Ok(f64::INFINITY);
        }
        Ok(self.test_preds[test_idx] + self.test_scales[test_idx] * self.sorted_residuals[k - 1])
    }

    /// Equal-tailed $(1 - \alpha)$ prediction interval $[Q_j(\alpha/2), Q_j(1 - \alpha/2)]$.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::quantile`].
    pub fn interval(&self, test_idx: usize, alpha: f64) -> SoResult<(f64, f64)> {
        validate_alpha("alpha", alpha)?;
        let n = self.sorted_residuals.len();
        let raw_lo = 0.5 * alpha * ((n + 1) as f64);
        let k_lo = (raw_lo + 1e-12 * raw_lo).floor() as usize;
        let lo = if k_lo == 0 {
            f64::NEG_INFINITY
        } else {
            self.test_preds[test_idx]
                + self.test_scales[test_idx] * self.sorted_residuals[(k_lo - 1).min(n - 1)]
        };
        let hi = self.quantile(test_idx, 1.0 - 0.5 * alpha)?;
        Ok((lo, hi))
    }
}

/// Construct a Split Conformal Predictive System ([`CpsResult`], Vovk et al. 2019).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
pub fn conformal_predictive_system(
    cal_y: &[f64],
    cal_pred: &[f64],
    cal_scales: Option<&[f64]>,
    test_pred: &[f64],
    test_scales: Option<&[f64]>,
) -> SoResult<CpsResult> {
    validate_same_len_finite(
        "conformal_predictive_system calibration",
        "cal_y",
        cal_y,
        "cal_pred",
        cal_pred,
        1,
    )?;
    validate_non_empty_finite("test_pred", test_pred)?;

    let n = cal_y.len();
    let m = test_pred.len();
    let mut sorted_residuals = Vec::with_capacity(n);
    if let Some(sc) = cal_scales {
        if sc.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "conformal_predictive_system cal_scales".to_owned(),
                expected: n,
                actual: sc.len(),
            });
        }
        for (i, &s) in sc.iter().enumerate() {
            if !s.is_finite() || s <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "conformal_predictive_system: cal_scales[{i}] must be finite and > 0, got {s}"
                )));
            }
            sorted_residuals.push((cal_y[i] - cal_pred[i]) / s);
        }
    } else {
        for i in 0..n {
            sorted_residuals.push(cal_y[i] - cal_pred[i]);
        }
    }
    sorted_residuals.sort_unstable_by(f64::total_cmp);

    let resolved_test_scales = if let Some(sc) = test_scales {
        if sc.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "conformal_predictive_system test_scales".to_owned(),
                expected: m,
                actual: sc.len(),
            });
        }
        for (j, &s) in sc.iter().enumerate() {
            if !s.is_finite() || s <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "conformal_predictive_system: test_scales[{j}] must be finite and > 0, got {s}"
                )));
            }
        }
        sc.to_vec()
    } else {
        vec![1.0_f64; m]
    };

    Ok(CpsResult {
        sorted_residuals,
        test_preds: test_pred.to_vec(),
        test_scales: resolved_test_scales,
    })
}

/// Upper confidence bound method for Risk-Controlling Prediction Sets ([`rcps_threshold`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RcpsBound {
    /// Combined Hoeffding–Bentkus UCB (Bates et al. 2021).
    HoeffdingBentkus,
    /// Waudby-Smith–Ramdas (2024) hedged capital betting martingale UCB.
    WaudbySmithRamdas,
}

/// Output of [`rcps_threshold`] (Bates, Angelopoulos, Lei, Malik & Jordan 2021).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RcpsResult {
    /// Selected risk-controlling threshold $\hat{\lambda}$ (`None` if no threshold satisfies $\hat{R}^+ < \alpha$).
    pub lambda_hat: Option<f64>,
    /// Index of `lambda_hat` inside `lambdas`.
    pub selected_index: Option<usize>,
    /// Empirical risk $\hat{R}_m = \frac{1}{n}\sum_{i=1}^n L_{i, m}$ at each threshold.
    pub empirical_risks: Vec<f64>,
    /// Upper confidence bound $\hat{R}^+(\lambda_m; \delta)$ at each threshold.
    pub upper_confidence_bounds: Vec<f64>,
    /// Target risk level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Failure probability $\delta \in (0, 1)$.
    pub delta: f64,
    /// UCB bound family applied.
    pub bound: RcpsBound,
}

fn hb_tail_prob(r: f64, b: f64, n: usize) -> f64 {
    let nf = n as f64;
    let h1 = xlogy(r, r / b) + xlogy(1.0 - r, (1.0 - r) / (1.0 - b));
    let p_hoeff = (-nf * h1).exp();
    let k = ((nf * r - 1e-12).ceil().max(0.0) as usize).min(n);
    let binom_cdf = if k >= n {
        1.0
    } else {
        betainc((n - k) as f64, (k + 1) as f64, 1.0 - b)
    };
    let p_bentkus = (E * binom_cdf).min(1.0);
    p_hoeff.min(p_bentkus)
}

fn rcps_ucb_hoeffding_bentkus(r: f64, n: usize, delta: f64) -> SoResult<f64> {
    // Mandatory #142 #4 guard: short-circuit r >= 1.0 before calling brent_root.
    if r >= 1.0 - 1e-15 {
        return Ok(1.0);
    }
    let b_hi = 1.0 - 1e-15;
    if hb_tail_prob(r, b_hi, n) > delta {
        return Ok(1.0);
    }
    let b_lo = (r + 1e-15).min(b_hi);
    if b_lo >= b_hi || hb_tail_prob(r, b_lo, n) <= delta {
        return Ok(r.clamp(0.0, 1.0));
    }
    let root = brent_root(|b| hb_tail_prob(r, b, n) - delta, b_lo, b_hi, 1e-12, 200)?;
    Ok(root.clamp(r, 1.0))
}

fn rcps_ucb_wsr(col_losses: &[f64], r: f64, delta: f64) -> SoResult<f64> {
    // Mandatory #142 #4 guard: short-circuit r >= 1.0 before calling brent_root.
    if r >= 1.0 - 1e-12 {
        return Ok(1.0);
    }
    let n = col_losses.len();
    let nf = n as f64;
    let log_inv_delta = (1.0 / delta).ln();

    // Predictable running moments mu_t, sigma_t^2 and raw stakes nu_tilde_t.
    let mut nu_tilde = Vec::with_capacity(n);
    let mut sum_l = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for (t, &lt) in col_losses.iter().enumerate() {
        let denom = (t + 1) as f64;
        let mu_t = (0.5 + sum_l) / denom;
        let var_t = (0.25 + sum_sq) / denom;
        let raw = (2.0 * log_inv_delta / (nf * var_t)).sqrt();
        nu_tilde.push(raw);
        sum_l += lt;
        let diff = lt - mu_t;
        sum_sq += diff * diff;
    }

    let log_wealth = |b: f64| -> f64 {
        let cap = 0.75 / (1.0 - b);
        let mut acc = 0.0_f64;
        let mut max_w = f64::NEG_INFINITY;
        for (&lt, &nt) in col_losses.iter().zip(nu_tilde.iter()) {
            let nu = nt.min(cap);
            acc += (nu * (b - lt)).ln_1p();
            if acc > max_w {
                max_w = acc;
            }
        }
        max_w - log_inv_delta
    };

    let b_hi = 1.0 - 1e-12;
    if log_wealth(b_hi) <= 0.0 {
        return Ok(1.0);
    }
    let b_lo = r.clamp(0.0, b_hi);
    if log_wealth(b_lo) >= 0.0 {
        return Ok(b_lo);
    }
    let root = brent_root(log_wealth, b_lo, b_hi, 1e-12, 200)?;
    Ok(root.clamp(r, 1.0))
}

/// Risk-Controlling Prediction Sets (`RCPS`, Bates et al. 2021) monotone threshold selection.
///
/// Given bounded calibration loss matrix `losses` ($n \times M$, entries in $[0, 1]$) evaluated
/// across sorted thresholds `lambdas` ($\lambda_1 < \dots < \lambda_M$), computes upper confidence
/// bounds $\hat{R}^+(\lambda_m; \delta)$ and traverses from the lowest-risk conservative end
/// toward higher risk, stopping immediately before the first index with $\hat{R}^+ \ge \alpha$
/// (guaranteeing $\mathbb{P}(R(\hat{\lambda}) \le \alpha) \ge 1 - \delta$ without multiple-testing
/// adjustment).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
/// [`SoError::InvalidInput`], or [`SoError::NonFiniteInput`].
pub fn rcps_threshold(
    losses: MatRef<'_, f64>,
    lambdas: &[f64],
    alpha: f64,
    delta: f64,
    bound: RcpsBound,
) -> SoResult<RcpsResult> {
    let n = losses.nrows();
    let m = losses.ncols();
    if n == 0 || m == 0 {
        return Err(SoError::InsufficientObservations {
            context: "rcps_threshold losses".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if lambdas.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "rcps_threshold lambdas".to_owned(),
            expected: m,
            actual: lambdas.len(),
        });
    }
    validate_non_empty_finite("lambdas", lambdas)?;
    for w in lambdas.windows(2) {
        if w[1] <= w[0] {
            return Err(SoError::InvalidInput(
                "rcps_threshold requires strictly increasing lambdas".to_owned(),
            ));
        }
    }
    validate_alpha("alpha", alpha)?;
    validate_alpha("delta", delta)?;
    validate_finite_mat("losses", losses)?;

    let nf = n as f64;
    let mut empirical_risks = Vec::with_capacity(m);
    let mut upper_confidence_bounds = Vec::with_capacity(m);
    let mut col_buf = vec![0.0_f64; n];

    for col in 0..m {
        let mut acc = NeumaierSum::new();
        for row in 0..n {
            let v = losses[(row, col)];
            if !(0.0..=1.0).contains(&v) {
                return Err(SoError::InvalidInput(format!(
                    "rcps_threshold: losses[({row}, {col})] = {v} lies outside [0, 1]"
                )));
            }
            col_buf[row] = v;
            acc.add(v);
        }
        let r_hat = (acc.sum() / nf).clamp(0.0, 1.0);
        let ucb = match bound {
            RcpsBound::HoeffdingBentkus => rcps_ucb_hoeffding_bentkus(r_hat, n, delta)?,
            RcpsBound::WaudbySmithRamdas => rcps_ucb_wsr(&col_buf, r_hat, delta)?,
        };
        empirical_risks.push(r_hat);
        upper_confidence_bounds.push(ucb);
    }

    // Traverse from the lowest-risk conservative end toward higher risk, stopping before
    // the first index where UCB >= alpha.
    let forward = empirical_risks[0] <= empirical_risks[m - 1];
    let mut selected_index: Option<usize> = None;
    if forward {
        for (idx, &ucb) in upper_confidence_bounds.iter().enumerate() {
            if ucb < alpha {
                selected_index = Some(idx);
            } else {
                break;
            }
        }
    } else {
        for idx in (0..m).rev() {
            if upper_confidence_bounds[idx] < alpha {
                selected_index = Some(idx);
            } else {
                break;
            }
        }
    }

    let lambda_hat = selected_index.map(|idx| lambdas[idx]);
    Ok(RcpsResult {
        lambda_hat,
        selected_index,
        empirical_risks,
        upper_confidence_bounds,
        alpha,
        delta,
        bound,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_conformal_and_cqr_achieve_finite_sample_coverage() {
        let mut rng = SoRng::seed(2026);
        let n_cal = 500;
        let n_test = 1000;
        // Heavy-tailed Student-like heteroskedastic noise: y = 2x + (1 + |x|) * noise
        let draw_xy = |r: &mut SoRng| {
            let x = r.standard_normal();
            let scale = 1.0 + x.abs();
            let y = 2.0 * x + scale * r.standard_normal();
            (x, y, scale)
        };

        let mut cal_y = Vec::with_capacity(n_cal);
        let mut cal_pred = Vec::with_capacity(n_cal);
        let mut cal_q_lo = Vec::with_capacity(n_cal);
        let mut cal_q_hi = Vec::with_capacity(n_cal);
        for _ in 0..n_cal {
            let (x, y, s) = draw_xy(&mut rng);
            cal_y.push(y);
            cal_pred.push(2.0 * x);
            cal_q_lo.push(2.0 * x - 1.2 * s);
            cal_q_hi.push(2.0 * x + 1.2 * s);
        }

        let mut test_y = Vec::with_capacity(n_test);
        let mut test_pred = Vec::with_capacity(n_test);
        let mut test_q_lo = Vec::with_capacity(n_test);
        let mut test_q_hi = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let (x, y, s) = draw_xy(&mut rng);
            test_y.push(y);
            test_pred.push(2.0 * x);
            test_q_lo.push(2.0 * x - 1.2 * s);
            test_q_hi.push(2.0 * x + 1.2 * s);
        }

        let sc = split_conformal_regression(&cal_y, &cal_pred, &test_pred, 0.10).unwrap();
        let cov_sc = sc.coverage(&test_y).unwrap();
        assert!((0.86..=0.95).contains(&cov_sc), "split cov={cov_sc}");

        let cqr =
            cqr_intervals(&cal_y, &cal_q_lo, &cal_q_hi, &test_q_lo, &test_q_hi, 0.10).unwrap();
        let cov_cqr = cqr.coverage(&test_y).unwrap();
        assert!((0.86..=0.95).contains(&cov_cqr), "cqr cov={cov_cqr}");
        // CQR adapts to heteroskedasticity and produces tighter average intervals than constant-width split conformal!
        assert!(
            cqr.mean_width() < sc.mean_width(),
            "CQR width {} >= Split width {}",
            cqr.mean_width(),
            sc.mean_width()
        );
    }

    #[test]
    fn jackknife_plus_and_aps_verify_coverage_bounds() {
        let mut rng = SoRng::seed(314);
        let n = 60;
        let m = 200;
        let y_train: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let sum_y: f64 = y_train.iter().sum();
        // LOO mean predictor: mu_{-i} = (sum_y - y_i) / (n - 1)
        let loo_preds: Vec<f64> = y_train
            .iter()
            .map(|&yi| (sum_y - yi) / ((n - 1) as f64))
            .collect();
        let loo_resids: Vec<f64> = y_train
            .iter()
            .zip(loo_preds.iter())
            .map(|(&yi, &pi)| (yi - pi).abs())
            .collect();
        let loo_test = Mat::from_fn(m, n, |_, i| loo_preds[i]);
        let y_test: Vec<f64> = (0..m).map(|_| rng.standard_normal()).collect();

        let jp = jackknife_plus_intervals(&loo_resids, loo_test.as_ref(), 0.10).unwrap();
        let cov_jp = jp.coverage(&y_test).unwrap();
        assert!(cov_jp >= 0.80, "jackknife+ cov={cov_jp}");

        // 3-class APS (deterministic & randomized)
        let k = 3;
        let n_cal = 400;
        let n_test = 600;
        let sample_class_probs = |r: &mut SoRng| -> ([f64; 3], usize) {
            let logits = [
                r.standard_normal(),
                r.standard_normal(),
                r.standard_normal(),
            ];
            let max_l = logits[0].max(logits[1]).max(logits[2]);
            let exps = [
                (logits[0] - max_l).exp(),
                (logits[1] - max_l).exp(),
                (logits[2] - max_l).exp(),
            ];
            let s = exps[0] + exps[1] + exps[2];
            let p = [exps[0] / s, exps[1] / s, exps[2] / s];
            let u = r.next_f64();
            let y = if u < p[0] {
                0
            } else if u < p[0] + p[1] {
                1
            } else {
                2
            };
            (p, y)
        };

        let mut cal_p = Mat::<f64>::zeros(n_cal, k);
        let mut cal_y = Vec::with_capacity(n_cal);
        for i in 0..n_cal {
            let (p, y) = sample_class_probs(&mut rng);
            for c in 0..k {
                cal_p[(i, c)] = p[c];
            }
            cal_y.push(y);
        }
        let mut test_p = Mat::<f64>::zeros(n_test, k);
        let mut test_y = Vec::with_capacity(n_test);
        for j in 0..n_test {
            let (p, y) = sample_class_probs(&mut rng);
            for c in 0..k {
                test_p[(j, c)] = p[c];
            }
            test_y.push(y);
        }

        let aps_det =
            adaptive_prediction_sets(cal_p.as_ref(), &cal_y, test_p.as_ref(), 0.10, false, None)
                .unwrap();
        let cov_det = aps_det.coverage(&test_y).unwrap();
        assert!(cov_det >= 0.87, "APS det cov={cov_det}");

        let mut aps_rng = SoRng::seed(999);
        let aps_rand = adaptive_prediction_sets(
            cal_p.as_ref(),
            &cal_y,
            test_p.as_ref(),
            0.10,
            true,
            Some(&mut aps_rng),
        )
        .unwrap();
        let cov_rand = aps_rand.coverage(&test_y).unwrap();
        assert!((0.85..=0.95).contains(&cov_rand), "APS rand cov={cov_rand}");
        assert!(aps_rand.mean_set_size() <= aps_det.mean_set_size() + 0.05);
    }
}
