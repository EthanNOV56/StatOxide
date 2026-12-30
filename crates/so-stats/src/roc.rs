//! Sun & Xu (2014) $O(N \log N)$ tie-exact DeLong ROC curve, AUC confidence intervals,
//! paired and unpaired DeLong ROC comparison tests, McClish partial AUC, Precision–Recall
//! curves (Average Precision and exact closed-form Davis–Goadrich AUC), optimal diagnostic
//! cutoffs, and Pencina Net Reclassification Improvement (NRI) / Integrated Discrimination
//! Improvement (IDI).
//!
//! Matches R `pROC` (`roc`, `ci.auc`, `roc.test`, `coords`, `auc(..., partial.auc=...)`),
//! R `PRROC` (Davis–Goadrich PRC integral), and `sklearn.metrics.average_precision_score`.

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfInt, SoError, SoResult, validate_finite_slice, validate_non_negative,
};
use so_dist::{ContinuousDist, StudentT};
use so_linalg::{Mat, MatRef, symmetrize, validate_finite_mat};
use so_special::{NeumaierSum, expit, logit, norm_cdf, norm_ppf, norm_sf};

use crate::descriptive::{QuantileMethod, quantile, validate_alpha};

/// Score orientation convention mapping diagnostic scores to positive cases (`label == 1`)
/// versus negative controls (`label == 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RocDirection {
    /// Controls have lower scores than cases (`controls < cases`, higher score predicts positive).
    #[default]
    ControlsLtCases,
    /// Controls have higher scores than cases (`controls > cases`, lower score predicts positive).
    ControlsGtCases,
    /// Automatically choose orientation from sample medians (`pROC` default rule:
    /// `ControlsLtCases` if `median(controls) <= median(cases)`, else `ControlsGtCases`).
    Auto,
}

/// Confidence interval method for a single-curve DeLong AUC estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AucCiMethod {
    /// Standard Wald interval using DeLong standard error, clamped to `\[0, 1\]`
    /// (`pROC::ci.auc(..., method = "delong")`).
    #[default]
    DeLong,
    /// Logit-transformed delta-method interval mapped back through `expit`.
    Logit,
}

/// Axis along which [`partial_auc`] integrates the ROC curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartialAucFocus {
    /// Integrate sensitivity (TPR) over a false-positive-rate window `\[lo, hi\]`.
    Fpr,
    /// Integrate sensitivity (TPR) over a specificity window `\[lo, hi\]`
    /// (equivalent to `Fpr` over `\[1 - hi, 1 - lo\]`).
    #[default]
    Specificity,
    /// Integrate specificity over a sensitivity (TPR) window `\[lo, hi\]`.
    Sensitivity,
}

/// Integration rule for Precision–Recall Area Under the Curve ([`prc_auc`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrcAucMethod {
    /// Stepwise average precision $\sum_g (R_g - R_{g-1}) P_g$
    /// (`sklearn.metrics.average_precision_score`).
    AveragePrecision,
    /// Exact non-linear hyperbolic ROC-to-PR interpolation integral (Davis & Goadrich 2006 / `PRROC`).
    #[default]
    DavisGoadrich,
}

/// Optimality criterion for selecting a diagnostic threshold in [`optimal_roc_cutoff`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CutoffCriterion {
    /// Maximize Youden's $J = \mathrm{Sens} + \mathrm{Spec} - 1$.
    #[default]
    Youden,
    /// Minimize squared Euclidean distance $(1 - \mathrm{Sens})^2 + (1 - \mathrm{Spec})^2$
    /// to the top-left corner $(0, 1)$.
    ClosestTopLeft,
    /// Maximize $F_1 = 2\,\mathrm{TP} / (2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN})$.
    F1Max,
    /// Maximize cost-weighted net benefit $\mathrm{Sens} + r\,\mathrm{Spec} - 1$, where
    /// $r = \frac{c_{\mathrm{FP}}(1 - \pi)}{c_{\mathrm{FN}}\pi}$.
    CostWeighted {
        /// False-positive misclassification cost ($> 0$).
        fp_cost: f64,
        /// False-negative misclassification cost ($> 0$).
        fn_cost: f64,
        /// Optional prevalence $\pi \in (0, 1)$; defaults to empirical $m / (m + n)$.
        prevalence: Option<f64>,
    },
}

/// Full empirical ROC operating-point curve and AUC summary returned by [`roc_curve`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RocCurveResult {
    /// Distinct thresholds (in original score scale), beginning with sentinel `±inf`.
    pub thresholds: Vec<f64>,
    /// True-positive rate (sensitivity) at each threshold.
    pub tpr: Vec<f64>,
    /// False-positive rate ($1 - \mathrm{specificity}$) at each threshold.
    pub fpr: Vec<f64>,
    /// Specificity at each threshold.
    pub specificity: Vec<f64>,
    /// Positive predictive value (precision) at each threshold (`1.0` at the sentinel point).
    pub ppv: Vec<f64>,
    /// Negative predictive value at each threshold (`1.0` when no negatives are predicted).
    pub npv: Vec<f64>,
    /// Exact Mann–Whitney / trapezoidal empirical AUC in `\[0, 1\]`.
    pub auc: f64,
    /// Resolved score orientation (`ControlsLtCases` or `ControlsGtCases`).
    pub direction: RocDirection,
    /// Number of positive cases ($m$).
    pub n_pos: usize,
    /// Number of negative controls ($n$).
    pub n_neg: usize,
}

/// Single-curve DeLong AUC variance and confidence interval returned by [`delong_roc_ci`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeLongCiResult {
    /// Empirical AUC $\hat{\theta} \in \[0, 1\]$.
    pub auc: f64,
    /// DeLong standard error $\sqrt{\hat{v}}$.
    pub std_error: f64,
    /// DeLong variance $\hat{v} = s_{10}^2 / m + s_{01}^2 / n$.
    pub variance: f64,
    /// Two-sided $(1 - \alpha)$ confidence interval for the AUC.
    pub conf_int: ConfInt,
    /// Interval construction method (`DeLong` or `Logit`).
    pub method: AucCiMethod,
    /// Resolved score orientation.
    pub direction: RocDirection,
    /// Number of positive cases ($m$).
    pub n_pos: usize,
    /// Number of negative controls ($n$).
    pub n_neg: usize,
}

/// Multi-marker $K \times K$ DeLong AUC covariance matrix returned by [`delong_covariance_matrix`].
#[derive(Debug, Clone, PartialEq)]
pub struct DeLongCovResult {
    /// Empirical AUC for each of the $K$ markers.
    pub aucs: Vec<f64>,
    /// Symmetric $K \times K$ DeLong covariance matrix $S = S_{10} / m + S_{01} / n$.
    pub covariance: Mat<f64>,
    /// Number of positive cases ($m$).
    pub n_pos: usize,
    /// Number of negative controls ($n$).
    pub n_neg: usize,
}

/// Result of a paired or unpaired two-curve DeLong ROC test ([`delong_roc_test`],
/// [`delong_test_paired`], [`delong_test_unpaired`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeLongTestResult {
    /// Empirical AUC of the first marker.
    pub auc_1: f64,
    /// Empirical AUC of the second marker.
    pub auc_2: f64,
    /// Observed difference $\hat{\theta}_1 - \hat{\theta}_2$.
    pub diff: f64,
    /// Standard error of $\hat{\theta}_1 - \hat{\theta}_2$.
    pub std_error: f64,
    /// Estimated DeLong covariance $\operatorname{Cov}(\hat{\theta}_1, \hat{\theta}_2)$
    /// (`Some(...)` for paired tests, `None` for unpaired tests).
    pub cov_12: Option<f64>,
    /// Test statistic ($Z$ for paired, Welch–Satterthwaite $t$ for unpaired).
    pub statistic: f64,
    /// Degrees of freedom (`None` for paired normal test; `Some(nu_sw)` for unpaired Student-$t$).
    pub df: Option<f64>,
    /// Tail $p$-value in `\[0, 1\]`.
    pub p_value: f64,
    /// Two-sided $(1 - \alpha)$ confidence interval for $\theta_1 - \theta_2$.
    pub conf_int: ConfInt,
    /// Alternative hypothesis direction.
    pub alternative: Alternative,
    /// Whether the comparison is paired (`true`) or unpaired (`false`).
    pub paired: bool,
}

/// Partial ROC AUC summary returned by [`partial_auc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartialAucResult {
    /// Raw partial area integrated over the specified window.
    pub partial_auc: f64,
    /// McClish (1989) standardized partial AUC when `mcclish_correct == true`
    /// (unclamped to match `pROC::auc(..., partial.auc.correct = TRUE)`).
    pub corrected_partial_auc: Option<f64>,
    /// Integration axis (`Fpr`, `Specificity`, or `Sensitivity`).
    pub focus: PartialAucFocus,
    /// Requested integration window `(lo, hi)`.
    pub range: (f64, f64),
    /// Chance-diagonal baseline partial area $A_{\min} = \frac{1}{2}(e_1^2 - e_0^2)$.
    pub min_area: f64,
    /// Maximum possible partial area $A_{\max} = e_1 - e_0$.
    pub max_area: f64,
}

/// Precision–Recall curve and AUC metrics returned by [`prc_curve`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrcCurveResult {
    /// Distinct thresholds corresponding to each operating point (anchor `±inf` at index `0`).
    pub thresholds: Vec<f64>,
    /// Precision at each point (anchored at `P_0 = P_1`).
    pub precision: Vec<f64>,
    /// Recall at each point (anchored at `R_0 = 0.0`).
    pub recall: Vec<f64>,
    /// Stepwise Average Precision (`sklearn.metrics.average_precision_score`).
    pub auc_ap: f64,
    /// Exact non-linear Davis–Goadrich PRC-AUC (`PRROC`).
    pub auc_davis_goadrich: f64,
    /// Number of positive cases ($m$).
    pub n_pos: usize,
    /// Number of negative controls ($n$).
    pub n_neg: usize,
}

/// Optimal diagnostic cutoff returned by [`optimal_roc_cutoff`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimalCutoffResult {
    /// Selected cutoff threshold in the original score scale.
    pub threshold: f64,
    /// Sensitivity (TPR) at the selected operating point.
    pub sensitivity: f64,
    /// Specificity ($1 - \mathrm{FPR}$) at the selected operating point.
    pub specificity: f64,
    /// Positive predictive value at the selected operating point.
    pub ppv: f64,
    /// Negative predictive value at the selected operating point.
    pub npv: f64,
    /// Objective value achieved at the selected operating point.
    pub score: f64,
    /// Optimality criterion applied.
    pub criterion: CutoffCriterion,
    /// Resolved score orientation.
    pub direction: RocDirection,
}

/// Net Reclassification Improvement (NRI) and Integrated Discrimination Improvement (IDI)
/// returned by [`nri_idi`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NriIdiResult {
    /// Overall Net Reclassification Improvement $\widehat{\mathrm{NRI}} = \widehat{\mathrm{NRI}}_+ + \widehat{\mathrm{NRI}}_-$.
    pub nri: f64,
    /// Event (case) NRI component $\widehat{\mathrm{NRI}}_+ = \bar{u}_1 - \bar{d}_1$.
    pub nri_events: f64,
    /// Non-event (control) NRI component $\widehat{\mathrm{NRI}}_- = \bar{d}_0 - \bar{u}_0$.
    pub nri_nonevents: f64,
    /// Asymptotic standard error of $\widehat{\mathrm{NRI}}$.
    pub nri_se: f64,
    /// Wald $z$-statistic for $H_0: \mathrm{NRI} = 0$.
    pub nri_z: f64,
    /// Two-sided normal $p$-value for NRI.
    pub nri_p_value: f64,
    /// Two-sided $(1 - \alpha)$ Wald confidence interval for NRI.
    pub nri_ci: ConfInt,
    /// Integrated Discrimination Improvement $\widehat{\mathrm{IDI}} = \overline{\Delta p}_1 - \overline{\Delta p}_0$.
    pub idi: f64,
    /// Asymptotic standard error of $\widehat{\mathrm{IDI}}$.
    pub idi_se: f64,
    /// Wald $z$-statistic for $H_0: \mathrm{IDI} = 0$.
    pub idi_z: f64,
    /// Two-sided normal $p$-value for IDI.
    pub idi_p_value: f64,
    /// Two-sided $(1 - \alpha)$ Wald confidence interval for IDI.
    pub idi_ci: ConfInt,
    /// Number of events ($m$).
    pub n_events: usize,
    /// Number of non-events ($n$).
    pub n_nonevents: usize,
}

/// Validate binary labels `{0, 1}` and finite scores, returning `(n_pos, n_neg)`.
fn validate_binary_scores(
    context: &str,
    labels: &[u8],
    scores: &[f64],
) -> SoResult<(usize, usize)> {
    if labels.len() != scores.len() {
        return Err(SoError::DimensionMismatch {
            context: context.to_owned(),
            expected: labels.len(),
            actual: scores.len(),
        });
    }
    if labels.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 2,
            actual: 0,
        });
    }
    validate_finite_slice("scores", scores)?;
    let mut n_pos = 0usize;
    let mut n_neg = 0usize;
    for (idx, &y) in labels.iter().enumerate() {
        match y {
            0 => n_neg += 1,
            1 => n_pos += 1,
            other => {
                return Err(SoError::InvalidInput(format!(
                    "{context}: labels[{idx}] must be 0 or 1, got {other}"
                )));
            }
        }
    }
    if n_pos == 0 || n_neg == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: requires both positive (1) and negative (0) labels, got n_pos={n_pos}, n_neg={n_neg}"
        )));
    }
    Ok((n_pos, n_neg))
}

/// Resolve `RocDirection::Auto` using the `pROC` median comparison rule.
fn resolve_direction(
    labels: &[u8],
    scores: &[f64],
    direction: RocDirection,
) -> SoResult<RocDirection> {
    match direction {
        RocDirection::ControlsLtCases | RocDirection::ControlsGtCases => Ok(direction),
        RocDirection::Auto => {
            let mut pos = Vec::new();
            let mut neg = Vec::new();
            for (&y, &s) in labels.iter().zip(scores.iter()) {
                if y == 1 {
                    pos.push(s);
                } else {
                    neg.push(s);
                }
            }
            let med_pos = quantile(&pos, 0.5, QuantileMethod::R7)?;
            let med_neg = quantile(&neg, 0.5, QuantileMethod::R7)?;
            if med_neg <= med_pos {
                Ok(RocDirection::ControlsLtCases)
            } else {
                Ok(RocDirection::ControlsGtCases)
            }
        }
    }
}

/// Single-sort Sun & Xu (2014) tie-exact DeLong structural placements `(auc, v10, v01)`.
fn delong_placements(
    labels: &[u8],
    scores: &[f64],
    n_pos: usize,
    n_neg: usize,
    resolved_dir: RocDirection,
) -> (f64, Vec<f64>, Vec<f64>) {
    let sign = match resolved_dir {
        RocDirection::ControlsGtCases => -1.0,
        RocDirection::ControlsLtCases | RocDirection::Auto => 1.0,
    };
    let n_total = labels.len();
    let mut items: Vec<(f64, bool, usize)> = Vec::with_capacity(n_total);
    let mut pos_idx = 0usize;
    let mut neg_idx = 0usize;
    for (&y, &s) in labels.iter().zip(scores.iter()) {
        let s_tilde = sign * s;
        if y == 1 {
            items.push((s_tilde, true, pos_idx));
            pos_idx += 1;
        } else {
            items.push((s_tilde, false, neg_idx));
            neg_idx += 1;
        }
    }
    items.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut v10 = vec![0.0_f64; n_pos];
    let mut v01 = vec![0.0_f64; n_neg];
    let inv_n = 1.0 / (n_neg as f64);
    let inv_m = 1.0 / (n_pos as f64);

    let mut pos_before = 0usize;
    let mut neg_before = 0usize;
    let mut a = 0usize;
    while a < n_total {
        let val = items[a].0;
        let mut b = a + 1;
        while b < n_total && items[b].0 == val {
            b += 1;
        }
        let mut pos_tie = 0usize;
        let mut neg_tie = 0usize;
        for &(_, is_pos, _) in &items[a..b] {
            if is_pos {
                pos_tie += 1;
            } else {
                neg_tie += 1;
            }
        }
        let pos_after = n_pos - pos_before - pos_tie;
        let p_val = ((neg_before as f64) + 0.5 * (neg_tie as f64)) * inv_n;
        let n_val = ((pos_after as f64) + 0.5 * (pos_tie as f64)) * inv_m;
        for &(_, is_pos, g_idx) in &items[a..b] {
            if is_pos {
                v10[g_idx] = p_val;
            } else {
                v01[g_idx] = n_val;
            }
        }
        pos_before += pos_tie;
        neg_before += neg_tie;
        a = b;
    }

    let mut acc = NeumaierSum::new();
    for &v in &v10 {
        acc.add(v);
    }
    let auc = (acc.sum() * inv_m).clamp(0.0, 1.0);
    (auc, v10, v01)
}

/// Compute single-curve DeLong variance $s_{10}^2 / m + s_{01}^2 / n$.
fn delong_single_variance(auc: f64, v10: &[f64], v01: &[f64]) -> f64 {
    let m = v10.len() as f64;
    let n = v01.len() as f64;
    let mut s10 = NeumaierSum::new();
    for &v in v10 {
        let d = v - auc;
        s10.add(d * d);
    }
    let mut s01 = NeumaierSum::new();
    for &v in v01 {
        let d = v - auc;
        s01.add(d * d);
    }
    let var = s10.sum() / (m * (m - 1.0)) + s01.sum() / (n * (n - 1.0));
    var.max(0.0)
}

/// Internal ROC operating-point table built from a single descending sort of `s_tilde`.
struct RocTable {
    thresholds: Vec<f64>,
    tp: Vec<usize>,
    fp: Vec<usize>,
    tpr: Vec<f64>,
    fpr: Vec<f64>,
    specificity: Vec<f64>,
    ppv: Vec<f64>,
    npv: Vec<f64>,
    auc: f64,
    direction: RocDirection,
    n_pos: usize,
    n_neg: usize,
}

fn build_roc_table(
    context: &str,
    labels: &[u8],
    scores: &[f64],
    direction: RocDirection,
) -> SoResult<RocTable> {
    let (n_pos, n_neg) = validate_binary_scores(context, labels, scores)?;
    let resolved = resolve_direction(labels, scores, direction)?;
    let sign = match resolved {
        RocDirection::ControlsGtCases => -1.0,
        RocDirection::ControlsLtCases | RocDirection::Auto => 1.0,
    };

    let n_total = labels.len();
    let mut pairs: Vec<(f64, u8)> = scores
        .iter()
        .zip(labels.iter())
        .map(|(&s, &y)| (sign * s, y))
        .collect();
    pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let sentinel = match resolved {
        RocDirection::ControlsGtCases => f64::NEG_INFINITY,
        RocDirection::ControlsLtCases | RocDirection::Auto => f64::INFINITY,
    };
    let mut thresholds = vec![sentinel];
    let mut tp_vec = vec![0usize];
    let mut fp_vec = vec![0usize];
    let mut tpr = vec![0.0_f64];
    let mut fpr = vec![0.0_f64];
    let mut specificity = vec![1.0_f64];
    let mut ppv = vec![1.0_f64];
    let mut npv = vec![(n_neg as f64) / (n_total as f64)];

    let inv_m = 1.0 / (n_pos as f64);
    let inv_n = 1.0 / (n_neg as f64);
    let mut tp_cum = 0usize;
    let mut fp_cum = 0usize;
    let mut area_acc = NeumaierSum::new();

    let mut i = 0usize;
    while i < n_total {
        let s_tilde = pairs[i].0;
        let prev_tpr = (tp_cum as f64) * inv_m;
        let prev_fpr = (fp_cum as f64) * inv_n;
        let mut j = i;
        while j < n_total && pairs[j].0 == s_tilde {
            if pairs[j].1 == 1 {
                tp_cum += 1;
            } else {
                fp_cum += 1;
            }
            j += 1;
        }
        let cur_tpr = (tp_cum as f64) * inv_m;
        let cur_fpr = (fp_cum as f64) * inv_n;
        let cur_spec = ((n_neg - fp_cum) as f64) * inv_n;
        let pred_pos = tp_cum + fp_cum;
        let cur_ppv = if pred_pos > 0 {
            (tp_cum as f64) / (pred_pos as f64)
        } else {
            1.0
        };
        let tn = n_neg - fp_cum;
        let fn_cnt = n_pos - tp_cum;
        let pred_neg = tn + fn_cnt;
        let cur_npv = if pred_neg > 0 {
            (tn as f64) / (pred_neg as f64)
        } else {
            1.0
        };

        area_acc.add(0.5 * (prev_tpr + cur_tpr) * (cur_fpr - prev_fpr));
        thresholds.push(sign * s_tilde);
        tp_vec.push(tp_cum);
        fp_vec.push(fp_cum);
        tpr.push(cur_tpr);
        fpr.push(cur_fpr);
        specificity.push(cur_spec);
        ppv.push(cur_ppv);
        npv.push(cur_npv);
        i = j;
    }

    Ok(RocTable {
        thresholds,
        tp: tp_vec,
        fp: fp_vec,
        tpr,
        fpr,
        specificity,
        ppv,
        npv,
        auc: area_acc.sum().clamp(0.0, 1.0),
        direction: resolved,
        n_pos,
        n_neg,
    })
}

/// Compute the empirical ROC curve and exact Mann–Whitney AUC in $O(N \log N)$ time.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `labels.len() != scores.len()`,
/// [`SoError::InsufficientObservations`] if inputs are empty, [`SoError::NonFiniteInput`]
/// if `scores` contains non-finite values, or [`SoError::InvalidInput`] if labels are not
/// binary `{0, 1}` or contain only one class.
pub fn roc_curve(
    labels: &[u8],
    scores: &[f64],
    direction: RocDirection,
) -> SoResult<RocCurveResult> {
    let tbl = build_roc_table("roc_curve", labels, scores, direction)?;
    Ok(RocCurveResult {
        thresholds: tbl.thresholds,
        tpr: tbl.tpr,
        fpr: tbl.fpr,
        specificity: tbl.specificity,
        ppv: tbl.ppv,
        npv: tbl.npv,
        auc: tbl.auc,
        direction: tbl.direction,
        n_pos: tbl.n_pos,
        n_neg: tbl.n_neg,
    })
}

/// Compute the exact $O(N \log N)$ Sun–Xu / DeLong AUC variance and $(1 - \alpha)$
/// confidence interval for a single diagnostic marker.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if fewer than 2 positives or 2 negatives
/// are present, or the validation errors of [`roc_curve`] / invalid `alpha`.
pub fn delong_roc_ci(
    labels: &[u8],
    scores: &[f64],
    direction: RocDirection,
    method: AucCiMethod,
    alpha: f64,
) -> SoResult<DeLongCiResult> {
    validate_alpha("alpha", alpha)?;
    let (n_pos, n_neg) = validate_binary_scores("delong_roc_ci", labels, scores)?;
    if n_pos < 2 || n_neg < 2 {
        return Err(SoError::InsufficientObservations {
            context: "delong_roc_ci (requires at least 2 positives and 2 negatives)".to_owned(),
            required: 2,
            actual: n_pos.min(n_neg),
        });
    }
    let resolved = resolve_direction(labels, scores, direction)?;
    let (auc, v10, v01) = delong_placements(labels, scores, n_pos, n_neg, resolved);
    let variance = delong_single_variance(auc, &v10, &v01);
    let std_error = variance.sqrt();
    let z = norm_ppf(1.0 - 0.5 * alpha);

    let (lower, upper) = match method {
        AucCiMethod::DeLong => (
            (auc - z * std_error).clamp(0.0, 1.0),
            (auc + z * std_error).clamp(0.0, 1.0),
        ),
        AucCiMethod::Logit => {
            if auc <= 0.0 {
                (0.0, 0.0)
            } else if auc >= 1.0 {
                (1.0, 1.0)
            } else if std_error == 0.0 {
                (auc, auc)
            } else {
                let eta = logit(auc);
                let se_eta = std_error / (auc * (1.0 - auc));
                (expit(eta - z * se_eta), expit(eta + z * se_eta))
            }
        }
    };
    let conf_int = ConfInt::new(lower, upper, 1.0 - alpha)?;

    Ok(DeLongCiResult {
        auc,
        std_error,
        variance,
        conf_int,
        method,
        direction: resolved,
        n_pos,
        n_neg,
    })
}

/// Compute the joint $K \times K$ DeLong covariance matrix across $K \ge 1$ correlated
/// markers evaluated on the same $N$ subjects (`scores_mat` has shape $N \times K$).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `scores_mat.ncols() == 0`,
/// [`SoError::DimensionMismatch`] if `labels.len() != scores_mat.nrows()`,
/// [`SoError::InsufficientObservations`] if $m < 2$ or $n < 2$, or
/// [`SoError::NonFiniteInput`] on non-finite matrix entries.
pub fn delong_covariance_matrix(
    labels: &[u8],
    scores_mat: MatRef<'_, f64>,
    direction: RocDirection,
) -> SoResult<DeLongCovResult> {
    let n_obs = scores_mat.nrows();
    let k = scores_mat.ncols();
    if k == 0 {
        return Err(SoError::InvalidInput(
            "delong_covariance_matrix: requires at least 1 marker column".to_owned(),
        ));
    }
    if labels.len() != n_obs {
        return Err(SoError::DimensionMismatch {
            context: "delong_covariance_matrix".to_owned(),
            expected: labels.len(),
            actual: n_obs,
        });
    }
    validate_finite_mat("scores_mat", scores_mat)?;

    let mut n_pos = 0usize;
    let mut n_neg = 0usize;
    for (idx, &y) in labels.iter().enumerate() {
        match y {
            0 => n_neg += 1,
            1 => n_pos += 1,
            other => {
                return Err(SoError::InvalidInput(format!(
                    "delong_covariance_matrix: labels[{idx}] must be 0 or 1, got {other}"
                )));
            }
        }
    }
    if n_pos < 2 || n_neg < 2 {
        return Err(SoError::InsufficientObservations {
            context: "delong_covariance_matrix (requires at least 2 positives and 2 negatives)"
                .to_owned(),
            required: 2,
            actual: n_pos.min(n_neg),
        });
    }

    let mut aucs = Vec::with_capacity(k);
    let mut v10_all: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut v01_all: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut col_buf = vec![0.0_f64; n_obs];

    for c in 0..k {
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = scores_mat[(i, c)];
        }
        let resolved = resolve_direction(labels, &col_buf, direction)?;
        let (auc, v10, v01) = delong_placements(labels, &col_buf, n_pos, n_neg, resolved);
        aucs.push(auc);
        v10_all.push(v10);
        v01_all.push(v01);
    }

    let mf = n_pos as f64;
    let nf = n_neg as f64;
    let scale_10 = 1.0 / (mf * (mf - 1.0));
    let scale_01 = 1.0 / (nf * (nf - 1.0));

    let mut cov = Mat::<f64>::zeros(k, k);
    for r in 0..k {
        for c in r..k {
            let mut s10 = NeumaierSum::new();
            for i in 0..n_pos {
                s10.add((v10_all[r][i] - aucs[r]) * (v10_all[c][i] - aucs[c]));
            }
            let mut s01 = NeumaierSum::new();
            for j in 0..n_neg {
                s01.add((v01_all[r][j] - aucs[r]) * (v01_all[c][j] - aucs[c]));
            }
            let val = s10.sum() * scale_10 + s01.sum() * scale_01;
            cov[(r, c)] = if r == c { val.max(0.0) } else { val };
            cov[(c, r)] = cov[(r, c)];
        }
    }
    symmetrize(&mut cov)?;

    Ok(DeLongCovResult {
        aucs,
        covariance: cov,
        n_pos,
        n_neg,
    })
}

/// Normal-distribution tail p-value helper for `Alternative`.
fn normal_alt_p_value(z: f64, alternative: Alternative) -> f64 {
    match alternative {
        Alternative::TwoSided => (2.0 * norm_sf(z.abs())).clamp(0.0, 1.0),
        Alternative::Greater => norm_sf(z).clamp(0.0, 1.0),
        Alternative::Less => norm_cdf(z).clamp(0.0, 1.0),
    }
}

/// Paired correlated two-curve DeLong ROC comparison test
/// (`pROC::roc.test(..., paired = TRUE, method = "delong")`).
///
/// Accumulates variance directly on difference placements to avoid
/// $S_{11} + S_{22} - 2 S_{12}$ catastrophic cancellation when markers closely coincide.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if slice lengths differ,
/// [`SoError::InsufficientObservations`] if $m < 2$ or $n < 2$, or validation errors.
pub fn delong_test_paired(
    labels: &[u8],
    scores_1: &[f64],
    scores_2: &[f64],
    direction: RocDirection,
    alternative: Alternative,
    alpha: f64,
) -> SoResult<DeLongTestResult> {
    validate_alpha("alpha", alpha)?;
    let (n_pos, n_neg) = validate_binary_scores("delong_test_paired", labels, scores_1)?;
    let _ = validate_binary_scores("delong_test_paired", labels, scores_2)?;
    if n_pos < 2 || n_neg < 2 {
        return Err(SoError::InsufficientObservations {
            context: "delong_test_paired (requires at least 2 positives and 2 negatives)"
                .to_owned(),
            required: 2,
            actual: n_pos.min(n_neg),
        });
    }

    let dir_1 = resolve_direction(labels, scores_1, direction)?;
    let dir_2 = resolve_direction(labels, scores_2, direction)?;
    let (auc_1, v10_1, v01_1) = delong_placements(labels, scores_1, n_pos, n_neg, dir_1);
    let (auc_2, v10_2, v01_2) = delong_placements(labels, scores_2, n_pos, n_neg, dir_2);
    let diff = auc_1 - auc_2;

    let mf = n_pos as f64;
    let nf = n_neg as f64;
    let mut d10_sq = NeumaierSum::new();
    for i in 0..n_pos {
        let d = (v10_1[i] - v10_2[i]) - diff;
        d10_sq.add(d * d);
    }
    let mut d01_sq = NeumaierSum::new();
    for j in 0..n_neg {
        let d = (v01_1[j] - v01_2[j]) - diff;
        d01_sq.add(d * d);
    }
    let v_delta = (d10_sq.sum() / (mf * (mf - 1.0)) + d01_sq.sum() / (nf * (nf - 1.0))).max(0.0);
    let s11 = delong_single_variance(auc_1, &v10_1, &v01_1);
    let s22 = delong_single_variance(auc_2, &v10_2, &v01_2);
    let cov_12 = 0.5 * (s11 + s22 - v_delta);
    let std_error = v_delta.sqrt();

    let (statistic, p_value, conf_int) = if std_error == 0.0 {
        if diff == 0.0 {
            (0.0, 1.0, ConfInt::new(0.0, 0.0, 1.0 - alpha)?)
        } else {
            let z_inf = f64::INFINITY.copysign(diff);
            let p = match alternative {
                Alternative::TwoSided => 0.0,
                Alternative::Greater => {
                    if diff > 0.0 {
                        0.0
                    } else {
                        1.0
                    }
                }
                Alternative::Less => {
                    if diff < 0.0 {
                        0.0
                    } else {
                        1.0
                    }
                }
            };
            (z_inf, p, ConfInt::new(diff, diff, 1.0 - alpha)?)
        }
    } else {
        let z = diff / std_error;
        let p = normal_alt_p_value(z, alternative);
        let z_crit = norm_ppf(1.0 - 0.5 * alpha);
        let ci = ConfInt::new(
            diff - z_crit * std_error,
            diff + z_crit * std_error,
            1.0 - alpha,
        )?;
        (z, p, ci)
    };

    Ok(DeLongTestResult {
        auc_1,
        auc_2,
        diff,
        std_error,
        cov_12: Some(cov_12),
        statistic,
        df: None,
        p_value,
        conf_int,
        alternative,
        paired: true,
    })
}

/// Unpaired independent two-curve DeLong ROC comparison test using the
/// Welch–Satterthwaite Student-$t$ approximation
/// (`pROC::roc.test(..., paired = FALSE, method = "delong")`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if either sample has fewer than 2 positives
/// or 2 negatives, or validation errors on labels, scores, or `alpha`.
pub fn delong_test_unpaired(
    labels_1: &[u8],
    scores_1: &[f64],
    labels_2: &[u8],
    scores_2: &[f64],
    direction: RocDirection,
    alternative: Alternative,
    alpha: f64,
) -> SoResult<DeLongTestResult> {
    validate_alpha("alpha", alpha)?;
    let (m1, n1) = validate_binary_scores("delong_test_unpaired (sample 1)", labels_1, scores_1)?;
    let (m2, n2) = validate_binary_scores("delong_test_unpaired (sample 2)", labels_2, scores_2)?;
    if m1 < 2 || n1 < 2 || m2 < 2 || n2 < 2 {
        return Err(SoError::InsufficientObservations {
            context: "delong_test_unpaired (requires >= 2 positives and >= 2 negatives per sample)"
                .to_owned(),
            required: 2,
            actual: m1.min(n1).min(m2).min(n2),
        });
    }

    let dir_1 = resolve_direction(labels_1, scores_1, direction)?;
    let dir_2 = resolve_direction(labels_2, scores_2, direction)?;
    let (auc_1, v10_1, v01_1) = delong_placements(labels_1, scores_1, m1, n1, dir_1);
    let (auc_2, v10_2, v01_2) = delong_placements(labels_2, scores_2, m2, n2, dir_2);
    let s_r = delong_single_variance(auc_1, &v10_1, &v01_1);
    let s_s = delong_single_variance(auc_2, &v10_2, &v01_2);
    let diff = auc_1 - auc_2;
    let v_tot = s_r + s_s;
    let std_error = v_tot.sqrt();

    let df1 = (m1 + n1 - 1) as f64;
    let df2 = (m2 + n2 - 1) as f64;
    let (statistic, df, p_value, conf_int) = if std_error == 0.0 {
        if diff == 0.0 {
            (
                0.0,
                Some(df1 + df2),
                1.0,
                ConfInt::new(0.0, 0.0, 1.0 - alpha)?,
            )
        } else {
            let t_inf = f64::INFINITY.copysign(diff);
            let p = match alternative {
                Alternative::TwoSided => 0.0,
                Alternative::Greater => {
                    if diff > 0.0 {
                        0.0
                    } else {
                        1.0
                    }
                }
                Alternative::Less => {
                    if diff < 0.0 {
                        0.0
                    } else {
                        1.0
                    }
                }
            };
            (
                t_inf,
                Some(df1 + df2),
                p,
                ConfInt::new(diff, diff, 1.0 - alpha)?,
            )
        }
    } else {
        let nu_sw = (v_tot * v_tot) / ((s_r * s_r) / df1 + (s_s * s_s) / df2);
        let t_stat = diff / std_error;
        let dist = StudentT::new(nu_sw)?;
        let p = match alternative {
            Alternative::TwoSided => (2.0 * dist.sf(t_stat.abs())).clamp(0.0, 1.0),
            Alternative::Greater => dist.sf(t_stat).clamp(0.0, 1.0),
            Alternative::Less => dist.cdf(t_stat).clamp(0.0, 1.0),
        };
        let t_crit = dist.ppf(1.0 - 0.5 * alpha);
        let ci = ConfInt::new(
            diff - t_crit * std_error,
            diff + t_crit * std_error,
            1.0 - alpha,
        )?;
        (t_stat, Some(nu_sw), p, ci)
    };

    Ok(DeLongTestResult {
        auc_1,
        auc_2,
        diff,
        std_error,
        cov_12: None,
        statistic,
        df,
        p_value,
        conf_int,
        alternative,
        paired: false,
    })
}

/// Unified entry point for paired and unpaired two-curve DeLong ROC comparison tests.
///
/// When `paired == true`, `labels_2` may be `None` (sharing `labels_1`) or `Some(l2)`
/// (validated to equal `labels_1`). When `paired == false`, `labels_2` must be `Some(l2)`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `paired == false` with `labels_2 == None`, or if
/// `paired == true` and `labels_2` does not match `labels_1`, plus the errors of
/// [`delong_test_paired`] / [`delong_test_unpaired`].
#[allow(
    clippy::too_many_arguments,
    reason = "Unified paired/unpaired DeLong ROC test dispatch preserving full R pROC::roc.test controls"
)]
pub fn delong_roc_test(
    labels_1: &[u8],
    scores_1: &[f64],
    labels_2: Option<&[u8]>,
    scores_2: &[f64],
    paired: bool,
    direction: RocDirection,
    alternative: Alternative,
    alpha: f64,
) -> SoResult<DeLongTestResult> {
    if paired {
        if let Some(l2) = labels_2
            && l2 != labels_1
        {
            return Err(SoError::InvalidInput(
                "delong_roc_test: paired test requires identical labels for both markers"
                    .to_owned(),
            ));
        }
        delong_test_paired(labels_1, scores_1, scores_2, direction, alternative, alpha)
    } else {
        let Some(l2) = labels_2 else {
            return Err(SoError::InvalidInput(
                "delong_roc_test: unpaired test requires labels_2 = Some(...)".to_owned(),
            ));
        };
        delong_test_unpaired(
            labels_1,
            scores_1,
            l2,
            scores_2,
            direction,
            alternative,
            alpha,
        )
    }
}

/// Linearly integrate piecewise-linear curve `(xs, ys)` over `\[lo, hi\]` where `xs` is
/// monotonically non-decreasing from `0.0` to `1.0`.
fn integrate_monotone_curve(xs: &[f64], ys: &[f64], lo: f64, hi: f64) -> f64 {
    let mut area = NeumaierSum::new();
    for g in 1..xs.len() {
        let x0 = xs[g - 1];
        let x1 = xs[g];
        let y0 = ys[g - 1];
        let y1 = ys[g];
        if x1 <= lo || x0 >= hi || x1 <= x0 {
            continue;
        }
        let a = x0.max(lo);
        let b = x1.min(hi);
        let dx = x1 - x0;
        let ya = y0 + (y1 - y0) * ((a - x0) / dx);
        let yb = y0 + (y1 - y0) * ((b - x0) / dx);
        area.add(0.5 * (ya + yb) * (b - a));
    }
    area.sum()
}

/// Compute the partial ROC AUC over a window `range = (lo, hi)` along FPR, specificity, or
/// sensitivity, with optional McClish (1989) standardization (`pROC` parity).
///
/// Both `Specificity \[s0, s1\]` and `Sensitivity \[s0, s1\]` map to $e_0 = 1 - s_1$,
/// $e_1 = 1 - s_0$ for $A_{\min} = \frac{1}{2}(e_1^2 - e_0^2)$, and the McClish-corrected
/// value is left unclamped when $A_{\mathrm{raw}} < A_{\min}$ to match R `pROC`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `range` fails `0.0 <= lo < hi <= 1.0`,
/// [`SoError::NonFiniteInput`] on non-finite range endpoints, or [`roc_curve`] errors.
pub fn partial_auc(
    labels: &[u8],
    scores: &[f64],
    direction: RocDirection,
    focus: PartialAucFocus,
    range: (f64, f64),
    mcclish_correct: bool,
) -> SoResult<PartialAucResult> {
    let (lo, hi) = range;
    if !lo.is_finite() || !hi.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "range".to_owned(),
            index: 0,
        });
    }
    if !(0.0..=1.0).contains(&lo) || !(0.0..=1.0).contains(&hi) || lo >= hi {
        return Err(SoError::InvalidInput(format!(
            "partial_auc: range must satisfy 0 <= lo < hi <= 1, got ({lo}, {hi})"
        )));
    }

    let tbl = build_roc_table("partial_auc", labels, scores, direction)?;
    let (e0, e1, raw_area) = match focus {
        PartialAucFocus::Fpr => {
            let area = integrate_monotone_curve(&tbl.fpr, &tbl.tpr, lo, hi);
            (lo, hi, area)
        }
        PartialAucFocus::Specificity => {
            let e0 = 1.0 - hi;
            let e1 = 1.0 - lo;
            let area = integrate_monotone_curve(&tbl.fpr, &tbl.tpr, e0, e1);
            (e0, e1, area)
        }
        PartialAucFocus::Sensitivity => {
            let e0 = 1.0 - hi;
            let e1 = 1.0 - lo;
            let area = integrate_monotone_curve(&tbl.tpr, &tbl.specificity, lo, hi);
            (e0, e1, area)
        }
    };

    let min_area = 0.5 * (e1 * e1 - e0 * e0);
    let max_area = e1 - e0;
    let corrected_partial_auc = if mcclish_correct {
        let denom = max_area - min_area;
        let corr = if denom > 0.0 {
            0.5 * (1.0 + (raw_area - min_area) / denom)
        } else {
            0.5
        };
        Some(corr)
    } else {
        None
    };

    Ok(PartialAucResult {
        partial_auc: raw_area,
        corrected_partial_auc,
        focus,
        range,
        min_area,
        max_area,
    })
}

/// Compute the Precision–Recall curve together with both stepwise Average Precision
/// (`sklearn.metrics.average_precision_score`) and exact non-linear Davis–Goadrich
/// PRC-AUC (`PRROC`) in $O(N \log N)$ time.
///
/// # Errors
///
/// Returns the input validation errors of [`roc_curve`].
pub fn prc_curve(
    labels: &[u8],
    scores: &[f64],
    direction: RocDirection,
) -> SoResult<PrcCurveResult> {
    let tbl = build_roc_table("prc_curve", labels, scores, direction)?;
    let g_len = tbl.thresholds.len();
    let m = tbl.n_pos as f64;

    let mut precision = Vec::with_capacity(g_len);
    let mut recall = Vec::with_capacity(g_len);

    // Anchor at recall = 0 with precision equal to the first non-sentinel operating point.
    let p_first = if g_len > 1 { tbl.ppv[1] } else { 1.0 };
    precision.push(p_first);
    recall.push(0.0);

    let mut ap_acc = NeumaierSum::new();
    let mut dg_acc = NeumaierSum::new();

    for g in 1..g_len {
        let tp_prev = tbl.tp[g - 1];
        let fp_prev = tbl.fp[g - 1];
        let tp_cur = tbl.tp[g];
        let fp_cur = tbl.fp[g];
        let r_prev = tbl.tpr[g - 1];
        let r_cur = tbl.tpr[g];
        let p_cur = tbl.ppv[g];

        precision.push(p_cur);
        recall.push(r_cur);

        let delta_tp = tp_cur - tp_prev;
        if delta_tp > 0 {
            ap_acc.add((r_cur - r_prev) * p_cur);
            let a_g = (tp_prev + fp_prev) as f64;
            let d_f = delta_tp as f64;
            let seg = if a_g == 0.0 {
                (d_f / m) * p_cur
            } else {
                let s_g = ((fp_cur - fp_prev) as f64) / d_f;
                let b_g = 1.0 + s_g;
                let t0 = tp_prev as f64;
                (d_f / b_g + ((b_g * t0 - a_g) / (b_g * b_g)) * ((b_g * d_f) / a_g).ln_1p()) / m
            };
            dg_acc.add(seg);
        }
    }

    Ok(PrcCurveResult {
        thresholds: tbl.thresholds,
        precision,
        recall,
        auc_ap: ap_acc.sum().clamp(0.0, 1.0),
        auc_davis_goadrich: dg_acc.sum().clamp(0.0, 1.0),
        n_pos: tbl.n_pos,
        n_neg: tbl.n_neg,
    })
}

/// Compute the Precision–Recall Area Under the Curve using either
/// [`PrcAucMethod::AveragePrecision`] or [`PrcAucMethod::DavisGoadrich`].
///
/// # Errors
///
/// Returns the input validation errors of [`roc_curve`].
pub fn prc_auc(
    labels: &[u8],
    scores: &[f64],
    direction: RocDirection,
    method: PrcAucMethod,
) -> SoResult<f64> {
    let prc = prc_curve(labels, scores, direction)?;
    Ok(match method {
        PrcAucMethod::AveragePrecision => prc.auc_ap,
        PrcAucMethod::DavisGoadrich => prc.auc_davis_goadrich,
    })
}

/// Select the optimal diagnostic threshold under Youden's $J$, closest-to-top-left,
/// maximum $F_1$, or cost-weighted net benefit (`pROC::coords(..., "best")` midpoint rule).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `CostWeighted` has non-positive costs or prevalence
/// outside `(0, 1)`, plus the validation errors of [`roc_curve`].
pub fn optimal_roc_cutoff(
    labels: &[u8],
    scores: &[f64],
    direction: RocDirection,
    criterion: CutoffCriterion,
) -> SoResult<OptimalCutoffResult> {
    let tbl = build_roc_table("optimal_roc_cutoff", labels, scores, direction)?;
    let r_cost = match criterion {
        CutoffCriterion::CostWeighted {
            fp_cost,
            fn_cost,
            prevalence,
        } => {
            if !fp_cost.is_finite() || fp_cost <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "optimal_roc_cutoff: fp_cost must be finite and > 0, got {fp_cost}"
                )));
            }
            if !fn_cost.is_finite() || fn_cost <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "optimal_roc_cutoff: fn_cost must be finite and > 0, got {fn_cost}"
                )));
            }
            let pi = match prevalence {
                Some(p) => {
                    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
                        return Err(SoError::InvalidInput(format!(
                            "optimal_roc_cutoff: prevalence must lie strictly in (0, 1), got {p}"
                        )));
                    }
                    p
                }
                None => (tbl.n_pos as f64) / ((tbl.n_pos + tbl.n_neg) as f64),
            };
            (fp_cost * (1.0 - pi)) / (fn_cost * pi)
        }
        _ => 1.0,
    };

    let n_pts = tbl.thresholds.len();
    let mut best_idx = 0usize;
    let mut best_obj = f64::NEG_INFINITY;

    for g in 0..n_pts {
        let sens = tbl.tpr[g];
        let spec = tbl.specificity[g];
        let obj = match criterion {
            CutoffCriterion::Youden => sens + spec - 1.0,
            CutoffCriterion::ClosestTopLeft => -((1.0 - sens).powi(2) + (1.0 - spec).powi(2)),
            CutoffCriterion::F1Max => {
                let tp = tbl.tp[g] as f64;
                let fp = tbl.fp[g] as f64;
                let fn_cnt = (tbl.n_pos - tbl.tp[g]) as f64;
                let denom = 2.0 * tp + fp + fn_cnt;
                if denom > 0.0 { (2.0 * tp) / denom } else { 0.0 }
            }
            CutoffCriterion::CostWeighted { .. } => sens + r_cost * spec - 1.0,
        };
        if obj > best_obj {
            best_obj = obj;
            best_idx = g;
        }
    }

    let threshold = if best_idx >= 1 && best_idx + 1 < n_pts {
        0.5 * (tbl.thresholds[best_idx] + tbl.thresholds[best_idx + 1])
    } else {
        tbl.thresholds[best_idx]
    };
    let score = match criterion {
        CutoffCriterion::ClosestTopLeft => -best_obj,
        _ => best_obj,
    };

    Ok(OptimalCutoffResult {
        threshold,
        sensitivity: tbl.tpr[best_idx],
        specificity: tbl.specificity[best_idx],
        ppv: tbl.ppv[best_idx],
        npv: tbl.npv[best_idx],
        score,
        criterion,
        direction: tbl.direction,
    })
}

/// Map a predicted probability into its category index when categorical NRI cutoffs are provided.
fn risk_category(p: f64, cutoffs: &[f64]) -> usize {
    let mut cat = 0usize;
    for &c in cutoffs {
        if p >= c {
            cat += 1;
        } else {
            break;
        }
    }
    cat
}

/// Compute Pencina et al. (2008 / 2011) Net Reclassification Improvement (categorical or
/// continuous NRI) and Integrated Discrimination Improvement (IDI) with Wald inference.
///
/// When `cutoffs` is `None`, computes continuous (category-free) NRI; when `Some(cuts)`,
/// `cuts` must be strictly increasing finite thresholds in `(0, 1)`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if input lengths differ,
/// [`SoError::InsufficientObservations`] if fewer than 2 events or 2 non-events exist,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] on
/// non-binary labels, probabilities outside `\[0, 1\]`, invalid `cutoffs`, or invalid `alpha`.
pub fn nri_idi(
    labels: &[u8],
    prob_old: &[f64],
    prob_new: &[f64],
    cutoffs: Option<&[f64]>,
    alpha: f64,
) -> SoResult<NriIdiResult> {
    validate_alpha("alpha", alpha)?;
    let (n_events, n_nonevents) = validate_binary_scores("nri_idi", labels, prob_old)?;
    let _ = validate_binary_scores("nri_idi", labels, prob_new)?;
    if n_events < 2 || n_nonevents < 2 {
        return Err(SoError::InsufficientObservations {
            context: "nri_idi (requires at least 2 events and 2 non-events)".to_owned(),
            required: 2,
            actual: n_events.min(n_nonevents),
        });
    }
    for (idx, (&po, &pn)) in prob_old.iter().zip(prob_new.iter()).enumerate() {
        validate_non_negative("prob_old", po)?;
        validate_non_negative("prob_new", pn)?;
        if po > 1.0 || pn > 1.0 {
            return Err(SoError::InvalidInput(format!(
                "nri_idi: probabilities at index {idx} must lie in [0, 1], got old={po}, new={pn}"
            )));
        }
    }
    if let Some(cuts) = cutoffs {
        if cuts.is_empty() {
            return Err(SoError::InvalidInput(
                "nri_idi: cutoffs slice must not be empty (pass None for continuous NRI)"
                    .to_owned(),
            ));
        }
        validate_finite_slice("cutoffs", cuts)?;
        for (idx, &c) in cuts.iter().enumerate() {
            if c <= 0.0 || c >= 1.0 {
                return Err(SoError::InvalidInput(format!(
                    "nri_idi: cutoffs[{idx}] must lie strictly in (0, 1), got {c}"
                )));
            }
            if idx > 0 && c <= cuts[idx - 1] {
                return Err(SoError::InvalidInput(
                    "nri_idi: cutoffs must be strictly increasing".to_owned(),
                ));
            }
        }
    }

    let mut up_1 = 0usize;
    let mut dn_1 = 0usize;
    let mut up_0 = 0usize;
    let mut dn_0 = 0usize;
    let mut dp_1 = Vec::with_capacity(n_events);
    let mut dp_0 = Vec::with_capacity(n_nonevents);

    for ((&y, &po), &pn) in labels.iter().zip(prob_old.iter()).zip(prob_new.iter()) {
        let (is_up, is_dn) = match cutoffs {
            Some(cuts) => {
                let c_old = risk_category(po, cuts);
                let c_new = risk_category(pn, cuts);
                (c_new > c_old, c_new < c_old)
            }
            None => (pn > po, pn < po),
        };
        let dp = pn - po;
        if y == 1 {
            if is_up {
                up_1 += 1;
            } else if is_dn {
                dn_1 += 1;
            }
            dp_1.push(dp);
        } else {
            if is_up {
                up_0 += 1;
            } else if is_dn {
                dn_0 += 1;
            }
            dp_0.push(dp);
        }
    }

    let mf = n_events as f64;
    let nf = n_nonevents as f64;
    let u1 = (up_1 as f64) / mf;
    let d1 = (dn_1 as f64) / mf;
    let u0 = (up_0 as f64) / nf;
    let d0 = (dn_0 as f64) / nf;

    let nri_events = u1 - d1;
    let nri_nonevents = d0 - u0;
    let nri = nri_events + nri_nonevents;
    let v_plus = (u1 + d1 - nri_events * nri_events) / mf;
    let v_minus = (d0 + u0 - nri_nonevents * nri_nonevents) / nf;
    let nri_se = (v_plus + v_minus).max(0.0).sqrt();

    let mut mean1_acc = NeumaierSum::new();
    for &v in &dp_1 {
        mean1_acc.add(v);
    }
    let mean1 = mean1_acc.sum() / mf;
    let mut ss1 = NeumaierSum::new();
    for &v in &dp_1 {
        let d = v - mean1;
        ss1.add(d * d);
    }
    let var1 = ss1.sum() / (mf - 1.0);

    let mut mean0_acc = NeumaierSum::new();
    for &v in &dp_0 {
        mean0_acc.add(v);
    }
    let mean0 = mean0_acc.sum() / nf;
    let mut ss0 = NeumaierSum::new();
    for &v in &dp_0 {
        let d = v - mean0;
        ss0.add(d * d);
    }
    let var0 = ss0.sum() / (nf - 1.0);

    let idi = mean1 - mean0;
    let idi_se = (var1 / mf + var0 / nf).max(0.0).sqrt();

    let z_crit = norm_ppf(1.0 - 0.5 * alpha);
    let (nri_z, nri_p_value, nri_ci) = if nri_se == 0.0 {
        let z = if nri == 0.0 {
            0.0
        } else {
            f64::INFINITY.copysign(nri)
        };
        let p = if nri == 0.0 { 1.0 } else { 0.0 };
        (z, p, ConfInt::new(nri, nri, 1.0 - alpha)?)
    } else {
        let z = nri / nri_se;
        let p = (2.0 * norm_sf(z.abs())).clamp(0.0, 1.0);
        let ci = ConfInt::new(nri - z_crit * nri_se, nri + z_crit * nri_se, 1.0 - alpha)?;
        (z, p, ci)
    };

    let (idi_z, idi_p_value, idi_ci) = if idi_se == 0.0 {
        let z = if idi == 0.0 {
            0.0
        } else {
            f64::INFINITY.copysign(idi)
        };
        let p = if idi == 0.0 { 1.0 } else { 0.0 };
        (z, p, ConfInt::new(idi, idi, 1.0 - alpha)?)
    } else {
        let z = idi / idi_se;
        let p = (2.0 * norm_sf(z.abs())).clamp(0.0, 1.0);
        let ci = ConfInt::new(idi - z_crit * idi_se, idi + z_crit * idi_se, 1.0 - alpha)?;
        (z, p, ci)
    };

    Ok(NriIdiResult {
        nri,
        nri_events,
        nri_nonevents,
        nri_se,
        nri_z,
        nri_p_value,
        nri_ci,
        idi,
        idi_se,
        idi_z,
        idi_p_value,
        idi_ci,
        n_events,
        n_nonevents,
    })
}
