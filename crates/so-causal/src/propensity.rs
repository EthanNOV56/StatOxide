//! Propensity-score calibration, overlap trimming, Hájek IPW normalization, and Kish
//! effective sample size (ESS) diagnostics ([`PropensityProcessor`]).
//!
//! Supports uncalibrated, cross-fitted/in-sample Isotonic ([`IsotonicCalibrator`]) and
//! Platt sigmoid calibration; `None`, `Fixed`, `Quantile`, and Crump et al. (2009)
//! variance-optimal overlap trimming; clipping; `doubleml`-parity Hájek IPW normalization;
//! and Kish ESS diagnostics for treated, control, ATE, and overlap-weighted populations.

use std::fmt;

use serde::{Deserialize, Serialize};
use so_core::{
    ConfigBuilder, SoError, SoResult, SoRng, validate_finite_slice, validate_non_empty,
    validate_probability,
};
use so_learners::IsotonicCalibrator;
use so_special::{expit, logit, softplus};

use crate::classical::crump_overlap_mask;
use crate::utils::{
    build_folds, subset_slice, validate_binary_slice, validate_propensity_clip, validate_vec_len,
};

/// Post-hoc probability calibration strategy applied to raw propensity estimates $\hat{e}(X)$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PropensityCalibration {
    /// Leave raw propensity scores uncalibrated (default).
    #[default]
    None,
    /// Monotone PAVA probability calibration via [`IsotonicCalibrator`].
    /// When `cv == true`, calibration is fit out-of-fold across cross-fitting folds.
    Isotonic {
        /// Whether to perform out-of-fold cross-validated calibration.
        cv: bool,
    },
    /// Platt (1999) regularized sigmoid calibration on logit-transformed scores.
    /// When `cv == true`, calibration is fit out-of-fold across cross-fitting folds.
    Platt {
        /// Whether to perform out-of-fold cross-validated calibration.
        cv: bool,
    },
}

/// Overlap support trimming strategy applied to calibrated propensity scores $\tilde{e}(X)$.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PropensityTrim {
    /// Retain all observations (default).
    #[default]
    None,
    /// Retain observations with $\tilde{e}_i \in [\alpha, 1 - \alpha]$ for $\alpha \in (0, 0.5)$.
    Fixed(f64),
    /// Retain observations within symmetric empirical quantiles $[Q_q(\tilde{e}), Q_{1-q}(\tilde{e})]$
    /// for $q \in (0, 0.5)$.
    Quantile(f64),
    /// Variance-optimal Crump, Hotz, Imbens & Mitnik (2009) overlap threshold.
    Crump,
}

/// Configuration for [`PropensityProcessor`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropensityConfig {
    /// Calibration strategy (`None`, `Isotonic { cv }`, or `Platt { cv }`).
    pub calibration: PropensityCalibration,
    /// Overlap trimming rule (`None`, `Fixed`, `Quantile`, or `Crump`).
    pub trim: PropensityTrim,
    /// Symmetric clipping margin $c_{\text{clip}} \in (0, 0.5)$ (default `0.01`).
    pub clip: f64,
    /// Apply `doubleml`-parity Hájek IPW normalization so $\frac{1}{n}\sum \mathbf{1}\{D_i=d\}/\hat{p}_{d,i} = 1$.
    pub normalize_ipw: bool,
    /// Deterministic seed used when `cv == true` and explicit folds are not supplied (default `42`).
    pub seed: u64,
}

impl Default for PropensityConfig {
    fn default() -> Self {
        Self {
            calibration: PropensityCalibration::None,
            trim: PropensityTrim::None,
            clip: 0.01,
            normalize_ipw: false,
            seed: 42,
        }
    }
}

impl PropensityConfig {
    /// Create a fluent [`PropensityConfigBuilder`].
    #[must_use]
    pub fn builder() -> PropensityConfigBuilder {
        PropensityConfigBuilder::default()
    }

    /// Validate all fields of [`PropensityConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid clipping or trimming thresholds.
    pub fn validate(&self) -> SoResult<()> {
        validate_propensity_clip("PropensityConfig::clip", self.clip)?;
        match self.trim {
            PropensityTrim::None | PropensityTrim::Crump => Ok(()),
            PropensityTrim::Fixed(alpha) => {
                validate_propensity_clip("PropensityTrim::Fixed", alpha)
            }
            PropensityTrim::Quantile(q) => validate_propensity_clip("PropensityTrim::Quantile", q),
        }
    }
}

/// Fluent [`ConfigBuilder`] for [`PropensityConfig`].
#[derive(Debug, Clone, Default)]
pub struct PropensityConfigBuilder {
    config: PropensityConfig,
}

impl PropensityConfigBuilder {
    /// Set propensity calibration strategy.
    #[must_use]
    pub fn with_calibration(mut self, calibration: PropensityCalibration) -> Self {
        self.config.calibration = calibration;
        self
    }

    /// Set overlap trimming rule.
    #[must_use]
    pub fn with_trim(mut self, trim: PropensityTrim) -> Self {
        self.config.trim = trim;
        self
    }

    /// Set symmetric propensity clipping margin in `(0, 0.5)`.
    #[must_use]
    pub fn with_clip(mut self, clip: f64) -> Self {
        self.config.clip = clip;
        self
    }

    /// Enable or disable Hájek IPW normalization.
    #[must_use]
    pub fn with_normalize_ipw(mut self, normalize_ipw: bool) -> Self {
        self.config.normalize_ipw = normalize_ipw;
        self
    }

    /// Set deterministic RNG seed for fallback CV splits.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for PropensityConfigBuilder {
    type Config = PropensityConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Complete propensity processing output and overlap Kish ESS diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropensityResult {
    /// Input raw propensity scores $\hat{e}$.
    pub raw: Vec<f64>,
    /// Post-calibration propensity scores $\tilde{e}$ prior to clipping/normalization.
    pub calibrated: Vec<f64>,
    /// Clipped (and optionally Hájek-normalized) propensity scores $\check{e}$ used in estimation.
    pub processed: Vec<f64>,
    /// Overlap retention mask (`true` = retained).
    pub keep_mask: Vec<bool>,
    /// Number of retained observations $|S|$.
    pub n_kept: usize,
    /// Number of trimmed observations $n - |S|$.
    pub n_trimmed: usize,
    /// Number of calibrated scores outside $[10^{-12}, 1 - 10^{-12}]$.
    pub n_extreme: usize,
    /// Applied lower and upper trimming bounds `(low, high)`.
    pub trim_bounds: (f64, f64),
    /// Treated-arm IPW Kish ESS on retained observations.
    pub ess_treated: f64,
    /// Control-arm IPW Kish ESS on retained observations.
    pub ess_control: f64,
    /// Combined ATE Kish ESS ($\text{ESS}_1 + \text{ESS}_0$).
    pub ess_ate: f64,
    /// Overlap-weighted (Li–Morgan–Zaslavsky) Kish ESS on retained observations.
    pub ess_overlap: f64,
    /// Fitted in-sample Platt parameters `(a, b)` when `PropensityCalibration::Platt { cv: false }` is used.
    pub platt_params: Option<(f64, f64)>,
}

impl PropensityResult {
    /// Format a concise human-readable diagnostic summary.
    #[must_use]
    pub fn summary(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for PropensityResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PropensityResult(n={}, kept={}, trimmed={}, extreme={}, bounds=[{:.4}, {:.4}], ESS_1={:.1}, ESS_0={:.1}, ESS_ATE={:.1}, ESS_OW={:.1})",
            self.raw.len(),
            self.n_kept,
            self.n_trimmed,
            self.n_extreme,
            self.trim_bounds.0,
            self.trim_bounds.1,
            self.ess_treated,
            self.ess_control,
            self.ess_ate,
            self.ess_overlap
        )
    }
}

/// Linear-interpolated empirical quantile (Type 7) on a non-empty finite slice.
pub(crate) fn empirical_quantile(vals: &[f64], q: f64) -> f64 {
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Fit Platt (1999) sigmoid calibration $(a, b)$ minimizing smoothed logistic cross-entropy
/// on logit-transformed scores $z_i = \operatorname{logit}(\operatorname{clamp}(\hat{e}_i, 10^{-12}, 1-10^{-12}))$.
fn fit_platt_params(e_raw: &[f64], d: &[f64]) -> SoResult<(f64, f64)> {
    let n = e_raw.len();
    let mut n_pos = 0.0_f64;
    for &di in d {
        if di >= 0.5 {
            n_pos += 1.0;
        }
    }
    let n_neg = (n as f64) - n_pos;
    let t_pos = (n_pos + 1.0) / (n_pos + 2.0);
    let t_neg = 1.0 / (n_neg + 2.0);

    let z: Vec<f64> = e_raw
        .iter()
        .map(|&p| logit(p.clamp(1e-12, 1.0 - 1e-12)))
        .collect();
    let t: Vec<f64> = d
        .iter()
        .map(|&di| if di >= 0.5 { t_pos } else { t_neg })
        .collect();

    let ridge = 1e-8_f64;
    let eval_obj = |a: f64, b: f64| -> f64 {
        let mut loss = 0.5 * ridge * (a * a + b * b);
        for (&zi, &ti) in z.iter().zip(t.iter()) {
            let s = (a * zi + b).clamp(-500.0, 500.0);
            loss += ti * softplus(-s) + (1.0 - ti) * softplus(s);
        }
        loss
    };

    let mut a = 1.0_f64;
    let mut b = ((n_pos + 1.0) / (n_neg + 1.0)).ln();
    let mut f_cur = eval_obj(a, b);

    for _ in 0..100 {
        let mut ga = ridge * a;
        let mut gb = ridge * b;
        let mut haa = ridge;
        let mut hab = 0.0_f64;
        let mut hbb = ridge;

        for (&zi, &ti) in z.iter().zip(t.iter()) {
            let s = (a * zi + b).clamp(-500.0, 500.0);
            let p = expit(s);
            let diff = p - ti;
            let w = (p * (1.0 - p)).max(1e-12);
            ga += diff * zi;
            gb += diff;
            haa += w * zi * zi;
            hab += w * zi;
            hbb += w;
        }

        if ga.abs().max(gb.abs()) <= 1e-10 {
            break;
        }

        let mut det = haa * hbb - hab * hab;
        let mut damp = 1e-10_f64;
        while det <= 1e-14 && damp <= 1e4 {
            det = (haa + damp) * (hbb + damp) - hab * hab;
            damp *= 10.0;
        }
        if det <= 1e-14 {
            break;
        }
        let haa_d = haa + if damp > 1e-10 { damp / 10.0 } else { 0.0 };
        let hbb_d = hbb + if damp > 1e-10 { damp / 10.0 } else { 0.0 };
        let da = -(hbb_d * ga - hab * gb) / det;
        let db = -(-hab * ga + haa_d * gb) / det;

        let slope = ga * da + gb * db;
        if slope >= 0.0 {
            break;
        }

        let mut step = 1.0_f64;
        let mut accepted = false;
        for _ in 0..40 {
            let a_try = a + step * da;
            let b_try = b + step * db;
            let f_try = eval_obj(a_try, b_try);
            if f_try.is_finite() && f_try <= f_cur + 1e-4 * step * slope {
                a = a_try;
                b = b_try;
                f_cur = f_try;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted || (step * da).abs().max((step * db).abs()) <= 1e-12 {
            break;
        }
    }

    if !a.is_finite() || !b.is_finite() {
        return Err(SoError::NumericalInstability(
            "PropensityProcessor Platt calibration produced non-finite parameters".to_owned(),
        ));
    }
    Ok((a, b))
}

fn predict_platt(e_raw: &[f64], a: f64, b: f64) -> Vec<f64> {
    e_raw
        .iter()
        .map(|&p| {
            let z = logit(p.clamp(1e-12, 1.0 - 1e-12));
            expit((a * z + b).clamp(-500.0, 500.0))
        })
        .collect()
}

fn kish_ess(weights: &[f64]) -> f64 {
    let mut sum_w = 0.0_f64;
    let mut sum_w2 = 0.0_f64;
    for &w in weights {
        sum_w += w;
        sum_w2 += w * w;
    }
    if sum_w2 <= 0.0 || !sum_w.is_finite() || !sum_w2.is_finite() {
        0.0
    } else {
        (sum_w * sum_w) / sum_w2
    }
}

/// Apply single-arm Hájek IPW normalization for arm indicator `ind` ($\in \{0, 1\}$)
/// and positive arm propensities `m_hat`, scaling $\tilde{m}_i = \hat{m}_i \cdot \bar{w}$
/// where $\bar{w} = \frac{1}{|S|}\sum_{i \in S} \text{ind}_i / \hat{m}_i$.
pub(crate) fn normalize_ipw_single_arm(
    ind: &[f64],
    m_hat: &[f64],
    keep: Option<&[bool]>,
) -> SoResult<Vec<f64>> {
    let n = ind.len();
    validate_vec_len("normalize_ipw_single_arm m_hat", m_hat.len(), n)?;
    let mut sum_w = 0.0_f64;
    let mut n_active = 0usize;
    for i in 0..n {
        if keep.is_none_or(|k| k[i]) {
            n_active += 1;
            if ind[i] >= 0.5 {
                sum_w += 1.0 / m_hat[i];
            }
        }
    }
    if n_active == 0 || sum_w <= 0.0 || !sum_w.is_finite() {
        return Err(SoError::InsufficientObservations {
            context: "normalize_ipw_single_arm active arm units".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let mean_w = sum_w / (n_active as f64);
    Ok(m_hat.iter().map(|&m| m * mean_w).collect())
}

/// Unified propensity-score post-processing pipeline for binary treatments.
#[derive(Debug, Clone, Copy, Default)]
pub struct PropensityProcessor;

impl PropensityProcessor {
    /// Create a fluent [`PropensityConfigBuilder`].
    #[must_use]
    pub fn builder() -> PropensityConfigBuilder {
        PropensityConfigBuilder::default()
    }

    /// Process raw propensity estimates `e_raw` given binary treatment indicators `d`,
    /// optional cross-fitting `folds` (used when `cv == true`), and [`PropensityConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid probabilities, non-binary treatment vector, invalid config,
    /// malformed folds, or degenerate retained sample under Hájek IPW normalization.
    pub fn process(
        e_raw: &[f64],
        d: &[f64],
        folds: Option<&[Vec<usize>]>,
        config: &PropensityConfig,
    ) -> SoResult<PropensityResult> {
        config.validate()?;
        validate_non_empty("PropensityProcessor::process e_raw", e_raw)?;
        validate_vec_len("PropensityProcessor::process d", d.len(), e_raw.len())?;
        validate_finite_slice("PropensityProcessor::process e_raw", e_raw)?;
        for &p in e_raw {
            validate_probability("PropensityProcessor::process e_raw", p)?;
        }
        validate_binary_slice("PropensityProcessor::process d", d)?;

        let n = e_raw.len();
        let mut platt_params = None;

        // 1. Calibration
        let calibrated: Vec<f64> = match config.calibration {
            PropensityCalibration::None => e_raw.to_vec(),
            PropensityCalibration::Isotonic { cv: false } => {
                let cal = IsotonicCalibrator::fit(e_raw, d, None)?;
                cal.calibrate_unclipped(e_raw)?
            }
            PropensityCalibration::Platt { cv: false } => {
                let (a, b) = fit_platt_params(e_raw, d)?;
                platt_params = Some((a, b));
                predict_platt(e_raw, a, b)
            }
            PropensityCalibration::Isotonic { cv: true }
            | PropensityCalibration::Platt { cv: true } => {
                let owned_folds;
                let active_folds: &[Vec<usize>] = if let Some(f) = folds {
                    if f.len() < 2 {
                        return Err(SoError::InvalidInput(format!(
                            "PropensityProcessor: CV calibration requires at least 2 folds, got {}",
                            f.len()
                        )));
                    }
                    f
                } else {
                    let strata: Vec<i32> = d.iter().map(|&v| i32::from(v >= 0.5)).collect();
                    let mut rng = SoRng::seed(config.seed);
                    let k_folds = 5.min(n).max(2);
                    owned_folds = build_folds(n, k_folds, Some(&strata), None, &mut rng)?;
                    &owned_folds
                };

                let mut out = vec![0.0_f64; n];
                let mut seen = vec![false; n];
                for val_rows in active_folds {
                    let mut is_val = vec![false; n];
                    for &idx in val_rows {
                        if idx >= n {
                            return Err(SoError::InvalidInput(format!(
                                "PropensityProcessor: fold index {idx} out of bounds for n={n}"
                            )));
                        }
                        is_val[idx] = true;
                    }
                    let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
                    if train_rows.len() < 2 {
                        return Err(SoError::InsufficientObservations {
                            context: "PropensityProcessor CV calibration training fold".to_owned(),
                            required: 2,
                            actual: train_rows.len(),
                        });
                    }
                    let e_tr = subset_slice(e_raw, &train_rows);
                    let d_tr = subset_slice(d, &train_rows);
                    let e_val = subset_slice(e_raw, val_rows);
                    let preds = match config.calibration {
                        PropensityCalibration::Isotonic { .. } => {
                            let cal = IsotonicCalibrator::fit(&e_tr, &d_tr, None)?;
                            cal.calibrate_unclipped(&e_val)?
                        }
                        PropensityCalibration::Platt { .. } => {
                            let (a, b) = fit_platt_params(&e_tr, &d_tr)?;
                            predict_platt(&e_val, a, b)
                        }
                        PropensityCalibration::None => e_val,
                    };
                    for (&idx, val) in val_rows.iter().zip(preds) {
                        out[idx] = val;
                        seen[idx] = true;
                    }
                }
                for i in 0..n {
                    if !seen[i] {
                        out[i] = e_raw[i];
                    }
                }
                out
            }
        };

        // 2. Trim mask
        let (keep_mask, trim_bounds) = match config.trim {
            PropensityTrim::None => (vec![true; n], (0.0, 1.0)),
            PropensityTrim::Fixed(alpha) => {
                let lo = alpha;
                let hi = 1.0 - alpha;
                let mask = calibrated.iter().map(|&p| p >= lo && p <= hi).collect();
                (mask, (lo, hi))
            }
            PropensityTrim::Quantile(q) => {
                let lo = empirical_quantile(&calibrated, q);
                let hi = empirical_quantile(&calibrated, 1.0 - q);
                let mask = calibrated.iter().map(|&p| p >= lo && p <= hi).collect();
                (mask, (lo, hi))
            }
            PropensityTrim::Crump => {
                let om = crump_overlap_mask(&calibrated, None)?;
                (om.mask, (om.threshold, 1.0 - om.threshold))
            }
        };
        let n_kept = keep_mask.iter().filter(|&&k| k).count();
        let n_trimmed = n - n_kept;

        // 3. Extreme score count + clip + optional Hájek IPW normalization
        let n_extreme = calibrated
            .iter()
            .filter(|&&p| !(1e-12..=(1.0 - 1e-12)).contains(&p))
            .count();

        let clipped: Vec<f64> = calibrated
            .iter()
            .map(|&p| p.clamp(config.clip, 1.0 - config.clip))
            .collect();

        let processed = if config.normalize_ipw {
            if n_kept == 0 {
                return Err(SoError::InsufficientObservations {
                    context: "PropensityProcessor::process normalize_ipw retained observations"
                        .to_owned(),
                    required: 1,
                    actual: 0,
                });
            }
            let mut sum_w1 = 0.0_f64;
            let mut sum_w0 = 0.0_f64;
            for i in 0..n {
                if keep_mask[i] {
                    if d[i] >= 0.5 {
                        sum_w1 += 1.0 / clipped[i];
                    } else {
                        sum_w0 += 1.0 / (1.0 - clipped[i]);
                    }
                }
            }
            if sum_w1 <= 0.0 || sum_w0 <= 0.0 {
                return Err(SoError::InsufficientObservations {
                    context: "PropensityProcessor::process normalize_ipw requires retained treated and control units".to_owned(),
                    required: 1,
                    actual: 0,
                });
            }
            let nf = n_kept as f64;
            let w1_bar = sum_w1 / nf;
            let w0_bar = sum_w0 / nf;
            (0..n)
                .map(|i| {
                    if d[i] >= 0.5 {
                        clipped[i] * w1_bar
                    } else {
                        1.0 - (1.0 - clipped[i]) * w0_bar
                    }
                })
                .collect()
        } else {
            clipped.clone()
        };

        // 4. Overlap Kish ESS on retained S using clipped propensities
        let mut w1_vec = Vec::with_capacity(n_kept);
        let mut w0_vec = Vec::with_capacity(n_kept);
        let mut wow_vec = Vec::with_capacity(n_kept);
        for i in 0..n {
            if keep_mask[i] {
                let ei = clipped[i];
                if d[i] >= 0.5 {
                    w1_vec.push(1.0 / ei);
                    wow_vec.push(1.0 - ei);
                } else {
                    w0_vec.push(1.0 / (1.0 - ei));
                    wow_vec.push(ei);
                }
            }
        }
        let ess_treated = kish_ess(&w1_vec);
        let ess_control = kish_ess(&w0_vec);
        let ess_ate = ess_treated + ess_control;
        let ess_overlap = kish_ess(&wow_vec);

        Ok(PropensityResult {
            raw: e_raw.to_vec(),
            calibrated,
            processed,
            keep_mask,
            n_kept,
            n_trimmed,
            n_extreme,
            trim_bounds,
            ess_treated,
            ess_control,
            ess_ate,
            ess_overlap,
            platt_params,
        })
    }
}
