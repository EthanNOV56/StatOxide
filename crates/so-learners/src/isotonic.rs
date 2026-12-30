//! Exact $O(n)$ weighted Pool Adjacent Violators Algorithm (PAVA) isotonic regression
//! and probability calibration (`IsotonicRegression` & `IsotonicCalibrator`).
//!
//! Implements de Leeuw (1977) secondary tie merging, stack-based $O(U)$ weighted PAVA,
//! plateau knot compression, piecewise-linear out-of-sample interpolation, and
//! [`IsotonicCalibrator`] implementing [`ProbPredictor`].

use std::fmt;

use serde::{Deserialize, Serialize};
use so_core::{
    ConfigBuilder, Predictable, SoError, SoResult, validate_finite_slice, validate_non_empty,
};
use so_linalg::{MatRef, validate_finite_mat};

use crate::traits::{Predictor, ProbPredictor};

/// Monotonicity direction for [`IsotonicRegression`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IsotonicDirection {
    /// Non-decreasing fit: $\hat{y}_i \le \hat{y}_j$ whenever $x_i \le x_j$ (default).
    #[default]
    Increasing,
    /// Non-increasing fit: $\hat{y}_i \ge \hat{y}_j$ whenever $x_i \le x_j$.
    Decreasing,
    /// Automatically select `Increasing` when Spearman $\hat{\rho}_S(x, y) \ge 0$, else `Decreasing`.
    Auto,
}

/// Out-of-bounds prediction behavior for queries outside $[x_{\min}, x_{\max}]$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IsotonicOutOfBounds {
    /// Clamp queries to the nearest endpoint prediction (default).
    #[default]
    Clip,
    /// Return `f64::NAN` for out-of-bounds queries.
    Nan,
    /// Return [`SoError::InvalidInput`] on any out-of-bounds query.
    Raise,
}

/// Hyperparameter configuration for [`IsotonicRegression`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IsotonicConfig {
    /// Monotonicity direction (`Increasing`, `Decreasing`, or `Auto`).
    pub direction: IsotonicDirection,
    /// Optional lower clamp $y_{\min}$ applied to fitted values.
    pub y_min: Option<f64>,
    /// Optional upper clamp $y_{\max}$ applied to fitted values.
    pub y_max: Option<f64>,
    /// Handling of out-of-domain prediction queries.
    pub out_of_bounds: IsotonicOutOfBounds,
}

impl Default for IsotonicConfig {
    fn default() -> Self {
        Self {
            direction: IsotonicDirection::Increasing,
            y_min: None,
            y_max: None,
            out_of_bounds: IsotonicOutOfBounds::Clip,
        }
    }
}

impl IsotonicConfig {
    /// Create a fluent [`IsotonicConfigBuilder`].
    #[must_use]
    pub fn builder() -> IsotonicConfigBuilder {
        IsotonicConfigBuilder::default()
    }

    /// Validate configuration bounds.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `y_min` or `y_max` is non-finite, or
    /// [`SoError::InvalidInput`] if `y_min > y_max`.
    pub fn validate(&self) -> SoResult<()> {
        if let Some(lo) = self.y_min
            && !lo.is_finite()
        {
            return Err(SoError::NonFiniteInput {
                name: "IsotonicConfig::y_min".to_owned(),
                index: 0,
            });
        }
        if let Some(hi) = self.y_max
            && !hi.is_finite()
        {
            return Err(SoError::NonFiniteInput {
                name: "IsotonicConfig::y_max".to_owned(),
                index: 0,
            });
        }
        if let (Some(lo), Some(hi)) = (self.y_min, self.y_max)
            && lo > hi
        {
            return Err(SoError::InvalidInput(format!(
                "IsotonicConfig: y_min ({lo}) must be <= y_max ({hi})"
            )));
        }
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`IsotonicConfig`].
#[derive(Debug, Clone, Default)]
pub struct IsotonicConfigBuilder {
    config: IsotonicConfig,
}

impl IsotonicConfigBuilder {
    /// Set monotonicity direction.
    #[must_use]
    pub fn with_direction(mut self, direction: IsotonicDirection) -> Self {
        self.config.direction = direction;
        self
    }

    /// Set optional lower value clamp `y_min`.
    #[must_use]
    pub fn with_y_min(mut self, y_min: Option<f64>) -> Self {
        self.config.y_min = y_min;
        self
    }

    /// Set optional upper value clamp `y_max`.
    #[must_use]
    pub fn with_y_max(mut self, y_max: Option<f64>) -> Self {
        self.config.y_max = y_max;
        self
    }

    /// Set out-of-bounds prediction handling.
    #[must_use]
    pub fn with_out_of_bounds(mut self, out_of_bounds: IsotonicOutOfBounds) -> Self {
        self.config.out_of_bounds = out_of_bounds;
        self
    }
}

impl ConfigBuilder for IsotonicConfigBuilder {
    type Config = IsotonicConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Compute average mid-ranks (1-based) for tie-aware Spearman correlation.
fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut ranks = vec![0.0_f64; n];
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && vals[order[j]].total_cmp(&vals[order[i]]).is_eq() {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    ranks
}

/// Local tie-averaging Spearman rank correlation $\hat{\rho}_S(x, y)$.
fn spearman_corr(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return 0.0;
    }
    let rx = average_ranks(x);
    let ry = average_ranks(y);
    let nf = n as f64;
    let mx = rx.iter().sum::<f64>() / nf;
    let my = ry.iter().sum::<f64>() / nf;
    let mut num = 0.0_f64;
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    for (&rxi, &ryi) in rx.iter().zip(ry.iter()) {
        let dx = rxi - mx;
        let dy = ryi - my;
        num += dx * dy;
        sx += dx * dx;
        sy += dy * dy;
    }
    let denom = (sx * sy).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy)]
struct PavaBlock {
    wy: f64,
    w: f64,
    mean: f64,
    len: usize,
}

/// Run $O(U)$ stack-based non-decreasing weighted PAVA on pre-sorted unique knots.
fn pava_increasing(y: &[f64], w: &[f64]) -> Vec<f64> {
    let u = y.len();
    let mut stack: Vec<PavaBlock> = Vec::with_capacity(u);
    for (&yi, &wi) in y.iter().zip(w.iter()) {
        let mut blk = PavaBlock {
            wy: wi * yi,
            w: wi,
            mean: yi,
            len: 1,
        };
        while let Some(prev) = stack.last().copied() {
            if prev.mean >= blk.mean {
                stack.pop();
                let new_w = prev.w + blk.w;
                let new_wy = prev.wy + blk.wy;
                blk = PavaBlock {
                    wy: new_wy,
                    w: new_w,
                    mean: new_wy / new_w,
                    len: prev.len + blk.len,
                };
            } else {
                break;
            }
        }
        stack.push(blk);
    }

    let mut out = Vec::with_capacity(u);
    for blk in stack {
        for _ in 0..blk.len {
            out.push(blk.mean);
        }
    }
    out
}

/// Extract a 1D slice from a single-column matrix regardless of memory layout.
fn extract_single_col(context: &str, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
    if x.ncols() != 1 {
        return Err(SoError::DimensionMismatch {
            context: format!("{context}: expected single-column matrix"),
            expected: 1,
            actual: x.ncols(),
        });
    }
    validate_finite_mat(context, x)?;
    if let Some(col_slice) = x.try_as_col_major_slice() {
        return Ok(col_slice.to_vec());
    }
    if let Some(row_slice) = x.try_as_row_major_slice() {
        return Ok(row_slice.to_vec());
    }
    Ok((0..x.nrows()).map(|i| x[(i, 0)]).collect())
}

/// Fitted exact $O(n)$ weighted Pool Adjacent Violators Algorithm (PAVA) isotonic regression model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IsotonicRegression {
    /// Compressed sorted knot abscissas $x_{\text{thresh}}$ (length $K \ge 1$).
    pub x_thresholds: Vec<f64>,
    /// Compressed fitted knot ordinates $y_{\text{thresh}}$ (length $K \ge 1$).
    pub y_thresholds: Vec<f64>,
    /// Resolved monotonicity direction (`true` = non-decreasing, `false` = non-increasing).
    pub increasing: bool,
    /// Out-of-bounds prediction behavior.
    pub out_of_bounds: IsotonicOutOfBounds,
    /// Minimum active training $x$.
    pub x_min: f64,
    /// Maximum active training $x$.
    pub x_max: f64,
    /// Optional lower clamp applied during fitting.
    pub y_min: Option<f64>,
    /// Optional upper clamp applied during fitting.
    pub y_max: Option<f64>,
    /// Number of active training observations ($w_i > 0$).
    pub n_obs: usize,
}

impl IsotonicRegression {
    /// Create a fluent [`IsotonicConfigBuilder`].
    #[must_use]
    pub fn builder() -> IsotonicConfigBuilder {
        IsotonicConfigBuilder::default()
    }

    /// Fit an exact weighted isotonic regression model on 1D arrays `(x, y)` with optional
    /// non-negative observation `weights`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty inputs, mismatched lengths, non-finite entries, negative
    /// weights, zero total active weight, or invalid configuration bounds.
    pub fn fit(
        x: &[f64],
        y: &[f64],
        weights: Option<&[f64]>,
        config: &IsotonicConfig,
    ) -> SoResult<Self> {
        config.validate()?;
        validate_non_empty("IsotonicRegression::fit x", x)?;
        if y.len() != x.len() {
            return Err(SoError::DimensionMismatch {
                context: "IsotonicRegression::fit y".to_owned(),
                expected: x.len(),
                actual: y.len(),
            });
        }
        validate_finite_slice("IsotonicRegression::fit x", x)?;
        validate_finite_slice("IsotonicRegression::fit y", y)?;

        if let Some(w) = weights {
            if w.len() != x.len() {
                return Err(SoError::DimensionMismatch {
                    context: "IsotonicRegression::fit weights".to_owned(),
                    expected: x.len(),
                    actual: w.len(),
                });
            }
            validate_finite_slice("IsotonicRegression::fit weights", w)?;
            for (idx, &wi) in w.iter().enumerate() {
                if wi < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "IsotonicRegression::fit: weights must be non-negative, got {wi} at index {idx}"
                    )));
                }
            }
        }

        let mut active: Vec<(f64, f64, f64)> = Vec::with_capacity(x.len());
        for i in 0..x.len() {
            let wi = weights.map_or(1.0, |w| w[i]);
            if wi > 0.0 {
                active.push((x[i], y[i], wi));
            }
        }
        if active.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: "IsotonicRegression::fit active observations (w > 0)".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        let n_obs = active.len();
        let increasing = match config.direction {
            IsotonicDirection::Increasing => true,
            IsotonicDirection::Decreasing => false,
            IsotonicDirection::Auto => {
                let ax: Vec<f64> = active.iter().map(|&(xi, _, _)| xi).collect();
                let ay: Vec<f64> = active.iter().map(|&(_, yi, _)| yi).collect();
                spearman_corr(&ax, &ay) >= 0.0
            }
        };

        // de Leeuw (1977) secondary tie merging: sort by (x, y) and pool identical x.
        active.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

        let mut ux = Vec::with_capacity(n_obs);
        let mut uy = Vec::with_capacity(n_obs);
        let mut uw = Vec::with_capacity(n_obs);

        let mut idx = 0usize;
        while idx < n_obs {
            let x_cur = active[idx].0;
            let mut w_sum = active[idx].2;
            let mut wy_sum = active[idx].2 * active[idx].1;
            idx += 1;
            while idx < n_obs && active[idx].0 == x_cur {
                w_sum += active[idx].2;
                wy_sum += active[idx].2 * active[idx].1;
                idx += 1;
            }
            ux.push(x_cur);
            uw.push(w_sum);
            uy.push(wy_sum / w_sum);
        }

        let u_len = ux.len();
        let mut y_hat = if increasing {
            pava_increasing(&uy, &uw)
        } else {
            uy.reverse();
            uw.reverse();
            let mut rev = pava_increasing(&uy, &uw);
            rev.reverse();
            rev
        };

        if let Some(lo) = config.y_min {
            for v in &mut y_hat {
                if *v < lo {
                    *v = lo;
                }
            }
        }
        if let Some(hi) = config.y_max {
            for v in &mut y_hat {
                if *v > hi {
                    *v = hi;
                }
            }
        }

        // Plateau compression: retain endpoints and boundary knots of constant segments.
        let mut x_thresholds = Vec::with_capacity(u_len);
        let mut y_thresholds = Vec::with_capacity(u_len);
        for u in 0..u_len {
            let keep =
                u == 0 || u + 1 == u_len || y_hat[u] != y_hat[u - 1] || y_hat[u] != y_hat[u + 1];
            if keep {
                x_thresholds.push(ux[u]);
                y_thresholds.push(y_hat[u]);
            }
        }

        let x_min = x_thresholds[0];
        let x_max = x_thresholds[x_thresholds.len() - 1];

        Ok(Self {
            x_thresholds,
            y_thresholds,
            increasing,
            out_of_bounds: config.out_of_bounds,
            x_min,
            x_max,
            y_min: config.y_min,
            y_max: config.y_max,
            n_obs,
        })
    }

    /// Fit an [`IsotonicRegression`] model from a single-column matrix `x` (`n x 1`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x.ncols() != 1` or [`Self::fit`] fails.
    pub fn fit_mat(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &IsotonicConfig,
    ) -> SoResult<Self> {
        let col = extract_single_col("IsotonicRegression::fit_mat", x)?;
        Self::fit(&col, y, weights, config)
    }

    /// Predict at a single scalar query `x_q`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `x_q` is non-finite, or
    /// [`SoError::InvalidInput`] if `x_q` is out of bounds and `out_of_bounds == Raise`.
    pub fn predict_one(&self, x_q: f64) -> SoResult<f64> {
        if !x_q.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "IsotonicRegression::predict x".to_owned(),
                index: 0,
            });
        }
        let k = self.x_thresholds.len();
        if k == 0 {
            return Err(SoError::InvalidInput(
                "IsotonicRegression has no fitted thresholds".to_owned(),
            ));
        }
        if x_q < self.x_min {
            return match self.out_of_bounds {
                IsotonicOutOfBounds::Clip => Ok(self.y_thresholds[0]),
                IsotonicOutOfBounds::Nan => Ok(f64::NAN),
                IsotonicOutOfBounds::Raise => Err(SoError::InvalidInput(format!(
                    "IsotonicRegression::predict: query {x_q} is below x_min {}",
                    self.x_min
                ))),
            };
        }
        if x_q > self.x_max {
            return match self.out_of_bounds {
                IsotonicOutOfBounds::Clip => Ok(self.y_thresholds[k - 1]),
                IsotonicOutOfBounds::Nan => Ok(f64::NAN),
                IsotonicOutOfBounds::Raise => Err(SoError::InvalidInput(format!(
                    "IsotonicRegression::predict: query {x_q} exceeds x_max {}",
                    self.x_max
                ))),
            };
        }
        if k == 1 {
            return Ok(self.y_thresholds[0]);
        }

        let pos = self.x_thresholds.partition_point(|&v| v <= x_q);
        if pos == 0 {
            return Ok(self.y_thresholds[0]);
        }
        if pos >= k {
            return Ok(self.y_thresholds[k - 1]);
        }
        let lo = pos - 1;
        let x0 = self.x_thresholds[lo];
        let x1 = self.x_thresholds[pos];
        let y0 = self.y_thresholds[lo];
        let y1 = self.y_thresholds[pos];
        let dx = x1 - x0;
        if dx <= 0.0 || x_q == x0 {
            Ok(y0)
        } else {
            Ok(y0 + ((x_q - x0) / dx) * (y1 - y0))
        }
    }

    /// Predict for every entry of a 1D query slice `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on non-finite queries or out-of-bounds under [`IsotonicOutOfBounds::Raise`].
    pub fn predict_slice(&self, x: &[f64]) -> SoResult<Vec<f64>> {
        let mut out = Vec::with_capacity(x.len());
        for (idx, &xq) in x.iter().enumerate() {
            if !xq.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "IsotonicRegression::predict_slice x".to_owned(),
                    index: idx,
                });
            }
            out.push(self.predict_one(xq)?);
        }
        Ok(out)
    }

    /// Format a concise human-readable summary of the fitted isotonic step/knot curve.
    #[must_use]
    pub fn summary(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for IsotonicRegression {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dir = if self.increasing {
            "increasing"
        } else {
            "decreasing"
        };
        write!(
            f,
            "IsotonicRegression(direction={dir}, n_obs={}, n_knots={}, domain=[{:.6}, {:.6}])",
            self.n_obs,
            self.x_thresholds.len(),
            self.x_min,
            self.x_max
        )
    }
}

impl Predictor for IsotonicRegression {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let col = extract_single_col("IsotonicRegression::predict", x)?;
        self.predict_slice(&col)
    }
}

impl Predictable<[f64]> for IsotonicRegression {
    type Output = Vec<f64>;

    fn predict(&self, input: &[f64]) -> SoResult<Self::Output> {
        self.predict_slice(input)
    }
}

impl<'a> Predictable<MatRef<'a, f64>> for IsotonicRegression {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'a, f64>) -> SoResult<Self::Output> {
        Predictor::predict(self, *input)
    }
}

/// Non-decreasing probability calibrator backed by [`IsotonicRegression`] (`[0, 1]`, clipped).
///
/// Implements [`ProbPredictor`] with probabilities clamped into `[1e-12, 1.0 - 1e-12]` so
/// downstream propensity-score weighting and log-likelihood consumers remain strictly finite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IsotonicCalibrator {
    inner: IsotonicRegression,
}

impl IsotonicCalibrator {
    /// Fit a monotone probability calibrator mapping uncalibrated `scores` to binary labels `y`
    /// in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `y` contains values outside `[0, 1]` or [`IsotonicRegression::fit`] fails.
    pub fn fit(scores: &[f64], y: &[f64], weights: Option<&[f64]>) -> SoResult<Self> {
        validate_non_empty("IsotonicCalibrator::fit y", y)?;
        validate_finite_slice("IsotonicCalibrator::fit y", y)?;
        for (idx, &yi) in y.iter().enumerate() {
            if !(0.0..=1.0).contains(&yi) {
                return Err(SoError::InvalidInput(format!(
                    "IsotonicCalibrator::fit: targets must lie in [0, 1], got {yi} at index {idx}"
                )));
            }
        }
        let cfg = IsotonicConfig {
            direction: IsotonicDirection::Increasing,
            y_min: Some(0.0),
            y_max: Some(1.0),
            out_of_bounds: IsotonicOutOfBounds::Clip,
        };
        let inner = IsotonicRegression::fit(scores, y, weights, &cfg)?;
        Ok(Self { inner })
    }

    /// Calibrate 1D `scores` into `[0, 1]` probabilities without interior `[1e-12, 1 - 1e-12]` clamping.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on non-finite input scores.
    pub fn calibrate_unclipped(&self, scores: &[f64]) -> SoResult<Vec<f64>> {
        let preds = self.inner.predict_slice(scores)?;
        Ok(preds.into_iter().map(|p| p.clamp(0.0, 1.0)).collect())
    }

    /// Calibrate 1D `scores` into safe probabilities in `[1e-12, 1.0 - 1e-12]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on non-finite input scores.
    pub fn calibrate(&self, scores: &[f64]) -> SoResult<Vec<f64>> {
        let preds = self.inner.predict_slice(scores)?;
        Ok(preds
            .into_iter()
            .map(|p| p.clamp(1e-12, 1.0 - 1e-12))
            .collect())
    }

    /// Borrow the underlying fitted [`IsotonicRegression`] curve.
    #[must_use]
    pub fn inner(&self) -> &IsotonicRegression {
        &self.inner
    }

    /// Format a concise human-readable summary.
    #[must_use]
    pub fn summary(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for IsotonicCalibrator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "IsotonicCalibrator(n_obs={}, n_knots={}, domain=[{:.6}, {:.6}])",
            self.inner.n_obs,
            self.inner.x_thresholds.len(),
            self.inner.x_min,
            self.inner.x_max
        )
    }
}

impl ProbPredictor for IsotonicCalibrator {
    fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let col = extract_single_col("IsotonicCalibrator::predict_proba", x)?;
        self.calibrate(&col)
    }
}

impl Predictable<[f64]> for IsotonicCalibrator {
    type Output = Vec<f64>;

    fn predict(&self, input: &[f64]) -> SoResult<Self::Output> {
        self.calibrate(input)
    }
}

impl<'a> Predictable<MatRef<'a, f64>> for IsotonicCalibrator {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'a, f64>) -> SoResult<Self::Output> {
        self.predict_proba(*input)
    }
}
