//! Internal validation, columnar feature storage, and weighted statistical helpers
//! shared across `so-learners` modules.

use so_core::{SoError, SoResult, validate_finite_slice};
use so_linalg::{Mat, MatRef, validate_finite_mat};

/// Probability clipping epsilon used by [`crate::ProbPredictor`] implementations to prevent
/// degenerate `0.0` or `1.0` predictions in downstream log-loss, IPW, and orthogonal scores.
pub(crate) const PROB_EPS: f64 = 1e-12;

/// Clip a raw probability estimate into `[1e-12, 1 - 1e-12]`.
#[inline]
pub(crate) fn clip_prob(p: f64) -> f64 {
    p.clamp(PROB_EPS, 1.0 - PROB_EPS)
}

/// Contiguous column-major copy of a training feature matrix for cache-friendly parallel
/// tree and forest splitting.
#[derive(Debug, Clone)]
pub(crate) struct ColumnMajorFeatures {
    pub(crate) nrows: usize,
    pub(crate) ncols: usize,
    pub(crate) cols: Vec<Vec<f64>>,
}

impl ColumnMajorFeatures {
    /// Materialize a `MatRef<'_, f64>` into contiguous per-column vectors.
    pub(crate) fn from_mat(x: MatRef<'_, f64>) -> Self {
        let nrows = x.nrows();
        let ncols = x.ncols();
        let mut cols = Vec::with_capacity(ncols);
        for j in 0..ncols {
            let mut col = Vec::with_capacity(nrows);
            for i in 0..nrows {
                col.push(x[(i, j)]);
            }
            cols.push(col);
        }
        Self { nrows, ncols, cols }
    }

    /// Read feature value `(row, col)`.
    #[inline]
    pub(crate) fn get(&self, row: usize, col: usize) -> f64 {
        self.cols[col][row]
    }
}

/// Validate feature matrix `x`, target slice `y`, and optional non-negative observation weights.
pub(crate) fn validate_xyw(
    context: &str,
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: Option<&[f64]>,
) -> SoResult<(usize, usize)> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if p == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: feature matrix `x` must have at least 1 column"
        )));
    }
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} target `y`"),
            expected: n,
            actual: y.len(),
        });
    }
    validate_finite_mat("x", x)?;
    validate_finite_slice("y", y)?;

    if let Some(w) = weights {
        if w.len() != n {
            return Err(SoError::DimensionMismatch {
                context: format!("{context} observation `weights`"),
                expected: n,
                actual: w.len(),
            });
        }
        validate_finite_slice("weights", w)?;
        let mut w_sum = 0.0_f64;
        for (idx, &wi) in w.iter().enumerate() {
            if wi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{context}: negative weight at index {idx}: {wi}"
                )));
            }
            w_sum += wi;
        }
        if w_sum <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "{context}: sum of observation weights must be strictly positive"
            )));
        }
    }
    Ok((n, p))
}

/// Validate that all binary targets lie in `[0.0, 1.0]`.
pub(crate) fn validate_binary_targets(context: &str, y: &[f64]) -> SoResult<()> {
    for (idx, &yi) in y.iter().enumerate() {
        if !(0.0..=1.0).contains(&yi) {
            return Err(SoError::InvalidInput(format!(
                "{context}: binary classification target must lie in [0, 1], got y[{idx}] = {yi}"
            )));
        }
    }
    Ok(())
}

/// Validate query matrix column count and finiteness at prediction time.
pub(crate) fn validate_predict_x(
    context: &str,
    x: MatRef<'_, f64>,
    expected_p: usize,
) -> SoResult<()> {
    if x.ncols() != expected_p {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} columns"),
            expected: expected_p,
            actual: x.ncols(),
        });
    }
    validate_finite_mat("x", x)
}

/// Compute exact weighted mean of `values` (falling back to unweighted mean when `weights` is `None`).
pub(crate) fn weighted_mean(values: &[f64], weights: Option<&[f64]>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    match weights {
        Some(w) => {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (&v, &wi) in values.iter().zip(w.iter()) {
                num += wi * v;
                den += wi;
            }
            if den > 0.0 { num / den } else { 0.0 }
        }
        None => values.iter().sum::<f64>() / (values.len() as f64),
    }
}

/// Normalize a non-negative feature importance vector so its entries sum to `1.0`
/// (leaving all zeros intact if no splits occurred).
pub(crate) fn normalize_importances(imp: &mut [f64]) {
    let total: f64 = imp.iter().sum();
    if total > 0.0 {
        for slot in imp.iter_mut() {
            *slot /= total;
        }
    }
}

/// Extract a row subset of a `MatRef<'_, f64>` into an owned `Mat<f64>`.
pub(crate) fn subset_mat(x: MatRef<'_, f64>, rows: &[usize]) -> Mat<f64> {
    let p = x.ncols();
    Mat::from_fn(rows.len(), p, |r, j| x[(rows[r], j)])
}

/// Extract a row subset of a slice into an owned `Vec<f64>`.
pub(crate) fn subset_slice(v: &[f64], rows: &[usize]) -> Vec<f64> {
    rows.iter().map(|&idx| v[idx]).collect()
}

/// Evaluate linear predictor $\beta_0 + X \beta$.
pub(crate) fn linear_predict(x: MatRef<'_, f64>, coef: &[f64], intercept: f64) -> Vec<f64> {
    let n = x.nrows();
    let mut out = vec![intercept; n];
    for (j, &bj) in coef.iter().enumerate() {
        if bj != 0.0 {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot += x[(i, j)] * bj;
            }
        }
    }
    out
}

/// Safe overflow-free midpoint between ordered finite endpoints `a <= b`.
#[inline]
pub(crate) fn midpoint(a: f64, b: f64) -> f64 {
    a + 0.5 * (b - a)
}
