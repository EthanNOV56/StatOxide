//! Internal validation and weighted statistical helpers shared across `so-learners` modules.

use arborsum_core::FeatureKind;
use arborsum_gbdt::MAX_RAW_CAT_BITSET_ID;
use so_core::{SoError, SoResult, validate_finite_slice};
use so_linalg::{Mat, MatRef, dot, mat_vec_update, validate_finite_mat};

/// Probability clipping epsilon used by [`crate::ProbPredictor`] implementations to prevent
/// degenerate `0.0` or `1.0` predictions in downstream log-loss, IPW, and orthogonal scores.
pub(crate) const PROB_EPS: f64 = 1e-12;

/// Clip a raw probability estimate into `[1e-12, 1 - 1e-12]`.
#[inline]
pub(crate) fn clip_prob(p: f64) -> f64 {
    p.clamp(PROB_EPS, 1.0 - PROB_EPS)
}

/// Validate that every entry of `x` is not `±inf`, permitting `NaN` when native missing-value
/// routing is enabled.
pub(crate) fn validate_mat_no_inf(name: &str, x: MatRef<'_, f64>) -> SoResult<()> {
    let n = x.nrows();
    let p = x.ncols();
    if let Some(slice) = x.try_as_row_major_slice() {
        for (idx, &v) in slice.iter().enumerate() {
            if v.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: format!("{name}[{}, {}]", idx / p, idx % p),
                    index: idx,
                });
            }
        }
        return Ok(());
    }
    for j in 0..p {
        for i in 0..n {
            let v = x[(i, j)];
            if v.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: format!("{name}[{i}, {j}]"),
                    index: i * p + j,
                });
            }
        }
    }
    Ok(())
}

/// Validate feature matrix `x` (honoring `allow_nan_features`), target slice `y` (always strictly
/// finite), and optional non-negative observation weights (always strictly finite).
pub(crate) fn validate_xyw_with_nan_policy(
    context: &str,
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: Option<&[f64]>,
    allow_nan_features: bool,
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
    if allow_nan_features {
        validate_mat_no_inf("x", x)?;
    } else {
        validate_finite_mat("x", x)?;
    }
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

/// Validate feature matrix `x`, target slice `y`, and optional non-negative observation weights.
pub(crate) fn validate_xyw(
    context: &str,
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: Option<&[f64]>,
) -> SoResult<(usize, usize)> {
    validate_xyw_with_nan_policy(context, x, y, weights, false)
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

/// Validate that all multiclass targets are exact integer class labels in `0..n_classes`.
pub(crate) fn validate_multiclass_targets(
    context: &str,
    y: &[f64],
    n_classes: usize,
) -> SoResult<()> {
    let limit = n_classes as f64;
    for (idx, &yi) in y.iter().enumerate() {
        if !yi.is_finite() || yi < 0.0 || yi >= limit || yi.fract() != 0.0 {
            return Err(SoError::InvalidInput(format!(
                "{context}: multiclass target must be an integer in 0..{n_classes}, got y[{idx}] = {yi}"
            )));
        }
    }
    Ok(())
}

/// Build a deduplicated boolean categorical mask of length `n_features`, validating that all
/// categorical indices lie in `0..n_features` and have `monotone_constraints[j] == 0`.
pub(crate) fn build_categorical_mask(
    context: &str,
    n_features: usize,
    categorical_features: Option<&[usize]>,
    monotone_constraints: Option<&[i8]>,
) -> SoResult<Vec<bool>> {
    let mut is_cat = vec![false; n_features];
    if let Some(cats) = categorical_features {
        for &j in cats {
            if j >= n_features {
                return Err(SoError::InvalidInput(format!(
                    "{context}: categorical_features index {j} out of bounds for {n_features} features"
                )));
            }
            is_cat[j] = true;
        }
    }
    if let Some(mc) = monotone_constraints {
        for (j, (&c, &cat)) in mc.iter().zip(is_cat.iter()).enumerate() {
            if cat && c != 0 {
                return Err(SoError::InvalidInput(format!(
                    "{context}: monotone_constraints[{j}] = {c} cannot be non-zero on categorical feature {j}"
                )));
            }
        }
    }
    Ok(is_cat)
}

/// Validate categorical column entries over `rows` (or all rows when `None`) and infer
/// `FeatureKind::Categorical { cardinality }` descriptors for `arborsum-gbdt`.
pub(crate) fn infer_feature_kinds(
    context: &str,
    x: MatRef<'_, f64>,
    rows: Option<&[usize]>,
    is_cat: &[bool],
    allow_nan_features: bool,
) -> SoResult<Vec<FeatureKind>> {
    let n = x.nrows();
    let p = x.ncols();
    let max_cat_id = f64::from(MAX_RAW_CAT_BITSET_ID);
    let mut kinds = vec![FeatureKind::Numerical; p];
    for (j, &cat) in is_cat.iter().enumerate() {
        if !cat {
            continue;
        }
        let mut max_code: u32 = 0;
        let check_val = |row_idx: usize, v: f64, max_code: &mut u32| -> SoResult<()> {
            if v.is_nan() {
                if !allow_nan_features {
                    return Err(SoError::NonFiniteInput {
                        name: format!("x[{row_idx}, {j}]"),
                        index: row_idx * p + j,
                    });
                }
                return Ok(());
            }
            if !v.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: format!("x[{row_idx}, {j}]"),
                    index: row_idx * p + j,
                });
            }
            if v.fract() != 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{context}: categorical feature {j} at row {row_idx} must be an exact integer, got {v}"
                )));
            }
            if v < 0.0 {
                if !allow_nan_features {
                    return Err(SoError::InvalidInput(format!(
                        "{context}: negative categorical code {v} at x[{row_idx}, {j}] requires allow_nan_features = true"
                    )));
                }
                return Ok(());
            }
            if v > max_cat_id {
                return Err(SoError::InvalidInput(format!(
                    "{context}: categorical code {v} at x[{row_idx}, {j}] exceeds maximum supported category ID {MAX_RAW_CAT_BITSET_ID}"
                )));
            }
            let code = v as u32;
            if code > *max_code {
                *max_code = code;
            }
            Ok(())
        };
        if let Some(active) = rows {
            for &i in active {
                check_val(i, x[(i, j)], &mut max_code)?;
            }
        } else {
            for i in 0..n {
                check_val(i, x[(i, j)], &mut max_code)?;
            }
        }
        let cardinality = max_code.saturating_add(1).max(1);
        kinds[j] = FeatureKind::Categorical { cardinality };
    }
    Ok(kinds)
}

/// Validate query matrix column count, finiteness/`NaN` policy, and categorical integer integrity
/// at prediction or TreeSHAP evaluation time.
pub(crate) fn validate_predict_x_with_policy(
    context: &str,
    x: MatRef<'_, f64>,
    expected_p: usize,
    allow_nan_features: bool,
    categorical_mask: Option<&[bool]>,
) -> SoResult<()> {
    if x.ncols() != expected_p {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} columns"),
            expected: expected_p,
            actual: x.ncols(),
        });
    }
    if allow_nan_features {
        validate_mat_no_inf("x", x)?;
    } else {
        validate_finite_mat("x", x)?;
    }
    if let Some(is_cat) = categorical_mask {
        let n = x.nrows();
        for (j, &cat) in is_cat.iter().enumerate() {
            if !cat {
                continue;
            }
            for i in 0..n {
                let v = x[(i, j)];
                if v.is_nan() {
                    continue;
                }
                if v.fract() != 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "{context}: categorical feature {j} at row {i} must be an exact integer, got {v}"
                    )));
                }
                if v < 0.0 && !allow_nan_features {
                    return Err(SoError::InvalidInput(format!(
                        "{context}: negative categorical code {v} at x[{i}, {j}] requires allow_nan_features = true"
                    )));
                }
            }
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
    validate_predict_x_with_policy(context, x, expected_p, false, None)
}

/// Compute exact weighted mean of `values` (falling back to unweighted mean when `weights` is `None`).
pub(crate) fn weighted_mean(values: &[f64], weights: Option<&[f64]>) -> SoResult<f64> {
    if values.is_empty() {
        return Ok(0.0);
    }
    match weights {
        Some(w) => {
            let den: f64 = w.iter().sum();
            if den > 0.0 {
                Ok(dot(values, w)? / den)
            } else {
                Ok(0.0)
            }
        }
        None => Ok(values.iter().sum::<f64>() / (values.len() as f64)),
    }
}

/// Normalize a non-negative feature importance vector so its entries sum to `1.0`
/// (leaving all zeros intact if no splits occurred).
pub(crate) fn normalize_importances(imp: &mut [f64]) {
    let total: f64 = imp.iter().sum();
    if total > 0.0 {
        so_linalg::scal(1.0 / total, imp);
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

/// Evaluate linear predictor $\beta_0 + X \beta$ via `so-linalg`.
pub(crate) fn linear_predict(
    x: MatRef<'_, f64>,
    coef: &[f64],
    intercept: f64,
) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![intercept; n];
    mat_vec_update(1.0, &mut out, 1.0, x, coef)?;
    Ok(out)
}
