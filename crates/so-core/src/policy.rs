//! Missing-value policies and finite/domain validation helpers.

use serde::{Deserialize, Serialize};

use crate::error::{SoError, SoResult};

/// Policy governing how missing (`NaN` / null) observations are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MissingPolicy {
    /// Propagate missing values into the output (IEEE-754 / `na.pass` default).
    #[default]
    Propagate,
    /// Omit observations containing missing values (listwise / `na.omit`).
    Omit,
    /// Fail immediately with [`SoError::NonFiniteInput`] if any missing value is encountered.
    Raise,
}

impl MissingPolicy {
    /// Reject [`MissingPolicy::Propagate`] on statistical estimators that require complete or
    /// listwise-omitted observations.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `self` is [`MissingPolicy::Propagate`].
    pub fn validate_for_estimation(self, context: &str) -> SoResult<()> {
        if matches!(self, Self::Propagate) {
            return Err(SoError::InvalidInput(format!(
                "{context} does not support MissingPolicy::Propagate; use MissingPolicy::Raise or MissingPolicy::Omit"
            )));
        }
        Ok(())
    }

    /// Compute strictly ascending listwise retained row indices across `numeric_cols`.
    ///
    /// - Rejects `n_raw == 0` with [`SoError::InsufficientObservations`].
    /// - Rejects any column whose length differs from `n_raw` with [`SoError::DimensionMismatch`].
    /// - Unconditionally rejects `±Inf` (`v.is_infinite()`) under **all** policies (`Raise`,
    ///   `Omit`, and `Propagate`) with [`SoError::NonFiniteInput`], even if another column on the
    ///   same row is `NaN`.
    /// - Rejects [`MissingPolicy::Propagate`] with [`SoError::InvalidInput`].
    /// - Under [`MissingPolicy::Raise`], rejects any `NaN` with [`SoError::NonFiniteInput`].
    /// - Under [`MissingPolicy::Omit`], omits rows with any `NaN` and rejects an empty retained
    ///   sample with [`SoError::InsufficientObservations`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], or [`SoError::InvalidInput`].
    pub fn listwise_kept_rows(
        self,
        n_raw: usize,
        numeric_cols: &[(&str, &[f64])],
    ) -> SoResult<Vec<usize>> {
        if n_raw == 0 {
            return Err(SoError::InsufficientObservations {
                context: "listwise_kept_rows".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        for &(name, col) in numeric_cols {
            if col.len() != n_raw {
                return Err(SoError::DimensionMismatch {
                    context: format!("column `{name}`"),
                    expected: n_raw,
                    actual: col.len(),
                });
            }
        }

        match self {
            Self::Propagate => {
                for &(name, col) in numeric_cols {
                    for (index, &v) in col.iter().enumerate() {
                        if v.is_infinite() {
                            return Err(SoError::NonFiniteInput {
                                name: name.to_owned(),
                                index,
                            });
                        }
                    }
                }
                Err(SoError::InvalidInput(
                    "listwise_kept_rows does not support MissingPolicy::Propagate; use MissingPolicy::Raise or MissingPolicy::Omit"
                        .to_owned(),
                ))
            }
            Self::Raise => {
                let mut first_nan: Option<(&str, usize)> = None;
                for &(name, col) in numeric_cols {
                    for (index, &v) in col.iter().enumerate() {
                        if v.is_infinite() {
                            return Err(SoError::NonFiniteInput {
                                name: name.to_owned(),
                                index,
                            });
                        }
                        if v.is_nan() && first_nan.is_none() {
                            first_nan = Some((name, index));
                        }
                    }
                }
                if let Some((name, index)) = first_nan {
                    return Err(SoError::NonFiniteInput {
                        name: name.to_owned(),
                        index,
                    });
                }
                Ok((0..n_raw).collect())
            }
            Self::Omit => {
                let mut valid = vec![true; n_raw];
                for &(name, col) in numeric_cols {
                    for (index, &v) in col.iter().enumerate() {
                        if v.is_infinite() {
                            return Err(SoError::NonFiniteInput {
                                name: name.to_owned(),
                                index,
                            });
                        }
                        if v.is_nan() {
                            valid[index] = false;
                        }
                    }
                }
                let kept: Vec<usize> = valid
                    .into_iter()
                    .enumerate()
                    .filter_map(|(idx, ok)| ok.then_some(idx))
                    .collect();
                if kept.is_empty() {
                    return Err(SoError::InsufficientObservations {
                        context: "listwise_kept_rows (all rows dropped by MissingPolicy::Omit)"
                            .to_owned(),
                        required: 1,
                        actual: 0,
                    });
                }
                Ok(kept)
            }
        }
    }

    /// Return `true` iff `kept_rows` is non-contiguous (contains an interior omission gap,
    /// duplicate index, or descending step, i.e. `kept_rows[i + 1] != kept_rows[i] + 1`).
    ///
    /// Leading or trailing omissions preserve contiguous unit spacing and return `false`;
    /// interior omissions break 1D lag spacing (e.g., for `VcovKind::HAC`) and return `true`.
    #[inline]
    #[must_use]
    pub fn has_interior_omission(kept_rows: &[usize]) -> bool {
        kept_rows
            .windows(2)
            .any(|w| w[0].checked_add(1) != Some(w[1]))
    }
}

/// Validate that every element in `values` is finite (not `NaN`, `+inf`, or `-inf`).
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] pointing to the first non-finite index.
pub fn validate_finite_slice(name: &str, values: &[f64]) -> SoResult<()> {
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: name.to_owned(),
                index,
            });
        }
    }
    Ok(())
}

/// Validate that `values` contains at least one element.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `values` is empty.
pub fn validate_non_empty<T>(name: &str, values: &[T]) -> SoResult<()> {
    if values.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: name.to_owned(),
            required: 1,
            actual: 0,
        });
    }
    Ok(())
}

/// Validate that `value` is finite and strictly positive (`value > 0.0`).
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if `value` is `NaN` or infinite, or
/// [`SoError::InvalidInput`] if `value <= 0.0`.
pub fn validate_positive(name: &str, value: f64) -> SoResult<()> {
    if !value.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if value <= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "`{name}` must be strictly positive, got {value}"
        )));
    }
    Ok(())
}

/// Validate that `value` is finite and non-negative (`value >= 0.0`).
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if `value` is `NaN` or infinite, or
/// [`SoError::InvalidInput`] if `value < 0.0`.
pub fn validate_non_negative(name: &str, value: f64) -> SoResult<()> {
    if !value.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if value < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "`{name}` must be non-negative, got {value}"
        )));
    }
    Ok(())
}

/// Validate that `value` is a finite probability within the closed interval `[0.0, 1.0]`.
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if `value` is `NaN` or infinite, or
/// [`SoError::InvalidInput`] if `value` lies outside `[0.0, 1.0]`.
pub fn validate_probability(name: &str, value: f64) -> SoResult<()> {
    if !value.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if !(0.0..=1.0).contains(&value) {
        return Err(SoError::InvalidInput(format!(
            "`{name}` must lie in [0, 1], got {value}"
        )));
    }
    Ok(())
}
