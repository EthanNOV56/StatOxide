//! Lightweight zero-copy columnar view, owned table, and observation weight contracts.
//!
//! StatOxide intentionally does not ship a general-purpose DataFrame engine.
//! Estimators consume borrowed [`TableView`] / [`ColumnView`] slices backed directly by
//! Rust slices, owned [`Table`] values, NumPy buffers, or Arrow PyCapsule arrays.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::error::{SoError, SoResult};
use crate::policy::validate_non_empty;

/// Borrowed zero-copy view over a single typed column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColumnView<'a> {
    /// Contiguous 64-bit floating-point column.
    F64(&'a [f64]),
    /// Contiguous 64-bit signed integer column.
    I64(&'a [i64]),
    /// Contiguous boolean column.
    Bool(&'a [bool]),
    /// Dictionary-encoded categorical column (`codes[i]` indexes into `levels`).
    Categorical {
        /// Integer category codes.
        codes: &'a [i32],
        /// Ordered category level names.
        levels: &'a [String],
    },
}

impl<'a> ColumnView<'a> {
    /// Return the number of rows in the column.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F64(s) => s.len(),
            Self::I64(s) => s.len(),
            Self::Bool(s) => s.len(),
            Self::Categorical { codes, .. } => codes.len(),
        }
    }

    /// Return `true` if the column contains zero rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return a short human-readable type label for diagnostics.
    #[inline]
    pub fn dtype_name(&self) -> &'static str {
        match self {
            Self::F64(_) => "f64",
            Self::I64(_) => "i64",
            Self::Bool(_) => "bool",
            Self::Categorical { .. } => "categorical",
        }
    }

    /// Borrow the underlying `f64` slice if this column has dtype `f64`.
    #[inline]
    pub fn as_f64(&self) -> Option<&'a [f64]> {
        match self {
            Self::F64(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow the underlying `i64` slice if this column has dtype `i64`.
    #[inline]
    pub fn as_i64(&self) -> Option<&'a [i64]> {
        match self {
            Self::I64(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow the underlying `bool` slice if this column has dtype `bool`.
    #[inline]
    pub fn as_bool(&self) -> Option<&'a [bool]> {
        match self {
            Self::Bool(s) => Some(s),
            _ => None,
        }
    }

    /// Borrow `(codes, levels)` if this column is categorical.
    #[inline]
    pub fn as_categorical(&self) -> Option<(&'a [i32], &'a [String])> {
        match self {
            Self::Categorical { codes, levels } => Some((codes, levels)),
            _ => None,
        }
    }
}

/// Owned typed column backing [`Table`] values and serialization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "dtype", content = "data", rename_all = "snake_case")]
pub enum OwnedColumn {
    /// Owned 64-bit floating-point column.
    F64(Vec<f64>),
    /// Owned 64-bit signed integer column.
    I64(Vec<i64>),
    /// Owned boolean column.
    Bool(Vec<bool>),
    /// Owned dictionary-encoded categorical column.
    Categorical {
        /// Integer category codes.
        codes: Vec<i32>,
        /// Ordered category level names.
        levels: Vec<String>,
    },
}

impl OwnedColumn {
    /// Return the number of rows in the column.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Categorical { codes, .. } => codes.len(),
        }
    }

    /// Return `true` if the column contains zero rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return a short human-readable type label for diagnostics.
    #[inline]
    pub fn dtype_name(&self) -> &'static str {
        match self {
            Self::F64(_) => "f64",
            Self::I64(_) => "i64",
            Self::Bool(_) => "bool",
            Self::Categorical { .. } => "categorical",
        }
    }

    /// Borrow this column as a zero-copy [`ColumnView`].
    #[inline]
    pub fn as_view(&self) -> ColumnView<'_> {
        match self {
            Self::F64(v) => ColumnView::F64(v.as_slice()),
            Self::I64(v) => ColumnView::I64(v.as_slice()),
            Self::Bool(v) => ColumnView::Bool(v.as_slice()),
            Self::Categorical { codes, levels } => ColumnView::Categorical {
                codes: codes.as_slice(),
                levels: levels.as_slice(),
            },
        }
    }

    /// Encode a slice of string labels into a deterministic categorical column.
    ///
    /// Distinct levels are sorted lexicographically so category codes are
    /// independent of input order and hash randomization.
    pub fn from_strings(values: &[&str]) -> Self {
        let unique: BTreeSet<&str> = values.iter().copied().collect();
        let levels: Vec<String> = unique.iter().map(|&s| s.to_owned()).collect();
        let code_map: BTreeMap<&str, i32> = unique
            .into_iter()
            .enumerate()
            .map(|(idx, s)| (s, idx as i32))
            .collect();
        let codes: Vec<i32> = values
            .iter()
            .map(|v| code_map.get(v).copied().unwrap_or(-1))
            .collect();
        Self::Categorical { codes, levels }
    }

    /// Construct a validated categorical column, checking that every code indexes `levels`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any code is negative or `>= levels.len()`.
    pub fn categorical(codes: Vec<i32>, levels: Vec<String>) -> SoResult<Self> {
        let n_levels = levels.len();
        for (idx, &code) in codes.iter().enumerate() {
            let valid = usize::try_from(code).is_ok_and(|u| u < n_levels);
            if !valid {
                return Err(SoError::InvalidInput(format!(
                    "categorical code {code} at index {idx} out of bounds for {n_levels} level(s)"
                )));
            }
        }
        Ok(Self::Categorical { codes, levels })
    }
}

impl From<Vec<f64>> for OwnedColumn {
    fn from(values: Vec<f64>) -> Self {
        Self::F64(values)
    }
}

impl From<Vec<i64>> for OwnedColumn {
    fn from(values: Vec<i64>) -> Self {
        Self::I64(values)
    }
}

impl From<Vec<bool>> for OwnedColumn {
    fn from(values: Vec<bool>) -> Self {
        Self::Bool(values)
    }
}

/// Borrowed zero-copy tabular view with insertion-ordered columns of equal length.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TableView<'a> {
    columns: IndexMap<&'a str, ColumnView<'a>>,
}

impl<'a> TableView<'a> {
    /// Create an empty [`TableView`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a named column, validating that its row count matches existing columns.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if the table already has columns with a
    /// different row count.
    pub fn insert(&mut self, name: &'a str, column: ColumnView<'a>) -> SoResult<()> {
        let replacing_only = self.columns.len() == 1 && self.columns.contains_key(name);
        if !self.columns.is_empty() && !replacing_only {
            let expected = self.nrows();
            let actual = column.len();
            if actual != expected {
                return Err(SoError::DimensionMismatch {
                    context: format!("column `{name}`"),
                    expected,
                    actual,
                });
            }
        }
        self.columns.insert(name, column);
        Ok(())
    }

    /// Builder-style helper to append a named column and return `self`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if the column length does not match.
    pub fn with_column(mut self, name: &'a str, column: ColumnView<'a>) -> SoResult<Self> {
        self.insert(name, column)?;
        Ok(self)
    }

    /// Construct a [`TableView`] from an iterator of `(name, ColumnView)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if column lengths differ.
    pub fn from_columns<I>(columns: I) -> SoResult<Self>
    where
        I: IntoIterator<Item = (&'a str, ColumnView<'a>)>,
    {
        let mut view = Self::new();
        for (name, col) in columns {
            view.insert(name, col)?;
        }
        Ok(view)
    }

    /// Return the number of rows (0 when the table has no columns).
    #[inline]
    pub fn nrows(&self) -> usize {
        self.columns.first().map_or(0, |(_, col)| col.len())
    }

    /// Return the number of columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.columns.len()
    }

    /// Return `true` if the table has zero columns.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }

    /// Return `true` if a column named `name` exists.
    #[inline]
    pub fn contains_column(&self, name: &str) -> bool {
        self.columns.contains_key(name)
    }

    /// Retrieve a column view by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if no column named `name` exists.
    pub fn column(&self, name: &str) -> SoResult<ColumnView<'a>> {
        self.columns
            .get(name)
            .copied()
            .ok_or_else(|| SoError::InvalidInput(format!("column `{name}` not found")))
    }

    /// Retrieve an `f64` column slice by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not an `f64` column.
    pub fn f64_column(&self, name: &str) -> SoResult<&'a [f64]> {
        let col = self.column(name)?;
        col.as_f64().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `f64`",
                col.dtype_name()
            ))
        })
    }

    /// Retrieve an `i64` column slice by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not an `i64` column.
    pub fn i64_column(&self, name: &str) -> SoResult<&'a [i64]> {
        let col = self.column(name)?;
        col.as_i64().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `i64`",
                col.dtype_name()
            ))
        })
    }

    /// Retrieve a `bool` column slice by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not a `bool` column.
    pub fn bool_column(&self, name: &str) -> SoResult<&'a [bool]> {
        let col = self.column(name)?;
        col.as_bool().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `bool`",
                col.dtype_name()
            ))
        })
    }

    /// Retrieve `(codes, levels)` for a categorical column by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not categorical.
    pub fn categorical_column(&self, name: &str) -> SoResult<(&'a [i32], &'a [String])> {
        let col = self.column(name)?;
        col.as_categorical().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `categorical`",
                col.dtype_name()
            ))
        })
    }

    /// Return column names in deterministic insertion order.
    pub fn column_names(&self) -> Vec<&'a str> {
        self.columns.keys().copied().collect()
    }

    /// Iterate over `(name, ColumnView)` pairs in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&'a str, ColumnView<'a>)> {
        self.columns.iter().map(|(&name, &col)| (name, col))
    }
}

/// Owned tabular container with insertion-ordered equal-length columns.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Table {
    columns: IndexMap<String, OwnedColumn>,
}

impl Table {
    /// Create an empty [`Table`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a named column, validating that its row count matches existing columns.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if the table already has columns with a
    /// different row count.
    pub fn insert(&mut self, name: impl Into<String>, column: OwnedColumn) -> SoResult<()> {
        let name = name.into();
        let replacing_only = self.columns.len() == 1 && self.columns.contains_key(&name);
        if !self.columns.is_empty() && !replacing_only {
            let expected = self.nrows();
            let actual = column.len();
            if actual != expected {
                return Err(SoError::DimensionMismatch {
                    context: format!("column `{name}`"),
                    expected,
                    actual,
                });
            }
        }
        self.columns.insert(name, column);
        Ok(())
    }

    /// Builder-style helper to append a named column and return `self`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if the column length does not match.
    pub fn with_column(mut self, name: impl Into<String>, column: OwnedColumn) -> SoResult<Self> {
        self.insert(name, column)?;
        Ok(self)
    }

    /// Construct a [`Table`] from an iterator of `(name, OwnedColumn)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if column lengths differ.
    pub fn from_columns<S, I>(columns: I) -> SoResult<Self>
    where
        S: Into<String>,
        I: IntoIterator<Item = (S, OwnedColumn)>,
    {
        let mut table = Self::new();
        for (name, col) in columns {
            table.insert(name, col)?;
        }
        Ok(table)
    }

    /// Verify that all columns have identical row counts (useful after deserialization).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] on the first column whose length differs.
    pub fn validate(&self) -> SoResult<()> {
        let expected = self.nrows();
        for (name, col) in &self.columns {
            if col.len() != expected {
                return Err(SoError::DimensionMismatch {
                    context: format!("column `{name}`"),
                    expected,
                    actual: col.len(),
                });
            }
        }
        Ok(())
    }

    /// Return the number of rows (0 when the table has no columns).
    #[inline]
    pub fn nrows(&self) -> usize {
        self.columns.first().map_or(0, |(_, col)| col.len())
    }

    /// Return the number of columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.columns.len()
    }

    /// Return `true` if the table has zero columns.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }

    /// Return `true` if a column named `name` exists.
    #[inline]
    pub fn contains_column(&self, name: &str) -> bool {
        self.columns.contains_key(name)
    }

    /// Borrow a single column as a [`ColumnView`] by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if no column named `name` exists.
    pub fn column(&self, name: &str) -> SoResult<ColumnView<'_>> {
        self.columns
            .get(name)
            .map(OwnedColumn::as_view)
            .ok_or_else(|| SoError::InvalidInput(format!("column `{name}` not found")))
    }

    /// Borrow an `f64` column slice by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not an `f64` column.
    pub fn f64_column(&self, name: &str) -> SoResult<&[f64]> {
        let col = self.column(name)?;
        col.as_f64().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `f64`",
                col.dtype_name()
            ))
        })
    }

    /// Borrow an `i64` column slice by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not an `i64` column.
    pub fn i64_column(&self, name: &str) -> SoResult<&[i64]> {
        let col = self.column(name)?;
        col.as_i64().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `i64`",
                col.dtype_name()
            ))
        })
    }

    /// Borrow a `bool` column slice by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not a `bool` column.
    pub fn bool_column(&self, name: &str) -> SoResult<&[bool]> {
        let col = self.column(name)?;
        col.as_bool().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `bool`",
                col.dtype_name()
            ))
        })
    }

    /// Borrow `(codes, levels)` for a categorical column by name.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is missing or not categorical.
    pub fn categorical_column(&self, name: &str) -> SoResult<(&[i32], &[String])> {
        let col = self.column(name)?;
        col.as_categorical().ok_or_else(|| {
            SoError::InvalidInput(format!(
                "column `{name}` has type `{}`, expected `categorical`",
                col.dtype_name()
            ))
        })
    }

    /// Return column names in deterministic insertion order.
    pub fn column_names(&self) -> Vec<&str> {
        self.columns.keys().map(String::as_str).collect()
    }

    /// Borrow the entire table as a zero-copy [`TableView`].
    pub fn as_view(&self) -> TableView<'_> {
        let columns = self
            .columns
            .iter()
            .map(|(name, col)| (name.as_str(), col.as_view()))
            .collect();
        TableView { columns }
    }
}

/// Maximum integer exactly representable in IEEE-754 `f64` (`2^53 = 9_007_199_254_740_992`).
const MAX_EXACT_F64_INT_U64: u64 = 1_u64 << 53;
const MAX_EXACT_F64_INT_F64: f64 = MAX_EXACT_F64_INT_U64 as f64;

/// Compute exact `floor(log2(x))` for any finite strictly positive `f64` (normal or subnormal).
#[inline]
fn floor_log2_pos(x: f64) -> i32 {
    let bits = x.to_bits();
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    if biased_exp > 0 {
        biased_exp - 1023
    } else {
        let mant = bits & ((1_u64 << 52) - 1);
        -1074 + (63 - mant.leading_zeros() as i32)
    }
}

/// Exact power-of-two scaling `x * 2^exp` in pure Rust (0-ULP mantissa preserving for normal results).
#[inline]
fn scale_by_pow2_exp(mut x: f64, mut exp: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || exp == 0 {
        return x;
    }
    const POW2_POS_1023: f64 = f64::from_bits(2046_u64 << 52);
    const POW2_NEG_1022: f64 = f64::from_bits(1_u64 << 52);
    while exp > 1023 {
        x *= POW2_POS_1023;
        exp -= 1023;
        if !x.is_finite() {
            return x;
        }
    }
    while exp < -1022 {
        x *= POW2_NEG_1022;
        exp += 1022;
        if x == 0.0 {
            return x;
        }
    }
    let factor = f64::from_bits(((exp + 1023) as u64) << 52);
    x * factor
}

/// Canonicalize `-0.0` to `+0.0` in-place after validation.
#[inline]
fn canonicalize_neg_zeros(values: &mut [f64]) {
    for w in values {
        if *w == 0.0 {
            *w = 0.0;
        }
    }
}

/// Validate a non-empty slice of analytic or sampling observation weights
/// (finite, non-negative, at least one strictly positive weight).
fn validate_continuous_weights_slice(values: &[f64]) -> SoResult<()> {
    validate_non_empty("weights", values)?;
    let mut n_active = 0usize;
    for (index, &raw_w) in values.iter().enumerate() {
        if !raw_w.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "weights".to_owned(),
                index,
            });
        }
        let w = if raw_w == 0.0 { 0.0 } else { raw_w };
        if w < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "weight at index {index} must be non-negative, got {w}"
            )));
        }
        if w > 0.0 {
            n_active += 1;
        }
    }
    if n_active == 0 {
        return Err(SoError::InvalidInput(
            "sum of weights must be strictly positive".to_owned(),
        ));
    }
    Ok(())
}

/// Validate a non-empty slice of frequency weights with exact zero-tolerance integer semantics.
///
/// Returns the exact total frequency count `N_f` in `1..=2^53`.
fn validate_frequency_weights_slice(values: &[f64]) -> SoResult<u64> {
    validate_non_empty("weights", values)?;
    let mut total: u64 = 0;
    for (index, &raw_w) in values.iter().enumerate() {
        if !raw_w.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "weights".to_owned(),
                index,
            });
        }
        let w = if raw_w == 0.0 { 0.0 } else { raw_w };
        if w < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "frequency weight at index {index} must be non-negative, got {w}"
            )));
        }
        if w.fract() != 0.0 || w > MAX_EXACT_F64_INT_F64 {
            return Err(SoError::InvalidInput(format!(
                "frequency weight at index {index} must be an exact non-negative integer <= 2^53, got {w}"
            )));
        }
        let wi = w as u64;
        total = total.checked_add(wi).ok_or_else(|| {
            SoError::InvalidInput(
                "total frequency weight sum exceeds maximum exact f64 integer 2^53".to_owned(),
            )
        })?;
        if total > MAX_EXACT_F64_INT_U64 {
            return Err(SoError::InvalidInput(format!(
                "total frequency weight sum {total} exceeds maximum exact f64 integer 2^53"
            )));
        }
    }
    if total == 0 {
        return Err(SoError::InvalidInput(
            "sum of weights must be strictly positive".to_owned(),
        ));
    }
    Ok(total)
}

/// Equilibrate active weights in a validated continuous weight slice by `2^(-floor(log2(w_max)))`.
fn equilibrate_continuous_active(values: &[f64]) -> SoResult<Vec<f64>> {
    let mut w_max = 0.0_f64;
    let mut n_active = 0usize;
    for &raw_w in values {
        if raw_w > 0.0 {
            n_active += 1;
            if raw_w > w_max {
                w_max = raw_w;
            }
        }
    }
    if n_active == 0 || !w_max.is_finite() || w_max <= 0.0 {
        return Err(SoError::InvalidInput(
            "sum of weights must be strictly positive".to_owned(),
        ));
    }
    let e_w = floor_log2_pos(w_max);
    let mut out = Vec::with_capacity(n_active);
    for (index, &raw_w) in values.iter().enumerate() {
        if raw_w > 0.0 {
            let scaled = scale_by_pow2_exp(raw_w, -e_w);
            if !scaled.is_finite() || scaled <= 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "weight at index {index} ({raw_w:e}) underflowed to zero under power-of-two equilibration relative to max weight {w_max:e}"
                )));
            }
            out.push(scaled);
        }
    }
    Ok(out)
}

/// Lightweight tag describing observation weight semantics without carrying weight values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightKind {
    /// Equal unit weight (`w_i = 1`) for every observation.
    #[default]
    Uniform,
    /// Frequency / replication weights (`fweight`).
    Frequency,
    /// Analytic / inverse-variance precision weights (`aweight`).
    Analytic,
    /// Survey / inverse-probability sampling weights (`pweight`).
    Sampling,
}

impl fmt::Display for WeightKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Uniform => f.write_str("uniform"),
            Self::Frequency => f.write_str("frequency"),
            Self::Analytic => f.write_str("analytic"),
            Self::Sampling => f.write_str("sampling"),
        }
    }
}

/// Statistical observation weight semantics following Stata / R conventions.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", content = "values", rename_all = "snake_case")]
pub enum Weights {
    /// Equal unit weight (`w_i = 1`) for every observation.
    #[default]
    Uniform,
    /// Frequency / replication weights (`fweight`): exact integer replication counts with `N_f = sum(w_i)`.
    Frequency(Vec<f64>),
    /// Analytic / inverse-variance precision weights (`aweight`, `w_i ∝ 1 / sigma_i^2`).
    Analytic(Vec<f64>),
    /// Survey / inverse-probability sampling weights (`pweight`, `w_i = 1 / pi_i`).
    Sampling(Vec<f64>),
}

impl Weights {
    /// Construct validated frequency weights (exact non-negative integers with `1 <= sum(w_i) <= 2^53`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or
    /// [`SoError::InvalidInput`] if validation fails.
    pub fn frequency(mut values: Vec<f64>) -> SoResult<Self> {
        validate_frequency_weights_slice(&values)?;
        canonicalize_neg_zeros(&mut values);
        Ok(Self::Frequency(values))
    }

    /// Construct validated analytic (inverse-variance) weights.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or
    /// [`SoError::InvalidInput`] if validation fails.
    pub fn analytic(mut values: Vec<f64>) -> SoResult<Self> {
        validate_continuous_weights_slice(&values)?;
        canonicalize_neg_zeros(&mut values);
        Ok(Self::Analytic(values))
    }

    /// Construct validated survey sampling weights.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or
    /// [`SoError::InvalidInput`] if validation fails.
    pub fn sampling(mut values: Vec<f64>) -> SoResult<Self> {
        validate_continuous_weights_slice(&values)?;
        canonicalize_neg_zeros(&mut values);
        Ok(Self::Sampling(values))
    }

    /// Return the lightweight [`WeightKind`] discriminant for these weights.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> WeightKind {
        match self {
            Self::Uniform => WeightKind::Uniform,
            Self::Frequency(_) => WeightKind::Frequency,
            Self::Analytic(_) => WeightKind::Analytic,
            Self::Sampling(_) => WeightKind::Sampling,
        }
    }

    /// Validate weight values (finiteness, non-negativity, positive active weight, and exact
    /// integer bounds for [`Weights::Frequency`]).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or
    /// [`SoError::InvalidInput`] if any weight constraint is violated.
    pub fn validate(&self) -> SoResult<()> {
        match self {
            Self::Uniform => Ok(()),
            Self::Frequency(w) => {
                validate_frequency_weights_slice(w)?;
                Ok(())
            }
            Self::Analytic(w) | Self::Sampling(w) => validate_continuous_weights_slice(w),
        }
    }

    /// Validate both weight values and alignment with `expected_len` observations (`>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if non-uniform weights have length `!= expected_len`,
    /// [`SoError::InsufficientObservations`] if `expected_len == 0`, or any error from
    /// [`Self::validate`].
    pub fn validate_len(&self, expected_len: usize) -> SoResult<()> {
        if let Some(w) = self.as_slice()
            && w.len() != expected_len
        {
            return Err(SoError::DimensionMismatch {
                context: "weights".to_owned(),
                expected: expected_len,
                actual: w.len(),
            });
        }
        if expected_len == 0 {
            return Err(SoError::InsufficientObservations {
                context: "weights".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        self.validate()
    }

    /// Borrow the underlying weight slice, or `None` for [`Weights::Uniform`].
    #[inline]
    pub fn as_slice(&self) -> Option<&[f64]> {
        match self {
            Self::Uniform => None,
            Self::Frequency(w) | Self::Analytic(w) | Self::Sampling(w) => Some(w.as_slice()),
        }
    }

    /// Return `true` when weights are [`Weights::Uniform`].
    #[inline]
    pub fn is_uniform(&self) -> bool {
        matches!(self, Self::Uniform)
    }

    /// Return the total weight sum for `n_obs` observations.
    pub fn sum(&self, n_obs: usize) -> f64 {
        match self {
            Self::Uniform => n_obs as f64,
            Self::Frequency(w) | Self::Analytic(w) | Self::Sampling(w) => w.iter().sum(),
        }
    }

    /// Return the number of strictly positive active observations (`w_i > 0`).
    #[must_use]
    pub fn n_active(&self, n_obs: usize) -> usize {
        match self {
            Self::Uniform => n_obs,
            Self::Frequency(w) | Self::Analytic(w) | Self::Sampling(w) => {
                w.iter().filter(|&&v| v.is_finite() && v > 0.0).count()
            }
        }
    }

    /// Return the effective degrees-of-freedom sample size `n_eff`:
    /// - `Uniform`: `n_obs`
    /// - `Frequency`: exact integer sum `N_f = sum(w_i)`
    /// - `Analytic` / `Sampling`: active observation count `n_active`
    ///
    /// # Errors
    ///
    /// Propagates any validation error from [`Self::validate_len`].
    pub fn n_eff(&self, n_obs: usize) -> SoResult<f64> {
        self.validate_len(n_obs)?;
        match self {
            Self::Uniform => Ok(n_obs as f64),
            Self::Frequency(w) => {
                let total = validate_frequency_weights_slice(w)?;
                Ok(total as f64)
            }
            Self::Analytic(_) | Self::Sampling(_) => Ok(self.n_active(n_obs) as f64),
        }
    }

    /// Return the Kish effective sample size (`W_1^2 / W_2` for `Analytic`/`Sampling`,
    /// exact `N_f` for `Frequency`, and `n_obs` for `Uniform`), computed using power-of-two
    /// equilibrated active weights to prevent overflow or underflow at extreme weight scales.
    ///
    /// # Errors
    ///
    /// Propagates any validation or equilibration error.
    pub fn kish_ess(&self, n_obs: usize) -> SoResult<f64> {
        self.validate_len(n_obs)?;
        match self {
            Self::Uniform => Ok(n_obs as f64),
            Self::Frequency(w) => {
                let total = validate_frequency_weights_slice(w)?;
                Ok(total as f64)
            }
            Self::Analytic(w) | Self::Sampling(w) => {
                let eq = equilibrate_continuous_active(w)?;
                let mut w1 = 0.0_f64;
                let mut w2 = 0.0_f64;
                for &v in &eq {
                    w1 += v;
                    w2 += v * v;
                }
                let ess = (w1 * w1) / w2;
                if !ess.is_finite() || ess <= 0.0 {
                    return Err(SoError::NumericalInstability(
                        "failed to compute finite positive Kish effective sample size".to_owned(),
                    ));
                }
                Ok(ess)
            }
        }
    }

    /// Return the strictly ascending zero-based indices of all active observations (`w_i > 0`).
    #[must_use]
    pub fn active_indices(&self, n_obs: usize) -> Vec<usize> {
        match self {
            Self::Uniform => (0..n_obs).collect(),
            Self::Frequency(w) | Self::Analytic(w) | Self::Sampling(w) => w
                .iter()
                .enumerate()
                .filter_map(|(idx, &v)| (v.is_finite() && v > 0.0).then_some(idx))
                .collect(),
        }
    }

    /// Slice weights to strictly ascending `kept_rows` and re-validate both full-vector
    /// invariants and retained weights.
    ///
    /// - Rejects empty, duplicate, non-ascending, or out-of-bounds `kept_rows` across all
    ///   variants (including [`Weights::Uniform`]).
    /// - Pre-scans all entries `0..w.len()` of non-uniform weights before slicing: rejects
    ///   `±Inf` (`NonFiniteInput`), negative values (`InvalidInput`), and non-`NaN`
    ///   fractional / `> 2^53` `Frequency` weights (`InvalidInput`) even on unselected rows,
    ///   while permitting `NaN` on omitted rows and rejecting `NaN` on retained rows.
    /// - Re-validates retained weights so all-zero retained samples fail loudly.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `kept_rows` is empty,
    /// [`SoError::InvalidInput`] if `kept_rows` is non-ascending/duplicated/out-of-bounds or
    /// weight domain rules fail, or [`SoError::NonFiniteInput`] on any `±Inf` or selected `NaN`.
    pub fn select_rows(&self, kept_rows: &[usize]) -> SoResult<Self> {
        if kept_rows.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: "weights".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        for pair in kept_rows.windows(2) {
            if pair[0] >= pair[1] {
                return Err(SoError::InvalidInput(format!(
                    "Weights::select_rows: kept_rows must be strictly ascending without duplicates (found {} followed by {})",
                    pair[0], pair[1]
                )));
            }
        }
        match self {
            Self::Uniform => Ok(Self::Uniform),
            Self::Frequency(w) | Self::Analytic(w) | Self::Sampling(w) => {
                let is_freq = matches!(self, Self::Frequency(_));
                for (index, &raw_w) in w.iter().enumerate() {
                    if raw_w.is_infinite() {
                        return Err(SoError::NonFiniteInput {
                            name: "weights".to_owned(),
                            index,
                        });
                    }
                    if raw_w.is_nan() {
                        continue;
                    }
                    let v = if raw_w == 0.0 { 0.0 } else { raw_w };
                    if v < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "weight at index {index} must be non-negative, got {v}"
                        )));
                    }
                    if is_freq && (v.fract() != 0.0 || v > MAX_EXACT_F64_INT_F64) {
                        return Err(SoError::InvalidInput(format!(
                            "frequency weight at index {index} must be an exact non-negative integer <= 2^53, got {v}"
                        )));
                    }
                }
                let n = w.len();
                let mut sliced = Vec::with_capacity(kept_rows.len());
                for (pos, &r) in kept_rows.iter().enumerate() {
                    if r >= n {
                        return Err(SoError::InvalidInput(format!(
                            "Weights::select_rows: row index {r} at position {pos} out of bounds for {n} weight(s)"
                        )));
                    }
                    sliced.push(w[r]);
                }
                match self {
                    Self::Uniform => Ok(Self::Uniform),
                    Self::Frequency(_) => Self::frequency(sliced),
                    Self::Analytic(_) => Self::analytic(sliced),
                    Self::Sampling(_) => Self::sampling(sliced),
                }
            }
        }
    }

    /// Return validated active weights (`w_i > 0`, aligned with [`Self::active_indices`]):
    /// - `Uniform`: `vec![1.0; n_obs]`
    /// - `Frequency`: unscaled positive integer replication counts (never rescaled)
    /// - `Analytic` / `Sampling`: scaled by exact power-of-two `2^(-floor(log2(w_max)))` so
    ///   `max(w_eq) in [1.0, 2.0)` with 0-ULP mantissa preservation.
    ///
    /// # Errors
    ///
    /// Returns any error from [`Self::validate_len`], or [`SoError::NumericalInstability`] if
    /// any positive `Analytic`/`Sampling` weight underflows to `0.0` under equilibration.
    pub fn equilibrated_active(&self, n_obs: usize) -> SoResult<Vec<f64>> {
        self.validate_len(n_obs)?;
        match self {
            Self::Uniform => Ok(vec![1.0; n_obs]),
            Self::Frequency(w) => Ok(w.iter().copied().filter(|&v| v > 0.0).collect()),
            Self::Analytic(w) | Self::Sampling(w) => equilibrate_continuous_active(w),
        }
    }

    /// Return weights rescaled to sum to `n_obs` (unit average weight).
    ///
    /// Uses power-of-two equilibration internally for `Analytic`/`Sampling` so extreme weight
    /// scales never overflow `sum(w_i)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `n_obs == 0`, or any error
    /// from [`Self::validate_len`] / equilibration.
    pub fn normalized(&self, n_obs: usize) -> SoResult<Vec<f64>> {
        self.validate_len(n_obs)?;
        match self {
            Self::Uniform => Ok(vec![1.0; n_obs]),
            Self::Frequency(w) => {
                let total = validate_frequency_weights_slice(w)? as f64;
                let scale = (n_obs as f64) / total;
                Ok(w.iter()
                    .map(|&val| if val == 0.0 { 0.0 } else { val * scale })
                    .collect())
            }
            Self::Analytic(w) | Self::Sampling(w) => {
                let active_eq = equilibrate_continuous_active(w)?;
                let total_eq: f64 = active_eq.iter().sum();
                if !total_eq.is_finite() || total_eq <= 0.0 {
                    return Err(SoError::NumericalInstability(
                        "failed to normalize equilibrated weights".to_owned(),
                    ));
                }
                let scale = (n_obs as f64) / total_eq;
                let mut out = Vec::with_capacity(n_obs);
                let mut eq_iter = active_eq.into_iter();
                for &val in w {
                    if val > 0.0 {
                        let scaled = eq_iter.next().unwrap_or(0.0) * scale;
                        out.push(scaled);
                    } else {
                        out.push(0.0);
                    }
                }
                Ok(out)
            }
        }
    }
}
