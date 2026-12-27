//! Counterfactual and representative `datagrid` table construction ([`GridMode`]).
//!
//! Implements ADR-006 §1.1:
//! - [`GridMode::MeanOrMode`] (default): Cartesian product of user overrides, holding remaining
//!   numeric columns at active weighted means and categorical/boolean columns at active weighted
//!   modes with deterministic tie-breaking.
//! - [`GridMode::Balanced`]: Cartesian product over all active observed categorical/boolean levels
//!   plus user overrides, holding continuous numeric columns at active weighted means.
//! - [`GridMode::Counterfactual`]: Kronecker replication of the retained sample
//!   ($n_{\text{ret}} \times |\text{grid}|$ rows), overriding only specified columns and carrying
//!   replicated observation weights.

use std::collections::{BTreeMap, BTreeSet};

use indexmap::{IndexMap, IndexSet};
use serde::{Deserialize, Serialize};
use so_core::{
    ColumnView, MissingPolicy, OwnedColumn, SoError, SoResult, Table, TableView, Weights,
    validate_finite_slice,
};
use so_formula::FormulaEncoding;
use so_special::NeumaierSum;

use crate::post::{DifferentiablePredictor, GridMode, OwnedDataTable, normalized_group_weights};

/// Typed grid override values supplied to [`datagrid`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "dtype", content = "values", rename_all = "snake_case")]
pub enum GridValue {
    /// Numeric floating-point grid levels.
    F64(Vec<f64>),
    /// Integer grid levels.
    I64(Vec<i64>),
    /// Boolean grid levels.
    Bool(Vec<bool>),
    /// Categorical string level names.
    Categorical(Vec<String>),
}

impl GridValue {
    /// Number of override values in this column.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Categorical(v) => v.len(),
        }
    }

    /// Return `true` if this override has zero values.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl From<Vec<f64>> for GridValue {
    fn from(v: Vec<f64>) -> Self {
        Self::F64(v)
    }
}

impl From<&[f64]> for GridValue {
    fn from(v: &[f64]) -> Self {
        Self::F64(v.to_vec())
    }
}

impl From<Vec<i64>> for GridValue {
    fn from(v: Vec<i64>) -> Self {
        Self::I64(v)
    }
}

impl From<Vec<bool>> for GridValue {
    fn from(v: Vec<bool>) -> Self {
        Self::Bool(v)
    }
}

impl From<Vec<String>> for GridValue {
    fn from(v: Vec<String>) -> Self {
        Self::Categorical(v)
    }
}

impl From<&[&str]> for GridValue {
    fn from(v: &[&str]) -> Self {
        Self::Categorical(v.iter().map(|&s| s.to_owned()).collect())
    }
}

/// Configuration options for [`datagrid`].
#[derive(Debug, Clone, PartialEq)]
pub struct DataGridOptions {
    /// Grid construction strategy (`MeanOrMode` default, `Balanced`, or `Counterfactual`).
    pub mode: GridMode,
    /// Missing-value policy (`MissingPolicy::Raise` default; `Propagate` is rejected).
    pub missing: MissingPolicy,
    /// Observation weights governing active-set (`w_i > 0`) means, modes, and counterfactual replication.
    pub weights: Weights,
    /// Explicit column names treated as categorical/group variables when `I64`-typed.
    pub categorical_columns: Vec<String>,
}

impl Default for DataGridOptions {
    fn default() -> Self {
        Self {
            mode: GridMode::MeanOrMode,
            missing: MissingPolicy::Raise,
            weights: Weights::Uniform,
            categorical_columns: Vec::new(),
        }
    }
}

impl DataGridOptions {
    /// Create default [`DataGridOptions`] (`MeanOrMode`, `MissingPolicy::Raise`, `Weights::Uniform`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set grid construction mode.
    #[must_use]
    pub fn with_mode(mut self, mode: GridMode) -> Self {
        self.mode = mode;
        self
    }

    /// Set missing-value policy (`Raise` or `Omit`; `Propagate` is rejected).
    #[must_use]
    pub fn with_missing(mut self, missing: MissingPolicy) -> Self {
        self.missing = missing;
        self
    }

    /// Set `ADR-005` observation weights.
    #[must_use]
    pub fn with_weights(mut self, weights: Weights) -> Self {
        self.weights = weights;
        self
    }

    /// Mark specific `I64` columns as categorical so they use active weighted mode instead of mean.
    #[must_use]
    pub fn with_categorical_columns<S: Into<String>>(
        mut self,
        cols: impl IntoIterator<Item = S>,
    ) -> Self {
        self.categorical_columns = cols.into_iter().map(Into::into).collect();
        self
    }
}

/// Materialized data grid alongside replicated weights and provenance metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct DataGridResult {
    /// Materialized owned table (call `.table.as_view()` to pass into `predictions`/`comparisons`/`slopes`).
    pub table: OwnedDataTable,
    /// Observation weights aligned with `table` (`Uniform` for `MeanOrMode`/`Balanced`,
    /// replicated retained weights for `Counterfactual`).
    pub weights: Weights,
    /// Column names varied across grid combinations in Cartesian-product order.
    pub grid_columns: Vec<String>,
    /// Grid mode used.
    pub mode: GridMode,
    /// Zero-based retained row indices from the source table.
    pub kept_rows: Vec<usize>,
}

/// Construct a representative or counterfactual [`DataGridResult`] from `table` and user `overrides`.
///
/// Strictly enforces ADR-006 §1.1:
/// - Rejects [`MissingPolicy::Propagate`] with [`SoError::InvalidInput`].
/// - Unconditionally rejects `±Inf` in any input column, override, or weight with
///   [`SoError::NonFiniteInput`] under all missing policies.
/// - Excludes dead rows (`w_i = 0`) from all weighted means, modes, and balanced level sets.
/// - Applies deterministic tie-breaking on modes (smallest `i64`, `false < true`, first
///   dictionary level for `Categorical`).
///
/// # Errors
///
/// Returns [`SoError`] on empty inputs, invalid overrides, non-finite values, invalid weights,
/// or incompatible column types.
pub fn datagrid(
    table: &TableView<'_>,
    overrides: &IndexMap<String, GridValue>,
    options: &DataGridOptions,
) -> SoResult<DataGridResult> {
    datagrid_inner(table, overrides, options, None)
}

/// Model-aware convenience wrapper around [`datagrid`] that restricts scanning, missing-data
/// validation, and [`GridMode::Balanced`] level expansion strictly to the model's referenced
/// predictor columns $\cup$ `overrides.keys()`, and automatically extracts categorical metadata
/// from `model.formula_encoding()` when present.
///
/// Unreferenced response (`y`), fixed-effect, or auxiliary columns in `table` never trigger
/// missing-value failures or explode balanced grids.
///
/// # Errors
///
/// Propagates all validation and construction errors from [`datagrid`].
pub fn datagrid_for_model(
    model: &dyn DifferentiablePredictor,
    table: &TableView<'_>,
    overrides: &IndexMap<String, GridValue>,
    options: &DataGridOptions,
) -> SoResult<DataGridResult> {
    let enc = model.formula_encoding();
    let mut referenced: IndexSet<String> = IndexSet::new();
    if let Some(formula_enc) = enc {
        let pred_enc = formula_enc.predictor_only(model.include_iv_endog_in_predictors(), true);
        for blk in std::iter::once(&pred_enc.main).chain(pred_enc.iv_endog.as_ref()) {
            for term in &blk.terms {
                for ef in &term.factors {
                    if let Some(cat) = &ef.categorical {
                        referenced.insert(cat.var.clone());
                    } else {
                        ef.factor.referenced_vars(&mut referenced);
                    }
                }
            }
        }
        for off in &pred_enc.offsets {
            off.referenced_vars(&mut referenced);
        }
    } else {
        for name in model.raw_predictor_names() {
            if name != "(Intercept)" {
                referenced.insert(name.clone());
            }
        }
    }
    for key in overrides.keys() {
        referenced.insert(key.clone());
    }

    let mut projected = TableView::new();
    for (name, col) in table.iter() {
        if referenced.contains(name) {
            projected.insert(name, col)?;
        }
    }
    if projected.is_empty() {
        return Err(SoError::InvalidInput(
            "datagrid_for_model: none of the model's predictor or override columns exist in table"
                .to_owned(),
        ));
    }
    datagrid_inner(&projected, overrides, options, enc)
}

fn datagrid_inner(
    table: &TableView<'_>,
    overrides: &IndexMap<String, GridValue>,
    options: &DataGridOptions,
    encoding: Option<&FormulaEncoding>,
) -> SoResult<DataGridResult> {
    let n_raw = table.nrows();
    if table.is_empty() || n_raw == 0 {
        return Err(SoError::InsufficientObservations {
            context: "datagrid".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    // 1. Unconditional ±Inf scan on all input columns, overrides, and weights BEFORE policy checks.
    for (name, col) in table.iter() {
        if let ColumnView::F64(s) = col {
            for (index, &v) in s.iter().enumerate() {
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: name.to_owned(),
                        index,
                    });
                }
            }
        }
    }
    if let Some(w) = options.weights.as_slice() {
        if w.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "datagrid weights".to_owned(),
                expected: n_raw,
                actual: w.len(),
            });
        }
        for (index, &v) in w.iter().enumerate() {
            if v.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: "weights".to_owned(),
                    index,
                });
            }
        }
    }
    // Determine categorical-tagged I64 columns from options and FormulaEncoding.
    let mut cat_i64_set: BTreeSet<String> = options.categorical_columns.iter().cloned().collect();
    if let Some(enc) = encoding {
        for key in enc.categorical_levels.keys() {
            cat_i64_set.insert(key.clone());
        }
    }

    validate_overrides(table, overrides, &cat_i64_set, encoding)?;

    // 2. Reject Propagate and determine listwise retained rows R.
    options.missing.validate_for_estimation("datagrid")?;

    let mut valid = vec![true; n_raw];
    for (name, col) in table.iter() {
        match col {
            ColumnView::F64(s) => {
                for (index, &v) in s.iter().enumerate() {
                    if v.is_nan() {
                        match options.missing {
                            MissingPolicy::Raise => {
                                return Err(SoError::NonFiniteInput {
                                    name: name.to_owned(),
                                    index,
                                });
                            }
                            MissingPolicy::Omit => valid[index] = false,
                            MissingPolicy::Propagate => {
                                return Err(SoError::InvalidInput(
                                    "datagrid does not support MissingPolicy::Propagate".to_owned(),
                                ));
                            }
                        }
                    }
                }
            }
            ColumnView::Categorical { codes, levels } => {
                let n_lvl = levels.len();
                for (index, &code) in codes.iter().enumerate() {
                    if code < 0 {
                        match options.missing {
                            MissingPolicy::Raise => {
                                return Err(SoError::NonFiniteInput {
                                    name: name.to_owned(),
                                    index,
                                });
                            }
                            MissingPolicy::Omit => valid[index] = false,
                            MissingPolicy::Propagate => {
                                return Err(SoError::InvalidInput(
                                    "datagrid does not support MissingPolicy::Propagate".to_owned(),
                                ));
                            }
                        }
                    } else if (code as usize) >= n_lvl {
                        return Err(SoError::InvalidInput(format!(
                            "datagrid: categorical code {code} in column `{name}` at row {index} out of bounds for {n_lvl} level(s)"
                        )));
                    }
                }
            }
            ColumnView::I64(_) | ColumnView::Bool(_) => {}
        }
    }
    if let Some(w) = options.weights.as_slice() {
        for (index, &v) in w.iter().enumerate() {
            if v.is_nan() {
                match options.missing {
                    MissingPolicy::Raise => {
                        return Err(SoError::NonFiniteInput {
                            name: "weights".to_owned(),
                            index,
                        });
                    }
                    MissingPolicy::Omit => valid[index] = false,
                    MissingPolicy::Propagate => {
                        return Err(SoError::InvalidInput(
                            "datagrid does not support MissingPolicy::Propagate".to_owned(),
                        ));
                    }
                }
            }
        }
    }

    let kept_rows: Vec<usize> = valid
        .into_iter()
        .enumerate()
        .filter_map(|(idx, ok)| ok.then_some(idx))
        .collect();
    if kept_rows.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "datagrid (all rows omitted)".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    let weights_ret = options.weights.select_rows(&kept_rows)?;
    let n_ret = kept_rows.len();
    let active_local = weights_ret.active_indices(n_ret);
    if active_local.is_empty() {
        return Err(SoError::InvalidInput(
            "datagrid: no strictly positive active weights remain".to_owned(),
        ));
    }
    let w_norm = normalized_group_weights(&weights_ret, &active_local)?;

    // 3. Build the ordered list of varied grid columns and their override values.
    let mut grid_specs: IndexMap<String, GridValue> = IndexMap::new();
    for (name, val) in overrides {
        grid_specs.insert(name.clone(), val.clone());
    }

    if options.mode == GridMode::Balanced {
        for (name, col) in table.iter() {
            if grid_specs.contains_key(name) {
                continue;
            }
            match col {
                ColumnView::Categorical { codes, levels } => {
                    let mut present = vec![false; levels.len()];
                    for &local_i in &active_local {
                        let code = codes[kept_rows[local_i]];
                        if code >= 0 && (code as usize) < levels.len() {
                            present[code as usize] = true;
                        }
                    }
                    let obs_levels: Vec<String> = levels
                        .iter()
                        .enumerate()
                        .filter(|&(idx, _)| present[idx])
                        .map(|(_, lvl)| lvl.clone())
                        .collect();
                    if !obs_levels.is_empty() {
                        grid_specs.insert(name.to_owned(), GridValue::Categorical(obs_levels));
                    }
                }
                ColumnView::Bool(s) => {
                    let mut has_false = false;
                    let mut has_true = false;
                    for &local_i in &active_local {
                        if s[kept_rows[local_i]] {
                            has_true = true;
                        } else {
                            has_false = true;
                        }
                    }
                    let mut vals = Vec::with_capacity(2);
                    if has_false {
                        vals.push(false);
                    }
                    if has_true {
                        vals.push(true);
                    }
                    if !vals.is_empty() {
                        grid_specs.insert(name.to_owned(), GridValue::Bool(vals));
                    }
                }
                ColumnView::I64(s) if cat_i64_set.contains(name) => {
                    let unique: BTreeSet<i64> = active_local
                        .iter()
                        .map(|&local_i| s[kept_rows[local_i]])
                        .collect();
                    if !unique.is_empty() {
                        grid_specs.insert(
                            name.to_owned(),
                            GridValue::I64(unique.into_iter().collect()),
                        );
                    }
                }
                ColumnView::F64(_) | ColumnView::I64(_) => {}
            }
        }
    }

    // Compute total grid combinations = product of grid_specs lengths (1 if empty).
    let mut n_combos: usize = 1;
    for (name, spec) in &grid_specs {
        n_combos = n_combos.checked_mul(spec.len()).ok_or_else(|| {
            SoError::InvalidInput(format!(
                "datagrid: Cartesian product size overflowed at column `{name}`"
            ))
        })?;
    }
    let grid_columns: Vec<String> = grid_specs.keys().cloned().collect();

    // Compute strides for odometer Cartesian product (first column varies slowest).
    let mut strides = vec![1usize; grid_specs.len()];
    for idx in (0..grid_specs.len().saturating_sub(1)).rev() {
        let next_len = grid_specs
            .get_index(idx + 1)
            .map_or(1, |(_, spec)| spec.len());
        strides[idx] = strides[idx + 1] * next_len;
    }

    match options.mode {
        GridMode::MeanOrMode | GridMode::Balanced => {
            let mut out_table = Table::new();
            // Emit all original table columns in original order, overriding those in grid_specs.
            for (name, col) in table.iter() {
                let owned = if let Some((spec_idx, _, spec)) = grid_specs.get_full(name) {
                    expand_grid_column(
                        spec,
                        n_combos,
                        strides[spec_idx],
                        1,
                        Some(col),
                        encoding.and_then(|e| e.categorical_levels.get(name)),
                    )?
                } else {
                    typical_column(
                        name,
                        col,
                        &kept_rows,
                        &active_local,
                        &w_norm,
                        n_combos,
                        cat_i64_set.contains(name),
                    )?
                };
                out_table.insert(name, owned)?;
            }
            // Append any user-specified override columns not present in source table.
            for (spec_idx, (name, spec)) in grid_specs.iter().enumerate() {
                if !table.contains_column(name) {
                    let owned = expand_grid_column(
                        spec,
                        n_combos,
                        strides[spec_idx],
                        1,
                        None,
                        encoding.and_then(|e| e.categorical_levels.get(name)),
                    )?;
                    out_table.insert(name.as_str(), owned)?;
                }
            }
            Ok(DataGridResult {
                table: out_table,
                weights: Weights::Uniform,
                grid_columns,
                mode: options.mode,
                kept_rows,
            })
        }
        GridMode::Counterfactual => {
            let total_rows = n_combos.checked_mul(n_ret).ok_or_else(|| {
                SoError::InvalidInput(
                    "datagrid(Counterfactual): total replicated row count overflowed".to_owned(),
                )
            })?;
            let mut out_table = Table::new();
            for (name, col) in table.iter() {
                let owned = if let Some((spec_idx, _, spec)) = grid_specs.get_full(name) {
                    expand_grid_column(
                        spec,
                        n_combos,
                        strides[spec_idx],
                        n_ret,
                        Some(col),
                        encoding.and_then(|e| e.categorical_levels.get(name)),
                    )?
                } else {
                    replicate_observed_column(col, &kept_rows, n_combos, total_rows)?
                };
                out_table.insert(name, owned)?;
            }
            for (spec_idx, (name, spec)) in grid_specs.iter().enumerate() {
                if !table.contains_column(name) {
                    let owned = expand_grid_column(
                        spec,
                        n_combos,
                        strides[spec_idx],
                        n_ret,
                        None,
                        encoding.and_then(|e| e.categorical_levels.get(name)),
                    )?;
                    out_table.insert(name.as_str(), owned)?;
                }
            }
            let replicated_weights = replicate_weights(&weights_ret, n_combos)?;
            Ok(DataGridResult {
                table: out_table,
                weights: replicated_weights,
                grid_columns,
                mode: GridMode::Counterfactual,
                kept_rows,
            })
        }
    }
}

fn validate_overrides(
    table: &TableView<'_>,
    overrides: &IndexMap<String, GridValue>,
    cat_i64_set: &BTreeSet<String>,
    encoding: Option<&FormulaEncoding>,
) -> SoResult<()> {
    const MAX_EXACT_I64: u64 = 1_u64 << 53;
    for (name, val) in overrides {
        if val.is_empty() {
            return Err(SoError::InvalidInput(format!(
                "datagrid override for column `{name}` must be non-empty"
            )));
        }
        let source_col = table.column(name).ok();
        let cat_state = encoding.and_then(|e| e.categorical_levels.get(name));
        let is_cat_i64 = cat_i64_set.contains(name);

        match val {
            GridValue::F64(s) => {
                validate_finite_slice(name, s)?;
                if cat_state.is_some()
                    || is_cat_i64
                    || matches!(
                        source_col,
                        Some(ColumnView::Bool(_) | ColumnView::Categorical { .. })
                    )
                {
                    return Err(SoError::InvalidInput(format!(
                        "datagrid: numeric f64 override is incompatible with non-numeric/categorical column `{name}`"
                    )));
                }
            }
            GridValue::I64(s) => {
                if matches!(
                    source_col,
                    Some(ColumnView::Bool(_) | ColumnView::Categorical { .. })
                ) {
                    return Err(SoError::InvalidInput(format!(
                        "datagrid: i64 override is incompatible with `{}` column `{name}`",
                        source_col.map_or("categorical", |c| c.dtype_name())
                    )));
                }
                if let Some(state) = cat_state {
                    for &v in s {
                        let lbl = v.to_string();
                        if !state.levels.contains(&lbl) {
                            return Err(SoError::InvalidInput(format!(
                                "datagrid: unseen categorical level `{lbl}` for column `{name}` (valid levels: [{}])",
                                state.levels.join(", ")
                            )));
                        }
                    }
                } else if !is_cat_i64 {
                    for (idx, &v) in s.iter().enumerate() {
                        if v.unsigned_abs() > MAX_EXACT_I64 {
                            return Err(SoError::InvalidInput(format!(
                                "datagrid: integer override {v} in column `{name}` at index {idx} exceeds exact f64 precision (2^53)"
                            )));
                        }
                    }
                }
            }
            GridValue::Bool(_) => {
                if matches!(
                    source_col,
                    Some(ColumnView::F64(_) | ColumnView::I64(_) | ColumnView::Categorical { .. })
                ) {
                    return Err(SoError::InvalidInput(format!(
                        "datagrid: bool override is incompatible with `{}` column `{name}`",
                        source_col.map_or("unknown", |c| c.dtype_name())
                    )));
                }
            }
            GridValue::Categorical(levels_in) => {
                if matches!(source_col, Some(ColumnView::F64(_) | ColumnView::Bool(_)))
                    || (matches!(source_col, Some(ColumnView::I64(_)))
                        && !is_cat_i64
                        && cat_state.is_none())
                {
                    return Err(SoError::InvalidInput(format!(
                        "datagrid: categorical override is incompatible with numeric/bool column `{name}`"
                    )));
                }
                if let Some(state) = cat_state {
                    for lvl in levels_in {
                        if !state.levels.contains(lvl) {
                            return Err(SoError::InvalidInput(format!(
                                "datagrid: unseen categorical level `{lvl}` for column `{name}` (valid levels: [{}])",
                                state.levels.join(", ")
                            )));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Compute active weighted mean (for numeric) or active weighted mode (with deterministic
/// tie-breaking) for a single non-overridden column, repeated `n_rows` times.
fn typical_column(
    name: &str,
    col: ColumnView<'_>,
    kept_rows: &[usize],
    active_local: &[usize],
    w_norm: &[f64],
    n_rows: usize,
    treat_i64_as_categorical: bool,
) -> SoResult<OwnedColumn> {
    match col {
        ColumnView::F64(s) => {
            let mut sum = NeumaierSum::new();
            for (&local_i, &w) in active_local.iter().zip(w_norm.iter()) {
                sum.add(w * s[kept_rows[local_i]]);
            }
            let mean = sum.sum();
            if !mean.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "datagrid: active weighted mean for `{name}` is non-finite"
                )));
            }
            Ok(OwnedColumn::F64(vec![mean; n_rows]))
        }
        ColumnView::I64(s) => {
            if treat_i64_as_categorical {
                let mut counts: BTreeMap<i64, f64> = BTreeMap::new();
                for (&local_i, &w) in active_local.iter().zip(w_norm.iter()) {
                    *counts.entry(s[kept_rows[local_i]]).or_insert(0.0) += w;
                }
                // BTreeMap iterates in strictly ascending integer order; strictly-greater update
                // guarantees deterministic tie-breaking by smallest integer.
                let mut best_val = 0_i64;
                let mut best_w = -1.0_f64;
                for (val, total_w) in counts {
                    if total_w > best_w {
                        best_w = total_w;
                        best_val = val;
                    }
                }
                Ok(OwnedColumn::I64(vec![best_val; n_rows]))
            } else {
                const MAX_EXACT: u64 = 1_u64 << 53;
                let mut sum = NeumaierSum::new();
                for (&local_i, &w) in active_local.iter().zip(w_norm.iter()) {
                    let v = s[kept_rows[local_i]];
                    if v.unsigned_abs() > MAX_EXACT {
                        return Err(SoError::InvalidInput(format!(
                            "datagrid: integer value {v} in column `{name}` exceeds exact f64 precision (2^53)"
                        )));
                    }
                    sum.add(w * (v as f64));
                }
                let mean = sum.sum();
                if !mean.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "datagrid: active weighted mean for `{name}` is non-finite"
                    )));
                }
                Ok(OwnedColumn::F64(vec![mean; n_rows]))
            }
        }
        ColumnView::Bool(s) => {
            let mut w_false = NeumaierSum::new();
            let mut w_true = NeumaierSum::new();
            for (&local_i, &w) in active_local.iter().zip(w_norm.iter()) {
                if s[kept_rows[local_i]] {
                    w_true.add(w);
                } else {
                    w_false.add(w);
                }
            }
            // Deterministic tie-breaking: `false` wins on exact tie.
            let mode = w_true.sum() > w_false.sum();
            Ok(OwnedColumn::Bool(vec![mode; n_rows]))
        }
        ColumnView::Categorical { codes, levels } => {
            let mut weights_by_code = vec![0.0_f64; levels.len()];
            for (&local_i, &w) in active_local.iter().zip(w_norm.iter()) {
                let c = codes[kept_rows[local_i]] as usize;
                weights_by_code[c] += w;
            }
            // Ascending code order + strictly-greater guarantees deterministic tie-breaking by
            // first dictionary level.
            let mut best_code: i32 = 0;
            let mut best_w = -1.0_f64;
            for (c, &tw) in weights_by_code.iter().enumerate() {
                if tw > best_w {
                    best_w = tw;
                    best_code = c as i32;
                }
            }
            Ok(OwnedColumn::Categorical {
                codes: vec![best_code; n_rows],
                levels: levels.to_vec(),
            })
        }
    }
}

/// Expand a grid override `spec` across `n_combos` combinations with `repeat_per_combo` rows each.
fn expand_grid_column(
    spec: &GridValue,
    n_combos: usize,
    stride: usize,
    repeat_per_combo: usize,
    source_col: Option<ColumnView<'_>>,
    cat_state: Option<&so_formula::CategoricalState>,
) -> SoResult<OwnedColumn> {
    let n_vals = spec.len();
    let total_rows = n_combos * repeat_per_combo;
    match spec {
        GridValue::F64(vals) => {
            let mut out = Vec::with_capacity(total_rows);
            for combo in 0..n_combos {
                let v = vals[(combo / stride) % n_vals];
                for _ in 0..repeat_per_combo {
                    out.push(v);
                }
            }
            Ok(OwnedColumn::F64(out))
        }
        GridValue::I64(vals) => {
            let mut out = Vec::with_capacity(total_rows);
            for combo in 0..n_combos {
                let v = vals[(combo / stride) % n_vals];
                for _ in 0..repeat_per_combo {
                    out.push(v);
                }
            }
            Ok(OwnedColumn::I64(out))
        }
        GridValue::Bool(vals) => {
            let mut out = Vec::with_capacity(total_rows);
            for combo in 0..n_combos {
                let v = vals[(combo / stride) % n_vals];
                for _ in 0..repeat_per_combo {
                    out.push(v);
                }
            }
            Ok(OwnedColumn::Bool(out))
        }
        GridValue::Categorical(vals) => {
            // Preserve canonical dictionary level order from FormulaEncoding or source column.
            let mut levels: Vec<String> = if let Some(state) = cat_state {
                state.levels.clone()
            } else if let Some(ColumnView::Categorical { levels, .. }) = source_col {
                levels.to_vec()
            } else {
                Vec::new()
            };
            for v in vals {
                if !levels.contains(v) {
                    levels.push(v.clone());
                }
            }
            let level_to_code: BTreeMap<&str, i32> = levels
                .iter()
                .enumerate()
                .map(|(i, s)| (s.as_str(), i as i32))
                .collect();
            let mut codes = Vec::with_capacity(total_rows);
            for combo in 0..n_combos {
                let lvl = &vals[(combo / stride) % n_vals];
                let code = level_to_code.get(lvl.as_str()).copied().ok_or_else(|| {
                    SoError::InvalidInput(format!("datagrid: unknown categorical level `{lvl}`"))
                })?;
                for _ in 0..repeat_per_combo {
                    codes.push(code);
                }
            }
            Ok(OwnedColumn::Categorical { codes, levels })
        }
    }
}

fn replicate_observed_column(
    col: ColumnView<'_>,
    kept_rows: &[usize],
    n_combos: usize,
    total_rows: usize,
) -> SoResult<OwnedColumn> {
    match col {
        ColumnView::F64(s) => {
            let mut out = Vec::with_capacity(total_rows);
            for _ in 0..n_combos {
                for &r in kept_rows {
                    out.push(s[r]);
                }
            }
            Ok(OwnedColumn::F64(out))
        }
        ColumnView::I64(s) => {
            let mut out = Vec::with_capacity(total_rows);
            for _ in 0..n_combos {
                for &r in kept_rows {
                    out.push(s[r]);
                }
            }
            Ok(OwnedColumn::I64(out))
        }
        ColumnView::Bool(s) => {
            let mut out = Vec::with_capacity(total_rows);
            for _ in 0..n_combos {
                for &r in kept_rows {
                    out.push(s[r]);
                }
            }
            Ok(OwnedColumn::Bool(out))
        }
        ColumnView::Categorical { codes, levels } => {
            let mut out = Vec::with_capacity(total_rows);
            for _ in 0..n_combos {
                for &r in kept_rows {
                    out.push(codes[r]);
                }
            }
            Ok(OwnedColumn::Categorical {
                codes: out,
                levels: levels.to_vec(),
            })
        }
    }
}

fn replicate_weights(weights_ret: &Weights, n_combos: usize) -> SoResult<Weights> {
    match weights_ret {
        Weights::Uniform => Ok(Weights::Uniform),
        Weights::Frequency(w) => {
            let mut out = Vec::with_capacity(w.len() * n_combos);
            for _ in 0..n_combos {
                out.extend_from_slice(w);
            }
            Weights::frequency(out)
        }
        Weights::Analytic(w) => {
            let mut out = Vec::with_capacity(w.len() * n_combos);
            for _ in 0..n_combos {
                out.extend_from_slice(w);
            }
            Weights::analytic(out)
        }
        Weights::Sampling(w) => {
            let mut out = Vec::with_capacity(w.len() * n_combos);
            for _ in 0..n_combos {
                out.extend_from_slice(w);
            }
            Weights::sampling(out)
        }
    }
}
