//! Multi-estimation `fixest`-style formula runner (`FixestMulti`, `feols_multi`,
//! `feglm_multi`, `fepois_multi`, `fenegbin_multi`) with exact `(split, fe_branch, kept_rows)`
//! bucketed union HDFE demeaning and direct `so-core::table` (`etable`) integration.
//!
//! Implements ADR-007 §3.1:
//! - Deterministic Cartesian expansion in `(split) × (fe_branch) × (lhs) × (rhs_branch)` order.
//! - Shared HDFE preparation and deduplicated union column demeaning per
//!   `(split, fe_branch, exact_kept_rows_mask)` bucket in [`feols_multi`], guaranteeing
//!   `< 1e-14` bit-identity with standalone [`FeOlsModel::fit_formula`] even under
//!   [`MissingPolicy::Omit`] with ragged per-column `NaN`s (`1T == 4T` deterministic).
//! - Direct `.to_model_table()` and `.etable(TableFormat)` integration with `so-core::table`.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use so_core::{
    ColumnView, MissingPolicy, ModelTable, OwnedColumn, SoError, SoResult, Table, TableFormat,
    TableView, TabularFit, Weights, etable as core_etable, validate_positive,
};
use so_formula::{DesignMatrix, Formula, MultiFormulaSpec};
use so_linalg::{HdfeSpec, Mat, col_to_vec};
use so_reg::{GlmFamily, GlmLink};

use crate::feglm::{
    FeGlmConfig, FeGlmFit, FeNegBinFit, fit_feglm_parsed_formula, fit_fenegbin_parsed_formula,
};
use crate::panel::{
    FeOlsConfig, FeOlsFit, FeOlsModel, apply_sunab_to_feols_fit, validate_fe_ols_formula_clauses,
};
use crate::utils::{mat_from_col_vecs, validate_alpha};

const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0; // 2^53

/// Validate full-vector non-`NaN` ADR-005 weight invariants up front (`±Inf`, negative values,
/// and fractional / `> 2^53` `Frequency` weights) while preserving `NaN` entries so
/// `Formula::materialize_with_aux` handles them under `MissingPolicy::{Omit, Raise}`.
fn validate_weights_non_nan_invariants(
    weights: &Weights,
    expected_len: usize,
    context: &str,
) -> SoResult<()> {
    let Some(w) = weights.as_slice() else {
        return Ok(());
    };
    if w.len() != expected_len {
        return Err(SoError::DimensionMismatch {
            context: context.to_owned(),
            expected: expected_len,
            actual: w.len(),
        });
    }
    let is_freq = matches!(weights, Weights::Frequency(_));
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
        if is_freq && (v.fract() != 0.0 || v > MAX_EXACT_F64_INT) {
            return Err(SoError::InvalidInput(format!(
                "frequency weight at index {index} must be an exact non-negative integer <= 2^53, got {v}"
            )));
        }
    }
    Ok(())
}

/// Slice `weights` to `rows` while preserving `NaN` entries for subsequent listwise
/// omission/rejection in `Formula::materialize_with_aux`.
fn slice_weights_preserving_nan(
    weights: &Weights,
    rows: &[usize],
    orig_nrows: usize,
    context: &str,
) -> SoResult<Weights> {
    validate_weights_non_nan_invariants(weights, orig_nrows, context)?;
    let Some(w) = weights.as_slice() else {
        return Ok(Weights::Uniform);
    };
    let mut sub = Vec::with_capacity(rows.len());
    for (pos, &r) in rows.iter().enumerate() {
        if r >= w.len() {
            return Err(SoError::InvalidInput(format!(
                "{context}: row index {r} at position {pos} out of bounds for {} weight(s)",
                w.len()
            )));
        }
        sub.push(w[r]);
    }
    Ok(match weights {
        Weights::Uniform => Weights::Uniform,
        Weights::Frequency(_) => Weights::Frequency(sub),
        Weights::Analytic(_) => Weights::Analytic(sub),
        Weights::Sampling(_) => Weights::Sampling(sub),
    })
}

/// Sample-splitting specification for multi-estimation (`fixest::feols(..., split= / fsplit=)`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MultiSplitMode {
    /// Fit on the full input table only (no sample split).
    #[default]
    None,
    /// Fit separately on each sorted distinct non-missing level of the named column.
    Split(String),
    /// Fit on `"Full sample"` first, then separately on each sorted distinct non-missing level
    /// of the named column.
    FSplit(String),
}

/// Collection of fitted models returned by [`feols_multi`], [`feglm_multi`],
/// [`fepois_multi`], and [`fenegbin_multi`] in canonical
/// `(split) × (fe_branch) × (lhs) × (rhs_branch)` Cartesian order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixestMulti<F: TabularFit> {
    /// Original unexpanded multi-estimation formula string.
    pub raw_formula: String,
    /// Sample-splitting mode used to produce these fits.
    pub split_mode: MultiSplitMode,
    /// Fitted models in deterministic `(split) × (fe_branch) × (lhs) × (rhs_branch)` order.
    pub fits: Vec<F>,
    /// Human-readable column header names aligned with `fits` for [`Self::to_model_table`].
    pub model_names: Vec<String>,
    /// Expanded single-model formula strings aligned with `fits`.
    pub formulas: Vec<String>,
    /// Outcome / LHS label per fit.
    pub lhs_labels: Vec<String>,
    /// Stepwise RHS branch label per fit (`""` when no RHS stepwise macro is present).
    pub rhs_step_labels: Vec<String>,
    /// Stepwise FE branch label per fit (`""` when no FE stepwise macro is present).
    pub fe_step_labels: Vec<String>,
    /// Optional sample-split label per fit (`None` for [`MultiSplitMode::None`]).
    pub split_labels: Vec<Option<String>>,
}

impl<F: TabularFit> FixestMulti<F> {
    /// Number of fitted models in this collection.
    #[must_use]
    pub fn len(&self) -> usize {
        self.fits.len()
    }

    /// Return `true` if this collection contains zero fitted models.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fits.is_empty()
    }

    /// Borrow all fitted models as a slice.
    #[must_use]
    pub fn fits(&self) -> &[F] {
        &self.fits
    }

    /// Borrow the fitted model at index `idx`, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<&F> {
        self.fits.get(idx)
    }

    /// Iterate over all fitted models in canonical Cartesian order.
    pub fn iter(&self) -> std::slice::Iter<'_, F> {
        self.fits.iter()
    }

    /// Build a multi-model [`ModelTable`] ready for customization or rendering via `so-core::table`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `self.fits` is empty or model header metadata is inconsistent.
    pub fn to_model_table(&self) -> SoResult<ModelTable> {
        let refs: Vec<&dyn TabularFit> = self.fits.iter().map(|f| f as &dyn TabularFit).collect();
        let table = core_etable(&refs)?;
        let name_refs: Vec<&str> = self.model_names.iter().map(String::as_str).collect();
        table.with_model_names(&name_refs)
    }

    /// Render a side-by-side publication table of all models in this collection.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`Self::to_model_table`].
    pub fn etable(&self, format: TableFormat) -> SoResult<String> {
        Ok(self.to_model_table()?.render(format))
    }
}

/// Format a concise, deterministic model column header for `etable`.
fn format_model_header(
    idx: usize,
    spec: &MultiFormulaSpec,
    split_label: Option<&str>,
    n_splits: usize,
    n_lhs: usize,
    n_rhs: usize,
    n_fe: usize,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if n_splits > 1
        && let Some(sp) = split_label
    {
        parts.push(sp.to_owned());
    }
    if n_lhs > 1 && !spec.lhs_label.is_empty() {
        parts.push(spec.lhs_label.clone());
    }
    if n_fe > 1 && !spec.fe_step_label.is_empty() {
        parts.push(format!("FE: {}", spec.fe_step_label));
    }
    if n_rhs > 1 && !spec.rhs_step_label.is_empty() {
        parts.push(format!("RHS: {}", spec.rhs_step_label));
    }
    if parts.is_empty() {
        format!("({})", idx + 1)
    } else {
        parts.join(" | ")
    }
}

/// Expand `split` into ordered `(Option<split_label>, row_indices)` slices.
fn expand_split_slices(
    table: &TableView<'_>,
    split: &MultiSplitMode,
    missing: MissingPolicy,
    caller: &str,
) -> SoResult<Vec<(Option<String>, Vec<usize>)>> {
    let n = table.nrows();
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: format!("{caller} input table"),
            required: 1,
            actual: 0,
        });
    }
    let (col_name, include_full) = match split {
        MultiSplitMode::None => return Ok(vec![(None, (0..n).collect())]),
        MultiSplitMode::Split(col) => (col.as_str(), false),
        MultiSplitMode::FSplit(col) => (col.as_str(), true),
    };

    let col = table.column(col_name)?;
    let mut slices: Vec<(Option<String>, Vec<usize>)> = Vec::new();
    if include_full {
        slices.push((Some("Full sample".to_owned()), (0..n).collect()));
    }

    match col {
        ColumnView::I64(vals) => {
            let mut groups: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
            for (i, &v) in vals.iter().enumerate() {
                groups.entry(v).or_default().push(i);
            }
            for (k, rows) in groups {
                slices.push((Some(format!("{col_name} == {k}")), rows));
            }
        }
        ColumnView::Bool(vals) => {
            let mut false_rows = Vec::new();
            let mut true_rows = Vec::new();
            for (i, &v) in vals.iter().enumerate() {
                if v {
                    true_rows.push(i);
                } else {
                    false_rows.push(i);
                }
            }
            if !false_rows.is_empty() {
                slices.push((Some(format!("{col_name} == false")), false_rows));
            }
            if !true_rows.is_empty() {
                slices.push((Some(format!("{col_name} == true")), true_rows));
            }
        }
        ColumnView::F64(vals) => {
            // Canonical total order on finite non-NaN floats (normalizing -0.0 to 0.0).
            let mut groups: BTreeMap<u64, (f64, Vec<usize>)> = BTreeMap::new();
            for (i, &v) in vals.iter().enumerate() {
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: col_name.to_owned(),
                        index: i,
                    });
                }
                if v.is_nan() {
                    if missing == MissingPolicy::Raise {
                        return Err(SoError::NonFiniteInput {
                            name: col_name.to_owned(),
                            index: i,
                        });
                    }
                    continue;
                }
                let norm = if v == 0.0 { 0.0_f64 } else { v };
                let bits = norm.to_bits();
                let sort_key = if (bits & (1u64 << 63)) != 0 {
                    !bits
                } else {
                    bits ^ (1u64 << 63)
                };
                groups
                    .entry(sort_key)
                    .or_insert_with(|| (norm, Vec::new()))
                    .1
                    .push(i);
            }
            for (_, (val, rows)) in groups {
                let label = if val.fract() == 0.0 && val.abs() < 1e15 {
                    format!("{col_name} == {}", val as i64)
                } else {
                    format!("{col_name} == {val}")
                };
                slices.push((Some(label), rows));
            }
        }
        ColumnView::Categorical { codes, levels } => {
            let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for (i, &code) in codes.iter().enumerate() {
                if code < 0 {
                    if missing == MissingPolicy::Raise {
                        return Err(SoError::NonFiniteInput {
                            name: col_name.to_owned(),
                            index: i,
                        });
                    }
                    continue;
                }
                let idx = code as usize;
                let Some(lv) = levels.get(idx) else {
                    return Err(SoError::InvalidInput(format!(
                        "{caller}: categorical split column `{col_name}` has out-of-range code {code}"
                    )));
                };
                groups.entry(lv.clone()).or_default().push(i);
            }
            for (lv, rows) in groups {
                slices.push((Some(format!("{col_name} == {lv}")), rows));
            }
        }
    }

    let min_slices = if include_full { 2 } else { 1 };
    if slices.len() < min_slices {
        return Err(SoError::InsufficientObservations {
            context: format!("{caller} split column `{col_name}` non-missing levels"),
            required: 1,
            actual: 0,
        });
    }
    Ok(slices)
}

/// Build an owned [`Table`] containing only the rows in `row_indices`.
fn subset_table_rows(table: &TableView<'_>, row_indices: &[usize]) -> SoResult<Table> {
    let mut cols: Vec<(String, OwnedColumn)> = Vec::with_capacity(table.ncols());
    for name in table.column_names() {
        let col = table.column(name)?;
        let owned = match col {
            ColumnView::F64(s) => OwnedColumn::F64(row_indices.iter().map(|&i| s[i]).collect()),
            ColumnView::I64(s) => OwnedColumn::I64(row_indices.iter().map(|&i| s[i]).collect()),
            ColumnView::Bool(s) => OwnedColumn::Bool(row_indices.iter().map(|&i| s[i]).collect()),
            ColumnView::Categorical { codes, levels } => OwnedColumn::Categorical {
                codes: row_indices.iter().map(|&i| codes[i]).collect(),
                levels: levels.to_vec(),
            },
        };
        cols.push((name.to_owned(), owned));
    }
    Table::from_columns(cols)
}

/// Fast FNV-1a 64-bit hash over exact IEEE-754 bit patterns for zero-collision column deduplication.
fn hash_f64_bits(slice: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in slice {
        h ^= v.to_bits();
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Bit-exact deduplicated column pool for a single `(split, fe_branch, exact_kept_rows)` bucket.
struct UniqueColumnPool {
    columns: Vec<Vec<f64>>,
    buckets: HashMap<(usize, u64), Vec<usize>>,
}

impl UniqueColumnPool {
    fn new() -> Self {
        Self {
            columns: Vec::new(),
            buckets: HashMap::new(),
        }
    }

    fn intern(&mut self, col: Vec<f64>) -> usize {
        let key = (col.len(), hash_f64_bits(&col));
        let entry = self.buckets.entry(key).or_default();
        for &idx in entry.iter() {
            let existing = &self.columns[idx];
            if existing.len() == col.len()
                && existing
                    .iter()
                    .zip(col.iter())
                    .all(|(&a, &b)| a.to_bits() == b.to_bits())
            {
                return idx;
            }
        }
        let idx = self.columns.len();
        self.columns.push(col);
        entry.push(idx);
        idx
    }
}

struct MaterializedFeOlsJob {
    out_slot: usize,
    dm: DesignMatrix,
    y_vec: Vec<f64>,
    cfg: FeOlsConfig,
    has_interior: bool,
}

/// Estimate multiple HDFE linear panel models from a `fixest`-style multi-estimation formula
/// (e.g. `"y1 + y2 ~ x1 + sw0(x2, x3) | csw0(f1, f2)"`) with optional sample splitting
/// ([`MultiSplitMode`]).
///
/// Expands in canonical `(split) × (fe_branch) × (lhs) × (rhs_branch)` Cartesian order.
/// Within each `(split, fe_branch, exact_kept_rows_mask)` bucket, prepares `HdfeResult` once
/// and batch-demeans the deduplicated union of outcome and regressor columns in a single
/// `HdfeResult::demean_slices` call, guaranteeing bit-identity with standalone
/// [`FeOlsModel::fit_formula`] even under [`MissingPolicy::Omit`] with ragged `NaN`s.
///
/// # Errors
///
/// Returns [`SoError`] on invalid formula/config/split column, unsupported clauses, missing
/// value policy violations, or estimation failures.
pub fn feols_multi(
    formula: &str,
    table: &TableView<'_>,
    config: &FeOlsConfig,
    split: &MultiSplitMode,
) -> SoResult<FixestMulti<FeOlsFit>> {
    config.missing.validate_for_estimation("feols_multi")?;
    validate_positive("FeOlsConfig::hdfe_tol", config.hdfe_tol)?;
    if config.hdfe_max_iter == 0 {
        return Err(SoError::InvalidInput(
            "FeOlsConfig::hdfe_max_iter must be at least 1".to_owned(),
        ));
    }
    validate_alpha(config.alpha)?;
    let orig_nrows = table.nrows();
    validate_weights_non_nan_invariants(&config.weights, orig_nrows, "feols_multi weights")?;
    let all_rows: Vec<usize> = (0..orig_nrows).collect();
    let _ = config.vcov.subset(&all_rows, orig_nrows)?;

    let multi = Formula::parse_multi(formula)?;
    if multi.is_empty() {
        return Err(SoError::FormulaError(
            "feols_multi: multi-formula expanded to zero specifications".to_owned(),
        ));
    }
    let splits = expand_split_slices(table, split, config.missing, "feols_multi")?;

    let n_splits = splits.len();
    let n_specs = multi.len();
    let total_models = n_splits * n_specs;

    let mut fits_slots: Vec<Option<FeOlsFit>> = (0..total_models).map(|_| None).collect();
    let mut model_names = Vec::with_capacity(total_models);
    let mut formulas = Vec::with_capacity(total_models);
    let mut lhs_labels = Vec::with_capacity(total_models);
    let mut rhs_step_labels = Vec::with_capacity(total_models);
    let mut fe_step_labels = Vec::with_capacity(total_models);
    let mut split_labels = Vec::with_capacity(total_models);

    let n_lhs = multi.lhs_labels.len();
    let n_rhs = multi.rhs_step_labels.len();
    let n_fe = multi.fe_step_labels.len();

    for (split_idx, (split_label, split_rows)) in splits.iter().enumerate() {
        let is_full_table =
            split_rows.len() == orig_nrows && split_rows.iter().enumerate().all(|(i, &r)| i == r);
        let owned_sub_table: Option<Table> = if is_full_table {
            None
        } else {
            Some(subset_table_rows(table, split_rows)?)
        };
        let split_view: TableView<'_> = match owned_sub_table {
            Some(ref t) => t.as_view(),
            None => table.clone(),
        };
        let split_nrows = split_view.nrows();
        let split_weights = if is_full_table {
            config.weights.clone()
        } else {
            slice_weights_preserving_nan(
                &config.weights,
                split_rows,
                orig_nrows,
                "feols_multi weights",
            )?
        };
        let split_vcov = if is_full_table {
            config.vcov.clone()
        } else {
            config.vcov.subset(split_rows, orig_nrows)?
        };

        let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
        if let Some(w_raw) = split_weights.as_slice() {
            aux_numeric.push(("weights", w_raw));
        }

        // Group specs within this split by `(fe_branch_idx, exact_kept_rows)` so every bucket
        // shares one exact HDFE graph and one deduplicated union demean pass.
        let mut buckets: BTreeMap<(usize, Vec<usize>), Vec<MaterializedFeOlsJob>> = BTreeMap::new();

        for (spec_idx, spec) in multi.specs.iter().enumerate() {
            let out_slot = split_idx * n_specs + spec_idx;
            model_names.push(format_model_header(
                out_slot,
                spec,
                split_label.as_deref(),
                n_splits,
                n_lhs,
                n_rhs,
                n_fe,
            ));
            formulas.push(spec.formula.raw.clone());
            lhs_labels.push(spec.lhs_label.clone());
            rhs_step_labels.push(spec.rhs_step_label.clone());
            fe_step_labels.push(spec.fe_step_label.clone());
            split_labels.push(split_label.clone());

            validate_fe_ols_formula_clauses(&spec.formula, "feols_multi")?;
            spec.formula
                .validate_lossless_numeric_i64("feols_multi", &split_view)?;
            let dm = spec.formula.materialize_with_aux(
                &split_view,
                config.missing,
                &aux_numeric,
                &[],
            )?;
            let Some(ref y_col) = dm.y else {
                return Err(SoError::FormulaError(
                    "feols_multi requires a two-sided formula with a response LHS".to_owned(),
                ));
            };
            let y_vec = col_to_vec(y_col.as_ref());
            let orig_kept: Vec<usize> = dm.kept_rows.iter().map(|&r| split_rows[r]).collect();
            let has_interior = MissingPolicy::has_interior_omission(&orig_kept);
            let weights_kept = split_weights.select_rows(&dm.kept_rows)?;
            let mut cfg = config.clone();
            cfg.col_names = Some(dm.col_names.clone());
            cfg.weights = weights_kept;
            cfg.missing = MissingPolicy::Raise;
            cfg.vcov = split_vcov.subset(&dm.kept_rows, split_nrows)?;

            let key = (spec.fe_branch_idx, dm.kept_rows.clone());
            buckets.entry(key).or_default().push(MaterializedFeOlsJob {
                out_slot,
                dm,
                y_vec,
                cfg,
                has_interior,
            });
        }

        for (_bucket_key, jobs) in buckets {
            if jobs.is_empty() {
                continue;
            }
            let has_fe = !jobs[0].dm.fe_groups.is_empty();
            if !has_fe {
                for job in jobs {
                    let prepared = Arc::new(FeOlsModel::prepare_inner_with_slopes(
                        job.dm.x.as_ref(),
                        &[],
                        &[],
                        &job.cfg,
                        job.has_interior,
                    )?);
                    let mut fit = prepared.fit_outcome(&job.y_vec, None)?;
                    fit.encoding = Some(job.dm.encoding);
                    fit.attach_prepared(prepared);
                    if let Some(ref sunab_meta) = job.dm.sunab {
                        apply_sunab_to_feols_fit(
                            &mut fit,
                            sunab_meta,
                            &job.cfg.weights,
                            job.cfg.alpha,
                        )?;
                    }
                    if job.dm.kept_rows.len() != split_nrows {
                        let mut full_mask = vec![false; split_nrows];
                        for (&orig_i, &is_act) in
                            job.dm.kept_rows.iter().zip(fit.active_mask.iter())
                        {
                            full_mask[orig_i] = is_act;
                        }
                        fit.n_obs_input = split_nrows;
                        fit.active_mask = full_mask;
                    }
                    fits_slots[job.out_slot] = Some(fit);
                }
                continue;
            }

            // Prepare HdfeResult ONCE for this `(split, fe_branch, exact_kept_rows)` bucket.
            let first = &jobs[0];
            let fe_refs: Vec<&[usize]> = first
                .dm
                .fe_groups
                .iter()
                .map(|(_, v)| v.as_slice())
                .collect();
            let mut hdfe_spec = HdfeSpec::new(&fe_refs)?
                .with_tol(first.cfg.hdfe_tol)?
                .with_max_iter(first.cfg.hdfe_max_iter)?
                .with_drop_singletons(first.cfg.drop_singletons);
            if !first.dm.fe_slopes.is_empty() {
                hdfe_spec = hdfe_spec.with_slopes(first.dm.fe_slopes.clone())?;
            }
            if !first.cfg.weights.is_uniform() {
                hdfe_spec = hdfe_spec.with_typed_weights(&first.cfg.weights)?;
            }
            let hdfe = hdfe_spec.prepare()?;

            // Intern the deduplicated union of all `y` and `X[:, j]` columns in this bucket.
            let mut pool = UniqueColumnPool::new();
            let mut job_col_ids: Vec<(usize, Vec<usize>)> = Vec::with_capacity(jobs.len());
            for job in &jobs {
                let y_id = pool.intern(job.y_vec.clone());
                let p = job.dm.x.ncols();
                let n_rows = job.dm.x.nrows();
                let mut x_ids = Vec::with_capacity(p);
                for j in 0..p {
                    let col: Vec<f64> = (0..n_rows).map(|i| job.dm.x[(i, j)]).collect();
                    x_ids.push(pool.intern(col));
                }
                job_col_ids.push((y_id, x_ids));
            }

            // Single batch demean across all unique columns in the bucket (`1T == 4T` deterministic).
            let unique_refs: Vec<&[f64]> = pool.columns.iter().map(Vec::as_slice).collect();
            let (demeaned_unique, iters_unique, _) = hdfe.demean_slices(&unique_refs)?;
            let n_act = hdfe.n_active;

            for (job, (y_id, x_ids)) in jobs.into_iter().zip(job_col_ids) {
                let x_cols_demeaned: Vec<Vec<f64>> = x_ids
                    .iter()
                    .map(|&cid| demeaned_unique[cid].clone())
                    .collect();
                let x_iters: Vec<usize> = x_ids.iter().map(|&cid| iters_unique[cid]).collect();
                let x_tilde: Mat<f64> = mat_from_col_vecs(&x_cols_demeaned, n_act);

                let prepared = Arc::new(FeOlsModel::prepare_from_pre_demeaned_hdfe(
                    job.dm.x.as_ref(),
                    hdfe.clone(),
                    x_tilde,
                    x_iters,
                    &job.cfg,
                    job.has_interior,
                )?);
                let mut fit =
                    prepared.fit_outcome_from_demeaned_y(&job.y_vec, &demeaned_unique[y_id])?;
                fit.encoding = Some(job.dm.encoding);
                fit.attach_prepared(prepared);
                if let Some(ref sunab_meta) = job.dm.sunab {
                    apply_sunab_to_feols_fit(
                        &mut fit,
                        sunab_meta,
                        &job.cfg.weights,
                        job.cfg.alpha,
                    )?;
                }
                if job.dm.kept_rows.len() != split_nrows {
                    let mut full_mask = vec![false; split_nrows];
                    for (&orig_i, &is_act) in job.dm.kept_rows.iter().zip(fit.active_mask.iter()) {
                        full_mask[orig_i] = is_act;
                    }
                    fit.n_obs_input = split_nrows;
                    fit.active_mask = full_mask;
                }
                fits_slots[job.out_slot] = Some(fit);
            }
        }
    }

    let mut fits = Vec::with_capacity(total_models);
    for slot in fits_slots {
        let fit = slot.ok_or_else(|| {
            SoError::NumericalInstability("feols_multi: internal missing fit slot".to_owned())
        })?;
        fits.push(fit);
    }

    Ok(FixestMulti {
        raw_formula: formula.to_owned(),
        split_mode: split.clone(),
        fits,
        model_names,
        formulas,
        lhs_labels,
        rhs_step_labels,
        fe_step_labels,
        split_labels,
    })
}

fn subset_feglm_config_for_split(
    config: &FeGlmConfig,
    split_rows: &[usize],
    orig_nrows: usize,
    is_full_table: bool,
) -> SoResult<FeGlmConfig> {
    if is_full_table {
        return Ok(config.clone());
    }
    let mut cfg = config.clone();
    cfg.weights = slice_weights_preserving_nan(
        &config.weights,
        split_rows,
        orig_nrows,
        "feglm_multi weights",
    )?;
    cfg.vcov = config.vcov.subset(split_rows, orig_nrows)?;
    cfg.offset = config
        .offset
        .as_ref()
        .map(|off| split_rows.iter().map(|&i| off[i]).collect());
    Ok(cfg)
}

fn run_feglm_multi_impl<F: TabularFit>(
    caller: &str,
    formula: &str,
    table: &TableView<'_>,
    config: &FeGlmConfig,
    split: &MultiSplitMode,
    mut fit_one: impl FnMut(&Formula, &TableView<'_>, &FeGlmConfig, bool) -> SoResult<F>,
) -> SoResult<FixestMulti<F>> {
    config.missing.validate_for_estimation(caller)?;
    let orig_nrows = table.nrows();
    validate_weights_non_nan_invariants(&config.weights, orig_nrows, &format!("{caller} weights"))?;
    if let Some(ref off) = config.offset
        && off.len() != orig_nrows
    {
        return Err(SoError::DimensionMismatch {
            context: format!("{caller} offset"),
            expected: orig_nrows,
            actual: off.len(),
        });
    }
    let all_rows: Vec<usize> = (0..orig_nrows).collect();
    let _ = config.vcov.subset(&all_rows, orig_nrows)?;

    let multi = Formula::parse_multi(formula)?;
    if multi.is_empty() {
        return Err(SoError::FormulaError(format!(
            "{caller}: multi-formula expanded to zero specifications"
        )));
    }
    let splits = expand_split_slices(table, split, config.missing, caller)?;

    let n_splits = splits.len();
    let n_specs = multi.len();
    let total_models = n_splits * n_specs;

    let mut fits = Vec::with_capacity(total_models);
    let mut model_names = Vec::with_capacity(total_models);
    let mut formulas = Vec::with_capacity(total_models);
    let mut lhs_labels = Vec::with_capacity(total_models);
    let mut rhs_step_labels = Vec::with_capacity(total_models);
    let mut fe_step_labels = Vec::with_capacity(total_models);
    let mut split_labels = Vec::with_capacity(total_models);

    let n_lhs = multi.lhs_labels.len();
    let n_rhs = multi.rhs_step_labels.len();
    let n_fe = multi.fe_step_labels.len();

    for (split_idx, (split_label, split_rows)) in splits.iter().enumerate() {
        let is_full_table =
            split_rows.len() == orig_nrows && split_rows.iter().enumerate().all(|(i, &r)| i == r);
        let owned_sub_table: Option<Table> = if is_full_table {
            None
        } else {
            Some(subset_table_rows(table, split_rows)?)
        };
        let split_view: TableView<'_> = match owned_sub_table {
            Some(ref t) => t.as_view(),
            None => table.clone(),
        };
        let split_cfg =
            subset_feglm_config_for_split(config, split_rows, orig_nrows, is_full_table)?;
        let split_has_interior = MissingPolicy::has_interior_omission(split_rows);

        for (spec_idx, spec) in multi.specs.iter().enumerate() {
            let out_slot = split_idx * n_specs + spec_idx;
            let fit = fit_one(&spec.formula, &split_view, &split_cfg, split_has_interior)?;
            fits.push(fit);
            model_names.push(format_model_header(
                out_slot,
                spec,
                split_label.as_deref(),
                n_splits,
                n_lhs,
                n_rhs,
                n_fe,
            ));
            formulas.push(spec.formula.raw.clone());
            lhs_labels.push(spec.lhs_label.clone());
            rhs_step_labels.push(spec.rhs_step_label.clone());
            fe_step_labels.push(spec.fe_step_label.clone());
            split_labels.push(split_label.clone());
        }
    }

    Ok(FixestMulti {
        raw_formula: formula.to_owned(),
        split_mode: split.clone(),
        fits,
        model_names,
        formulas,
        lhs_labels,
        rhs_step_labels,
        fe_step_labels,
        split_labels,
    })
}

/// Estimate multiple HDFE GLM models from a `fixest`-style multi-estimation formula with
/// optional sample splitting ([`MultiSplitMode`]).
///
/// # Errors
///
/// Propagates any formula, split, validation, or HDFE-GLM estimation error.
pub fn feglm_multi(
    formula: &str,
    table: &TableView<'_>,
    config: &FeGlmConfig,
    split: &MultiSplitMode,
) -> SoResult<FixestMulti<FeGlmFit>> {
    run_feglm_multi_impl(
        "feglm_multi",
        formula,
        table,
        config,
        split,
        |parsed, view, cfg, split_has_interior| {
            fit_feglm_parsed_formula("feglm_multi", parsed, view, cfg, split_has_interior)
        },
    )
}

/// Estimate multiple HDFE Poisson / PPML models from a `fixest`-style multi-estimation formula
/// with optional sample splitting ([`MultiSplitMode`]).
///
/// # Errors
///
/// Propagates any formula, split, validation, or HDFE-Poisson estimation error.
pub fn fepois_multi(
    formula: &str,
    table: &TableView<'_>,
    config: &FeGlmConfig,
    split: &MultiSplitMode,
) -> SoResult<FixestMulti<FeGlmFit>> {
    let mut cfg = config.clone();
    cfg.family = GlmFamily::Poisson;
    cfg.link = Some(GlmLink::Log);
    run_feglm_multi_impl(
        "fepois_multi",
        formula,
        table,
        &cfg,
        split,
        |parsed, view, c, split_has_interior| {
            fit_feglm_parsed_formula("fepois_multi", parsed, view, c, split_has_interior)
        },
    )
}

/// Estimate multiple HDFE Negative Binomial (NB2) models from a `fixest`-style multi-estimation
/// formula with optional sample splitting ([`MultiSplitMode`]).
///
/// # Errors
///
/// Propagates any formula, split, validation, or HDFE-NB2 estimation error.
pub fn fenegbin_multi(
    formula: &str,
    table: &TableView<'_>,
    config: &FeGlmConfig,
    split: &MultiSplitMode,
) -> SoResult<FixestMulti<FeNegBinFit>> {
    run_feglm_multi_impl(
        "fenegbin_multi",
        formula,
        table,
        config,
        split,
        |parsed, view, cfg, split_has_interior| {
            fit_fenegbin_parsed_formula("fenegbin_multi", parsed, view, cfg, split_has_interior)
        },
    )
}
