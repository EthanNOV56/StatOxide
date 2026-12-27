//! Multi-stage first-stage providers ([`OlsStage`], [`LogitStage`]) and
//! generated-regressor OLS consumer ([`DesignColumn`], [`OlsModel::estimate_columns`]).
//!
//! `OlsStage` reuses the single-fit factorization branches (`InterceptOnly`, `BinaryTreatment`,
//! condition-guarded equilibrated `Cholesky`, and `ColPivQrSolver` fallback) from
//! [`crate::linear`]; `LogitStage` fits unpenalized canonical Bernoulli logistic regression via
//! column-equilibrated damped QR-Newton with dual score/step convergence, Fisher singular-value
//! separation detection, and weighted QR pullbacks. Both share direction-wise leave-one-cluster-out
//! CR0 estimability checking with zero refitting on downstream predictions, pullbacks, inference,
//! or explanations.

#[cfg(test)]
use std::cell::Cell;
use std::fmt;
use std::sync::{Arc, OnceLock};

use so_autodiff::HyperDual;
use so_core::{
    ColumnView, MissingPolicy, SoError, SoResult, TableView, VcovKind, WeightKind,
    validate_finite_slice,
};
use so_formula::{Factor, Formula, FormulaEncoding};
use so_infer::{
    ComposablePostStage, Estimate, GeneratedColumn, HypothesisTarget, Inference, InferenceRequest,
    InferenceVcov, PredictScale, Rows, SingleIndexPredictor, StageIdentity, UpstreamPullback,
    finish_inference_from_se,
};
use so_linalg::{
    ColPivQrSolver, L2NormAccumulator, Mat, MatRef, SvdSolver, SymEigSolver,
    accurate_mean_and_residuals, col_ref_from_slice, col_to_vec, compensated_dot,
    compensated_gemv_into, compensated_gemv_t_into, dd_add_with_err, inf_norm, l2_norm,
    mat_max_abs, mat_vec_mul, mat_vec_mul_into, neumaier_sum, symmetrize, validate_finite_mat,
};
use so_special::{NeumaierSum, expit, softplus};

use crate::discrete::LogitModel;
#[cfg(test)]
use crate::linear::bump_solver_count;
use crate::linear::{
    Cr0Estimability, OlsModel, detect_binary_treatment_design, exact_unit_intercept_column,
    ols_work_residuals, prescreen_cr0_clusters, select_exact_response_shift, solve_ols_local_parts,
    target_null_distance_dir, try_equilibrated_cholesky_ls, validate_raw_numeric_ols_formula,
};
use crate::utils::validate_xy;

#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct LogitSolverCounts {
    pub(crate) stage_fits: usize,
    pub(crate) newton_iters: usize,
    pub(crate) pullbacks: usize,
}

#[cfg(test)]
thread_local! {
    static LOGIT_SOLVER_COUNTS: Cell<LogitSolverCounts> = Cell::new(LogitSolverCounts::default());
}

#[cfg(test)]
pub(crate) fn reset_logit_solver_counts() {
    LOGIT_SOLVER_COUNTS.with(|c| c.set(LogitSolverCounts::default()));
}

#[cfg(test)]
pub(crate) fn logit_solver_counts() -> LogitSolverCounts {
    LOGIT_SOLVER_COUNTS.with(Cell::get)
}

#[cfg(test)]
fn bump_logit_solver_count(f: impl FnOnce(&mut LogitSolverCounts)) {
    LOGIT_SOLVER_COUNTS.with(|c| {
        let mut counts = c.get();
        f(&mut counts);
        c.set(counts);
    });
}

/// One design column for a multi-stage OLS regression: either fixed observed numeric data
/// or a [`GeneratedColumn`] carrying its values and upstream first-order pullback.
#[derive(Clone, Copy)]
pub enum DesignColumn<'a> {
    /// Fixed observed numeric predictor column (no upstream parameter uncertainty).
    Fixed(&'a [f64]),
    /// Generated predictor column produced by an upstream stage with first-order pullback.
    Generated(&'a GeneratedColumn),
}

impl fmt::Debug for DesignColumn<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fixed(slice) => f
                .debug_struct("DesignColumn::Fixed")
                .field("len", &slice.len())
                .finish(),
            Self::Generated(col) => f
                .debug_struct("DesignColumn::Generated")
                .field("label", &col.label())
                .field("len", &col.len())
                .finish(),
        }
    }
}

/// Largest integer magnitude exactly representable without rounding in IEEE-754 `f64` ($2^{53}$).
const MAX_EXACT_F64_INT: u64 = 1_u64 << 53;

fn checked_i64_to_f64(caller: &str, col_name: &str, row: usize, v: i64) -> SoResult<f64> {
    if v.unsigned_abs() > MAX_EXACT_F64_INT {
        return Err(SoError::InvalidInput(format!(
            "{caller}: column `{col_name}` integer value {v} at row {row} exceeds lossless f64 integer range ±2^53"
        )));
    }
    Ok(v as f64)
}

fn validate_table_col_lossless_i64(
    caller: &str,
    table: &TableView<'_>,
    col_name: &str,
) -> SoResult<()> {
    if let Ok(ColumnView::I64(slice)) = table.column(col_name) {
        for (i, &v) in slice.iter().enumerate() {
            checked_i64_to_f64(caller, col_name, i, v)?;
        }
    }
    Ok(())
}

/// Column specification retained when a Stage-1 model is fitted via a formula constructor.
enum StageColumnSpec {
    Intercept,
    Column(String),
}

/// Extract ordered deduplicated raw predictor column names from an optional formula spec.
fn extract_predictor_columns(specs: Option<&[StageColumnSpec]>) -> Option<Vec<&str>> {
    let specs = specs?;
    let mut cols = Vec::new();
    for spec in specs {
        if let StageColumnSpec::Column(name) = spec
            && !cols.contains(&name.as_str())
        {
            cols.push(name.as_str());
        }
    }
    Some(cols)
}

/// Resolve a formula term name (including `"(Intercept)"`) to its unique column index on a
/// formula-fitted stage.
fn resolve_stage_term_index(
    caller: &str,
    specs: Option<&[StageColumnSpec]>,
    term: &str,
) -> SoResult<usize> {
    let Some(specs) = specs else {
        return Err(SoError::InvalidInput(format!(
            "{caller} requires a stage fitted via `fit_stage_formula`"
        )));
    };
    let mut matched_idx = None;
    for (idx, spec) in specs.iter().enumerate() {
        let col_name = match spec {
            StageColumnSpec::Intercept => "(Intercept)",
            StageColumnSpec::Column(name) => name.as_str(),
        };
        if col_name == term {
            if matched_idx.is_some() {
                return Err(SoError::InvalidInput(format!(
                    "{caller}: term `{term}` matched multiple design columns"
                )));
            }
            matched_idx = Some(idx);
        }
    }
    matched_idx.ok_or_else(|| {
        let names: Vec<&str> = specs
            .iter()
            .map(|spec| match spec {
                StageColumnSpec::Intercept => "(Intercept)",
                StageColumnSpec::Column(name) => name.as_str(),
            })
            .collect();
        SoError::InvalidInput(format!(
            "{caller}: term `{term}` not found in design columns {names:?}"
        ))
    })
}

/// Compute `(scale * resid) / denom` without introducing the 1-ULP `(1.0 / denom) * resid`
/// reciprocal-multiply discrepancy on unit scales (`scale == ±1.0`), ensuring 0-ULP bit-exact
/// contribution parity with `OlsModel::estimate` across non-dyadic sample sizes.
#[inline]
fn scaled_div_contrib(
    scale: f64,
    resid: f64,
    denom: f64,
    caller: &str,
    idx: usize,
) -> SoResult<f64> {
    if scale == 0.0 || resid == 0.0 {
        return Ok(0.0);
    }
    let ci = if scale == 1.0 {
        resid / denom
    } else if scale == -1.0 {
        -resid / denom
    } else {
        let prod = scale * resid;
        if prod.is_finite() && prod != 0.0 {
            prod / denom
        } else {
            (scale / denom) * resid
        }
    };
    if !ci.is_finite() || ci == 0.0 {
        return Err(SoError::NumericalInstability(format!(
            "{caller}: nonzero contribution not representable at local index {idx}"
        )));
    }
    Ok(ci)
}

#[inline]
fn checked_contrib_product(z: f64, resid: f64, caller: &str, idx: usize) -> SoResult<f64> {
    if !z.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{caller}: non-finite contrast projection at local index {idx}"
        )));
    }
    let ci = z * resid;
    if !ci.is_finite() || (z != 0.0 && resid != 0.0 && ci == 0.0) {
        return Err(SoError::NumericalInstability(format!(
            "{caller}: nonzero contribution not representable at local index {idx}"
        )));
    }
    Ok(ci)
}

fn validate_contrast_slice(caller: &str, contrast: &[f64], p: usize) -> SoResult<()> {
    if contrast.len() != p {
        return Err(SoError::DimensionMismatch {
            context: format!("{caller} contrast"),
            expected: p,
            actual: contrast.len(),
        });
    }
    for (index, &v) in contrast.iter().enumerate() {
        if !v.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "contrast".to_owned(),
                index,
            });
        }
    }
    Ok(())
}

fn validate_contrast_matrix(caller: &str, contrasts: MatRef<'_, f64>, p: usize) -> SoResult<()> {
    if contrasts.nrows() != p {
        return Err(SoError::DimensionMismatch {
            context: format!("{caller} contrasts rows"),
            expected: p,
            actual: contrasts.nrows(),
        });
    }
    for k in 0..contrasts.ncols() {
        for j in 0..p {
            if !contrasts[(j, k)].is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "contrasts".to_owned(),
                    index: k * p + j,
                });
            }
        }
    }
    Ok(())
}

fn attach_stage_cr0_restriction(
    mut est: Estimate,
    cr0_state: Option<&StageCr0State>,
    direction: &[f64],
) -> SoResult<Estimate> {
    if let Some(cr0) = cr0_state {
        match cr0.check_contrast(direction)? {
            Cr0Estimability::Estimable => {}
            Cr0Estimability::StructuralDependence(reason) => {
                est = est.with_cr0_restriction(reason, 1)?;
            }
            Cr0Estimability::NumericalUncertainty(reason) => {
                est = est.with_cr0_numerical_uncertainty(reason)?;
            }
        }
    }
    Ok(est)
}

/// Validate CR0 cluster availability and >= 2 active clusters on `fit_rows` with zero heap
/// allocation, returning `root_n_clusters`.
fn validate_batch_cr0_design(fit_rows: &Rows, stage_label: &str) -> SoResult<usize> {
    let Some(n_clusters) = fit_rows.root_n_clusters() else {
        return Err(SoError::InvalidInput(
            "CR0 variance requires cluster labels on the root Sample".to_owned(),
        ));
    };
    let Some(codes) = fit_rows.cluster_codes() else {
        return Err(SoError::InvalidInput(
            "CR0 variance requires cluster labels on the root Sample".to_owned(),
        ));
    };
    let mut first: Option<usize> = None;
    let mut has_second = false;
    for code in codes {
        match first {
            None => first = Some(code),
            Some(c0) if c0 != code => {
                has_second = true;
                break;
            }
            Some(_) => {}
        }
    }
    if !has_second {
        return Err(SoError::InsufficientObservations {
            context: format!(
                "CR0 requires at least 2 active clusters for participating leaf `{stage_label}`"
            ),
            required: 2,
            actual: usize::from(first.is_some()),
        });
    }
    Ok(n_clusters)
}

/// Verify leave-one-cluster-out CR0 estimability across all contrast columns in index order,
/// matching the exact error type of per-contrast `estimate_contrast(&c_k)?.infer(req)`.
fn check_batch_cr0_contrasts(
    cr0_state: Option<&StageCr0State>,
    stage_label: &str,
    directions: MatRef<'_, f64>,
) -> SoResult<()> {
    let Some(cr0) = cr0_state else {
        return Ok(());
    };
    let p = directions.nrows();
    let mut col_buf = vec![0.0_f64; p];
    for k in 0..directions.ncols() {
        for (j, slot) in col_buf.iter_mut().enumerate() {
            *slot = directions[(j, k)];
        }
        match cr0.check_contrast(&col_buf)? {
            Cr0Estimability::Estimable => {}
            Cr0Estimability::StructuralDependence(reason) => {
                return Err(SoError::InsufficientObservations {
                    context: format!(
                        "CR0 rejected for participating leaf `{stage_label}`: {reason}"
                    ),
                    required: 2,
                    actual: 1,
                });
            }
            Cr0Estimability::NumericalUncertainty(reason) => {
                return Err(SoError::NumericalInstability(format!(
                    "CR0 rejected for participating leaf `{stage_label}`: {reason}"
                )));
            }
        }
    }
    Ok(())
}

#[inline]
fn finish_se_norm(acc: L2NormAccumulator) -> SoResult<f64> {
    let se = acc.finish();
    if !se.is_finite() {
        return Err(SoError::NumericalInstability(
            "standard error overflowed to a non-finite value".to_owned(),
        ));
    }
    Ok(se)
}

const CHOL_TILE_ROWS_HC0: usize = 1024;
const CHOL_TILE_ROWS_CR0: usize = 2048;
const HC0_TILE_COLS: usize = 32;
const CR0_TILE_COLS: usize = 8;
const QR_TILE_COLS: usize = 8;

/// Reusable $O(G \cdot K_{\text{tile}})$ one-way CR0 tile accumulator with sparse
/// exact-accumulator fallback via `so_linalg::neumaier_sum` (2176-bit superaccumulator),
/// avoiding any $O(N)$ or $O(m)$ cluster-code or contribution allocations even when individual
/// clusters trigger exact re-summation.
struct Cr0TileAccumulator {
    n_clusters: usize,
    buckets: Vec<so_linalg::NeumaierSum>,
    flagged_slots: Vec<usize>,
}

impl Cr0TileAccumulator {
    fn new(n_clusters: usize, max_k_tile: usize) -> Self {
        Self {
            n_clusters,
            buckets: vec![so_linalg::NeumaierSum::new(); n_clusters * max_k_tile],
            flagged_slots: Vec::new(),
        }
    }

    fn reset(&mut self, k_tile: usize) {
        let slice_len = self.n_clusters * k_tile;
        self.buckets[..slice_len].fill(so_linalg::NeumaierSum::new());
    }

    #[inline]
    fn row_mut(&mut self, g: usize, k_tile: usize) -> &mut [so_linalg::NeumaierSum] {
        &mut self.buckets[g * k_tile..(g + 1) * k_tile]
    }

    fn finalize_tile_with<F>(
        &mut self,
        k_tile: usize,
        k_offset: usize,
        se_out: &mut [f64],
        mut collect_flagged: F,
    ) -> SoResult<()>
    where
        F: FnMut(usize, &[usize], &mut [Vec<f64>]) -> SoResult<()>,
    {
        let n_clusters = self.n_clusters;
        for k in 0..k_tile {
            let mut n_flagged = 0usize;
            for g in 0..n_clusters {
                if self.buckets[g * k_tile + k].finish().is_none() {
                    if n_flagged == 0 {
                        self.flagged_slots.resize(n_clusters, usize::MAX);
                        self.flagged_slots.fill(usize::MAX);
                    }
                    self.flagged_slots[g] = n_flagged;
                    n_flagged += 1;
                }
            }

            let mut hypot = L2NormAccumulator::new();
            if n_flagged == 0 {
                for g in 0..n_clusters {
                    if let Some(val) = self.buckets[g * k_tile + k].finish() {
                        hypot.add(val);
                    }
                }
            } else {
                let mut flagged_vals: Vec<Vec<f64>> = vec![Vec::new(); n_flagged];
                collect_flagged(k, &self.flagged_slots, &mut flagged_vals)?;
                for g in 0..n_clusters {
                    let slot = self.flagged_slots[g];
                    let val = if slot == usize::MAX {
                        self.buckets[g * k_tile + k].finish().unwrap_or(0.0)
                    } else {
                        neumaier_sum(&flagged_vals[slot])?
                    };
                    hypot.add(val);
                }
            }
            se_out[k_offset + k] = finish_se_norm(hypot)?;
        }
        Ok(())
    }

    fn finalize_tile<F>(
        &mut self,
        k_tile: usize,
        k_offset: usize,
        fit_rows: &Rows,
        se_out: &mut [f64],
        mut eval_row_contrib: F,
    ) -> SoResult<()>
    where
        F: FnMut(usize, usize) -> SoResult<f64>,
    {
        self.finalize_tile_with(
            k_tile,
            k_offset,
            se_out,
            |k, flagged_slots, flagged_vals| {
                let code_iter = fit_rows.cluster_codes().ok_or_else(|| {
                    SoError::InvalidInput(
                        "CR0 variance requires cluster labels on the root Sample".to_owned(),
                    )
                })?;
                for (i, g) in code_iter.enumerate() {
                    let slot = flagged_slots[g];
                    if slot != usize::MAX {
                        flagged_vals[slot].push(eval_row_contrib(i, k)?);
                    }
                }
                Ok(())
            },
        )
    }
}

/// Shared multi-RHS QR streaming HC0/CR0 standard-error reduction used by both
/// `OlsStageFactor::Qr` and `LogitStageInner`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchTileVcov {
    Hc0,
    Cr0,
}

fn qr_batch_se(
    qr: &ColPivQrSolver,
    directions: MatRef<'_, f64>,
    residuals: &[f64],
    fit_rows: &Rows,
    vcov: BatchTileVcov,
    n_clusters: usize,
    caller: &str,
) -> SoResult<Vec<f64>> {
    let m = residuals.len();
    let k_total = directions.ncols();
    let max_tile = k_total.min(QR_TILE_COLS);
    let mut z_buf = Mat::<f64>::zeros(m, max_tile);
    let mut cr0_acc =
        (vcov == BatchTileVcov::Cr0).then(|| Cr0TileAccumulator::new(n_clusters, max_tile));
    let mut se_out = vec![0.0_f64; k_total];

    let mut k0 = 0;
    while k0 < k_total {
        let k_tile = (k_total - k0).min(QR_TILE_COLS);
        let tile_dirs = directions
            .subcols(k0, k_tile)
            .map_err(so_linalg::map_error)?;
        qr.solve_x_xtx_inv_contrasts(
            tile_dirs,
            z_buf
                .as_mut()
                .subcols_mut(0, k_tile)
                .map_err(so_linalg::map_error)?,
        )?;
        match vcov {
            BatchTileVcov::Hc0 => {
                for k in 0..k_tile {
                    let mut hypot = L2NormAccumulator::new();
                    for (i, &ri) in residuals.iter().enumerate() {
                        let ci = checked_contrib_product(z_buf[(i, k)], ri, caller, i)?;
                        hypot.add(ci);
                    }
                    se_out[k0 + k] = finish_se_norm(hypot)?;
                }
            }
            BatchTileVcov::Cr0 => {
                let acc = cr0_acc.as_mut().ok_or_else(|| {
                    SoError::InvalidInput(
                        "CR0 variance requires cluster labels on the root Sample".to_owned(),
                    )
                })?;
                acc.reset(k_tile);
                let mut code_iter = fit_rows.cluster_codes().ok_or_else(|| {
                    SoError::InvalidInput(
                        "CR0 variance requires cluster labels on the root Sample".to_owned(),
                    )
                })?;
                for (i, &ri) in residuals.iter().enumerate() {
                    let g = code_iter.next().ok_or_else(|| {
                        SoError::InvalidInput(
                            "CR0 cluster code iterator ended prematurely".to_owned(),
                        )
                    })?;
                    let row_b = acc.row_mut(g, k_tile);
                    for (k, bucket) in row_b.iter_mut().enumerate() {
                        let ci = checked_contrib_product(z_buf[(i, k)], ri, caller, i)?;
                        bucket.add(ci).map_err(so_linalg::map_error)?;
                    }
                }
                acc.finalize_tile(k_tile, k0, fit_rows, &mut se_out, |i, k| {
                    checked_contrib_product(z_buf[(i, k)], residuals[i], caller, i)
                })?;
            }
        }
        k0 += k_tile;
    }

    Ok(se_out)
}

/// Shared predictor extraction for formula-fitted Stage-1 models (`OlsStage` & `LogitStage`).
fn extract_stage_table_design(
    caller: &str,
    specs: &[StageColumnSpec],
    fit_rows: &Rows,
    eval_rows: &Rows,
    table: &TableView<'_>,
) -> SoResult<Mat<f64>> {
    if !fit_rows.same_root(eval_rows) {
        return Err(SoError::InvalidInput(format!(
            "{caller}: eval_rows do not belong to the same root Sample as the fitted stage"
        )));
    }
    let m_eval = eval_rows.len();
    if table.nrows() != m_eval {
        return Err(SoError::DimensionMismatch {
            context: format!("{caller} table rows"),
            expected: m_eval,
            actual: table.nrows(),
        });
    }

    let p = specs.len();
    let mut x_eval = Mat::<f64>::zeros(m_eval, p);
    for (j, spec) in specs.iter().enumerate() {
        match spec {
            StageColumnSpec::Intercept => {
                for i in 0..m_eval {
                    x_eval[(i, j)] = 1.0;
                }
            }
            StageColumnSpec::Column(name) => match table.column(name)? {
                ColumnView::F64(slice) => {
                    for (i, &v) in slice.iter().enumerate() {
                        if !v.is_finite() {
                            return Err(SoError::NonFiniteInput {
                                name: name.clone(),
                                index: i,
                            });
                        }
                        x_eval[(i, j)] = v;
                    }
                }
                ColumnView::I64(slice) => {
                    for (i, &v) in slice.iter().enumerate() {
                        x_eval[(i, j)] = checked_i64_to_f64(caller, name, i, v)?;
                    }
                }
                ColumnView::Bool(slice) => {
                    for (i, &b) in slice.iter().enumerate() {
                        x_eval[(i, j)] = if b { 1.0 } else { 0.0 };
                    }
                }
                ColumnView::Categorical { .. } => {
                    return Err(SoError::UnsupportedOperation(format!(
                        "{caller} does not support categorical predictor `{name}`"
                    )));
                }
            },
        }
    }
    Ok(x_eval)
}

struct MaterializedStageFormula {
    kept_rows: Rows,
    x: Mat<f64>,
    y: Vec<f64>,
    specs: Vec<StageColumnSpec>,
    encoding: FormulaEncoding,
}

fn stage_param_names(specs: Option<&[StageColumnSpec]>, p: usize) -> Vec<String> {
    if let Some(specs) = specs {
        specs
            .iter()
            .map(|spec| match spec {
                StageColumnSpec::Intercept => "(Intercept)".to_owned(),
                StageColumnSpec::Column(name) => name.clone(),
            })
            .collect()
    } else {
        (0..p).map(|j| format!("x{j}")).collect()
    }
}

fn hc0_vcov_from_stage_contribs(cols: &[Vec<f64>]) -> SoResult<Mat<f64>> {
    let p = cols.len();
    let mut vcov = Mat::<f64>::zeros(p, p);
    for j in 0..p {
        for k in j..p {
            let v = compensated_dot(&cols[j], &cols[k])?;
            vcov[(j, k)] = v;
            vcov[(k, j)] = v;
        }
    }
    symmetrize(&mut vcov)?;
    Ok(vcov)
}

/// Shared formula validation and materialization for raw-numeric Stage-1 models.
fn materialize_stage_formula(
    caller: &str,
    rows: &Rows,
    table: &TableView<'_>,
    formula: &str,
) -> SoResult<MaterializedStageFormula> {
    if table.nrows() != rows.len() {
        return Err(SoError::DimensionMismatch {
            context: format!("{caller} table rows"),
            expected: rows.len(),
            actual: table.nrows(),
        });
    }
    let parsed = Formula::parse(formula)?;
    validate_raw_numeric_ols_formula(caller, &parsed, table)?;
    if let Some(Factor::Var(lhs_name)) = &parsed.lhs {
        validate_table_col_lossless_i64(caller, table, lhs_name)?;
    }
    for term in &parsed.terms {
        if let Some(Factor::Var(col_name)) = term.factors.first() {
            validate_table_col_lossless_i64(caller, table, col_name)?;
        }
    }

    let dm = parsed.materialize(table, MissingPolicy::Raise)?;
    let y_col = dm.y.as_ref().ok_or_else(|| {
        SoError::FormulaError(format!(
            "{caller} requires a two-sided formula with a response variable"
        ))
    })?;
    let kept_rows = rows.select_local_indices(&dm.kept_rows)?;
    let specs: Vec<StageColumnSpec> = dm
        .col_names
        .iter()
        .map(|name| {
            if name == "(Intercept)" {
                StageColumnSpec::Intercept
            } else {
                StageColumnSpec::Column(name.clone())
            }
        })
        .collect();
    let y = col_to_vec(y_col.as_ref());
    Ok(MaterializedStageFormula {
        kept_rows,
        x: dm.x,
        y,
        specs,
        encoding: dm.encoding,
    })
}

/// Retained single-fit OLS factorization for $O(|F| p)$ contrast projections without refitting.
enum OlsStageFactor {
    InterceptOnly {
        n: usize,
    },
    BinaryTreatment {
        intercept_col: usize,
        treat_col: usize,
        treat_flags: Box<[bool]>,
        n0: usize,
        n1: usize,
    },
    Cholesky {
        x: Mat<f64>,
        xtx_inv: Mat<f64>,
    },
    Qr {
        qr: Box<ColPivQrSolver>,
    },
}

impl OlsStageFactor {
    /// Compute active-row signed OLS contributions $u_i(c) = (X_F(X_F^\top X_F)^{-1} c)_i r_i$
    /// with 0-ULP parity against `OlsModel::estimate` across all four factorization branches.
    fn contrast_contributions(
        &self,
        c: &[f64],
        residuals: &[f64],
        caller: &str,
    ) -> SoResult<Vec<f64>> {
        let m = residuals.len();
        match self {
            Self::InterceptOnly { n } => {
                let denom = *n as f64;
                let scale = c[0];
                let mut signed = Vec::with_capacity(m);
                for (i, &ri) in residuals.iter().enumerate() {
                    signed.push(scaled_div_contrib(scale, ri, denom, caller, i)?);
                }
                Ok(signed)
            }
            Self::BinaryTreatment {
                intercept_col,
                treat_col,
                treat_flags,
                n0,
                n1,
            } => {
                let a0 = c[*intercept_col] - c[*treat_col];
                let a1 = c[*treat_col];
                if !a0.is_finite() || !a1.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "{caller}: binary-treatment contrast scale overflowed"
                    )));
                }
                let n0_f = *n0 as f64;
                let n1_f = *n1 as f64;
                let mut signed = Vec::with_capacity(m);
                for (i, (&is_t1, &ri)) in treat_flags.iter().zip(residuals.iter()).enumerate() {
                    let ci = if is_t1 {
                        scaled_div_contrib(a1, ri, n1_f, caller, i)?
                    } else {
                        scaled_div_contrib(a0, ri, n0_f, caller, i)?
                    };
                    signed.push(ci);
                }
                Ok(signed)
            }
            Self::Cholesky { x, xtx_inv } => {
                let annotate = |operation: &str, err| match err {
                    SoError::NumericalInstability(detail) => {
                        SoError::NumericalInstability(format!("{caller}: {operation}: {detail}"))
                    }
                    other => other,
                };
                let dir = mat_vec_mul(xtx_inv.as_ref(), c)
                    .map_err(|e| annotate("(X^T X)^-1 c solve", e))?;
                let proj = mat_vec_mul(x.as_ref(), &dir)
                    .map_err(|e| annotate("X (X^T X)^-1 c projection", e))?;
                let mut signed = Vec::with_capacity(m);
                for (i, (&zi, &ri)) in proj.iter().zip(residuals.iter()).enumerate() {
                    signed.push(checked_contrib_product(zi, ri, caller, i)?);
                }
                Ok(signed)
            }
            Self::Qr { qr } => {
                let proj = qr.solve_x_xtx_inv_contrast(c)?;
                let mut signed = Vec::with_capacity(m);
                for (i, (&zi, &ri)) in proj.iter().zip(residuals.iter()).enumerate() {
                    signed.push(checked_contrib_product(zi, ri, caller, i)?);
                }
                Ok(signed)
            }
        }
    }
}

/// Pre-screened candidate-cluster state retained ONLY when cluster labels exist AND at least
/// one active cluster on $F$ exceeds the certified leverage threshold (or the QR fallback
/// design lies inside the CR0 rank-ambiguity band).
struct StageCr0State {
    stage_name: &'static str,
    x_fit: Mat<f64>,
    codes: Box<[usize]>,
    cluster_counts: Box<[usize]>,
    candidates: Box<[usize]>,
    col_max_abs: Box<[f64]>,
    col_rms_scale: Box<[f64]>,
    base_uncertainty: Option<String>,
}

impl StageCr0State {
    /// Pre-screen cluster leverages once at Stage-1 fit time. Returns `Ok(None)` whenever
    /// every active cluster lies below the certified leverage threshold (so every direction is
    /// leave-one-cluster-out estimable with zero per-pullback SVD overhead) or fewer than 2
    /// active clusters exist (which `so-infer` rejects directly on CR0 requests).
    fn build(
        stage_name: &'static str,
        x: MatRef<'_, f64>,
        hat_diag: &[f64],
        root_n_clusters: usize,
        cluster_codes: impl ExactSizeIterator<Item = usize>,
        used_qr_fallback: bool,
    ) -> SoResult<Option<Self>> {
        let codes: Vec<usize> = cluster_codes.collect();
        let Some(prescreen) = prescreen_cr0_clusters(
            stage_name,
            x,
            hat_diag,
            root_n_clusters,
            &codes,
            used_qr_fallback,
        )?
        else {
            return Ok(None);
        };

        Ok(Some(Self {
            stage_name,
            x_fit: x.to_owned_mat(),
            codes: codes.into_boxed_slice(),
            cluster_counts: prescreen.cluster_counts.into_boxed_slice(),
            candidates: prescreen.candidates.into_boxed_slice(),
            col_max_abs: prescreen.col_max_abs.into_boxed_slice(),
            col_rms_scale: prescreen.col_rms_scale.into_boxed_slice(),
            base_uncertainty: prescreen.base_uncertainty,
        }))
    }

    /// Check leave-one-cluster-out CR0 estimability of an arbitrary linear contrast `g^T beta`.
    fn check_contrast(&self, contrast: &[f64]) -> SoResult<Cr0Estimability> {
        const DIST_IN_ROW_MAX: f64 = 1e-10;
        const DIST_OUT_ROW_MIN: f64 = 1e-6;

        let p = self.x_fit.ncols();
        let m = self.x_fit.nrows();
        let nonzero_indices: Vec<usize> = contrast
            .iter()
            .enumerate()
            .filter_map(|(j, &v)| (v != 0.0).then_some(j))
            .collect();
        if nonzero_indices.is_empty() {
            return Ok(Cr0Estimability::Estimable);
        }

        // Pre-normalize `contrast` by its max magnitude so uniform extreme scales (e.g. 1e±200)
        // cannot overflow or underflow during column scaling `g_tilde = D g`.
        let contrast_max = inf_norm(contrast);
        if !contrast_max.is_finite() || contrast_max == 0.0 {
            return Ok(Cr0Estimability::NumericalUncertainty(
                "upstream contrast direction magnitude could not be normalized during CR0 check"
                    .to_owned(),
            ));
        }

        // Transform contrast into column-scaled coordinates `X_tilde = X D` -> `g_tilde = D g`.
        let mut g_scaled = Vec::with_capacity(p);
        for j in 0..p {
            let cj = contrast[j] / contrast_max;
            let v = (cj / self.col_max_abs[j]) * self.col_rms_scale[j];
            if !v.is_finite() || (cj != 0.0 && v == 0.0) {
                return Ok(Cr0Estimability::NumericalUncertainty(
                    "upstream contrast direction overflowed or underflowed column scaling during CR0 check"
                        .to_owned(),
                ));
            }
            g_scaled.push(v);
        }
        let g_norm = l2_norm(&g_scaled);
        if !g_norm.is_finite() || g_norm == 0.0 {
            return Ok(Cr0Estimability::NumericalUncertainty(
                "upstream contrast direction norm could not be normalized during CR0 check"
                    .to_owned(),
            ));
        }
        let g_unit: Vec<f64> = g_scaled.iter().map(|&v| v / g_norm).collect();

        let base_rel = (m.max(p) as f64) * f64::EPSILON;
        let mut first_uncertainty = self.base_uncertainty.clone();

        for &cand in &self.candidates {
            let remaining = m.saturating_sub(self.cluster_counts[cand]);
            if remaining == 0 {
                return Ok(Cr0Estimability::StructuralDependence(format!(
                    "upstream {} contrast depends on a single cluster (no observations remain without that cluster)",
                    self.stage_name
                )));
            }

            // O(m) exact-zero short-circuit: if any column touched by `contrast` vanishes
            // identically on X_{-cand}, then every vector in row(X_{-cand}) has exact 0 at that
            // coordinate, so `contrast` is structurally non-estimable without `cand`.
            for &nz_j in &nonzero_indices {
                let col_nonzero = self
                    .codes
                    .iter()
                    .enumerate()
                    .any(|(i, &code)| code != cand && self.x_fit[(i, nz_j)] != 0.0);
                if !col_nonzero {
                    return Ok(Cr0Estimability::StructuralDependence(format!(
                        "upstream {} contrast direction touches column {nz_j}, which vanishes outside a single cluster",
                        self.stage_name
                    )));
                }
            }

            let inv_sqrt_rem = 1.0 / (remaining as f64).sqrt();
            let mut x_minus_g = Mat::<f64>::zeros(remaining, p);
            let mut dst = 0usize;
            for (i, &code) in self.codes.iter().enumerate() {
                if code == cand {
                    continue;
                }
                for j in 0..p {
                    x_minus_g[(dst, j)] = (self.x_fit[(i, j)] / self.col_max_abs[j])
                        * self.col_rms_scale[j]
                        * inv_sqrt_rem;
                }
                dst += 1;
            }

            let svd = match SvdSolver::factor_thin(x_minus_g.as_ref()) {
                Ok(s) => s,
                Err(err) => {
                    first_uncertainty.get_or_insert_with(|| {
                        format!("upstream leave-one-cluster-out SVD failed: {err}")
                    });
                    continue;
                }
            };
            let s = svd.singular_values();
            let s_max = s.first().copied().unwrap_or(0.0);
            let s_ref = s_max.max(1.0);
            let tol_lo = base_rel * s_ref;
            let tol_hi = (1e3 * base_rel) * s_ref;
            let rank_lo = if s_max > 0.0 {
                s.iter().filter(|&&sv| sv > tol_lo).count()
            } else {
                0
            };
            let rank_hi = if s_max > 0.0 {
                s.iter().filter(|&&sv| sv > tol_hi).count()
            } else {
                0
            };

            let dist_lo = target_null_distance_dir(svd.v(), rank_lo, &g_unit);
            let dist_hi = target_null_distance_dir(svd.v(), rank_hi, &g_unit);

            if dist_lo >= DIST_OUT_ROW_MIN && dist_hi >= DIST_OUT_ROW_MIN {
                return Ok(Cr0Estimability::StructuralDependence(format!(
                    "upstream {} contrast direction is not estimable when one cluster is removed (single-cluster structural dependence)",
                    self.stage_name
                )));
            }

            if dist_lo <= DIST_IN_ROW_MAX && dist_hi <= DIST_IN_ROW_MAX {
                if rank_lo == p && rank_hi == p {
                    continue;
                }
                // Cross-check on unit-normalized nonzero columns of X_{-g}: unit normalization
                // elevates any tiny hidden link (e.g. 2^-36) to O(1) while permitting collinear
                // nonzero columns (such as `1` and `1 - d0`) whenever `g` lies unambiguously in
                // row(A_unit).
                match self.confirm_contrast_nonzero_subblock(
                    cand,
                    remaining,
                    contrast,
                    DIST_IN_ROW_MAX,
                ) {
                    Ok(true) => continue,
                    Ok(false) => {
                        first_uncertainty.get_or_insert_with(|| {
                            format!(
                                "upstream leave-one-cluster-out contrast estimability has conflicting rank evidence (null distances {dist_lo:.3e}, {dist_hi:.3e})"
                            )
                        });
                    }
                    Err(msg) => {
                        first_uncertainty.get_or_insert(msg);
                    }
                }
                continue;
            }

            first_uncertainty.get_or_insert_with(|| {
                format!(
                    "upstream leave-one-cluster-out contrast estimability is numerically ambiguous near rank tolerance (null distances {dist_lo:.3e}, {dist_hi:.3e})"
                )
            });
        }

        if let Some(reason) = first_uncertainty {
            Ok(Cr0Estimability::NumericalUncertainty(reason))
        } else {
            Ok(Cr0Estimability::Estimable)
        }
    }

    fn confirm_contrast_nonzero_subblock(
        &self,
        dropped_cluster: usize,
        remaining: usize,
        contrast: &[f64],
        dist_in_row_max: f64,
    ) -> Result<bool, String> {
        let m = self.x_fit.nrows();
        let p = self.x_fit.ncols();
        let mut nz_cols = Vec::with_capacity(p);
        let mut nz_max = Vec::with_capacity(p);
        let mut nz_snorm = Vec::with_capacity(p);
        let mut col_buf = vec![0.0_f64; remaining];

        for j in 0..p {
            let mut max_abs = 0.0_f64;
            for (i, &code) in self.codes.iter().enumerate() {
                if code != dropped_cluster {
                    max_abs = max_abs.max(self.x_fit[(i, j)].abs());
                }
            }
            if max_abs == 0.0 {
                if contrast[j] != 0.0 {
                    return Ok(false);
                }
                continue;
            }
            let mut dst = 0usize;
            for (i, &code) in self.codes.iter().enumerate() {
                if code != dropped_cluster {
                    col_buf[dst] = self.x_fit[(i, j)] / max_abs;
                    dst += 1;
                }
            }
            let snorm = l2_norm(&col_buf);
            if !snorm.is_finite() || snorm == 0.0 {
                return Err("degenerate nonzero column norm in upstream CR0 check".to_owned());
            }
            nz_cols.push(j);
            nz_max.push(max_abs);
            nz_snorm.push(snorm);
        }

        let k_nz = nz_cols.len();
        if k_nz == 0 {
            return Ok(false);
        }
        let mut a_unit = Mat::<f64>::zeros(remaining, k_nz);
        let mut dst = 0usize;
        for (i, &code) in self.codes.iter().enumerate() {
            if code == dropped_cluster {
                continue;
            }
            for (pos, &orig_j) in nz_cols.iter().enumerate() {
                a_unit[(dst, pos)] = (self.x_fit[(i, orig_j)] / nz_max[pos]) / nz_snorm[pos];
            }
            dst += 1;
        }

        let contrast_max = nz_cols
            .iter()
            .fold(0.0_f64, |acc, &orig_j| acc.max(contrast[orig_j].abs()));
        if !contrast_max.is_finite() || contrast_max == 0.0 {
            return Ok(false);
        }
        let mut g_sub = Vec::with_capacity(k_nz);
        for (pos, &orig_j) in nz_cols.iter().enumerate() {
            let cj = contrast[orig_j] / contrast_max;
            let v = (cj / nz_max[pos]) / nz_snorm[pos];
            if !v.is_finite() || (cj != 0.0 && v == 0.0) {
                return Ok(false);
            }
            g_sub.push(v);
        }
        let g_norm = l2_norm(&g_sub);
        if !g_norm.is_finite() || g_norm == 0.0 {
            return Ok(false);
        }
        let g_unit: Vec<f64> = g_sub.iter().map(|&v| v / g_norm).collect();

        let svd = SvdSolver::factor_thin(a_unit.as_ref()).map_err(|err| {
            format!("upstream unit-scaled leave-one-cluster-out SVD failed: {err}")
        })?;
        let s = svd.singular_values();
        let s_max = s.first().copied().unwrap_or(0.0);
        if s_max <= 0.0 || !s_max.is_finite() {
            return Ok(false);
        }
        let base_rel = (m.max(k_nz) as f64) * f64::EPSILON;
        let s_ref = s_max.max(1.0);
        let r_lo = s.iter().filter(|&&sv| sv > base_rel * s_ref).count();
        let r_hi = s
            .iter()
            .filter(|&&sv| sv > (1e3 * base_rel) * s_ref)
            .count();
        let d_lo = target_null_distance_dir(svd.v(), r_lo, &g_unit);
        let d_hi = target_null_distance_dir(svd.v(), r_hi, &g_unit);
        Ok(r_lo == r_hi && r_lo > 0 && d_lo <= dist_in_row_max && d_hi <= dist_in_row_max)
    }
}

struct OlsStageInner {
    stage_id: StageIdentity,
    fit_rows: Rows,
    label: String,
    n_features: usize,
    param_names: Vec<String>,
    coefficients: Box<[f64]>,
    coefficients_work: Box<[f64]>,
    coefficients_work_lo: Box<[f64]>,
    coefficients_err: Box<[f64]>,
    exact_shift: Option<(usize, f64)>,
    residuals: Box<[f64]>,
    factor: OlsStageFactor,
    cr0_state: Option<StageCr0State>,
    formula_spec: Option<Vec<StageColumnSpec>>,
    encoding: Option<FormulaEncoding>,
    vcov_hc0: OnceLock<SoResult<Mat<f64>>>,
}

impl OlsStageInner {
    fn vcov_hc0(&self) -> SoResult<MatRef<'_, f64>> {
        self.vcov_hc0
            .get_or_init(|| {
                let p = self.n_features;
                let mut cols = Vec::with_capacity(p);
                let mut e = vec![0.0_f64; p];
                for j in 0..p {
                    e.fill(0.0);
                    e[j] = 1.0;
                    cols.push(self.factor.contrast_contributions(
                        &e,
                        &self.residuals,
                        "OlsStage::vcov_hc0",
                    )?);
                }
                hc0_vcov_from_stage_contribs(&cols)
            })
            .as_ref()
            .map(Mat::as_ref)
            .map_err(Clone::clone)
    }
    /// Project an upstream parameter sensitivity direction `g` ($p_1$-vector) onto root-aligned
    /// Stage-1 signed unit contributions $g^\top u_i = \mathbf{1}\{i\in F\}(X_F (X_F^\top X_F)^{-1} g)_i r_i$.
    fn pullback_contrast(&self, g: &[f64]) -> SoResult<Estimate> {
        let signed =
            self.factor
                .contrast_contributions(g, &self.residuals, "OlsStage::pullback")?;
        let est =
            Estimate::from_upstream_pullback(&self.fit_rows, &self.stage_id, &signed, &self.label)?;
        attach_stage_cr0_restriction(est, self.cr0_state.as_ref(), g)
    }

    /// Exact two-part scalar center `(val_hi, val_lo, val_err)` for a single coordinate `j`.
    fn coef_center(&self, j: usize, caller: &str) -> SoResult<(f64, f64, f64)> {
        let cw_hi = self.coefficients_work[j];
        let cw_lo = self.coefficients_work_lo[j];
        let cw_err = self.coefficients_err[j];
        if let Some((j0, shift)) = self.exact_shift
            && j == j0
        {
            let ((hi, lo), step_err) = dd_add_with_err(shift, 0.0, cw_hi, cw_lo)?;
            let err = cw_err + step_err;
            if !hi.is_finite() || !lo.is_finite() || !err.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "{caller}: non-finite shifted coefficient center at index {j}"
                )));
            }
            return Ok((hi, lo, err));
        }
        Ok((cw_hi, cw_lo, cw_err))
    }

    /// Exact two-part scalar center `(val_hi, val_lo, val_err)` for linear contrast $c^\top \hat{\beta}$
    /// using FMA + `dd_add_with_err` and unshifted `exact_shift` merging.
    fn contrast_center(&self, c: &[f64], caller: &str) -> SoResult<(f64, f64, f64)> {
        let mut acc_hi = 0.0_f64;
        let mut acc_lo = 0.0_f64;
        let mut val_err = 0.0_f64;
        for (j, &cj) in c.iter().enumerate() {
            if cj == 0.0 {
                continue;
            }
            let cw_hi = self.coefficients_work[j];
            let cw_lo = self.coefficients_work_lo[j];
            let cw_err = self.coefficients_err[j];
            if cw_hi != 0.0 || cw_lo != 0.0 {
                let p_hi = cj * cw_hi;
                let p_lo1 = cj.mul_add(cw_hi, -p_hi);
                if !p_hi.is_finite() || !p_lo1.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "{caller}: non-finite two-part contrast product at index {j}"
                    )));
                }
                let ((t_hi, t_lo), e_t) = if cw_lo != 0.0 {
                    let p_lo2 = cj * cw_lo;
                    if !p_lo2.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "{caller}: non-finite two-part low contrast product at index {j}"
                        )));
                    }
                    dd_add_with_err(p_hi, p_lo1, p_lo2, 0.0)?
                } else {
                    ((p_hi, p_lo1), 0.0)
                };
                let ((n_hi, n_lo), e_a) = dd_add_with_err(acc_hi, acc_lo, t_hi, t_lo)?;
                acc_hi = n_hi;
                acc_lo = n_lo;
                val_err += e_t + e_a;
            }
            if cw_err > 0.0 {
                val_err += cj.abs() * cw_err;
            }
        }
        if let Some((j0, shift)) = self.exact_shift {
            let c0 = c[j0];
            if c0 != 0.0 {
                let s_hi = c0 * shift;
                let s_lo = c0.mul_add(shift, -s_hi);
                if !s_hi.is_finite() || !s_lo.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "{caller}: non-finite shifted contrast term"
                    )));
                }
                let ((n_hi, n_lo), e_s) = dd_add_with_err(acc_hi, acc_lo, s_hi, s_lo)?;
                acc_hi = n_hi;
                acc_lo = n_lo;
                val_err += e_s;
            }
        }
        if !acc_hi.is_finite() || !acc_lo.is_finite() || !val_err.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "{caller}: non-finite two-part contrast center"
            )));
        }
        Ok((acc_hi, acc_lo, val_err))
    }

    fn estimate_contrast_labeled(
        &self,
        c: &[f64],
        center: (f64, f64, f64),
        estimate_label: String,
        caller: &str,
    ) -> SoResult<Estimate> {
        let signed = self
            .factor
            .contrast_contributions(c, &self.residuals, caller)?;
        let est = Estimate::from_stage_contributions_two_part(
            &self.fit_rows,
            &self.stage_id,
            &self.label,
            center.0,
            center.1,
            center.2,
            &signed,
            estimate_label,
        )?;
        attach_stage_cr0_restriction(est, self.cr0_state.as_ref(), c)
    }

    /// Streaming row-tiled multi-RHS HC0/CR0 standard-error reduction over active rows $F$
    /// without allocating root-length $O(N)$ buffers.
    fn batch_se_contrasts(
        &self,
        contrasts: MatRef<'_, f64>,
        vcov: BatchTileVcov,
        n_clusters: usize,
        caller: &str,
    ) -> SoResult<Vec<f64>> {
        let m = self.residuals.len();
        let p = self.n_features;
        let k_total = contrasts.ncols();
        let mut se_out = vec![0.0_f64; k_total];
        let k_step = match vcov {
            BatchTileVcov::Hc0 => HC0_TILE_COLS,
            BatchTileVcov::Cr0 => CR0_TILE_COLS,
        };
        let mut cr0_acc =
            if !matches!(self.factor, OlsStageFactor::Qr { .. }) && vcov == BatchTileVcov::Cr0 {
                Some(Cr0TileAccumulator::new(n_clusters, k_total.min(k_step)))
            } else {
                None
            };

        match &self.factor {
            OlsStageFactor::InterceptOnly { n } => {
                let denom = *n as f64;
                let mut k0 = 0;
                while k0 < k_total {
                    let k_tile = (k_total - k0).min(k_step);
                    let scales: Vec<f64> = (0..k_tile).map(|k| contrasts[(0, k0 + k)]).collect();
                    match vcov {
                        BatchTileVcov::Hc0 => {
                            let mut hypots: Vec<L2NormAccumulator> =
                                (0..k_tile).map(|_| L2NormAccumulator::new()).collect();
                            for (&scale, hypot) in scales.iter().zip(hypots.iter_mut()) {
                                for (i, &ri) in self.residuals.iter().enumerate() {
                                    let ci = scaled_div_contrib(scale, ri, denom, caller, i)?;
                                    hypot.add(ci);
                                }
                            }
                            for (k, hypot) in hypots.into_iter().enumerate() {
                                se_out[k0 + k] = finish_se_norm(hypot)?;
                            }
                        }
                        BatchTileVcov::Cr0 => {
                            let acc = cr0_acc.as_mut().ok_or_else(|| {
                                SoError::InvalidInput(
                                    "CR0 variance requires cluster labels on the root Sample"
                                        .to_owned(),
                                )
                            })?;
                            acc.reset(k_tile);
                            let mut code_iter = self.fit_rows.cluster_codes().ok_or_else(|| {
                                SoError::InvalidInput(
                                    "CR0 variance requires cluster labels on the root Sample"
                                        .to_owned(),
                                )
                            })?;
                            for (i, &ri) in self.residuals.iter().enumerate() {
                                let g = code_iter.next().ok_or_else(|| {
                                    SoError::InvalidInput(
                                        "CR0 cluster code iterator ended prematurely".to_owned(),
                                    )
                                })?;
                                let row_b = acc.row_mut(g, k_tile);
                                for (k, &scale) in scales.iter().enumerate() {
                                    let ci = scaled_div_contrib(scale, ri, denom, caller, i)?;
                                    row_b[k].add(ci).map_err(so_linalg::map_error)?;
                                }
                            }
                            acc.finalize_tile(k_tile, k0, &self.fit_rows, &mut se_out, |i, k| {
                                scaled_div_contrib(scales[k], self.residuals[i], denom, caller, i)
                            })?;
                        }
                    }
                    k0 += k_tile;
                }
            }
            OlsStageFactor::BinaryTreatment {
                intercept_col,
                treat_col,
                treat_flags,
                n0,
                n1,
            } => {
                let n0_f = *n0 as f64;
                let n1_f = *n1 as f64;
                let mut k0 = 0;
                while k0 < k_total {
                    let k_tile = (k_total - k0).min(k_step);
                    let mut a0s = Vec::with_capacity(k_tile);
                    let mut a1s = Vec::with_capacity(k_tile);
                    for k in 0..k_tile {
                        let a0 =
                            contrasts[(*intercept_col, k0 + k)] - contrasts[(*treat_col, k0 + k)];
                        let a1 = contrasts[(*treat_col, k0 + k)];
                        if !a0.is_finite() || !a1.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "{caller}: binary-treatment contrast scale overflowed"
                            )));
                        }
                        a0s.push(a0);
                        a1s.push(a1);
                    }
                    match vcov {
                        BatchTileVcov::Hc0 => {
                            let mut hypots: Vec<L2NormAccumulator> =
                                (0..k_tile).map(|_| L2NormAccumulator::new()).collect();
                            for k in 0..k_tile {
                                let a0 = a0s[k];
                                let a1 = a1s[k];
                                let hypot = &mut hypots[k];
                                for (i, (&is_t1, &ri)) in
                                    treat_flags.iter().zip(self.residuals.iter()).enumerate()
                                {
                                    let ci = if is_t1 {
                                        scaled_div_contrib(a1, ri, n1_f, caller, i)?
                                    } else {
                                        scaled_div_contrib(a0, ri, n0_f, caller, i)?
                                    };
                                    hypot.add(ci);
                                }
                            }
                            for (k, hypot) in hypots.into_iter().enumerate() {
                                se_out[k0 + k] = finish_se_norm(hypot)?;
                            }
                        }
                        BatchTileVcov::Cr0 => {
                            let acc = cr0_acc.as_mut().ok_or_else(|| {
                                SoError::InvalidInput(
                                    "CR0 variance requires cluster labels on the root Sample"
                                        .to_owned(),
                                )
                            })?;
                            acc.reset(k_tile);
                            let mut code_iter = self.fit_rows.cluster_codes().ok_or_else(|| {
                                SoError::InvalidInput(
                                    "CR0 variance requires cluster labels on the root Sample"
                                        .to_owned(),
                                )
                            })?;
                            for (i, (&is_t1, &ri)) in
                                treat_flags.iter().zip(self.residuals.iter()).enumerate()
                            {
                                let g = code_iter.next().ok_or_else(|| {
                                    SoError::InvalidInput(
                                        "CR0 cluster code iterator ended prematurely".to_owned(),
                                    )
                                })?;
                                let row_b = acc.row_mut(g, k_tile);
                                if is_t1 {
                                    for (k, &a1) in a1s.iter().enumerate() {
                                        let ci = scaled_div_contrib(a1, ri, n1_f, caller, i)?;
                                        row_b[k].add(ci).map_err(so_linalg::map_error)?;
                                    }
                                } else {
                                    for (k, &a0) in a0s.iter().enumerate() {
                                        let ci = scaled_div_contrib(a0, ri, n0_f, caller, i)?;
                                        row_b[k].add(ci).map_err(so_linalg::map_error)?;
                                    }
                                }
                            }
                            acc.finalize_tile(k_tile, k0, &self.fit_rows, &mut se_out, |i, k| {
                                if treat_flags[i] {
                                    scaled_div_contrib(a1s[k], self.residuals[i], n1_f, caller, i)
                                } else {
                                    scaled_div_contrib(a0s[k], self.residuals[i], n0_f, caller, i)
                                }
                            })?;
                        }
                    }
                    k0 += k_tile;
                }
            }
            OlsStageFactor::Cholesky { x, xtx_inv } => {
                let tile_rows = match vcov {
                    BatchTileVcov::Hc0 => CHOL_TILE_ROWS_HC0,
                    BatchTileVcov::Cr0 => CHOL_TILE_ROWS_CR0,
                };
                let mut tile_codes = [0_usize; CHOL_TILE_ROWS_CR0];

                let mut k0 = 0;
                while k0 < k_total {
                    let k_tile = (k_total - k0).min(k_step);
                    let l_tile = contrasts
                        .subcols(k0, k_tile)
                        .map_err(so_linalg::map_error)?;
                    let d_tile = so_linalg::mat_mul(xtx_inv.as_ref(), l_tile)?;
                    for k in 0..k_tile {
                        for j in 0..p {
                            if !d_tile[(j, k)].is_finite() {
                                return Err(SoError::NumericalInstability(format!(
                                    "{caller}: non-finite (X^T X)^-1 L solve"
                                )));
                            }
                        }
                    }

                    match vcov {
                        BatchTileVcov::Hc0 => {
                            let mut hypots: Vec<L2NormAccumulator> =
                                (0..k_tile).map(|_| L2NormAccumulator::new()).collect();
                            let mut r0 = 0;
                            while r0 < m {
                                let b = (m - r0).min(tile_rows);
                                let z_tile = so_linalg::mat_mul(
                                    x.as_ref().subrows(r0, b).map_err(so_linalg::map_error)?,
                                    d_tile.as_ref(),
                                )?;
                                let r_slice = &self.residuals[r0..r0 + b];
                                for (k, hypot) in hypots.iter_mut().enumerate() {
                                    for (i, &ri) in r_slice.iter().enumerate() {
                                        let ci = checked_contrib_product(
                                            z_tile[(i, k)],
                                            ri,
                                            caller,
                                            r0 + i,
                                        )?;
                                        hypot.add(ci);
                                    }
                                }
                                r0 += b;
                            }
                            for (k, hypot) in hypots.into_iter().enumerate() {
                                se_out[k0 + k] = finish_se_norm(hypot)?;
                            }
                        }
                        BatchTileVcov::Cr0 => {
                            let acc = cr0_acc.as_mut().ok_or_else(|| {
                                SoError::InvalidInput(
                                    "CR0 variance requires cluster labels on the root Sample"
                                        .to_owned(),
                                )
                            })?;
                            acc.reset(k_tile);
                            let mut code_iter = self.fit_rows.cluster_codes().ok_or_else(|| {
                                SoError::InvalidInput(
                                    "CR0 variance requires cluster labels on the root Sample"
                                        .to_owned(),
                                )
                            })?;
                            let mut r0 = 0;
                            while r0 < m {
                                let b = (m - r0).min(tile_rows);
                                let z_tile = so_linalg::mat_mul(
                                    x.as_ref().subrows(r0, b).map_err(so_linalg::map_error)?,
                                    d_tile.as_ref(),
                                )?;
                                for slot in tile_codes.iter_mut().take(b) {
                                    *slot = code_iter.next().ok_or_else(|| {
                                        SoError::InvalidInput(
                                            "CR0 cluster code iterator ended prematurely"
                                                .to_owned(),
                                        )
                                    })?;
                                }
                                let r_slice = &self.residuals[r0..r0 + b];
                                for (i, &ri) in r_slice.iter().enumerate() {
                                    let g = tile_codes[i];
                                    let row_b = acc.row_mut(g, k_tile);
                                    for (k, bucket) in row_b.iter_mut().enumerate() {
                                        let ci = checked_contrib_product(
                                            z_tile[(i, k)],
                                            ri,
                                            caller,
                                            r0 + i,
                                        )?;
                                        bucket.add(ci).map_err(so_linalg::map_error)?;
                                    }
                                }
                                r0 += b;
                            }
                            acc.finalize_tile_with(
                                k_tile,
                                k0,
                                &mut se_out,
                                |k, flagged_slots, flagged_vals| {
                                    let mut code_iter =
                                        self.fit_rows.cluster_codes().ok_or_else(|| {
                                            SoError::InvalidInput(
                                                "CR0 variance requires cluster labels on the root Sample"
                                                    .to_owned(),
                                            )
                                        })?;
                                    let mut r0 = 0;
                                    while r0 < m {
                                        let b = (m - r0).min(tile_rows);
                                        let mut tile_has_flagged = false;
                                        for slot in tile_codes.iter_mut().take(b) {
                                            let g = code_iter.next().ok_or_else(|| {
                                                SoError::InvalidInput(
                                                    "CR0 cluster code iterator ended prematurely"
                                                        .to_owned(),
                                                )
                                            })?;
                                            *slot = g;
                                            if flagged_slots[g] != usize::MAX {
                                                tile_has_flagged = true;
                                            }
                                        }
                                        if tile_has_flagged {
                                            let z_tile = so_linalg::mat_mul(x.as_ref().subrows(r0, b).map_err(so_linalg::map_error)?, d_tile.as_ref())?;
                                            let r_slice = &self.residuals[r0..r0 + b];
                                            for (i, (&g, &ri)) in tile_codes
                                                .iter()
                                                .take(b)
                                                .zip(r_slice.iter())
                                                .enumerate()
                                            {
                                                let slot = flagged_slots[g];
                                                if slot != usize::MAX {
                                                    flagged_vals[slot].push(
                                                        checked_contrib_product(
                                                            z_tile[(i, k)],
                                                            ri,
                                                            caller,
                                                            r0 + i,
                                                        )?,
                                                    );
                                                }
                                            }
                                        }
                                        r0 += b;
                                    }
                                    Ok(())
                                },
                            )?;
                        }
                    }
                    k0 += k_tile;
                }
            }
            OlsStageFactor::Qr { qr } => {
                return qr_batch_se(
                    qr,
                    contrasts,
                    &self.residuals,
                    &self.fit_rows,
                    vcov,
                    n_clusters,
                    caller,
                );
            }
        }

        Ok(se_out)
    }
}

struct OlsLinearPullback {
    stage: Arc<OlsStageInner>,
    x_eval: Mat<f64>,
}

impl UpstreamPullback for OlsLinearPullback {
    fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate> {
        let m_eval = self.x_eval.nrows();
        let p = self.x_eval.ncols();
        if adjoint.len() != m_eval {
            return Err(SoError::DimensionMismatch {
                context: "OlsLinearPullback::pullback adjoint".to_owned(),
                expected: m_eval,
                actual: adjoint.len(),
            });
        }
        validate_finite_slice("adjoint", adjoint)?;
        let mut g = vec![0.0_f64; p];
        compensated_gemv_t_into(0.0, &mut g, 1.0, self.x_eval.as_ref(), adjoint)?;
        self.stage.pullback_contrast(&g)
    }
}

/// Fitted full-column-rank OLS first-stage model retaining its validated factorization,
/// residuals, and shared [`StageIdentity`] for multi-stage first-order inference.
///
/// Cloning is $O(1)$ (`Arc` handle) and preserves the same stage identity across downstream
/// branches so shared upstream provenance is deduplicated in [`so_infer::Explanation`] while
/// all numerical upstream contribution paths are accumulated.
#[derive(Clone)]
pub struct OlsStage {
    inner: Arc<OlsStageInner>,
}

impl fmt::Debug for OlsStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OlsStage")
            .field("label", &self.label())
            .field("n_fit", &self.inner.fit_rows.len())
            .field("n_features", &self.inner.n_features)
            .finish()
    }
}

impl OlsStage {
    /// Return the validated fitting row selection $F$ attached to this stage.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> &Rows {
        &self.inner.fit_rows
    }

    /// Return the fitted OLS coefficient vector $\hat{\beta} \in \mathbb{R}^p$.
    #[inline]
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.inner.coefficients
    }

    /// Return the number of predictor columns $p$ in the Stage-1 design matrix.
    #[inline]
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.inner.n_features
    }

    /// Return the descriptive label of this upstream stage.
    #[inline]
    #[must_use]
    pub fn label(&self) -> &str {
        &self.inner.label
    }

    /// Return `true` if `self` and `other` refer to the exact same fitted upstream stage.
    #[inline]
    #[must_use]
    pub fn same_stage(&self, other: &Self) -> bool {
        self.inner.stage_id.same_stage(&other.inner.stage_id)
    }

    /// Return the ordered raw predictor column names required by [`Self::predict_table`] when
    /// fitted via [`OlsModel::fit_stage_formula`], or `None` when fitted from raw arrays via
    /// [`OlsModel::fit_stage`].
    #[must_use]
    pub fn predictor_columns(&self) -> Option<Vec<&str>> {
        extract_predictor_columns(self.inner.formula_spec.as_deref())
    }

    /// Extract a composable first-order [`Estimate`] for the `col_index`-th fitted coefficient
    /// $\hat{\beta}_j$ from this already-fitted stage with zero refitting and 0-ULP parity
    /// against [`OlsModel::estimate`].
    ///
    /// For linear combinations of coefficients from the **same** fitted stage under CR0,
    /// prefer [`Self::estimate_contrast`] (which evaluates exact direction-wise CR0
    /// identifiability before lowering to an opaque `Estimate`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `col_index >= self.n_features()`, or
    /// [`SoError::NumericalInstability`] if projecting contributions overflows or underflows.
    pub fn estimate_coef(&self, col_index: usize) -> SoResult<Estimate> {
        let p = self.inner.n_features;
        if col_index >= p {
            return Err(SoError::InvalidInput(format!(
                "OlsStage::estimate_coef: col_index {col_index} out of bounds for {p} feature(s)"
            )));
        }
        let center = self
            .inner
            .coef_center(col_index, "OlsStage::estimate_coef")?;
        let mut c = vec![0.0_f64; p];
        c[col_index] = 1.0;
        let est_label = format!("{}[{col_index}]", self.inner.label);
        self.inner
            .estimate_contrast_labeled(&c, center, est_label, "OlsStage::estimate_coef")
    }

    /// Extract a composable first-order [`Estimate`] for the named formula term `term`
    /// (including `"(Intercept)"`) from a formula-fitted stage with zero refitting.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if this stage was not fitted via
    /// [`OlsModel::fit_stage_formula`], if `term` is missing or ambiguous, or
    /// [`SoError::NumericalInstability`] if projecting contributions overflows or underflows.
    pub fn estimate_term(&self, term: &str) -> SoResult<Estimate> {
        let col_index = resolve_stage_term_index(
            "OlsStage::estimate_term",
            self.inner.formula_spec.as_deref(),
            term,
        )?;
        let p = self.inner.n_features;
        let center = self
            .inner
            .coef_center(col_index, "OlsStage::estimate_term")?;
        let mut c = vec![0.0_f64; p];
        c[col_index] = 1.0;
        let est_label = format!("{}[{term}]", self.inner.label);
        self.inner
            .estimate_contrast_labeled(&c, center, est_label, "OlsStage::estimate_term")
    }

    /// Extract a composable first-order [`Estimate`] for an arbitrary deterministic linear
    /// contrast $c^\top \hat{\beta}$ from this already-fitted stage with zero refitting,
    /// preserving two-part scalar center precision and exact direction-wise CR0 checking.
    ///
    /// Prefer this method over post-hoc `Estimate` subtraction (`b1.try_sub(&b2)`) when
    /// forming linear combinations of coefficients from the **same** stage under CR0 so
    /// cancelling nuisance single-cluster terms are verified directly on $c_1 - c_2$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `contrast.len() != self.n_features()`,
    /// [`SoError::NonFiniteInput`] if any entry of `contrast` is non-finite, or
    /// [`SoError::NumericalInstability`] if contrast evaluation overflows or underflows.
    pub fn estimate_contrast(&self, contrast: &[f64]) -> SoResult<Estimate> {
        validate_contrast_slice(
            "OlsStage::estimate_contrast",
            contrast,
            self.inner.n_features,
        )?;
        let center = self
            .inner
            .contrast_center(contrast, "OlsStage::estimate_contrast")?;
        let est_label = format!("contrast({})", self.inner.label);
        self.inner.estimate_contrast_labeled(
            contrast,
            center,
            est_label,
            "OlsStage::estimate_contrast",
        )
    }

    /// Evaluate pointwise [`Inference`] (`Hc0`, `Cr0`, `Hac`, or `DriscollKraay`) for all $K$
    /// contrast columns in `contrasts` ($p \times K$). Uses a single row-tiled streaming pass
    /// without allocating $O(N)$ root contribution vectors for `Hc0`/`Cr0`, and routes
    /// `Hac`/`DriscollKraay` directly through [`Self::estimate_contrast`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `contrasts.nrows() != self.n_features()`,
    /// [`SoError::NonFiniteInput`] on non-finite contrasts or `req.null`,
    /// [`SoError::InvalidInput`] on invalid `req.alpha` or missing CR0 cluster metadata,
    /// [`SoError::InsufficientObservations`] if CR0 has `< 2` active clusters or any contrast
    /// fails leave-one-cluster-out identifiability, or [`SoError::NumericalInstability`] on
    /// overflow, underflow, ambiguous CR0 rank drop, or scalar center precision failure.
    pub fn infer_contrasts(
        &self,
        contrasts: MatRef<'_, f64>,
        req: &InferenceRequest,
    ) -> SoResult<Vec<Inference>> {
        let p = self.inner.n_features;
        let k_total = contrasts.ncols();
        validate_contrast_matrix("OlsStage::infer_contrasts", contrasts, p)?;
        let _ = finish_inference_from_se(0.0, 0.0, 0.0, 0.0, req, Vec::new(), Vec::new())?;

        let tile_vcov = match req.vcov {
            InferenceVcov::Hc0 => BatchTileVcov::Hc0,
            InferenceVcov::Cr0 => BatchTileVcov::Cr0,
            InferenceVcov::Hac(_) | InferenceVcov::DriscollKraay(_) => {
                if k_total == 0 {
                    let zeros = vec![0.0_f64; p];
                    let _ = self.estimate_contrast(&zeros)?.infer(req)?;
                    return Ok(Vec::new());
                }
                let mut col_buf = vec![0.0_f64; p];
                let mut out = Vec::with_capacity(k_total);
                for k in 0..k_total {
                    for (j, slot) in col_buf.iter_mut().enumerate() {
                        *slot = contrasts[(j, k)];
                    }
                    out.push(self.estimate_contrast(&col_buf)?.infer(req)?);
                }
                return Ok(out);
            }
        };

        let n_clusters = if tile_vcov == BatchTileVcov::Cr0 {
            let g = validate_batch_cr0_design(&self.inner.fit_rows, &self.inner.label)?;
            check_batch_cr0_contrasts(self.inner.cr0_state.as_ref(), &self.inner.label, contrasts)?;
            g
        } else {
            0
        };
        if k_total == 0 {
            return Ok(Vec::new());
        }

        let mut centers = Vec::with_capacity(k_total);
        let mut col_buf = vec![0.0_f64; p];
        for k in 0..k_total {
            for (j, slot) in col_buf.iter_mut().enumerate() {
                *slot = contrasts[(j, k)];
            }
            centers.push(
                self.inner
                    .contrast_center(&col_buf, "OlsStage::infer_contrasts")?,
            );
        }

        let ses = self.inner.batch_se_contrasts(
            contrasts,
            tile_vcov,
            n_clusters,
            "OlsStage::infer_contrasts",
        )?;

        let mut out = Vec::with_capacity(k_total);
        for (&(hi, lo, err), &se) in centers.iter().zip(ses.iter()) {
            out.push(finish_inference_from_se(
                hi,
                lo,
                err,
                se,
                req,
                Vec::new(),
                Vec::new(),
            )?);
        }
        Ok(out)
    }

    /// Evaluate pointwise [`Inference`] (`Hc0`, `Cr0`, `Hac`, or `DriscollKraay`) for all $p$
    /// fitted coefficients $\hat{\beta}_0, \dots, \hat{\beta}_{p-1}$ with zero refitting.
    ///
    /// # Errors
    ///
    /// Propagates the exact validation, CR0, and numerical errors of [`Self::infer_contrasts`].
    pub fn infer_coefs(&self, req: &InferenceRequest) -> SoResult<Vec<Inference>> {
        let p = self.inner.n_features;
        let mut eye = Mat::<f64>::zeros(p, p);
        for j in 0..p {
            eye[(j, j)] = 1.0;
        }
        self.infer_contrasts(eye.as_ref(), req)
    }

    /// Generate linear predictions $p_i = x_i^\top \hat{\beta}$ on `eval_rows` (allowing
    /// out-of-sample rows on the same root [`so_infer::Sample`]) bound to this stage's
    /// first-order pullback handler.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `eval_rows` belongs to a different root sample,
    /// [`SoError::DimensionMismatch`] if `x_eval.nrows() != eval_rows.len()` or
    /// `x_eval.ncols() != self.n_features()`, [`SoError::NonFiniteInput`] if `x_eval` has
    /// non-finite entries, or [`SoError::NumericalInstability`] if any prediction overflows.
    pub fn predict(&self, eval_rows: &Rows, x_eval: MatRef<'_, f64>) -> SoResult<GeneratedColumn> {
        if !self.inner.fit_rows.same_root(eval_rows) {
            return Err(SoError::InvalidInput(
                "OlsStage::predict: eval_rows do not belong to the same root Sample as the fitted stage"
                    .to_owned(),
            ));
        }
        let m_eval = eval_rows.len();
        let p = self.inner.n_features;
        if x_eval.nrows() != m_eval {
            return Err(SoError::DimensionMismatch {
                context: "OlsStage::predict x_eval rows".to_owned(),
                expected: m_eval,
                actual: x_eval.nrows(),
            });
        }
        if x_eval.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "OlsStage::predict x_eval cols".to_owned(),
                expected: p,
                actual: x_eval.ncols(),
            });
        }
        validate_finite_mat("x_eval", x_eval)?;

        let pullback = Arc::new(OlsLinearPullback {
            stage: Arc::clone(&self.inner),
            x_eval: x_eval.to_owned_mat(),
        });
        let pred_label = format!("pred({})", self.inner.label);
        let mut preds = Vec::with_capacity(m_eval);
        let mut preds_lo: Option<Vec<f64>> = None;
        let mut max_row_err = 0.0_f64;
        for i in 0..m_eval {
            let mut acc_hi = 0.0_f64;
            let mut acc_lo = 0.0_f64;
            let mut row_err = 0.0_f64;
            for j in 0..p {
                let xij = x_eval[(i, j)];
                if xij == 0.0 {
                    continue;
                }
                let c_hi = self.inner.coefficients_work[j];
                let c_lo = self.inner.coefficients_work_lo[j];
                let c_err = self.inner.coefficients_err[j];
                if c_hi != 0.0 || c_lo != 0.0 {
                    let p_hi = xij * c_hi;
                    let p_lo1 = xij.mul_add(c_hi, -p_hi);
                    if !p_hi.is_finite() || !p_lo1.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsStage::predict: non-finite two-part product at local index {i}, col {j}"
                        )));
                    }
                    let ((t_hi, t_lo), e_t) = if c_lo != 0.0 {
                        let p_lo2 = xij * c_lo;
                        if !p_lo2.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "OlsStage::predict: non-finite two-part low product at local index {i}, col {j}"
                            )));
                        }
                        dd_add_with_err(p_hi, p_lo1, p_lo2, 0.0)?
                    } else {
                        ((p_hi, p_lo1), 0.0)
                    };
                    let ((n_hi, n_lo), e_a) = dd_add_with_err(acc_hi, acc_lo, t_hi, t_lo)?;
                    acc_hi = n_hi;
                    acc_lo = n_lo;
                    row_err += e_t + e_a;
                }
                if c_err > 0.0 {
                    row_err += xij.abs() * c_err;
                }
            }
            if let Some((j0, shift)) = self.inner.exact_shift {
                let x0 = x_eval[(i, j0)];
                if x0 != 0.0 {
                    let s_hi = x0 * shift;
                    let s_lo = x0.mul_add(shift, -s_hi);
                    if !s_hi.is_finite() || !s_lo.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsStage::predict: non-finite shifted prediction at local index {i}"
                        )));
                    }
                    let ((n_hi, n_lo), e_s) = dd_add_with_err(acc_hi, acc_lo, s_hi, s_lo)?;
                    acc_hi = n_hi;
                    acc_lo = n_lo;
                    row_err += e_s;
                }
            }
            if !acc_hi.is_finite() || !acc_lo.is_finite() || !row_err.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "OlsStage::predict: non-finite two-part prediction at local index {i}"
                )));
            }
            preds.push(acc_hi);
            if acc_lo != 0.0 {
                let lo_vec = preds_lo.get_or_insert_with(|| vec![0.0_f64; m_eval]);
                lo_vec[i] = acc_lo;
            }
            max_row_err = max_row_err.max(row_err);
        }

        if preds_lo.is_none() && max_row_err == 0.0 {
            GeneratedColumn::new(eval_rows.clone(), preds, pred_label, pullback)
        } else {
            GeneratedColumn::new_two_part(
                eval_rows.clone(),
                preds,
                preds_lo,
                max_row_err,
                pred_label,
                pullback,
            )
        }
    }

    /// Generate predictions from a [`TableView`] aligned to `eval_rows` for a stage fitted via
    /// [`OlsModel::fit_stage_formula`], checking only the required predictor columns at
    /// prediction time (without requiring the response column to exist in `table`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if this stage was not fitted from a formula, if
    /// `eval_rows` belongs to another root, or if a required predictor column is missing;
    /// [`SoError::DimensionMismatch`] if `table.nrows() != eval_rows.len()`;
    /// [`SoError::UnsupportedOperation`] if a predictor column is categorical; or
    /// [`SoError::NonFiniteInput`] / [`SoError::NumericalInstability`] on invalid values.
    pub fn predict_table(
        &self,
        eval_rows: &Rows,
        table: &TableView<'_>,
    ) -> SoResult<GeneratedColumn> {
        let Some(ref specs) = self.inner.formula_spec else {
            return Err(SoError::InvalidInput(
                "OlsStage::predict_table requires an OlsStage fitted via OlsModel::fit_stage_formula"
                    .to_owned(),
            ));
        };
        let x_eval = extract_stage_table_design(
            "OlsStage::predict_table",
            specs,
            &self.inner.fit_rows,
            eval_rows,
            table,
        )?;
        self.predict(eval_rows, x_eval.as_ref())
    }
}

impl HypothesisTarget for OlsStage {
    fn param_names(&self) -> &[String] {
        &self.inner.param_names
    }

    fn params(&self) -> &[f64] {
        &self.inner.coefficients
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        self.inner.vcov_hc0()
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::HC0
    }

    fn weight_kind(&self) -> WeightKind {
        WeightKind::Uniform
    }

    fn residual_df(&self) -> Option<f64> {
        let df = self
            .inner
            .fit_rows
            .len()
            .saturating_sub(self.inner.n_features) as f64;
        (df > 0.0).then_some(df)
    }

    fn is_full_rank(&self) -> bool {
        true
    }
}

impl SingleIndexPredictor for OlsStage {
    fn eval_link_hyperdual(&self, eta: HyperDual, _scale: PredictScale) -> SoResult<HyperDual> {
        Ok(eta)
    }

    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        self.inner.encoding.as_ref()
    }
}

impl ComposablePostStage for OlsStage {
    fn stage_identity(&self) -> &StageIdentity {
        &self.inner.stage_id
    }

    fn training_rows(&self) -> &Rows {
        &self.inner.fit_rows
    }

    fn pullback_param_gradient(&self, j_theta: &[f64]) -> SoResult<Estimate> {
        validate_contrast_slice(
            "OlsStage::pullback_param_gradient",
            j_theta,
            self.inner.n_features,
        )?;
        self.inner.pullback_contrast(j_theta)
    }
}

fn fit_ols_stage_core(
    rows: &Rows,
    x: MatRef<'_, f64>,
    y: &[f64],
    label: String,
    formula_spec: Option<Vec<StageColumnSpec>>,
    encoding: Option<FormulaEncoding>,
) -> SoResult<OlsStage> {
    #[cfg(test)]
    bump_solver_count(|c| c.stage_fits += 1);

    let (m, p) = validate_xy("OlsModel::fit_stage", x, y)?;
    if m != rows.len() {
        return Err(SoError::DimensionMismatch {
            context: "OlsModel::fit_stage rows".to_owned(),
            expected: rows.len(),
            actual: m,
        });
    }
    if m <= p {
        return Err(SoError::InsufficientObservations {
            context: "OlsModel::fit_stage residual degrees of freedom".to_owned(),
            required: p + 1,
            actual: m,
        });
    }

    let intercept_col = exact_unit_intercept_column(x);
    let has_clusters = rows.root_n_clusters().is_some();

    // Branch 1: intercept-only (`p == 1`, `X = [1, ..., 1]^T`).
    if p == 1 && intercept_col == Some(0) {
        let parts = accurate_mean_and_residuals(y)?;
        let inv_m = 1.0 / (m as f64);
        let hat_diag = has_clusters.then(|| vec![inv_m; m]);
        let cr0_state = match (
            hat_diag.as_deref(),
            rows.root_n_clusters(),
            rows.cluster_codes(),
        ) {
            (Some(hat), Some(root_g), Some(codes)) => {
                StageCr0State::build("OlsStage", x, hat, root_g, codes, false)?
            }
            _ => None,
        };
        return Ok(OlsStage {
            inner: Arc::new(OlsStageInner {
                stage_id: StageIdentity::new(),
                fit_rows: rows.clone(),
                label,
                n_features: 1,
                param_names: stage_param_names(formula_spec.as_deref(), 1),
                coefficients: vec![parts.mean].into_boxed_slice(),
                coefficients_work: vec![parts.mean].into_boxed_slice(),
                coefficients_work_lo: vec![parts.mean_lo].into_boxed_slice(),
                coefficients_err: vec![parts.err_bound].into_boxed_slice(),
                exact_shift: None,
                residuals: parts.residuals.into_boxed_slice(),
                factor: OlsStageFactor::InterceptOnly { n: m },
                cr0_state,
                formula_spec,
                encoding,
                vcov_hc0: OnceLock::new(),
            }),
        });
    }

    // Branch 2: exact binary-treatment design (`[1, t]` or `[t, 1]` with `t in {0, 1}`).
    if let Some(j1) = detect_binary_treatment_design(x, intercept_col) {
        let j0 = 1 - j1;
        let exact_shift = select_exact_response_shift(y);
        let y_work = exact_shift.as_ref().map_or(y, |(_, ys)| ys.as_slice());

        let mut y0 = Vec::new();
        let mut y1 = Vec::new();
        let mut treat_flags = Vec::with_capacity(m);
        for (i, &yi) in y_work.iter().enumerate() {
            let is_t1 = x[(i, j1)] != 0.0;
            treat_flags.push(is_t1);
            if is_t1 {
                y1.push(yi);
            } else {
                y0.push(yi);
            }
        }
        if y0.is_empty() || y1.is_empty() {
            return Err(SoError::SingularMatrix(
                "OlsModel::fit_stage requires a full-column-rank design matrix (rank 1 < 2 columns)"
                    .to_owned(),
            ));
        }
        let m0 = accurate_mean_and_residuals(&y0)?;
        let m1 = accurate_mean_and_residuals(&y1)?;
        let n0 = y0.len();
        let n1 = y1.len();

        let mut residuals = Vec::with_capacity(m);
        let mut k0 = 0usize;
        let mut k1 = 0usize;
        for &is_t1 in &treat_flags {
            if is_t1 {
                residuals.push(m1.residuals[k1]);
                k1 += 1;
            } else {
                residuals.push(m0.residuals[k0]);
                k0 += 1;
            }
        }

        let ((slope_hi, slope_lo), slope_step_err) =
            dd_add_with_err(m1.mean, m1.mean_lo, -m0.mean, -m0.mean_lo)?;
        let slope_err = m0.err_bound + m1.err_bound + slope_step_err;
        if !slope_err.is_finite() {
            return Err(SoError::NumericalInstability(
                "OlsModel::fit_stage: binary-treatment slope error bound overflowed".to_owned(),
            ));
        }
        let mut coeffs_work = vec![0.0_f64; 2];
        let mut coeffs_work_lo = vec![0.0_f64; 2];
        let mut coeffs_err = vec![0.0_f64; 2];
        coeffs_work[j0] = m0.mean;
        coeffs_work_lo[j0] = m0.mean_lo;
        coeffs_err[j0] = m0.err_bound;
        coeffs_work[j1] = slope_hi;
        coeffs_work_lo[j1] = slope_lo;
        coeffs_err[j1] = slope_err;

        let mut coeffs = coeffs_work.clone();
        let shift_pair = match exact_shift {
            Some((shift, _)) => {
                let ((j0_hi, _), _) = dd_add_with_err(shift, 0.0, m0.mean, m0.mean_lo)?;
                coeffs[j0] = j0_hi;
                Some((j0, shift))
            }
            None => None,
        };

        let inv_n0 = 1.0 / (n0 as f64);
        let inv_n1 = 1.0 / (n1 as f64);
        let hat_diag = has_clusters.then(|| {
            treat_flags
                .iter()
                .map(|&is_t1| if is_t1 { inv_n1 } else { inv_n0 })
                .collect::<Vec<f64>>()
        });
        let cr0_state = match (
            hat_diag.as_deref(),
            rows.root_n_clusters(),
            rows.cluster_codes(),
        ) {
            (Some(hat), Some(root_g), Some(codes)) => {
                StageCr0State::build("OlsStage", x, hat, root_g, codes, false)?
            }
            _ => None,
        };

        return Ok(OlsStage {
            inner: Arc::new(OlsStageInner {
                stage_id: StageIdentity::new(),
                fit_rows: rows.clone(),
                label,
                n_features: 2,
                param_names: stage_param_names(formula_spec.as_deref(), 2),
                coefficients: coeffs.into_boxed_slice(),
                coefficients_work: coeffs_work.into_boxed_slice(),
                coefficients_work_lo: coeffs_work_lo.into_boxed_slice(),
                coefficients_err: coeffs_err.into_boxed_slice(),
                exact_shift: shift_pair,
                residuals: residuals.into_boxed_slice(),
                factor: OlsStageFactor::BinaryTreatment {
                    intercept_col: j0,
                    treat_col: j1,
                    treat_flags: treat_flags.into_boxed_slice(),
                    n0,
                    n1,
                },
                cr0_state,
                formula_spec,
                encoding,
                vcov_hc0: OnceLock::new(),
            }),
        });
    }

    // Branch 3 & 4: equilibrated Cholesky fast path with automatic ColPivQR fallback.
    let exact_shift =
        intercept_col.and_then(|j0| select_exact_response_shift(y).map(|(s, ys)| (j0, s, ys)));
    let y_work = exact_shift.as_ref().map_or(y, |(_, _, ys)| ys.as_slice());

    let mut chol_result = None;
    if let Some((coeffs_work, xtx_inv, hat_opt)) =
        try_equilibrated_cholesky_ls(x, y_work, has_clusters)?
        && coeffs_work.iter().all(|v| v.is_finite())
        && hat_opt
            .as_ref()
            .is_none_or(|hat| hat.iter().all(|v| v.is_finite()))
    {
        chol_result = Some((coeffs_work, xtx_inv, hat_opt));
    }

    let (coefficients_work, factor, hat_diag, used_qr_fallback) = if let Some((
        coeffs_w,
        xtx_inv,
        hat_opt,
    )) = chol_result
    {
        (
            coeffs_w,
            OlsStageFactor::Cholesky {
                x: x.to_owned_mat(),
                xtx_inv,
            },
            hat_opt,
            false,
        )
    } else {
        #[cfg(test)]
        bump_solver_count(|c| c.qr_fallbacks += 1);
        let qr = ColPivQrSolver::factor(x, None)?;
        if qr.rank() < p {
            return Err(SoError::SingularMatrix(format!(
                "OlsModel::fit_stage requires a full-column-rank design matrix (rank {} < {p} columns)",
                qr.rank()
            )));
        }
        let coeffs_w = col_to_vec(qr.solve_ls(col_ref_from_slice(y_work))?.as_ref());
        let hat_opt = has_clusters.then(|| qr.hat_diag()).transpose()?;
        (
            coeffs_w,
            OlsStageFactor::Qr { qr: Box::new(qr) },
            hat_opt,
            true,
        )
    };

    let residuals = ols_work_residuals(
        x,
        y_work,
        &coefficients_work,
        used_qr_fallback,
        "OlsModel::fit_stage",
    )?;

    let mut coefficients = coefficients_work.clone();
    let shift_pair = match exact_shift {
        Some((j0, shift, _)) => {
            let ((j0_hi, _), _) = dd_add_with_err(shift, 0.0, coefficients_work[j0], 0.0)?;
            coefficients[j0] = j0_hi;
            Some((j0, shift))
        }
        None => None,
    };
    if !coefficients.iter().all(|v| v.is_finite()) {
        return Err(SoError::NumericalInstability(
            "OlsModel::fit_stage: non-finite coefficient".to_owned(),
        ));
    }

    let cr0_state = match (
        hat_diag.as_deref(),
        rows.root_n_clusters(),
        rows.cluster_codes(),
    ) {
        (Some(hat), Some(root_g), Some(codes)) => {
            StageCr0State::build("OlsStage", x, hat, root_g, codes, used_qr_fallback)?
        }
        _ => None,
    };

    Ok(OlsStage {
        inner: Arc::new(OlsStageInner {
            stage_id: StageIdentity::new(),
            fit_rows: rows.clone(),
            label,
            n_features: p,
            param_names: stage_param_names(formula_spec.as_deref(), p),
            coefficients: coefficients.into_boxed_slice(),
            coefficients_work: coefficients_work.into_boxed_slice(),
            coefficients_work_lo: vec![0.0_f64; p].into_boxed_slice(),
            coefficients_err: vec![0.0_f64; p].into_boxed_slice(),
            exact_shift: shift_pair,
            residuals: residuals.into_boxed_slice(),
            factor,
            cr0_state,
            formula_spec,
            encoding,
            vcov_hc0: OnceLock::new(),
        }),
    })
}

impl OlsModel {
    /// Fit a reusable full-column-rank OLS first-stage model on `(rows, x, y)` retaining its
    /// validated factorization for multi-stage predictions and first-order uncertainty pullbacks.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::SingularMatrix`], [`SoError::NonFiniteInput`], or
    /// [`SoError::NumericalInstability`] under the same full-rank rules as [`OlsModel::estimate`].
    pub fn fit_stage(
        rows: &Rows,
        x: MatRef<'_, f64>,
        y: &[f64],
        label: impl Into<String>,
    ) -> SoResult<OlsStage> {
        fit_ols_stage_core(rows, x, y, label.into(), None, None)
    }

    /// Fit a reusable full-column-rank OLS first-stage model from a raw-numeric two-sided
    /// Wilkinson–Rogers `formula` against `table` under [`MissingPolicy::Raise`].
    ///
    /// Retains the predictor column specification so [`OlsStage::predict_table`] checks only
    /// predictor columns at prediction time while response columns are checked separately at
    /// residual evaluation time.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::FormulaError`],
    /// [`SoError::UnsupportedOperation`], or propagates fitting errors from [`OlsModel::fit_stage`].
    pub fn fit_stage_formula(
        rows: &Rows,
        table: &TableView<'_>,
        formula: &str,
    ) -> SoResult<OlsStage> {
        let mat = materialize_stage_formula("OlsModel::fit_stage_formula", rows, table, formula)?;
        let label = format!("ols_stage({formula})");
        fit_ols_stage_core(
            &mat.kept_rows,
            mat.x.as_ref(),
            &mat.y,
            label,
            Some(mat.specs),
            Some(mat.encoding),
        )
    }

    /// Estimate a single full-column-rank OLS coefficient over design `columns` that may mix
    /// fixed observed predictors ([`DesignColumn::Fixed`]) and upstream generated columns
    /// ([`DesignColumn::Generated`]), propagating first-order upstream parameter uncertainty
    /// via the exact implicit-normal-equation row adjoint
    /// $\alpha_i^{(k)} = h_k e_i - \hat{\gamma}_k z_{W,i}$.
    ///
    /// Every generated column must match `rows` in both root sample identity and exact local
    /// row selection/order ([`Rows::same_selection`]).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `columns` is empty, `column_index >= columns.len()`,
    /// or any generated column has a mismatched root sample or local row selection/order;
    /// [`SoError::DimensionMismatch`] if any fixed column or `y` has length `!= rows.len()`;
    /// [`SoError::InsufficientObservations`] if `rows.len() <= columns.len()`;
    /// [`SoError::SingularMatrix`] if the materialized design $W$ is rank-deficient; or
    /// [`SoError::NonFiniteInput`] / [`SoError::NumericalInstability`] on numerical failures.
    pub fn estimate_columns(
        rows: &Rows,
        columns: &[DesignColumn<'_>],
        y: &[f64],
        column_index: usize,
        label: impl Into<String>,
    ) -> SoResult<Estimate> {
        let p = columns.len();
        if p == 0 {
            return Err(SoError::InvalidInput(
                "OlsModel::estimate_columns requires at least one design column".to_owned(),
            ));
        }
        let m = rows.len();
        if column_index >= p {
            return Err(SoError::InvalidInput(format!(
                "OlsModel::estimate_columns: column_index {column_index} out of bounds for {p} column(s)"
            )));
        }
        if y.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::estimate_columns y".to_owned(),
                expected: m,
                actual: y.len(),
            });
        }

        let mut gen_cols: Vec<(usize, &GeneratedColumn)> = Vec::new();
        let mut gen_indices: Vec<usize> = Vec::new();
        for (j, col) in columns.iter().enumerate() {
            match col {
                DesignColumn::Fixed(slice) => {
                    if slice.len() != m {
                        return Err(SoError::DimensionMismatch {
                            context: format!("OlsModel::estimate_columns fixed column {j}"),
                            expected: m,
                            actual: slice.len(),
                        });
                    }
                }
                DesignColumn::Generated(gen_col) => {
                    if !gen_col.rows().same_root(rows) {
                        return Err(SoError::InvalidInput(format!(
                            "OlsModel::estimate_columns: generated column {j} does not belong to the same root Sample"
                        )));
                    }
                    if !gen_col.rows().same_selection(rows) {
                        return Err(SoError::InvalidInput(format!(
                            "OlsModel::estimate_columns: generated column {j} row selection or order does not match regression rows"
                        )));
                    }
                    gen_cols.push((j, gen_col));
                    gen_indices.push(j);
                }
            }
        }

        let mut w = Mat::<f64>::zeros(m, p);
        for (j, col) in columns.iter().enumerate() {
            let slice = match col {
                DesignColumn::Fixed(s) => *s,
                DesignColumn::Generated(g) => g.values(),
            };
            for (i, &val) in slice.iter().enumerate() {
                w[(i, j)] = val;
            }
        }

        let need_h_diag = gen_cols
            .iter()
            .any(|(_, g)| g.values_lo().is_some() || g.err_bound() > 0.0);

        let label_str = label.into();
        let parts =
            solve_ols_local_parts(rows, w.as_ref(), y, column_index, &gen_indices, need_h_diag)?;

        let mut extra_err_bound = 0.0_f64;
        let mut upstreams = Vec::with_capacity(gen_cols.len());
        if let Some(ctx) = parts.ctx {
            const MAX_ORTHO_PERTURB: f64 = 1e-3;
            let mut eta_total = 0.0_f64;
            let mut adjoint = vec![0.0_f64; m];
            for (pos, (&(k, gen_col), &(h_col, h_k))) in
                gen_cols.iter().zip(ctx.h_entries.iter()).enumerate()
            {
                debug_assert_eq!(k, h_col);
                let gamma_k = ctx.coefficients[k];
                if !h_k.is_finite() || !gamma_k.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "OlsModel::estimate_columns: non-finite Stage-2 sensitivity factor for generated column {k}"
                    )));
                }
                for (i, ((&ei, &zi), slot)) in ctx
                    .residuals
                    .iter()
                    .zip(ctx.proj_target.iter())
                    .zip(adjoint.iter_mut())
                    .enumerate()
                {
                    let term_e = h_k * ei;
                    if !term_e.is_finite() || (h_k != 0.0 && ei != 0.0 && term_e == 0.0) {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsModel::estimate_columns: nonzero adjoint residual term not representable at index {i}, generated column {k}"
                        )));
                    }
                    let term_z = gamma_k * zi;
                    if !term_z.is_finite() || (gamma_k != 0.0 && zi != 0.0 && term_z == 0.0) {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsModel::estimate_columns: nonzero adjoint projection term not representable at index {i}, generated column {k}"
                        )));
                    }
                    let ai = term_e - term_z;
                    if !ai.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsModel::estimate_columns: non-finite row adjoint at index {i}, generated column {k}"
                        )));
                    }
                    *slot = ai;
                }

                // When a generated predictor carries low-order limbs or a scalar error bound,
                // accumulate the total whitened spectral perturbation
                //   eta_total = sum_k ||Delta w_k||_2 * sqrt(((W^T W)^{-1})_{kk}) <= 1e-3
                // (aligned with so-infer's 1e-3 relative SE contract) and propagate the
                // nonlinear-inflated scalar bound into Estimate.
                let col_lo = gen_col.values_lo();
                let col_err = gen_col.err_bound();
                if col_lo.is_some() || col_err > 0.0 {
                    let h_kk = ctx.h_diag_entries.get(pos).map_or(f64::NAN, |&(_, v)| v);
                    let mut pert_acc = L2NormAccumulator::new();
                    let mut delta_k = 0.0_f64;
                    for (i, &ai) in adjoint.iter().enumerate() {
                        let lo_abs = col_lo.map_or(0.0, |s| s[i].abs());
                        let dp = lo_abs + col_err;
                        if !dp.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "OlsModel::estimate_columns: predictor precision bound overflowed at index {i}, generated column {k}"
                            )));
                        }
                        if dp > 0.0 {
                            pert_acc.add(dp);
                        }
                        delta_k += ai.abs() * dp;
                    }
                    let pert_norm = pert_acc.finish();
                    let eta_k = pert_norm * h_kk.max(0.0).sqrt();
                    eta_total += eta_k;
                    if !h_kk.is_finite()
                        || h_kk < 0.0
                        || !eta_k.is_finite()
                        || !eta_total.is_finite()
                        || eta_total > MAX_ORTHO_PERTURB
                    {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsModel::estimate_columns: generated column {k} carries low-order precision loss (total whitened perturbation {eta_total:.3e} > {MAX_ORTHO_PERTURB:.0e}) that cannot be represented in f64 Stage-2 OLS; center large-offset predictors before Stage 2"
                        )));
                    }
                    extra_err_bound += delta_k;
                    if !extra_err_bound.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsModel::estimate_columns: Stage-2 scalar error bound overflowed for generated column {k}"
                        )));
                    }
                }

                upstreams.push(gen_col.pullback(&adjoint)?);
            }
            if eta_total > 0.0 {
                let denom = (1.0 - eta_total) * (1.0 - eta_total);
                extra_err_bound /= denom;
                if !extra_err_bound.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "OlsModel::estimate_columns: nonlinear-adjusted Stage-2 scalar error bound overflowed"
                            .to_owned(),
                    ));
                }
            }
        }

        let total_err = parts.beta_err + extra_err_bound;
        if !total_err.is_finite() {
            return Err(SoError::NumericalInstability(
                "OlsModel::estimate_columns: scalar error bound overflowed".to_owned(),
            ));
        }
        let mut total_est = Estimate::from_contributions_two_part(
            rows,
            parts.beta_hi,
            parts.beta_lo,
            total_err,
            &parts.signed,
            &label_str,
        )?;
        match parts.cr0 {
            Cr0Estimability::Estimable => {}
            Cr0Estimability::StructuralDependence(reason) => {
                total_est = total_est.with_cr0_restriction(reason, 1)?;
            }
            Cr0Estimability::NumericalUncertainty(reason) => {
                total_est = total_est.with_cr0_numerical_uncertainty(reason)?;
            }
        }
        for upstream in &upstreams {
            total_est = total_est.try_add_upstream(upstream)?;
        }

        Ok(total_est)
    }
}

// ============================================================================
// Phase 2C: Canonical Bernoulli Logit Stage-1 Provider (`LogitStage`)
// ============================================================================

/// Compute $\sigma_{\min}(A / \sqrt{m})$ for a full-rank `ColPivQrSolver` in $O(p^3)$ flops
/// via the largest eigenvalue of $(A^\top A)^{-1} = R^{-1} R^{-\top}$ (avoiding cancellation
/// in $R^\top R$ and avoiding $O(m p^2)$ thin SVDs on the Newton hot path).
fn sigma_min_from_full_rank_qr(qr: &ColPivQrSolver, m: usize) -> SoResult<f64> {
    let pinv = match qr.xtx_pinv() {
        Ok(mat) => mat,
        Err(SoError::NumericalInstability(_)) => return Ok(0.0),
        Err(err) => return Err(err),
    };
    let eig = SymEigSolver::factor(pinv.as_ref())?;
    let lambda_max = eig.eigenvalues().last().copied().unwrap_or(0.0);
    if !lambda_max.is_finite() || lambda_max <= 0.0 {
        return Ok(0.0);
    }
    let denom = (m as f64) * lambda_max;
    if !denom.is_finite() || denom <= 0.0 {
        return Ok(0.0);
    }
    Ok(1.0 / denom.sqrt())
}

/// Exact fallback $\sigma_{\min}(A / \sqrt{m})$ via thin SVD, invoked ONLY when weighted QR
/// drops rank on an error path to distinguish Fisher separation from structural rank drop.
fn sigma_min_fallback_svd(a: MatRef<'_, f64>) -> f64 {
    let m = a.nrows();
    let p = a.ncols();
    let inv_sqrt_m = 1.0 / (m as f64).sqrt();
    let scaled = Mat::from_fn(m, p, |i, j| a[(i, j)] * inv_sqrt_m);
    let Ok(svd) = SvdSolver::factor_thin(scaled.as_ref()) else {
        return 0.0;
    };
    let s = svd.singular_values();
    if s.len() < p { 0.0 } else { s[p - 1] }
}

struct LogitStageInner {
    stage_id: StageIdentity,
    fit_rows: Rows,
    label: String,
    n_features: usize,
    param_names: Vec<String>,
    coefficients: Box<[f64]>,
    col_rms: Box<[f64]>,
    beta_eq: Box<[f64]>,
    qr_wx: ColPivQrSolver,
    pearson_resid: Box<[f64]>,
    cr0_state: Option<StageCr0State>,
    formula_spec: Option<Vec<StageColumnSpec>>,
    encoding: Option<FormulaEncoding>,
    vcov_hc0: OnceLock<SoResult<Mat<f64>>>,
}

impl LogitStageInner {
    fn vcov_hc0(&self) -> SoResult<MatRef<'_, f64>> {
        self.vcov_hc0
            .get_or_init(|| {
                let p = self.n_features;
                let mut cols = Vec::with_capacity(p);
                let mut e = vec![0.0_f64; p];
                for j in 0..p {
                    e.fill(0.0);
                    e[j] = 1.0;
                    let g_eq = self.equilibrate_contrast(&e, "LogitStage::vcov_hc0")?;
                    cols.push(self.scaled_contrast_contributions(&g_eq, "LogitStage::vcov_hc0")?);
                }
                hc0_vcov_from_stage_contribs(&cols)
            })
            .as_ref()
            .map(Mat::as_ref)
            .map_err(Clone::clone)
    }
    /// Map raw parameter contrast $c \in \mathbb{R}^p$ to equilibrated coordinates
    /// $g_{\text{eq}} = D_{\text{rms}}^{-1} c$ checking overflow/underflow.
    fn equilibrate_contrast(&self, c: &[f64], caller: &str) -> SoResult<Vec<f64>> {
        let mut g_eq = Vec::with_capacity(self.n_features);
        for (j, (&cj, &rms)) in c.iter().zip(self.col_rms.iter()).enumerate() {
            if cj == 0.0 {
                g_eq.push(0.0);
                continue;
            }
            let scaled = cj / rms;
            if !scaled.is_finite() || scaled == 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "{caller}: contrast equilibration not representable at index {j}"
                )));
            }
            g_eq.push(scaled);
        }
        Ok(g_eq)
    }

    /// Compute two-part scalar center `(val_hi, val_lo, val_err)` for $c^\top \hat{\beta}$ via
    /// FMA + `dd_add_with_err`. Reduces identically to `(coefficients[j], 0.0, 0.0)` for $c = e_j$.
    fn contrast_center(&self, c: &[f64], caller: &str) -> SoResult<(f64, f64, f64)> {
        let mut acc_hi = 0.0_f64;
        let mut acc_lo = 0.0_f64;
        let mut val_err = 0.0_f64;
        for (j, (&cj, &bj)) in c.iter().zip(self.coefficients.iter()).enumerate() {
            if cj == 0.0 || bj == 0.0 {
                continue;
            }
            let p_hi = cj * bj;
            let p_lo = cj.mul_add(bj, -p_hi);
            if !p_hi.is_finite() || !p_lo.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "{caller}: non-finite contrast product at index {j}"
                )));
            }
            let ((n_hi, n_lo), e_a) = dd_add_with_err(acc_hi, acc_lo, p_hi, p_lo)?;
            acc_hi = n_hi;
            acc_lo = n_lo;
            val_err += e_a;
        }
        if !acc_hi.is_finite() || !acc_lo.is_finite() || !val_err.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "{caller}: non-finite contrast center"
            )));
        }
        Ok((acc_hi, acc_lo, val_err))
    }

    /// Project equilibrated contrast `g_scaled = D^{-1} c` via weighted QR into active-row
    /// signed contributions $\widetilde{q}_k r_k^{\text{Pearson}}$.
    fn scaled_contrast_contributions(&self, g_scaled: &[f64], caller: &str) -> SoResult<Vec<f64>> {
        let q_tilde = self.qr_wx.solve_x_xtx_inv_contrast(g_scaled)?;
        let m = self.pearson_resid.len();
        let mut signed = Vec::with_capacity(m);
        for (k, (&qk, &rk)) in q_tilde.iter().zip(self.pearson_resid.iter()).enumerate() {
            signed.push(checked_contrib_product(qk, rk, caller, k)?);
        }
        Ok(signed)
    }

    /// Project an equilibrated parameter contrast `g_scaled = D^{-1} g` ($p_1$-vector) onto
    /// root-aligned Stage-1 signed contributions via weighted QR without forming normal equations:
    /// $\widetilde{q} = W_F^{1/2}\check{X}_F(\check{X}_F^\top W_F \check{X}_F)^{-1} g_{\text{scaled}}$,
    /// $c_k^{\text{upstream}} = \widetilde{q}_k r_k^{\text{Pearson}}$.
    fn pullback_scaled_contrast(&self, g_scaled: &[f64]) -> SoResult<Estimate> {
        let signed = self.scaled_contrast_contributions(g_scaled, "LogitStage::pullback")?;
        let est =
            Estimate::from_upstream_pullback(&self.fit_rows, &self.stage_id, &signed, &self.label)?;
        attach_stage_cr0_restriction(est, self.cr0_state.as_ref(), g_scaled)
    }

    fn estimate_contrast_labeled(
        &self,
        c: &[f64],
        center: (f64, f64, f64),
        estimate_label: String,
        caller: &str,
    ) -> SoResult<Estimate> {
        let g_eq = self.equilibrate_contrast(c, caller)?;
        let signed = self.scaled_contrast_contributions(&g_eq, caller)?;
        let est = Estimate::from_stage_contributions_two_part(
            &self.fit_rows,
            &self.stage_id,
            &self.label,
            center.0,
            center.1,
            center.2,
            &signed,
            estimate_label,
        )?;
        attach_stage_cr0_restriction(est, self.cr0_state.as_ref(), &g_eq)
    }

    fn batch_se_equilibrated(
        &self,
        g_eq_mat: MatRef<'_, f64>,
        vcov: BatchTileVcov,
        n_clusters: usize,
        caller: &str,
    ) -> SoResult<Vec<f64>> {
        qr_batch_se(
            &self.qr_wx,
            g_eq_mat,
            &self.pearson_resid,
            &self.fit_rows,
            vcov,
            n_clusters,
            caller,
        )
    }
}

struct LogitPullback {
    stage: Arc<LogitStageInner>,
    /// Evaluation design already scaled by Stage-1 column RMS: $X_{E,\text{eq}}^* = X_E^* D^{-1}$.
    x_eval_eq: Mat<f64>,
    /// Cancellation-free logistic derivatives $v_j = e^{-|\eta_{E,j}^*|} / (1 + e^{-|\eta_{E,j}^*|})^2$.
    v_eval: Box<[f64]>,
}

impl UpstreamPullback for LogitPullback {
    fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate> {
        #[cfg(test)]
        bump_logit_solver_count(|c| c.pullbacks += 1);

        let m_eval = self.x_eval_eq.nrows();
        let p = self.x_eval_eq.ncols();
        if adjoint.len() != m_eval {
            return Err(SoError::DimensionMismatch {
                context: "LogitStage::pullback adjoint".to_owned(),
                expected: m_eval,
                actual: adjoint.len(),
            });
        }

        let mut av_vec = vec![0.0_f64; m_eval];
        for (j, ((&aj, &vj), av_slot)) in adjoint
            .iter()
            .zip(self.v_eval.iter())
            .zip(av_vec.iter_mut())
            .enumerate()
        {
            if !aj.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "adjoint".to_owned(),
                    index: j,
                });
            }
            if aj == 0.0 {
                continue;
            }
            if !vj.is_finite() || vj == 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "LogitStage::pullback: logistic derivative underflowed to zero for nonzero adjoint at local index {j}"
                )));
            }
            let av = aj * vj;
            if !av.is_finite() || av == 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "LogitStage::pullback: nonzero adjoint-derivative product not representable at local index {j}"
                )));
            }
            *av_slot = av;
        }

        let mut g_scaled = vec![0.0_f64; p];
        compensated_gemv_t_into(0.0, &mut g_scaled, 1.0, self.x_eval_eq.as_ref(), &av_vec)?;

        self.stage.pullback_scaled_contrast(&g_scaled)
    }
}

/// Fitted full-column-rank unpenalized canonical Bernoulli logistic regression Stage-1 model
/// retaining its equilibrated weighted QR factorization for zero-refit predictions (including
/// deterministic counterfactual designs) and first-order uncertainty pullbacks into downstream
/// estimators (`so-stats::mean_generated`, `so-stats::residual_mean_estimate`,
/// `OlsModel::estimate_columns`).
///
/// Cloning is $O(1)$ (`Arc` handle) and preserves the same [`StageIdentity`] across downstream
/// branches so shared upstream provenance is deduplicated in [`so_infer::Explanation`] while
/// all numerical upstream contribution paths are accumulated.
#[derive(Clone)]
pub struct LogitStage {
    inner: Arc<LogitStageInner>,
}

impl fmt::Debug for LogitStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LogitStage")
            .field("label", &self.label())
            .field("n_fit", &self.inner.fit_rows.len())
            .field("n_features", &self.inner.n_features)
            .finish()
    }
}

impl LogitStage {
    /// Return the validated fitting row selection $F$ attached to this stage.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> &Rows {
        &self.inner.fit_rows
    }

    /// Return the fitted unpenalized logistic regression coefficient vector $\hat{\beta} \in \mathbb{R}^p$.
    #[inline]
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.inner.coefficients
    }

    /// Return the number of predictor columns $p$ in the Stage-1 design matrix.
    #[inline]
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.inner.n_features
    }

    /// Return the descriptive label of this upstream stage.
    #[inline]
    #[must_use]
    pub fn label(&self) -> &str {
        &self.inner.label
    }

    /// Return `true` if `self` and `other` refer to the exact same fitted upstream stage.
    #[inline]
    #[must_use]
    pub fn same_stage(&self, other: &Self) -> bool {
        self.inner.stage_id.same_stage(&other.inner.stage_id)
    }

    /// Return the ordered raw predictor column names required by [`Self::predict_table`] when
    /// fitted via [`LogitModel::fit_stage_formula`], or `None` when fitted from raw arrays via
    /// [`LogitModel::fit_stage`].
    #[must_use]
    pub fn predictor_columns(&self) -> Option<Vec<&str>> {
        extract_predictor_columns(self.inner.formula_spec.as_deref())
    }

    /// Extract a composable first-order [`Estimate`] for the `col_index`-th fitted log-odds
    /// coefficient $\hat{\beta}_j$ from this already-fitted canonical Bernoulli Logit stage
    /// with zero refitting and exact M-estimation Fisher-sandwich influence contributions.
    ///
    /// For linear combinations of log-odds coefficients from the **same** stage under CR0,
    /// prefer [`Self::estimate_contrast`] so direction-wise CR0 identifiability is verified
    /// directly on $c_1 - c_2$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `col_index >= self.n_features()`, or
    /// [`SoError::NumericalInstability`] if equilibration or projection overflows or underflows.
    pub fn estimate_coef(&self, col_index: usize) -> SoResult<Estimate> {
        let p = self.inner.n_features;
        if col_index >= p {
            return Err(SoError::InvalidInput(format!(
                "LogitStage::estimate_coef: col_index {col_index} out of bounds for {p} feature(s)"
            )));
        }
        let center = (self.inner.coefficients[col_index], 0.0, 0.0);
        let mut c = vec![0.0_f64; p];
        c[col_index] = 1.0;
        let est_label = format!("{}[{col_index}]", self.inner.label);
        self.inner
            .estimate_contrast_labeled(&c, center, est_label, "LogitStage::estimate_coef")
    }

    /// Extract a composable first-order [`Estimate`] for the named formula term `term`
    /// (including `"(Intercept)"`) on the log-odds scale from a formula-fitted stage with zero
    /// refitting.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if this stage was not fitted via
    /// [`LogitModel::fit_stage_formula`], if `term` is missing or ambiguous, or
    /// [`SoError::NumericalInstability`] if equilibration or projection overflows or underflows.
    pub fn estimate_term(&self, term: &str) -> SoResult<Estimate> {
        let col_index = resolve_stage_term_index(
            "LogitStage::estimate_term",
            self.inner.formula_spec.as_deref(),
            term,
        )?;
        let p = self.inner.n_features;
        let center = (self.inner.coefficients[col_index], 0.0, 0.0);
        let mut c = vec![0.0_f64; p];
        c[col_index] = 1.0;
        let est_label = format!("{}[{term}]", self.inner.label);
        self.inner
            .estimate_contrast_labeled(&c, center, est_label, "LogitStage::estimate_term")
    }

    /// Extract a composable first-order [`Estimate`] for an arbitrary deterministic linear
    /// contrast $c^\top \hat{\beta}$ on the log-odds scale from this already-fitted stage
    /// with zero refitting and exact direction-wise CR0 checking.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `contrast.len() != self.n_features()`,
    /// [`SoError::NonFiniteInput`] if any entry of `contrast` is non-finite, or
    /// [`SoError::NumericalInstability`] if equilibration or projection overflows or underflows.
    pub fn estimate_contrast(&self, contrast: &[f64]) -> SoResult<Estimate> {
        validate_contrast_slice(
            "LogitStage::estimate_contrast",
            contrast,
            self.inner.n_features,
        )?;
        let center = self
            .inner
            .contrast_center(contrast, "LogitStage::estimate_contrast")?;
        let est_label = format!("contrast({})", self.inner.label);
        self.inner.estimate_contrast_labeled(
            contrast,
            center,
            est_label,
            "LogitStage::estimate_contrast",
        )
    }

    /// Evaluate pointwise [`Inference`] (`Hc0`, `Cr0`, `Hac`, or `DriscollKraay`) for all $K$
    /// log-odds contrast columns in `contrasts` ($p \times K$). Uses multi-RHS weighted QR
    /// projections without allocating $O(N)$ root contribution vectors for `Hc0`/`Cr0`, and
    /// routes `Hac`/`DriscollKraay` directly through [`Self::estimate_contrast`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `contrasts.nrows() != self.n_features()`,
    /// [`SoError::NonFiniteInput`] on non-finite contrasts or `req.null`,
    /// [`SoError::InvalidInput`] on invalid `req.alpha` or missing CR0 cluster metadata,
    /// [`SoError::InsufficientObservations`] if CR0 has `< 2` active clusters or any contrast
    /// fails leave-one-cluster-out identifiability, or [`SoError::NumericalInstability`] on
    /// equilibration, projection, precision, or CR0 rank-ambiguity failure.
    pub fn infer_contrasts(
        &self,
        contrasts: MatRef<'_, f64>,
        req: &InferenceRequest,
    ) -> SoResult<Vec<Inference>> {
        let p = self.inner.n_features;
        let k_total = contrasts.ncols();
        validate_contrast_matrix("LogitStage::infer_contrasts", contrasts, p)?;
        let _ = finish_inference_from_se(0.0, 0.0, 0.0, 0.0, req, Vec::new(), Vec::new())?;

        let tile_vcov = match req.vcov {
            InferenceVcov::Hc0 => BatchTileVcov::Hc0,
            InferenceVcov::Cr0 => BatchTileVcov::Cr0,
            InferenceVcov::Hac(_) | InferenceVcov::DriscollKraay(_) => {
                if k_total == 0 {
                    let zeros = vec![0.0_f64; p];
                    let _ = self.estimate_contrast(&zeros)?.infer(req)?;
                    return Ok(Vec::new());
                }
                let mut col_buf = vec![0.0_f64; p];
                let mut out = Vec::with_capacity(k_total);
                for k in 0..k_total {
                    for (j, slot) in col_buf.iter_mut().enumerate() {
                        *slot = contrasts[(j, k)];
                    }
                    out.push(self.estimate_contrast(&col_buf)?.infer(req)?);
                }
                return Ok(out);
            }
        };

        let mut g_eq_mat = Mat::<f64>::zeros(p, k_total);
        let mut centers = Vec::with_capacity(k_total);
        let mut col_buf = vec![0.0_f64; p];
        for k in 0..k_total {
            for (j, slot) in col_buf.iter_mut().enumerate() {
                *slot = contrasts[(j, k)];
            }
            let g_eq = self
                .inner
                .equilibrate_contrast(&col_buf, "LogitStage::infer_contrasts")?;
            for (j, &val) in g_eq.iter().enumerate() {
                g_eq_mat[(j, k)] = val;
            }
            centers.push(
                self.inner
                    .contrast_center(&col_buf, "LogitStage::infer_contrasts")?,
            );
        }

        let n_clusters = if tile_vcov == BatchTileVcov::Cr0 {
            let g = validate_batch_cr0_design(&self.inner.fit_rows, &self.inner.label)?;
            check_batch_cr0_contrasts(
                self.inner.cr0_state.as_ref(),
                &self.inner.label,
                g_eq_mat.as_ref(),
            )?;
            g
        } else {
            0
        };
        if k_total == 0 {
            return Ok(Vec::new());
        }

        let ses = self.inner.batch_se_equilibrated(
            g_eq_mat.as_ref(),
            tile_vcov,
            n_clusters,
            "LogitStage::infer_contrasts",
        )?;

        let mut out = Vec::with_capacity(k_total);
        for (&(hi, lo, err), &se) in centers.iter().zip(ses.iter()) {
            out.push(finish_inference_from_se(
                hi,
                lo,
                err,
                se,
                req,
                Vec::new(),
                Vec::new(),
            )?);
        }
        Ok(out)
    }

    /// Evaluate pointwise [`Inference`] (`Hc0`, `Cr0`, `Hac`, or `DriscollKraay`) for all $p$
    /// fitted log-odds coefficients $\hat{\beta}_0, \dots, \hat{\beta}_{p-1}$ with zero refitting.
    ///
    /// # Errors
    ///
    /// Propagates the exact validation, CR0, and numerical errors of [`Self::infer_contrasts`].
    pub fn infer_coefs(&self, req: &InferenceRequest) -> SoResult<Vec<Inference>> {
        let p = self.inner.n_features;
        let mut eye = Mat::<f64>::zeros(p, p);
        for j in 0..p {
            eye[(j, j)] = 1.0;
        }
        self.infer_contrasts(eye.as_ref(), req)
    }

    /// Generate predicted probabilities $p_j = \sigma((x_{E,j}^*)^\top \hat{\beta})$ on
    /// `eval_rows` for any fixed (observed or counterfactual) design matrix `x_eval` aligned
    /// to `eval_rows`, bound to this stage's weighted QR first-order pullback.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `eval_rows` belongs to a different root sample,
    /// [`SoError::DimensionMismatch`] if `x_eval.nrows() != eval_rows.len()` or
    /// `x_eval.ncols() != self.n_features()`, [`SoError::NonFiniteInput`] if `x_eval` has
    /// non-finite entries, or [`SoError::NumericalInstability`] if covariate equilibration
    /// or linear predictor evaluation overflows or underflows non-representably.
    pub fn predict(&self, eval_rows: &Rows, x_eval: MatRef<'_, f64>) -> SoResult<GeneratedColumn> {
        if !self.inner.fit_rows.same_root(eval_rows) {
            return Err(SoError::InvalidInput(
                "LogitStage::predict: eval_rows do not belong to the same root Sample as the fitted stage"
                    .to_owned(),
            ));
        }
        let m_eval = eval_rows.len();
        let p = self.inner.n_features;
        if x_eval.nrows() != m_eval {
            return Err(SoError::DimensionMismatch {
                context: "LogitStage::predict x_eval rows".to_owned(),
                expected: m_eval,
                actual: x_eval.nrows(),
            });
        }
        if x_eval.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "LogitStage::predict x_eval cols".to_owned(),
                expected: p,
                actual: x_eval.ncols(),
            });
        }
        validate_finite_mat("x_eval", x_eval)?;

        let mut x_eval_eq = Mat::<f64>::zeros(m_eval, p);
        for l in 0..p {
            let rms_l = self.inner.col_rms[l];
            for j in 0..m_eval {
                let raw = x_eval[(j, l)];
                if raw == 0.0 {
                    continue;
                }
                let scaled = raw / rms_l;
                if !scaled.is_finite() || scaled == 0.0 {
                    return Err(SoError::NumericalInstability(format!(
                        "LogitStage::predict: covariate equilibration not representable at local index {j}, col {l}"
                    )));
                }
                x_eval_eq[(j, l)] = scaled;
            }
        }
        let mut eta_vec = vec![0.0_f64; m_eval];
        compensated_gemv_underflow_zero(x_eval_eq.as_ref(), &self.inner.beta_eq, &mut eta_vec)?;

        let mut preds = Vec::with_capacity(m_eval);
        let mut v_eval = Vec::with_capacity(m_eval);
        for (j, &eta) in eta_vec.iter().enumerate() {
            if !eta.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "LogitStage::predict: non-finite linear predictor at local index {j}"
                )));
            }
            let p_j = expit(eta);
            let em = (-eta.abs()).exp();
            let one_p = 1.0 + em;
            let v_j = em / (one_p * one_p);
            if !p_j.is_finite() || !v_j.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "LogitStage::predict: non-finite predicted probability or derivative at local index {j}"
                )));
            }
            preds.push(p_j);
            v_eval.push(v_j);
        }

        let pullback = Arc::new(LogitPullback {
            stage: Arc::clone(&self.inner),
            x_eval_eq,
            v_eval: v_eval.into_boxed_slice(),
        });
        let pred_label = format!("pred({})", self.inner.label);
        GeneratedColumn::new(eval_rows.clone(), preds, pred_label, pullback)
    }

    /// Generate predicted probabilities from a [`TableView`] aligned to `eval_rows` for a stage
    /// fitted via [`LogitModel::fit_stage_formula`], supporting both observed and deterministic
    /// counterfactual tables while checking only required predictor columns at prediction time.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if this stage was not fitted from a formula, if
    /// `eval_rows` belongs to another root, or if a required predictor column is missing;
    /// [`SoError::DimensionMismatch`] if `table.nrows() != eval_rows.len()`;
    /// [`SoError::UnsupportedOperation`] if a predictor column is categorical; or
    /// [`SoError::NonFiniteInput`] / [`SoError::NumericalInstability`] on invalid values.
    pub fn predict_table(
        &self,
        eval_rows: &Rows,
        table: &TableView<'_>,
    ) -> SoResult<GeneratedColumn> {
        let Some(ref specs) = self.inner.formula_spec else {
            return Err(SoError::InvalidInput(
                "LogitStage::predict_table requires a LogitStage fitted via LogitModel::fit_stage_formula"
                    .to_owned(),
            ));
        };
        let x_eval = extract_stage_table_design(
            "LogitStage::predict_table",
            specs,
            &self.inner.fit_rows,
            eval_rows,
            table,
        )?;
        self.predict(eval_rows, x_eval.as_ref())
    }
}

/// Compensated $y = A x$ that maps bounded subnormal underflow (`< 2^-1075`) to `0.0`
/// while preserving overflow and non-finite errors.
fn compensated_gemv_underflow_zero(a: MatRef<'_, f64>, x: &[f64], out: &mut [f64]) -> SoResult<()> {
    match compensated_gemv_into(0.0, out, 1.0, a, x) {
        Ok(()) => Ok(()),
        Err(SoError::NumericalInstability(_))
            if mat_max_abs(a)? <= 1e100 && inf_norm(x) <= 1e100 =>
        {
            let m = a.nrows();
            let p = a.ncols();
            let mut row_buf = vec![0.0_f64; p];
            for (i, slot) in out.iter_mut().enumerate().take(m) {
                for (j, r_slot) in row_buf.iter_mut().enumerate() {
                    *r_slot = a[(i, j)];
                }
                *slot = match compensated_dot(&row_buf, x) {
                    Ok(v) => v,
                    Err(SoError::NumericalInstability(_)) => 0.0,
                    Err(err) => return Err(err),
                };
            }
            Ok(())
        }
        Err(err) => Err(err),
    }
}

/// Compensated $y = A^\top x$ that maps bounded subnormal underflow (`< 2^-1075`) to `0.0`
/// while preserving overflow and non-finite errors.
fn compensated_gemv_t_underflow_zero(
    a: MatRef<'_, f64>,
    x: &[f64],
    out: &mut [f64],
) -> SoResult<()> {
    match compensated_gemv_t_into(0.0, out, 1.0, a, x) {
        Ok(()) => Ok(()),
        Err(SoError::NumericalInstability(_))
            if mat_max_abs(a)? <= 1e100 && inf_norm(x) <= 1e100 =>
        {
            let m = a.nrows();
            let p = a.ncols();
            let mut col_buf = vec![0.0_f64; m];
            for (j, slot) in out.iter_mut().enumerate().take(p) {
                let col_view = a.col(j).map_err(so_linalg::map_error)?;
                let col_slice = match col_view.try_as_col_major_slice() {
                    Some(s) => s,
                    None => {
                        for (i, c_slot) in col_buf.iter_mut().enumerate() {
                            *c_slot = a[(i, j)];
                        }
                        &col_buf
                    }
                };
                *slot = match compensated_dot(col_slice, x) {
                    Ok(v) => v,
                    Err(SoError::NumericalInstability(_)) => 0.0,
                    Err(err) => return Err(err),
                };
            }
            Ok(())
        }
        Err(err) => Err(err),
    }
}

#[cfg(test)]
pub(crate) fn fit_logit_stage_with_max_iter(
    rows: &Rows,
    x: MatRef<'_, f64>,
    y: &[f64],
    label: String,
    max_iter: usize,
) -> SoResult<LogitStage> {
    fit_logit_stage_core(rows, x, y, label, None, None, max_iter)
}

impl HypothesisTarget for LogitStage {
    fn param_names(&self) -> &[String] {
        &self.inner.param_names
    }

    fn params(&self) -> &[f64] {
        &self.inner.coefficients
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        self.inner.vcov_hc0()
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::HC0
    }

    fn weight_kind(&self) -> WeightKind {
        WeightKind::Uniform
    }

    fn residual_df(&self) -> Option<f64> {
        let df = self
            .inner
            .fit_rows
            .len()
            .saturating_sub(self.inner.n_features) as f64;
        (df > 0.0).then_some(df)
    }

    fn is_full_rank(&self) -> bool {
        true
    }
}

impl SingleIndexPredictor for LogitStage {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        match scale {
            PredictScale::Link => Ok(eta),
            PredictScale::Response => Ok(eta.expit()),
        }
    }

    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        self.inner.encoding.as_ref()
    }
}

impl ComposablePostStage for LogitStage {
    fn stage_identity(&self) -> &StageIdentity {
        &self.inner.stage_id
    }

    fn training_rows(&self) -> &Rows {
        &self.inner.fit_rows
    }

    fn pullback_param_gradient(&self, j_theta: &[f64]) -> SoResult<Estimate> {
        validate_contrast_slice(
            "LogitStage::pullback_param_gradient",
            j_theta,
            self.inner.n_features,
        )?;
        let g_eq = self
            .inner
            .equilibrate_contrast(j_theta, "LogitStage::pullback_param_gradient")?;
        self.inner.pullback_scaled_contrast(&g_eq)
    }
}

fn fit_logit_stage_core(
    rows: &Rows,
    x: MatRef<'_, f64>,
    y: &[f64],
    label: String,
    formula_spec: Option<Vec<StageColumnSpec>>,
    encoding: Option<FormulaEncoding>,
    max_iter: usize,
) -> SoResult<LogitStage> {
    const GRAD_TOL: f64 = 1e-11;
    const STEP_TOL: f64 = 1e-9;
    const SEP_RATIO_TOL: f64 = 1e-6;
    const MAX_BETA_EQ: f64 = 50.0;
    const ARMIJO_C1: f64 = 1e-4;
    const ARMIJO_MAX_HALVINGS: usize = 35;

    #[cfg(test)]
    bump_logit_solver_count(|c| c.stage_fits += 1);

    let (m, p) = validate_xy("LogitModel::fit_stage", x, y)?;
    if m != rows.len() {
        return Err(SoError::DimensionMismatch {
            context: "LogitModel::fit_stage rows".to_owned(),
            expected: rows.len(),
            actual: m,
        });
    }
    if m <= p {
        return Err(SoError::InsufficientObservations {
            context: "LogitModel::fit_stage residual degrees of freedom".to_owned(),
            required: p + 1,
            actual: m,
        });
    }

    let mut n_ones = 0usize;
    let mut sgn = Vec::with_capacity(m);
    for (idx, &yi) in y.iter().enumerate() {
        if yi == 0.0 {
            sgn.push(-1.0_f64);
        } else if yi == 1.0 {
            n_ones += 1;
            sgn.push(1.0_f64);
        } else {
            return Err(SoError::InvalidInput(format!(
                "LogitModel::fit_stage requires binary response y in {{0, 1}}, got {yi} at index {idx}"
            )));
        }
    }
    if n_ones == 0 || n_ones == m {
        return Err(SoError::InvalidInput(
            "LogitModel::fit_stage: fitting sample has constant binary response (all 0 or all 1)"
                .to_owned(),
        ));
    }

    // Overflow-safe RMS column equilibration: ||x_eq[:, j]||_2 == sqrt(m).
    let sqrt_m = (m as f64).sqrt();
    let mut col_rms = vec![0.0_f64; p];
    let mut x_eq = Mat::<f64>::zeros(m, p);
    let mut col_buf = vec![0.0_f64; m];
    for j in 0..p {
        let mut max_abs = 0.0_f64;
        for i in 0..m {
            max_abs = max_abs.max(x[(i, j)].abs());
        }
        if max_abs == 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "LogitModel::fit_stage: design column {j} is identically zero"
            )));
        }
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = x[(i, j)] / max_abs;
        }
        let snorm = l2_norm(&col_buf);
        let rms_ratio = snorm / sqrt_m;
        let rms = max_abs * rms_ratio;
        if !snorm.is_finite()
            || !rms_ratio.is_finite()
            || rms_ratio == 0.0
            || !rms.is_finite()
            || rms == 0.0
        {
            return Err(SoError::NumericalInstability(format!(
                "LogitModel::fit_stage: column RMS equilibration failed at column {j}"
            )));
        }
        col_rms[j] = rms;
        for (i, &scaled_i) in col_buf.iter().enumerate() {
            x_eq[(i, j)] = scaled_i / rms_ratio;
        }
    }

    // Unweighted full-column-rank check & baseline smallest singular value sigma_0 = sigma_min(X_eq / sqrt(m)).
    let qr_x0 = ColPivQrSolver::factor(x_eq.as_ref(), None)?;
    if qr_x0.rank() < p {
        return Err(SoError::SingularMatrix(format!(
            "LogitModel::fit_stage requires a full-column-rank design matrix (rank {} < {p} columns)",
            qr_x0.rank()
        )));
    }
    let sigma_0 = sigma_min_from_full_rank_qr(&qr_x0, m)?;
    let raw_rank_floor = (m.max(p) as f64) * f64::EPSILON;
    if !sigma_0.is_finite() || sigma_0 <= raw_rank_floor {
        return Err(SoError::SingularMatrix(format!(
            "LogitModel::fit_stage: unweighted design matrix is numerically rank-deficient (sigma_0={sigma_0:.3e})"
        )));
    }

    let mut beta_eq = vec![0.0_f64; p];
    let mut eta = vec![0.0_f64; m];
    let mut nll = (m as f64) * std::f64::consts::LN_2; // sum_i softplus(0) == m * ln(2)

    let mut raw_resid = vec![0.0_f64; m];
    let mut sqrt_w = vec![0.0_f64; m];
    let mut score_eq = vec![0.0_f64; p];
    let mut wx_eq = Mat::<f64>::zeros(m, p);
    let mut beta_try = vec![0.0_f64; p];
    let mut eta_try = vec![0.0_f64; m];

    let mut converged_qr: Option<ColPivQrSolver> = None;

    for it in 0..=max_iter {
        for i in 0..m {
            let si = sgn[i];
            let ei = eta[i];
            raw_resid[i] = si * expit(-si * ei);
            let ae = ei.abs();
            let em_half = (-0.5 * ae).exp();
            let em_full = (-ae).exp();
            sqrt_w[i] = em_half / (1.0 + em_full);
        }

        compensated_gemv_t_underflow_zero(x_eq.as_ref(), &raw_resid, &mut score_eq)?;
        let score_inf = inf_norm(&score_eq);
        if !score_inf.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "LogitModel::fit_stage: non-finite score at iter {it}"
            )));
        }
        let grad_inf_rms = score_inf / sqrt_m;

        for j in 0..p {
            for i in 0..m {
                wx_eq[(i, j)] = sqrt_w[i] * x_eq[(i, j)];
            }
        }

        let qr_wx = ColPivQrSolver::factor(wx_eq.as_ref(), None)?;
        let beta_inf = inf_norm(&beta_eq);
        let sigma_w = if qr_wx.rank() == p {
            sigma_min_from_full_rank_qr(&qr_wx, m)?
        } else {
            sigma_min_fallback_svd(wx_eq.as_ref())
        };

        if !sigma_w.is_finite() || sigma_w <= SEP_RATIO_TOL * sigma_0 || beta_inf > MAX_BETA_EQ {
            return Err(SoError::NumericalInstability(format!(
                "LogitModel::fit_stage: complete or quasi-complete separation detected at iter {it} (Fisher sigma_W/sigma_0 = {:.3e}, ||beta_eq||_inf = {beta_inf:.2})",
                sigma_w / sigma_0
            )));
        }
        if qr_wx.rank() < p {
            return Err(SoError::SingularMatrix(format!(
                "LogitModel::fit_stage: weighted design matrix dropped rank ({} < {p}) at iter {it}",
                qr_wx.rank()
            )));
        }

        // Exact Newton step via QR triangular solves without forming X^T W X or squaring kappa:
        //   q_vec = W^{1/2} X_eq (X_eq^T W X_eq)^{-1} score_eq = Q (R^{-T} P^T score_eq),
        //   delta_eq = argmin ||W^{1/2} X_eq delta - q_vec||_2 = P R^{-1} (R^{-T} P^T score_eq),
        //   slope = score_eq^T delta_eq = ||q_vec||_2^2 >= 0.
        let (delta_eq, slope) = if score_inf == 0.0 {
            (vec![0.0_f64; p], 0.0_f64)
        } else {
            let q_vec = qr_wx.solve_x_xtx_inv_contrast(&score_eq)?;
            let q_norm = l2_norm(&q_vec);
            let slope_val = q_norm * q_norm;
            let delta_col = qr_wx.solve_ls(col_ref_from_slice(&q_vec))?;
            (col_to_vec(delta_col.as_ref()), slope_val)
        };
        let step_inf = inf_norm(&delta_eq);
        if !step_inf.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "LogitModel::fit_stage: non-finite Newton step at iter {it}"
            )));
        }

        if grad_inf_rms <= GRAD_TOL && step_inf <= STEP_TOL {
            converged_qr = Some(qr_wx);
            break;
        }

        if it == max_iter {
            return Err(SoError::ConvergenceFailure {
                algorithm: "LogitModel::fit_stage QR-Newton".to_owned(),
                iterations: max_iter,
                detail: format!(
                    "failed to satisfy dual score ({grad_inf_rms:.2e} <= {GRAD_TOL:.0e}) and step ({step_inf:.2e} <= {STEP_TOL:.0e}) tolerances"
                ),
            });
        }

        if !slope.is_finite() || slope <= 0.0 {
            return Err(SoError::NumericalInstability(format!(
                "LogitModel::fit_stage: non-positive Newton ascent slope ({slope:.3e}) at iter {it}"
            )));
        }

        #[cfg(test)]
        bump_logit_solver_count(|c| c.newton_iters += 1);

        let mut step = 1.0_f64;
        let mut accepted = false;
        for _ in 0..ARMIJO_MAX_HALVINGS {
            for j in 0..p {
                beta_try[j] = beta_eq[j] + step * delta_eq[j];
            }
            let mut nll_acc = NeumaierSum::new();
            let mut all_finite = mat_vec_mul_into(x_eq.as_ref(), &beta_try, &mut eta_try).is_ok();
            if all_finite {
                for (&si, &e_i) in sgn.iter().zip(eta_try.iter()) {
                    if !e_i.is_finite() {
                        all_finite = false;
                        break;
                    }
                    nll_acc.add(softplus(-si * e_i));
                }
            }
            let nll_try = nll_acc.sum();
            if all_finite
                && nll_try.is_finite()
                && nll_try <= nll - ARMIJO_C1 * step * slope + 1e-14 * nll.max(1.0)
            {
                beta_eq.copy_from_slice(&beta_try);
                eta.copy_from_slice(&eta_try);
                nll = nll_try;
                accepted = true;
                break;
            }
            step *= 0.5;
        }

        if !accepted {
            return Err(SoError::ConvergenceFailure {
                algorithm: "LogitModel::fit_stage QR-Newton".to_owned(),
                iterations: it + 1,
                detail: format!(
                    "Armijo backtracking line search stalled (grad={grad_inf_rms:.2e}, step={step_inf:.2e})"
                ),
            });
        }
    }

    let Some(qr_wx) = converged_qr else {
        return Err(SoError::ConvergenceFailure {
            algorithm: "LogitModel::fit_stage QR-Newton".to_owned(),
            iterations: max_iter,
            detail: "solver terminated without a converged factorization".to_owned(),
        });
    };

    // Unscale coefficients back to raw covariate units and guard representability.
    let mut coefficients = Vec::with_capacity(p);
    for j in 0..p {
        let cj = beta_eq[j] / col_rms[j];
        if !cj.is_finite() || (beta_eq[j] != 0.0 && cj == 0.0) {
            return Err(SoError::NumericalInstability(format!(
                "LogitModel::fit_stage: unscaled coefficient not representable in f64 at column {j}"
            )));
        }
        coefficients.push(cj);
    }

    // Cancellation-free exponential Pearson residuals for binary y in {0, 1}:
    // r_k^Pearson = (y_k - mu_k) / sqrt(w_k) = sgn_k * exp(-0.5 * sgn_k * eta_k).
    let mut pearson_resid = Vec::with_capacity(m);
    for i in 0..m {
        let rp = sgn[i] * (-0.5 * sgn[i] * eta[i]).exp();
        if !rp.is_finite() || (raw_resid[i] != 0.0 && rp == 0.0) {
            return Err(SoError::NumericalInstability(format!(
                "LogitModel::fit_stage: Pearson residual not representable at local index {i}"
            )));
        }
        pearson_resid.push(rp);
    }

    // Direction-wise Fisher-linearized leave-one-cluster-out CR0 pre-screen on W_F^{1/2} X_eq
    // using the certified dynamic QR leverage margin (`used_qr_fallback = true`).
    let cr0_state = match (rows.root_n_clusters(), rows.cluster_codes()) {
        (Some(root_g), Some(codes)) => {
            let hat_diag = qr_wx.hat_diag()?;
            StageCr0State::build("LogitStage", wx_eq.as_ref(), &hat_diag, root_g, codes, true)?
        }
        _ => None,
    };

    Ok(LogitStage {
        inner: Arc::new(LogitStageInner {
            stage_id: StageIdentity::new(),
            fit_rows: rows.clone(),
            label,
            n_features: p,
            param_names: stage_param_names(formula_spec.as_deref(), p),
            coefficients: coefficients.into_boxed_slice(),
            col_rms: col_rms.into_boxed_slice(),
            beta_eq: beta_eq.into_boxed_slice(),
            qr_wx,
            pearson_resid: pearson_resid.into_boxed_slice(),
            cr0_state,
            formula_spec,
            encoding,
            vcov_hc0: OnceLock::new(),
        }),
    })
}

impl LogitModel {
    /// Fit a reusable full-column-rank unpenalized canonical Bernoulli logistic regression
    /// first-stage model on `(rows, x, y)` retaining its equilibrated weighted QR factorization
    /// for multi-stage probability predictions and first-order uncertainty pullbacks.
    ///
    /// Uses unclamped column-equilibrated damped QR-Newton enforcing both scale-free score
    /// ($\le 10^{-11}$) and Newton-step ($\le 10^{-9}$) convergence alongside Fisher
    /// singular-value separation detection ($\sigma_W \le 10^{-6}\sigma_0$ or
    /// $\|\check{\beta}\|_\infty > 50$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on non-binary or constant `y` or empty design,
    /// [`SoError::DimensionMismatch`] on mismatched dimensions, [`SoError::NonFiniteInput`]
    /// on non-finite entries, [`SoError::InsufficientObservations`] if `rows.len() <= x.ncols()`,
    /// [`SoError::SingularMatrix`] on rank-deficient design, [`SoError::NumericalInstability`]
    /// on complete/quasi-complete separation or numerical overflow/underflow, or
    /// [`SoError::ConvergenceFailure`] if damped QR-Newton does not converge within 100 steps.
    pub fn fit_stage(
        rows: &Rows,
        x: MatRef<'_, f64>,
        y: &[f64],
        label: impl Into<String>,
    ) -> SoResult<LogitStage> {
        fit_logit_stage_core(rows, x, y, label.into(), None, None, 100)
    }

    /// Fit a reusable full-column-rank canonical Bernoulli logistic regression first-stage model
    /// from a raw-numeric two-sided Wilkinson–Rogers `formula` against `table` under
    /// [`MissingPolicy::Raise`].
    ///
    /// Retains the predictor column specification so [`LogitStage::predict_table`] evaluates
    /// observed or deterministic counterfactual tables without requiring the response column.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::FormulaError`],
    /// [`SoError::UnsupportedOperation`], or propagates fitting errors from
    /// [`LogitModel::fit_stage`].
    pub fn fit_stage_formula(
        rows: &Rows,
        table: &TableView<'_>,
        formula: &str,
    ) -> SoResult<LogitStage> {
        let mat = materialize_stage_formula("LogitModel::fit_stage_formula", rows, table, formula)?;
        let label = format!("logit_stage({formula})");
        fit_logit_stage_core(
            &mat.kept_rows,
            mat.x.as_ref(),
            &mat.y,
            label,
            Some(mat.specs),
            Some(mat.encoding),
            100,
        )
    }
}
