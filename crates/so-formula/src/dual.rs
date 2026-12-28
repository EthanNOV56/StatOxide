//! Forward-mode [`Dual`] design matrix differentiation for [`FormulaEncoding`].
//!
//! Propagates exact first derivatives $\partial X / \partial \texttt{var\_name}$ and
//! $\partial \text{offset} / \partial \texttt{var\_name}$ through arbitrary formula
//! expressions (`ArithExpr`, `center`, `scale`, `poly` raw and orthogonal, `bs`, `ns`,
//! multi-way interactions, and `offset`) in a single pass over retained rows with
//! explicit kink and domain refusals.

use std::collections::{BTreeMap, BTreeSet};

use indexmap::{IndexMap, IndexSet};
use so_autodiff::Dual;
use so_core::{ColumnView, MissingPolicy, SoError, SoResult, TableView};
use so_linalg::{Mat, scale_by_pow2_exp};

use crate::ast::{ArithExpr, ArithOp, Factor, UnaryArithOp};
use crate::contrasts::contrast_table_row_major;
use crate::matrix::{
    EncodedBlock, EncodedFactor, FittedTransform, FormulaEncoding, LabelData, apply_i64_validity,
    apply_label_validity, apply_numeric_validity, column_to_f64_vec, column_to_labels,
    column_to_opt_i64_vec, eval_arith_expr, eval_diff_vec, eval_lag_vec, filter_sunab_gmax_rows,
    finalize_kept_rows, find_block_sunab_state, validate_sunab_zero_cell,
};

/// Result of differentiating a [`FormulaEncoding`] with respect to a continuous predictor.
#[derive(Debug, Clone)]
pub struct DualDesignEval {
    /// Main predictor design matrix $X$ of shape `(kept_rows.len(), col_names.len())`.
    pub x: Mat<f64>,
    /// Exact partial derivative matrix $\partial X / \partial \texttt{var\_name}$ of shape
    /// `(kept_rows.len(), col_names.len())`.
    pub dx: Mat<f64>,
    /// Column names aligned with the columns of `x` and `dx`.
    pub col_names: Vec<String>,
    /// Endogenous structural regressor block `(X_endog, ∂X_endog / ∂var_name, col_names)` when
    /// `encoding.iv_endog` is present (`None` for non-IV formulas or when `predictor_only(false, _)`
    /// cleared `iv_endog`).
    pub iv_endog: Option<(Mat<f64>, Mat<f64>, Vec<String>)>,
    /// Summed offset vector aligned with `kept_rows`, if the encoding contains `offset(...)` terms.
    pub offset: Option<Vec<f64>>,
    /// Exact partial derivative $\partial \text{offset} / \partial \texttt{var\_name}$ aligned with
    /// `kept_rows`, if the encoding contains `offset(...)` terms.
    pub doffset: Option<Vec<f64>>,
    /// Zero-based row indices retained from the input [`TableView`].
    pub kept_rows: Vec<usize>,
}

impl DualDesignEval {
    /// Number of retained rows (`x.nrows()`).
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.x.nrows()
    }

    /// Number of predictor design columns (`x.ncols()`).
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.x.ncols()
    }
}

/// Core implementation of [`FormulaEncoding::transform_dual_wrt`].
pub(crate) fn transform_encoding_dual_wrt(
    encoding: &FormulaEncoding,
    table: &TableView<'_>,
    var_name: &str,
    missing: MissingPolicy,
) -> SoResult<DualDesignEval> {
    missing.validate_for_estimation("FormulaEncoding::transform_dual_wrt")?;

    let nrows = table.nrows();
    if nrows == 0 {
        return Err(SoError::InsufficientObservations {
            context: "FormulaEncoding::transform_dual_wrt".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    // 1. Collect active predictor blocks (`main` + optional `iv_endog`). Strictly excludes
    //    `lhs`, `fe_specs`, `iv_instruments`, and `random_effects`.
    let active_blocks: Vec<&EncodedBlock> = std::iter::once(&encoding.main)
        .chain(encoding.iv_endog.as_ref())
        .collect();

    // Validate target `var_name`: must be continuous numeric in active predictor blocks / offsets.
    let is_discrete_in_active = active_blocks.iter().any(|blk| {
        blk.terms.iter().any(|t| {
            t.factors.iter().any(|ef| {
                ef.categorical.as_ref().is_some_and(|c| c.var == var_name)
                    || match &ef.factor {
                        Factor::Indicator(spec) => spec.factor_var == var_name,
                        Factor::SunAb(spec) => {
                            spec.cohort_var == var_name || spec.period_var == var_name
                        }
                        _ => false,
                    }
            })
        })
    });
    if is_discrete_in_active {
        return Err(SoError::InvalidInput(format!(
            "cannot differentiate with respect to categorical or discrete indicator variable `{var_name}`; use comparisons() instead"
        )));
    }

    let mut referenced_numeric_vars: IndexSet<String> = IndexSet::new();
    for blk in &active_blocks {
        for term in &blk.terms {
            for ef in &term.factors {
                if ef.categorical.is_some() {
                    continue;
                }
                match &ef.factor {
                    Factor::Lag { var, .. } | Factor::Diff { var, .. } => {
                        if var == var_name {
                            return Err(SoError::InvalidInput(format!(
                                "cannot differentiate row-wise with respect to lagged or differenced variable `{var_name}`"
                            )));
                        }
                        referenced_numeric_vars.insert(var.clone());
                    }
                    Factor::Indicator(spec) => {
                        if let Some(var) = &spec.interact_var {
                            referenced_numeric_vars.insert(var.clone());
                        }
                    }
                    Factor::SunAb(_) => {}
                    other => other.referenced_vars(&mut referenced_numeric_vars),
                }
            }
        }
    }
    for off in &encoding.offsets {
        off.referenced_vars(&mut referenced_numeric_vars);
    }

    if !referenced_numeric_vars.contains(var_name) {
        return Err(SoError::InvalidInput(format!(
            "variable `{var_name}` is not present in the formula predictors or offsets"
        )));
    }

    let target_col = table.column(var_name)?;
    if matches!(
        target_col,
        ColumnView::Categorical { .. } | ColumnView::Bool(_)
    ) {
        return Err(SoError::InvalidInput(format!(
            "cannot differentiate with respect to non-continuous column `{var_name}` (dtype `{}`); use comparisons() instead",
            target_col.dtype_name()
        )));
    }

    // 2. Predictor-only pre-validation: check unconditional ±Inf, lossless I64 bounds, raw
    //    missingness, and finite-input primal transform domains strictly on active predictor
    //    blocks (`main` + optional `iv_endog`) and `encoding.offsets`.
    let mut valid = vec![true; nrows];
    let mut numeric_cols: IndexMap<String, Vec<f64>> = IndexMap::new();
    let mut cat_labels: IndexMap<String, LabelData> = IndexMap::new();
    let mut i64_cols: IndexMap<String, Vec<Option<i64>>> = IndexMap::new();
    let mut lag_diff_cache: IndexMap<String, Vec<f64>> = IndexMap::new();

    for var in &referenced_numeric_vars {
        let vals = column_to_f64_vec(table, var)?;
        numeric_cols.insert(var.clone(), vals);
    }

    for blk in &active_blocks {
        for term in &blk.terms {
            for ef in &term.factors {
                if let Some(cat) = &ef.categorical {
                    if !cat_labels.contains_key(&cat.var) {
                        let data = column_to_labels(table, &cat.var)?;
                        cat_labels.insert(cat.var.clone(), data);
                    }
                    if let Some((labels, _)) = cat_labels.get(&cat.var) {
                        apply_label_validity(&cat.var, labels, &mut valid, missing)?;
                    }
                } else {
                    match &ef.factor {
                        Factor::Indicator(spec) => {
                            if !cat_labels.contains_key(&spec.factor_var) {
                                let data = column_to_labels(table, &spec.factor_var)?;
                                cat_labels.insert(spec.factor_var.clone(), data);
                            }
                            if let Some((labels, _)) = cat_labels.get(&spec.factor_var) {
                                apply_label_validity(
                                    &spec.factor_var,
                                    labels,
                                    &mut valid,
                                    missing,
                                )?;
                            }
                            if let Some(var) = &spec.interact_var
                                && let Some(vals) = numeric_cols.get(var)
                            {
                                apply_numeric_validity(var, vals, &mut valid, missing)?;
                            }
                        }
                        Factor::SunAb(spec) => {
                            for col_name in [&spec.cohort_var, &spec.period_var] {
                                if !i64_cols.contains_key(col_name) {
                                    let vals = column_to_opt_i64_vec(table, col_name)?;
                                    i64_cols.insert(col_name.clone(), vals);
                                }
                                if let Some(vals) = i64_cols.get(col_name) {
                                    apply_i64_validity(col_name, vals, &mut valid, missing)?;
                                }
                            }
                        }
                        _ => {
                            validate_numeric_factor_primal(
                                &ef.factor,
                                table,
                                nrows,
                                &numeric_cols,
                                &mut lag_diff_cache,
                                &mut valid,
                                missing,
                            )?;
                        }
                    }
                }
            }
        }
    }

    for off in &encoding.offsets {
        let vals = eval_arith_expr(off, table, nrows)?;
        apply_numeric_validity(&off.canonical_name(), &vals, &mut valid, missing)?;
    }

    let mut kept_rows = finalize_kept_rows(&valid, missing, "FormulaEncoding::transform_dual_wrt")?;
    if let Some(sunab_state) = find_block_sunab_state(&encoding.main, &encoding.transforms) {
        let periods = i64_cols.get(&sunab_state.spec.period_var).ok_or_else(|| {
            SoError::FormulaError(format!(
                "missing cached period column `{}` for `sunab(...)`",
                sunab_state.spec.period_var
            ))
        })?;
        kept_rows = filter_sunab_gmax_rows(
            &kept_rows,
            sunab_state,
            periods,
            "FormulaEncoding::transform_dual_wrt",
        )?;
    }
    let n_kept = kept_rows.len();

    // 3. Evaluate main design block and optional IV endogenous block in exact forward-mode `Dual`.
    let (x, dx) = eval_encoded_block_dual(
        &encoding.main,
        var_name,
        &kept_rows,
        &numeric_cols,
        &cat_labels,
        &i64_cols,
        &lag_diff_cache,
        encoding,
    )?;

    let iv_endog = if let Some(endog_blk) = &encoding.iv_endog {
        let (x_endog, dx_endog) = eval_encoded_block_dual(
            endog_blk,
            var_name,
            &kept_rows,
            &numeric_cols,
            &cat_labels,
            &i64_cols,
            &lag_diff_cache,
            encoding,
        )?;
        Some((x_endog, dx_endog, endog_blk.col_names.clone()))
    } else {
        None
    };

    // 4. Evaluate offsets and their derivatives if present.
    let (offset, doffset) = if encoding.offsets.is_empty() {
        (None, None)
    } else {
        let mut total = vec![Dual::constant(0.0); n_kept];
        for expr in &encoding.offsets {
            let vals = eval_arith_expr_dual(expr, var_name, &kept_rows, &numeric_cols)?;
            for (out_i, &v) in vals.iter().enumerate() {
                total[out_i] += v;
                check_dual_finite(total[out_i], "offset", kept_rows[out_i])?;
            }
        }
        let off_v: Vec<f64> = total.iter().map(|d| d.val).collect();
        let doff_v: Vec<f64> = total.iter().map(|d| d.deriv).collect();
        (Some(off_v), Some(doff_v))
    };

    Ok(DualDesignEval {
        x,
        dx,
        col_names: encoding.main.col_names.clone(),
        iv_endog,
        offset,
        doffset,
        kept_rows,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal dual block evaluator threads pre-validated column caches"
)]
fn eval_encoded_block_dual(
    block: &EncodedBlock,
    var_name: &str,
    kept_rows: &[usize],
    numeric_cols: &IndexMap<String, Vec<f64>>,
    cat_labels: &IndexMap<String, LabelData>,
    i64_cols: &IndexMap<String, Vec<Option<i64>>>,
    lag_diff_cache: &IndexMap<String, Vec<f64>>,
    encoding: &FormulaEncoding,
) -> SoResult<(Mat<f64>, Mat<f64>)> {
    let n_kept = kept_rows.len();
    let expected_ncols = block.col_names.len();
    let mut x = Mat::<f64>::zeros(n_kept, expected_ncols);
    let mut dx = Mat::<f64>::zeros(n_kept, expected_ncols);
    let mut col_cursor = 0usize;

    if block.has_intercept {
        if col_cursor >= expected_ncols {
            return Err(SoError::DimensionMismatch {
                context: "eval_encoded_block_dual intercept column".to_owned(),
                expected: expected_ncols,
                actual: col_cursor + 1,
            });
        }
        for i in 0..n_kept {
            x[(i, col_cursor)] = 1.0;
        }
        col_cursor += 1;
    }

    for term in &block.terms {
        // Fast path for single-factor raw numeric variables (`Factor::Var`): write straight into
        // `x` and `dx` without intermediate `Vec<Dual>` or `String` allocations.
        if term.factors.len() == 1
            && term.factors[0].categorical.is_none()
            && let Factor::Var(name) = &term.factors[0].factor
        {
            if col_cursor >= expected_ncols {
                return Err(SoError::DimensionMismatch {
                    context: "eval_encoded_block_dual var column".to_owned(),
                    expected: expected_ncols,
                    actual: col_cursor + 1,
                });
            }
            let col = numeric_cols.get(name).ok_or_else(|| {
                SoError::FormulaError(format!(
                    "missing numeric column `{name}` in dual evaluation"
                ))
            })?;
            let is_target = name == var_name;
            for (i, &r) in kept_rows.iter().enumerate() {
                x[(i, col_cursor)] = col[r];
                if is_target {
                    dx[(i, col_cursor)] = 1.0;
                }
            }
            col_cursor += 1;
            continue;
        }

        let term_name = if term.factors.len() > 1 {
            term.factors
                .iter()
                .map(|ef| ef.factor.canonical_name())
                .collect::<Vec<_>>()
                .join(":")
        } else {
            String::new()
        };
        let mut term_cols: Vec<Vec<Dual>> = Vec::new();

        for (f_idx, ef) in term.factors.iter().enumerate() {
            let f_cols = eval_encoded_factor_dual_cols(
                ef,
                var_name,
                kept_rows,
                numeric_cols,
                cat_labels,
                i64_cols,
                lag_diff_cache,
                encoding,
            )?;
            if f_idx == 0 {
                term_cols = f_cols;
            } else {
                let mut next = Vec::with_capacity(term_cols.len() * f_cols.len());
                for left in &term_cols {
                    for right in &f_cols {
                        let mut prod = Vec::with_capacity(n_kept);
                        for (out_row, (&a, &b)) in left.iter().zip(right.iter()).enumerate() {
                            let src_row = kept_rows[out_row];
                            let p = a * b;
                            check_dual_finite(p, &term_name, src_row)?;
                            prod.push(p);
                        }
                        next.push(prod);
                    }
                }
                term_cols = next;
            }
        }
        if col_cursor + term_cols.len() > expected_ncols {
            return Err(SoError::DimensionMismatch {
                context: "eval_encoded_block_dual column count".to_owned(),
                expected: expected_ncols,
                actual: col_cursor + term_cols.len(),
            });
        }
        for col in &term_cols {
            for (i, &d) in col.iter().enumerate() {
                x[(i, col_cursor)] = d.val;
                dx[(i, col_cursor)] = d.deriv;
            }
            col_cursor += 1;
        }
    }

    if col_cursor != expected_ncols {
        return Err(SoError::DimensionMismatch {
            context: "eval_encoded_block_dual final column count".to_owned(),
            expected: expected_ncols,
            actual: col_cursor,
        });
    }
    Ok((x, dx))
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal primal factor validator threads pre-extracted numeric column cache"
)]
fn validate_numeric_factor_primal(
    factor: &Factor,
    table: &TableView<'_>,
    nrows: usize,
    numeric_cols: &IndexMap<String, Vec<f64>>,
    lag_diff_cache: &mut IndexMap<String, Vec<f64>>,
    valid: &mut [bool],
    missing: MissingPolicy,
) -> SoResult<()> {
    let key = factor.canonical_name();
    match factor {
        Factor::Var(name) => {
            if let Some(vals) = numeric_cols.get(name) {
                apply_numeric_validity(&key, vals, valid, missing)?;
            } else {
                let vals = column_to_f64_vec(table, name)?;
                apply_numeric_validity(&key, &vals, valid, missing)?;
            }
        }
        Factor::Identity(e)
        | Factor::Center(e)
        | Factor::Scale(e)
        | Factor::Poly { expr: e, .. }
        | Factor::BSpline { expr: e, .. }
        | Factor::NaturalSpline { expr: e, .. } => {
            let vals = eval_arith_expr(e, table, nrows)?;
            apply_numeric_validity(&key, &vals, valid, missing)?;
        }
        Factor::Log(e) => {
            let wrapped = ArithExpr::Unary {
                op: UnaryArithOp::Log,
                expr: Box::new(e.clone()),
            };
            let vals = eval_arith_expr(&wrapped, table, nrows)?;
            apply_numeric_validity(&key, &vals, valid, missing)?;
        }
        Factor::Exp(e) => {
            let wrapped = ArithExpr::Unary {
                op: UnaryArithOp::Exp,
                expr: Box::new(e.clone()),
            };
            let vals = eval_arith_expr(&wrapped, table, nrows)?;
            apply_numeric_validity(&key, &vals, valid, missing)?;
        }
        Factor::Sqrt(e) => {
            let wrapped = ArithExpr::Unary {
                op: UnaryArithOp::Sqrt,
                expr: Box::new(e.clone()),
            };
            let vals = eval_arith_expr(&wrapped, table, nrows)?;
            apply_numeric_validity(&key, &vals, valid, missing)?;
        }
        Factor::Abs(e) => {
            let wrapped = ArithExpr::Unary {
                op: UnaryArithOp::Abs,
                expr: Box::new(e.clone()),
            };
            let vals = eval_arith_expr(&wrapped, table, nrows)?;
            apply_numeric_validity(&key, &vals, valid, missing)?;
        }
        Factor::Lag { var, k } => {
            if !lag_diff_cache.contains_key(&key) {
                let lagged = if let Some(base) = numeric_cols.get(var) {
                    eval_lag_vec(base, *k)
                } else {
                    let base = column_to_f64_vec(table, var)?;
                    eval_lag_vec(&base, *k)
                };
                lag_diff_cache.insert(key.clone(), lagged);
            }
            if let Some(vals) = lag_diff_cache.get(&key) {
                apply_numeric_validity(&key, vals, valid, missing)?;
            }
        }
        Factor::Diff { var, k } => {
            if !lag_diff_cache.contains_key(&key) {
                let diff = if let Some(base) = numeric_cols.get(var) {
                    eval_diff_vec(base, *k, &key)?
                } else {
                    let base = column_to_f64_vec(table, var)?;
                    eval_diff_vec(&base, *k, &key)?
                };
                lag_diff_cache.insert(key.clone(), diff);
            }
            if let Some(vals) = lag_diff_cache.get(&key) {
                apply_numeric_validity(&key, vals, valid, missing)?;
            }
        }
        Factor::Dot | Factor::Categorical { .. } | Factor::Indicator(_) | Factor::SunAb(_) => {
            return Err(SoError::FormulaError(format!(
                "`{key}` cannot be evaluated as a numeric predictor factor"
            )));
        }
    }
    Ok(())
}

fn check_dual_finite(d: Dual, name: &str, src_row: usize) -> SoResult<()> {
    if d.val.is_infinite() {
        return Err(SoError::NonFiniteInput {
            name: name.to_owned(),
            index: src_row,
        });
    }
    if d.val.is_nan() {
        return Err(SoError::InvalidInput(format!(
            "formula expression `{name}` produced NaN at row {src_row}"
        )));
    }
    if !d.deriv.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "derivative of `{name}` overflowed or became non-finite at row {src_row}"
        )));
    }
    Ok(())
}

fn apply_unary_dual(op: UnaryArithOp, u: Dual, name: &str, src_row: usize) -> SoResult<Dual> {
    let out = match op {
        UnaryArithOp::Neg => -u,
        UnaryArithOp::Log => {
            if u.val < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "formula transform `{name}` requires positive input, got {} at row {src_row}",
                    u.val
                )));
            }
            if u.val == 0.0 {
                return Err(SoError::NonFiniteInput {
                    name: name.to_owned(),
                    index: src_row,
                });
            }
            u.ln()
        }
        UnaryArithOp::Exp => u.exp(),
        UnaryArithOp::Sqrt => {
            if u.val < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "formula transform `{name}` requires non-negative input, got {} at row {src_row}",
                    u.val
                )));
            }
            if u.val == 0.0 {
                if u.deriv != 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "formula transform `{name}` is non-differentiable at 0 (row {src_row})"
                    )));
                }
                Dual::constant(0.0)
            } else {
                u.sqrt()
            }
        }
        UnaryArithOp::Abs => {
            if u.val == 0.0 && u.deriv != 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "formula transform `{name}` is non-differentiable at kink 0 (row {src_row})"
                )));
            }
            u.abs()
        }
    };
    check_dual_finite(out, name, src_row)?;
    Ok(out)
}

fn eval_arith_expr_dual(
    expr: &ArithExpr,
    var_name: &str,
    kept_rows: &[usize],
    numeric_cols: &IndexMap<String, Vec<f64>>,
) -> SoResult<Vec<Dual>> {
    match expr {
        ArithExpr::Var(name) => {
            let col = numeric_cols.get(name).ok_or_else(|| {
                SoError::FormulaError(format!(
                    "missing numeric column `{name}` in dual evaluation"
                ))
            })?;
            let is_target = name == var_name;
            Ok(kept_rows
                .iter()
                .map(|&r| {
                    if is_target {
                        Dual::variable(col[r])
                    } else {
                        Dual::constant(col[r])
                    }
                })
                .collect())
        }
        ArithExpr::Literal(val) => {
            if val.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: expr.canonical_name(),
                    index: 0,
                });
            }
            if val.is_nan() {
                return Err(SoError::InvalidInput(format!(
                    "formula literal `{}` is NaN",
                    expr.canonical_name()
                )));
            }
            Ok(vec![Dual::constant(*val); kept_rows.len()])
        }
        ArithExpr::Unary { op, expr: inner } => {
            let inner_vals = eval_arith_expr_dual(inner, var_name, kept_rows, numeric_cols)?;
            let name = expr.canonical_name();
            let mut out = Vec::with_capacity(kept_rows.len());
            for (idx, &u) in inner_vals.iter().enumerate() {
                out.push(apply_unary_dual(*op, u, &name, kept_rows[idx])?);
            }
            Ok(out)
        }
        ArithExpr::Binary { op, lhs, rhs } => {
            let l = eval_arith_expr_dual(lhs, var_name, kept_rows, numeric_cols)?;
            let r = eval_arith_expr_dual(rhs, var_name, kept_rows, numeric_cols)?;
            let name = expr.canonical_name();
            let mut out = Vec::with_capacity(kept_rows.len());
            for (idx, (&a, &b)) in l.iter().zip(r.iter()).enumerate() {
                let src_row = kept_rows[idx];
                let d = match op {
                    ArithOp::Add => a + b,
                    ArithOp::Sub => a - b,
                    ArithOp::Mul => a * b,
                    ArithOp::Div => {
                        if b.val == 0.0 {
                            if a.val == 0.0 {
                                return Err(SoError::InvalidInput(format!(
                                    "formula expression `{name}` evaluated 0/0 at row {src_row}"
                                )));
                            }
                            return Err(SoError::NonFiniteInput {
                                name,
                                index: src_row,
                            });
                        }
                        a / b
                    }
                    ArithOp::Pow => eval_dual_pow(a, b, &name, src_row)?,
                };
                check_dual_finite(d, &name, src_row)?;
                out.push(d);
            }
            Ok(out)
        }
    }
}

fn eval_dual_pow(a: Dual, b: Dual, name: &str, src_row: usize) -> SoResult<Dual> {
    if b.deriv == 0.0 {
        let p = b.val;
        if p == 0.0 {
            return Ok(Dual::constant(1.0));
        }
        if p == 1.0 {
            return Ok(a);
        }
        if p == 2.0 {
            return Ok(a.square());
        }
        if p.fract() == 0.0 && p.abs() <= (i32::MAX as f64) {
            let n = p as i32;
            if n < 0 && a.val == 0.0 {
                return Err(SoError::NonFiniteInput {
                    name: name.to_owned(),
                    index: src_row,
                });
            }
            return Ok(a.powi(n));
        }
        if a.val < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "formula expression `{name}` raised negative base {} to non-integer exponent {p} at row {src_row}",
                a.val
            )));
        }
        if a.val == 0.0 {
            if p < 0.0 {
                return Err(SoError::NonFiniteInput {
                    name: name.to_owned(),
                    index: src_row,
                });
            }
            if p < 1.0 && a.deriv != 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "formula expression `{name}` (exponent {p} < 1) is non-differentiable at base 0 (row {src_row})"
                )));
            }
            return Ok(Dual::constant(0.0));
        }
        return Ok(a.powf(p));
    }

    if a.val <= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "formula expression `{name}` requires positive base when differentiating exponent, got {} at row {src_row}",
            a.val
        )));
    }
    Ok(a.pow(b))
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal dual factor evaluator threads pre-validated column caches"
)]
fn eval_encoded_factor_dual_cols(
    ef: &EncodedFactor,
    var_name: &str,
    kept_rows: &[usize],
    numeric_cols: &IndexMap<String, Vec<f64>>,
    cat_labels: &IndexMap<String, LabelData>,
    i64_cols: &IndexMap<String, Vec<Option<i64>>>,
    lag_diff_cache: &IndexMap<String, Vec<f64>>,
    encoding: &FormulaEncoding,
) -> SoResult<Vec<Vec<Dual>>> {
    let n_kept = kept_rows.len();

    if let Some(cat) = &ef.categorical {
        let state = encoding.categorical_levels.get(&cat.var).ok_or_else(|| {
            SoError::FormulaError(format!(
                "missing fitted levels for categorical `{}`",
                cat.var
            ))
        })?;
        let (table_data, ncols) =
            contrast_table_row_major(cat.contrast, state.levels.len(), cat.full_rank)?;
        let level_index: BTreeMap<&str, usize> = state
            .levels
            .iter()
            .enumerate()
            .map(|(i, lv)| (lv.as_str(), i))
            .collect();
        let (labels, _) = cat_labels.get(&cat.var).ok_or_else(|| {
            SoError::FormulaError(format!("missing cached labels for `{}`", cat.var))
        })?;

        let mut cols = vec![vec![Dual::constant(0.0); n_kept]; ncols];
        for (out_row, &src_row) in kept_rows.iter().enumerate() {
            let lv = labels[src_row]
                .as_deref()
                .ok_or_else(|| SoError::NonFiniteInput {
                    name: cat.var.clone(),
                    index: src_row,
                })?;
            let &lv_idx = level_index.get(lv).ok_or_else(|| {
                SoError::InvalidInput(format!(
                    "unseen category level `{lv}` in column `{}` (known levels: {:?})",
                    cat.var, state.levels
                ))
            })?;
            let base = lv_idx * ncols;
            for (c, col) in cols.iter_mut().enumerate() {
                col[out_row] = Dual::constant(table_data[base + c]);
            }
        }
        return Ok(cols);
    }

    let key = ef.factor.canonical_name();
    match &ef.factor {
        Factor::Var(name) => {
            let expr = ArithExpr::Var(name.clone());
            Ok(vec![eval_arith_expr_dual(
                &expr,
                var_name,
                kept_rows,
                numeric_cols,
            )?])
        }
        Factor::Identity(e) => Ok(vec![eval_arith_expr_dual(
            e,
            var_name,
            kept_rows,
            numeric_cols,
        )?]),
        Factor::Log(e) => {
            let inner = eval_arith_expr_dual(e, var_name, kept_rows, numeric_cols)?;
            let mut out = Vec::with_capacity(n_kept);
            for (idx, &u) in inner.iter().enumerate() {
                out.push(apply_unary_dual(
                    UnaryArithOp::Log,
                    u,
                    &key,
                    kept_rows[idx],
                )?);
            }
            Ok(vec![out])
        }
        Factor::Exp(e) => {
            let inner = eval_arith_expr_dual(e, var_name, kept_rows, numeric_cols)?;
            let mut out = Vec::with_capacity(n_kept);
            for (idx, &u) in inner.iter().enumerate() {
                out.push(apply_unary_dual(
                    UnaryArithOp::Exp,
                    u,
                    &key,
                    kept_rows[idx],
                )?);
            }
            Ok(vec![out])
        }
        Factor::Sqrt(e) => {
            let inner = eval_arith_expr_dual(e, var_name, kept_rows, numeric_cols)?;
            let mut out = Vec::with_capacity(n_kept);
            for (idx, &u) in inner.iter().enumerate() {
                out.push(apply_unary_dual(
                    UnaryArithOp::Sqrt,
                    u,
                    &key,
                    kept_rows[idx],
                )?);
            }
            Ok(vec![out])
        }
        Factor::Abs(e) => {
            let inner = eval_arith_expr_dual(e, var_name, kept_rows, numeric_cols)?;
            let mut out = Vec::with_capacity(n_kept);
            for (idx, &u) in inner.iter().enumerate() {
                out.push(apply_unary_dual(
                    UnaryArithOp::Abs,
                    u,
                    &key,
                    kept_rows[idx],
                )?);
            }
            Ok(vec![out])
        }
        Factor::Center(e) => {
            let Some(FittedTransform::Center { mean }) = encoding.transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted center state for `{key}`"
                )));
            };
            let inner = eval_arith_expr_dual(e, var_name, kept_rows, numeric_cols)?;
            let mut out = Vec::with_capacity(n_kept);
            for (idx, &u) in inner.iter().enumerate() {
                let d = Dual::new(u.val - *mean, u.deriv);
                check_dual_finite(d, &key, kept_rows[idx])?;
                out.push(d);
            }
            Ok(vec![out])
        }
        Factor::Scale(e) => {
            let Some(FittedTransform::Scale { mean, std }) = encoding.transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted scale state for `{key}`"
                )));
            };
            let inner = eval_arith_expr_dual(e, var_name, kept_rows, numeric_cols)?;
            let mut out = Vec::with_capacity(n_kept);
            for (idx, &u) in inner.iter().enumerate() {
                let val = if u.val.abs().max(mean.abs()).max(*std) > 1e300 {
                    (scale_by_pow2_exp(u.val, -512) - scale_by_pow2_exp(*mean, -512))
                        / scale_by_pow2_exp(*std, -512)
                } else {
                    (u.val - *mean) / *std
                };
                let deriv = if u.deriv == 0.0 {
                    0.0
                } else if u.deriv.abs() > 1e300 && *std > 1e300 {
                    scale_by_pow2_exp(u.deriv, -512) / scale_by_pow2_exp(*std, -512)
                } else {
                    u.deriv / *std
                };
                let d = Dual::new(val, deriv);
                check_dual_finite(d, &key, kept_rows[idx])?;
                out.push(d);
            }
            Ok(vec![out])
        }
        Factor::Poly { expr: e, .. } => {
            let Some(FittedTransform::Poly(poly)) = encoding.transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted poly state for `{key}`"
                )));
            };
            let inner = eval_arith_expr_dual(e, var_name, kept_rows, numeric_cols)?;
            let mut cols = vec![vec![Dual::constant(0.0); n_kept]; poly.degree];
            for (out_row, &u) in inner.iter().enumerate() {
                let row_vals = poly.eval_dual_scalar_checked(u, &key, kept_rows[out_row])?;
                for (c, &val) in row_vals.iter().enumerate() {
                    cols[c][out_row] = val;
                }
            }
            Ok(cols)
        }
        Factor::BSpline { expr: e, .. } => {
            let Some(FittedTransform::BSpline(bs)) = encoding.transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted B-spline state for `{key}`"
                )));
            };
            let inner = eval_arith_expr_dual(e, var_name, kept_rows, numeric_cols)?;
            let mut cols = vec![vec![Dual::constant(0.0); n_kept]; bs.df()];
            for (out_row, &u) in inner.iter().enumerate() {
                let row_vals = bs.eval_dual_scalar_checked(u, &key, kept_rows[out_row])?;
                for (c, &val) in row_vals.iter().enumerate() {
                    cols[c][out_row] = val;
                }
            }
            Ok(cols)
        }
        Factor::NaturalSpline { expr: e, .. } => {
            let Some(FittedTransform::NaturalSpline(ns)) = encoding.transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted natural spline state for `{key}`"
                )));
            };
            let inner = eval_arith_expr_dual(e, var_name, kept_rows, numeric_cols)?;
            let mut cols = vec![vec![Dual::constant(0.0); n_kept]; ns.df()];
            for (out_row, &u) in inner.iter().enumerate() {
                let row_vals = ns.eval_dual_scalar_checked(u, &key, kept_rows[out_row])?;
                for (c, &val) in row_vals.iter().enumerate() {
                    cols[c][out_row] = val;
                }
            }
            Ok(cols)
        }
        Factor::Lag { .. } | Factor::Diff { .. } => {
            let vals = lag_diff_cache.get(&key).ok_or_else(|| {
                SoError::FormulaError(format!("missing cached lag/diff factor `{key}`"))
            })?;
            Ok(vec![
                kept_rows.iter().map(|&r| Dual::constant(vals[r])).collect(),
            ])
        }
        Factor::Indicator(_) => {
            let Some(FittedTransform::Indicator(state)) = encoding.transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted indicator state for `{key}`"
                )));
            };
            let (labels, _) = cat_labels.get(&state.factor_var).ok_or_else(|| {
                SoError::FormulaError(format!("missing cached labels for `{}`", state.factor_var))
            })?;
            let interact_slice = match &state.interact_var {
                Some(v) => Some((
                    v.as_str(),
                    numeric_cols.get(v).ok_or_else(|| {
                        SoError::FormulaError(format!(
                            "missing numeric column `{v}` for indicator `{key}`"
                        ))
                    })?,
                )),
                None => None,
            };
            let known_set: BTreeSet<&str> = state.known_levels.iter().map(String::as_str).collect();
            let active_idx: BTreeMap<&str, usize> = state
                .active_levels
                .iter()
                .enumerate()
                .map(|(c, lv)| (lv.as_str(), c))
                .collect();

            let mut cols = vec![vec![Dual::constant(0.0); n_kept]; state.active_levels.len()];
            for (out_row, &src_row) in kept_rows.iter().enumerate() {
                let lv = labels[src_row]
                    .as_deref()
                    .ok_or_else(|| SoError::NonFiniteInput {
                        name: state.factor_var.clone(),
                        index: src_row,
                    })?;
                if !known_set.contains(lv) {
                    return Err(SoError::InvalidInput(format!(
                        "unseen level `{lv}` in indicator column `{}` (known levels: {:?})",
                        state.factor_var, state.known_levels
                    )));
                }
                if let Some(&c) = active_idx.get(lv) {
                    let val = match interact_slice {
                        Some((v_name, slice)) => {
                            let x = slice[src_row];
                            let d = if v_name == var_name {
                                Dual::variable(x)
                            } else {
                                Dual::constant(x)
                            };
                            check_dual_finite(d, &key, src_row)?;
                            d
                        }
                        None => Dual::constant(1.0),
                    };
                    cols[c][out_row] = val;
                }
            }
            Ok(cols)
        }
        Factor::SunAb(_) => {
            let Some(FittedTransform::SunAb(state)) = encoding.transforms.get(&key) else {
                return Err(SoError::FormulaError(format!(
                    "missing fitted sunab state for `{key}`"
                )));
            };
            let cohorts = i64_cols.get(&state.spec.cohort_var).ok_or_else(|| {
                SoError::FormulaError(format!(
                    "missing cached cohort column `{}` for `{key}`",
                    state.spec.cohort_var
                ))
            })?;
            let periods = i64_cols.get(&state.spec.period_var).ok_or_else(|| {
                SoError::FormulaError(format!(
                    "missing cached period column `{}` for `{key}`",
                    state.spec.period_var
                ))
            })?;
            let cell_idx: BTreeMap<(i64, i64), usize> = state
                .cells
                .iter()
                .enumerate()
                .map(|(c, &ge)| (ge, c))
                .collect();
            let mut cols = vec![vec![Dual::constant(0.0); n_kept]; state.cells.len()];
            for (out_row, &src_row) in kept_rows.iter().enumerate() {
                let g = cohorts[src_row].ok_or_else(|| SoError::NonFiniteInput {
                    name: state.spec.cohort_var.clone(),
                    index: src_row,
                })?;
                let t = periods[src_row].ok_or_else(|| SoError::NonFiniteInput {
                    name: state.spec.period_var.clone(),
                    index: src_row,
                })?;
                let e = t.checked_sub(g).ok_or_else(|| {
                    SoError::InvalidInput(format!(
                        "sunab(...): integer overflow computing period ({t}) - cohort ({g}) at row {src_row}"
                    ))
                })?;
                if let Some(&c) = cell_idx.get(&(g, e)) {
                    cols[c][out_row] = Dual::constant(1.0);
                } else {
                    validate_sunab_zero_cell(state, g, e, &key, src_row)?;
                }
            }
            Ok(cols)
        }
        Factor::Dot | Factor::Categorical { .. } => Err(SoError::FormulaError(format!(
            "`{key}` cannot be differentiated as a numeric factor"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use so_core::{MissingPolicy, OwnedColumn, SoError, Table};

    use crate::{BSplineBasis, Formula, FormulaEncoding};

    fn assert_close(got: f64, expected: f64, tol: f64, ctx: &str) {
        assert!(
            got.is_finite() && expected.is_finite(),
            "{ctx}: non-finite comparison got={got}, expected={expected}"
        );
        let scale = expected.abs().max(1.0);
        let err = (got - expected).abs();
        assert!(
            err <= tol * scale,
            "{ctx}: got={got:.16e}, expected={expected:.16e}, err={err:.3e}, tol={:.3e}",
            tol * scale
        );
    }

    /// Independent 4-point central finite difference ($O(h^4)$ truncation error) used solely as a
    /// non-homologous cross-check on spline/orthogonal-poly derivatives.
    fn central_fd_column(
        enc: &FormulaEncoding,
        base_x: &[f64],
        z: &[f64],
        cat: &OwnedColumn,
        col_idx: usize,
        h: f64,
    ) -> Vec<f64> {
        let eval_at = |shift: f64| -> Vec<f64> {
            let shifted: Vec<f64> = base_x.iter().map(|&v| v + shift).collect();
            let tbl = Table::from_columns([
                ("x", OwnedColumn::F64(shifted)),
                ("z", OwnedColumn::F64(z.to_vec())),
                ("cat", cat.clone()),
            ])
            .unwrap();
            let dm = enc
                .transform_with_policy(&tbl.as_view(), MissingPolicy::Raise)
                .unwrap();
            (0..dm.nrows()).map(|i| dm.x[(i, col_idx)]).collect()
        };
        let fp2 = eval_at(2.0 * h);
        let fp1 = eval_at(h);
        let fm1 = eval_at(-h);
        let fm2 = eval_at(-2.0 * h);
        (0..base_x.len())
            .map(|i| (-fp2[i] + 8.0 * fp1[i] - 8.0 * fm1[i] + fm2[i]) / (12.0 * h))
            .collect()
    }

    fn base_table() -> Table {
        let x = vec![0.6, 1.1, 1.7, 2.3, 2.9, 3.4, 4.1, 4.8, 5.5, 6.2, 7.0, 7.8];
        let z = vec![
            1.5, -0.5, 2.0, 0.8, -1.2, 3.1, 0.4, -0.9, 2.2, 1.1, -0.3, 1.7,
        ];
        let y: Vec<f64> = x
            .iter()
            .zip(z.iter())
            .map(|(&xi, &zi)| 1.0 + 2.0 * xi - 0.5 * zi)
            .collect();
        let cat = OwnedColumn::from_strings(&[
            "a", "b", "c", "a", "b", "c", "a", "b", "c", "a", "b", "c",
        ]);
        let fe = OwnedColumn::I64(vec![1, 1, 2, 2, 3, 3, 4, 4, 1, 2, 3, 4]);
        let z_excl = OwnedColumn::F64(vec![0.1; 12]);
        let flag = OwnedColumn::Bool(vec![
            true, false, true, false, true, false, true, false, true, false, true, false,
        ]);
        Table::from_columns([
            ("y", OwnedColumn::F64(y)),
            ("x", OwnedColumn::F64(x)),
            ("z", OwnedColumn::F64(z)),
            ("cat", cat),
            ("fe", fe),
            ("z_excl", z_excl),
            ("flag", flag),
        ])
        .unwrap()
    }

    #[test]
    fn dual_exact_analytic_derivatives_on_arith_center_scale_interactions_and_offset() {
        let tbl = base_table();
        let view = tbl.as_view();
        let formula = Formula::parse(
            "y ~ x + I(x^3 + log(x)) + I(exp(0.25 * x) / (1 + x^2)) + I(2^x) + center(x) + scale(x) + x:z + x:cat + offset(log(x) + 0.5 * x)",
        )
        .unwrap();
        let dm = formula.materialize(&view, MissingPolicy::Raise).unwrap();
        let eval = dm
            .encoding
            .transform_dual_wrt(&view, "x", MissingPolicy::Raise)
            .unwrap();

        assert_eq!(eval.nrows(), 12);
        assert_eq!(eval.ncols(), dm.ncols());
        assert_eq!(eval.col_names, dm.col_names);

        // Primal design matrix matches `transform` identically.
        for j in 0..eval.ncols() {
            for i in 0..eval.nrows() {
                assert_close(eval.x[(i, j)], dm.x[(i, j)], 1e-14, "primal parity");
            }
        }

        let xs = view.f64_column("x").unwrap();
        let zs = view.f64_column("z").unwrap();
        let Some(crate::FittedTransform::Scale { std, .. }) =
            dm.encoding.transforms.get("scale(x)")
        else {
            panic!("expected scale(x) state");
        };

        let col_idx = |name: &str| eval.col_names.iter().position(|c| c == name).unwrap();
        let idx_int = col_idx("(Intercept)");
        let idx_x = col_idx("x");
        let idx_cube_log = col_idx("I(x^3 + log(x))");
        let idx_quot = col_idx("I(exp(0.25 * x) / (1 + x^2))");
        let idx_pow_exp = col_idx("I(2^x)");
        let idx_center = col_idx("center(x)");
        let idx_scale = col_idx("scale(x)");
        let idx_xz = col_idx("x:z");
        let idx_xcat_b = col_idx("x:cat[T.b]");
        let idx_xcat_c = col_idx("x:cat[T.c]");

        let off = eval.offset.as_ref().unwrap();
        let doff = eval.doffset.as_ref().unwrap();

        for i in 0..12 {
            let x = xs[i];
            let z = zs[i];
            assert_eq!(eval.dx[(i, idx_int)], 0.0);
            assert_close(eval.dx[(i, idx_x)], 1.0, 1e-15, "dx/dx");
            assert_close(
                eval.dx[(i, idx_cube_log)],
                3.0 * x * x + 1.0 / x,
                1e-14,
                "d/dx (x^3 + log(x))",
            );
            let e = (0.25 * x).exp();
            let d_quot = e * (0.25 * (1.0 + x * x) - 2.0 * x) / ((1.0 + x * x).powi(2));
            assert_close(eval.dx[(i, idx_quot)], d_quot, 1e-13, "quotient rule");
            assert_close(
                eval.dx[(i, idx_pow_exp)],
                2.0_f64.powf(x) * 2.0_f64.ln(),
                1e-14,
                "d/dx (2^x)",
            );
            assert_close(eval.dx[(i, idx_center)], 1.0, 1e-15, "d/dx center(x)");
            assert_close(eval.dx[(i, idx_scale)], 1.0 / *std, 1e-14, "d/dx scale(x)");
            assert_close(eval.dx[(i, idx_xz)], z, 1e-15, "d/dx (x:z)");
            let exp_b = if i % 3 == 1 { 1.0 } else { 0.0 };
            let exp_c = if i % 3 == 2 { 1.0 } else { 0.0 };
            assert_close(eval.dx[(i, idx_xcat_b)], exp_b, 1e-15, "d/dx (x:cat[T.b])");
            assert_close(eval.dx[(i, idx_xcat_c)], exp_c, 1e-15, "d/dx (x:cat[T.c])");

            assert_close(off[i], x.ln() + 0.5 * x, 1e-14, "offset val");
            assert_close(doff[i], 1.0 / x + 0.5, 1e-14, "offset deriv");
        }
    }

    #[test]
    fn dual_poly_raw_and_orthogonal_exact_derivatives() {
        let tbl = base_table();
        let view = tbl.as_view();
        let formula = Formula::parse("y ~ poly(x, 3, raw=true) + poly(x, 3)").unwrap();
        let dm = formula.materialize(&view, MissingPolicy::Raise).unwrap();
        let eval = dm
            .encoding
            .transform_dual_wrt(&view, "x", MissingPolicy::Raise)
            .unwrap();

        let xs = view.f64_column("x").unwrap();
        let zs = view.f64_column("z").unwrap();
        let cat = OwnedColumn::from_strings(&[
            "a", "b", "c", "a", "b", "c", "a", "b", "c", "a", "b", "c",
        ]);

        // Raw poly exact derivatives: 1, 2x, 3x^2
        for d in 1_i32..=3 {
            let name = format!("poly(x, 3, raw=true)[{d}]");
            let j = eval.col_names.iter().position(|c| c == &name).unwrap();
            for (i, &x) in xs.iter().enumerate() {
                let expected = f64::from(d) * x.powi(d - 1);
                assert_close(eval.dx[(i, j)], expected, 1e-14, &name);
            }
        }

        // Orthogonal poly exact analytical derivatives from Forsythe recurrence parameters
        let Some(crate::FittedTransform::Poly(poly)) = dm.encoding.transforms.get("poly(x, 3)")
        else {
            panic!("expected orthogonal poly state");
        };
        let j1 = eval
            .col_names
            .iter()
            .position(|c| c == "poly(x, 3)[1]")
            .unwrap();
        let j2 = eval
            .col_names
            .iter()
            .position(|c| c == "poly(x, 3)[2]")
            .unwrap();
        let j3 = eval
            .col_names
            .iter()
            .position(|c| c == "poly(x, 3)[3]")
            .unwrap();

        for (i, &x) in xs.iter().enumerate() {
            let xc = x - poly.mean;
            let a0 = poly.alpha[0];
            let a1 = poly.alpha[1];
            let a2 = poly.alpha[2];
            let r1 = poly.norm2[1] / poly.norm2[0];
            let r2 = poly.norm2[2] / poly.norm2[1];

            // Z_1(xc) = xc - a0 => Z_1' = 1
            let z1 = xc - a0;
            let dz1 = 1.0;
            // Z_2(xc) = (xc - a1) Z_1 - r1 => Z_2' = Z_1 + (xc - a1) Z_1'
            let z2 = (xc - a1) * z1 - r1;
            let dz2 = z1 + (xc - a1) * dz1;
            // Z_3(xc) = (xc - a2) Z_2 - r2 Z_1 => Z_3' = Z_2 + (xc - a2) Z_2' - r2 Z_1'
            let dz3 = z2 + (xc - a2) * dz2 - r2 * dz1;

            assert_close(
                eval.dx[(i, j1)],
                dz1 / poly.norm2[1].sqrt(),
                1e-14,
                "poly[1]",
            );
            assert_close(
                eval.dx[(i, j2)],
                dz2 / poly.norm2[2].sqrt(),
                1e-14,
                "poly[2]",
            );
            assert_close(
                eval.dx[(i, j3)],
                dz3 / poly.norm2[3].sqrt(),
                1e-13,
                "poly[3]",
            );
        }

        // Cross-check against independent 4-pt central FD
        for j in [j1, j2, j3] {
            let fd = central_fd_column(&dm.encoding, xs, zs, &cat, j, 1e-4);
            for i in 0..xs.len() {
                assert_close(eval.dx[(i, j)], fd[i], 1e-10, "poly ortho vs FD");
            }
        }
    }

    #[test]
    fn dual_bspline_and_natural_spline_exact_derivatives_and_boundaries() {
        let tbl = base_table();
        let view = tbl.as_view();
        let formula =
            Formula::parse("y ~ bs(x, 4) + bs(x, 5, degree=3, intercept=true) + ns(x, 4)").unwrap();
        let dm = formula.materialize(&view, MissingPolicy::Raise).unwrap();

        // Evaluate across interior, boundary knots, and outside-boundary extrapolation!
        let probe_x = vec![-0.5, 0.6, 1.35, 2.8, 4.2, 6.1, 7.8, 9.2];
        let probe_z = vec![0.0; probe_x.len()];
        let probe_cat = OwnedColumn::from_strings(&["a"; 8]);
        let probe_tbl = Table::from_columns([
            ("x", OwnedColumn::F64(probe_x.clone())),
            ("z", OwnedColumn::F64(probe_z.clone())),
            ("cat", probe_cat.clone()),
        ])
        .unwrap();

        let eval = dm
            .encoding
            .transform_dual_wrt(&probe_tbl.as_view(), "x", MissingPolicy::Raise)
            .unwrap();

        // Exact partition-of-unity derivative identity: sum_j B_j(x) = 1 => sum_j B'_j(x) == 0.
        let bs_int_cols: Vec<usize> = (1..=5)
            .map(|k| {
                let name = format!("bs(x, 5, degree=3, intercept=true)[{k}]");
                eval.col_names.iter().position(|c| c == &name).unwrap()
            })
            .collect();
        for i in 0..probe_x.len() {
            let dsum: f64 = bs_int_cols.iter().map(|&j| eval.dx[(i, j)]).sum();
            assert!(
                dsum.abs() < 1e-13,
                "B-spline partition-of-unity derivative sum != 0 at row {i}: {dsum:.3e}"
            );
        }

        // Cross-check every bs and ns column against 4-pt central FD (avoiding exact boundary
        // knot for FD stencil on bs where extrapolation meets interior smoothly for C^2 cubic).
        for j in 1..eval.ncols() {
            let fd = central_fd_column(&dm.encoding, &probe_x, &probe_z, &probe_cat, j, 1e-4);
            for i in 0..probe_x.len() {
                assert_close(
                    eval.dx[(i, j)],
                    fd[i],
                    1e-9,
                    &format!("spline {} row {i}", eval.col_names[j]),
                );
            }
        }

        // Natural spline linear extrapolation: derivative at x = -0.5 equals derivative at x = 0.6
        // (left boundary knot), and derivative at x = 9.2 equals derivative at x = 7.8 (right knot)!
        for k in 1..=4 {
            let name = format!("ns(x, 4)[{k}]");
            let j = eval.col_names.iter().position(|c| c == &name).unwrap();
            assert_close(eval.dx[(0, j)], eval.dx[(1, j)], 1e-14, "ns left C1");
            assert_close(eval.dx[(7, j)], eval.dx[(6, j)], 1e-14, "ns right C1");
        }
    }

    #[test]
    fn dual_scale_extreme_exponent_equilibration() {
        let big = 1e304_f64;
        let x = vec![-2.0 * big, -big, big, 2.0 * big];
        let y = vec![1.0, 2.0, 3.0, 4.0];
        let tbl =
            Table::from_columns([("y", OwnedColumn::F64(y)), ("x", OwnedColumn::F64(x))]).unwrap();
        let dm = Formula::parse("y ~ scale(x)")
            .unwrap()
            .materialize(&tbl.as_view(), MissingPolicy::Raise)
            .unwrap();
        let eval = dm
            .encoding
            .transform_dual_wrt(&tbl.as_view(), "x", MissingPolicy::Raise)
            .unwrap();

        let Some(crate::FittedTransform::Scale { std, .. }) =
            dm.encoding.transforms.get("scale(x)")
        else {
            panic!("expected scale(x) state");
        };
        let expected_deriv = 1.0 / *std;
        for i in 0..4 {
            assert!(eval.x[(i, 1)].is_finite());
            assert_close(
                eval.dx[(i, 1)],
                expected_deriv,
                1e-13,
                "extreme scale deriv",
            );
        }
    }

    #[test]
    fn dual_predictor_only_and_adr005_missing_and_kink_refusals() {
        let tbl = base_table();
        let view = tbl.as_view();

        // 1. Predictor-only: formula has lhs + FE + IV; newdata omits y, fe, z_excl (or has unseen FE / NaN in y)!
        let f_multi = Formula::parse("y ~ x + C(cat) | fe | (z ~ z_excl)").unwrap();
        let dm_multi = f_multi.materialize(&view, MissingPolicy::Raise).unwrap();
        let pred_only = dm_multi.encoding.predictor_only(false, true);
        assert!(pred_only.lhs.is_none());
        assert!(pred_only.fe_specs.is_empty());
        assert!(pred_only.iv_endog.is_none());
        assert!(pred_only.iv_instruments.is_none());

        let newdata = Table::from_columns([
            ("y", OwnedColumn::F64(vec![f64::NAN, f64::INFINITY])),
            ("x", OwnedColumn::F64(vec![2.0, 3.0])),
            ("z", OwnedColumn::F64(vec![0.5, 1.5])),
            ("cat", OwnedColumn::from_strings(&["a", "b"])),
            ("fe", OwnedColumn::I64(vec![999_999, 888_888])),
        ])
        .unwrap();
        let eval = dm_multi
            .encoding
            .transform_dual_wrt(&newdata.as_view(), "x", MissingPolicy::Raise)
            .unwrap();
        assert_eq!(eval.nrows(), 2);
        assert_eq!(eval.kept_rows, vec![0, 1]);
        assert_close(eval.dx[(0, 0)], 1.0, 1e-15, "predictor-only dx");
        assert!(eval.iv_endog.is_some());

        // When `predictor_only(false, true)` clears `iv_endog`, `z` is not even needed.
        let newdata_no_iv = Table::from_columns([
            ("y", OwnedColumn::F64(vec![f64::NAN, f64::INFINITY])),
            ("x", OwnedColumn::F64(vec![2.0, 3.0])),
            ("cat", OwnedColumn::from_strings(&["a", "b"])),
            ("fe", OwnedColumn::I64(vec![999_999, 888_888])),
        ])
        .unwrap();
        let eval_no_iv = pred_only
            .transform_dual_wrt(&newdata_no_iv.as_view(), "x", MissingPolicy::Raise)
            .unwrap();
        assert!(eval_no_iv.iv_endog.is_none());
        assert_close(eval_no_iv.dx[(0, 0)], 1.0, 1e-15, "pred_only dx");

        // 2. MissingPolicy::Propagate refused
        assert!(matches!(
            dm_multi
                .encoding
                .transform_dual_wrt(&newdata.as_view(), "x", MissingPolicy::Propagate),
            Err(SoError::InvalidInput(_))
        ));

        // 3. Categorical, Bool, and missing variable refused with InvalidInput
        assert!(matches!(
            dm_multi
                .encoding
                .transform_dual_wrt(&view, "cat", MissingPolicy::Raise),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            dm_multi
                .encoding
                .transform_dual_wrt(&view, "nonexistent", MissingPolicy::Raise),
            Err(SoError::InvalidInput(_))
        ));

        let f_bool = Formula::parse("y ~ flag + x").unwrap();
        let dm_bool = f_bool.materialize(&view, MissingPolicy::Raise).unwrap();
        assert!(matches!(
            dm_bool
                .encoding
                .transform_dual_wrt(&view, "flag", MissingPolicy::Raise),
            Err(SoError::InvalidInput(_))
        ));

        // 4. Unconditional ±Inf rejection even under MissingPolicy::Omit
        let inf_tbl = Table::from_columns([
            ("x", OwnedColumn::F64(vec![1.0, f64::INFINITY, 3.0])),
            ("cat", OwnedColumn::from_strings(&["a", "b", "a"])),
        ])
        .unwrap();
        assert!(matches!(
            dm_multi
                .encoding
                .transform_dual_wrt(&inf_tbl.as_view(), "x", MissingPolicy::Omit),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));

        // 5. Kink refusals: abs(0.0), sqrt(0.0), I(x^0.5) at 0.0, and degree-1 bs at interior knot!
        let f_abs = Formula::parse("y ~ abs(x) + z").unwrap();
        let dm_abs = f_abs.materialize(&view, MissingPolicy::Raise).unwrap();
        let kink_tbl = Table::from_columns([
            ("x", OwnedColumn::F64(vec![-2.0, 0.0, 3.0])),
            ("z", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
        ])
        .unwrap();
        assert!(matches!(
            dm_abs
                .encoding
                .transform_dual_wrt(&kink_tbl.as_view(), "x", MissingPolicy::Raise),
            Err(SoError::InvalidInput(_))
        ));
        // Differentiating w.r.t. `z` while `x == 0.0` is smooth (u.deriv == 0) and succeeds!
        let ok_z = dm_abs
            .encoding
            .transform_dual_wrt(&kink_tbl.as_view(), "z", MissingPolicy::Raise)
            .unwrap();
        assert_eq!(ok_z.dx[(1, 1)], 0.0);
        assert_eq!(ok_z.dx[(1, 2)], 1.0);

        // Omitting the kink row via MissingPolicy::Omit on `z = NaN` succeeds cleanly!
        let omit_kink_tbl = Table::from_columns([
            ("x", OwnedColumn::F64(vec![-2.0, 0.0, 3.0])),
            ("z", OwnedColumn::F64(vec![1.0, f64::NAN, 3.0])),
        ])
        .unwrap();
        let ok_omit = dm_abs
            .encoding
            .transform_dual_wrt(&omit_kink_tbl.as_view(), "x", MissingPolicy::Omit)
            .unwrap();
        assert_eq!(ok_omit.kept_rows, vec![0, 2]);
        assert_close(ok_omit.dx[(0, 1)], -1.0, 1e-15, "abs'(-2)");
        assert_close(ok_omit.dx[(1, 1)], 1.0, 1e-15, "abs'(3)");

        // sqrt(0.0) and x^0.5 at 0.0
        let f_sqrt = Formula::parse("y ~ sqrt(x)").unwrap();
        let dm_sqrt = f_sqrt.materialize(&view, MissingPolicy::Raise).unwrap();
        assert!(matches!(
            dm_sqrt
                .encoding
                .transform_dual_wrt(&kink_tbl.as_view(), "x", MissingPolicy::Raise),
            Err(SoError::InvalidInput(_))
        ));
        let f_pow = Formula::parse("y ~ I(x^0.5)").unwrap();
        let dm_pow = f_pow.materialize(&view, MissingPolicy::Raise).unwrap();
        let zero_tbl = Table::from_columns([("x", OwnedColumn::F64(vec![1.0, 0.0, 4.0]))]).unwrap();
        assert!(matches!(
            dm_pow
                .encoding
                .transform_dual_wrt(&zero_tbl.as_view(), "x", MissingPolicy::Raise),
            Err(SoError::InvalidInput(_))
        ));

        // Degree-1 B-spline at interior knot -> InvalidInput
        let f_bs1 = Formula::parse("y ~ bs(x, 3, degree=1)").unwrap();
        let dm_bs1 = f_bs1.materialize(&view, MissingPolicy::Raise).unwrap();
        let Some(crate::FittedTransform::BSpline(bs1)) =
            dm_bs1.encoding.transforms.get("bs(x, 3, degree=1)")
        else {
            panic!("expected bs1 state");
        };
        let knot = bs1.interior_knots()[0];
        let knot_tbl = Table::from_columns([("x", OwnedColumn::F64(vec![knot]))]).unwrap();
        assert!(matches!(
            dm_bs1
                .encoding
                .transform_dual_wrt(&knot_tbl.as_view(), "x", MissingPolicy::Raise),
            Err(SoError::InvalidInput(_))
        ));
        // Sanity check: BSplineBasis::from_knots also guards interior knot directly
        let bs_deg1 = BSplineBasis::from_knots([0.0, 10.0], vec![5.0], 1, true).unwrap();
        assert!(matches!(
            bs_deg1.eval_dual_scalar_checked(so_autodiff::Dual::variable(5.0), "bs1", 0),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn round2_iv_endog_dual_and_lossless_i64_regressions() {
        // S1.1: IV formula with nonlinear endogenous structural regressors `d + I(d^2)`.
        let tbl = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0])),
            ("x1", OwnedColumn::F64(vec![0.5, 1.0, 1.5, 2.0, 2.5])),
            ("d", OwnedColumn::F64(vec![1.2, 2.3, 3.4, 4.5, 5.6])),
            ("z1", OwnedColumn::F64(vec![0.1, 0.2, 0.3, 0.4, 0.5])),
            ("z2", OwnedColumn::F64(vec![1.0, 0.0, 1.0, 0.0, 1.0])),
            (
                "fe",
                OwnedColumn::I64(vec![
                    1_i64 << 60,
                    (1_i64 << 60) + 1,
                    1_i64 << 60,
                    (1_i64 << 60) + 1,
                    1_i64 << 60,
                ]),
            ),
        ])
        .unwrap();
        let f_iv = Formula::parse("y ~ x1 | fe | (d + I(d^2) ~ z1 + z2)").unwrap();
        let dm_iv = f_iv
            .materialize(&tbl.as_view(), MissingPolicy::Raise)
            .unwrap();

        // Differentiate w.r.t. endogenous `d` (ignoring absent `y`, `fe`, `z1`, `z2`!).
        let new_iv = Table::from_columns([
            ("x1", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
            ("d", OwnedColumn::F64(vec![2.0, 3.5, -1.5])),
        ])
        .unwrap();
        let eval_d = dm_iv
            .encoding
            .transform_dual_wrt(&new_iv.as_view(), "d", MissingPolicy::Raise)
            .unwrap();
        assert_eq!(eval_d.nrows(), 3);
        assert_eq!(eval_d.col_names, vec!["x1"]);
        for i in 0..3 {
            assert_eq!(eval_d.dx[(i, 0)], 0.0);
        }
        let (x_endog, dx_endog, endog_names) = eval_d.iv_endog.as_ref().expect("iv_endog present");
        assert_eq!(endog_names, &["d", "I(d^2)"]);
        let ds = [2.0, 3.5, -1.5];
        for (i, &dv) in ds.iter().enumerate() {
            assert_close(x_endog[(i, 0)], dv, 1e-15, "endog d");
            assert_close(x_endog[(i, 1)], dv * dv, 1e-14, "endog d^2");
            assert_close(dx_endog[(i, 0)], 1.0, 1e-15, "dd/dd");
            assert_close(dx_endog[(i, 1)], 2.0 * dv, 1e-14, "d(d^2)/dd");
        }

        // S1.2: NaN in `d` under `MissingPolicy::Omit` when differentiating w.r.t. `x1` omits row 1
        // cleanly across both `x`/`dx` and `iv_endog`!
        let omit_iv = Table::from_columns([
            ("x1", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
            ("d", OwnedColumn::F64(vec![2.0, f64::NAN, 4.0])),
        ])
        .unwrap();
        let eval_x1 = dm_iv
            .encoding
            .transform_dual_wrt(&omit_iv.as_view(), "x1", MissingPolicy::Omit)
            .unwrap();
        assert_eq!(eval_x1.kept_rows, vec![0, 2]);
        assert_eq!(eval_x1.nrows(), 2);
        let (xe_omit, dxe_omit, _) = eval_x1.iv_endog.as_ref().expect("iv_endog present");
        assert_eq!(xe_omit.nrows(), 2);
        assert_close(xe_omit[(0, 0)], 2.0, 1e-15, "kept row 0 endog");
        assert_close(xe_omit[(1, 0)], 4.0, 1e-15, "kept row 2 endog");
        assert_eq!(dxe_omit[(0, 0)], 0.0);
        assert_eq!(dxe_omit[(1, 0)], 0.0);
        assert_close(eval_x1.dx[(0, 0)], 1.0, 1e-15, "dx1/dx1");
        assert_close(eval_x1.dx[(1, 0)], 1.0, 1e-15, "dx1/dx1");

        // S1.3: Variable appearing categorically ONLY in `iv_instruments` (`C(z2)`) does NOT
        // block differentiating w.r.t. numeric `z2` in `main`!
        let f_cat_instr = Formula::parse("y ~ x1 + z2 | (d ~ z1 + C(z2))").unwrap();
        let dm_cat_instr = f_cat_instr
            .materialize(&tbl.as_view(), MissingPolicy::Raise)
            .unwrap();
        assert!(dm_cat_instr.encoding.categorical_levels.contains_key("z2"));
        let eval_z2 = dm_cat_instr
            .encoding
            .transform_dual_wrt(&tbl.as_view(), "z2", MissingPolicy::Raise)
            .unwrap();
        let idx_z2 = eval_z2.col_names.iter().position(|c| c == "z2").unwrap();
        assert_close(eval_z2.dx[(0, idx_z2)], 1.0, 1e-15, "numeric z2 in main");

        // S2: Lossless I64 guard in `column_to_f64_vec` rejects `|v| > 2^53` on numeric columns
        // while keeping arbitrary 64-bit `I64` FE/categorical IDs (`1 << 60` above) unrestricted.
        let fit_tbl = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
            ("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
        ])
        .unwrap();
        let dm_sq = Formula::parse("y ~ I(x^2)")
            .unwrap()
            .materialize(&fit_tbl.as_view(), MissingPolicy::Raise)
            .unwrap();

        let lossy_i64 =
            Table::from_columns([("x", OwnedColumn::I64(vec![1_i64 << 60, (1_i64 << 60) + 1]))])
                .unwrap();
        assert!(matches!(
            dm_sq
                .encoding
                .transform_dual_wrt(&lossy_i64.as_view(), "x", MissingPolicy::Raise),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            dm_sq
                .encoding
                .transform_with_policy(&lossy_i64.as_view(), MissingPolicy::Raise),
            Err(SoError::InvalidInput(_))
        ));

        // Exact boundary ±2^53 succeeds, while ±(2^53 + 1) fails.
        let exact_bound =
            Table::from_columns([("x", OwnedColumn::I64(vec![-(1_i64 << 53), 1_i64 << 53]))])
                .unwrap();
        let dm_lin = Formula::parse("y ~ x")
            .unwrap()
            .materialize(&fit_tbl.as_view(), MissingPolicy::Raise)
            .unwrap();
        assert!(
            dm_lin
                .encoding
                .transform_dual_wrt(&exact_bound.as_view(), "x", MissingPolicy::Raise)
                .is_ok()
        );
        let over_bound =
            Table::from_columns([("x", OwnedColumn::I64(vec![-(1_i64 << 53) - 1]))]).unwrap();
        assert!(matches!(
            dm_lin
                .encoding
                .transform_dual_wrt(&over_bound.as_view(), "x", MissingPolicy::Raise),
            Err(SoError::InvalidInput(_))
        ));
    }
}
