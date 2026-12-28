//! Thin PyO3 bindings for `so-infer::post` (`statoxide.post`):
//! exact automatic-differentiation post-estimation (`predictions`, `avg_predictions`,
//! `comparisons`, `avg_comparisons`, `slopes`, `avg_slopes`, `hypotheses` + Schuirmann TOST,
//! and `datagrid`) across regression, panel, IV, and survival model handles.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use so_autodiff::Dual;
use so_core::{
    CoefficientRow, ColumnView, MissingPolicy, SoError, SoResult, SummaryTable, Table, TableView,
};
use so_formula::Factor;
use so_infer::{
    ContrastKind, DataGridOptions, DifferentiablePredictor, GridMode, GridValue, HypothesisOptions,
    HypothesisResult, HypothesisTarget, InferenceDist, PostOptions, PostResult, PredictScale,
    SlopeKind, VariableShift, VarianceScope, avg_comparisons as core_avg_comparisons,
    avg_predictions as core_avg_predictions, avg_slopes as core_avg_slopes,
    comparisons as core_comparisons, datagrid as core_datagrid,
    datagrid_for_model as core_datagrid_for_model, hypotheses as core_hypotheses,
    predictions as core_predictions, slopes as core_slopes,
};
use so_panel::{FeGlmFit, FeNegBinFit, FeOlsFit, IvFit};
use so_reg::{GlmFit, LinearFit};
use so_survival::{AftFit, CoxPhFit};

use crate::arrow_bridge::{extract_table, extract_table_selected};
use crate::numpy_bridge::{
    Array1F64, mat_to_pyarray2, reject_numpy_masked, vec_bool_to_pyarray1, vec_f64_to_pyarray1,
    vec_i64_to_pyarray1, vec_usize_to_pyarray1,
};
use crate::panel::{PyFeGlmResult, PyFeNegBinResult, PyFeOlsResult, PyIvResult};
use crate::reg::{PyGlmResult, PyLinearResult};
use crate::result_common::{
    PySummaryTable, dict_to_pandas, dict_to_polars, extract_f64_no_bool_py,
    extract_opt_f64_no_bool_py, is_py_or_np_bool, parse_opt_missing_policy, weight_kind_label,
};
use crate::survival::{PyAftResult, PyCoxPhResult};
use crate::{parse_typed_weights, so_err_to_py};

// ---------------------------------------------------------------------------
// Owned model dispatchers (Send + Sync for GIL-free py.detach execution)
// ---------------------------------------------------------------------------

enum PostModel {
    Linear(Arc<LinearFit>),
    Glm(Arc<GlmFit>),
    FeOls(Arc<FeOlsFit>),
    FeGlm(Arc<FeGlmFit>),
    FeNegBin(Arc<FeNegBinFit>),
    Iv(Arc<IvFit>),
    CoxPh(Arc<CoxPhFit>),
    Aft(Arc<AftFit>),
}

impl PostModel {
    fn as_predictor(&self) -> &dyn DifferentiablePredictor {
        match self {
            Self::Linear(f) => f.as_ref(),
            Self::Glm(f) => f.as_ref(),
            Self::FeOls(f) => f.as_ref(),
            Self::FeGlm(f) => f.as_ref(),
            Self::FeNegBin(f) => f.as_ref(),
            Self::Iv(f) => f.as_ref(),
            Self::CoxPh(f) => f.as_ref(),
            Self::Aft(f) => f.as_ref(),
        }
    }

    fn as_hypothesis_target(&self) -> &dyn HypothesisTarget {
        match self {
            Self::Linear(f) => f.as_ref(),
            Self::Glm(f) => f.as_ref(),
            Self::FeOls(f) => f.as_ref(),
            Self::FeGlm(f) => f.as_ref(),
            Self::FeNegBin(f) => f.as_ref(),
            Self::Iv(f) => f.as_ref(),
            Self::CoxPh(f) => f.as_ref(),
            Self::Aft(f) => f.as_ref(),
        }
    }
}

enum HypTarget {
    Model(PostModel),
    Post(Arc<PostResult>),
}

impl HypTarget {
    fn as_target(&self) -> &dyn HypothesisTarget {
        match self {
            Self::Model(m) => m.as_hypothesis_target(),
            Self::Post(p) => p.as_ref(),
        }
    }
}

fn extract_post_model(obj: &Bound<'_, PyAny>) -> PyResult<PostModel> {
    if let Ok(r) = obj.cast::<PyLinearResult>() {
        return Ok(PostModel::Linear(Arc::clone(&r.get().fit)));
    }
    if let Ok(r) = obj.cast::<PyGlmResult>() {
        return Ok(PostModel::Glm(Arc::clone(&r.get().fit)));
    }
    if let Ok(r) = obj.cast::<PyFeOlsResult>() {
        return Ok(PostModel::FeOls(Arc::clone(&r.get().fit)));
    }
    if let Ok(r) = obj.cast::<PyFeGlmResult>() {
        return Ok(PostModel::FeGlm(Arc::clone(&r.get().fit)));
    }
    if let Ok(r) = obj.cast::<PyFeNegBinResult>() {
        return Ok(PostModel::FeNegBin(Arc::clone(&r.get().fit)));
    }
    if let Ok(r) = obj.cast::<PyIvResult>() {
        return Ok(PostModel::Iv(Arc::clone(&r.get().fit)));
    }
    if let Ok(r) = obj.cast::<PyCoxPhResult>() {
        return Ok(PostModel::CoxPh(Arc::clone(&r.get().fit)));
    }
    if let Ok(r) = obj.cast::<PyAftResult>() {
        return Ok(PostModel::Aft(Arc::clone(&r.get().fit)));
    }
    Err(PyTypeError::new_err(
        "expected a supported fitted model handle (LinearResult, GlmResult, FeOlsResult, FeGlmResult, FeNegBinResult, IvResult, CoxPhResult, or AftResult)",
    ))
}

fn extract_hyp_target(obj: &Bound<'_, PyAny>) -> PyResult<HypTarget> {
    if let Ok(r) = obj.cast::<PyPostResult>() {
        return Ok(HypTarget::Post(Arc::clone(&r.get().inner)));
    }
    extract_post_model(obj).map(HypTarget::Model).map_err(|_| {
        PyTypeError::new_err(
            "expected a fitted model handle (LinearResult, GlmResult, FeOlsResult, FeGlmResult, FeNegBinResult, IvResult, CoxPhResult, AftResult) or PostResult",
        )
    })
}

/// Collect all table column names referenced by `model`'s predictors and offsets.
/// Returns `None` if an unresolved `.` wildcard exists so the caller falls back to full table
/// extraction.
fn collect_model_referenced_columns(
    model: &dyn DifferentiablePredictor,
    include_offsets: bool,
) -> Option<IndexSet<String>> {
    let mut referenced = IndexSet::new();
    if let Some(formula_enc) = model.formula_encoding() {
        let iv_blk = if model.include_iv_endog_in_predictors() {
            formula_enc.iv_endog.as_ref()
        } else {
            None
        };
        for blk in std::iter::once(&formula_enc.main).chain(iv_blk) {
            for term in &blk.terms {
                for ef in &term.factors {
                    if matches!(ef.factor, Factor::Dot) {
                        return None;
                    }
                    if let Some(cat) = &ef.categorical {
                        referenced.insert(cat.var.clone());
                    } else {
                        ef.factor.referenced_vars(&mut referenced);
                    }
                }
            }
        }
        if include_offsets {
            for off in &formula_enc.offsets {
                off.referenced_vars(&mut referenced);
            }
        }
    } else {
        for name in model.raw_predictor_names() {
            if name != "(Intercept)" {
                referenced.insert(name.clone());
            }
        }
    }
    Some(referenced)
}

/// Extract only columns referenced by `model` plus `extra_cols` (e.g., `variable`, `by`, or
/// `overrides.keys()`), falling back to full `extract_table` if an unresolved wildcard exists.
fn extract_table_for_model<'a>(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    model: &dyn DifferentiablePredictor,
    include_offsets: bool,
    extra_cols: impl IntoIterator<Item = &'a str>,
) -> PyResult<Table> {
    let Some(referenced) = collect_model_referenced_columns(model, include_offsets) else {
        return extract_table(py, obj);
    };
    let mut wanted: HashSet<&str> = referenced.iter().map(String::as_str).collect();
    for col in extra_cols {
        wanted.insert(col);
    }
    extract_table_selected(py, obj, &wanted)
}

// ---------------------------------------------------------------------------
// Strict input parsers (PyBool / np.bool_ guards)
// ---------------------------------------------------------------------------

fn extract_strict_opt_bool(obj: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<Option<bool>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if !is_py_or_np_bool(val) {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a bool or None"
        )));
    }
    Ok(Some(val.extract::<bool>()?))
}

fn extract_strict_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<bool> {
    if !is_py_or_np_bool(obj) {
        return Err(PyTypeError::new_err(format!("`{name}` must be a bool")));
    }
    obj.extract::<bool>()
}

fn extract_f64_vec_no_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    reject_numpy_masked(obj, name)?;
    if obj.extract::<PyReadonlyArray1<'_, bool>>().is_ok() {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a numeric float64 array or sequence, not bool"
        )));
    }
    if is_py_or_np_bool(obj) {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a 1D numeric sequence, not bool"
        )));
    }
    // Reject Python list/tuple containing bool/np.bool_ elements before Array1F64 extraction.
    if obj.extract::<PyReadonlyArray1<'_, f64>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, i64>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, i32>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, f32>>().is_err()
        && let Ok(iter) = obj.try_iter()
    {
        for item in iter {
            let elem = item?;
            if is_py_or_np_bool(&elem) {
                return Err(PyTypeError::new_err(format!(
                    "`{name}` elements must be numeric, not bool"
                )));
            }
        }
    }
    let arr = Array1F64::extract(obj)?;
    Ok(arr.as_slice()?.to_vec())
}

fn extract_opt_f64_vec_no_bool(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<Option<Vec<f64>>> {
    match obj {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => Ok(Some(extract_f64_vec_no_bool(v, name)?)),
    }
}

fn parse_scale(scale: &str) -> PyResult<PredictScale> {
    match scale.to_ascii_lowercase().as_str() {
        "response" | "mean" | "mu" => Ok(PredictScale::Response),
        "link" | "linear" | "eta" => Ok(PredictScale::Link),
        other => Err(PyValueError::new_err(format!(
            "invalid scale `{other}` (expected 'response' or 'link')"
        ))),
    }
}

fn parse_slope_kind(kind: &str) -> PyResult<SlopeKind> {
    match kind.to_ascii_lowercase().as_str() {
        "dydx" | "dy/dx" => Ok(SlopeKind::DyDx),
        "eyex" | "ey/ex" => Ok(SlopeKind::EyEx),
        "eydx" | "ey/dx" => Ok(SlopeKind::EyDx),
        "dyex" | "dy/ex" => Ok(SlopeKind::DyEx),
        other => Err(PyValueError::new_err(format!(
            "invalid slope kind `{other}` (expected 'dydx', 'eyex', 'eydx', or 'dyex')"
        ))),
    }
}

fn parse_grid_mode(mode: &str) -> PyResult<GridMode> {
    match mode.to_ascii_lowercase().as_str() {
        "mean_or_mode" | "typical" | "default" => Ok(GridMode::MeanOrMode),
        "balanced" => Ok(GridMode::Balanced),
        "counterfactual" => Ok(GridMode::Counterfactual),
        other => Err(PyValueError::new_err(format!(
            "invalid datagrid mode `{other}` (expected 'mean_or_mode', 'balanced', or 'counterfactual')"
        ))),
    }
}

fn parse_inference_dist(
    dist: Option<&str>,
    df: Option<f64>,
    model_df: Option<f64>,
) -> PyResult<Option<InferenceDist>> {
    match dist.map(str::to_ascii_lowercase).as_deref() {
        None => {
            if let Some(d) = df {
                let id = InferenceDist::StudentT(d);
                id.validate().map_err(so_err_to_py)?;
                Ok(Some(id))
            } else {
                Ok(None)
            }
        }
        Some("normal" | "z") => {
            if df.is_some() {
                return Err(PyValueError::new_err(
                    "`df` cannot be specified when dist='normal'",
                ));
            }
            Ok(Some(InferenceDist::Normal))
        }
        Some("t" | "student_t" | "studentt") => {
            let resolved = df.or(model_df).ok_or_else(|| {
                PyValueError::new_err(
                    "dist='student_t' requires `df` or a model with finite residual degrees of freedom",
                )
            })?;
            let id = InferenceDist::StudentT(resolved);
            id.validate().map_err(so_err_to_py)?;
            Ok(Some(id))
        }
        Some(other) => Err(PyValueError::new_err(format!(
            "invalid dist `{other}` (expected 'normal' or 'student_t')"
        ))),
    }
}

fn parse_equivalence(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<(f64, f64)>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyString>() || is_py_or_np_bool(val) {
        return Err(PyTypeError::new_err(
            "`equivalence` must be a 2-tuple of floats (low, high) or None",
        ));
    }
    let items: Vec<Bound<'_, PyAny>> = val
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err("`equivalence` must be a 2-tuple of floats (low, high) or None")
        })?
        .collect::<PyResult<Vec<_>>>()?;
    if items.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "`equivalence` must contain exactly 2 bounds (low, high), got {}",
            items.len()
        )));
    }
    let lo = extract_f64_no_bool_py(&items[0])?;
    let hi = extract_f64_no_bool_py(&items[1])?;
    Ok(Some((lo, hi)))
}

fn parse_by_cols(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    let Some(val) = obj else {
        return Ok(Vec::new());
    };
    if val.is_none() {
        return Ok(Vec::new());
    }
    if let Ok(s) = val.extract::<String>() {
        return Ok(vec![s]);
    }
    if let Ok(v) = val.extract::<Vec<String>>() {
        return Ok(v);
    }
    Err(PyTypeError::new_err(
        "`by` must be None, a column name string, or a sequence of column name strings",
    ))
}

fn parse_expressions(obj: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if let Ok(s) = obj.extract::<String>() {
        return Ok(vec![s]);
    }
    if let Ok(v) = obj.extract::<Vec<String>>() {
        return Ok(v);
    }
    Err(PyTypeError::new_err(
        "`expressions` must be a constraint string or a sequence of constraint strings",
    ))
}

fn parse_shift(
    obj: Option<&Bound<'_, PyAny>>,
    table: &TableView<'_>,
    variable: &str,
) -> PyResult<VariableShift> {
    let Some(val) = obj else {
        // Default: FactorReference for Categorical/Bool, Unit for numeric.
        if let Ok(col) = table.column(variable)
            && matches!(col, ColumnView::Bool(_) | ColumnView::Categorical { .. })
        {
            return Ok(VariableShift::FactorReference);
        }
        return Ok(VariableShift::Unit);
    };
    if val.is_none() {
        if let Ok(col) = table.column(variable)
            && matches!(col, ColumnView::Bool(_) | ColumnView::Categorical { .. })
        {
            return Ok(VariableShift::FactorReference);
        }
        return Ok(VariableShift::Unit);
    }
    if is_py_or_np_bool(val) {
        return Err(PyTypeError::new_err(
            "`shift` must be a keyword string, nonzero float step, or 2-tuple (low, high), not bool",
        ));
    }
    if let Ok(s) = val.extract::<String>() {
        return match s.to_ascii_lowercase().as_str() {
            "unit" => Ok(VariableShift::Unit),
            "sd" => Ok(VariableShift::Sd),
            "iqr" => Ok(VariableShift::Iqr),
            "minmax" | "min_max" => Ok(VariableShift::MinMax),
            "reference" | "factor_reference" => Ok(VariableShift::FactorReference),
            "pairwise" | "factor_pairwise" => Ok(VariableShift::FactorPairwise),
            "sequential" | "factor_sequential" => Ok(VariableShift::FactorSequential),
            other => Err(PyValueError::new_err(format!(
                "invalid shift `{other}` (expected 'unit', 'sd', 'iqr', 'minmax', 'reference', 'pairwise', 'sequential', a float step, or a 2-tuple)"
            ))),
        };
    }
    if let Ok(delta) = val.extract::<f64>() {
        return Ok(VariableShift::Step(delta));
    }
    let items: Vec<Bound<'_, PyAny>> = val
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(
                "`shift` must be a keyword string, nonzero float step, or 2-tuple (low, high)",
            )
        })?
        .collect::<PyResult<Vec<_>>>()?;
    if items.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "`shift` tuple must have length 2 (low, high), got {}",
            items.len()
        )));
    }
    if let (Ok(a), Ok(b)) = (items[0].extract::<String>(), items[1].extract::<String>()) {
        return Ok(VariableShift::Levels(a, b));
    }
    if matches!(table.column(variable), Ok(ColumnView::Bool(_)))
        && is_py_or_np_bool(&items[0])
        && is_py_or_np_bool(&items[1])
    {
        let b0 = items[0].is_truthy()?;
        let b1 = items[1].is_truthy()?;
        return Ok(VariableShift::Levels(
            if b0 { "true" } else { "false" }.to_owned(),
            if b1 { "true" } else { "false" }.to_owned(),
        ));
    }
    let low = extract_f64_no_bool_py(&items[0])?;
    let high = extract_f64_no_bool_py(&items[1])?;
    Ok(VariableShift::Values(low, high))
}

// ---------------------------------------------------------------------------
// Safe recursive-descent Dual contrast AST for `ContrastKind::Custom`
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum CExpr {
    Const(f64),
    P1,
    P0,
    Neg(Box<CExpr>),
    Add(Box<CExpr>, Box<CExpr>),
    Sub(Box<CExpr>, Box<CExpr>),
    Mul(Box<CExpr>, Box<CExpr>),
    Div(Box<CExpr>, Box<CExpr>),
    Pow(Box<CExpr>, Box<CExpr>),
    Call(String, Box<CExpr>),
}

#[derive(Debug, Clone, PartialEq)]
enum CTok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
}

fn tokenize_contrast(src: &str) -> PyResult<Vec<CTok>> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut toks = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if toks.len() >= 1024 {
            return Err(PyValueError::new_err(
                "custom contrast expression exceeds maximum token count (1024)",
            ));
        }
        match b {
            b'+' => {
                toks.push(CTok::Plus);
                i += 1;
            }
            b'-' => {
                toks.push(CTok::Minus);
                i += 1;
            }
            b'*' => {
                toks.push(CTok::Star);
                i += 1;
            }
            b'/' => {
                toks.push(CTok::Slash);
                i += 1;
            }
            b'^' => {
                toks.push(CTok::Caret);
                i += 1;
            }
            b'(' => {
                toks.push(CTok::LParen);
                i += 1;
            }
            b')' => {
                toks.push(CTok::RParen);
                i += 1;
            }
            c if c.is_ascii_digit()
                || (c == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit()) =>
            {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < bytes.len() && bytes[i] == b'.' {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    let exp_start = i;
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let digits_start = i;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == digits_start {
                        return Err(PyValueError::new_err(format!(
                            "invalid scientific-notation literal `{}`",
                            &src[start..i.max(exp_start + 1)]
                        )));
                    }
                }
                let raw = &src[start..i];
                let v: f64 = raw.parse().map_err(|_| {
                    PyValueError::new_err(format!("invalid numeric literal `{raw}`"))
                })?;
                if !v.is_finite() {
                    return Err(PyValueError::new_err("non-finite literal in contrast"));
                }
                toks.push(CTok::Num(v));
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                toks.push(CTok::Ident(src[start..i].to_owned()));
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unexpected character `{}` in custom contrast expression",
                    other as char
                )));
            }
        }
    }
    if toks.is_empty() {
        return Err(PyValueError::new_err("custom contrast must not be empty"));
    }
    Ok(toks)
}

struct CParser {
    toks: Vec<CTok>,
    pos: usize,
}

impl CParser {
    fn peek(&self) -> Option<&CTok> {
        self.toks.get(self.pos)
    }

    fn parse_add(&mut self, depth: usize) -> PyResult<CExpr> {
        if depth > 64 {
            return Err(PyValueError::new_err(
                "custom contrast expression nesting exceeds limit (64)",
            ));
        }
        let mut lhs = self.parse_mul(depth + 1)?;
        while let Some(tok) = self.peek() {
            match tok {
                CTok::Plus => {
                    self.pos += 1;
                    let rhs = self.parse_mul(depth + 1)?;
                    lhs = CExpr::Add(Box::new(lhs), Box::new(rhs));
                }
                CTok::Minus => {
                    self.pos += 1;
                    let rhs = self.parse_mul(depth + 1)?;
                    lhs = CExpr::Sub(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self, depth: usize) -> PyResult<CExpr> {
        let mut lhs = self.parse_unary(depth + 1)?;
        while let Some(tok) = self.peek() {
            match tok {
                CTok::Star => {
                    self.pos += 1;
                    let rhs = self.parse_unary(depth + 1)?;
                    lhs = CExpr::Mul(Box::new(lhs), Box::new(rhs));
                }
                CTok::Slash => {
                    self.pos += 1;
                    let rhs = self.parse_unary(depth + 1)?;
                    lhs = CExpr::Div(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> PyResult<CExpr> {
        match self.peek() {
            Some(CTok::Plus) => {
                self.pos += 1;
                self.parse_unary(depth + 1)
            }
            Some(CTok::Minus) => {
                self.pos += 1;
                Ok(CExpr::Neg(Box::new(self.parse_unary(depth + 1)?)))
            }
            _ => self.parse_pow(depth + 1),
        }
    }

    fn parse_pow(&mut self, depth: usize) -> PyResult<CExpr> {
        let base = self.parse_primary(depth + 1)?;
        if matches!(self.peek(), Some(CTok::Caret)) {
            self.pos += 1;
            let exp = self.parse_unary(depth + 1)?;
            Ok(CExpr::Pow(Box::new(base), Box::new(exp)))
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self, depth: usize) -> PyResult<CExpr> {
        let tok =
            self.toks.get(self.pos).cloned().ok_or_else(|| {
                PyValueError::new_err("unexpected end of custom contrast expression")
            })?;
        match tok {
            CTok::Num(v) => {
                self.pos += 1;
                Ok(CExpr::Const(v))
            }
            CTok::Ident(name) => {
                self.pos += 1;
                if matches!(self.peek(), Some(CTok::LParen)) {
                    self.pos += 1;
                    let arg = self.parse_add(depth + 1)?;
                    if !matches!(self.peek(), Some(CTok::RParen)) {
                        return Err(PyValueError::new_err(
                            "expected `)` after custom contrast function argument",
                        ));
                    }
                    self.pos += 1;
                    let lower = name.to_ascii_lowercase();
                    match lower.as_str() {
                        "exp" | "expm1" | "ln" | "log" | "log1p" | "sqrt" | "expit" | "logit" => {
                            Ok(CExpr::Call(lower, Box::new(arg)))
                        }
                        other => Err(PyValueError::new_err(format!(
                            "unsupported function `{other}` in custom contrast expression"
                        ))),
                    }
                } else {
                    match name.as_str() {
                        "p1" => Ok(CExpr::P1),
                        "p0" => Ok(CExpr::P0),
                        other => Err(PyValueError::new_err(format!(
                            "unknown symbol `{other}` in custom contrast (expected `p1` or `p0`)"
                        ))),
                    }
                }
            }
            CTok::LParen => {
                self.pos += 1;
                let inner = self.parse_add(depth + 1)?;
                if !matches!(self.peek(), Some(CTok::RParen)) {
                    return Err(PyValueError::new_err(
                        "missing closing `)` in custom contrast expression",
                    ));
                }
                self.pos += 1;
                Ok(inner)
            }
            _ => Err(PyValueError::new_err(
                "unexpected token in custom contrast expression",
            )),
        }
    }
}

fn eval_cexpr(expr: &CExpr, p1: Dual, p0: Dual) -> SoResult<Dual> {
    let out = match expr {
        CExpr::Const(v) => Dual::constant(*v),
        CExpr::P1 => p1,
        CExpr::P0 => p0,
        CExpr::Neg(a) => -eval_cexpr(a, p1, p0)?,
        CExpr::Add(a, b) => eval_cexpr(a, p1, p0)? + eval_cexpr(b, p1, p0)?,
        CExpr::Sub(a, b) => eval_cexpr(a, p1, p0)? - eval_cexpr(b, p1, p0)?,
        CExpr::Mul(a, b) => eval_cexpr(a, p1, p0)? * eval_cexpr(b, p1, p0)?,
        CExpr::Div(a, b) => {
            let num = eval_cexpr(a, p1, p0)?;
            let den = eval_cexpr(b, p1, p0)?;
            if den.val == 0.0 {
                return Err(SoError::InvalidInput(
                    "custom contrast division by zero".to_owned(),
                ));
            }
            num / den
        }
        CExpr::Pow(a, b) => {
            let base = eval_cexpr(a, p1, p0)?;
            let exp = eval_cexpr(b, p1, p0)?;
            if base.val < 0.0 && (exp.deriv != 0.0 || exp.val.fract() != 0.0) {
                return Err(SoError::InvalidInput(format!(
                    "custom contrast power undefined for negative base {} with exponent {}",
                    base.val, exp.val
                )));
            }
            if base.val == 0.0
                && (exp.val < 0.0
                    || (exp.val < 1.0 && base.deriv != 0.0)
                    || (exp.val == 0.0 && exp.deriv != 0.0)
                    || exp.deriv != 0.0)
            {
                return Err(SoError::InvalidInput(format!(
                    "custom contrast power domain error at base = 0.0, exponent = {}",
                    exp.val
                )));
            }
            base.pow(exp)
        }
        CExpr::Call(name, a) => {
            let v = eval_cexpr(a, p1, p0)?;
            match name.as_str() {
                "exp" => v.exp(),
                "expm1" => v.exp_m1(),
                "ln" | "log" => {
                    if v.val <= 0.0 {
                        return Err(SoError::InvalidInput(
                            "custom contrast log requires strictly positive input".to_owned(),
                        ));
                    }
                    v.ln()
                }
                "log1p" => {
                    if v.val <= -1.0 {
                        return Err(SoError::InvalidInput(
                            "custom contrast log1p requires input > -1".to_owned(),
                        ));
                    }
                    v.ln_1p()
                }
                "sqrt" => {
                    if v.val < 0.0 || (v.val == 0.0 && v.deriv != 0.0) {
                        return Err(SoError::InvalidInput(
                            "custom contrast sqrt domain violation".to_owned(),
                        ));
                    }
                    v.sqrt()
                }
                "expit" => v.expit(),
                "logit" => {
                    if !(v.val > 0.0 && v.val < 1.0) {
                        return Err(SoError::InvalidInput(
                            "custom contrast logit requires input strictly in (0, 1)".to_owned(),
                        ));
                    }
                    v.logit()
                }
                _ => {
                    return Err(SoError::InvalidInput(format!(
                        "unsupported custom contrast function `{name}`"
                    )));
                }
            }
        }
    };
    if !out.is_finite() {
        return Err(SoError::NumericalInstability(
            "custom contrast evaluated to non-finite value or derivative".to_owned(),
        ));
    }
    Ok(out)
}

fn parse_contrast_kind(contrast: &str) -> PyResult<ContrastKind> {
    let trimmed = contrast.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "difference" | "diff" => Ok(ContrastKind::Difference),
        "ratio" => Ok(ContrastKind::Ratio),
        "ratio_avg" | "ratioavg" => Ok(ContrastKind::RatioAvg),
        "ln_ratio" | "lnratio" | "log_ratio" => Ok(ContrastKind::LnRatio),
        "ln_ratio_avg" | "lnratioavg" | "log_ratio_avg" => Ok(ContrastKind::LnRatioAvg),
        "lift" => Ok(ContrastKind::Lift),
        "lift_avg" | "liftavg" => Ok(ContrastKind::LiftAvg),
        "odds_ratio" | "oddsratio" | "or" => Ok(ContrastKind::OddsRatio),
        "odds_ratio_avg" | "oddsratioavg" | "or_avg" => Ok(ContrastKind::OddsRatioAvg),
        "ln_odds_ratio" | "lnoddsratio" | "log_odds_ratio" => Ok(ContrastKind::LnOddsRatio),
        "ln_odds_ratio_avg" | "lnoddsratioavg" | "log_odds_ratio_avg" => {
            Ok(ContrastKind::LnOddsRatioAvg)
        }
        _ => {
            let expr_src = trimmed
                .strip_prefix("custom:")
                .or_else(|| trimmed.strip_prefix("CUSTOM:"))
                .unwrap_or(trimmed);
            if !expr_src.contains("p1") && !expr_src.contains("p0") {
                return Err(PyValueError::new_err(format!(
                    "invalid contrast `{contrast}` (expected 'difference', 'ratio', 'ratio_avg', 'ln_ratio', 'ln_ratio_avg', 'lift', 'lift_avg', 'odds_ratio', 'odds_ratio_avg', 'ln_odds_ratio', 'ln_odds_ratio_avg', or a custom expression over `p1` and `p0`)"
                )));
            }
            let toks = tokenize_contrast(expr_src)?;
            let mut parser = CParser { toks, pos: 0 };
            let ast = parser.parse_add(0)?;
            if parser.pos < parser.toks.len() {
                return Err(PyValueError::new_err(
                    "unexpected trailing tokens in custom contrast expression",
                ));
            }
            Ok(ContrastKind::Custom(std::sync::Arc::new(move |p1, p0| {
                eval_cexpr(&ast, p1, p0)
            })))
        }
    }
}

fn extract_grid_overrides(
    overrides: Option<&Bound<'_, PyDict>>,
) -> PyResult<IndexMap<String, GridValue>> {
    let mut out = IndexMap::new();
    let Some(dict) = overrides else {
        return Ok(out);
    };
    for (k_obj, v_obj) in dict.iter() {
        let key = k_obj
            .extract::<String>()
            .map_err(|_| PyTypeError::new_err("datagrid override keys must be strings"))?;
        let gv = extract_grid_value(&key, &v_obj)?;
        out.insert(key, gv);
    }
    Ok(out)
}

fn extract_grid_value(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<GridValue> {
    reject_numpy_masked(obj, name)?;
    // Scalar shortcuts: bool, str, int, float.
    if is_py_or_np_bool(obj) {
        return Ok(GridValue::Bool(vec![obj.extract::<bool>()?]));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok(GridValue::Categorical(vec![s]));
    }
    if let Ok(v) = obj.extract::<i64>() {
        return Ok(GridValue::I64(vec![v]));
    }
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(GridValue::F64(vec![v]));
    }
    // 1D NumPy fast paths.
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, bool>>() {
        return Ok(GridValue::Bool(arr.as_array().iter().copied().collect()));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(GridValue::I64(arr.as_array().iter().copied().collect()));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(GridValue::I64(
            arr.as_array().iter().map(|&v| i64::from(v)).collect(),
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(GridValue::F64(arr.as_array().iter().copied().collect()));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(GridValue::F64(
            arr.as_array().iter().map(|&v| f64::from(v)).collect(),
        ));
    }

    // General Python iterable (classify deterministically by element types).
    let items: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "datagrid override `{name}` must be a scalar or 1D sequence of float/int/bool/str"
            ))
        })?
        .collect::<PyResult<Vec<_>>>()?;
    if items.is_empty() {
        return Err(PyValueError::new_err(format!(
            "datagrid override `{name}` must be non-empty"
        )));
    }
    if items.iter().all(is_py_or_np_bool) {
        let vals = items
            .iter()
            .map(PyAnyMethods::extract::<bool>)
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(GridValue::Bool(vals));
    }
    if items.iter().any(is_py_or_np_bool) {
        return Err(PyTypeError::new_err(format!(
            "datagrid override `{name}` cannot mix bool with non-bool values"
        )));
    }
    if items.iter().all(|el| el.is_instance_of::<PyString>()) {
        let vals = items
            .iter()
            .map(PyAnyMethods::extract::<String>)
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(GridValue::Categorical(vals));
    }
    if items
        .iter()
        .all(|el| el.extract::<i64>().is_ok() && !el.get_type().name().is_ok_and(|n| n == "float"))
    {
        let vals = items
            .iter()
            .map(PyAnyMethods::extract::<i64>)
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(GridValue::I64(vals));
    }
    let vals = items
        .iter()
        .map(extract_f64_no_bool_py)
        .collect::<PyResult<Vec<_>>>()?;
    Ok(GridValue::F64(vals))
}

fn owned_table_to_pydict<'py>(py: Python<'py>, table: &Table) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (name, col) in table.as_view().iter() {
        match col {
            ColumnView::F64(v) => {
                out.set_item(name, vec_f64_to_pyarray1(py, v.to_vec()))?;
            }
            ColumnView::I64(v) => {
                out.set_item(name, vec_i64_to_pyarray1(py, v.to_vec()))?;
            }
            ColumnView::Bool(v) => {
                out.set_item(name, vec_bool_to_pyarray1(py, v.to_vec()))?;
            }
            ColumnView::Categorical { codes, levels } => {
                let py_list = PyList::empty(py);
                for &c in codes {
                    if c < 0 || (c as usize) >= levels.len() {
                        py_list.append(py.None())?;
                    } else {
                        py_list.append(&levels[c as usize])?;
                    }
                }
                out.set_item(name, py_list)?;
            }
        }
    }
    Ok(out)
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared Python PostOptions builder across predictions, comparisons, and slopes"
)]
fn build_post_options(
    model: &PostModel,
    scale: &str,
    missing: Option<&str>,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    by: Option<&Bound<'_, PyAny>>,
    conf_level: f64,
    dist: Option<&str>,
    df: Option<f64>,
    null_value: f64,
    equivalence: Option<&Bound<'_, PyAny>>,
    offset: Option<&Bound<'_, PyAny>>,
    compute_vcov: Option<&Bound<'_, PyAny>>,
) -> PyResult<PostOptions> {
    let scale_enum = parse_scale(scale)?;
    let missing_enum = parse_opt_missing_policy(missing, MissingPolicy::Raise)?;
    let w_vec = extract_opt_f64_vec_no_bool(weights, "weights")?;
    let weights_enum = parse_typed_weights(w_vec, weight_type)?;
    let by_cols = parse_by_cols(by)?;
    let dist_enum = parse_inference_dist(dist, df, model.as_hypothesis_target().residual_df())?;
    let equiv_opt = parse_equivalence(equivalence)?;
    let offset_vec = extract_opt_f64_vec_no_bool(offset, "offset")?;
    let comp_vcov = extract_strict_opt_bool(compute_vcov, "compute_vcov")?;

    let mut opts = PostOptions::new()
        .with_scale(scale_enum)
        .with_missing(missing_enum)
        .with_weights(weights_enum)
        .with_by(by_cols)
        .with_conf_level(conf_level)
        .with_null_value(null_value);
    if let Some(d) = dist_enum {
        opts = opts.with_dist(d);
    }
    if let Some((lo, hi)) = equiv_opt {
        opts = opts.with_equivalence(lo, hi);
    }
    if let Some(off) = offset_vec {
        opts = opts.with_offset(off);
    }
    if let Some(cv) = comp_vcov {
        opts = opts.with_compute_vcov(cv);
    }
    Ok(opts)
}

fn variance_scope_label(scope: VarianceScope) -> &'static str {
    match scope {
        VarianceScope::Conditional => "conditional",
        VarianceScope::Unconditional => "unconditional",
    }
}

// ---------------------------------------------------------------------------
// Frozen Python Result Handles (`PostResult`, `HypothesisResult`)
// ---------------------------------------------------------------------------

/// Frozen post-estimation result handle returned by `predictions`, `avg_predictions`,
/// `comparisons`, `avg_comparisons`, `slopes`, and `avg_slopes`.
#[pyclass(frozen, name = "PostResult", module = "statoxide.post")]
pub(crate) struct PyPostResult {
    inner: Arc<PostResult>,
}

impl PyPostResult {
    fn new(inner: PostResult) -> Self {
        Self {
            inner: Arc::new(inner),
        }
    }

    fn build_tidy_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.inner.rows.len();
        let out = PyDict::new(py);

        let has_row_id = self.inner.rows.iter().any(|r| r.row_id.is_some());
        if has_row_id {
            let ids: Vec<usize> = self
                .inner
                .rows
                .iter()
                .map(|r| r.row_id.unwrap_or(0))
                .collect();
            out.set_item("row_id", vec_usize_to_pyarray1(py, ids)?)?;
        }

        let has_term = self.inner.rows.iter().any(|r| r.term.is_some());
        if has_term {
            let terms: Vec<String> = self
                .inner
                .rows
                .iter()
                .map(|r| r.term.clone().unwrap_or_default())
                .collect();
            out.set_item("term", terms)?;
        }

        let has_contrast = self.inner.rows.iter().any(|r| r.contrast.is_some());
        if has_contrast {
            let contrasts: Vec<String> = self
                .inner
                .rows
                .iter()
                .map(|r| r.contrast.clone().unwrap_or_default())
                .collect();
            out.set_item("contrast", contrasts)?;
        }

        if let Some(first) = self.inner.rows.first() {
            for (col_idx, (col_name, _)) in first.by_values.iter().enumerate() {
                let vals: Vec<String> = self
                    .inner
                    .rows
                    .iter()
                    .map(|r| {
                        r.by_values
                            .get(col_idx)
                            .map_or_else(String::new, |(_, v)| v.clone())
                    })
                    .collect();
                out.set_item(col_name, vals)?;
            }
        }

        let mut ests = Vec::with_capacity(n);
        let mut ses = Vec::with_capacity(n);
        let mut stats = Vec::with_capacity(n);
        let mut pvals = Vec::with_capacity(n);
        let mut lo = Vec::with_capacity(n);
        let mut hi = Vec::with_capacity(n);
        for r in &self.inner.rows {
            ests.push(r.estimate);
            ses.push(r.std_error);
            stats.push(r.statistic);
            pvals.push(r.p_value);
            lo.push(r.conf_int.lower);
            hi.push(r.conf_int.upper);
        }
        out.set_item("estimate", vec_f64_to_pyarray1(py, ests))?;
        out.set_item("std_error", vec_f64_to_pyarray1(py, ses))?;
        out.set_item("statistic", vec_f64_to_pyarray1(py, stats))?;
        out.set_item("p_value", vec_f64_to_pyarray1(py, pvals))?;
        out.set_item("conf_low", vec_f64_to_pyarray1(py, lo))?;
        out.set_item("conf_high", vec_f64_to_pyarray1(py, hi))?;

        if self.inner.rows.iter().any(|r| r.equivalence.is_some()) {
            let mut t_lo = Vec::with_capacity(n);
            let mut t_hi = Vec::with_capacity(n);
            let mut s_inf = Vec::with_capacity(n);
            let mut p_inf = Vec::with_capacity(n);
            let mut s_sup = Vec::with_capacity(n);
            let mut p_sup = Vec::with_capacity(n);
            let mut p_eq = Vec::with_capacity(n);
            for r in &self.inner.rows {
                if let Some(t) = r.equivalence {
                    t_lo.push(t.low);
                    t_hi.push(t.high);
                    s_inf.push(t.stat_non_inf);
                    p_inf.push(t.p_non_inf);
                    s_sup.push(t.stat_non_sup);
                    p_sup.push(t.p_non_sup);
                    p_eq.push(t.p_equiv);
                } else {
                    t_lo.push(f64::NAN);
                    t_hi.push(f64::NAN);
                    s_inf.push(f64::NAN);
                    p_inf.push(f64::NAN);
                    s_sup.push(f64::NAN);
                    p_sup.push(f64::NAN);
                    p_eq.push(f64::NAN);
                }
            }
            out.set_item("tost_low", vec_f64_to_pyarray1(py, t_lo))?;
            out.set_item("tost_high", vec_f64_to_pyarray1(py, t_hi))?;
            out.set_item("tost_stat_non_inf", vec_f64_to_pyarray1(py, s_inf))?;
            out.set_item("tost_p_non_inf", vec_f64_to_pyarray1(py, p_inf))?;
            out.set_item("tost_stat_non_sup", vec_f64_to_pyarray1(py, s_sup))?;
            out.set_item("tost_p_non_sup", vec_f64_to_pyarray1(py, p_sup))?;
            out.set_item("tost_p_equiv", vec_f64_to_pyarray1(py, p_eq))?;
        }
        Ok(out)
    }

    fn build_summary_table(&self) -> SummaryTable {
        let mut tbl = SummaryTable::new("Post-Estimation Results");
        tbl.metadata = vec![
            ("Rows".to_owned(), self.inner.rows.len().to_string()),
            ("Observations".to_owned(), self.inner.n_obs.to_string()),
            ("Active Obs".to_owned(), self.inner.n_active.to_string()),
            ("Scale".to_owned(), self.inner.scale.to_string()),
            (
                "Variance Scope".to_owned(),
                variance_scope_label(self.inner.variance_scope).to_owned(),
            ),
            ("VCOV".to_owned(), self.inner.vcov_kind.to_string()),
            (
                "Weights".to_owned(),
                weight_kind_label(self.inner.weight_kind).to_owned(),
            ),
        ];
        tbl.rows = self
            .inner
            .row_names
            .iter()
            .zip(self.inner.rows.iter())
            .map(|(name, r)| CoefficientRow {
                name: name.clone(),
                estimate: r.estimate,
                std_error: r.std_error,
                statistic: r.statistic,
                p_value: r.p_value,
                conf_int: r.conf_int,
            })
            .collect();
        tbl
    }
}

#[pymethods]
impl PyPostResult {
    /// Point estimates vector.
    #[getter]
    fn estimates<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.estimates)
    }

    /// Delta-method standard errors vector.
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors())
    }

    /// Test statistics (`z` or `t`) vector.
    #[getter]
    fn statistics<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.statistic).collect())
    }

    /// Two-sided p-values vector.
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.p_value).collect())
    }

    /// Lower confidence interval bounds vector.
    #[getter]
    fn conf_low<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(
            py,
            self.inner.rows.iter().map(|r| r.conf_int.lower).collect(),
        )
    }

    /// Upper confidence interval bounds vector.
    #[getter]
    fn conf_high<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(
            py,
            self.inner.rows.iter().map(|r| r.conf_int.upper).collect(),
        )
    }

    /// Canonical row labels aligned with `estimates` and `vcov()`.
    #[getter]
    fn row_names(&self) -> Vec<String> {
        self.inner.row_names.clone()
    }

    /// Evaluation scale (`"response"` or `"link"`).
    #[getter]
    fn scale(&self) -> String {
        self.inner.scale.to_string()
    }

    /// Variance scope (`"conditional"` or `"unconditional"`).
    #[getter]
    fn variance_scope(&self) -> &'static str {
        variance_scope_label(self.inner.variance_scope)
    }

    /// Active model VCOV estimator description.
    #[getter]
    fn vcov_kind(&self) -> String {
        self.inner.vcov_kind.to_string()
    }

    /// Active ADR-005 observation weight semantics.
    #[getter]
    fn weight_kind(&self) -> &'static str {
        weight_kind_label(self.inner.weight_kind)
    }

    /// Number of retained rows evaluated.
    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    /// Number of strictly positive active rows (`w_i > 0`).
    #[getter]
    fn n_active(&self) -> usize {
        self.inner.n_active
    }

    /// Materialized delta-method covariance matrix `(k, k)` or `None` for streaming unit queries.
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match &self.inner.vcov {
            Some(m) => Ok(Some(mat_to_pyarray2(py, m.as_ref())?)),
            None => Ok(None),
        }
    }

    /// Return a tidy columnar dict of post-estimation rows.
    fn tidy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.build_tidy_dict(py)
    }

    /// Export post-estimation rows as a `polars.DataFrame` (lazy import; zero `unsafe`).
    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.build_tidy_dict(py)?;
        dict_to_polars(py, &cols)
    }

    /// Export post-estimation rows as a `pandas.DataFrame` (lazy import; zero `unsafe`).
    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.build_tidy_dict(py)?;
        dict_to_pandas(py, &cols)
    }

    /// Return a structured [`SummaryTable`] of post-estimation results.
    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.build_summary_table())
    }

    /// Convert the full post-estimation result into a plain Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("row_names", self.inner.row_names.clone())?;
        out.set_item("tidy", self.build_tidy_dict(py)?)?;
        out.set_item("scale", self.inner.scale.to_string())?;
        out.set_item(
            "variance_scope",
            variance_scope_label(self.inner.variance_scope),
        )?;
        out.set_item("vcov_kind", self.inner.vcov_kind.to_string())?;
        out.set_item("weight_kind", weight_kind_label(self.inner.weight_kind))?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("n_active", self.inner.n_active)?;
        match &self.inner.vcov {
            Some(m) => out.set_item("vcov", mat_to_pyarray2(py, m.as_ref())?)?,
            None => out.set_item("vcov", py.None())?,
        }
        Ok(out)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "PostResult(n_rows={}, scale='{}', vcov='{}')",
            self.inner.len(),
            self.inner.scale,
            self.inner.vcov_kind
        )
    }
}

/// Frozen nonlinear hypothesis & Schuirmann TOST result handle returned by `hypotheses`.
#[pyclass(frozen, name = "HypothesisResult", module = "statoxide.post")]
pub(crate) struct PyHypothesisResult {
    inner: HypothesisResult,
}

impl PyHypothesisResult {
    fn new(inner: HypothesisResult) -> Self {
        Self { inner }
    }

    fn build_tidy_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.inner.rows.len();
        let out = PyDict::new(py);
        let exprs: Vec<String> = self
            .inner
            .rows
            .iter()
            .map(|r| r.expression.clone())
            .collect();
        let mut ests = Vec::with_capacity(n);
        let mut ses = Vec::with_capacity(n);
        let mut stats = Vec::with_capacity(n);
        let mut pvals = Vec::with_capacity(n);
        let mut lo = Vec::with_capacity(n);
        let mut hi = Vec::with_capacity(n);
        for r in &self.inner.rows {
            ests.push(r.estimate);
            ses.push(r.std_error);
            stats.push(r.statistic);
            pvals.push(r.p_value);
            lo.push(r.conf_int.lower);
            hi.push(r.conf_int.upper);
        }
        out.set_item("expression", exprs)?;
        out.set_item("estimate", vec_f64_to_pyarray1(py, ests))?;
        out.set_item("std_error", vec_f64_to_pyarray1(py, ses))?;
        out.set_item("statistic", vec_f64_to_pyarray1(py, stats))?;
        out.set_item("p_value", vec_f64_to_pyarray1(py, pvals))?;
        out.set_item("conf_low", vec_f64_to_pyarray1(py, lo))?;
        out.set_item("conf_high", vec_f64_to_pyarray1(py, hi))?;

        if self.inner.rows.iter().any(|r| r.equivalence.is_some()) {
            let mut t_lo = Vec::with_capacity(n);
            let mut t_hi = Vec::with_capacity(n);
            let mut s_inf = Vec::with_capacity(n);
            let mut p_inf = Vec::with_capacity(n);
            let mut s_sup = Vec::with_capacity(n);
            let mut p_sup = Vec::with_capacity(n);
            let mut p_eq = Vec::with_capacity(n);
            for r in &self.inner.rows {
                if let Some(t) = r.equivalence {
                    t_lo.push(t.low);
                    t_hi.push(t.high);
                    s_inf.push(t.stat_non_inf);
                    p_inf.push(t.p_non_inf);
                    s_sup.push(t.stat_non_sup);
                    p_sup.push(t.p_non_sup);
                    p_eq.push(t.p_equiv);
                } else {
                    t_lo.push(f64::NAN);
                    t_hi.push(f64::NAN);
                    s_inf.push(f64::NAN);
                    p_inf.push(f64::NAN);
                    s_sup.push(f64::NAN);
                    p_sup.push(f64::NAN);
                    p_eq.push(f64::NAN);
                }
            }
            out.set_item("tost_low", vec_f64_to_pyarray1(py, t_lo))?;
            out.set_item("tost_high", vec_f64_to_pyarray1(py, t_hi))?;
            out.set_item("tost_stat_non_inf", vec_f64_to_pyarray1(py, s_inf))?;
            out.set_item("tost_p_non_inf", vec_f64_to_pyarray1(py, p_inf))?;
            out.set_item("tost_stat_non_sup", vec_f64_to_pyarray1(py, s_sup))?;
            out.set_item("tost_p_non_sup", vec_f64_to_pyarray1(py, p_sup))?;
            out.set_item("tost_p_equiv", vec_f64_to_pyarray1(py, p_eq))?;
        }
        Ok(out)
    }

    fn build_joint_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let j = self.inner.joint;
        let out = PyDict::new(py);
        out.set_item("statistic", j.statistic)?;
        out.set_item("p_value", j.p_value)?;
        out.set_item("df_num", j.df_num)?;
        out.set_item("df_denom", j.df_denom)?;
        out.set_item("is_f_test", j.is_f_test)?;
        Ok(out)
    }

    fn build_summary_table(&self) -> SummaryTable {
        let mut tbl = SummaryTable::new("Hypothesis Test Results");
        let joint_kind = if self.inner.joint.is_f_test {
            "F"
        } else {
            "Chi2"
        };
        tbl.metadata = vec![
            ("Constraints".to_owned(), self.inner.rows.len().to_string()),
            (
                format!("Joint Wald ({joint_kind})"),
                format!("{:.4}", self.inner.joint.statistic),
            ),
            (
                "Joint p-value".to_owned(),
                format!("{:.4e}", self.inner.joint.p_value),
            ),
            ("VCOV".to_owned(), self.inner.vcov_kind.to_string()),
            (
                "Weights".to_owned(),
                weight_kind_label(self.inner.weight_kind).to_owned(),
            ),
        ];
        tbl.rows = self
            .inner
            .rows
            .iter()
            .map(|r| CoefficientRow {
                name: r.expression.clone(),
                estimate: r.estimate,
                std_error: r.std_error,
                statistic: r.statistic,
                p_value: r.p_value,
                conf_int: r.conf_int,
            })
            .collect();
        tbl
    }
}

#[pymethods]
impl PyHypothesisResult {
    /// Constraint expression strings aligned with result rows.
    #[getter]
    fn expressions(&self) -> Vec<String> {
        self.inner
            .rows
            .iter()
            .map(|r| r.expression.clone())
            .collect()
    }

    /// Constraint discrepancy point estimates $r(\hat{\theta})$.
    #[getter]
    fn estimates<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.estimate).collect())
    }

    /// Delta-method standard errors vector.
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.std_error).collect())
    }

    /// Univariate test statistics (`z` or `t`) vector.
    #[getter]
    fn statistics<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.statistic).collect())
    }

    /// Univariate two-sided p-values vector.
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.p_value).collect())
    }

    /// Lower confidence interval bounds vector.
    #[getter]
    fn conf_low<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(
            py,
            self.inner.rows.iter().map(|r| r.conf_int.lower).collect(),
        )
    }

    /// Upper confidence interval bounds vector.
    #[getter]
    fn conf_high<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(
            py,
            self.inner.rows.iter().map(|r| r.conf_int.upper).collect(),
        )
    }

    /// Multivariate joint Wald test dict (`statistic`, `p_value`, `df_num`, `df_denom`, `is_f_test`).
    #[getter]
    fn joint<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.build_joint_dict(py)
    }

    /// Exact forward-mode constraint Jacobian $J_r \in \mathbb{R}^{q \times p}$.
    #[getter]
    fn jacobian<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.jacobian.as_ref())
    }

    /// Active model VCOV estimator description.
    #[getter]
    fn vcov_kind(&self) -> String {
        self.inner.vcov_kind.to_string()
    }

    /// Active ADR-005 observation weight semantics.
    #[getter]
    fn weight_kind(&self) -> &'static str {
        weight_kind_label(self.inner.weight_kind)
    }

    /// Symmetrized constraint covariance $V_r = J_r \hat{V}_\theta J_r^\top \in \mathbb{R}^{q \times q}$.
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }

    /// Return a tidy columnar dict of hypothesis test rows.
    fn tidy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.build_tidy_dict(py)
    }

    /// Export hypothesis rows as a `polars.DataFrame` (lazy import; zero `unsafe`).
    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.build_tidy_dict(py)?;
        dict_to_polars(py, &cols)
    }

    /// Export hypothesis rows as a `pandas.DataFrame` (lazy import; zero `unsafe`).
    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.build_tidy_dict(py)?;
        dict_to_pandas(py, &cols)
    }

    /// Return a structured [`SummaryTable`] of hypothesis test results.
    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.build_summary_table())
    }

    /// Convert the full hypothesis result into a plain Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("tidy", self.build_tidy_dict(py)?)?;
        out.set_item("joint", self.build_joint_dict(py)?)?;
        out.set_item(
            "jacobian",
            mat_to_pyarray2(py, self.inner.jacobian.as_ref())?,
        )?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item("vcov_kind", self.inner.vcov_kind.to_string())?;
        out.set_item("weight_kind", weight_kind_label(self.inner.weight_kind))?;
        Ok(out)
    }

    fn __len__(&self) -> usize {
        self.inner.rows.len()
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "HypothesisResult(q={}, joint_stat={:.4}, joint_p={:.4e})",
            self.inner.rows.len(),
            self.inner.joint.statistic,
            self.inner.joint.p_value
        )
    }
}

// ---------------------------------------------------------------------------
// Module Functions (GIL-released via `py.detach`)
// ---------------------------------------------------------------------------

/// Compute unit-level model predictions and exact delta-method inference on `newdata`.
#[pyfunction]
#[pyo3(signature = (
    model,
    newdata,
    *,
    scale="response",
    missing=None,
    weights=None,
    weight_type=None,
    conf_level=0.95,
    dist=None,
    df=None,
    null_value=0.0,
    equivalence=None,
    offset=None,
    compute_vcov=None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "public Python post-estimation signature mirrors marginaleffects::predictions"
)]
fn predictions(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    newdata: &Bound<'_, PyAny>,
    scale: &str,
    missing: Option<&str>,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] conf_level: f64,
    dist: Option<&str>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] df: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] null_value: f64,
    equivalence: Option<&Bound<'_, PyAny>>,
    offset: Option<&Bound<'_, PyAny>>,
    compute_vcov: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyPostResult> {
    let model_owned = extract_post_model(model)?;
    let opts = build_post_options(
        &model_owned,
        scale,
        missing,
        weights,
        weight_type,
        None,
        conf_level,
        dist,
        df,
        null_value,
        equivalence,
        offset,
        compute_vcov,
    )?;
    let table = extract_table_for_model(
        py,
        newdata,
        model_owned.as_predictor(),
        opts.offset.is_none(),
        std::iter::empty(),
    )?;
    let res = py
        .detach(|| core_predictions(model_owned.as_predictor(), &table.as_view(), &opts))
        .map_err(so_err_to_py)?;
    Ok(PyPostResult::new(res))
}

/// Compute ADR-005 weighted average predictions (overall or grouped by `by`) with exact
/// delta-method standard errors and group covariance matrix.
#[pyfunction]
#[pyo3(signature = (
    model,
    newdata,
    *,
    by=None,
    scale="response",
    missing=None,
    weights=None,
    weight_type=None,
    conf_level=0.95,
    dist=None,
    df=None,
    null_value=0.0,
    equivalence=None,
    offset=None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "public Python post-estimation signature mirrors marginaleffects::avg_predictions"
)]
fn avg_predictions(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    newdata: &Bound<'_, PyAny>,
    by: Option<&Bound<'_, PyAny>>,
    scale: &str,
    missing: Option<&str>,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] conf_level: f64,
    dist: Option<&str>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] df: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] null_value: f64,
    equivalence: Option<&Bound<'_, PyAny>>,
    offset: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyPostResult> {
    let model_owned = extract_post_model(model)?;
    let opts = build_post_options(
        &model_owned,
        scale,
        missing,
        weights,
        weight_type,
        by,
        conf_level,
        dist,
        df,
        null_value,
        equivalence,
        offset,
        None,
    )?;
    let table = extract_table_for_model(
        py,
        newdata,
        model_owned.as_predictor(),
        opts.offset.is_none(),
        opts.by.iter().map(String::as_str),
    )?;
    let res = py
        .detach(|| core_avg_predictions(model_owned.as_predictor(), &table.as_view(), &opts))
        .map_err(so_err_to_py)?;
    Ok(PyPostResult::new(res))
}

/// Compute unit-level counterfactual comparisons $h(f(\hat{\theta}; x_1), f(\hat{\theta}; x_0))$
/// with exact Dual contrast derivatives and delta-method inference.
#[pyfunction]
#[pyo3(signature = (
    model,
    newdata,
    variable,
    *,
    shift=None,
    contrast="difference",
    scale="response",
    missing=None,
    weights=None,
    weight_type=None,
    conf_level=0.95,
    dist=None,
    df=None,
    null_value=0.0,
    equivalence=None,
    offset=None,
    compute_vcov=None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "public Python post-estimation signature mirrors marginaleffects::comparisons"
)]
fn comparisons(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    newdata: &Bound<'_, PyAny>,
    variable: &str,
    shift: Option<&Bound<'_, PyAny>>,
    contrast: &str,
    scale: &str,
    missing: Option<&str>,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] conf_level: f64,
    dist: Option<&str>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] df: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] null_value: f64,
    equivalence: Option<&Bound<'_, PyAny>>,
    offset: Option<&Bound<'_, PyAny>>,
    compute_vcov: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyPostResult> {
    let model_owned = extract_post_model(model)?;
    let opts = build_post_options(
        &model_owned,
        scale,
        missing,
        weights,
        weight_type,
        None,
        conf_level,
        dist,
        df,
        null_value,
        equivalence,
        offset,
        compute_vcov,
    )?;
    let table = extract_table_for_model(
        py,
        newdata,
        model_owned.as_predictor(),
        opts.offset.is_none(),
        std::iter::once(variable),
    )?;
    let shift_enum = parse_shift(shift, &table.as_view(), variable)?;
    let contrast_enum = parse_contrast_kind(contrast)?;
    let var_owned = variable.to_owned();
    let res = py
        .detach(|| {
            core_comparisons(
                model_owned.as_predictor(),
                &table.as_view(),
                &var_owned,
                &shift_enum,
                &contrast_enum,
                &opts,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyPostResult::new(res))
}

/// Compute ADR-005 weighted average comparisons (unit-average or marginal `*_avg` g-computation)
/// with exact Dual derivatives and O(Np) zero-Jacobian-allocation contraction.
#[pyfunction]
#[pyo3(signature = (
    model,
    newdata,
    variable,
    *,
    shift=None,
    contrast="difference",
    by=None,
    scale="response",
    missing=None,
    weights=None,
    weight_type=None,
    conf_level=0.95,
    dist=None,
    df=None,
    null_value=0.0,
    equivalence=None,
    offset=None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "public Python post-estimation signature mirrors marginaleffects::avg_comparisons"
)]
fn avg_comparisons(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    newdata: &Bound<'_, PyAny>,
    variable: &str,
    shift: Option<&Bound<'_, PyAny>>,
    contrast: &str,
    by: Option<&Bound<'_, PyAny>>,
    scale: &str,
    missing: Option<&str>,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] conf_level: f64,
    dist: Option<&str>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] df: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] null_value: f64,
    equivalence: Option<&Bound<'_, PyAny>>,
    offset: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyPostResult> {
    let model_owned = extract_post_model(model)?;
    let opts = build_post_options(
        &model_owned,
        scale,
        missing,
        weights,
        weight_type,
        by,
        conf_level,
        dist,
        df,
        null_value,
        equivalence,
        offset,
        None,
    )?;
    let table = extract_table_for_model(
        py,
        newdata,
        model_owned.as_predictor(),
        opts.offset.is_none(),
        std::iter::once(variable).chain(opts.by.iter().map(String::as_str)),
    )?;
    let shift_enum = parse_shift(shift, &table.as_view(), variable)?;
    let contrast_enum = parse_contrast_kind(contrast)?;
    let var_owned = variable.to_owned();
    let res = py
        .detach(|| {
            core_avg_comparisons(
                model_owned.as_predictor(),
                &table.as_view(),
                &var_owned,
                &shift_enum,
                &contrast_enum,
                &opts,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyPostResult::new(res))
}

/// Compute unit-level exact covariate slopes or elasticities (`dydx`, `eyex`, `eydx`, `dyex`)
/// using forward-mode Dual formula differentiation and HyperDual parameter Jacobians.
#[pyfunction]
#[pyo3(signature = (
    model,
    newdata,
    variable,
    *,
    kind="dydx",
    scale="response",
    missing=None,
    weights=None,
    weight_type=None,
    conf_level=0.95,
    dist=None,
    df=None,
    null_value=0.0,
    equivalence=None,
    offset=None,
    compute_vcov=None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "public Python post-estimation signature mirrors marginaleffects::slopes"
)]
fn slopes(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    newdata: &Bound<'_, PyAny>,
    variable: &str,
    kind: &str,
    scale: &str,
    missing: Option<&str>,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] conf_level: f64,
    dist: Option<&str>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] df: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] null_value: f64,
    equivalence: Option<&Bound<'_, PyAny>>,
    offset: Option<&Bound<'_, PyAny>>,
    compute_vcov: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyPostResult> {
    let model_owned = extract_post_model(model)?;
    let kind_enum = parse_slope_kind(kind)?;
    let opts = build_post_options(
        &model_owned,
        scale,
        missing,
        weights,
        weight_type,
        None,
        conf_level,
        dist,
        df,
        null_value,
        equivalence,
        offset,
        compute_vcov,
    )?;
    let table = extract_table_for_model(
        py,
        newdata,
        model_owned.as_predictor(),
        opts.offset.is_none(),
        std::iter::once(variable),
    )?;
    let var_owned = variable.to_owned();
    let res = py
        .detach(|| {
            core_slopes(
                model_owned.as_predictor(),
                &table.as_view(),
                &var_owned,
                kind_enum,
                &opts,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyPostResult::new(res))
}

/// Compute ADR-005 weighted average slopes or elasticities (`dydx`, `eyex`, `eydx`, `dyex`,
/// overall or grouped by `by`) using exact Dual + HyperDual O(Np) fast paths.
#[pyfunction]
#[pyo3(signature = (
    model,
    newdata,
    variable,
    *,
    kind="dydx",
    by=None,
    scale="response",
    missing=None,
    weights=None,
    weight_type=None,
    conf_level=0.95,
    dist=None,
    df=None,
    null_value=0.0,
    equivalence=None,
    offset=None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "public Python post-estimation signature mirrors marginaleffects::avg_slopes"
)]
fn avg_slopes(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    newdata: &Bound<'_, PyAny>,
    variable: &str,
    kind: &str,
    by: Option<&Bound<'_, PyAny>>,
    scale: &str,
    missing: Option<&str>,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] conf_level: f64,
    dist: Option<&str>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] df: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] null_value: f64,
    equivalence: Option<&Bound<'_, PyAny>>,
    offset: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyPostResult> {
    let model_owned = extract_post_model(model)?;
    let kind_enum = parse_slope_kind(kind)?;
    let opts = build_post_options(
        &model_owned,
        scale,
        missing,
        weights,
        weight_type,
        by,
        conf_level,
        dist,
        df,
        null_value,
        equivalence,
        offset,
        None,
    )?;
    let table = extract_table_for_model(
        py,
        newdata,
        model_owned.as_predictor(),
        opts.offset.is_none(),
        std::iter::once(variable).chain(opts.by.iter().map(String::as_str)),
    )?;
    let var_owned = variable.to_owned();
    let res = py
        .detach(|| {
            core_avg_slopes(
                model_owned.as_predictor(),
                &table.as_view(),
                &var_owned,
                kind_enum,
                &opts,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyPostResult::new(res))
}

/// Test one or more linear or nonlinear parameter hypotheses $g_k(\theta) = c_k$ on a fitted
/// model or [`PostResult`] using exact Dual Jacobians, joint Wald $\chi^2 / F$ tests, and
/// optional Schuirmann TOST equivalence bounds.
#[pyfunction]
#[pyo3(signature = (
    model,
    expressions,
    *,
    conf_level=0.95,
    dist=None,
    df=None,
    equivalence=None,
))]
fn hypotheses(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    expressions: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] conf_level: f64,
    dist: Option<&str>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] df: Option<f64>,
    equivalence: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyHypothesisResult> {
    let target = extract_hyp_target(model)?;
    let expr_strings = parse_expressions(expressions)?;
    let dist_enum = parse_inference_dist(dist, df, target.as_target().residual_df())?;
    let equiv_opt = parse_equivalence(equivalence)?;

    let mut opts = HypothesisOptions::new().with_conf_level(conf_level);
    if let Some(d) = dist_enum {
        opts = opts.with_dist(d);
    }
    if let Some((lo, hi)) = equiv_opt {
        opts = opts.with_equivalence(lo, hi);
    }

    let res = py
        .detach(|| {
            let expr_refs: Vec<&str> = expr_strings.iter().map(String::as_str).collect();
            core_hypotheses(target.as_target(), &expr_refs, &opts)
        })
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisResult::new(res))
}

/// Construct a representative or counterfactual data grid (`mean_or_mode`, `balanced`, or
/// `counterfactual`) aligned to `data` (and optionally restricted to `model`'s predictors).
///
/// Returns a column dict directly accepted by `predictions`/`comparisons`/`slopes` (and by
/// `polars.DataFrame` / `pandas.DataFrame`), or a metadata dict `{data, weights, weight_kind,
/// grid_columns, mode, kept_rows}` when `return_weights=True`.
#[pyfunction]
#[pyo3(signature = (
    data,
    overrides=None,
    *,
    model=None,
    mode="mean_or_mode",
    missing=None,
    weights=None,
    weight_type=None,
    categorical_columns=None,
    return_weights=None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "public Python datagrid signature mirrors marginaleffects::datagrid"
)]
fn datagrid<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    overrides: Option<&Bound<'py, PyDict>>,
    model: Option<&Bound<'py, PyAny>>,
    mode: &str,
    missing: Option<&str>,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    categorical_columns: Option<Vec<String>>,
    return_weights: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ov_map = extract_grid_overrides(overrides)?;
    let model_opt = match model {
        Some(m) if !m.is_none() => Some(extract_post_model(m)?),
        _ => None,
    };
    let table = if let Some(ref m) = model_opt {
        extract_table_for_model(
            py,
            data,
            m.as_predictor(),
            true,
            ov_map.keys().map(String::as_str),
        )?
    } else {
        extract_table(py, data)?
    };
    let mode_enum = parse_grid_mode(mode)?;
    let missing_enum = parse_opt_missing_policy(missing, MissingPolicy::Raise)?;
    let w_vec = extract_opt_f64_vec_no_bool(weights, "weights")?;
    let weights_enum = parse_typed_weights(w_vec, weight_type)?;
    let want_meta = match return_weights {
        None => false,
        Some(v) if v.is_none() => false,
        Some(v) => extract_strict_bool(v, "return_weights")?,
    };

    let mut opts = DataGridOptions::new()
        .with_mode(mode_enum)
        .with_missing(missing_enum)
        .with_weights(weights_enum);
    if let Some(cats) = categorical_columns {
        opts = opts.with_categorical_columns(cats);
    }

    let grid = py
        .detach(|| {
            if let Some(ref m) = model_opt {
                core_datagrid_for_model(m.as_predictor(), &table.as_view(), &ov_map, &opts)
            } else {
                core_datagrid(&table.as_view(), &ov_map, &opts)
            }
        })
        .map_err(so_err_to_py)?;

    let col_dict = owned_table_to_pydict(py, &grid.table)?;
    if !want_meta {
        return Ok(col_dict);
    }

    let meta = PyDict::new(py);
    meta.set_item("data", col_dict)?;
    match grid.weights.as_slice() {
        Some(w) => meta.set_item("weights", PyArray1::from_slice(py, w))?,
        None => meta.set_item("weights", py.None())?,
    }
    meta.set_item("weight_kind", weight_kind_label(grid.weights.kind()))?;
    meta.set_item("grid_columns", grid.grid_columns)?;
    let mode_str = match grid.mode {
        GridMode::MeanOrMode => "mean_or_mode",
        GridMode::Balanced => "balanced",
        GridMode::Counterfactual => "counterfactual",
    };
    meta.set_item("mode", mode_str)?;
    meta.set_item("kept_rows", vec_usize_to_pyarray1(py, grid.kept_rows)?)?;
    Ok(meta)
}

/// Register the `statoxide.post` submodule on `statoxide._core`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "post")?;
    sub.add_class::<PyPostResult>()?;
    sub.add_class::<PyHypothesisResult>()?;
    sub.add_function(wrap_pyfunction!(predictions, &sub)?)?;
    sub.add_function(wrap_pyfunction!(avg_predictions, &sub)?)?;
    sub.add_function(wrap_pyfunction!(comparisons, &sub)?)?;
    sub.add_function(wrap_pyfunction!(avg_comparisons, &sub)?)?;
    sub.add_function(wrap_pyfunction!(slopes, &sub)?)?;
    sub.add_function(wrap_pyfunction!(avg_slopes, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hypotheses, &sub)?)?;
    sub.add_function(wrap_pyfunction!(datagrid, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}
