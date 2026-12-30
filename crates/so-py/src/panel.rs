//! Python bindings (`statoxide.panel`) for `so-panel`.
//!
//! Exposes zero-copy NumPy and Arrow PyCapsule tabular wrappers with GIL release
//! (`py.detach`) for multi-way HDFE Panel OLS / WLS, Random Effects GLS,
//! First Difference / Between / Pooled OLS, Hausman & Pesaran CD tests,
//! Dynamic Panel GMM (Arellano–Bond / Blundell–Bond + Windmeijer),
//! Instrumental Variables (2SLS / LIML / Fuller / IV-GMM / IV-CUE + HDFE),
//! Multi-Equation Systems (SUR / 3SLS / Fama–MacBeth + Shanken / GRS),
//! Staggered Difference-in-Differences (Callaway–Sant'Anna / Sun–Abraham /
//! Borusyak–Jaravel–Spiess / Event Study / HonestDiD), Synthetic Control
//! (SCM / Synthetic DiD / Ridge-Augmented SCM), and Sharp/Fuzzy RDD + CJM density test.

use std::sync::Arc;

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyList};
use so_core::{
    ColumnView, ConfInt, HypothesisTest, MissingPolicy, ModelColumn, OwnedColumn, SoError,
    SoResult, Table, TableFormat, TableView, Weights,
};
use so_formula::Formula;
use so_linalg::{Mat, MatRef, col_to_vec, mat_vec_mul, validate_finite_mat};
use so_optim::OptimConfig;
use so_panel::{
    AttGtCell, AugSynthConfig, AugSynthFit, AugmentedSynth, BetweenModel, BorusyakConfig,
    BorusyakFit, BorusyakImputation, CallawaySantAnna, CallawaySantAnnaConfig, CallawaySantAnnaFit,
    ControlGroup, DidAggEntry, DidAggregation, DidAggregationResult, DidEstMethod,
    DynamicPanelConfig, DynamicPanelGmm, DynamicPanelGmmFit, DynamicPanelMethod, ElConfig,
    EmpiricalLikelihoodResult, EquationFit, EventStudy, EventStudyConfig, EventStudyFit,
    EventTimeEstimate, FamaMacBeth, FamaMacBethConfig, FamaMacBethFit, FamaMacBethSeMethod,
    FeGlmConfig, FeGlmFit, FeGlmModel, FeNegBinFit, FeNegBinModel, FeOlsConfig, FeOlsFit,
    FeOlsModel, FePoissonModel, FirstDifferenceModel, FixestMulti, GmmMomentCov, GmmMomentFunction,
    GmmWeighting, HonestDidMethod, HonestDidResult, HonestDidSensitivity, IvConfig, IvDiagnostics,
    IvEstimator, IvFit, IvModel, MultiSplitMode, NonlinearGmmConfig, NonlinearGmmFit,
    NonlinearGmmModel, PanelLinearConfig, PanelLinearFit, PanelVcovSpec, PooledOlsModel,
    PreparedFeOls, RandomEffectsConfig, RandomEffectsFit, RandomEffectsModel, RddConfig,
    RddDensityTestResult, RddFit, RddKernel, RddModel, ReVarianceMethod, RiPermutationScheme,
    RiStatKind, RiTestConfig, RiTestResult, SdidConfig, SdidFit, SdidSeMethod, SeparationCheck,
    SunAbraham, SunAbrahamConfig, SunAbrahamFit, SurConfig, SurFit, SurModel, SynthConfig,
    SynthFit, SyntheticControl, SyntheticDid, SystemEquation, ThreeSlsFit, ThreeSlsModel,
    el_mean_ci as core_el_mean_ci, empirical_likelihood_estimating_eq as core_el_estimating_eq,
    empirical_likelihood_mean as core_el_mean, empirical_likelihood_mean_1d as core_el_mean_1d,
    feglm_multi, fenegbin_multi, feols_multi, fepois_multi,
};

use crate::arrow_bridge::extract_table;
use crate::infer::{PyEstimateVec, PySample};
use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_cluster_ways, extract_design_2d, extract_usize_vec,
    mat_to_pyarray2, reject_numpy_masked, vec_f64_to_pyarray1, vec_usize_to_pyarray1,
};
use crate::reg::{parse_glm_family, parse_scale_method, resolve_glm_link};
use crate::result_common::{
    ParsedVcovOverride, PyHypothesisTestResult, PyReadonlyMapping, PyRichFit, PySummaryTable,
    compute_confint_matrix, define_frozen_mapping_handle, extract_array1_f64_no_bool,
    extract_design_2d_no_bool, extract_f64_no_bool_py, extract_opt_f64_no_bool_py,
    extract_opt_strict_bool_py, extract_opt_usize_no_bool, extract_opt_usize_no_bool_py,
    extract_strict_bool_py, extract_u64_no_bool_py, extract_usize_no_bool_py,
    extract_usize_vec_no_bool, is_py_or_np_bool, mapping_contains, mapping_get, mapping_getitem,
    mapping_items, mapping_iter, mapping_keys, mapping_len, mapping_values,
    predictor_only_encoding, weight_kind_label,
};
use crate::{
    conf_int_to_dict, conf_ints_to_pylist, hypothesis_test_to_dict, parse_deferred_clusters,
    parse_deferred_time_ids, parse_hac_kernel, parse_typed_weights, so_err_to_py,
    validate_lossless_i64_excluding,
};

// ============================================================================
// Parsing & marshaling helpers
// ============================================================================

/// Validate full-vector non-`NaN` ADR-005 weight invariants (`±Inf`, negative values,
/// fractional / `> 2^53` `Frequency` weights) and slice to `aux_kept` while preserving
/// `NaN` entries so `Formula::materialize_with_aux` handles them under `MissingPolicy`.
fn slice_weights_preserving_nan(
    weights: &Weights,
    aux_kept: &[usize],
    orig_nrows: usize,
    context: &str,
) -> so_core::SoResult<Weights> {
    const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0; // 2^53
    let Some(w) = weights.as_slice() else {
        return Ok(Weights::Uniform);
    };
    if w.len() != orig_nrows {
        return Err(so_core::SoError::DimensionMismatch {
            context: context.to_owned(),
            expected: orig_nrows,
            actual: w.len(),
        });
    }
    let is_freq = matches!(weights, Weights::Frequency(_));
    for (index, &raw_w) in w.iter().enumerate() {
        if raw_w.is_infinite() {
            return Err(so_core::SoError::NonFiniteInput {
                name: "weights".to_owned(),
                index,
            });
        }
        if raw_w.is_nan() {
            continue;
        }
        let v = if raw_w == 0.0 { 0.0 } else { raw_w };
        if v < 0.0 {
            return Err(so_core::SoError::InvalidInput(format!(
                "weight at index {index} must be non-negative, got {v}"
            )));
        }
        if is_freq && (v.fract() != 0.0 || v > MAX_EXACT_F64_INT) {
            return Err(so_core::SoError::InvalidInput(format!(
                "frequency weight at index {index} must be an exact non-negative integer <= 2^53, got {v}"
            )));
        }
    }
    if aux_kept.len() == orig_nrows {
        return Ok(weights.clone());
    }
    let mut sub = Vec::with_capacity(aux_kept.len());
    for (pos, &r) in aux_kept.iter().enumerate() {
        if r >= w.len() {
            return Err(so_core::SoError::InvalidInput(format!(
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

/// Fast-path cluster/group extraction for contiguous 1D `int64`/`int32` NumPy arrays,
/// avoiding intermediate `Vec<i64>` copies and failed 2D/usize probes on the common case.
fn extract_cluster_ways_fast(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<usize>>> {
    reject_numpy_masked(obj, "cluster array")?;
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>()
        && let Ok(slice) = arr.as_slice()
    {
        let mut out = Vec::with_capacity(slice.len());
        for &v in slice {
            out.push(usize::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("expected non-negative integer id, got {v}"))
            })?);
        }
        return Ok(vec![out]);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>()
        && let Ok(slice) = arr.as_slice()
    {
        let mut out = Vec::with_capacity(slice.len());
        for &v in slice {
            out.push(usize::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("expected non-negative integer id, got {v}"))
            })?);
        }
        return Ok(vec![out]);
    }
    extract_cluster_ways(obj)
}

fn extract_cluster_ways_no_bool(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<usize>>> {
    reject_numpy_masked(obj, "cluster/group array")?;
    if obj.extract::<PyReadonlyArray1<'_, bool>>().is_ok()
        || obj.extract::<PyReadonlyArray2<'_, bool>>().is_ok()
        || is_py_or_np_bool(obj)
    {
        return Err(PyTypeError::new_err(
            "expected non-negative integer group/cluster IDs, not bool",
        ));
    }
    if obj.extract::<PyReadonlyArray1<'_, i64>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, i32>>().is_err()
        && obj.extract::<PyReadonlyArray2<'_, i64>>().is_err()
        && obj.extract::<PyReadonlyArray2<'_, i32>>().is_err()
        && let Ok(iter) = obj.try_iter()
    {
        for item in iter {
            let elem = item?;
            if is_py_or_np_bool(&elem) || elem.extract::<PyReadonlyArray1<'_, bool>>().is_ok() {
                return Err(PyTypeError::new_err(
                    "group/cluster IDs must be non-negative integers, not bool",
                ));
            }
            if elem.extract::<PyReadonlyArray1<'_, i64>>().is_err()
                && elem.extract::<PyReadonlyArray1<'_, i32>>().is_err()
                && let Ok(inner) = elem.try_iter()
            {
                for sub in inner {
                    let s = sub?;
                    if is_py_or_np_bool(&s) {
                        return Err(PyTypeError::new_err(
                            "group/cluster IDs must be non-negative integers, not bool",
                        ));
                    }
                }
            }
        }
    }
    extract_cluster_ways_fast(obj)
}

fn extract_fe_groups_opt_no_bool(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Vec<usize>>> {
    let Some(val) = obj else {
        return Ok(Vec::new());
    };
    if val.is_none() {
        return Ok(Vec::new());
    }
    if is_py_or_np_bool(val) {
        return Err(PyTypeError::new_err(
            "`fe_groups` must be None or a sequence of integer group arrays, not bool",
        ));
    }
    if let Ok(seq_len) = val.len()
        && seq_len == 0
    {
        return Ok(Vec::new());
    }
    extract_cluster_ways_no_bool(val)
}

fn parse_separation_check(name: &str) -> PyResult<SeparationCheck> {
    match name.to_ascii_lowercase().as_str() {
        "none" | "off" => Ok(SeparationCheck::None),
        "fe_only" | "fe-only" | "fe" => Ok(SeparationCheck::FeOnly),
        "fe_and_relu" | "fe-and-relu" | "cgz" | "relu" | "default" => {
            Ok(SeparationCheck::FeAndReLu)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid separation_check `{other}` (expected 'none', 'fe_only', or 'fe_and_relu')"
        ))),
    }
}

fn parse_ri_stat_kind(name: &str) -> PyResult<RiStatKind> {
    match name.to_ascii_lowercase().as_str() {
        "coef" | "c" | "randomization_c" | "randomization-c" => Ok(RiStatKind::Coef),
        "t_stat" | "t-stat" | "tstat" | "t" | "randomization_t" | "randomization-t" => {
            Ok(RiStatKind::TStat)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid stat_kind `{other}` (expected 'coef' or 't_stat')"
        ))),
    }
}

fn parse_table_format_panel(name: &str) -> PyResult<TableFormat> {
    match name.to_ascii_lowercase().as_str() {
        "console" | "text" | "ascii" | "plain" => Ok(TableFormat::Console),
        "markdown" | "md" | "gfm" => Ok(TableFormat::Markdown),
        "latex" | "tex" => Ok(TableFormat::Latex),
        "html" => Ok(TableFormat::Html),
        "typst" | "typ" => Ok(TableFormat::Typst),
        other => Err(PyValueError::new_err(format!(
            "invalid table format `{other}` (expected 'console', 'markdown', 'latex', 'html', or 'typst')"
        ))),
    }
}

fn parse_multi_split_mode(
    split: Option<String>,
    fsplit: Option<String>,
) -> PyResult<MultiSplitMode> {
    match (split, fsplit) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(
            "cannot specify both `split` and `fsplit`; provide at most one",
        )),
        (Some(col), None) => Ok(MultiSplitMode::Split(col)),
        (None, Some(col)) => Ok(MultiSplitMode::FSplit(col)),
        (None, None) => Ok(MultiSplitMode::None),
    }
}

fn subset_table_by_rows(view: &TableView<'_>, rows: &[usize]) -> so_core::SoResult<Table> {
    let mut cols: Vec<(String, OwnedColumn)> = Vec::with_capacity(view.ncols());
    for name in view.column_names() {
        let col = view.column(name)?;
        let owned = match col {
            ColumnView::F64(s) => OwnedColumn::F64(rows.iter().map(|&i| s[i]).collect()),
            ColumnView::I64(s) => OwnedColumn::I64(rows.iter().map(|&i| s[i]).collect()),
            ColumnView::Bool(s) => OwnedColumn::Bool(rows.iter().map(|&i| s[i]).collect()),
            ColumnView::Categorical { codes, levels } => OwnedColumn::Categorical {
                codes: rows.iter().map(|&i| codes[i]).collect(),
                levels: levels.to_vec(),
            },
        };
        cols.push((name.to_owned(), owned));
    }
    Table::from_columns(cols)
}

/// Collect all column names explicitly referenced by a parsed [`Formula`] (LHS, terms, FEs,
/// offsets, IV, and random effects).
fn collect_formula_referenced_vars(parsed: &Formula, out: &mut std::collections::HashSet<String>) {
    let mut iset = indexmap::IndexSet::new();
    if let Some(ref lhs) = parsed.lhs {
        lhs.referenced_vars(&mut iset);
    }
    for term in &parsed.terms {
        term.referenced_vars(&mut iset);
    }
    for fe in &parsed.fe_terms {
        fe.referenced_vars(&mut iset);
    }
    for off in &parsed.offsets {
        off.referenced_vars(&mut iset);
    }
    if let Some(ref iv) = parsed.iv {
        for t in &iv.endog {
            t.referenced_vars(&mut iset);
        }
        for t in &iv.instruments {
            t.referenced_vars(&mut iset);
        }
    }
    for re in &parsed.random_effects {
        for t in &re.terms {
            t.referenced_vars(&mut iset);
        }
        for g in &re.group_vars {
            iset.insert(g.clone());
        }
    }
    for v in iset {
        out.insert(v);
    }
}

/// Build a zero-copy [`TableView`] excluding auxiliary cluster/time columns that are NOT
/// explicitly referenced by `formula` (or `split_col`), preventing `~ .` wildcard leakage
/// and false numeric-i64 errors on 64-bit cluster IDs.
fn exclude_unreferenced_aux_from_view<'a>(
    view: &TableView<'a>,
    aux_cols: &[&str],
    formula: &str,
    is_multi: bool,
    split_col: Option<&str>,
) -> so_core::SoResult<TableView<'a>> {
    if aux_cols.is_empty() {
        return Ok(view.clone());
    }
    let mut referenced = std::collections::HashSet::new();
    if let Some(sc) = split_col {
        referenced.insert(sc.to_owned());
    }
    if is_multi {
        if let Ok(mf) = Formula::parse_multi(formula) {
            for spec in &mf.specs {
                collect_formula_referenced_vars(&spec.formula, &mut referenced);
            }
        }
    } else if let Ok(parsed) = Formula::parse(formula) {
        collect_formula_referenced_vars(&parsed, &mut referenced);
    }
    let to_drop: Vec<&str> = aux_cols
        .iter()
        .copied()
        .filter(|name| !referenced.contains(*name))
        .collect();
    if to_drop.is_empty() {
        return Ok(view.clone());
    }
    let mut cols = Vec::with_capacity(view.ncols());
    for name in view.column_names() {
        if !to_drop.contains(&name) {
            cols.push((name, view.column(name)?));
        }
    }
    TableView::from_columns(cols)
}

/// Filter rows where auxiliary table columns (e.g. `clusters="firm"`, `time_ids="year"`)
/// are missing, respecting `MissingPolicy::{Raise, Omit}` and zero-copy fast path when clean.
fn filter_table_for_aux_cols(
    view: &TableView<'_>,
    aux_cols: &[&str],
    policy: MissingPolicy,
) -> so_core::SoResult<(Option<Table>, Vec<usize>, bool)> {
    let n = view.nrows();
    if aux_cols.is_empty() {
        return Ok((None, (0..n).collect(), false));
    }
    let mut keep = vec![true; n];
    for &col_name in aux_cols {
        let col = view.column(col_name)?;
        match col {
            ColumnView::F64(vals) => {
                for (i, &v) in vals.iter().enumerate() {
                    if v.is_infinite() {
                        return Err(so_core::SoError::NonFiniteInput {
                            name: col_name.to_owned(),
                            index: i,
                        });
                    }
                    if v.is_nan() {
                        if policy == MissingPolicy::Raise {
                            return Err(so_core::SoError::NonFiniteInput {
                                name: col_name.to_owned(),
                                index: i,
                            });
                        }
                        keep[i] = false;
                    }
                }
            }
            ColumnView::Categorical { codes, .. } => {
                for (i, &c) in codes.iter().enumerate() {
                    if c < 0 {
                        if policy == MissingPolicy::Raise {
                            return Err(so_core::SoError::InvalidInput(format!(
                                "missing value in column `{col_name}` at row {i}"
                            )));
                        }
                        keep[i] = false;
                    }
                }
            }
            ColumnView::I64(_) | ColumnView::Bool(_) => {}
        }
    }
    let kept_rows: Vec<usize> = keep
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| k.then_some(i))
        .collect();
    if kept_rows.len() == n {
        return Ok((None, kept_rows, false));
    }
    let has_interior = MissingPolicy::has_interior_omission(&kept_rows);
    let sub = subset_table_by_rows(view, &kept_rows)?;
    Ok((Some(sub), kept_rows, has_interior))
}

/// Extract optional FE group dimensions (allows `None` or empty sequence for 0-way FE).
pub(crate) fn extract_fe_groups_opt(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Vec<usize>>> {
    let Some(val) = obj else {
        return Ok(Vec::new());
    };
    if let Ok(seq_len) = val.len()
        && seq_len == 0
    {
        return Ok(Vec::new());
    }
    extract_cluster_ways_fast(val)
}

fn parse_missing_policy(name: &str) -> PyResult<MissingPolicy> {
    match name.to_ascii_lowercase().as_str() {
        "omit" | "drop" => Ok(MissingPolicy::Omit),
        "raise" => Ok(MissingPolicy::Raise),
        "propagate" => Ok(MissingPolicy::Propagate),
        other => Err(PyValueError::new_err(format!(
            "invalid missing policy `{other}` (expected 'raise', 'omit', or 'propagate')"
        ))),
    }
}

/// Extract multi-outcome response matrix `ys` from either a 2D `(n_obs, k)` NumPy array
/// (columns = outcomes) or a sequence of 1D outcome arrays `[y1, y2, ...]`.
fn extract_multi_outcomes(obj: &Bound<'_, PyAny>, n_obs: usize) -> PyResult<Vec<Vec<f64>>> {
    reject_numpy_masked(obj, "ys")?;
    if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let view = arr2.as_array();
        let shape = arr2.shape();
        let (nrows, k) = (shape[0], shape[1]);
        if nrows != n_obs {
            return Err(PyValueError::new_err(format!(
                "ys 2D array row count ({nrows}) must match x row count ({n_obs})"
            )));
        }
        return Ok((0..k)
            .map(|j| (0..nrows).map(|i| view[(i, j)]).collect())
            .collect());
    }
    if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'_, i64>>() {
        let view = arr2.as_array();
        let shape = arr2.shape();
        let (nrows, k) = (shape[0], shape[1]);
        if nrows != n_obs {
            return Err(PyValueError::new_err(format!(
                "ys 2D array row count ({nrows}) must match x row count ({n_obs})"
            )));
        }
        return Ok((0..k)
            .map(|j| (0..nrows).map(|i| view[(i, j)] as f64).collect())
            .collect());
    }
    if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let view = arr2.as_array();
        let shape = arr2.shape();
        let (nrows, k) = (shape[0], shape[1]);
        if nrows != n_obs {
            return Err(PyValueError::new_err(format!(
                "ys 2D array row count ({nrows}) must match x row count ({n_obs})"
            )));
        }
        return Ok((0..k)
            .map(|j| (0..nrows).map(|i| f64::from(view[(i, j)])).collect())
            .collect());
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "ys must be a 2D (n, k) float array or a sequence of 1D outcome arrays",
        )
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        let h = Array1F64::extract(&elem)?;
        out.push(h.as_slice()?.to_vec());
    }
    if out.len() == n_obs && out.first().is_some_and(|r| r.len() != n_obs) {
        let k = out.first().map_or(0, Vec::len);
        for (r_idx, row) in out.iter().enumerate() {
            if row.len() != k {
                return Err(PyValueError::new_err(format!(
                    "ragged ys input: row {r_idx} has length {}, expected {k}",
                    row.len()
                )));
            }
        }
        return Ok((0..k)
            .map(|j| out.iter().map(|row| row[j]).collect())
            .collect());
    }
    Ok(out)
}

#[allow(
    clippy::too_many_arguments,
    reason = "maps full PanelVcovSpec options from resolved cluster/time arrays"
)]
fn build_panel_vcov_from_resolved(
    vcov: &str,
    clusters: Option<Vec<Vec<usize>>>,
    time_ids: Option<Vec<usize>>,
    hac_lags: Option<usize>,
    hac_kernel: so_core::HacKernel,
    small_sample_correction: bool,
    clip_psd: bool,
) -> so_core::SoResult<PanelVcovSpec> {
    match vcov.to_ascii_lowercase().as_str() {
        "homoskedastic" | "classical" | "iid" | "nonrobust" | "unadjusted" => {
            Ok(PanelVcovSpec::Homoskedastic)
        }
        "hc0" => Ok(PanelVcovSpec::HC0),
        "hc1" | "robust" | "heteroskedastic" => Ok(PanelVcovSpec::HC1),
        "hc2" => Ok(PanelVcovSpec::HC2),
        "hc3" => Ok(PanelVcovSpec::HC3),
        "hc4" => Ok(PanelVcovSpec::HC4),
        "hac" | "newey_west" | "newey-west" | "nw" => Ok(PanelVcovSpec::Hac {
            kernel: hac_kernel,
            lags: hac_lags,
        }),
        "clustered" | "cluster" | "cl" | "one_way_cluster" | "multi_way_cluster"
        | "twoway_cluster" | "two_way_cluster" => {
            let mut ways = clusters.ok_or_else(|| {
                so_core::SoError::InvalidInput(
                    "vcov='clustered' requires `clusters` to be provided (1D array, 2D array, or sequence of 1D arrays)"
                        .to_owned(),
                )
            })?;
            if ways.len() == 1 {
                Ok(PanelVcovSpec::OneWayCluster {
                    clusters: ways.swap_remove(0),
                    small_sample_correction,
                })
            } else {
                Ok(PanelVcovSpec::MultiWayCluster {
                    clusters: ways,
                    small_sample_correction,
                    clip_psd,
                })
            }
        }
        "driscoll_kraay" | "driscoll-kraay" | "dk" | "kernel" => {
            let tids = time_ids.ok_or_else(|| {
                so_core::SoError::InvalidInput(
                    "vcov='driscoll_kraay' requires `time_ids` to be provided".to_owned(),
                )
            })?;
            Ok(PanelVcovSpec::DriscollKraay {
                time_ids: tids,
                lags: hac_lags,
            })
        }
        other => Err(so_core::SoError::InvalidInput(format!(
            "invalid panel vcov `{other}` (expected 'homoskedastic', 'hc0'..'hc4', 'hac', 'clustered', or 'driscoll_kraay')"
        ))),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "maps full PanelVcovSpec options from Python keyword arguments"
)]
fn parse_panel_vcov(
    vcov: &str,
    clusters: Option<&Bound<'_, PyAny>>,
    time_ids: Option<&Bound<'_, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
) -> PyResult<PanelVcovSpec> {
    let kernel = parse_hac_kernel(hac_kernel)?;
    let lower = vcov.to_ascii_lowercase();
    let cl_ways = if matches!(
        lower.as_str(),
        "clustered"
            | "cluster"
            | "cl"
            | "one_way_cluster"
            | "multi_way_cluster"
            | "twoway_cluster"
            | "two_way_cluster"
    ) {
        let cl_obj = clusters.ok_or_else(|| {
            PyValueError::new_err(
                "vcov='clustered' requires `clusters` to be provided (1D array, 2D array, or sequence of 1D arrays)",
            )
        })?;
        Some(extract_cluster_ways_fast(cl_obj)?)
    } else {
        None
    };
    let tids = if matches!(
        lower.as_str(),
        "driscoll_kraay" | "driscoll-kraay" | "dk" | "kernel"
    ) {
        let tids_obj = time_ids.ok_or_else(|| {
            PyValueError::new_err("vcov='driscoll_kraay' requires `time_ids` to be provided")
        })?;
        Some(extract_usize_vec(tids_obj)?)
    } else {
        None
    };
    build_panel_vcov_from_resolved(
        vcov,
        cl_ways,
        tids,
        hac_lags,
        kernel,
        small_sample_correction,
        clip_psd,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn parse_re_method(name: &str) -> PyResult<ReVarianceMethod> {
    match name.to_ascii_lowercase().as_str() {
        "swamy_arora" | "swamy-arora" | "sa" => Ok(ReVarianceMethod::SwamyArora),
        "wallace_hussain" | "wallace-hussain" | "wh" => Ok(ReVarianceMethod::WallaceHussain),
        "nerlove" => Ok(ReVarianceMethod::Nerlove),
        other => Err(PyValueError::new_err(format!(
            "invalid random-effects variance method `{other}` (expected 'swamy_arora', 'wallace_hussain', or 'nerlove')"
        ))),
    }
}

fn parse_dynamic_panel_method(name: &str) -> PyResult<DynamicPanelMethod> {
    match name.to_ascii_lowercase().as_str() {
        "difference" | "diff" | "ab" | "arellano_bond" | "arellano-bond" => {
            Ok(DynamicPanelMethod::Difference)
        }
        "system" | "sys" | "bb" | "blundell_bond" | "blundell-bond" => {
            Ok(DynamicPanelMethod::System)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid dynamic panel GMM method `{other}` (expected 'difference' or 'system')"
        ))),
    }
}

fn parse_iv_estimator(name: &str, fuller_alpha: f64, gmm_steps: usize) -> PyResult<IvEstimator> {
    match name.to_ascii_lowercase().as_str() {
        "2sls" | "tsls" | "iv2sls" | "two_sls" => Ok(IvEstimator::TwoSls),
        "liml" | "ivliml" => Ok(IvEstimator::Liml),
        "fuller" => Ok(IvEstimator::Fuller(fuller_alpha)),
        "gmm" | "ivgmm" | "iv_gmm" => Ok(IvEstimator::Gmm { steps: gmm_steps }),
        "cue" | "ivcue" | "iv_cue" => Ok(IvEstimator::Cue),
        "jive" | "jive1" => Ok(IvEstimator::Jive),
        "ujive" => Ok(IvEstimator::Ujive),
        other => Err(PyValueError::new_err(format!(
            "invalid IV estimator `{other}` (expected '2sls', 'liml', 'fuller', 'gmm', 'cue', 'jive', or 'ujive')"
        ))),
    }
}

fn reject_bool_2d_or_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    reject_numpy_masked(obj, name)?;
    if obj.extract::<PyReadonlyArray2<'_, bool>>().is_ok()
        || obj.extract::<PyReadonlyArray1<'_, bool>>().is_ok()
        || is_py_or_np_bool(obj)
    {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be numeric, not bool"
        )));
    }
    if obj.extract::<PyReadonlyArray2<'_, f64>>().is_err()
        && obj.extract::<PyReadonlyArray2<'_, i64>>().is_err()
        && obj.extract::<PyReadonlyArray2<'_, i32>>().is_err()
        && obj.extract::<PyReadonlyArray2<'_, f32>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, f64>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, i64>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, i32>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, f32>>().is_err()
        && let Ok(iter) = obj.try_iter()
    {
        for item in iter {
            let row = item?;
            if is_py_or_np_bool(&row) {
                return Err(PyTypeError::new_err(format!(
                    "`{name}` elements must be numeric, not bool"
                )));
            }
            if let Ok(inner) = row.try_iter() {
                for cell in inner {
                    let c = cell?;
                    if is_py_or_np_bool(&c) {
                        return Err(PyTypeError::new_err(format!(
                            "`{name}` elements must be numeric, not bool"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Extract optional linear Wald restriction `(R, q)` where `R` is `(m, p)` (or 1D `(p,)` treated as
/// `(1, p)`) and `q` is `(m,)` (or scalar, or `None` defaulting to zeros of length `m`).
fn extract_wald_restriction<'py>(
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<(Array2F64<'py>, Vec<f64>)>> {
    match (wald_r, wald_q) {
        (None, None) => Ok(None),
        (None, Some(_)) => Err(PyValueError::new_err(
            "wald_q requires wald_r to be provided",
        )),
        (Some(r_obj), q_opt) => {
            reject_bool_2d_or_1d(r_obj, "wald_r")?;
            let r_mat = if let Ok(m2) = Array2F64::extract(r_obj) {
                m2
            } else {
                let v1 = extract_array1_f64_no_bool(r_obj, "wald_r")?;
                let s = v1.as_slice()?;
                Array2F64::Owned(so_linalg::Mat::from_fn(1, s.len(), |_, j| s[j]))
            };
            let m = r_mat.as_mat_ref()?.nrows();
            let q_vec = match q_opt {
                None => vec![0.0_f64; m],
                Some(q_obj) => {
                    if is_py_or_np_bool(q_obj) {
                        return Err(PyTypeError::new_err(
                            "`wald_q` must be a float or 1D numeric array, not bool",
                        ));
                    }
                    if let Ok(scalar) = extract_f64_no_bool_py(q_obj) {
                        vec![scalar]
                    } else {
                        extract_array1_f64_no_bool(q_obj, "wald_q")?
                            .as_slice()?
                            .to_vec()
                    }
                }
            };
            Ok(Some((r_mat, q_vec)))
        }
    }
}

fn parse_fm_se_method(name: &str) -> PyResult<FamaMacBethSeMethod> {
    match name.to_ascii_lowercase().as_str() {
        "fama_macbeth" | "fama-macbeth" | "fm" | "classical" => {
            Ok(FamaMacBethSeMethod::FamaMacBeth)
        }
        "newey_west" | "newey-west" | "nw" | "hac" => Ok(FamaMacBethSeMethod::NeweyWest),
        "shanken" => Ok(FamaMacBethSeMethod::Shanken),
        other => Err(PyValueError::new_err(format!(
            "invalid Fama-MacBeth SE method `{other}` (expected 'fama_macbeth', 'newey_west', or 'shanken')"
        ))),
    }
}

fn parse_control_group(name: &str) -> PyResult<ControlGroup> {
    match name.to_ascii_lowercase().as_str() {
        "never_treated" | "never-treated" | "nevertreated" => Ok(ControlGroup::NeverTreated),
        "not_yet_treated" | "not-yet-treated" | "notyettreated" => Ok(ControlGroup::NotYetTreated),
        other => Err(PyValueError::new_err(format!(
            "invalid DiD control_group `{other}` (expected 'never_treated' or 'not_yet_treated')"
        ))),
    }
}

fn parse_did_method(name: &str) -> PyResult<DidEstMethod> {
    match name.to_ascii_lowercase().as_str() {
        "outcome_regression" | "or" | "reg" => Ok(DidEstMethod::OutcomeRegression),
        "ipw" | "ip_weighting" | "inverse_probability" => Ok(DidEstMethod::IpWeighting),
        "doubly_robust" | "dr" => Ok(DidEstMethod::DoublyRobust),
        other => Err(PyValueError::new_err(format!(
            "invalid DiD method `{other}` (expected 'outcome_regression', 'ipw', or 'doubly_robust')"
        ))),
    }
}

fn parse_sdid_se_method(name: &str) -> PyResult<SdidSeMethod> {
    match name.to_ascii_lowercase().as_str() {
        "placebo" => Ok(SdidSeMethod::Placebo),
        "jackknife" | "jk" => Ok(SdidSeMethod::Jackknife),
        "bootstrap" | "boot" => Ok(SdidSeMethod::Bootstrap),
        other => Err(PyValueError::new_err(format!(
            "invalid SDID se_method `{other}` (expected 'placebo', 'jackknife', or 'bootstrap')"
        ))),
    }
}

fn parse_rdd_kernel(name: &str) -> PyResult<RddKernel> {
    match name.to_ascii_lowercase().as_str() {
        "triangular" | "tri" => Ok(RddKernel::Triangular),
        "epanechnikov" | "epa" => Ok(RddKernel::Epanechnikov),
        "uniform" | "uni" | "rectangular" => Ok(RddKernel::Uniform),
        other => Err(PyValueError::new_err(format!(
            "invalid RDD kernel `{other}` (expected 'triangular', 'epanechnikov', or 'uniform')"
        ))),
    }
}

/// Extract a 1D `Vec<Option<usize>>` for DiD cohort `first_treat`.
///
/// Maps Python `None`, negative integers (e.g., `-1`), and `NaN` floats to `None` (never-treated),
/// and non-negative integers `g >= 0` to `Some(g)`.
fn extract_opt_usize_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Option<usize>>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(arr
            .as_array()
            .iter()
            .map(|&v| usize::try_from(v).ok())
            .collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr
            .as_array()
            .iter()
            .map(|&v| usize::try_from(v).ok())
            .collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return arr
            .as_array()
            .iter()
            .map(|&v| {
                if v.is_nan() || v < 0.0 {
                    Ok(None)
                } else if v.is_finite() && v.fract() == 0.0 {
                    Ok(Some(v as usize))
                } else {
                    Err(PyValueError::new_err(format!(
                        "first_treat values must be None, negative/NaN, or non-negative integers, got {v}"
                    )))
                }
            })
            .collect();
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err("first_treat must be a 1D sequence of ints/None or a 1D NumPy array")
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        if elem.is_none() {
            out.push(None);
        } else if let Ok(v) = elem.extract::<i64>() {
            out.push(usize::try_from(v).ok());
        } else if let Ok(v) = elem.extract::<f64>() {
            if v.is_nan() || v < 0.0 {
                out.push(None);
            } else if v.is_finite() && v.fract() == 0.0 {
                out.push(Some(v as usize));
            } else {
                return Err(PyValueError::new_err(format!(
                    "first_treat values must be None, negative/NaN, or non-negative integers, got {v}"
                )));
            }
        } else {
            return Err(PyTypeError::new_err(
                "first_treat elements must be int, float (NaN for never-treated), or None",
            ));
        }
    }
    Ok(out)
}

/// Held zero-copy equation inputs for SUR / 3SLS.
struct ExtractedEquation<'py> {
    name: String,
    y: Array1F64<'py>,
    x: Array2F64<'py>,
    col_names: Option<Vec<String>>,
}

/// Extract a list of system equations from dicts or tuples `(name, y, x[, col_names])`.
fn extract_system_equations<'py>(
    equations: &Bound<'py, PyAny>,
) -> PyResult<Vec<ExtractedEquation<'py>>> {
    let iter = equations.try_iter().map_err(|_| {
        PyTypeError::new_err("equations must be a sequence of (name, y, x[, col_names]) or dicts")
    })?;
    let mut out = Vec::new();
    for (idx, item) in iter.enumerate() {
        let elem = item?;
        if let Ok(d) = elem.cast::<PyDict>() {
            let name = match d.get_item("name")? {
                Some(v) => v.extract::<String>()?,
                None => format!("eq{}", idx + 1),
            };
            let y_obj = d
                .get_item("y")?
                .ok_or_else(|| PyValueError::new_err("equation dict missing key 'y'"))?;
            let x_obj = d
                .get_item("x")?
                .ok_or_else(|| PyValueError::new_err("equation dict missing key 'x'"))?;
            let col_names = match d.get_item("col_names")? {
                Some(v) if !v.is_none() => Some(v.extract::<Vec<String>>()?),
                _ => None,
            };
            out.push(ExtractedEquation {
                name,
                y: Array1F64::extract(&y_obj)?,
                x: extract_design_2d(&x_obj)?,
                col_names,
            });
        } else {
            let parts: Vec<Bound<'py, PyAny>> = elem
                .try_iter()
                .map_err(|_| {
                    PyTypeError::new_err(
                        "each equation must be a dict or a tuple/list (name, y, x[, col_names])",
                    )
                })?
                .collect::<PyResult<_>>()?;
            if parts.len() != 3 && parts.len() != 4 {
                return Err(PyValueError::new_err(format!(
                    "equation tuple must have 3 or 4 items (name, y, x[, col_names]), got {}",
                    parts.len()
                )));
            }
            let name = parts[0].extract::<String>()?;
            let y = Array1F64::extract(&parts[1])?;
            let x = extract_design_2d(&parts[2])?;
            let col_names = if parts.len() == 4 && !parts[3].is_none() {
                Some(parts[3].extract::<Vec<String>>()?)
            } else {
                None
            };
            out.push(ExtractedEquation {
                name,
                y,
                x,
                col_names,
            });
        }
    }
    if out.is_empty() {
        return Err(PyValueError::new_err(
            "equations sequence must contain at least one equation",
        ));
    }
    Ok(out)
}

// ============================================================================
// Result struct -> Python dict converters
// ============================================================================

fn fe_ols_fit_to_dict<'py>(
    py: Python<'py>,
    fit: &FeOlsFit,
    wald_test: Option<&HypothesisTest>,
) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let vcov_label = fit.vcov_kind.to_string();
    let out = PyDict::new(py);
    out.set_item("coefficients", PyArray1::from_slice(py, &fit.coefficients))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("vcov_kind", vcov_label)?;
    out.set_item("std_errors", PyArray1::from_slice(py, &fit.std_errors))?;
    out.set_item("t_values", PyArray1::from_slice(py, &fit.t_values))?;
    out.set_item("p_values", PyArray1::from_slice(py, &fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("residuals", PyArray1::from_slice(py, &fit.residuals))?;
    out.set_item("rss", fit.rss)?;
    out.set_item("sigma", fit.sigma)?;
    out.set_item("within_r2", fit.within_r2)?;
    out.set_item("adj_within_r2", fit.adj_within_r2)?;
    out.set_item("overall_r2", fit.overall_r2)?;
    out.set_item("f_statistic", fit.f_statistic)?;
    out.set_item("f_p_value", fit.f_p_value)?;
    out.set_item("n_obs_input", fit.n_obs_input)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_singletons_dropped", fit.n_singletons_dropped)?;
    out.set_item("active_mask", PyArray1::from_slice(py, &fit.active_mask))?;
    out.set_item("rank", fit.rank)?;
    out.set_item("absorbed_dof", fit.absorbed_dof)?;
    out.set_item(
        "fe_group_counts",
        vec_usize_to_pyarray1(py, fit.fe_group_counts.clone())?,
    )?;
    out.set_item("connected_components", fit.connected_components)?;
    out.set_item("df_resid", fit.df_resid)?;
    out.set_item("df_t", fit.df_t)?;
    out.set_item(
        "n_eff",
        if fit.n_eff > 0.0 {
            fit.n_eff
        } else {
            fit.n_obs as f64
        },
    )?;
    out.set_item("weight_kind", weight_kind_label(fit.weight_kind))?;
    out.set_item("col_names", fit.col_names.clone())?;
    out.set_item("summary", summary_md)?;
    match wald_test {
        Some(ht) => out.set_item("wald_test", hypothesis_test_to_dict(py, ht.clone())?)?,
        None => out.set_item("wald_test", py.None())?,
    }
    Ok(out)
}

enum PanelPredInput<'py> {
    Matrix(Array2F64<'py>),
    Table(Table),
}

fn extract_panel_pred_input<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<PanelPredInput<'py>> {
    if let Ok(m) = extract_design_2d(obj) {
        return Ok(PanelPredInput::Matrix(m));
    }
    let tbl = extract_table(py, obj)?;
    Ok(PanelPredInput::Table(tbl))
}

/// Frozen multi-way HDFE Panel OLS / WLS result handle returned by `fit_fe_ols`,
/// `fit_fe_ols_formula`, `fit_fe_ols_multi`, and `PreparedFeOls.fit_outcome(s)`.
#[pyclass(frozen, mapping, name = "FeOlsResult", module = "statoxide.panel")]
pub(crate) struct PyFeOlsResult {
    pub(crate) fit: Arc<FeOlsFit>,
    wald_test: Option<HypothesisTest>,
}

impl PyRichFit for PyFeOlsResult {
    fn summary_table(&self) -> so_core::SummaryTable {
        self.fit.summary()
    }

    fn fit_diagnostics(&self) -> so_core::FitDiagnostics {
        self.fit.diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.fit.col_names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.fit.coefficients
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.fit.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.fit.t_values
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.fit.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        Some(self.fit.df_t)
    }

    fn extra_glance_fields<'py>(&self, _py: Python<'py>, out: &Bound<'py, PyDict>) -> PyResult<()> {
        out.set_item("sigma", self.fit.sigma)?;
        out.set_item("rss", self.fit.rss)?;
        out.set_item("within_r2", self.fit.within_r2)?;
        out.set_item("adj_within_r2", self.fit.adj_within_r2)?;
        out.set_item("overall_r2", self.fit.overall_r2)?;
        out.set_item("f_statistic", self.fit.f_statistic)?;
        out.set_item("f_p_value", self.fit.f_p_value)?;
        out.set_item("absorbed_dof", self.fit.absorbed_dof)?;
        out.set_item("n_singletons_dropped", self.fit.n_singletons_dropped)?;
        out.set_item("df_t", self.fit.df_t)?;
        out.set_item("vcov_kind", self.fit.vcov_kind.to_string())?;
        Ok(())
    }
}

impl PyFeOlsResult {
    pub(crate) fn to_model_column(
        &self,
        py: Python<'_>,
        vcov_override: Option<&ParsedVcovOverride<'_>>,
    ) -> PyResult<ModelColumn> {
        let Some(ov) = vcov_override else {
            return Ok(ModelColumn::from_fit(self.fit.as_ref()));
        };
        if ov.n_boot.is_some() || ov.seed.is_some() {
            return Err(PyValueError::new_err(
                "FeOlsResult refit-free vcov override in etable() does not support `n_boot` or `seed`",
            ));
        }
        let spec = parse_panel_vcov(
            &ov.vcov_kind,
            ov.clusters.as_ref(),
            ov.time_ids.as_ref(),
            ov.max_lags,
            &ov.kernel,
            ov.small_sample_correction.unwrap_or(true),
            ov.clip_psd,
        )?;
        let updated = py
            .detach(|| self.fit.with_vcov(&spec))
            .map_err(so_err_to_py)?;
        Ok(ModelColumn::from_fit(&updated))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shared refit-free covariance helper for FeOlsResult.vcov and FeOlsResult.confint"
    )]
    fn compute_vcov_and_df(
        &self,
        py: Python<'_>,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'_, PyAny>>,
        max_lags: Option<usize>,
        kernel: &str,
        small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'_, PyAny>>,
        clip_psd: bool,
    ) -> PyResult<(Mat<f64>, f64)> {
        let Some(kind_str) = vcov_kind else {
            if clusters.is_some()
                || max_lags.is_some()
                || time_ids.is_some()
                || small_sample_correction.is_some()
            {
                return Err(PyValueError::new_err(
                    "clusters, max_lags, time_ids, and small_sample_correction require `vcov_kind` to be specified",
                ));
            }
            return Ok((self.fit.vcov.clone(), self.fit.df_t));
        };
        let spec = parse_panel_vcov(
            kind_str,
            clusters,
            time_ids,
            max_lags,
            kernel,
            small_sample_correction.unwrap_or(true),
            clip_psd,
        )?;
        py.detach(|| self.fit.recompute_vcov(&spec))
            .map_err(so_err_to_py)
    }
}

#[pymethods]
impl PyFeOlsResult {
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.coefficients)
    }
    #[getter]
    fn vcov_kind(&self) -> String {
        self.fit.vcov_kind.to_string()
    }
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.std_errors)
    }
    #[getter]
    fn t_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.t_values)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.p_values)
    }
    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.fit.conf_int)
    }
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.residuals)
    }
    #[getter]
    fn rss(&self) -> f64 {
        self.fit.rss
    }
    #[getter]
    fn sigma(&self) -> f64 {
        self.fit.sigma
    }
    #[getter]
    fn within_r2(&self) -> f64 {
        self.fit.within_r2
    }
    #[getter]
    fn adj_within_r2(&self) -> f64 {
        self.fit.adj_within_r2
    }
    #[getter]
    fn overall_r2(&self) -> f64 {
        self.fit.overall_r2
    }
    #[getter]
    fn f_statistic(&self) -> f64 {
        self.fit.f_statistic
    }
    #[getter]
    fn f_p_value(&self) -> f64 {
        self.fit.f_p_value
    }
    #[getter]
    fn n_obs_input(&self) -> usize {
        self.fit.n_obs_input
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
    }
    #[getter]
    fn n_singletons_dropped(&self) -> usize {
        self.fit.n_singletons_dropped
    }
    #[getter]
    fn active_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        PyArray1::from_slice(py, &self.fit.active_mask)
    }
    #[getter]
    fn rank(&self) -> usize {
        self.fit.rank
    }
    #[getter]
    fn absorbed_dof(&self) -> usize {
        self.fit.absorbed_dof
    }
    #[getter]
    fn fe_group_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.fit.fe_group_counts.clone())
    }
    #[getter]
    fn connected_components(&self) -> usize {
        self.fit.connected_components
    }
    #[getter]
    fn df_resid(&self) -> f64 {
        self.fit.df_resid
    }
    #[getter]
    fn df_t(&self) -> f64 {
        self.fit.df_t
    }
    #[getter]
    fn n_eff(&self) -> f64 {
        if self.fit.n_eff > 0.0 {
            self.fit.n_eff
        } else {
            self.fit.n_obs as f64
        }
    }
    #[getter]
    fn weight_kind(&self) -> &'static str {
        weight_kind_label(self.fit.weight_kind)
    }
    #[getter]
    fn col_names(&self) -> Vec<String> {
        self.fit.col_names.clone()
    }
    #[getter]
    fn wald_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.wald_test {
            Some(ht) => Ok(hypothesis_test_to_dict(py, ht.clone())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }

    /// Return a structured [`SummaryTable`] of HDFE panel estimation results.
    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    /// Return the parameter covariance matrix, optionally recomputing an alternative
    /// HC/Cluster/HAC/Driscoll-Kraay covariance on the demeaned design without refitting HDFE.
    #[pyo3(signature = (vcov_kind = None, clusters = None, max_lags = None, kernel = "bartlett", small_sample_correction = None, time_ids = None, clip_psd = true))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches refit-free panel covariance override surface"
    )]
    fn vcov<'py>(
        &self,
        py: Python<'py>,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'py, PyAny>>,
        max_lags: Option<&Bound<'py, PyAny>>,
        kernel: &str,
        small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'py, PyAny>>,
        clip_psd: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let max_lags_val = extract_opt_usize_no_bool(max_lags, "max_lags")?;
        let (mat, _) = self.compute_vcov_and_df(
            py,
            vcov_kind,
            clusters,
            max_lags_val,
            kernel,
            small_sample_correction,
            time_ids,
            clip_psd,
        )?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Return a `(p, 2)` array of Student-t confidence intervals `[lower, upper]` at coverage `level`.
    #[pyo3(signature = (level = 0.95, vcov_kind = None, clusters = None, max_lags = None, kernel = "bartlett", small_sample_correction = None, time_ids = None, clip_psd = true))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches refit-free panel confidence interval override surface"
    )]
    fn confint<'py>(
        &self,
        py: Python<'py>,
        level: f64,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'py, PyAny>>,
        max_lags: Option<&Bound<'py, PyAny>>,
        kernel: &str,
        small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'py, PyAny>>,
        clip_psd: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let max_lags_val = extract_opt_usize_no_bool(max_lags, "max_lags")?;
        let se_owned: Vec<f64>;
        let (se_slice, df_t): (&[f64], f64) = if vcov_kind.is_some()
            || clusters.is_some()
            || max_lags_val.is_some()
            || time_ids.is_some()
            || small_sample_correction.is_some()
        {
            let (vmat, df) = self.compute_vcov_and_df(
                py,
                vcov_kind,
                clusters,
                max_lags_val,
                kernel,
                small_sample_correction,
                time_ids,
                clip_psd,
            )?;
            se_owned = (0..vmat.nrows())
                .map(|j| vmat[(j, j)].max(0.0).sqrt())
                .collect();
            (&se_owned, df)
        } else {
            (&self.fit.std_errors, self.fit.df_t)
        };
        let ci = compute_confint_matrix(&self.fit.coefficients, se_slice, Some(df_t), level)
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, ci.as_ref())
    }

    /// Predict the linear predictor `X @ coef` from a 2D array or formula table.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let pred_in = extract_panel_pred_input(py, x_new)?;
        let pred_ref = match &pred_in {
            PanelPredInput::Matrix(m) => Ok(m.as_mat_ref()?),
            PanelPredInput::Table(t) => Err(t),
        };
        let preds = py
            .detach(|| -> so_core::SoResult<Vec<f64>> {
                let p = self.fit.coefficients.len();
                match pred_ref {
                    Ok(xm) => {
                        if xm.ncols() != p {
                            return Err(so_core::SoError::DimensionMismatch {
                                context: "FeOlsResult.predict columns".to_owned(),
                                expected: p,
                                actual: xm.ncols(),
                            });
                        }
                        validate_finite_mat("x_new", xm)?;
                        mat_vec_mul(xm, &self.fit.coefficients)
                    }
                    Err(tbl) => {
                        let enc = self.fit.encoding.as_ref().ok_or_else(|| {
                            so_core::SoError::UnsupportedOperation(
                                "FeOlsResult.predict on a table/DataFrame requires a model fit via `fit_fe_ols_formula`"
                                    .to_owned(),
                            )
                        })?;
                        let pred_enc = predictor_only_encoding(enc, false, false);
                        let dm_new =
                            pred_enc.transform_with_policy(&tbl.as_view(), MissingPolicy::Raise)?;
                        mat_vec_mul(dm_new.x.as_ref(), &self.fit.coefficients)
                    }
                }
            })
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    #[pyo3(signature = (conf_int = false, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.build_tidy(py, conf_int, level)
    }

    fn glance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.build_glance(py)
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.build_to_polars(py)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.build_to_pandas(py)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.fit.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "FeOlsResult(n_obs={}, n_params={}, absorbed_dof={}, within_r2={:.4})",
            self.fit.n_obs,
            self.fit.coefficients.len(),
            self.fit.absorbed_dof,
            self.fit.within_r2,
        )
    }
}

fn re_fit_to_dict<'py>(py: Python<'py>, fit: RandomEffectsFit) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let vcov_label = fit.vcov_kind.to_string();
    let method_label = match fit.method {
        ReVarianceMethod::SwamyArora => "swamy_arora",
        ReVarianceMethod::WallaceHussain => "wallace_hussain",
        ReVarianceMethod::Nerlove => "nerlove",
    };
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("vcov_kind", vcov_label)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("t_values", vec_f64_to_pyarray1(py, fit.t_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("sigma_u2", fit.sigma_u2)?;
    out.set_item("sigma_alpha2", fit.sigma_alpha2)?;
    out.set_item("rho", fit.rho)?;
    out.set_item("theta_mean", fit.theta_mean)?;
    out.set_item("theta_min", fit.theta_min)?;
    out.set_item("theta_max", fit.theta_max)?;
    out.set_item("r2_overall", fit.r2_overall)?;
    out.set_item("r2_within", fit.r2_within)?;
    out.set_item("r2_between", fit.r2_between)?;
    out.set_item("r2_gls", fit.r2_gls)?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals))?;
    out.set_item("gls_residuals", vec_f64_to_pyarray1(py, fit.gls_residuals))?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_entities", fit.n_entities)?;
    out.set_item("df_resid", fit.df_resid)?;
    out.set_item("rank", fit.rank)?;
    out.set_item("method", method_label)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

fn panel_linear_fit_to_dict<'py>(
    py: Python<'py>,
    fit: PanelLinearFit,
) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let vcov_label = fit.vcov_kind.to_string();
    let out = PyDict::new(py);
    out.set_item("estimator_name", fit.estimator_name)?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("vcov_kind", vcov_label)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("t_values", vec_f64_to_pyarray1(py, fit.t_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals))?;
    out.set_item("rss", fit.rss)?;
    out.set_item("sigma", fit.sigma)?;
    out.set_item("r_squared", fit.r_squared)?;
    out.set_item("adj_r_squared", fit.adj_r_squared)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("rank", fit.rank)?;
    out.set_item("df_resid", fit.df_resid)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

fn dynamic_panel_fit_to_dict<'py>(
    py: Python<'py>,
    fit: DynamicPanelGmmFit,
) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let method_label = match fit.method {
        DynamicPanelMethod::Difference => "difference",
        DynamicPanelMethod::System => "system",
    };
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item(
        "step1_coefficients",
        vec_f64_to_pyarray1(py, fit.step1_coefficients),
    )?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("vcov_naive", mat_to_pyarray2(py, fit.vcov_naive.as_ref())?)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    match fit.hansen_j {
        Some(ht) => out.set_item("hansen_j", hypothesis_test_to_dict(py, ht)?)?,
        None => out.set_item("hansen_j", py.None())?,
    }
    match fit.ar1_test {
        Some(ht) => out.set_item("ar1_test", hypothesis_test_to_dict(py, ht)?)?,
        None => out.set_item("ar1_test", py.None())?,
    }
    match fit.ar2_test {
        Some(ht) => out.set_item("ar2_test", hypothesis_test_to_dict(py, ht)?)?,
        None => out.set_item("ar2_test", py.None())?,
    }
    out.set_item("n_entities", fit.n_entities)?;
    out.set_item("n_diff_obs", fit.n_diff_obs)?;
    out.set_item("n_total_obs", fit.n_total_obs)?;
    out.set_item("n_instruments", fit.n_instruments)?;
    out.set_item("method", method_label)?;
    out.set_item("two_step", fit.two_step)?;
    out.set_item("windmeijer_applied", fit.windmeijer_applied)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

fn iv_diagnostics_to_dict<'py>(py: Python<'py>, d: &IvDiagnostics) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("first_stage_f", PyArray1::from_slice(py, &d.first_stage_f))?;
    out.set_item(
        "first_stage_p_values",
        PyArray1::from_slice(py, &d.first_stage_p_values),
    )?;
    out.set_item("cragg_donald_f", d.cragg_donald_f)?;
    out.set_item("kleibergen_paap_rk_f", d.kleibergen_paap_rk_f)?;
    out.set_item(
        "anderson_rubin_test",
        hypothesis_test_to_dict(py, d.anderson_rubin_test.clone())?,
    )?;
    match d.anderson_rubin_ci {
        Some(ci) => out.set_item("anderson_rubin_ci", conf_int_to_dict(py, ci)?)?,
        None => out.set_item("anderson_rubin_ci", py.None())?,
    }
    out.set_item("anderson_rubin_ci_unbounded", d.anderson_rubin_ci_unbounded)?;
    match &d.overid_test {
        Some(ht) => out.set_item("overid_test", hypothesis_test_to_dict(py, ht.clone())?)?,
        None => out.set_item("overid_test", py.None())?,
    }
    match &d.centered_j_test {
        Some(ht) => out.set_item("centered_j_test", hypothesis_test_to_dict(py, ht.clone())?)?,
        None => out.set_item("centered_j_test", py.None())?,
    }
    out.set_item(
        "endogeneity_test",
        hypothesis_test_to_dict(py, d.endogeneity_test.clone())?,
    )?;
    Ok(out)
}

fn iv_estimator_label(est: IvEstimator) -> String {
    match est {
        IvEstimator::TwoSls => "2sls".to_owned(),
        IvEstimator::Liml => "liml".to_owned(),
        IvEstimator::Fuller(a) => format!("fuller({a})"),
        IvEstimator::Gmm { steps } => format!("gmm({steps})"),
        IvEstimator::Cue => "cue".to_owned(),
        IvEstimator::Jive => "jive".to_owned(),
        IvEstimator::Ujive => "ujive".to_owned(),
    }
}

fn iv_fit_to_dict<'py>(
    py: Python<'py>,
    fit: &IvFit,
    wald_test: Option<&HypothesisTest>,
) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let vcov_label = fit.vcov_kind.to_string();
    let est_label = iv_estimator_label(fit.estimator);
    let out = PyDict::new(py);
    out.set_item("coefficients", PyArray1::from_slice(py, &fit.coefficients))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("vcov_kind", vcov_label)?;
    out.set_item("std_errors", PyArray1::from_slice(py, &fit.std_errors))?;
    out.set_item("statistics", PyArray1::from_slice(py, &fit.statistics))?;
    out.set_item("p_values", PyArray1::from_slice(py, &fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("residuals", PyArray1::from_slice(py, &fit.residuals))?;
    out.set_item("rss", fit.rss)?;
    out.set_item("sigma", fit.sigma)?;
    out.set_item("r_squared", fit.r_squared)?;
    out.set_item("kappa", fit.kappa)?;
    out.set_item("gmm_objective", fit.gmm_objective)?;
    out.set_item("diagnostics", iv_diagnostics_to_dict(py, &fit.diagnostics)?)?;
    out.set_item("estimator", est_label)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_singletons_dropped", fit.n_singletons_dropped)?;
    out.set_item("absorbed_dof", fit.absorbed_dof)?;
    out.set_item("n_exog", fit.n_exog)?;
    out.set_item("n_endog", fit.n_endog)?;
    out.set_item("n_excl_instruments", fit.n_excl_instruments)?;
    out.set_item("df_resid", fit.df_resid)?;
    out.set_item(
        "n_obs_raw",
        if fit.n_obs_raw > 0 {
            fit.n_obs_raw
        } else {
            fit.n_obs
        },
    )?;
    out.set_item(
        "n_eff",
        if fit.n_eff > 0.0 {
            fit.n_eff
        } else {
            fit.n_obs as f64
        },
    )?;
    out.set_item("weight_kind", weight_kind_label(fit.weight_kind))?;
    out.set_item("col_names", fit.col_names.clone())?;
    out.set_item("summary", summary_md)?;
    match wald_test {
        Some(ht) => out.set_item("wald_test", hypothesis_test_to_dict(py, ht.clone())?)?,
        None => out.set_item("wald_test", py.None())?,
    }
    Ok(out)
}

impl PyReadonlyMapping for PyFeOlsResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        fe_ols_fit_to_dict(py, &self.fit, self.wald_test.as_ref())
    }
}

/// Frozen Instrumental Variables result handle returned by `fit_iv` and `fit_iv_formula`.
#[pyclass(frozen, mapping, name = "IvResult", module = "statoxide.panel")]
pub(crate) struct PyIvResult {
    pub(crate) fit: Arc<IvFit>,
    wald_test: Option<HypothesisTest>,
}

impl PyIvResult {
    pub(crate) fn to_model_column(
        &self,
        _py: Python<'_>,
        vcov_override: Option<&ParsedVcovOverride<'_>>,
    ) -> PyResult<ModelColumn> {
        if let Some(ov) = vcov_override {
            return Err(PyValueError::new_err(format!(
                "refit-free vcov override ({:?}) in etable() is not supported on IvResult; pass `vcov` to `fit_iv` / `fit_iv_formula` directly or pass `None` for the IV column in a per-model `vcov=[...]` sequence",
                ov.vcov_kind
            )));
        }
        Ok(ModelColumn::from_fit(self.fit.as_ref()))
    }
}

impl PyRichFit for PyIvResult {
    fn summary_table(&self) -> so_core::SummaryTable {
        self.fit.summary()
    }

    fn fit_diagnostics(&self) -> so_core::FitDiagnostics {
        self.fit.diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.fit.col_names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.fit.coefficients
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.fit.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.fit.statistics
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.fit.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        self.fit.df_t
    }

    fn extra_glance_fields<'py>(&self, _py: Python<'py>, out: &Bound<'py, PyDict>) -> PyResult<()> {
        out.set_item("sigma", self.fit.sigma)?;
        out.set_item("rss", self.fit.rss)?;
        out.set_item("estimator", iv_estimator_label(self.fit.estimator))?;
        out.set_item("absorbed_dof", self.fit.absorbed_dof)?;
        out.set_item("n_exog", self.fit.n_exog)?;
        out.set_item("n_endog", self.fit.n_endog)?;
        out.set_item("n_excl_instruments", self.fit.n_excl_instruments)?;
        out.set_item("cragg_donald_f", self.fit.diagnostics.cragg_donald_f)?;
        out.set_item(
            "kleibergen_paap_rk_f",
            self.fit.diagnostics.kleibergen_paap_rk_f,
        )?;
        out.set_item("vcov_kind", self.fit.vcov_kind.to_string())?;
        Ok(())
    }
}

#[pymethods]
impl PyIvResult {
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.coefficients)
    }
    #[getter]
    fn vcov_kind(&self) -> String {
        self.fit.vcov_kind.to_string()
    }
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.std_errors)
    }
    #[getter]
    fn statistics<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.statistics)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.p_values)
    }
    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.fit.conf_int)
    }
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.residuals)
    }
    #[getter]
    fn rss(&self) -> f64 {
        self.fit.rss
    }
    #[getter]
    fn sigma(&self) -> f64 {
        self.fit.sigma
    }
    #[getter]
    fn r_squared(&self) -> f64 {
        self.fit.r_squared
    }
    #[getter]
    fn kappa(&self) -> Option<f64> {
        self.fit.kappa
    }
    #[getter]
    fn gmm_objective(&self) -> Option<f64> {
        self.fit.gmm_objective
    }
    #[getter]
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        iv_diagnostics_to_dict(py, &self.fit.diagnostics)
    }
    #[getter]
    fn estimator(&self) -> String {
        iv_estimator_label(self.fit.estimator)
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
    }
    #[getter]
    fn n_obs_raw(&self) -> usize {
        if self.fit.n_obs_raw > 0 {
            self.fit.n_obs_raw
        } else {
            self.fit.n_obs
        }
    }
    #[getter]
    fn n_eff(&self) -> f64 {
        if self.fit.n_eff > 0.0 {
            self.fit.n_eff
        } else {
            self.fit.n_obs as f64
        }
    }
    #[getter]
    fn weight_kind(&self) -> &'static str {
        weight_kind_label(self.fit.weight_kind)
    }
    #[getter]
    fn n_singletons_dropped(&self) -> usize {
        self.fit.n_singletons_dropped
    }
    #[getter]
    fn absorbed_dof(&self) -> usize {
        self.fit.absorbed_dof
    }
    #[getter]
    fn n_exog(&self) -> usize {
        self.fit.n_exog
    }
    #[getter]
    fn n_endog(&self) -> usize {
        self.fit.n_endog
    }
    #[getter]
    fn n_excl_instruments(&self) -> usize {
        self.fit.n_excl_instruments
    }
    #[getter]
    fn df_resid(&self) -> f64 {
        self.fit.df_resid
    }
    #[getter]
    fn col_names(&self) -> Vec<String> {
        self.fit.col_names.clone()
    }
    #[getter]
    fn wald_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.wald_test {
            Some(ht) => Ok(hypothesis_test_to_dict(py, ht.clone())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }

    /// Return a structured [`SummaryTable`] of IV estimation results and weak-IV diagnostics.
    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    /// Return the stored IV parameter covariance matrix.
    ///
    /// Rejects refit-required covariance overrides cleanly with `ValueError`.
    #[pyo3(signature = (vcov_kind = None))]
    fn vcov<'py>(
        &self,
        py: Python<'py>,
        vcov_kind: Option<&str>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        if let Some(kind) = vcov_kind {
            return Err(PyValueError::new_err(format!(
                "refit-free vcov(vcov_kind={kind:?}) is not supported on IV fits; pass `vcov` to `fit_iv` / `fit_iv_formula` directly"
            )));
        }
        mat_to_pyarray2(py, self.fit.vcov.as_ref())
    }

    /// Return a `(p, 2)` array of confidence intervals `[lower, upper]` at coverage `level`.
    #[pyo3(signature = (level = 0.95))]
    fn confint<'py>(&self, py: Python<'py>, level: f64) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let ci = compute_confint_matrix(
            &self.fit.coefficients,
            &self.fit.std_errors,
            self.inference_df(),
            level,
        )
        .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, ci.as_ref())
    }

    /// Predict structural linear responses `X_exog @ beta_exog + X_endog @ beta_endog`.
    #[pyo3(signature = (x_exog, x_endog = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_exog: &Bound<'py, PyAny>,
        x_endog: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if let Some(endog_obj) = x_endog {
            let ex_h = extract_design_2d(x_exog)?;
            let en_h = extract_design_2d(endog_obj)?;
            let ex_ref = ex_h.as_mat_ref()?;
            let en_ref = en_h.as_mat_ref()?;
            let preds = py
                .detach(|| -> so_core::SoResult<Vec<f64>> {
                    if ex_ref.ncols() != self.fit.n_exog {
                        return Err(so_core::SoError::DimensionMismatch {
                            context: "IvResult.predict x_exog columns".to_owned(),
                            expected: self.fit.n_exog,
                            actual: ex_ref.ncols(),
                        });
                    }
                    if en_ref.ncols() != self.fit.n_endog {
                        return Err(so_core::SoError::DimensionMismatch {
                            context: "IvResult.predict x_endog columns".to_owned(),
                            expected: self.fit.n_endog,
                            actual: en_ref.ncols(),
                        });
                    }
                    if ex_ref.nrows() != en_ref.nrows() {
                        return Err(so_core::SoError::DimensionMismatch {
                            context: "IvResult.predict row count".to_owned(),
                            expected: ex_ref.nrows(),
                            actual: en_ref.nrows(),
                        });
                    }
                    validate_finite_mat("x_exog", ex_ref)?;
                    validate_finite_mat("x_endog", en_ref)?;
                    let b_ex = &self.fit.coefficients[..self.fit.n_exog];
                    let b_en = &self.fit.coefficients[self.fit.n_exog..];
                    let mut out = mat_vec_mul(ex_ref, b_ex)?;
                    let p_en = mat_vec_mul(en_ref, b_en)?;
                    for (slot, v) in out.iter_mut().zip(p_en) {
                        *slot += v;
                    }
                    Ok(out)
                })
                .map_err(so_err_to_py)?;
            return Ok(vec_f64_to_pyarray1(py, preds));
        }

        let pred_in = extract_panel_pred_input(py, x_exog)?;
        let pred_ref = match &pred_in {
            PanelPredInput::Matrix(m) => Ok(m.as_mat_ref()?),
            PanelPredInput::Table(t) => Err(t),
        };
        let preds = py
            .detach(|| -> so_core::SoResult<Vec<f64>> {
                let p = self.fit.coefficients.len();
                match pred_ref {
                    Ok(xm) => {
                        if xm.ncols() != p {
                            return Err(so_core::SoError::DimensionMismatch {
                                context: "IvResult.predict combined matrix columns".to_owned(),
                                expected: p,
                                actual: xm.ncols(),
                            });
                        }
                        validate_finite_mat("x_exog", xm)?;
                        mat_vec_mul(xm, &self.fit.coefficients)
                    }
                    Err(tbl) => {
                        let enc = self.fit.encoding.as_ref().ok_or_else(|| {
                            so_core::SoError::UnsupportedOperation(
                                "IvResult.predict on a table/DataFrame requires a model fit via `fit_iv_formula`"
                                    .to_owned(),
                            )
                        })?;
                        let pred_enc = predictor_only_encoding(enc, true, false);
                        let dm_new =
                            pred_enc.transform_with_policy(&tbl.as_view(), MissingPolicy::Raise)?;
                        let (ref endog_mat, _) = dm_new.iv_endog.ok_or_else(|| {
                            so_core::SoError::FormulaError(
                                "IvResult.predict table is missing endogenous regressor column(s)"
                                    .to_owned(),
                            )
                        })?;
                        let b_ex = &self.fit.coefficients[..self.fit.n_exog];
                        let b_en = &self.fit.coefficients[self.fit.n_exog..];
                        let mut out = if self.fit.n_exog > 0 {
                            mat_vec_mul(dm_new.x.as_ref(), b_ex)?
                        } else {
                            vec![0.0_f64; endog_mat.nrows()]
                        };
                        let p_en = mat_vec_mul(endog_mat.as_ref(), b_en)?;
                        for (slot, v) in out.iter_mut().zip(p_en) {
                            *slot += v;
                        }
                        Ok(out)
                    }
                }
            })
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    #[pyo3(signature = (conf_int = false, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.build_tidy(py, conf_int, level)
    }

    fn glance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.build_glance(py)
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.build_to_polars(py)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.build_to_pandas(py)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.fit.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "IvResult(estimator={:?}, n_obs={}, n_exog={}, n_endog={}, n_excl_instruments={})",
            iv_estimator_label(self.fit.estimator),
            self.fit.n_obs,
            self.fit.n_exog,
            self.fit.n_endog,
            self.fit.n_excl_instruments,
        )
    }
}

impl PyReadonlyMapping for PyIvResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        iv_fit_to_dict(py, &self.fit, self.wald_test.as_ref())
    }
}

fn equation_fit_to_dict<'py>(py: Python<'py>, eq: EquationFit) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("name", eq.name)?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, eq.coefficients))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, eq.std_errors))?;
    out.set_item("t_values", vec_f64_to_pyarray1(py, eq.t_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, eq.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &eq.conf_int)?)?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, eq.residuals))?;
    out.set_item("r_squared", eq.r_squared)?;
    out.set_item("col_names", eq.col_names)?;
    Ok(out)
}

fn sur_fit_to_dict<'py>(py: Python<'py>, fit: SurFit) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let eq_list = PyList::empty(py);
    for eq in fit.equations {
        eq_list.append(equation_fit_to_dict(py, eq)?)?;
    }
    let out = PyDict::new(py);
    out.set_item("equations", eq_list)?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("sigma", mat_to_pyarray2(py, fit.sigma.as_ref())?)?;
    out.set_item("system_r2", fit.system_r2)?;
    out.set_item(
        "breusch_pagan_lm",
        hypothesis_test_to_dict(py, fit.breusch_pagan_lm)?,
    )?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

fn three_sls_fit_to_dict<'py>(py: Python<'py>, fit: ThreeSlsFit) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let eq_list = PyList::empty(py);
    for eq in fit.equations {
        eq_list.append(equation_fit_to_dict(py, eq)?)?;
    }
    let out = PyDict::new(py);
    out.set_item("equations", eq_list)?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("sigma", mat_to_pyarray2(py, fit.sigma.as_ref())?)?;
    out.set_item("system_r2", fit.system_r2)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_instruments", fit.n_instruments)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

fn fama_macbeth_fit_to_dict<'py>(
    py: Python<'py>,
    fit: FamaMacBethFit,
) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let se_label = match fit.se_method {
        FamaMacBethSeMethod::FamaMacBeth => "fama_macbeth",
        FamaMacBethSeMethod::NeweyWest => "newey_west",
        FamaMacBethSeMethod::Shanken => "shanken",
    };
    let out = PyDict::new(py);
    out.set_item("risk_premia", vec_f64_to_pyarray1(py, fit.risk_premia))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("vcov_fm", mat_to_pyarray2(py, fit.vcov_fm.as_ref())?)?;
    out.set_item("vcov_hac", mat_to_pyarray2(py, fit.vcov_hac.as_ref())?)?;
    out.set_item(
        "vcov_shanken",
        mat_to_pyarray2(py, fit.vcov_shanken.as_ref())?,
    )?;
    out.set_item("shanken_factor", fit.shanken_factor)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("t_values", vec_f64_to_pyarray1(py, fit.t_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("alphas", vec_f64_to_pyarray1(py, fit.alphas))?;
    out.set_item("betas", mat_to_pyarray2(py, fit.betas.as_ref())?)?;
    out.set_item(
        "lambda_series",
        mat_to_pyarray2(py, fit.lambda_series.as_ref())?,
    )?;
    out.set_item("mean_cross_sectional_r2", fit.mean_cross_sectional_r2)?;
    match fit.grs_test {
        Some(ht) => out.set_item("grs_test", hypothesis_test_to_dict(py, ht)?)?,
        None => out.set_item("grs_test", py.None())?,
    }
    out.set_item("n_periods", fit.n_periods)?;
    out.set_item("n_assets", fit.n_assets)?;
    out.set_item("n_factors", fit.n_factors)?;
    out.set_item("se_method", se_label)?;
    out.set_item("param_names", fit.param_names)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

fn att_gt_cell_to_dict<'py>(py: Python<'py>, c: AttGtCell) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("group", c.group)?;
    out.set_item("time", c.time)?;
    out.set_item("base_period", c.base_period)?;
    out.set_item("event_time", c.event_time)?;
    out.set_item("att", c.att)?;
    out.set_item("std_error", c.std_error)?;
    out.set_item("z_value", c.z_value)?;
    out.set_item("p_value", c.p_value)?;
    out.set_item("pointwise_ci", conf_int_to_dict(py, c.pointwise_ci)?)?;
    out.set_item("uniform_ci", conf_int_to_dict(py, c.uniform_ci)?)?;
    out.set_item("n_treated", c.n_treated)?;
    out.set_item("n_control", c.n_control)?;
    Ok(out)
}

fn did_agg_entry_to_dict<'py>(py: Python<'py>, e: DidAggEntry) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("label", e.label)?;
    out.set_item("key", e.key)?;
    out.set_item("att", e.att)?;
    out.set_item("std_error", e.std_error)?;
    out.set_item("z_value", e.z_value)?;
    out.set_item("p_value", e.p_value)?;
    out.set_item("pointwise_ci", conf_int_to_dict(py, e.pointwise_ci)?)?;
    out.set_item("uniform_ci", conf_int_to_dict(py, e.uniform_ci)?)?;
    Ok(out)
}

fn did_agg_result_to_dict<'py>(
    py: Python<'py>,
    agg: DidAggregationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let kind_str = match agg.kind {
        DidAggregation::Simple => "simple",
        DidAggregation::Dynamic => "dynamic",
        DidAggregation::Group => "group",
        DidAggregation::Calendar => "calendar",
    };
    let entries = PyList::empty(py);
    for e in agg.entries {
        entries.append(did_agg_entry_to_dict(py, e)?)?;
    }
    let out = PyDict::new(py);
    out.set_item("kind", kind_str)?;
    out.set_item("overall_att", agg.overall_att)?;
    out.set_item("overall_se", agg.overall_se)?;
    out.set_item("overall_p_value", agg.overall_p_value)?;
    out.set_item("overall_ci", conf_int_to_dict(py, agg.overall_ci)?)?;
    out.set_item("crit_val", agg.crit_val)?;
    out.set_item("entries", entries)?;
    Ok(out)
}

fn event_time_est_to_dict<'py>(
    py: Python<'py>,
    e: EventTimeEstimate,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("event_time", e.event_time)?;
    out.set_item("estimate", e.estimate)?;
    out.set_item("std_error", e.std_error)?;
    out.set_item("statistic", e.statistic)?;
    out.set_item("p_value", e.p_value)?;
    out.set_item("conf_int", conf_int_to_dict(py, e.conf_int)?)?;
    Ok(out)
}

fn event_time_list<'py>(
    py: Python<'py>,
    ests: Vec<EventTimeEstimate>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for e in ests {
        list.append(event_time_est_to_dict(py, e)?)?;
    }
    Ok(list)
}

fn synth_fit_to_dict<'py>(py: Python<'py>, fit: SynthFit) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("treated_unit", fit.treated_unit)?;
    out.set_item("treat_time", fit.treat_time)?;
    out.set_item("donor_units", vec_usize_to_pyarray1(py, fit.donor_units)?)?;
    out.set_item("weights", vec_f64_to_pyarray1(py, fit.weights))?;
    out.set_item(
        "treated_outcome",
        vec_f64_to_pyarray1(py, fit.treated_outcome),
    )?;
    out.set_item(
        "synthetic_outcome",
        vec_f64_to_pyarray1(py, fit.synthetic_outcome),
    )?;
    out.set_item("att_by_period", vec_f64_to_pyarray1(py, fit.att_by_period))?;
    out.set_item("att", fit.att)?;
    out.set_item("pre_rmspe", fit.pre_rmspe)?;
    out.set_item("post_rmspe", fit.post_rmspe)?;
    out.set_item("rmspe_ratio", fit.rmspe_ratio)?;
    out.set_item("placebo_p_value", fit.placebo_p_value)?;
    match fit.placebo_ratios {
        Some(v) => out.set_item("placebo_ratios", vec_f64_to_pyarray1(py, v))?,
        None => out.set_item("placebo_ratios", py.None())?,
    }
    Ok(out)
}

fn sdid_fit_to_dict<'py>(py: Python<'py>, fit: SdidFit) -> PyResult<Bound<'py, PyDict>> {
    let se_label = match fit.se_method {
        SdidSeMethod::Placebo => "placebo",
        SdidSeMethod::Jackknife => "jackknife",
        SdidSeMethod::Bootstrap => "bootstrap",
    };
    let out = PyDict::new(py);
    out.set_item("att", fit.att)?;
    out.set_item("std_error", fit.std_error)?;
    out.set_item("z_value", fit.z_value)?;
    out.set_item("p_value", fit.p_value)?;
    out.set_item("conf_int", conf_int_to_dict(py, fit.conf_int)?)?;
    out.set_item("unit_weights", vec_f64_to_pyarray1(py, fit.unit_weights))?;
    out.set_item("time_weights", vec_f64_to_pyarray1(py, fit.time_weights))?;
    out.set_item(
        "control_units",
        vec_usize_to_pyarray1(py, fit.control_units)?,
    )?;
    out.set_item(
        "treated_units",
        vec_usize_to_pyarray1(py, fit.treated_units)?,
    )?;
    out.set_item("treat_time", fit.treat_time)?;
    out.set_item("zeta_unit", fit.zeta_unit)?;
    out.set_item("zeta_time", fit.zeta_time)?;
    out.set_item("sigma_delta", fit.sigma_delta)?;
    out.set_item("se_method", se_label)?;
    Ok(out)
}

fn aug_synth_fit_to_dict<'py>(py: Python<'py>, fit: AugSynthFit) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("treated_unit", fit.treated_unit)?;
    out.set_item("treat_time", fit.treat_time)?;
    out.set_item("donor_units", vec_usize_to_pyarray1(py, fit.donor_units)?)?;
    out.set_item("scm_weights", vec_f64_to_pyarray1(py, fit.scm_weights))?;
    out.set_item("ascm_weights", vec_f64_to_pyarray1(py, fit.ascm_weights))?;
    out.set_item("lambda", fit.lambda)?;
    out.set_item("synthetic_scm", vec_f64_to_pyarray1(py, fit.synthetic_scm))?;
    out.set_item(
        "synthetic_ascm",
        vec_f64_to_pyarray1(py, fit.synthetic_ascm),
    )?;
    out.set_item("att_by_period", vec_f64_to_pyarray1(py, fit.att_by_period))?;
    out.set_item("att", fit.att)?;
    out.set_item("pre_rmspe_scm", fit.pre_rmspe_scm)?;
    out.set_item("pre_rmspe_ascm", fit.pre_rmspe_ascm)?;
    out.set_item("l2_imbalance_scm", fit.l2_imbalance_scm)?;
    out.set_item("l2_imbalance_ascm", fit.l2_imbalance_ascm)?;
    Ok(out)
}

fn rdd_fit_to_dict<'py>(py: Python<'py>, fit: RddFit) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let kernel_label = match fit.kernel {
        RddKernel::Triangular => "triangular",
        RddKernel::Epanechnikov => "epanechnikov",
        RddKernel::Uniform => "uniform",
    };
    let out = PyDict::new(py);
    out.set_item("is_fuzzy", fit.is_fuzzy)?;
    out.set_item("tau_conventional", fit.tau_conventional)?;
    out.set_item("se_conventional", fit.se_conventional)?;
    out.set_item("z_conventional", fit.z_conventional)?;
    out.set_item("p_conventional", fit.p_conventional)?;
    out.set_item(
        "ci_conventional",
        conf_int_to_dict(py, fit.ci_conventional)?,
    )?;
    out.set_item("tau_bias_corrected", fit.tau_bias_corrected)?;
    out.set_item("bias_estimate", fit.bias_estimate)?;
    out.set_item("se_robust", fit.se_robust)?;
    out.set_item("z_robust", fit.z_robust)?;
    out.set_item("p_robust", fit.p_robust)?;
    out.set_item("ci_robust", conf_int_to_dict(py, fit.ci_robust)?)?;
    out.set_item("bandwidth", fit.bandwidth)?;
    out.set_item("bias_bandwidth", fit.bias_bandwidth)?;
    out.set_item("cutoff", fit.cutoff)?;
    out.set_item("poly_order", fit.poly_order)?;
    out.set_item("bias_poly_order", fit.bias_poly_order)?;
    out.set_item("kernel", kernel_label)?;
    out.set_item("n_left", fit.n_left)?;
    out.set_item("n_right", fit.n_right)?;
    out.set_item("n_eff_left", fit.n_eff_left)?;
    out.set_item("n_eff_right", fit.n_eff_right)?;
    out.set_item("first_stage_jump", fit.first_stage_jump)?;
    out.set_item("first_stage_se", fit.first_stage_se)?;
    out.set_item("first_stage_z", fit.first_stage_z)?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

// ============================================================================
// 1. Panel Linear & Dynamic Panel GMM
// ============================================================================

/// Fit multi-way High-Dimensional Fixed-Effects (HDFE) Panel OLS / WLS.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    fe_groups = None,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    drop_singletons = true,
    nested_fe_dof_adjust = true,
    hdfe_tol = 1e-10,
    hdfe_max_iter = 10000,
    alpha = 0.05,
    col_names = None,
    wald_r = None,
    wald_q = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full FeOlsConfig + PanelVcovSpec econometric surface"
)]
fn fit_fe_ols<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    fe_groups: Option<&Bound<'py, PyAny>>,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    drop_singletons: bool,
    nested_fe_dof_adjust: bool,
    hdfe_tol: f64,
    hdfe_max_iter: usize,
    alpha: f64,
    col_names: Option<Vec<String>>,
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyFeOlsResult> {
    let yh = Array1F64::extract(y)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let xref = xh.as_mat_ref()?;
    let fe_owned = extract_fe_groups_opt(fe_groups)?;
    let weights_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let policy = match missing {
        Some(m) => parse_missing_policy(m)?,
        None => MissingPolicy::Raise,
    };
    let wald_spec = extract_wald_restriction(wald_r, wald_q)?;
    let wald_ref = match &wald_spec {
        Some((rm, qv)) => Some((rm.as_mat_ref()?, qv.as_slice())),
        None => None,
    };
    let vcov_spec = parse_panel_vcov(
        vcov,
        clusters,
        time_ids,
        hac_lags,
        hac_kernel,
        small_sample_correction,
        clip_psd,
    )?;
    let cfg = FeOlsConfig {
        vcov: vcov_spec,
        weights: typed_weights,
        missing: policy,
        drop_singletons,
        nested_fe_dof_adjust,
        hdfe_tol,
        hdfe_max_iter,
        alpha,
        col_names,
    };
    let res = py
        .detach(|| -> so_core::SoResult<PyFeOlsResult> {
            let fe_refs: Vec<&[usize]> = fe_owned.iter().map(Vec::as_slice).collect();
            let fit = FeOlsModel::fit(ys, xref, &fe_refs, &cfg)?;
            let wald = match wald_ref {
                Some((rm, qv)) => Some(fit.wald_test(rm, qv)?),
                None => None,
            };
            Ok(PyFeOlsResult {
                fit: Arc::new(fit),
                wald_test: wald,
            })
        })
        .map_err(so_err_to_py)?;
    Ok(res)
}

/// Prepared multi-way HDFE Panel OLS / WLS design handle caching singleton pruning,
/// demeaned regressors, weighted rank-revealing QR factorization, and covariance bread
/// across arbitrary outcomes (`so_panel::PreparedFeOls`).
#[pyclass(frozen, name = "PreparedFeOls", module = "statoxide.panel")]
struct PyPreparedFeOls {
    inner: Arc<PreparedFeOls>,
}

#[pymethods]
impl PyPreparedFeOls {
    #[getter]
    fn n_obs_input(&self) -> usize {
        self.inner.n_obs_input()
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs()
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    #[getter]
    fn n_singletons_dropped(&self) -> usize {
        self.inner.n_singletons_dropped()
    }

    #[getter]
    fn rank(&self) -> usize {
        self.inner.rank()
    }

    #[getter]
    fn absorbed_dof(&self) -> usize {
        self.inner.absorbed_dof()
    }

    #[getter]
    fn connected_components(&self) -> usize {
        self.inner.connected_components()
    }

    #[getter]
    fn hdfe_tol(&self) -> f64 {
        self.inner.hdfe_tol()
    }

    #[getter]
    fn active_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        PyArray1::from_slice(py, self.inner.active_mask())
    }

    /// Fit a single complete outcome `y` against this prepared HDFE design, returning
    /// a full `FeOlsFit` dict without recomputing regressor demeaning or QR factorization.
    #[pyo3(signature = (
        y,
        vcov = None,
        clusters = None,
        time_ids = None,
        hac_lags = None,
        hac_kernel = "bartlett",
        small_sample_correction = true,
        clip_psd = true,
        wald_r = None,
        wald_q = None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches PreparedFeOls::fit_outcome optional vcov override and Wald test surface"
    )]
    fn fit_outcome<'py>(
        &self,
        py: Python<'py>,
        y: &Bound<'py, PyAny>,
        vcov: Option<&str>,
        clusters: Option<&Bound<'py, PyAny>>,
        time_ids: Option<&Bound<'py, PyAny>>,
        hac_lags: Option<usize>,
        hac_kernel: &str,
        small_sample_correction: bool,
        clip_psd: bool,
        wald_r: Option<&Bound<'py, PyAny>>,
        wald_q: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<PyFeOlsResult> {
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let wald_spec = extract_wald_restriction(wald_r, wald_q)?;
        let wald_ref = match &wald_spec {
            Some((rm, qv)) => Some((rm.as_mat_ref()?, qv.as_slice())),
            None => None,
        };
        let vcov_override = match vcov {
            Some(v) => Some(parse_panel_vcov(
                v,
                clusters,
                time_ids,
                hac_lags,
                hac_kernel,
                small_sample_correction,
                clip_psd,
            )?),
            None => {
                if clusters.is_some() || time_ids.is_some() || hac_lags.is_some() {
                    return Err(PyValueError::new_err(
                        "clusters, time_ids, and hac_lags overrides require `vcov` to be specified",
                    ));
                }
                None
            }
        };
        let (mut fit, wald) = py
            .detach(|| -> so_core::SoResult<_> {
                let fit = self.inner.fit_outcome(ys, vcov_override.as_ref())?;
                let wald = match wald_ref {
                    Some((rm, qv)) => Some(fit.wald_test(rm, qv)?),
                    None => None,
                };
                Ok((fit, wald))
            })
            .map_err(so_err_to_py)?;
        fit.attach_prepared(Arc::clone(&self.inner));
        Ok(PyFeOlsResult {
            fit: Arc::new(fit),
            wald_test: wald,
        })
    }

    /// Fit a batch of complete outcomes `ys` (2D `(n, k)` array or sequence of 1D arrays)
    /// against this prepared HDFE design, returning a list of `FeOlsFit` dicts.
    #[pyo3(signature = (
        ys,
        vcov = None,
        clusters = None,
        time_ids = None,
        hac_lags = None,
        hac_kernel = "bartlett",
        small_sample_correction = true,
        clip_psd = true,
        wald_r = None,
        wald_q = None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches PreparedFeOls::fit_outcomes optional vcov override and Wald test surface"
    )]
    fn fit_outcomes<'py>(
        &self,
        py: Python<'py>,
        ys: &Bound<'py, PyAny>,
        vcov: Option<&str>,
        clusters: Option<&Bound<'py, PyAny>>,
        time_ids: Option<&Bound<'py, PyAny>>,
        hac_lags: Option<usize>,
        hac_kernel: &str,
        small_sample_correction: bool,
        clip_psd: bool,
        wald_r: Option<&Bound<'py, PyAny>>,
        wald_q: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let ys_owned = extract_multi_outcomes(ys, self.inner.n_obs_input())?;
        let wald_spec = extract_wald_restriction(wald_r, wald_q)?;
        let wald_ref = match &wald_spec {
            Some((rm, qv)) => Some((rm.as_mat_ref()?, qv.as_slice())),
            None => None,
        };
        let vcov_override = match vcov {
            Some(v) => Some(parse_panel_vcov(
                v,
                clusters,
                time_ids,
                hac_lags,
                hac_kernel,
                small_sample_correction,
                clip_psd,
            )?),
            None => {
                if clusters.is_some() || time_ids.is_some() || hac_lags.is_some() {
                    return Err(PyValueError::new_err(
                        "clusters, time_ids, and hac_lags overrides require `vcov` to be specified",
                    ));
                }
                None
            }
        };
        let results = py
            .detach(
                || -> so_core::SoResult<Vec<(FeOlsFit, Option<HypothesisTest>)>> {
                    let y_refs: Vec<&[f64]> = ys_owned.iter().map(Vec::as_slice).collect();
                    let fits = self.inner.fit_outcomes(&y_refs, vcov_override.as_ref())?;
                    let mut pairs = Vec::with_capacity(fits.len());
                    for fit in fits {
                        let wald = match wald_ref {
                            Some((rm, qv)) => Some(fit.wald_test(rm, qv)?),
                            None => None,
                        };
                        pairs.push((fit, wald));
                    }
                    Ok(pairs)
                },
            )
            .map_err(so_err_to_py)?;
        let list = PyList::empty(py);
        for (mut fit, wald) in results {
            fit.attach_prepared(Arc::clone(&self.inner));
            let item = PyFeOlsResult {
                fit: Arc::new(fit),
                wald_test: wald,
            };
            list.append(Py::new(py, item)?)?;
        }
        Ok(list)
    }

    fn __repr__(&self) -> String {
        format!(
            "PreparedFeOls(n_obs_input={}, n_obs={}, n_features={}, absorbed_dof={})",
            self.inner.n_obs_input(),
            self.inner.n_obs(),
            self.inner.n_features(),
            self.inner.absorbed_dof()
        )
    }
}

/// Prepare a reusable multi-way HDFE Panel OLS / WLS design handle (`PreparedFeOls`)
/// that amortizes singleton pruning, regressor demeaning, QR factorization, and bread
/// computation across multiple outcomes.
#[pyfunction]
#[pyo3(signature = (
    x,
    fe_groups = None,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    drop_singletons = true,
    nested_fe_dof_adjust = true,
    hdfe_tol = 1e-10,
    hdfe_max_iter = 10000,
    alpha = 0.05,
    col_names = None,
    weight_type = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full FeOlsConfig + PanelVcovSpec econometric surface for PreparedFeOls"
)]
fn prepare_fe_ols(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    fe_groups: Option<&Bound<'_, PyAny>>,
    vcov: &str,
    clusters: Option<&Bound<'_, PyAny>>,
    time_ids: Option<&Bound<'_, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
    weights: Option<&Bound<'_, PyAny>>,
    drop_singletons: bool,
    nested_fe_dof_adjust: bool,
    hdfe_tol: f64,
    hdfe_max_iter: usize,
    alpha: f64,
    col_names: Option<Vec<String>>,
    weight_type: Option<&str>,
) -> PyResult<PyPreparedFeOls> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let fe_owned = extract_fe_groups_opt(fe_groups)?;
    let weights_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let vcov_spec = parse_panel_vcov(
        vcov,
        clusters,
        time_ids,
        hac_lags,
        hac_kernel,
        small_sample_correction,
        clip_psd,
    )?;
    let cfg = FeOlsConfig {
        vcov: vcov_spec,
        weights: typed_weights,
        missing: MissingPolicy::Raise,
        drop_singletons,
        nested_fe_dof_adjust,
        hdfe_tol,
        hdfe_max_iter,
        alpha,
        col_names,
    };
    let inner = py
        .detach(|| {
            let fe_refs: Vec<&[usize]> = fe_owned.iter().map(Vec::as_slice).collect();
            FeOlsModel::prepare(xref, &fe_refs, &cfg)
        })
        .map_err(so_err_to_py)?;
    Ok(PyPreparedFeOls {
        inner: Arc::new(inner),
    })
}

/// Fit multi-outcome High-Dimensional Fixed-Effects (HDFE) Panel OLS / WLS reusing
/// regressor demeaning and QR factorization across all columns of `ys`
/// (2D `(n, k)` array or sequence of 1D arrays).
#[pyfunction]
#[pyo3(signature = (
    ys,
    x,
    fe_groups = None,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    drop_singletons = true,
    nested_fe_dof_adjust = true,
    hdfe_tol = 1e-10,
    hdfe_max_iter = 10000,
    alpha = 0.05,
    col_names = None,
    missing = "raise",
    wald_r = None,
    wald_q = None,
    weight_type = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full FeOlsModel::fit_multi + FeOlsConfig + PanelVcovSpec surface"
)]
fn fit_fe_ols_multi<'py>(
    py: Python<'py>,
    ys: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    fe_groups: Option<&Bound<'py, PyAny>>,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    drop_singletons: bool,
    nested_fe_dof_adjust: bool,
    hdfe_tol: f64,
    hdfe_max_iter: usize,
    alpha: f64,
    col_names: Option<Vec<String>>,
    missing: &str,
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
) -> PyResult<Bound<'py, PyList>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let ys_owned = extract_multi_outcomes(ys, xref.nrows())?;
    let fe_owned = extract_fe_groups_opt(fe_groups)?;
    let weights_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let missing_policy = parse_missing_policy(missing)?;
    let wald_spec = extract_wald_restriction(wald_r, wald_q)?;
    let wald_ref = match &wald_spec {
        Some((rm, qv)) => Some((rm.as_mat_ref()?, qv.as_slice())),
        None => None,
    };
    let vcov_spec = parse_panel_vcov(
        vcov,
        clusters,
        time_ids,
        hac_lags,
        hac_kernel,
        small_sample_correction,
        clip_psd,
    )?;
    let cfg = FeOlsConfig {
        vcov: vcov_spec,
        weights: typed_weights,
        missing: MissingPolicy::Raise,
        drop_singletons,
        nested_fe_dof_adjust,
        hdfe_tol,
        hdfe_max_iter,
        alpha,
        col_names,
    };
    let results = py
        .detach(|| -> so_core::SoResult<Vec<PyFeOlsResult>> {
            let y_refs: Vec<&[f64]> = ys_owned.iter().map(Vec::as_slice).collect();
            let fe_refs: Vec<&[usize]> = fe_owned.iter().map(Vec::as_slice).collect();
            let fits = FeOlsModel::fit_multi(&y_refs, xref, &fe_refs, &cfg, missing_policy)?;
            let mut out = Vec::with_capacity(fits.len());
            for fit in fits {
                let wald = match wald_ref {
                    Some((rm, qv)) => Some(fit.wald_test(rm, qv)?),
                    None => None,
                };
                out.push(PyFeOlsResult {
                    fit: Arc::new(fit),
                    wald_test: wald,
                });
            }
            Ok(out)
        })
        .map_err(so_err_to_py)?;
    let list = PyList::empty(py);
    for item in results {
        list.append(Py::new(py, item)?)?;
    }
    Ok(list)
}

/// Fit multi-way HDFE Panel OLS / WLS directly from a Wilkinson–Rogers formula
/// (e.g. `"y ~ x1 + x2 | firm + year"`) against a Polars/PyArrow/Pandas table or dict.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    drop_singletons = true,
    nested_fe_dof_adjust = true,
    hdfe_tol = 1e-10,
    hdfe_max_iter = 10000,
    alpha = 0.05,
    wald_r = None,
    wald_q = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full formula HDFE Panel OLS + PanelVcovSpec configuration surface"
)]
fn fit_fe_ols_formula<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    hac_kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] small_sample_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_py)] drop_singletons: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] nested_fe_dof_adjust: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdfe_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hdfe_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyFeOlsResult> {
    let table = extract_table(py, data)?;
    let weights_vec = match weights {
        Some(w) => Some(
            extract_array1_f64_no_bool(w, "weights")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let policy = match missing {
        Some(m) => parse_missing_policy(m)?,
        None => MissingPolicy::Omit,
    };
    let wald_spec = extract_wald_restriction(wald_r, wald_q)?;
    let wald_ref = match &wald_spec {
        Some((rm, qv)) => Some((rm.as_mat_ref()?, qv.as_slice())),
        None => None,
    };
    let kernel = parse_hac_kernel(hac_kernel)?;
    let deferred_clusters = match clusters {
        Some(c) => Some(parse_deferred_clusters(
            c,
            &table,
            extract_cluster_ways_no_bool,
        )?),
        None => None,
    };
    let deferred_tids = match time_ids {
        Some(t) => Some(parse_deferred_time_ids(t, &table, |o| {
            extract_usize_vec_no_bool(o, "time_ids")
        })?),
        None => None,
    };
    // Validate vcov name early before detaching GIL.
    let _ = build_panel_vcov_from_resolved(
        vcov,
        deferred_clusters.as_ref().map(|_| vec![Vec::new()]),
        deferred_tids.as_ref().map(|_| Vec::new()),
        hac_lags,
        kernel,
        small_sample_correction,
        clip_psd,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let res = py
        .detach(|| -> so_core::SoResult<PyFeOlsResult> {
            policy.validate_for_estimation("FeOlsModel::fit_formula")?;
            let view = table.as_view();
            let orig_nrows = view.nrows();
            if let Some(w_raw) = typed_weights.as_slice()
                && w_raw.len() != orig_nrows
            {
                return Err(so_core::SoError::DimensionMismatch {
                    context: "FeOlsModel::fit_formula weights".to_owned(),
                    expected: orig_nrows,
                    actual: w_raw.len(),
                });
            }
            let mut aux_table_cols: Vec<&str> = Vec::new();
            if let Some(ref dc) = deferred_clusters {
                aux_table_cols.extend(dc.table_col_names().iter().map(String::as_str));
            }
            if let Some(ref dt) = deferred_tids
                && let Some(name) = dt.table_col_name()
            {
                aux_table_cols.push(name);
            }

            let (sub_tbl, aux_kept, aux_has_interior) =
                filter_table_for_aux_cols(&view, &aux_table_cols, policy)?;
            let base_view = match sub_tbl {
                Some(ref t) => t.as_view(),
                None => view.clone(),
            };
            let eff_view = exclude_unreferenced_aux_from_view(
                &base_view,
                &aux_table_cols,
                formula,
                false,
                None,
            )?;
            let weights_aux = slice_weights_preserving_nan(
                &typed_weights,
                &aux_kept,
                orig_nrows,
                "FeOlsModel::fit_formula weights",
            )?;
            let kept_clusters = match &deferred_clusters {
                Some(dc) => Some(dc.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let kept_tids = match &deferred_tids {
                Some(dt) => Some(dt.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let vcov_spec = build_panel_vcov_from_resolved(
                vcov,
                kept_clusters,
                kept_tids,
                hac_lags,
                kernel,
                small_sample_correction,
                clip_psd,
            )?;
            if aux_has_interior && matches!(vcov_spec, PanelVcovSpec::Hac { .. }) {
                return Err(so_core::SoError::InvalidInput(
                    "VcovKind::HAC is undefined when interior observations were omitted by MissingPolicy::Omit"
                        .to_owned(),
                ));
            }
            let cfg = FeOlsConfig {
                vcov: vcov_spec,
                weights: weights_aux,
                missing: policy,
                drop_singletons,
                nested_fe_dof_adjust,
                hdfe_tol,
                hdfe_max_iter,
                alpha,
                col_names: None,
            };
            let mut fit = FeOlsModel::fit_formula(formula, &eff_view, &cfg)?;
            if aux_kept.len() != orig_nrows {
                let mut full_mask = vec![false; orig_nrows];
                for (&orig_i, &is_act) in aux_kept.iter().zip(fit.active_mask.iter()) {
                    full_mask[orig_i] = is_act;
                }
                fit.n_obs_input = orig_nrows;
                fit.active_mask = full_mask;
                fit.has_interior_omission = fit.has_interior_omission || aux_has_interior;
            }
            let wald = match wald_ref {
                Some((rm, qv)) => Some(fit.wald_test(rm, qv)?),
                None => None,
            };
            Ok(PyFeOlsResult {
                fit: Arc::new(fit),
                wald_test: wald,
            })
        })
        .map_err(so_err_to_py)?;
    Ok(res)
}

// ============================================================================
// Frozen Rich Handles for Legacy Panel & Causal Econometrics Endpoints (Track 5C)
// ============================================================================

define_frozen_mapping_handle!(
    PyRandomEffectsResult,
    name = "RandomEffectsResult",
    module = "statoxide.panel",
    doc = "Frozen one-way Random Effects panel GLS result handle returned by `fit_random_effects`."
);

define_frozen_mapping_handle!(
    PyPanelLinearResult,
    name = "PanelLinearResult",
    module = "statoxide.panel",
    doc = "Frozen linear panel regression result handle returned by `fit_first_difference`, `fit_between`, and `fit_pooled_ols`."
);

define_frozen_mapping_handle!(
    PyDynamicPanelGmmResult,
    name = "DynamicPanelGmmResult",
    module = "statoxide.panel",
    doc = "Frozen Dynamic Panel GMM (Arellano-Bond / Blundell-Bond) result handle returned by `fit_dynamic_panel_gmm`."
);

define_frozen_mapping_handle!(
    PySystemRegressionResult,
    name = "SystemRegressionResult",
    module = "statoxide.panel",
    doc =
        "Frozen multi-equation system regression handle returned by `fit_sur` and `fit_three_sls`."
);

define_frozen_mapping_handle!(
    PyFamaMacBethResult,
    name = "FamaMacBethResult",
    module = "statoxide.panel",
    doc = "Frozen two-pass Fama-MacBeth asset pricing regression handle returned by `fit_fama_macbeth`."
);

define_frozen_mapping_handle!(
    PyCallawaySantAnnaResult,
    name = "CallawaySantAnnaResult",
    module = "statoxide.panel",
    doc = "Frozen Callaway-Sant'Anna staggered DiD result handle returned by `fit_callaway_santanna`."
);

define_frozen_mapping_handle!(
    PyEventStudyResult,
    name = "EventStudyResult",
    module = "statoxide.panel",
    doc = "Frozen staggered DiD / event-study result handle returned by `fit_sun_abraham`, `fit_borusyak_imputation`, and `fit_event_study`."
);

define_frozen_mapping_handle!(
    PyHonestDidResult,
    name = "HonestDidResult",
    module = "statoxide.panel",
    doc = "Frozen Rambachan-Roth HonestDiD sensitivity result handle returned by `honest_did_sensitivity`."
);

define_frozen_mapping_handle!(
    PySyntheticControlResult,
    name = "SyntheticControlResult",
    module = "statoxide.panel",
    doc = "Frozen synthetic control / SDID / ASCM result handle returned by `fit_synthetic_control`, `fit_synthetic_did`, and `fit_augmented_synth`."
);

define_frozen_mapping_handle!(
    PyRddResult,
    name = "RddResult",
    module = "statoxide.panel",
    doc =
        "Frozen Sharp / Fuzzy Regression Discontinuity Design result handle returned by `fit_rdd`."
);

define_frozen_mapping_handle!(
    PyRddDensityTestResult,
    name = "RddDensityTestResult",
    module = "statoxide.panel",
    doc =
        "Frozen Cattaneo-Jansson-Ma RDD density test result handle returned by `rdd_density_test`."
);

/// Fit one-way Random Effects Panel GLS (Swamy–Arora, Wallace–Hussain, or Nerlove).
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    entity_ids,
    method = "swamy_arora",
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    alpha = 0.05,
    col_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches RandomEffectsConfig + PanelVcovSpec econometric surface"
)]
fn fit_random_effects(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    entity_ids: &Bound<'_, PyAny>,
    method: &str,
    vcov: &str,
    clusters: Option<&Bound<'_, PyAny>>,
    time_ids: Option<&Bound<'_, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
    alpha: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<PyRandomEffectsResult> {
    let yh = Array1F64::extract(y)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let xref = xh.as_mat_ref()?;
    let eids = extract_usize_vec(entity_ids)?;
    let re_method = parse_re_method(method)?;
    let vcov_spec = parse_panel_vcov(
        vcov,
        clusters,
        time_ids,
        hac_lags,
        hac_kernel,
        small_sample_correction,
        clip_psd,
    )?;
    let cfg = RandomEffectsConfig {
        method: re_method,
        vcov: vcov_spec,
        alpha,
        col_names,
    };
    let fit = py
        .detach(|| RandomEffectsModel::fit(ys, xref, &eids, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyRandomEffectsResult::from_dict(re_fit_to_dict(py, fit)?))
}

/// Fit First-Difference Panel OLS.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    entity_ids,
    time_ids,
    vcov = "homoskedastic",
    clusters = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    require_consecutive = false,
    alpha = 0.05,
    col_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches PanelLinearConfig + PanelVcovSpec econometric surface"
)]
fn fit_first_difference(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    entity_ids: &Bound<'_, PyAny>,
    time_ids: &Bound<'_, PyAny>,
    vcov: &str,
    clusters: Option<&Bound<'_, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
    require_consecutive: bool,
    alpha: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<PyPanelLinearResult> {
    let yh = Array1F64::extract(y)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let xref = xh.as_mat_ref()?;
    let eids = extract_usize_vec(entity_ids)?;
    let tids = extract_usize_vec(time_ids)?;
    let vcov_spec = parse_panel_vcov(
        vcov,
        clusters,
        Some(time_ids),
        hac_lags,
        hac_kernel,
        small_sample_correction,
        clip_psd,
    )?;
    let cfg = PanelLinearConfig {
        vcov: vcov_spec,
        require_consecutive,
        alpha,
        col_names,
    };
    let fit = py
        .detach(|| FirstDifferenceModel::fit(ys, xref, &eids, &tids, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyPanelLinearResult::from_dict(panel_linear_fit_to_dict(
        py, fit,
    )?))
}

/// Fit Between Panel OLS on entity time-averages.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    entity_ids,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    alpha = 0.05,
    col_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches PanelLinearConfig + PanelVcovSpec econometric surface"
)]
fn fit_between(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    entity_ids: &Bound<'_, PyAny>,
    vcov: &str,
    clusters: Option<&Bound<'_, PyAny>>,
    time_ids: Option<&Bound<'_, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
    alpha: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<PyPanelLinearResult> {
    let yh = Array1F64::extract(y)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let xref = xh.as_mat_ref()?;
    let eids = extract_usize_vec(entity_ids)?;
    let vcov_spec = parse_panel_vcov(
        vcov,
        clusters,
        time_ids,
        hac_lags,
        hac_kernel,
        small_sample_correction,
        clip_psd,
    )?;
    let cfg = PanelLinearConfig {
        vcov: vcov_spec,
        require_consecutive: false,
        alpha,
        col_names,
    };
    let fit = py
        .detach(|| BetweenModel::fit(ys, xref, &eids, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyPanelLinearResult::from_dict(panel_linear_fit_to_dict(
        py, fit,
    )?))
}

/// Fit Pooled Panel OLS with full panel covariance estimators.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    alpha = 0.05,
    col_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches PanelLinearConfig + PanelVcovSpec econometric surface"
)]
fn fit_pooled_ols(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    vcov: &str,
    clusters: Option<&Bound<'_, PyAny>>,
    time_ids: Option<&Bound<'_, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
    alpha: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<PyPanelLinearResult> {
    let yh = Array1F64::extract(y)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let xref = xh.as_mat_ref()?;
    let vcov_spec = parse_panel_vcov(
        vcov,
        clusters,
        time_ids,
        hac_lags,
        hac_kernel,
        small_sample_correction,
        clip_psd,
    )?;
    let cfg = PanelLinearConfig {
        vcov: vcov_spec,
        require_consecutive: false,
        alpha,
        col_names,
    };
    let fit = py
        .detach(|| PooledOlsModel::fit(ys, xref, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyPanelLinearResult::from_dict(panel_linear_fit_to_dict(
        py, fit,
    )?))
}

/// Hausman (1978) specification test comparing Fixed Effects vs Random Effects estimates.
#[pyfunction]
fn hausman_test(
    py: Python<'_>,
    fe_beta: &Bound<'_, PyAny>,
    fe_vcov: &Bound<'_, PyAny>,
    re_beta: &Bound<'_, PyAny>,
    re_vcov: &Bound<'_, PyAny>,
) -> PyResult<PyHypothesisTestResult> {
    let fb = Array1F64::extract(fe_beta)?;
    let fv = Array2F64::extract(fe_vcov)?;
    let rb = Array1F64::extract(re_beta)?;
    let rv = Array2F64::extract(re_vcov)?;
    let fbs = fb.as_slice()?;
    let fvr = fv.as_mat_ref()?;
    let rbs = rb.as_slice()?;
    let rvr = rv.as_mat_ref()?;
    let ht = py
        .detach(|| so_panel::hausman_test(fbs, fvr, rbs, rvr))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(ht))
}

/// Pesaran (2004, 2015) Cross-Sectional Dependence (CD) test on panel residuals.
#[pyfunction]
fn pesaran_cd_test(
    py: Python<'_>,
    residuals: &Bound<'_, PyAny>,
    entity_ids: &Bound<'_, PyAny>,
    time_ids: &Bound<'_, PyAny>,
) -> PyResult<PyHypothesisTestResult> {
    let rh = Array1F64::extract(residuals)?;
    let rs = rh.as_slice()?;
    let eids = extract_usize_vec(entity_ids)?;
    let tids = extract_usize_vec(time_ids)?;
    let ht = py
        .detach(|| so_panel::pesaran_cd_test(rs, &eids, &tids))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(ht))
}

/// Fit Dynamic Panel GMM (Arellano–Bond Difference GMM or Blundell–Bond System GMM)
/// with Windmeijer (2005) two-step finite-sample covariance correction.
#[pyfunction]
#[pyo3(signature = (
    y,
    entity_ids,
    time_ids,
    x_exog = None,
    method = "difference",
    lags_y = 1,
    two_step = true,
    windmeijer = true,
    collapse = false,
    max_iv_lags = None,
    alpha = 0.05,
    exog_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DynamicPanelConfig econometric surface"
)]
fn fit_dynamic_panel_gmm(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    entity_ids: &Bound<'_, PyAny>,
    time_ids: &Bound<'_, PyAny>,
    x_exog: Option<&Bound<'_, PyAny>>,
    method: &str,
    lags_y: usize,
    two_step: bool,
    windmeijer: bool,
    collapse: bool,
    max_iv_lags: Option<usize>,
    alpha: f64,
    exog_names: Option<Vec<String>>,
) -> PyResult<PyDynamicPanelGmmResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let xh = match x_exog {
        Some(x) => Some(extract_design_2d(x)?),
        None => None,
    };
    let xref = match xh {
        Some(ref m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let eids = extract_usize_vec(entity_ids)?;
    let tids = extract_usize_vec(time_ids)?;
    let cfg = DynamicPanelConfig {
        method: parse_dynamic_panel_method(method)?,
        lags_y,
        two_step,
        windmeijer,
        collapse,
        max_iv_lags,
        alpha,
        exog_names,
    };
    let fit = py
        .detach(|| DynamicPanelGmm::fit(ys, xref, &eids, &tids, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDynamicPanelGmmResult::from_dict(
        dynamic_panel_fit_to_dict(py, fit)?,
    ))
}

// ============================================================================
// 2. Instrumental Variables (2SLS / LIML / Fuller / GMM / CUE + HDFE)
// ============================================================================

/// Fit Instrumental Variables (2SLS, LIML, Fuller, IV-GMM, or IV-CUE) with optional multi-way HDFE.
#[pyfunction]
#[pyo3(signature = (
    y,
    x_endog,
    z_excl,
    x_exog = None,
    estimator = "2sls",
    fuller_alpha = 1.0,
    gmm_steps = 2,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    fe_groups = None,
    drop_singletons = true,
    nested_fe_dof_adjust = true,
    hdfe_tol = 1e-10,
    hdfe_max_iter = 10000,
    small_sample = true,
    alpha = 0.05,
    max_iter = 200,
    tol = 1e-10,
    col_names = None,
    wald_r = None,
    wald_q = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches complete IvConfig + PanelVcovSpec + HDFE surface"
)]
fn fit_iv<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    x_endog: &Bound<'py, PyAny>,
    z_excl: &Bound<'py, PyAny>,
    x_exog: Option<&Bound<'py, PyAny>>,
    estimator: &str,
    fuller_alpha: f64,
    gmm_steps: usize,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    fe_groups: Option<&Bound<'py, PyAny>>,
    drop_singletons: bool,
    nested_fe_dof_adjust: bool,
    hdfe_tol: f64,
    hdfe_max_iter: usize,
    small_sample: bool,
    alpha: f64,
    max_iter: usize,
    tol: f64,
    col_names: Option<Vec<String>>,
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyIvResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let x_endog_h = extract_design_2d(x_endog)?;
    let z_excl_h = extract_design_2d(z_excl)?;
    let x_exog_h = match x_exog {
        Some(x) => Some(extract_design_2d(x)?),
        None => None,
    };
    let x_endog_ref = x_endog_h.as_mat_ref()?;
    let z_excl_ref = z_excl_h.as_mat_ref()?;
    let x_exog_ref = match x_exog_h {
        Some(ref m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let wald_spec = extract_wald_restriction(wald_r, wald_q)?;
    let wald_ref = match &wald_spec {
        Some((rm, qv)) => Some((rm.as_mat_ref()?, qv.as_slice())),
        None => None,
    };
    let est = parse_iv_estimator(estimator, fuller_alpha, gmm_steps)?;
    let vcov_spec = parse_panel_vcov(
        vcov,
        clusters,
        time_ids,
        hac_lags,
        hac_kernel,
        small_sample_correction,
        clip_psd,
    )?;
    let weights_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let policy = match missing {
        Some(m) => parse_missing_policy(m)?,
        None => MissingPolicy::Raise,
    };
    let fe_vec = extract_fe_groups_opt(fe_groups)?;
    let cfg = IvConfig {
        estimator: est,
        vcov: vcov_spec,
        weights: typed_weights,
        missing: policy,
        fe_groups: if fe_vec.is_empty() {
            None
        } else {
            Some(fe_vec)
        },
        drop_singletons,
        nested_fe_dof_adjust,
        hdfe_tol,
        hdfe_max_iter,
        small_sample,
        alpha,
        max_iter,
        tol,
        col_names,
    };
    let (fit, wald) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = IvModel::fit(ys, x_exog_ref, x_endog_ref, z_excl_ref, &cfg)?;
            let wald = match wald_ref {
                Some((rm, qv)) => Some(fit.wald_test(rm, qv)?),
                None => None,
            };
            Ok((fit, wald))
        })
        .map_err(so_err_to_py)?;
    Ok(PyIvResult {
        fit: Arc::new(fit),
        wald_test: wald,
    })
}

/// Fit Instrumental Variables directly from an econometric formula
/// (e.g. `"y ~ x1 | firm + year | (endog ~ z1 + z2)"`) against a table or dict.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    estimator = "2sls",
    fuller_alpha = 1.0,
    gmm_steps = 2,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    drop_singletons = true,
    nested_fe_dof_adjust = true,
    hdfe_tol = 1e-10,
    hdfe_max_iter = 10000,
    small_sample = true,
    alpha = 0.05,
    max_iter = 200,
    tol = 1e-10,
    wald_r = None,
    wald_q = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches complete formula IV + HDFE + PanelVcovSpec configuration surface"
)]
fn fit_iv_formula<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    estimator: &str,
    fuller_alpha: f64,
    gmm_steps: usize,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    drop_singletons: bool,
    nested_fe_dof_adjust: bool,
    hdfe_tol: f64,
    hdfe_max_iter: usize,
    small_sample: bool,
    alpha: f64,
    max_iter: usize,
    tol: f64,
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyIvResult> {
    let table = extract_table(py, data)?;
    let wald_spec = extract_wald_restriction(wald_r, wald_q)?;
    let wald_ref = match &wald_spec {
        Some((rm, qv)) => Some((rm.as_mat_ref()?, qv.as_slice())),
        None => None,
    };
    let est = parse_iv_estimator(estimator, fuller_alpha, gmm_steps)?;
    let kernel = parse_hac_kernel(hac_kernel)?;
    let deferred_clusters = match clusters {
        Some(c) => Some(parse_deferred_clusters(
            c,
            &table,
            extract_cluster_ways_fast,
        )?),
        None => None,
    };
    let deferred_tids = match time_ids {
        Some(t) => Some(parse_deferred_time_ids(t, &table, extract_usize_vec)?),
        None => None,
    };
    let _ = build_panel_vcov_from_resolved(
        vcov,
        deferred_clusters.as_ref().map(|_| vec![Vec::new()]),
        deferred_tids.as_ref().map(|_| Vec::new()),
        hac_lags,
        kernel,
        small_sample_correction,
        clip_psd,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let weights_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let policy = match missing {
        Some(m) => parse_missing_policy(m)?,
        None => MissingPolicy::Omit,
    };
    let (fit, wald) = py
        .detach(|| -> so_core::SoResult<_> {
            policy.validate_for_estimation("IvModel::fit_formula")?;
            let view = table.as_view();
            let orig_nrows = view.nrows();
            if let Some(w_raw) = typed_weights.as_slice()
                && w_raw.len() != orig_nrows
            {
                return Err(so_core::SoError::DimensionMismatch {
                    context: "IvModel::fit_formula weights".to_owned(),
                    expected: orig_nrows,
                    actual: w_raw.len(),
                });
            }
            let mut aux_table_cols: Vec<&str> = Vec::new();
            if let Some(ref dc) = deferred_clusters {
                aux_table_cols.extend(dc.table_col_names().iter().map(String::as_str));
            }
            if let Some(ref dt) = deferred_tids
                && let Some(name) = dt.table_col_name()
            {
                aux_table_cols.push(name);
            }

            let parsed = Formula::parse(formula)?;
            validate_lossless_i64_excluding(
                &parsed,
                "IvModel::fit_formula",
                &view,
                &aux_table_cols,
            )?;
            let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
            if let Some(w_raw) = typed_weights.as_slice() {
                aux_numeric.push(("weights", w_raw));
            }
            let dm =
                parsed.materialize_with_aux(&view, policy, &aux_numeric, &aux_table_cols)?;
            let Some(ref y_col) = dm.y else {
                return Err(so_core::SoError::FormulaError(
                    "IvModel::fit_formula requires a response LHS".to_owned(),
                ));
            };
            let Some((ref x_endog, ref endog_names)) = dm.iv_endog else {
                return Err(so_core::SoError::FormulaError(
                    "IvModel::fit_formula requires an IV block `| (endog ~ z1 + z2)`".to_owned(),
                ));
            };
            let Some((ref z_excl, _)) = dm.iv_instruments else {
                return Err(so_core::SoError::FormulaError(
                    "IvModel::fit_formula requires excluded instruments inside `| (endog ~ z1 + z2)`"
                        .to_owned(),
                ));
            };
            let y_vec = col_to_vec(y_col.as_ref());
            let mut names = dm.col_names.clone();
            names.extend(endog_names.iter().cloned());
            let has_interior = dm.has_interior_omission();
            let weights_kept = typed_weights.select_rows(&dm.kept_rows)?;
            let kept_clusters = match &deferred_clusters {
                Some(dc) => Some(dc.resolve_on_rows(&view, &dm.kept_rows, orig_nrows)?),
                None => None,
            };
            let kept_tids = match &deferred_tids {
                Some(dt) => Some(dt.resolve_on_rows(&view, &dm.kept_rows, orig_nrows)?),
                None => None,
            };
            let vcov_spec = build_panel_vcov_from_resolved(
                vcov,
                kept_clusters,
                kept_tids,
                hac_lags,
                kernel,
                small_sample_correction,
                clip_psd,
            )?;
            if has_interior && matches!(vcov_spec, PanelVcovSpec::Hac { .. }) {
                return Err(so_core::SoError::InvalidInput(
                    "VcovKind::HAC is undefined when interior observations were omitted by MissingPolicy::Omit"
                        .to_owned(),
                ));
            }
            let fe_opt = if dm.fe_groups.is_empty() {
                None
            } else {
                Some(dm.fe_groups.iter().map(|(_, v)| v.clone()).collect())
            };
            let cfg = IvConfig {
                estimator: est,
                vcov: vcov_spec,
                weights: weights_kept,
                missing: MissingPolicy::Raise,
                fe_groups: fe_opt,
                drop_singletons,
                nested_fe_dof_adjust,
                hdfe_tol,
                hdfe_max_iter,
                small_sample,
                alpha,
                max_iter,
                tol,
                col_names: Some(names),
            };
            let x_exog_opt = if dm.x.ncols() > 0 {
                Some(dm.x.as_ref())
            } else {
                None
            };
            let mut fit = IvModel::fit(
                &y_vec,
                x_exog_opt,
                x_endog.as_ref(),
                z_excl.as_ref(),
                &cfg,
            )?;
            fit.n_obs_raw = orig_nrows;
            fit.has_interior_omission = has_interior;
            fit.encoding = Some(dm.encoding);
            let wald = match wald_ref {
                Some((rm, qv)) => Some(fit.wald_test(rm, qv)?),
                None => None,
            };
            Ok((fit, wald))
        })
        .map_err(so_err_to_py)?;
    Ok(PyIvResult {
        fit: Arc::new(fit),
        wald_test: wald,
    })
}

/// GMM C-statistic (difference-in-Sargan / difference-in-Hansen J) test of orthogonality for
/// a subset of excluded instruments `suspect_indices`.
#[pyfunction]
#[pyo3(signature = (
    y,
    x_endog,
    z_excl,
    suspect_indices,
    x_exog = None,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    fe_groups = None,
    drop_singletons = true,
    nested_fe_dof_adjust = true,
    hdfe_tol = 1e-10,
    hdfe_max_iter = 10000,
    small_sample = true,
    alpha = 0.05,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full IvConfig + PanelVcovSpec + HDFE + typed weights + missing policy surface for GMM C-statistic"
)]
fn iv_c_statistic(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x_endog: &Bound<'_, PyAny>,
    z_excl: &Bound<'_, PyAny>,
    suspect_indices: &Bound<'_, PyAny>,
    x_exog: Option<&Bound<'_, PyAny>>,
    vcov: &str,
    clusters: Option<&Bound<'_, PyAny>>,
    time_ids: Option<&Bound<'_, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
    weights: Option<&Bound<'_, PyAny>>,
    fe_groups: Option<&Bound<'_, PyAny>>,
    drop_singletons: bool,
    nested_fe_dof_adjust: bool,
    hdfe_tol: f64,
    hdfe_max_iter: usize,
    small_sample: bool,
    alpha: f64,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyHypothesisTestResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let x_endog_h = extract_design_2d(x_endog)?;
    let z_excl_h = extract_design_2d(z_excl)?;
    let x_exog_h = match x_exog {
        Some(x) => Some(extract_design_2d(x)?),
        None => None,
    };
    let suspect = extract_usize_vec(suspect_indices)?;
    let x_endog_ref = x_endog_h.as_mat_ref()?;
    let z_excl_ref = z_excl_h.as_mat_ref()?;
    let x_exog_ref = match x_exog_h {
        Some(ref m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let vcov_spec = parse_panel_vcov(
        vcov,
        clusters,
        time_ids,
        hac_lags,
        hac_kernel,
        small_sample_correction,
        clip_psd,
    )?;
    let weights_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let policy = match missing {
        Some(m) => parse_missing_policy(m)?,
        None => MissingPolicy::Raise,
    };
    let fe_vec = extract_fe_groups_opt(fe_groups)?;
    let cfg = IvConfig {
        vcov: vcov_spec,
        weights: typed_weights,
        missing: policy,
        fe_groups: if fe_vec.is_empty() {
            None
        } else {
            Some(fe_vec)
        },
        drop_singletons,
        nested_fe_dof_adjust,
        hdfe_tol,
        hdfe_max_iter,
        small_sample,
        alpha,
        ..IvConfig::default()
    };
    let ht = py
        .detach(|| so_panel::c_statistic(ys, x_exog_ref, x_endog_ref, z_excl_ref, &suspect, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(ht))
}

/// GMM C-statistic endogeneity test evaluating whether `tested_endog_indices`
/// (or all endogenous regressors if `None`) can be treated as exogenous.
#[pyfunction]
#[pyo3(signature = (
    y,
    x_endog,
    z_excl,
    x_exog = None,
    tested_endog_indices = None,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    fe_groups = None,
    drop_singletons = true,
    nested_fe_dof_adjust = true,
    hdfe_tol = 1e-10,
    hdfe_max_iter = 10000,
    small_sample = true,
    alpha = 0.05,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full IvConfig + PanelVcovSpec + HDFE + typed weights + missing policy surface for endogeneity C-statistic"
)]
fn iv_endogeneity_c_statistic(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x_endog: &Bound<'_, PyAny>,
    z_excl: &Bound<'_, PyAny>,
    x_exog: Option<&Bound<'_, PyAny>>,
    tested_endog_indices: Option<&Bound<'_, PyAny>>,
    vcov: &str,
    clusters: Option<&Bound<'_, PyAny>>,
    time_ids: Option<&Bound<'_, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
    weights: Option<&Bound<'_, PyAny>>,
    fe_groups: Option<&Bound<'_, PyAny>>,
    drop_singletons: bool,
    nested_fe_dof_adjust: bool,
    hdfe_tol: f64,
    hdfe_max_iter: usize,
    small_sample: bool,
    alpha: f64,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyHypothesisTestResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let x_endog_h = extract_design_2d(x_endog)?;
    let z_excl_h = extract_design_2d(z_excl)?;
    let x_exog_h = match x_exog {
        Some(x) => Some(extract_design_2d(x)?),
        None => None,
    };
    let tested = match tested_endog_indices {
        Some(t) => Some(extract_usize_vec(t)?),
        None => None,
    };
    let x_endog_ref = x_endog_h.as_mat_ref()?;
    let z_excl_ref = z_excl_h.as_mat_ref()?;
    let x_exog_ref = match x_exog_h {
        Some(ref m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let vcov_spec = parse_panel_vcov(
        vcov,
        clusters,
        time_ids,
        hac_lags,
        hac_kernel,
        small_sample_correction,
        clip_psd,
    )?;
    let weights_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let policy = match missing {
        Some(m) => parse_missing_policy(m)?,
        None => MissingPolicy::Raise,
    };
    let fe_vec = extract_fe_groups_opt(fe_groups)?;
    let cfg = IvConfig {
        vcov: vcov_spec,
        weights: typed_weights,
        missing: policy,
        fe_groups: if fe_vec.is_empty() {
            None
        } else {
            Some(fe_vec)
        },
        drop_singletons,
        nested_fe_dof_adjust,
        hdfe_tol,
        hdfe_max_iter,
        small_sample,
        alpha,
        ..IvConfig::default()
    };
    let ht = py
        .detach(|| {
            so_panel::endogeneity_c_statistic(
                ys,
                x_exog_ref,
                x_endog_ref,
                z_excl_ref,
                tested.as_deref(),
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(ht))
}

// ============================================================================
// 3. Multi-Equation Systems (SUR / 3SLS / Fama–MacBeth)
// ============================================================================

/// Fit Seemingly Unrelated Regressions (Zellner SUR / Iterated SUR).
#[pyfunction]
#[pyo3(signature = (equations, iterated = false, debiased_sigma = false, max_iter = 100, tol = 1e-10, alpha = 0.05))]
fn fit_sur(
    py: Python<'_>,
    equations: &Bound<'_, PyAny>,
    iterated: bool,
    debiased_sigma: bool,
    max_iter: usize,
    tol: f64,
    alpha: f64,
) -> PyResult<PySystemRegressionResult> {
    let extracted = extract_system_equations(equations)?;
    let mut sys_eqs = Vec::with_capacity(extracted.len());
    for eq in &extracted {
        let mut s = SystemEquation::new(eq.name.clone(), eq.y.as_slice()?, eq.x.as_mat_ref()?);
        if let Some(ref names) = eq.col_names {
            s = s.with_col_names(names.clone());
        }
        sys_eqs.push(s);
    }
    let cfg = SurConfig {
        iterated,
        debiased_sigma,
        max_iter,
        tol,
        alpha,
    };
    let fit = py
        .detach(|| SurModel::fit(&sys_eqs, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySystemRegressionResult::from_dict(sur_fit_to_dict(
        py, fit,
    )?))
}

/// Fit Three-Stage Least Squares (Zellner–Theil 3SLS / Iterated 3SLS).
#[pyfunction]
#[pyo3(signature = (equations, instruments, iterated = false, debiased_sigma = false, max_iter = 100, tol = 1e-10, alpha = 0.05))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches SurConfig + instruments 3SLS surface"
)]
fn fit_three_sls(
    py: Python<'_>,
    equations: &Bound<'_, PyAny>,
    instruments: &Bound<'_, PyAny>,
    iterated: bool,
    debiased_sigma: bool,
    max_iter: usize,
    tol: f64,
    alpha: f64,
) -> PyResult<PySystemRegressionResult> {
    let extracted = extract_system_equations(equations)?;
    let mut sys_eqs = Vec::with_capacity(extracted.len());
    for eq in &extracted {
        let mut s = SystemEquation::new(eq.name.clone(), eq.y.as_slice()?, eq.x.as_mat_ref()?);
        if let Some(ref names) = eq.col_names {
            s = s.with_col_names(names.clone());
        }
        sys_eqs.push(s);
    }
    let zh = extract_design_2d(instruments)?;
    let zref = zh.as_mat_ref()?;
    let cfg = SurConfig {
        iterated,
        debiased_sigma,
        max_iter,
        tol,
        alpha,
    };
    let fit = py
        .detach(|| ThreeSlsModel::fit(&sys_eqs, zref, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySystemRegressionResult::from_dict(three_sls_fit_to_dict(
        py, fit,
    )?))
}

/// Fit Two-Pass Fama–MacBeth (1973) asset pricing regressions with optional Newey–West HAC,
/// Shanken (1992) EIV correction, and exact Gibbons–Ross–Shanken (1989) F-test.
#[pyfunction]
#[pyo3(signature = (
    returns,
    factors,
    time_ids = None,
    se_method = "fama_macbeth",
    hac_lags = None,
    include_intercept = true,
    alpha = 0.05,
    factor_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches FamaMacBethConfig asset pricing surface"
)]
fn fit_fama_macbeth(
    py: Python<'_>,
    returns: &Bound<'_, PyAny>,
    factors: &Bound<'_, PyAny>,
    time_ids: Option<&Bound<'_, PyAny>>,
    se_method: &str,
    hac_lags: Option<usize>,
    include_intercept: bool,
    alpha: f64,
    factor_names: Option<Vec<String>>,
) -> PyResult<PyFamaMacBethResult> {
    let rh = Array2F64::extract(returns)?;
    let fh = extract_design_2d(factors)?;
    let rref = rh.as_mat_ref()?;
    let fref = fh.as_mat_ref()?;
    let tids = match time_ids {
        Some(t) => extract_usize_vec(t)?,
        None => (0..rref.nrows()).collect(),
    };
    let cfg = FamaMacBethConfig {
        se_method: parse_fm_se_method(se_method)?,
        hac_lags,
        include_intercept,
        alpha,
        factor_names,
    };
    let fit = py
        .detach(|| FamaMacBeth::fit(rref, fref, &tids, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyFamaMacBethResult::from_dict(fama_macbeth_fit_to_dict(
        py, fit,
    )?))
}

// ============================================================================
// 4. Staggered Difference-in-Differences & HonestDiD
// ============================================================================

/// Fit Callaway & Sant'Anna (2021) group-time ATT(g, t) with analytical influence functions,
/// multiplier bootstrap uniform confidence bands, and Simple / Dynamic / Group / Calendar aggregations.
#[pyfunction]
#[pyo3(signature = (
    y,
    unit_id,
    time_id,
    first_treat,
    covariates = None,
    control_group = "never_treated",
    method = "doubly_robust",
    base_period_universal = false,
    n_boot = 999,
    seed = 42,
    alpha = 0.05,
    pscore_trim = 1e-4,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches CallawaySantAnnaConfig staggered DiD surface"
)]
fn fit_callaway_santanna(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    unit_id: &Bound<'_, PyAny>,
    time_id: &Bound<'_, PyAny>,
    first_treat: &Bound<'_, PyAny>,
    covariates: Option<&Bound<'_, PyAny>>,
    control_group: &str,
    method: &str,
    base_period_universal: bool,
    n_boot: usize,
    seed: u64,
    alpha: f64,
    pscore_trim: f64,
) -> PyResult<PyCallawaySantAnnaResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let uids = extract_usize_vec(unit_id)?;
    let tids = extract_usize_vec(time_id)?;
    let fts = extract_opt_usize_vec(first_treat)?;
    let cov_h = match covariates {
        Some(c) => Some(extract_design_2d(c)?),
        None => None,
    };
    let cov_ref = match cov_h {
        Some(ref m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let cfg = CallawaySantAnnaConfig {
        control_group: parse_control_group(control_group)?,
        method: parse_did_method(method)?,
        base_period_universal,
        n_boot,
        seed,
        alpha,
        pscore_trim,
    };
    type CsBundle = (
        CallawaySantAnnaFit,
        Option<DidAggregationResult>,
        Option<DidAggregationResult>,
        Option<DidAggregationResult>,
        Option<DidAggregationResult>,
    );
    let (fit, agg_simple, agg_dynamic, agg_group, agg_calendar): CsBundle = py
        .detach(|| -> so_core::SoResult<CsBundle> {
            let f = CallawaySantAnna::fit(ys, &uids, &tids, &fts, cov_ref, &cfg)?;
            let simple = f.aggregate(DidAggregation::Simple).ok();
            let dynamic = f.aggregate(DidAggregation::Dynamic).ok();
            let group = f.aggregate(DidAggregation::Group).ok();
            let calendar = f.aggregate(DidAggregation::Calendar).ok();
            Ok((f, simple, dynamic, group, calendar))
        })
        .map_err(so_err_to_py)?;

    let summary_md = fit.summary().to_markdown();
    let method_str = match fit.method {
        DidEstMethod::OutcomeRegression => "outcome_regression",
        DidEstMethod::IpWeighting => "ipw",
        DidEstMethod::DoublyRobust => "doubly_robust",
    };
    let cg_str = match fit.control_group {
        ControlGroup::NeverTreated => "never_treated",
        ControlGroup::NotYetTreated => "not_yet_treated",
    };
    let cells = PyList::empty(py);
    for c in fit.cells {
        cells.append(att_gt_cell_to_dict(py, c)?)?;
    }
    let aggs = PyDict::new(py);
    for (k, v) in [
        ("simple", agg_simple),
        ("dynamic", agg_dynamic),
        ("group", agg_group),
        ("calendar", agg_calendar),
    ] {
        match v {
            Some(a) => aggs.set_item(k, did_agg_result_to_dict(py, a)?)?,
            None => aggs.set_item(k, py.None())?,
        }
    }
    let out = PyDict::new(py);
    out.set_item("cells", cells)?;
    out.set_item("crit_val", fit.crit_val)?;
    out.set_item(
        "influence_functions",
        mat_to_pyarray2(py, fit.influence_functions.as_ref())?,
    )?;
    out.set_item("n_units", fit.n_units)?;
    out.set_item("time_periods", vec_usize_to_pyarray1(py, fit.time_periods)?)?;
    out.set_item("cohorts", vec_usize_to_pyarray1(py, fit.cohorts)?)?;
    out.set_item("method", method_str)?;
    out.set_item("control_group", cg_str)?;
    out.set_item("aggregations", aggs)?;
    out.set_item("summary", summary_md)?;
    Ok(PyCallawaySantAnnaResult::from_dict(out))
}

/// Fit Sun & Abraham (2021) interaction-weighted event-study estimator.
#[pyfunction]
#[pyo3(signature = (y, unit_id, time_id, first_treat, ref_period = -1, cluster_by_unit = true, alpha = 0.05))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches SunAbrahamConfig staggered DiD surface"
)]
fn fit_sun_abraham(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    unit_id: &Bound<'_, PyAny>,
    time_id: &Bound<'_, PyAny>,
    first_treat: &Bound<'_, PyAny>,
    ref_period: isize,
    cluster_by_unit: bool,
    alpha: f64,
) -> PyResult<PyEventStudyResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let uids = extract_usize_vec(unit_id)?;
    let tids = extract_usize_vec(time_id)?;
    let fts = extract_opt_usize_vec(first_treat)?;
    let cfg = SunAbrahamConfig {
        ref_period,
        cluster_by_unit,
        alpha,
    };
    let fit: SunAbrahamFit = py
        .detach(|| SunAbraham::fit(ys, &uids, &tids, &fts, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("estimates", event_time_list(py, fit.estimates)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("overall_att", fit.overall_att)?;
    out.set_item("overall_se", fit.overall_se)?;
    out.set_item("overall_p_value", fit.overall_p_value)?;
    match fit.pretrend_test {
        Some(ht) => out.set_item("pretrend_test", hypothesis_test_to_dict(py, ht)?)?,
        None => out.set_item("pretrend_test", py.None())?,
    }
    out.set_item("ref_period", fit.ref_period)?;
    out.set_item("n_obs", fit.n_obs)?;
    Ok(PyEventStudyResult::from_dict(out))
}

/// Fit Borusyak, Jaravel & Spiess (2024) two-way fixed-effects imputation DiD estimator.
#[pyfunction]
#[pyo3(signature = (y, unit_id, time_id, first_treat, hdfe_tol = 1e-10, hdfe_max_iter = 10000, alpha = 0.05))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches BorusyakConfig staggered DiD imputation surface"
)]
fn fit_borusyak_imputation(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    unit_id: &Bound<'_, PyAny>,
    time_id: &Bound<'_, PyAny>,
    first_treat: &Bound<'_, PyAny>,
    hdfe_tol: f64,
    hdfe_max_iter: usize,
    alpha: f64,
) -> PyResult<PyEventStudyResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let uids = extract_usize_vec(unit_id)?;
    let tids = extract_usize_vec(time_id)?;
    let fts = extract_opt_usize_vec(first_treat)?;
    let cfg = BorusyakConfig {
        hdfe_tol,
        hdfe_max_iter,
        alpha,
    };
    let fit: BorusyakFit = py
        .detach(|| BorusyakImputation::fit(ys, &uids, &tids, &fts, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("overall_att", fit.overall_att)?;
    out.set_item("overall_se", fit.overall_se)?;
    out.set_item("overall_z", fit.overall_z)?;
    out.set_item("overall_p_value", fit.overall_p_value)?;
    out.set_item("overall_ci", conf_int_to_dict(py, fit.overall_ci)?)?;
    out.set_item(
        "dynamic_estimates",
        event_time_list(py, fit.dynamic_estimates)?,
    )?;
    out.set_item("n_untreated", fit.n_untreated)?;
    out.set_item("n_treated_identified", fit.n_treated_identified)?;
    out.set_item("n_treated_unidentified", fit.n_treated_unidentified)?;
    Ok(PyEventStudyResult::from_dict(out))
}

/// Fit canonical TWFE Event Study with optional binning endpoints and joint pre-trend Wald test.
#[pyfunction]
#[pyo3(signature = (
    y,
    unit_id,
    time_id,
    first_treat,
    ref_period = -1,
    min_event = None,
    max_event = None,
    cluster_by_unit = true,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches EventStudyConfig TWFE event study surface"
)]
fn fit_event_study(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    unit_id: &Bound<'_, PyAny>,
    time_id: &Bound<'_, PyAny>,
    first_treat: &Bound<'_, PyAny>,
    ref_period: isize,
    min_event: Option<isize>,
    max_event: Option<isize>,
    cluster_by_unit: bool,
    alpha: f64,
) -> PyResult<PyEventStudyResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let uids = extract_usize_vec(unit_id)?;
    let tids = extract_usize_vec(time_id)?;
    let fts = extract_opt_usize_vec(first_treat)?;
    let cfg = EventStudyConfig {
        ref_period,
        min_event,
        max_event,
        cluster_by_unit,
        alpha,
    };
    let fit: EventStudyFit = py
        .detach(|| EventStudy::fit(ys, &uids, &tids, &fts, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("estimates", event_time_list(py, fit.estimates)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    match fit.pretrend_test {
        Some(ht) => out.set_item("pretrend_test", hypothesis_test_to_dict(py, ht)?)?,
        None => out.set_item("pretrend_test", py.None())?,
    }
    out.set_item("ref_period", fit.ref_period)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_pre", fit.n_pre)?;
    Ok(PyEventStudyResult::from_dict(out))
}

/// Rambachan & Roth (2023) HonestDiD parallel-trends sensitivity bounds via LP.
#[pyfunction]
#[pyo3(signature = (beta_hat, vcov, n_pre, l_vec, method = "relative_magnitudes", m_bar = 1.0, m = 0.0, alpha = 0.05))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches HonestDidSensitivity::compute surface"
)]
fn honest_did_sensitivity(
    py: Python<'_>,
    beta_hat: &Bound<'_, PyAny>,
    vcov: &Bound<'_, PyAny>,
    n_pre: usize,
    l_vec: &Bound<'_, PyAny>,
    method: &str,
    m_bar: f64,
    m: f64,
    alpha: f64,
) -> PyResult<PyHonestDidResult> {
    let bh = Array1F64::extract(beta_hat)?;
    let vh = Array2F64::extract(vcov)?;
    let lh = Array1F64::extract(l_vec)?;
    let bs = bh.as_slice()?;
    let vref = vh.as_mat_ref()?;
    let ls = lh.as_slice()?;
    let hd_method = match method.to_ascii_lowercase().as_str() {
        "relative_magnitudes" | "relative-magnitudes" | "rm" => {
            HonestDidMethod::RelativeMagnitudes { m_bar }
        }
        "smoothness" | "sd" | "second_differences" => HonestDidMethod::Smoothness { m },
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid HonestDiD method `{other}` (expected 'relative_magnitudes' or 'smoothness')"
            )));
        }
    };
    let res: HonestDidResult = py
        .detach(|| HonestDidSensitivity::compute(bs, vref, n_pre, ls, hd_method, alpha))
        .map_err(so_err_to_py)?;
    let method_str = match res.method {
        HonestDidMethod::RelativeMagnitudes { .. } => "relative_magnitudes",
        HonestDidMethod::Smoothness { .. } => "smoothness",
    };
    let out = PyDict::new(py);
    out.set_item("point_estimate", res.point_estimate)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("identified_set_lower", res.identified_set_lower)?;
    out.set_item("identified_set_upper", res.identified_set_upper)?;
    out.set_item("robust_ci", conf_int_to_dict(py, res.robust_ci)?)?;
    out.set_item("breakdown_m", res.breakdown_m)?;
    out.set_item("method", method_str)?;
    Ok(PyHonestDidResult::from_dict(out))
}

// ============================================================================
// 5. Synthetic Control, Synthetic DiD & Ridge-Augmented Synthetic Control
// ============================================================================

/// Fit Abadie–Diamond–Hainmueller Synthetic Control (with optional covariates and placebo inference).
#[pyfunction]
#[pyo3(signature = (
    y_panel,
    treated_unit,
    treat_time,
    covariates = None,
    feature_weights = None,
    ridge = 1e-10,
    run_placebo = true,
    ipm_tol = 1e-10,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches SyntheticControl::fit_with_covariates + SynthConfig surface"
)]
fn fit_synthetic_control(
    py: Python<'_>,
    y_panel: &Bound<'_, PyAny>,
    treated_unit: usize,
    treat_time: usize,
    covariates: Option<&Bound<'_, PyAny>>,
    feature_weights: Option<&Bound<'_, PyAny>>,
    ridge: f64,
    run_placebo: bool,
    ipm_tol: f64,
) -> PyResult<PySyntheticControlResult> {
    let yh = Array2F64::extract(y_panel)?;
    let yref = yh.as_mat_ref()?;
    let cov_h = match covariates {
        Some(c) => Some(extract_design_2d(c)?),
        None => None,
    };
    let cov_ref = match cov_h {
        Some(ref m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let fw_h = match feature_weights {
        Some(fw) => Some(Array1F64::extract(fw)?),
        None => None,
    };
    let fw_slice = match fw_h {
        Some(ref v) => Some(v.as_slice()?),
        None => None,
    };
    let cfg = SynthConfig {
        ridge,
        run_placebo,
        ipm_tol,
    };
    let fit = py
        .detach(|| {
            SyntheticControl::fit_with_covariates(
                yref,
                cov_ref,
                fw_slice,
                treated_unit,
                treat_time,
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PySyntheticControlResult::from_dict(synth_fit_to_dict(
        py, fit,
    )?))
}

/// Fit Arkhangelsky et al. (2021) Synthetic Difference-in-Differences (SDID).
#[pyfunction]
#[pyo3(signature = (
    y_panel,
    treated_units,
    treat_time,
    se_method = "placebo",
    n_reps = 200,
    seed = 42,
    alpha = 0.05,
    zeta_unit = None,
    zeta_time = None,
    ipm_tol = 1e-10,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches SdidConfig Synthetic DiD surface"
)]
fn fit_synthetic_did(
    py: Python<'_>,
    y_panel: &Bound<'_, PyAny>,
    treated_units: &Bound<'_, PyAny>,
    treat_time: usize,
    se_method: &str,
    n_reps: usize,
    seed: u64,
    alpha: f64,
    zeta_unit: Option<f64>,
    zeta_time: Option<f64>,
    ipm_tol: f64,
) -> PyResult<PySyntheticControlResult> {
    let yh = Array2F64::extract(y_panel)?;
    let yref = yh.as_mat_ref()?;
    let treated = extract_usize_vec(treated_units)?;
    let cfg = SdidConfig {
        se_method: parse_sdid_se_method(se_method)?,
        n_reps,
        seed,
        alpha,
        zeta_unit,
        zeta_time,
        ipm_tol,
    };
    let fit = py
        .detach(|| SyntheticDid::fit(yref, &treated, treat_time, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySyntheticControlResult::from_dict(sdid_fit_to_dict(
        py, fit,
    )?))
}

/// Fit Ben-Michael, Feller & Rothstein (2021) Ridge-Augmented Synthetic Control (ASCM).
#[pyfunction]
#[pyo3(signature = (y_panel, treated_unit, treat_time, lam = None, scm_ridge = 1e-10, ipm_tol = 1e-10))]
fn fit_augmented_synth(
    py: Python<'_>,
    y_panel: &Bound<'_, PyAny>,
    treated_unit: usize,
    treat_time: usize,
    lam: Option<f64>,
    scm_ridge: f64,
    ipm_tol: f64,
) -> PyResult<PySyntheticControlResult> {
    let yh = Array2F64::extract(y_panel)?;
    let yref = yh.as_mat_ref()?;
    let cfg = AugSynthConfig {
        lambda: lam,
        scm_ridge,
        ipm_tol,
    };
    let fit = py
        .detach(|| AugmentedSynth::fit(yref, treated_unit, treat_time, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySyntheticControlResult::from_dict(aug_synth_fit_to_dict(
        py, fit,
    )?))
}

// ============================================================================
// 6. Regression Discontinuity Design (Sharp / Fuzzy RDD & CJM Density Test)
// ============================================================================

/// Fit Sharp or Fuzzy Regression Discontinuity Design with MSE-optimal CCT/IK bandwidth
/// and Calonico–Cattaneo–Titiunik (2014) robust bias-corrected inference.
#[pyfunction]
#[pyo3(signature = (
    y,
    running_var,
    treatment = None,
    cutoff = 0.0,
    kernel = "triangular",
    poly_order = 1,
    bias_poly_order = None,
    bandwidth = None,
    bias_bandwidth = None,
    nn_matches = 3,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches RddConfig + Sharp/Fuzzy RDD surface"
)]
fn fit_rdd(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    running_var: &Bound<'_, PyAny>,
    treatment: Option<&Bound<'_, PyAny>>,
    cutoff: f64,
    kernel: &str,
    poly_order: usize,
    bias_poly_order: Option<usize>,
    bandwidth: Option<f64>,
    bias_bandwidth: Option<f64>,
    nn_matches: usize,
    alpha: f64,
) -> PyResult<PyRddResult> {
    let yh = Array1F64::extract(y)?;
    let rh = Array1F64::extract(running_var)?;
    let ys = yh.as_slice()?;
    let rs = rh.as_slice()?;
    let th = match treatment {
        Some(t) => Some(Array1F64::extract(t)?),
        None => None,
    };
    let ts = match th {
        Some(ref v) => Some(v.as_slice()?),
        None => None,
    };
    let cfg = RddConfig {
        kernel: parse_rdd_kernel(kernel)?,
        poly_order,
        bias_poly_order,
        bandwidth,
        bias_bandwidth,
        nn_matches,
        alpha,
    };
    let fit = py
        .detach(|| RddModel::fit(ys, rs, ts, cutoff, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyRddResult::from_dict(rdd_fit_to_dict(py, fit)?))
}

/// Cattaneo–Jansson–Ma (2020) local-polynomial CDF manipulation / density discontinuity test.
#[pyfunction]
#[pyo3(signature = (running_var, cutoff = 0.0))]
fn rdd_density_test(
    py: Python<'_>,
    running_var: &Bound<'_, PyAny>,
    cutoff: f64,
) -> PyResult<PyRddDensityTestResult> {
    let rh = Array1F64::extract(running_var)?;
    let rs = rh.as_slice()?;
    let res: RddDensityTestResult = py
        .detach(|| so_panel::rdd_density_test(rs, cutoff))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("density_left", res.density_left)?;
    out.set_item("density_right", res.density_right)?;
    out.set_item("diff", res.diff)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("t_statistic", res.t_statistic)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("bandwidth_left", res.bandwidth_left)?;
    out.set_item("bandwidth_right", res.bandwidth_right)?;
    out.set_item("n_left", res.n_left)?;
    out.set_item("n_right", res.n_right)?;
    out.set_item("n_eff_left", res.n_eff_left)?;
    out.set_item("n_eff_right", res.n_eff_right)?;
    out.set_item("test", hypothesis_test_to_dict(py, res.test)?)?;
    Ok(PyRddDensityTestResult::from_dict(out))
}

// ============================================================================
// 7. Wave A3: HDFE GLM / PPML / NegBin, FixestMulti & Randomization Inference
// ============================================================================

fn fe_glm_fit_to_dict<'py>(
    py: Python<'py>,
    fit: &FeGlmFit,
    wald: Option<&HypothesisTest>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("family", format!("{:?}", fit.family))?;
    out.set_item("link", format!("{:?}", fit.link))?;
    out.set_item("coefficients", PyArray1::from_slice(py, &fit.coefficients))?;
    out.set_item("aliased", PyArray1::from_slice(py, &fit.aliased))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("vcov_kind", fit.vcov_kind.to_string())?;
    out.set_item("std_errors", PyArray1::from_slice(py, &fit.std_errors))?;
    out.set_item("statistics", PyArray1::from_slice(py, &fit.statistics))?;
    out.set_item("p_values", PyArray1::from_slice(py, &fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("mu", PyArray1::from_slice(py, &fit.mu))?;
    out.set_item("eta", PyArray1::from_slice(py, &fit.eta))?;
    out.set_item("fe_fitted", PyArray1::from_slice(py, &fit.fe_fitted))?;
    out.set_item("deviance", fit.deviance)?;
    out.set_item("null_deviance", fit.null_deviance)?;
    out.set_item("fe_null_deviance", fit.fe_null_deviance)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("ll_null", fit.ll_null)?;
    out.set_item("ll_fe_null", fit.ll_fe_null)?;
    out.set_item("mcfadden_r2", fit.mcfadden_r2)?;
    out.set_item("within_pseudo_r2", fit.within_pseudo_r2)?;
    out.set_item("squared_cor", fit.squared_cor)?;
    out.set_item("pearson_chi2", fit.pearson_chi2)?;
    out.set_item("scale", fit.scale)?;
    out.set_item("is_fixed_dispersion", fit.is_fixed_dispersion)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item(
        "deviance_residuals",
        PyArray1::from_slice(py, &fit.deviance_residuals),
    )?;
    out.set_item(
        "pearson_residuals",
        PyArray1::from_slice(py, &fit.pearson_residuals),
    )?;
    out.set_item(
        "working_residuals",
        PyArray1::from_slice(py, &fit.working_residuals),
    )?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("n_obs_input", fit.n_obs_input)?;
    out.set_item("n_obs_retained", fit.n_obs_retained)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_eff", fit.n_eff)?;
    out.set_item("n_separated_dropped", fit.n_separated_dropped)?;
    out.set_item(
        "separated_rows",
        vec_usize_to_pyarray1(py, fit.separated_rows.clone())?,
    )?;
    out.set_item("n_singletons_dropped", fit.n_singletons_dropped)?;
    out.set_item("active_mask", PyArray1::from_slice(py, &fit.active_mask))?;
    out.set_item("rank", fit.rank)?;
    out.set_item("absorbed_dof", fit.absorbed_dof)?;
    out.set_item(
        "fe_group_counts",
        vec_usize_to_pyarray1(py, fit.fe_group_counts.clone())?,
    )?;
    out.set_item("connected_components", fit.connected_components)?;
    out.set_item("df_resid", fit.df_resid)?;
    match fit.df_t {
        Some(df) => out.set_item("df_t", df)?,
        None => out.set_item("df_t", py.None())?,
    }
    out.set_item("weight_kind", weight_kind_label(fit.weight_kind))?;
    out.set_item("col_names", fit.col_names.clone())?;
    match wald {
        Some(ht) => out.set_item("wald_test", hypothesis_test_to_dict(py, ht.clone())?)?,
        None => out.set_item("wald_test", py.None())?,
    }
    out.set_item("summary", fit.summary().to_markdown())?;
    Ok(out)
}

fn fe_negbin_fit_to_dict<'py>(
    py: Python<'py>,
    fit: &FeNegBinFit,
    wald: Option<&HypothesisTest>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = fe_glm_fit_to_dict(py, &fit.glm, wald)?;
    out.set_item("alpha", fit.alpha)?;
    out.set_item("theta", fit.theta)?;
    match fit.theta_std_error {
        Some(se) => out.set_item("theta_std_error", se)?,
        None => out.set_item("theta_std_error", py.None())?,
    }
    out.set_item("poisson_boundary", fit.poisson_boundary)?;
    out.set_item("outer_iterations", fit.outer_iterations)?;
    out.set_item("summary", fit.summary().to_markdown())?;
    Ok(out)
}

/// Frozen multi-way HDFE Panel GLM / PPML result handle.
#[pyclass(frozen, name = "FeGlmResult", module = "statoxide.panel")]
pub(crate) struct PyFeGlmResult {
    pub(crate) fit: Arc<FeGlmFit>,
    wald_test: Option<HypothesisTest>,
}

impl PyRichFit for PyFeGlmResult {
    fn summary_table(&self) -> so_core::SummaryTable {
        self.fit.summary()
    }

    fn fit_diagnostics(&self) -> so_core::FitDiagnostics {
        self.fit.diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.fit.col_names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.fit.coefficients
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.fit.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.fit.statistics
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.fit.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        self.fit.df_t
    }

    fn extra_glance_fields<'py>(&self, _py: Python<'py>, out: &Bound<'py, PyDict>) -> PyResult<()> {
        out.set_item("deviance", self.fit.deviance)?;
        out.set_item("null_deviance", self.fit.null_deviance)?;
        out.set_item("fe_null_deviance", self.fit.fe_null_deviance)?;
        out.set_item("mcfadden_r2", self.fit.mcfadden_r2)?;
        out.set_item("within_pseudo_r2", self.fit.within_pseudo_r2)?;
        out.set_item("squared_cor", self.fit.squared_cor)?;
        out.set_item("scale", self.fit.scale)?;
        out.set_item("absorbed_dof", self.fit.absorbed_dof)?;
        out.set_item("n_separated_dropped", self.fit.n_separated_dropped)?;
        out.set_item("n_singletons_dropped", self.fit.n_singletons_dropped)?;
        out.set_item("vcov_kind", self.fit.vcov_kind.to_string())?;
        Ok(())
    }
}

impl PyFeGlmResult {
    pub(crate) fn to_model_column(
        &self,
        py: Python<'_>,
        vcov_override: Option<&ParsedVcovOverride<'_>>,
    ) -> PyResult<ModelColumn> {
        let Some(ov) = vcov_override else {
            return Ok(ModelColumn::from_fit(self.fit.as_ref()));
        };
        if ov.n_boot.is_some() || ov.seed.is_some() {
            return Err(PyValueError::new_err(
                "FeGlmResult refit-free vcov override in etable() does not support `n_boot` or `seed`",
            ));
        }
        let spec = parse_panel_vcov_no_bool(
            &ov.vcov_kind,
            ov.clusters.as_ref(),
            ov.time_ids.as_ref(),
            ov.max_lags,
            &ov.kernel,
            ov.small_sample_correction.unwrap_or(true),
            ov.clip_psd,
        )?;
        let updated = py
            .detach(|| self.fit.with_vcov(&spec))
            .map_err(so_err_to_py)?;
        Ok(ModelColumn::from_fit(&updated))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shared refit-free covariance helper for FeGlmResult.vcov and FeGlmResult.confint"
    )]
    fn compute_vcov_and_df(
        &self,
        py: Python<'_>,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'_, PyAny>>,
        max_lags: Option<usize>,
        kernel: &str,
        small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'_, PyAny>>,
        clip_psd: bool,
    ) -> PyResult<(Mat<f64>, Option<f64>)> {
        let Some(kind_str) = vcov_kind else {
            if clusters.is_some()
                || max_lags.is_some()
                || time_ids.is_some()
                || small_sample_correction.is_some()
            {
                return Err(PyValueError::new_err(
                    "clusters, max_lags, time_ids, and small_sample_correction require `vcov_kind` to be specified",
                ));
            }
            return Ok((self.fit.vcov.clone(), self.fit.df_t));
        };
        let spec = parse_panel_vcov_no_bool(
            kind_str,
            clusters,
            time_ids,
            max_lags,
            kernel,
            small_sample_correction.unwrap_or(true),
            clip_psd,
        )?;
        py.detach(|| self.fit.recompute_vcov(&spec))
            .map_err(so_err_to_py)
    }
}

#[pymethods]
impl PyFeGlmResult {
    #[getter]
    fn family(&self) -> String {
        format!("{:?}", self.fit.family)
    }
    #[getter]
    fn link(&self) -> String {
        format!("{:?}", self.fit.link)
    }
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.coefficients)
    }
    #[getter]
    fn aliased<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        PyArray1::from_slice(py, &self.fit.aliased)
    }
    #[getter]
    fn vcov_kind(&self) -> String {
        self.fit.vcov_kind.to_string()
    }
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.std_errors)
    }
    #[getter]
    fn statistics<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.statistics)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.p_values)
    }
    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.fit.conf_int)
    }
    #[getter]
    fn mu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.mu)
    }
    #[getter]
    fn eta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.eta)
    }
    #[getter]
    fn fe_fitted<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.fe_fitted)
    }
    #[getter]
    fn deviance(&self) -> f64 {
        self.fit.deviance
    }
    #[getter]
    fn null_deviance(&self) -> f64 {
        self.fit.null_deviance
    }
    #[getter]
    fn fe_null_deviance(&self) -> f64 {
        self.fit.fe_null_deviance
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.fit.log_likelihood
    }
    #[getter]
    fn ll_null(&self) -> f64 {
        self.fit.ll_null
    }
    #[getter]
    fn ll_fe_null(&self) -> f64 {
        self.fit.ll_fe_null
    }
    #[getter]
    fn mcfadden_r2(&self) -> f64 {
        self.fit.mcfadden_r2
    }
    #[getter]
    fn within_pseudo_r2(&self) -> f64 {
        self.fit.within_pseudo_r2
    }
    #[getter]
    fn squared_cor(&self) -> f64 {
        self.fit.squared_cor
    }
    #[getter]
    fn pearson_chi2(&self) -> f64 {
        self.fit.pearson_chi2
    }
    #[getter]
    fn scale(&self) -> f64 {
        self.fit.scale
    }
    #[getter]
    fn is_fixed_dispersion(&self) -> bool {
        self.fit.is_fixed_dispersion
    }
    #[getter]
    fn aic(&self) -> f64 {
        self.fit.aic
    }
    #[getter]
    fn bic(&self) -> f64 {
        self.fit.bic
    }
    #[getter]
    fn deviance_residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.deviance_residuals)
    }
    #[getter]
    fn pearson_residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.pearson_residuals)
    }
    #[getter]
    fn working_residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.working_residuals)
    }
    #[getter]
    fn converged(&self) -> bool {
        self.fit.converged
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.fit.iterations
    }
    #[getter]
    fn n_obs_input(&self) -> usize {
        self.fit.n_obs_input
    }
    #[getter]
    fn n_obs_retained(&self) -> usize {
        self.fit.n_obs_retained
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
    }
    #[getter]
    fn n_eff(&self) -> f64 {
        self.fit.n_eff
    }
    #[getter]
    fn n_separated_dropped(&self) -> usize {
        self.fit.n_separated_dropped
    }
    #[getter]
    fn separated_rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.fit.separated_rows.clone())
    }
    #[getter]
    fn n_singletons_dropped(&self) -> usize {
        self.fit.n_singletons_dropped
    }
    #[getter]
    fn active_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        PyArray1::from_slice(py, &self.fit.active_mask)
    }
    #[getter]
    fn rank(&self) -> usize {
        self.fit.rank
    }
    #[getter]
    fn absorbed_dof(&self) -> usize {
        self.fit.absorbed_dof
    }
    #[getter]
    fn fe_group_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.fit.fe_group_counts.clone())
    }
    #[getter]
    fn connected_components(&self) -> usize {
        self.fit.connected_components
    }
    #[getter]
    fn df_resid(&self) -> f64 {
        self.fit.df_resid
    }
    #[getter]
    fn df_t(&self) -> Option<f64> {
        self.fit.df_t
    }
    #[getter]
    fn weight_kind(&self) -> &'static str {
        weight_kind_label(self.fit.weight_kind)
    }
    #[getter]
    fn col_names(&self) -> Vec<String> {
        self.fit.col_names.clone()
    }
    #[getter]
    fn wald_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.wald_test {
            Some(ht) => Ok(hypothesis_test_to_dict(py, ht.clone())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }

    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    #[pyo3(signature = (vcov_kind = None, clusters = None, max_lags = None, kernel = "bartlett", small_sample_correction = None, time_ids = None, clip_psd = true))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches refit-free panel covariance override surface"
    )]
    fn vcov<'py>(
        &self,
        py: Python<'py>,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'py, PyAny>>,
        max_lags: Option<&Bound<'py, PyAny>>,
        kernel: &str,
        #[pyo3(from_py_with = extract_opt_strict_bool_py)] small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'py, PyAny>>,
        #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let max_lags_val = extract_opt_usize_no_bool(max_lags, "max_lags")?;
        let (mat, _) = self.compute_vcov_and_df(
            py,
            vcov_kind,
            clusters,
            max_lags_val,
            kernel,
            small_sample_correction,
            time_ids,
            clip_psd,
        )?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    #[pyo3(signature = (level = 0.95, vcov_kind = None, clusters = None, max_lags = None, kernel = "bartlett", small_sample_correction = None, time_ids = None, clip_psd = true))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches refit-free panel confidence interval override surface"
    )]
    fn confint<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] level: f64,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'py, PyAny>>,
        max_lags: Option<&Bound<'py, PyAny>>,
        kernel: &str,
        #[pyo3(from_py_with = extract_opt_strict_bool_py)] small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'py, PyAny>>,
        #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let max_lags_val = extract_opt_usize_no_bool(max_lags, "max_lags")?;
        let se_owned: Vec<f64>;
        let (se_slice, df_t): (&[f64], Option<f64>) = if vcov_kind.is_some()
            || clusters.is_some()
            || max_lags_val.is_some()
            || time_ids.is_some()
            || small_sample_correction.is_some()
        {
            let (vmat, df) = self.compute_vcov_and_df(
                py,
                vcov_kind,
                clusters,
                max_lags_val,
                kernel,
                small_sample_correction,
                time_ids,
                clip_psd,
            )?;
            se_owned = (0..vmat.nrows())
                .map(|j| {
                    if self.fit.aliased[j] {
                        0.0
                    } else {
                        vmat[(j, j)].max(0.0).sqrt()
                    }
                })
                .collect();
            (&se_owned, df)
        } else {
            (&self.fit.std_errors, self.fit.df_t)
        };
        let ci = compute_confint_matrix(&self.fit.coefficients, se_slice, df_t, level)
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, ci.as_ref())
    }

    #[pyo3(signature = (conf_int = false, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_strict_bool_py)] conf_int: bool,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.build_tidy(py, conf_int, level)
    }

    fn glance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.build_glance(py)
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.build_to_polars(py)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.build_to_pandas(py)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        fe_glm_fit_to_dict(py, &self.fit, self.wald_test.as_ref())
    }

    fn __str__(&self) -> String {
        self.fit.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "FeGlmResult(family={:?}, link={:?}, n_obs={}, n_params={}, absorbed_dof={}, deviance={:.4})",
            self.fit.family,
            self.fit.link,
            self.fit.n_obs,
            self.fit.coefficients.len(),
            self.fit.absorbed_dof,
            self.fit.deviance,
        )
    }
}

/// Frozen multi-way HDFE Panel Negative Binomial (NB2) result handle.
#[pyclass(frozen, name = "FeNegBinResult", module = "statoxide.panel")]
pub(crate) struct PyFeNegBinResult {
    pub(crate) fit: Arc<FeNegBinFit>,
    wald_test: Option<HypothesisTest>,
}

impl PyRichFit for PyFeNegBinResult {
    fn summary_table(&self) -> so_core::SummaryTable {
        self.fit.summary()
    }

    fn fit_diagnostics(&self) -> so_core::FitDiagnostics {
        self.fit.diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.fit.glm.col_names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.fit.glm.coefficients
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.fit.glm.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.fit.glm.statistics
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.fit.glm.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        self.fit.glm.df_t
    }

    fn extra_glance_fields<'py>(&self, py: Python<'py>, out: &Bound<'py, PyDict>) -> PyResult<()> {
        out.set_item("alpha", self.fit.alpha)?;
        out.set_item("theta", self.fit.theta)?;
        match self.fit.theta_std_error {
            Some(se) => out.set_item("theta_std_error", se)?,
            None => out.set_item("theta_std_error", py.None())?,
        }
        out.set_item("poisson_boundary", self.fit.poisson_boundary)?;
        out.set_item("outer_iterations", self.fit.outer_iterations)?;
        out.set_item("deviance", self.fit.glm.deviance)?;
        out.set_item("within_pseudo_r2", self.fit.glm.within_pseudo_r2)?;
        out.set_item("absorbed_dof", self.fit.glm.absorbed_dof)?;
        out.set_item("vcov_kind", self.fit.glm.vcov_kind.to_string())?;
        Ok(())
    }
}

impl PyFeNegBinResult {
    pub(crate) fn to_model_column(
        &self,
        py: Python<'_>,
        vcov_override: Option<&ParsedVcovOverride<'_>>,
    ) -> PyResult<ModelColumn> {
        let Some(ov) = vcov_override else {
            return Ok(ModelColumn::from_fit(self.fit.as_ref()));
        };
        if ov.n_boot.is_some() || ov.seed.is_some() {
            return Err(PyValueError::new_err(
                "FeNegBinResult refit-free vcov override in etable() does not support `n_boot` or `seed`",
            ));
        }
        let spec = parse_panel_vcov_no_bool(
            &ov.vcov_kind,
            ov.clusters.as_ref(),
            ov.time_ids.as_ref(),
            ov.max_lags,
            &ov.kernel,
            ov.small_sample_correction.unwrap_or(true),
            ov.clip_psd,
        )?;
        let updated = py
            .detach(|| self.fit.with_vcov(&spec))
            .map_err(so_err_to_py)?;
        Ok(ModelColumn::from_fit(&updated))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shared refit-free covariance helper for FeNegBinResult.vcov and FeNegBinResult.confint"
    )]
    fn compute_vcov_and_df(
        &self,
        py: Python<'_>,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'_, PyAny>>,
        max_lags: Option<usize>,
        kernel: &str,
        small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'_, PyAny>>,
        clip_psd: bool,
    ) -> PyResult<(Mat<f64>, Option<f64>)> {
        let Some(kind_str) = vcov_kind else {
            if clusters.is_some()
                || max_lags.is_some()
                || time_ids.is_some()
                || small_sample_correction.is_some()
            {
                return Err(PyValueError::new_err(
                    "clusters, max_lags, time_ids, and small_sample_correction require `vcov_kind` to be specified",
                ));
            }
            return Ok((self.fit.glm.vcov.clone(), self.fit.glm.df_t));
        };
        let spec = parse_panel_vcov_no_bool(
            kind_str,
            clusters,
            time_ids,
            max_lags,
            kernel,
            small_sample_correction.unwrap_or(true),
            clip_psd,
        )?;
        py.detach(|| self.fit.recompute_vcov(&spec))
            .map_err(so_err_to_py)
    }
}

#[pymethods]
impl PyFeNegBinResult {
    #[getter]
    fn alpha(&self) -> f64 {
        self.fit.alpha
    }
    #[getter]
    fn theta(&self) -> f64 {
        self.fit.theta
    }
    #[getter]
    fn theta_std_error(&self) -> Option<f64> {
        self.fit.theta_std_error
    }
    #[getter]
    fn poisson_boundary(&self) -> bool {
        self.fit.poisson_boundary
    }
    #[getter]
    fn outer_iterations(&self) -> usize {
        self.fit.outer_iterations
    }
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.glm.coefficients)
    }
    #[getter]
    fn aliased<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        PyArray1::from_slice(py, &self.fit.glm.aliased)
    }
    #[getter]
    fn vcov_kind(&self) -> String {
        self.fit.glm.vcov_kind.to_string()
    }
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.glm.std_errors)
    }
    #[getter]
    fn statistics<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.glm.statistics)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.glm.p_values)
    }
    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.fit.glm.conf_int)
    }
    #[getter]
    fn mu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.glm.mu)
    }
    #[getter]
    fn eta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.glm.eta)
    }
    #[getter]
    fn fe_fitted<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.glm.fe_fitted)
    }
    #[getter]
    fn deviance(&self) -> f64 {
        self.fit.glm.deviance
    }
    #[getter]
    fn null_deviance(&self) -> f64 {
        self.fit.glm.null_deviance
    }
    #[getter]
    fn fe_null_deviance(&self) -> f64 {
        self.fit.glm.fe_null_deviance
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.fit.glm.log_likelihood
    }
    #[getter]
    fn ll_null(&self) -> f64 {
        self.fit.glm.ll_null
    }
    #[getter]
    fn ll_fe_null(&self) -> f64 {
        self.fit.glm.ll_fe_null
    }
    #[getter]
    fn mcfadden_r2(&self) -> f64 {
        self.fit.glm.mcfadden_r2
    }
    #[getter]
    fn within_pseudo_r2(&self) -> f64 {
        self.fit.glm.within_pseudo_r2
    }
    #[getter]
    fn squared_cor(&self) -> f64 {
        self.fit.glm.squared_cor
    }
    #[getter]
    fn pearson_chi2(&self) -> f64 {
        self.fit.glm.pearson_chi2
    }
    #[getter]
    fn scale(&self) -> f64 {
        self.fit.glm.scale
    }
    #[getter]
    fn aic(&self) -> f64 {
        self.fit.glm.aic
    }
    #[getter]
    fn bic(&self) -> f64 {
        self.fit.glm.bic
    }
    #[getter]
    fn converged(&self) -> bool {
        self.fit.glm.converged
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.fit.glm.iterations
    }
    #[getter]
    fn n_obs_input(&self) -> usize {
        self.fit.glm.n_obs_input
    }
    #[getter]
    fn n_obs_retained(&self) -> usize {
        self.fit.glm.n_obs_retained
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.glm.n_obs
    }
    #[getter]
    fn n_eff(&self) -> f64 {
        self.fit.glm.n_eff
    }
    #[getter]
    fn n_separated_dropped(&self) -> usize {
        self.fit.glm.n_separated_dropped
    }
    #[getter]
    fn separated_rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.fit.glm.separated_rows.clone())
    }
    #[getter]
    fn n_singletons_dropped(&self) -> usize {
        self.fit.glm.n_singletons_dropped
    }
    #[getter]
    fn active_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        PyArray1::from_slice(py, &self.fit.glm.active_mask)
    }
    #[getter]
    fn rank(&self) -> usize {
        self.fit.glm.rank
    }
    #[getter]
    fn absorbed_dof(&self) -> usize {
        self.fit.glm.absorbed_dof
    }
    #[getter]
    fn fe_group_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.fit.glm.fe_group_counts.clone())
    }
    #[getter]
    fn connected_components(&self) -> usize {
        self.fit.glm.connected_components
    }
    #[getter]
    fn df_resid(&self) -> f64 {
        self.fit.glm.df_resid
    }
    #[getter]
    fn df_t(&self) -> Option<f64> {
        self.fit.glm.df_t
    }
    #[getter]
    fn weight_kind(&self) -> &'static str {
        weight_kind_label(self.fit.glm.weight_kind)
    }
    #[getter]
    fn col_names(&self) -> Vec<String> {
        self.fit.glm.col_names.clone()
    }
    #[getter]
    fn wald_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.wald_test {
            Some(ht) => Ok(hypothesis_test_to_dict(py, ht.clone())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }

    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    #[pyo3(signature = (vcov_kind = None, clusters = None, max_lags = None, kernel = "bartlett", small_sample_correction = None, time_ids = None, clip_psd = true))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches refit-free panel covariance override surface"
    )]
    fn vcov<'py>(
        &self,
        py: Python<'py>,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'py, PyAny>>,
        max_lags: Option<&Bound<'py, PyAny>>,
        kernel: &str,
        #[pyo3(from_py_with = extract_opt_strict_bool_py)] small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'py, PyAny>>,
        #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let max_lags_val = extract_opt_usize_no_bool(max_lags, "max_lags")?;
        let (mat, _) = self.compute_vcov_and_df(
            py,
            vcov_kind,
            clusters,
            max_lags_val,
            kernel,
            small_sample_correction,
            time_ids,
            clip_psd,
        )?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    #[pyo3(signature = (level = 0.95, vcov_kind = None, clusters = None, max_lags = None, kernel = "bartlett", small_sample_correction = None, time_ids = None, clip_psd = true))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches refit-free panel confidence interval override surface"
    )]
    fn confint<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] level: f64,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'py, PyAny>>,
        max_lags: Option<&Bound<'py, PyAny>>,
        kernel: &str,
        #[pyo3(from_py_with = extract_opt_strict_bool_py)] small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'py, PyAny>>,
        #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let max_lags_val = extract_opt_usize_no_bool(max_lags, "max_lags")?;
        let se_owned: Vec<f64>;
        let (se_slice, df_t): (&[f64], Option<f64>) = if vcov_kind.is_some()
            || clusters.is_some()
            || max_lags_val.is_some()
            || time_ids.is_some()
            || small_sample_correction.is_some()
        {
            let (vmat, df) = self.compute_vcov_and_df(
                py,
                vcov_kind,
                clusters,
                max_lags_val,
                kernel,
                small_sample_correction,
                time_ids,
                clip_psd,
            )?;
            se_owned = (0..vmat.nrows())
                .map(|j| {
                    if self.fit.glm.aliased[j] {
                        0.0
                    } else {
                        vmat[(j, j)].max(0.0).sqrt()
                    }
                })
                .collect();
            (&se_owned, df)
        } else {
            (&self.fit.glm.std_errors, self.fit.glm.df_t)
        };
        let ci = compute_confint_matrix(&self.fit.glm.coefficients, se_slice, df_t, level)
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, ci.as_ref())
    }

    #[pyo3(signature = (conf_int = false, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_strict_bool_py)] conf_int: bool,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.build_tidy(py, conf_int, level)
    }

    fn glance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.build_glance(py)
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.build_to_polars(py)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.build_to_pandas(py)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        fe_negbin_fit_to_dict(py, &self.fit, self.wald_test.as_ref())
    }

    fn __str__(&self) -> String {
        self.fit.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "FeNegBinResult(n_obs={}, n_params={}, absorbed_dof={}, theta={:.4}, poisson_boundary={})",
            self.fit.glm.n_obs,
            self.fit.glm.coefficients.len(),
            self.fit.glm.absorbed_dof,
            self.fit.theta,
            self.fit.poisson_boundary,
        )
    }
}

enum FixestMultiInner {
    Ols(FixestMulti<FeOlsFit>),
    Glm(FixestMulti<FeGlmFit>),
    NegBin(FixestMulti<FeNegBinFit>),
}

/// Frozen collection of models returned by `fit_feols_multi`, `fit_feglm_multi`,
/// `fit_fepois_multi`, and `fit_fenegbin_multi`.
#[pyclass(frozen, name = "FixestMultiResult", module = "statoxide.panel")]
pub(crate) struct PyFixestMultiResult {
    inner: FixestMultiInner,
}

impl PyFixestMultiResult {
    pub(crate) fn model_handles_bound<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        let mut out = Vec::with_capacity(self.len_inner());
        match &self.inner {
            FixestMultiInner::Ols(m) => {
                for fit in &m.fits {
                    let obj = Py::new(
                        py,
                        PyFeOlsResult {
                            fit: Arc::new(fit.clone()),
                            wald_test: None,
                        },
                    )?;
                    out.push(obj.into_bound(py).into_any());
                }
            }
            FixestMultiInner::Glm(m) => {
                for fit in &m.fits {
                    let obj = Py::new(
                        py,
                        PyFeGlmResult {
                            fit: Arc::new(fit.clone()),
                            wald_test: None,
                        },
                    )?;
                    out.push(obj.into_bound(py).into_any());
                }
            }
            FixestMultiInner::NegBin(m) => {
                for fit in &m.fits {
                    let obj = Py::new(
                        py,
                        PyFeNegBinResult {
                            fit: Arc::new(fit.clone()),
                            wald_test: None,
                        },
                    )?;
                    out.push(obj.into_bound(py).into_any());
                }
            }
        }
        Ok(out)
    }

    fn len_inner(&self) -> usize {
        match &self.inner {
            FixestMultiInner::Ols(m) => m.len(),
            FixestMultiInner::Glm(m) => m.len(),
            FixestMultiInner::NegBin(m) => m.len(),
        }
    }

    pub(crate) fn model_names_vec(&self) -> Vec<String> {
        match &self.inner {
            FixestMultiInner::Ols(m) => m.model_names.clone(),
            FixestMultiInner::Glm(m) => m.model_names.clone(),
            FixestMultiInner::NegBin(m) => m.model_names.clone(),
        }
    }
}

#[pymethods]
impl PyFixestMultiResult {
    #[getter]
    fn raw_formula(&self) -> String {
        match &self.inner {
            FixestMultiInner::Ols(m) => m.raw_formula.clone(),
            FixestMultiInner::Glm(m) => m.raw_formula.clone(),
            FixestMultiInner::NegBin(m) => m.raw_formula.clone(),
        }
    }
    #[getter]
    fn model_names(&self) -> Vec<String> {
        match &self.inner {
            FixestMultiInner::Ols(m) => m.model_names.clone(),
            FixestMultiInner::Glm(m) => m.model_names.clone(),
            FixestMultiInner::NegBin(m) => m.model_names.clone(),
        }
    }
    #[getter]
    fn formulas(&self) -> Vec<String> {
        match &self.inner {
            FixestMultiInner::Ols(m) => m.formulas.clone(),
            FixestMultiInner::Glm(m) => m.formulas.clone(),
            FixestMultiInner::NegBin(m) => m.formulas.clone(),
        }
    }
    #[getter]
    fn lhs_labels(&self) -> Vec<String> {
        match &self.inner {
            FixestMultiInner::Ols(m) => m.lhs_labels.clone(),
            FixestMultiInner::Glm(m) => m.lhs_labels.clone(),
            FixestMultiInner::NegBin(m) => m.lhs_labels.clone(),
        }
    }
    #[getter]
    fn rhs_step_labels(&self) -> Vec<String> {
        match &self.inner {
            FixestMultiInner::Ols(m) => m.rhs_step_labels.clone(),
            FixestMultiInner::Glm(m) => m.rhs_step_labels.clone(),
            FixestMultiInner::NegBin(m) => m.rhs_step_labels.clone(),
        }
    }
    #[getter]
    fn fe_step_labels(&self) -> Vec<String> {
        match &self.inner {
            FixestMultiInner::Ols(m) => m.fe_step_labels.clone(),
            FixestMultiInner::Glm(m) => m.fe_step_labels.clone(),
            FixestMultiInner::NegBin(m) => m.fe_step_labels.clone(),
        }
    }
    #[getter]
    fn split_labels(&self) -> Vec<Option<String>> {
        match &self.inner {
            FixestMultiInner::Ols(m) => m.split_labels.clone(),
            FixestMultiInner::Glm(m) => m.split_labels.clone(),
            FixestMultiInner::NegBin(m) => m.split_labels.clone(),
        }
    }
    #[getter]
    fn models<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for handle in self.model_handles_bound(py)? {
            list.append(handle)?;
        }
        Ok(list)
    }

    #[pyo3(signature = (fmt = "console"))]
    fn etable(&self, py: Python<'_>, fmt: &str) -> PyResult<String> {
        let table_fmt = parse_table_format_panel(fmt)?;
        py.detach(|| match &self.inner {
            FixestMultiInner::Ols(m) => m.etable(table_fmt),
            FixestMultiInner::Glm(m) => m.etable(table_fmt),
            FixestMultiInner::NegBin(m) => m.etable(table_fmt),
        })
        .map_err(so_err_to_py)
    }

    fn to_dicts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        match &self.inner {
            FixestMultiInner::Ols(m) => {
                for fit in &m.fits {
                    list.append(fe_ols_fit_to_dict(py, fit, None)?)?;
                }
            }
            FixestMultiInner::Glm(m) => {
                for fit in &m.fits {
                    list.append(fe_glm_fit_to_dict(py, fit, None)?)?;
                }
            }
            FixestMultiInner::NegBin(m) => {
                for fit in &m.fits {
                    list.append(fe_negbin_fit_to_dict(py, fit, None)?)?;
                }
            }
        }
        Ok(list)
    }

    fn __len__(&self) -> usize {
        self.len_inner()
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        idx: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if is_py_or_np_bool(idx) {
            return Err(PyTypeError::new_err(
                "FixestMultiResult index must be an integer, not bool",
            ));
        }
        let raw_idx = idx.extract::<isize>()?;
        let n = self.len_inner() as isize;
        let resolved = if raw_idx < 0 { n + raw_idx } else { raw_idx };
        if resolved < 0 || resolved >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "FixestMultiResult index {raw_idx} out of range for length {n}"
            )));
        }
        let i = resolved as usize;
        match &self.inner {
            FixestMultiInner::Ols(m) => Ok(Py::new(
                py,
                PyFeOlsResult {
                    fit: Arc::new(m.fits[i].clone()),
                    wald_test: None,
                },
            )?
            .into_bound(py)
            .into_any()),
            FixestMultiInner::Glm(m) => Ok(Py::new(
                py,
                PyFeGlmResult {
                    fit: Arc::new(m.fits[i].clone()),
                    wald_test: None,
                },
            )?
            .into_bound(py)
            .into_any()),
            FixestMultiInner::NegBin(m) => Ok(Py::new(
                py,
                PyFeNegBinResult {
                    fit: Arc::new(m.fits[i].clone()),
                    wald_test: None,
                },
            )?
            .into_bound(py)
            .into_any()),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "FixestMultiResult(n_models={}, formula={:?})",
            self.len_inner(),
            self.raw_formula()
        )
    }
}

/// Frozen randomization-inference result handle returned by `ritest_feols` and `ritest_ols`.
#[pyclass(frozen, name = "RiTestResult", module = "statoxide.panel")]
pub(crate) struct PyRiTestResult {
    inner: RiTestResult,
}

#[pymethods]
impl PyRiTestResult {
    #[getter]
    fn observed_stat(&self) -> f64 {
        self.inner.observed_stat
    }
    #[getter]
    fn observed_coef(&self) -> f64 {
        self.inner.observed_coef
    }
    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }
    #[getter]
    fn mc_se(&self) -> f64 {
        self.inner.mc_se
    }
    #[getter]
    fn p_value_ci(&self) -> (f64, f64) {
        self.inner.p_value_ci
    }
    #[getter]
    fn n_reps_requested(&self) -> usize {
        self.inner.n_reps_requested
    }
    #[getter]
    fn n_reps_valid(&self) -> usize {
        self.inner.n_reps_valid
    }
    #[getter]
    fn n_degenerate_skipped(&self) -> usize {
        self.inner.n_degenerate_skipped
    }
    #[getter]
    fn stat_kind(&self) -> &'static str {
        match self.inner.stat_kind {
            RiStatKind::Coef => "coef",
            RiStatKind::TStat => "t_stat",
        }
    }
    #[getter]
    fn null_value(&self) -> f64 {
        self.inner.null_value
    }
    #[getter]
    fn draws<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.inner.draws {
            Some(v) => PyArray1::from_slice(py, v).into_any(),
            None => py.None().into_bound(py),
        }
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("observed_stat", self.inner.observed_stat)?;
        out.set_item("observed_coef", self.inner.observed_coef)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("mc_se", self.inner.mc_se)?;
        out.set_item("p_value_ci", self.inner.p_value_ci)?;
        out.set_item("n_reps_requested", self.inner.n_reps_requested)?;
        out.set_item("n_reps_valid", self.inner.n_reps_valid)?;
        out.set_item("n_degenerate_skipped", self.inner.n_degenerate_skipped)?;
        out.set_item("stat_kind", self.stat_kind())?;
        out.set_item("null_value", self.inner.null_value)?;
        match &self.inner.draws {
            Some(v) => out.set_item("draws", PyArray1::from_slice(py, v))?,
            None => out.set_item("draws", py.None())?,
        }
        Ok(out)
    }

    fn __repr__(&self) -> String {
        format!(
            "RiTestResult(stat_kind={:?}, observed_stat={:.4}, p_value={:.4}, n_reps_valid={}/{})",
            self.stat_kind(),
            self.inner.observed_stat,
            self.inner.p_value,
            self.inner.n_reps_valid,
            self.inner.n_reps_requested,
        )
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared strict panel vcov parser for Wave A3 endpoints"
)]
fn parse_panel_vcov_no_bool(
    vcov: &str,
    clusters: Option<&Bound<'_, PyAny>>,
    time_ids: Option<&Bound<'_, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: bool,
    clip_psd: bool,
) -> PyResult<PanelVcovSpec> {
    let kernel = parse_hac_kernel(hac_kernel)?;
    let lower = vcov.to_ascii_lowercase();
    let cl_ways = if matches!(
        lower.as_str(),
        "clustered"
            | "cluster"
            | "cl"
            | "one_way_cluster"
            | "multi_way_cluster"
            | "twoway_cluster"
            | "two_way_cluster"
    ) {
        let cl_obj = clusters.ok_or_else(|| {
            PyValueError::new_err(
                "vcov='clustered' requires `clusters` to be provided (1D array, 2D array, or sequence of 1D arrays)",
            )
        })?;
        Some(extract_cluster_ways_no_bool(cl_obj)?)
    } else {
        None
    };
    let tids = if matches!(
        lower.as_str(),
        "driscoll_kraay" | "driscoll-kraay" | "dk" | "kernel"
    ) {
        let tids_obj = time_ids.ok_or_else(|| {
            PyValueError::new_err("vcov='driscoll_kraay' requires `time_ids` to be provided")
        })?;
        Some(extract_usize_vec_no_bool(tids_obj, "time_ids")?)
    } else {
        None
    };
    build_panel_vcov_from_resolved(
        vcov,
        cl_ways,
        tids,
        hac_lags,
        kernel,
        small_sample_correction,
        clip_psd,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Fit a multi-way High-Dimensional Fixed-Effects Generalized Linear Model (`fixest::feglm`).
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    fe_groups = None,
    family = "poisson",
    link = None,
    link_power = None,
    nb_alpha = 1.0,
    tweedie_power = 1.5,
    offset = None,
    scale_method = "auto",
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    weight_type = None,
    missing = "raise",
    drop_singletons = true,
    separation_check = "fe_and_relu",
    nested_fe_dof_adjust = true,
    tol = 1e-9,
    max_iter = 50,
    hdfe_tol = 1e-11,
    hdfe_max_iter = 10000,
    alpha = 0.05,
    col_names = None,
    wald_r = None,
    wald_q = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full FeGlmConfig + PanelVcovSpec configuration surface"
)]
fn fit_fe_glm<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    fe_groups: Option<&Bound<'py, PyAny>>,
    family: &str,
    link: Option<&str>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] link_power: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] nb_alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tweedie_power: f64,
    offset: Option<&Bound<'py, PyAny>>,
    scale_method: &str,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    hac_kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] small_sample_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] drop_singletons: bool,
    separation_check: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] nested_fe_dof_adjust: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdfe_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hdfe_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    col_names: Option<Vec<String>>,
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyFeGlmResult> {
    let yh = extract_array1_f64_no_bool(y, "y")?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let fe_owned = extract_fe_groups_opt_no_bool(fe_groups)?;
    let offset_vec = match offset {
        Some(o) => Some(
            extract_array1_f64_no_bool(o, "offset")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let weights_vec = match weights {
        Some(w) => Some(
            extract_array1_f64_no_bool(w, "weights")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let wald_spec = extract_wald_restriction(wald_r, wald_q)?;
    let cfg = FeGlmConfig {
        family: parse_glm_family(family, nb_alpha, tweedie_power)?,
        link: resolve_glm_link(link, link_power)?,
        offset: offset_vec,
        scale_method: parse_scale_method(scale_method)?,
        vcov: parse_panel_vcov_no_bool(
            vcov,
            clusters,
            time_ids,
            hac_lags,
            hac_kernel,
            small_sample_correction,
            clip_psd,
        )?,
        weights: typed_weights,
        missing: parse_missing_policy(missing)?,
        drop_singletons,
        separation_check: parse_separation_check(separation_check)?,
        nested_fe_dof_adjust,
        tol,
        max_iter,
        hdfe_tol,
        hdfe_max_iter,
        alpha,
        col_names,
    };
    let ys = yh.as_slice()?;
    let xm = xh.as_mat_ref()?;
    let wald_ref = match &wald_spec {
        Some((rm, qv)) => Some((rm.as_mat_ref()?, qv.as_slice())),
        None => None,
    };
    let (fit, wald) = py
        .detach(|| -> so_core::SoResult<_> {
            let fe_refs: Vec<&[usize]> = fe_owned.iter().map(Vec::as_slice).collect();
            let fit = FeGlmModel::fit(ys, xm, &fe_refs, &cfg)?;
            let wald = match wald_ref {
                Some((rm, qv)) => Some(fit.wald_test(rm, qv)?),
                None => None,
            };
            Ok((fit, wald))
        })
        .map_err(so_err_to_py)?;
    Ok(PyFeGlmResult {
        fit: Arc::new(fit),
        wald_test: wald,
    })
}

/// Fit a multi-way HDFE GLM from a Wilkinson–Rogers econometric formula (supporting
/// `fe[z]`, `fe[[z]]`, `fe1^fe2`, `i(...)`, and `offset(...)`) against a DataFrame or dict.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    family = "poisson",
    link = None,
    link_power = None,
    nb_alpha = 1.0,
    tweedie_power = 1.5,
    offset = None,
    scale_method = "auto",
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    weight_type = None,
    missing = "omit",
    drop_singletons = true,
    separation_check = "fe_and_relu",
    nested_fe_dof_adjust = true,
    tol = 1e-9,
    max_iter = 50,
    hdfe_tol = 1e-11,
    hdfe_max_iter = 10000,
    alpha = 0.05,
    wald_r = None,
    wald_q = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full formula HDFE GLM configuration surface"
)]
fn fit_fe_glm_formula<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    family: &str,
    link: Option<&str>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] link_power: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] nb_alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tweedie_power: f64,
    offset: Option<&Bound<'py, PyAny>>,
    scale_method: &str,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    hac_kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] small_sample_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] drop_singletons: bool,
    separation_check: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] nested_fe_dof_adjust: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdfe_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hdfe_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyFeGlmResult> {
    let table = extract_table(py, data)?;
    let offset_vec = match offset {
        Some(o) => Some(
            extract_array1_f64_no_bool(o, "offset")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let weights_vec = match weights {
        Some(w) => Some(
            extract_array1_f64_no_bool(w, "weights")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let policy = parse_missing_policy(missing)?;
    let parsed_family = parse_glm_family(family, nb_alpha, tweedie_power)?;
    let parsed_link = resolve_glm_link(link, link_power)?;
    let parsed_scale = parse_scale_method(scale_method)?;
    let parsed_sep = parse_separation_check(separation_check)?;
    let wald_spec = extract_wald_restriction(wald_r, wald_q)?;
    let wald_ref = match &wald_spec {
        Some((rm, qv)) => Some((rm.as_mat_ref()?, qv.as_slice())),
        None => None,
    };
    let kernel = parse_hac_kernel(hac_kernel)?;
    let deferred_clusters = match clusters {
        Some(c) => Some(parse_deferred_clusters(
            c,
            &table,
            extract_cluster_ways_no_bool,
        )?),
        None => None,
    };
    let deferred_tids = match time_ids {
        Some(t) => Some(parse_deferred_time_ids(t, &table, |o| {
            extract_usize_vec_no_bool(o, "time_ids")
        })?),
        None => None,
    };
    let _ = build_panel_vcov_from_resolved(
        vcov,
        deferred_clusters.as_ref().map(|_| vec![Vec::new()]),
        deferred_tids.as_ref().map(|_| Vec::new()),
        hac_lags,
        kernel,
        small_sample_correction,
        clip_psd,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let (fit, wald) = py
        .detach(|| -> so_core::SoResult<_> {
            let view = table.as_view();
            let orig_nrows = view.nrows();
            let mut aux_table_cols: Vec<&str> = Vec::new();
            if let Some(ref dc) = deferred_clusters {
                aux_table_cols.extend(dc.table_col_names().iter().map(String::as_str));
            }
            if let Some(ref dt) = deferred_tids
                && let Some(name) = dt.table_col_name()
            {
                aux_table_cols.push(name);
            }
            let (sub_tbl, aux_kept, aux_has_interior) =
                filter_table_for_aux_cols(&view, &aux_table_cols, policy)?;
            let base_view = match sub_tbl {
                Some(ref t) => t.as_view(),
                None => view.clone(),
            };
            let eff_view = exclude_unreferenced_aux_from_view(
                &base_view,
                &aux_table_cols,
                formula,
                false,
                None,
            )?;
            let weights_aux = slice_weights_preserving_nan(
                &typed_weights,
                &aux_kept,
                orig_nrows,
                "fit_fe_glm_formula weights",
            )?;
            let offset_aux = match &offset_vec {
                Some(o) if aux_kept.len() != orig_nrows => {
                    if o.len() != orig_nrows {
                        return Err(so_core::SoError::DimensionMismatch {
                            context: "fit_fe_glm_formula offset".to_owned(),
                            expected: orig_nrows,
                            actual: o.len(),
                        });
                    }
                    Some(aux_kept.iter().map(|&i| o[i]).collect())
                }
                other => other.clone(),
            };
            let kept_clusters = match &deferred_clusters {
                Some(dc) => Some(dc.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let kept_tids = match &deferred_tids {
                Some(dt) => Some(dt.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let vcov_spec = build_panel_vcov_from_resolved(
                vcov,
                kept_clusters,
                kept_tids,
                hac_lags,
                kernel,
                small_sample_correction,
                clip_psd,
            )?;
            if aux_has_interior && matches!(vcov_spec, PanelVcovSpec::Hac { .. }) {
                return Err(so_core::SoError::InvalidInput(
                    "VcovKind::HAC is undefined when interior observations were omitted by MissingPolicy::Omit"
                        .to_owned(),
                ));
            }
            let cfg = FeGlmConfig {
                family: parsed_family,
                link: parsed_link,
                offset: offset_aux,
                scale_method: parsed_scale,
                vcov: vcov_spec,
                weights: weights_aux,
                missing: policy,
                drop_singletons,
                separation_check: parsed_sep,
                nested_fe_dof_adjust,
                tol,
                max_iter,
                hdfe_tol,
                hdfe_max_iter,
                alpha,
                col_names: None,
            };
            let mut fit = FeGlmModel::fit_formula(formula, &eff_view, &cfg)?;
            if aux_kept.len() != orig_nrows {
                let mut full_mask = vec![false; orig_nrows];
                for (&orig_i, &is_act) in aux_kept.iter().zip(fit.active_mask.iter()) {
                    full_mask[orig_i] = is_act;
                }
                fit.n_obs_input = orig_nrows;
                fit.active_mask = full_mask;
                fit.separated_rows = fit.separated_rows.iter().map(|&r| aux_kept[r]).collect();
                fit.has_interior_omission = fit.has_interior_omission || aux_has_interior;
            }
            let wald = match wald_ref {
                Some((rm, qv)) => Some(fit.wald_test(rm, qv)?),
                None => None,
            };
            Ok((fit, wald))
        })
        .map_err(so_err_to_py)?;
    Ok(PyFeGlmResult {
        fit: Arc::new(fit),
        wald_test: wald,
    })
}

/// Fit a multi-way HDFE Poisson / PPML model (`fixest::fepois`, Silva & Tenreyro 2006).
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    fe_groups = None,
    offset = None,
    scale_method = "auto",
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    weight_type = None,
    missing = "raise",
    drop_singletons = true,
    separation_check = "fe_and_relu",
    nested_fe_dof_adjust = true,
    tol = 1e-9,
    max_iter = 50,
    hdfe_tol = 1e-11,
    hdfe_max_iter = 10000,
    alpha = 0.05,
    col_names = None,
    wald_r = None,
    wald_q = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full FePoissonModel + PanelVcovSpec configuration surface"
)]
fn fit_fe_poisson<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    fe_groups: Option<&Bound<'py, PyAny>>,
    offset: Option<&Bound<'py, PyAny>>,
    scale_method: &str,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    hac_kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] small_sample_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] drop_singletons: bool,
    separation_check: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] nested_fe_dof_adjust: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdfe_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hdfe_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    col_names: Option<Vec<String>>,
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyFeGlmResult> {
    let yh = extract_array1_f64_no_bool(y, "y")?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let fe_owned = extract_fe_groups_opt_no_bool(fe_groups)?;
    let offset_vec = match offset {
        Some(o) => Some(
            extract_array1_f64_no_bool(o, "offset")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let weights_vec = match weights {
        Some(w) => Some(
            extract_array1_f64_no_bool(w, "weights")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let wald_spec = extract_wald_restriction(wald_r, wald_q)?;
    let cfg = FeGlmConfig {
        offset: offset_vec,
        scale_method: parse_scale_method(scale_method)?,
        vcov: parse_panel_vcov_no_bool(
            vcov,
            clusters,
            time_ids,
            hac_lags,
            hac_kernel,
            small_sample_correction,
            clip_psd,
        )?,
        weights: typed_weights,
        missing: parse_missing_policy(missing)?,
        drop_singletons,
        separation_check: parse_separation_check(separation_check)?,
        nested_fe_dof_adjust,
        tol,
        max_iter,
        hdfe_tol,
        hdfe_max_iter,
        alpha,
        col_names,
        ..FeGlmConfig::default()
    };
    let ys = yh.as_slice()?;
    let xm = xh.as_mat_ref()?;
    let wald_ref = match &wald_spec {
        Some((rm, qv)) => Some((rm.as_mat_ref()?, qv.as_slice())),
        None => None,
    };
    let (fit, wald) = py
        .detach(|| -> so_core::SoResult<_> {
            let fe_refs: Vec<&[usize]> = fe_owned.iter().map(Vec::as_slice).collect();
            let fit = FePoissonModel::fit(ys, xm, &fe_refs, &cfg)?;
            let wald = match wald_ref {
                Some((rm, qv)) => Some(fit.wald_test(rm, qv)?),
                None => None,
            };
            Ok((fit, wald))
        })
        .map_err(so_err_to_py)?;
    Ok(PyFeGlmResult {
        fit: Arc::new(fit),
        wald_test: wald,
    })
}

/// Fit a multi-way HDFE Poisson / PPML model from a formula against a DataFrame or dict.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    offset = None,
    scale_method = "auto",
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    weight_type = None,
    missing = "omit",
    drop_singletons = true,
    separation_check = "fe_and_relu",
    nested_fe_dof_adjust = true,
    tol = 1e-9,
    max_iter = 50,
    hdfe_tol = 1e-11,
    hdfe_max_iter = 10000,
    alpha = 0.05,
    wald_r = None,
    wald_q = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full formula HDFE Poisson/PPML configuration surface"
)]
fn fit_fe_poisson_formula<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    offset: Option<&Bound<'py, PyAny>>,
    scale_method: &str,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    hac_kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] small_sample_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] drop_singletons: bool,
    separation_check: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] nested_fe_dof_adjust: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdfe_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hdfe_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyFeGlmResult> {
    fit_fe_glm_formula(
        py,
        formula,
        data,
        "poisson",
        Some("log"),
        None,
        1.0,
        1.5,
        offset,
        scale_method,
        vcov,
        clusters,
        time_ids,
        hac_lags,
        hac_kernel,
        small_sample_correction,
        clip_psd,
        weights,
        weight_type,
        missing,
        drop_singletons,
        separation_check,
        nested_fe_dof_adjust,
        tol,
        max_iter,
        hdfe_tol,
        hdfe_max_iter,
        alpha,
        wald_r,
        wald_q,
    )
}

/// Fit a multi-way HDFE Negative Binomial (NB2) model (`fixest::fenegbin` / `MASS::glm.nb` + HDFE).
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    fe_groups = None,
    offset = None,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    weight_type = None,
    missing = "raise",
    drop_singletons = true,
    separation_check = "fe_and_relu",
    nested_fe_dof_adjust = true,
    tol = 1e-9,
    max_iter = 50,
    hdfe_tol = 1e-11,
    hdfe_max_iter = 10000,
    alpha = 0.05,
    col_names = None,
    wald_r = None,
    wald_q = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full FeNegBinModel + PanelVcovSpec configuration surface"
)]
fn fit_fe_negbin<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    fe_groups: Option<&Bound<'py, PyAny>>,
    offset: Option<&Bound<'py, PyAny>>,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    hac_kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] small_sample_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] drop_singletons: bool,
    separation_check: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] nested_fe_dof_adjust: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdfe_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hdfe_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    col_names: Option<Vec<String>>,
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyFeNegBinResult> {
    let yh = extract_array1_f64_no_bool(y, "y")?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let fe_owned = extract_fe_groups_opt_no_bool(fe_groups)?;
    let offset_vec = match offset {
        Some(o) => Some(
            extract_array1_f64_no_bool(o, "offset")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let weights_vec = match weights {
        Some(w) => Some(
            extract_array1_f64_no_bool(w, "weights")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let wald_spec = extract_wald_restriction(wald_r, wald_q)?;
    let cfg = FeGlmConfig {
        offset: offset_vec,
        vcov: parse_panel_vcov_no_bool(
            vcov,
            clusters,
            time_ids,
            hac_lags,
            hac_kernel,
            small_sample_correction,
            clip_psd,
        )?,
        weights: typed_weights,
        missing: parse_missing_policy(missing)?,
        drop_singletons,
        separation_check: parse_separation_check(separation_check)?,
        nested_fe_dof_adjust,
        tol,
        max_iter,
        hdfe_tol,
        hdfe_max_iter,
        alpha,
        col_names,
        ..FeGlmConfig::default()
    };
    let ys = yh.as_slice()?;
    let xm = xh.as_mat_ref()?;
    let wald_ref = match &wald_spec {
        Some((rm, qv)) => Some((rm.as_mat_ref()?, qv.as_slice())),
        None => None,
    };
    let (fit, wald) = py
        .detach(|| -> so_core::SoResult<_> {
            let fe_refs: Vec<&[usize]> = fe_owned.iter().map(Vec::as_slice).collect();
            let fit = FeNegBinModel::fit(ys, xm, &fe_refs, &cfg)?;
            let wald = match wald_ref {
                Some((rm, qv)) => Some(fit.wald_test(rm, qv)?),
                None => None,
            };
            Ok((fit, wald))
        })
        .map_err(so_err_to_py)?;
    Ok(PyFeNegBinResult {
        fit: Arc::new(fit),
        wald_test: wald,
    })
}

/// Fit a multi-way HDFE Negative Binomial (NB2) model from a formula against a DataFrame or dict.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    offset = None,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    weight_type = None,
    missing = "omit",
    drop_singletons = true,
    separation_check = "fe_and_relu",
    nested_fe_dof_adjust = true,
    tol = 1e-9,
    max_iter = 50,
    hdfe_tol = 1e-11,
    hdfe_max_iter = 10000,
    alpha = 0.05,
    wald_r = None,
    wald_q = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full formula HDFE Negative Binomial configuration surface"
)]
fn fit_fe_negbin_formula<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    offset: Option<&Bound<'py, PyAny>>,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    hac_kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] small_sample_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] drop_singletons: bool,
    separation_check: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] nested_fe_dof_adjust: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdfe_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hdfe_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyFeNegBinResult> {
    let table = extract_table(py, data)?;
    let offset_vec = match offset {
        Some(o) => Some(
            extract_array1_f64_no_bool(o, "offset")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let weights_vec = match weights {
        Some(w) => Some(
            extract_array1_f64_no_bool(w, "weights")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let policy = parse_missing_policy(missing)?;
    let parsed_sep = parse_separation_check(separation_check)?;
    let wald_spec = extract_wald_restriction(wald_r, wald_q)?;
    let wald_ref = match &wald_spec {
        Some((rm, qv)) => Some((rm.as_mat_ref()?, qv.as_slice())),
        None => None,
    };
    let kernel = parse_hac_kernel(hac_kernel)?;
    let deferred_clusters = match clusters {
        Some(c) => Some(parse_deferred_clusters(
            c,
            &table,
            extract_cluster_ways_no_bool,
        )?),
        None => None,
    };
    let deferred_tids = match time_ids {
        Some(t) => Some(parse_deferred_time_ids(t, &table, |o| {
            extract_usize_vec_no_bool(o, "time_ids")
        })?),
        None => None,
    };
    let _ = build_panel_vcov_from_resolved(
        vcov,
        deferred_clusters.as_ref().map(|_| vec![Vec::new()]),
        deferred_tids.as_ref().map(|_| Vec::new()),
        hac_lags,
        kernel,
        small_sample_correction,
        clip_psd,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let (fit, wald) = py
        .detach(|| -> so_core::SoResult<_> {
            let view = table.as_view();
            let orig_nrows = view.nrows();
            let mut aux_table_cols: Vec<&str> = Vec::new();
            if let Some(ref dc) = deferred_clusters {
                aux_table_cols.extend(dc.table_col_names().iter().map(String::as_str));
            }
            if let Some(ref dt) = deferred_tids
                && let Some(name) = dt.table_col_name()
            {
                aux_table_cols.push(name);
            }
            let (sub_tbl, aux_kept, aux_has_interior) =
                filter_table_for_aux_cols(&view, &aux_table_cols, policy)?;
            let base_view = match sub_tbl {
                Some(ref t) => t.as_view(),
                None => view.clone(),
            };
            let eff_view = exclude_unreferenced_aux_from_view(
                &base_view,
                &aux_table_cols,
                formula,
                false,
                None,
            )?;
            let weights_aux = slice_weights_preserving_nan(
                &typed_weights,
                &aux_kept,
                orig_nrows,
                "fit_fe_negbin_formula weights",
            )?;
            let offset_aux = match &offset_vec {
                Some(o) if aux_kept.len() != orig_nrows => {
                    if o.len() != orig_nrows {
                        return Err(so_core::SoError::DimensionMismatch {
                            context: "fit_fe_negbin_formula offset".to_owned(),
                            expected: orig_nrows,
                            actual: o.len(),
                        });
                    }
                    Some(aux_kept.iter().map(|&i| o[i]).collect())
                }
                other => other.clone(),
            };
            let kept_clusters = match &deferred_clusters {
                Some(dc) => Some(dc.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let kept_tids = match &deferred_tids {
                Some(dt) => Some(dt.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let vcov_spec = build_panel_vcov_from_resolved(
                vcov,
                kept_clusters,
                kept_tids,
                hac_lags,
                kernel,
                small_sample_correction,
                clip_psd,
            )?;
            if aux_has_interior && matches!(vcov_spec, PanelVcovSpec::Hac { .. }) {
                return Err(so_core::SoError::InvalidInput(
                    "VcovKind::HAC is undefined when interior observations were omitted by MissingPolicy::Omit"
                        .to_owned(),
                ));
            }
            let cfg = FeGlmConfig {
                offset: offset_aux,
                vcov: vcov_spec,
                weights: weights_aux,
                missing: policy,
                drop_singletons,
                separation_check: parsed_sep,
                nested_fe_dof_adjust,
                tol,
                max_iter,
                hdfe_tol,
                hdfe_max_iter,
                alpha,
                ..FeGlmConfig::default()
            };
            let mut fit = FeNegBinModel::fit_formula(formula, &eff_view, &cfg)?;
            if aux_kept.len() != orig_nrows {
                let mut full_mask = vec![false; orig_nrows];
                for (&orig_i, &is_act) in aux_kept.iter().zip(fit.glm.active_mask.iter()) {
                    full_mask[orig_i] = is_act;
                }
                fit.glm.n_obs_input = orig_nrows;
                fit.glm.active_mask = full_mask;
                fit.glm.separated_rows =
                    fit.glm.separated_rows.iter().map(|&r| aux_kept[r]).collect();
                fit.glm.has_interior_omission = fit.glm.has_interior_omission || aux_has_interior;
            }
            let wald = match wald_ref {
                Some((rm, qv)) => Some(fit.wald_test(rm, qv)?),
                None => None,
            };
            Ok((fit, wald))
        })
        .map_err(so_err_to_py)?;
    Ok(PyFeNegBinResult {
        fit: Arc::new(fit),
        wald_test: wald,
    })
}

/// Fit multiple HDFE linear panel models from a `fixest`-style multi-estimation formula
/// (`y1 + y2 ~ x1 + sw0(x2, x3) | csw0(f1, f2)`) with optional `split` / `fsplit`.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    split = None,
    fsplit = None,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    weight_type = None,
    missing = "omit",
    drop_singletons = true,
    nested_fe_dof_adjust = true,
    hdfe_tol = 1e-10,
    hdfe_max_iter = 10000,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full fixest multi-estimation HDFE OLS configuration surface"
)]
fn fit_feols_multi<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    split: Option<String>,
    fsplit: Option<String>,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    hac_kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] small_sample_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] drop_singletons: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] nested_fe_dof_adjust: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdfe_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hdfe_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyFixestMultiResult> {
    let table = extract_table(py, data)?;
    let split_mode = parse_multi_split_mode(split, fsplit)?;
    let weights_vec = match weights {
        Some(w) => Some(
            extract_array1_f64_no_bool(w, "weights")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let policy = parse_missing_policy(missing)?;
    let kernel = parse_hac_kernel(hac_kernel)?;
    let deferred_clusters = match clusters {
        Some(c) => Some(parse_deferred_clusters(
            c,
            &table,
            extract_cluster_ways_no_bool,
        )?),
        None => None,
    };
    let deferred_tids = match time_ids {
        Some(t) => Some(parse_deferred_time_ids(t, &table, |o| {
            extract_usize_vec_no_bool(o, "time_ids")
        })?),
        None => None,
    };
    let _ = build_panel_vcov_from_resolved(
        vcov,
        deferred_clusters.as_ref().map(|_| vec![Vec::new()]),
        deferred_tids.as_ref().map(|_| Vec::new()),
        hac_lags,
        kernel,
        small_sample_correction,
        clip_psd,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let multi = py
        .detach(|| -> so_core::SoResult<FixestMulti<FeOlsFit>> {
            let view = table.as_view();
            let orig_nrows = view.nrows();
            if let Some(w_raw) = typed_weights.as_slice()
                && w_raw.len() != orig_nrows
            {
                return Err(so_core::SoError::DimensionMismatch {
                    context: "fit_feols_multi weights".to_owned(),
                    expected: orig_nrows,
                    actual: w_raw.len(),
                });
            }
            let mut aux_table_cols: Vec<&str> = Vec::new();
            if let Some(ref dc) = deferred_clusters {
                aux_table_cols.extend(dc.table_col_names().iter().map(String::as_str));
            }
            if let Some(ref dt) = deferred_tids
                && let Some(name) = dt.table_col_name()
            {
                aux_table_cols.push(name);
            }
            let (sub_tbl, aux_kept, aux_has_interior) =
                filter_table_for_aux_cols(&view, &aux_table_cols, policy)?;
            let base_view = match sub_tbl {
                Some(ref t) => t.as_view(),
                None => view.clone(),
            };
            let split_col_ref = match &split_mode {
                MultiSplitMode::None => None,
                MultiSplitMode::Split(c) | MultiSplitMode::FSplit(c) => Some(c.as_str()),
            };
            let eff_view = exclude_unreferenced_aux_from_view(
                &base_view,
                &aux_table_cols,
                formula,
                true,
                split_col_ref,
            )?;
            let weights_aux = slice_weights_preserving_nan(
                &typed_weights,
                &aux_kept,
                orig_nrows,
                "fit_feols_multi weights",
            )?;
            let kept_clusters = match &deferred_clusters {
                Some(dc) => Some(dc.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let kept_tids = match &deferred_tids {
                Some(dt) => Some(dt.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let vcov_spec = build_panel_vcov_from_resolved(
                vcov,
                kept_clusters,
                kept_tids,
                hac_lags,
                kernel,
                small_sample_correction,
                clip_psd,
            )?;
            if aux_has_interior && matches!(vcov_spec, PanelVcovSpec::Hac { .. }) {
                return Err(so_core::SoError::InvalidInput(
                    "VcovKind::HAC is undefined when interior observations were omitted by MissingPolicy::Omit"
                        .to_owned(),
                ));
            }
            let cfg = FeOlsConfig {
                vcov: vcov_spec,
                weights: weights_aux,
                missing: policy,
                drop_singletons,
                nested_fe_dof_adjust,
                hdfe_tol,
                hdfe_max_iter,
                alpha,
                col_names: None,
            };
            let mut multi = feols_multi(formula, &eff_view, &cfg, &split_mode)?;
            if aux_kept.len() != orig_nrows {
                for (fit, split_label) in multi.fits.iter_mut().zip(multi.split_labels.iter()) {
                    if split_label.is_none() || split_label.as_deref() == Some("Full sample") {
                        let mut full_mask = vec![false; orig_nrows];
                        for (&orig_i, &is_act) in aux_kept.iter().zip(fit.active_mask.iter()) {
                            full_mask[orig_i] = is_act;
                        }
                        fit.n_obs_input = orig_nrows;
                        fit.active_mask = full_mask;
                        fit.has_interior_omission =
                            fit.has_interior_omission || aux_has_interior;
                    }
                }
            }
            Ok(multi)
        })
        .map_err(so_err_to_py)?;
    Ok(PyFixestMultiResult {
        inner: FixestMultiInner::Ols(multi),
    })
}

/// Fit multiple HDFE GLM models from a `fixest`-style multi-estimation formula with
/// optional `split` / `fsplit`.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    family = "poisson",
    link = None,
    link_power = None,
    nb_alpha = 1.0,
    tweedie_power = 1.5,
    split = None,
    fsplit = None,
    offset = None,
    scale_method = "auto",
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    weight_type = None,
    missing = "omit",
    drop_singletons = true,
    separation_check = "fe_and_relu",
    nested_fe_dof_adjust = true,
    tol = 1e-9,
    max_iter = 50,
    hdfe_tol = 1e-11,
    hdfe_max_iter = 10000,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full fixest multi-estimation HDFE GLM configuration surface"
)]
fn fit_feglm_multi<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    family: &str,
    link: Option<&str>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] link_power: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] nb_alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tweedie_power: f64,
    split: Option<String>,
    fsplit: Option<String>,
    offset: Option<&Bound<'py, PyAny>>,
    scale_method: &str,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    hac_kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] small_sample_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] drop_singletons: bool,
    separation_check: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] nested_fe_dof_adjust: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdfe_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hdfe_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyFixestMultiResult> {
    let table = extract_table(py, data)?;
    let split_mode = parse_multi_split_mode(split, fsplit)?;
    let offset_vec = match offset {
        Some(o) => Some(
            extract_array1_f64_no_bool(o, "offset")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let weights_vec = match weights {
        Some(w) => Some(
            extract_array1_f64_no_bool(w, "weights")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let policy = parse_missing_policy(missing)?;
    let parsed_family = parse_glm_family(family, nb_alpha, tweedie_power)?;
    let parsed_link = resolve_glm_link(link, link_power)?;
    let parsed_scale = parse_scale_method(scale_method)?;
    let parsed_sep = parse_separation_check(separation_check)?;
    let kernel = parse_hac_kernel(hac_kernel)?;
    let deferred_clusters = match clusters {
        Some(c) => Some(parse_deferred_clusters(
            c,
            &table,
            extract_cluster_ways_no_bool,
        )?),
        None => None,
    };
    let deferred_tids = match time_ids {
        Some(t) => Some(parse_deferred_time_ids(t, &table, |o| {
            extract_usize_vec_no_bool(o, "time_ids")
        })?),
        None => None,
    };
    let _ = build_panel_vcov_from_resolved(
        vcov,
        deferred_clusters.as_ref().map(|_| vec![Vec::new()]),
        deferred_tids.as_ref().map(|_| Vec::new()),
        hac_lags,
        kernel,
        small_sample_correction,
        clip_psd,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let multi = py
        .detach(|| -> so_core::SoResult<FixestMulti<FeGlmFit>> {
            let view = table.as_view();
            let orig_nrows = view.nrows();
            if let Some(w_raw) = typed_weights.as_slice()
                && w_raw.len() != orig_nrows
            {
                return Err(so_core::SoError::DimensionMismatch {
                    context: "fit_feglm_multi weights".to_owned(),
                    expected: orig_nrows,
                    actual: w_raw.len(),
                });
            }
            if let Some(ref o) = offset_vec
                && o.len() != orig_nrows
            {
                return Err(so_core::SoError::DimensionMismatch {
                    context: "fit_feglm_multi offset".to_owned(),
                    expected: orig_nrows,
                    actual: o.len(),
                });
            }
            let mut aux_table_cols: Vec<&str> = Vec::new();
            if let Some(ref dc) = deferred_clusters {
                aux_table_cols.extend(dc.table_col_names().iter().map(String::as_str));
            }
            if let Some(ref dt) = deferred_tids
                && let Some(name) = dt.table_col_name()
            {
                aux_table_cols.push(name);
            }
            let (sub_tbl, aux_kept, aux_has_interior) =
                filter_table_for_aux_cols(&view, &aux_table_cols, policy)?;
            let base_view = match sub_tbl {
                Some(ref t) => t.as_view(),
                None => view.clone(),
            };
            let split_col_ref = match &split_mode {
                MultiSplitMode::None => None,
                MultiSplitMode::Split(c) | MultiSplitMode::FSplit(c) => Some(c.as_str()),
            };
            let eff_view = exclude_unreferenced_aux_from_view(
                &base_view,
                &aux_table_cols,
                formula,
                true,
                split_col_ref,
            )?;
            let weights_aux = slice_weights_preserving_nan(
                &typed_weights,
                &aux_kept,
                orig_nrows,
                "fit_feglm_multi weights",
            )?;
            let offset_aux = match &offset_vec {
                Some(o) if aux_kept.len() != orig_nrows => {
                    Some(aux_kept.iter().map(|&i| o[i]).collect())
                }
                other => other.clone(),
            };
            let kept_clusters = match &deferred_clusters {
                Some(dc) => Some(dc.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let kept_tids = match &deferred_tids {
                Some(dt) => Some(dt.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let vcov_spec = build_panel_vcov_from_resolved(
                vcov,
                kept_clusters,
                kept_tids,
                hac_lags,
                kernel,
                small_sample_correction,
                clip_psd,
            )?;
            if aux_has_interior && matches!(vcov_spec, PanelVcovSpec::Hac { .. }) {
                return Err(so_core::SoError::InvalidInput(
                    "VcovKind::HAC is undefined when interior observations were omitted by MissingPolicy::Omit"
                        .to_owned(),
                ));
            }
            let cfg = FeGlmConfig {
                family: parsed_family,
                link: parsed_link,
                offset: offset_aux,
                scale_method: parsed_scale,
                vcov: vcov_spec,
                weights: weights_aux,
                missing: policy,
                drop_singletons,
                separation_check: parsed_sep,
                nested_fe_dof_adjust,
                tol,
                max_iter,
                hdfe_tol,
                hdfe_max_iter,
                alpha,
                col_names: None,
            };
            let mut multi = feglm_multi(formula, &eff_view, &cfg, &split_mode)?;
            if aux_kept.len() != orig_nrows {
                for (fit, split_label) in multi.fits.iter_mut().zip(multi.split_labels.iter()) {
                    if split_label.is_none() || split_label.as_deref() == Some("Full sample") {
                        let mut full_mask = vec![false; orig_nrows];
                        for (&orig_i, &is_act) in aux_kept.iter().zip(fit.active_mask.iter()) {
                            full_mask[orig_i] = is_act;
                        }
                        fit.n_obs_input = orig_nrows;
                        fit.active_mask = full_mask;
                        fit.separated_rows =
                            fit.separated_rows.iter().map(|&r| aux_kept[r]).collect();
                        fit.has_interior_omission =
                            fit.has_interior_omission || aux_has_interior;
                    }
                }
            }
            Ok(multi)
        })
        .map_err(so_err_to_py)?;
    Ok(PyFixestMultiResult {
        inner: FixestMultiInner::Glm(multi),
    })
}

/// Fit multiple HDFE Poisson / PPML models from a `fixest`-style multi-estimation formula.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    split = None,
    fsplit = None,
    offset = None,
    scale_method = "auto",
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    weight_type = None,
    missing = "omit",
    drop_singletons = true,
    separation_check = "fe_and_relu",
    nested_fe_dof_adjust = true,
    tol = 1e-9,
    max_iter = 50,
    hdfe_tol = 1e-11,
    hdfe_max_iter = 10000,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full fixest multi-estimation HDFE Poisson configuration surface"
)]
fn fit_fepois_multi<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    split: Option<String>,
    fsplit: Option<String>,
    offset: Option<&Bound<'py, PyAny>>,
    scale_method: &str,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    hac_kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] small_sample_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] drop_singletons: bool,
    separation_check: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] nested_fe_dof_adjust: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdfe_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hdfe_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyFixestMultiResult> {
    let table = extract_table(py, data)?;
    let split_mode = parse_multi_split_mode(split, fsplit)?;
    let offset_vec = match offset {
        Some(o) => Some(
            extract_array1_f64_no_bool(o, "offset")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let weights_vec = match weights {
        Some(w) => Some(
            extract_array1_f64_no_bool(w, "weights")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let policy = parse_missing_policy(missing)?;
    let parsed_scale = parse_scale_method(scale_method)?;
    let parsed_sep = parse_separation_check(separation_check)?;
    let kernel = parse_hac_kernel(hac_kernel)?;
    let deferred_clusters = match clusters {
        Some(c) => Some(parse_deferred_clusters(
            c,
            &table,
            extract_cluster_ways_no_bool,
        )?),
        None => None,
    };
    let deferred_tids = match time_ids {
        Some(t) => Some(parse_deferred_time_ids(t, &table, |o| {
            extract_usize_vec_no_bool(o, "time_ids")
        })?),
        None => None,
    };
    let _ = build_panel_vcov_from_resolved(
        vcov,
        deferred_clusters.as_ref().map(|_| vec![Vec::new()]),
        deferred_tids.as_ref().map(|_| Vec::new()),
        hac_lags,
        kernel,
        small_sample_correction,
        clip_psd,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let multi = py
        .detach(|| -> so_core::SoResult<FixestMulti<FeGlmFit>> {
            let view = table.as_view();
            let orig_nrows = view.nrows();
            if let Some(w_raw) = typed_weights.as_slice()
                && w_raw.len() != orig_nrows
            {
                return Err(so_core::SoError::DimensionMismatch {
                    context: "fit_fepois_multi weights".to_owned(),
                    expected: orig_nrows,
                    actual: w_raw.len(),
                });
            }
            if let Some(ref o) = offset_vec
                && o.len() != orig_nrows
            {
                return Err(so_core::SoError::DimensionMismatch {
                    context: "fit_fepois_multi offset".to_owned(),
                    expected: orig_nrows,
                    actual: o.len(),
                });
            }
            let mut aux_table_cols: Vec<&str> = Vec::new();
            if let Some(ref dc) = deferred_clusters {
                aux_table_cols.extend(dc.table_col_names().iter().map(String::as_str));
            }
            if let Some(ref dt) = deferred_tids
                && let Some(name) = dt.table_col_name()
            {
                aux_table_cols.push(name);
            }
            let (sub_tbl, aux_kept, aux_has_interior) =
                filter_table_for_aux_cols(&view, &aux_table_cols, policy)?;
            let base_view = match sub_tbl {
                Some(ref t) => t.as_view(),
                None => view.clone(),
            };
            let split_col_ref = match &split_mode {
                MultiSplitMode::None => None,
                MultiSplitMode::Split(c) | MultiSplitMode::FSplit(c) => Some(c.as_str()),
            };
            let eff_view = exclude_unreferenced_aux_from_view(
                &base_view,
                &aux_table_cols,
                formula,
                true,
                split_col_ref,
            )?;
            let weights_aux = slice_weights_preserving_nan(
                &typed_weights,
                &aux_kept,
                orig_nrows,
                "fit_fepois_multi weights",
            )?;
            let offset_aux = match &offset_vec {
                Some(o) if aux_kept.len() != orig_nrows => {
                    Some(aux_kept.iter().map(|&i| o[i]).collect())
                }
                other => other.clone(),
            };
            let kept_clusters = match &deferred_clusters {
                Some(dc) => Some(dc.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let kept_tids = match &deferred_tids {
                Some(dt) => Some(dt.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let vcov_spec = build_panel_vcov_from_resolved(
                vcov,
                kept_clusters,
                kept_tids,
                hac_lags,
                kernel,
                small_sample_correction,
                clip_psd,
            )?;
            if aux_has_interior && matches!(vcov_spec, PanelVcovSpec::Hac { .. }) {
                return Err(so_core::SoError::InvalidInput(
                    "VcovKind::HAC is undefined when interior observations were omitted by MissingPolicy::Omit"
                        .to_owned(),
                ));
            }
            let cfg = FeGlmConfig {
                offset: offset_aux,
                scale_method: parsed_scale,
                vcov: vcov_spec,
                weights: weights_aux,
                missing: policy,
                drop_singletons,
                separation_check: parsed_sep,
                nested_fe_dof_adjust,
                tol,
                max_iter,
                hdfe_tol,
                hdfe_max_iter,
                alpha,
                ..FeGlmConfig::default()
            };
            let mut multi = fepois_multi(formula, &eff_view, &cfg, &split_mode)?;
            if aux_kept.len() != orig_nrows {
                for (fit, split_label) in multi.fits.iter_mut().zip(multi.split_labels.iter()) {
                    if split_label.is_none() || split_label.as_deref() == Some("Full sample") {
                        let mut full_mask = vec![false; orig_nrows];
                        for (&orig_i, &is_act) in aux_kept.iter().zip(fit.active_mask.iter()) {
                            full_mask[orig_i] = is_act;
                        }
                        fit.n_obs_input = orig_nrows;
                        fit.active_mask = full_mask;
                        fit.separated_rows =
                            fit.separated_rows.iter().map(|&r| aux_kept[r]).collect();
                        fit.has_interior_omission =
                            fit.has_interior_omission || aux_has_interior;
                    }
                }
            }
            Ok(multi)
        })
        .map_err(so_err_to_py)?;
    Ok(PyFixestMultiResult {
        inner: FixestMultiInner::Glm(multi),
    })
}

/// Fit multiple HDFE Negative Binomial (NB2) models from a `fixest`-style multi-estimation formula.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    split = None,
    fsplit = None,
    offset = None,
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    weight_type = None,
    missing = "omit",
    drop_singletons = true,
    separation_check = "fe_and_relu",
    nested_fe_dof_adjust = true,
    tol = 1e-9,
    max_iter = 50,
    hdfe_tol = 1e-11,
    hdfe_max_iter = 10000,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full fixest multi-estimation HDFE NegBin configuration surface"
)]
fn fit_fenegbin_multi<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    split: Option<String>,
    fsplit: Option<String>,
    offset: Option<&Bound<'py, PyAny>>,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    hac_kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] small_sample_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] drop_singletons: bool,
    separation_check: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] nested_fe_dof_adjust: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdfe_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hdfe_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyFixestMultiResult> {
    let table = extract_table(py, data)?;
    let split_mode = parse_multi_split_mode(split, fsplit)?;
    let offset_vec = match offset {
        Some(o) => Some(
            extract_array1_f64_no_bool(o, "offset")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let weights_vec = match weights {
        Some(w) => Some(
            extract_array1_f64_no_bool(w, "weights")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let policy = parse_missing_policy(missing)?;
    let parsed_sep = parse_separation_check(separation_check)?;
    let kernel = parse_hac_kernel(hac_kernel)?;
    let deferred_clusters = match clusters {
        Some(c) => Some(parse_deferred_clusters(
            c,
            &table,
            extract_cluster_ways_no_bool,
        )?),
        None => None,
    };
    let deferred_tids = match time_ids {
        Some(t) => Some(parse_deferred_time_ids(t, &table, |o| {
            extract_usize_vec_no_bool(o, "time_ids")
        })?),
        None => None,
    };
    let _ = build_panel_vcov_from_resolved(
        vcov,
        deferred_clusters.as_ref().map(|_| vec![Vec::new()]),
        deferred_tids.as_ref().map(|_| Vec::new()),
        hac_lags,
        kernel,
        small_sample_correction,
        clip_psd,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let multi = py
        .detach(|| -> so_core::SoResult<FixestMulti<FeNegBinFit>> {
            let view = table.as_view();
            let orig_nrows = view.nrows();
            if let Some(w_raw) = typed_weights.as_slice()
                && w_raw.len() != orig_nrows
            {
                return Err(so_core::SoError::DimensionMismatch {
                    context: "fit_fenegbin_multi weights".to_owned(),
                    expected: orig_nrows,
                    actual: w_raw.len(),
                });
            }
            if let Some(ref o) = offset_vec
                && o.len() != orig_nrows
            {
                return Err(so_core::SoError::DimensionMismatch {
                    context: "fit_fenegbin_multi offset".to_owned(),
                    expected: orig_nrows,
                    actual: o.len(),
                });
            }
            let mut aux_table_cols: Vec<&str> = Vec::new();
            if let Some(ref dc) = deferred_clusters {
                aux_table_cols.extend(dc.table_col_names().iter().map(String::as_str));
            }
            if let Some(ref dt) = deferred_tids
                && let Some(name) = dt.table_col_name()
            {
                aux_table_cols.push(name);
            }
            let (sub_tbl, aux_kept, aux_has_interior) =
                filter_table_for_aux_cols(&view, &aux_table_cols, policy)?;
            let base_view = match sub_tbl {
                Some(ref t) => t.as_view(),
                None => view.clone(),
            };
            let split_col_ref = match &split_mode {
                MultiSplitMode::None => None,
                MultiSplitMode::Split(c) | MultiSplitMode::FSplit(c) => Some(c.as_str()),
            };
            let eff_view = exclude_unreferenced_aux_from_view(
                &base_view,
                &aux_table_cols,
                formula,
                true,
                split_col_ref,
            )?;
            let weights_aux = slice_weights_preserving_nan(
                &typed_weights,
                &aux_kept,
                orig_nrows,
                "fit_fenegbin_multi weights",
            )?;
            let offset_aux = match &offset_vec {
                Some(o) if aux_kept.len() != orig_nrows => {
                    Some(aux_kept.iter().map(|&i| o[i]).collect())
                }
                other => other.clone(),
            };
            let kept_clusters = match &deferred_clusters {
                Some(dc) => Some(dc.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let kept_tids = match &deferred_tids {
                Some(dt) => Some(dt.resolve_on_rows(&view, &aux_kept, orig_nrows)?),
                None => None,
            };
            let vcov_spec = build_panel_vcov_from_resolved(
                vcov,
                kept_clusters,
                kept_tids,
                hac_lags,
                kernel,
                small_sample_correction,
                clip_psd,
            )?;
            if aux_has_interior && matches!(vcov_spec, PanelVcovSpec::Hac { .. }) {
                return Err(so_core::SoError::InvalidInput(
                    "VcovKind::HAC is undefined when interior observations were omitted by MissingPolicy::Omit"
                        .to_owned(),
                ));
            }
            let cfg = FeGlmConfig {
                offset: offset_aux,
                vcov: vcov_spec,
                weights: weights_aux,
                missing: policy,
                drop_singletons,
                separation_check: parsed_sep,
                nested_fe_dof_adjust,
                tol,
                max_iter,
                hdfe_tol,
                hdfe_max_iter,
                alpha,
                ..FeGlmConfig::default()
            };
            let mut multi = fenegbin_multi(formula, &eff_view, &cfg, &split_mode)?;
            if aux_kept.len() != orig_nrows {
                for (fit, split_label) in multi.fits.iter_mut().zip(multi.split_labels.iter()) {
                    if split_label.is_none() || split_label.as_deref() == Some("Full sample") {
                        let mut full_mask = vec![false; orig_nrows];
                        for (&orig_i, &is_act) in aux_kept.iter().zip(fit.glm.active_mask.iter()) {
                            full_mask[orig_i] = is_act;
                        }
                        fit.glm.n_obs_input = orig_nrows;
                        fit.glm.active_mask = full_mask;
                        fit.glm.separated_rows =
                            fit.glm.separated_rows.iter().map(|&r| aux_kept[r]).collect();
                        fit.glm.has_interior_omission =
                            fit.glm.has_interior_omission || aux_has_interior;
                    }
                }
            }
            Ok(multi)
        })
        .map_err(so_err_to_py)?;
    Ok(PyFixestMultiResult {
        inner: FixestMultiInner::NegBin(multi),
    })
}

fn parse_ri_scheme(
    scheme: &str,
    strata: Option<&Bound<'_, PyAny>>,
    perm_clusters: Option<&Bound<'_, PyAny>>,
) -> PyResult<RiPermutationScheme> {
    match scheme.to_ascii_lowercase().as_str() {
        "unrestricted" | "free" => {
            if strata.is_some() || perm_clusters.is_some() {
                return Err(PyValueError::new_err(
                    "scheme='unrestricted' does not accept `strata` or `perm_clusters`",
                ));
            }
            Ok(RiPermutationScheme::Unrestricted)
        }
        "within_strata" | "within-strata" | "strata" => {
            if perm_clusters.is_some() {
                return Err(PyValueError::new_err(
                    "scheme='within_strata' does not accept `perm_clusters`; use 'within_strata_and_cluster'",
                ));
            }
            let st_obj = strata
                .ok_or_else(|| PyValueError::new_err("scheme='within_strata' requires `strata`"))?;
            Ok(RiPermutationScheme::WithinStrata {
                strata: extract_usize_vec_no_bool(st_obj, "strata")?,
            })
        }
        "cluster" | "clustered" => {
            if strata.is_some() {
                return Err(PyValueError::new_err(
                    "scheme='cluster' does not accept `strata`; use 'within_strata_and_cluster'",
                ));
            }
            let cl_obj = perm_clusters.ok_or_else(|| {
                PyValueError::new_err("scheme='cluster' requires `perm_clusters`")
            })?;
            Ok(RiPermutationScheme::Cluster {
                clusters: extract_usize_vec_no_bool(cl_obj, "perm_clusters")?,
            })
        }
        "within_strata_and_cluster" | "within-strata-and-cluster" | "strata_cluster" => {
            let st_obj = strata.ok_or_else(|| {
                PyValueError::new_err("scheme='within_strata_and_cluster' requires `strata`")
            })?;
            let cl_obj = perm_clusters.ok_or_else(|| {
                PyValueError::new_err("scheme='within_strata_and_cluster' requires `perm_clusters`")
            })?;
            Ok(RiPermutationScheme::WithinStrataAndCluster {
                strata: extract_usize_vec_no_bool(st_obj, "strata")?,
                clusters: extract_usize_vec_no_bool(cl_obj, "perm_clusters")?,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid scheme `{other}` (expected 'unrestricted', 'within_strata', 'cluster', or 'within_strata_and_cluster')"
        ))),
    }
}

/// Fast $O(B \cdot n)$ FWL randomization inference (`ritest`) for multi-way HDFE linear models.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    fe_groups = None,
    target_col = 0,
    null_value = 0.0,
    n_reps = 999,
    seed = 0,
    scheme = "unrestricted",
    strata = None,
    perm_clusters = None,
    stat_kind = "t_stat",
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    weight_type = None,
    missing = "raise",
    drop_singletons = true,
    nested_fe_dof_adjust = true,
    hdfe_tol = 1e-10,
    hdfe_max_iter = 10000,
    alpha = 0.05,
    store_draws = false,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full RiTestConfig + HDFE panel permutation inference surface"
)]
fn ritest_feols<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    fe_groups: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] target_col: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] null_value: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_reps: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    scheme: &str,
    strata: Option<&Bound<'py, PyAny>>,
    perm_clusters: Option<&Bound<'py, PyAny>>,
    stat_kind: &str,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    hac_kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] small_sample_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] drop_singletons: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] nested_fe_dof_adjust: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdfe_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hdfe_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] store_draws: bool,
) -> PyResult<PyRiTestResult> {
    let yh = extract_array1_f64_no_bool(y, "y")?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let fe_owned = extract_fe_groups_opt_no_bool(fe_groups)?;
    let weights_vec = match weights {
        Some(w) => Some(
            extract_array1_f64_no_bool(w, "weights")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let cfg = RiTestConfig {
        target_col,
        null_value,
        n_reps,
        seed,
        scheme: parse_ri_scheme(scheme, strata, perm_clusters)?,
        stat_kind: parse_ri_stat_kind(stat_kind)?,
        vcov: parse_panel_vcov_no_bool(
            vcov,
            clusters,
            time_ids,
            hac_lags,
            hac_kernel,
            small_sample_correction,
            clip_psd,
        )?,
        weights: typed_weights,
        missing: parse_missing_policy(missing)?,
        drop_singletons,
        nested_fe_dof_adjust,
        hdfe_tol,
        hdfe_max_iter,
        alpha,
        store_draws,
    };
    let ys = yh.as_slice()?;
    let xm = xh.as_mat_ref()?;
    let res = py
        .detach(|| {
            let fe_refs: Vec<&[usize]> = fe_owned.iter().map(Vec::as_slice).collect();
            so_panel::ritest_feols(ys, xm, &fe_refs, &cfg)
        })
        .map_err(so_err_to_py)?;
    Ok(PyRiTestResult { inner: res })
}

/// Fast $O(B \cdot n)$ FWL randomization inference (`ritest`) for linear OLS / WLS models.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    target_col = 0,
    null_value = 0.0,
    n_reps = 999,
    seed = 0,
    scheme = "unrestricted",
    strata = None,
    perm_clusters = None,
    stat_kind = "t_stat",
    vcov = "homoskedastic",
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = true,
    clip_psd = true,
    weights = None,
    weight_type = None,
    missing = "raise",
    alpha = 0.05,
    store_draws = false,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full RiTestConfig + OLS/WLS permutation inference surface"
)]
fn ritest_ols<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] target_col: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] null_value: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_reps: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    scheme: &str,
    strata: Option<&Bound<'py, PyAny>>,
    perm_clusters: Option<&Bound<'py, PyAny>>,
    stat_kind: &str,
    vcov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    hac_kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] small_sample_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] store_draws: bool,
) -> PyResult<PyRiTestResult> {
    let yh = extract_array1_f64_no_bool(y, "y")?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let weights_vec = match weights {
        Some(w) => Some(
            extract_array1_f64_no_bool(w, "weights")?
                .as_slice()?
                .to_vec(),
        ),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let cfg = RiTestConfig {
        target_col,
        null_value,
        n_reps,
        seed,
        scheme: parse_ri_scheme(scheme, strata, perm_clusters)?,
        stat_kind: parse_ri_stat_kind(stat_kind)?,
        vcov: parse_panel_vcov_no_bool(
            vcov,
            clusters,
            time_ids,
            hac_lags,
            hac_kernel,
            small_sample_correction,
            clip_psd,
        )?,
        weights: typed_weights,
        missing: parse_missing_policy(missing)?,
        alpha,
        store_draws,
        ..RiTestConfig::default()
    };
    let ys = yh.as_slice()?;
    let xm = xh.as_mat_ref()?;
    let res = py
        .detach(|| so_panel::ritest_ols(ys, xm, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyRiTestResult { inner: res })
}

// ============================================================================
// Track 4 Slice 4A: Nonlinear GMM & Owen (2001) Empirical Likelihood
// ============================================================================

fn gmm_weighting_label(w: GmmWeighting) -> &'static str {
    match w {
        GmmWeighting::OneStep => "one_step",
        GmmWeighting::TwoStep => "two_step",
        GmmWeighting::Iterated { .. } => "iterated",
        GmmWeighting::Cue => "cue",
    }
}

fn parse_gmm_weighting(
    name: &str,
    iterated_max_iter: usize,
    iterated_tol: f64,
) -> PyResult<GmmWeighting> {
    match name.to_ascii_lowercase().as_str() {
        "one_step" | "one-step" | "1step" | "onestep" => Ok(GmmWeighting::OneStep),
        "two_step" | "two-step" | "2step" | "twostep" => Ok(GmmWeighting::TwoStep),
        "iterated" | "iterative" | "iter" => Ok(GmmWeighting::Iterated {
            max_iter: iterated_max_iter,
            tol: iterated_tol,
        }),
        "cue" | "continuous" | "continuously_updated" => Ok(GmmWeighting::Cue),
        other => Err(PyValueError::new_err(format!(
            "invalid GMM weighting `{other}` (expected 'one_step', 'two_step', 'iterated', or 'cue')"
        ))),
    }
}

fn parse_gmm_moment_cov(
    name: &str,
    clusters: Option<&Bound<'_, PyAny>>,
    newey_west_lags: Option<usize>,
) -> PyResult<GmmMomentCov> {
    match name.to_ascii_lowercase().as_str() {
        "hc0" | "white" | "iid" | "heteroskedastic" => Ok(GmmMomentCov::Hc0),
        "cluster" | "clustered" | "cl" => {
            let cl_obj = clusters.ok_or_else(|| {
                PyValueError::new_err("moment_cov='cluster' requires `clusters` array")
            })?;
            let cl = extract_usize_vec_no_bool(cl_obj, "clusters")?;
            Ok(GmmMomentCov::Cluster { clusters: cl })
        }
        "newey_west" | "newey-west" | "nw" | "hac" => Ok(GmmMomentCov::NeweyWest {
            bandwidth: newey_west_lags,
        }),
        other => Err(PyValueError::new_err(format!(
            "invalid GMM moment_cov `{other}` (expected 'hc0', 'cluster', or 'newey_west')"
        ))),
    }
}

fn extract_2d_or_1d_mat(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Mat<f64>> {
    if let Ok(a2) = Array2F64::extract(obj) {
        return Ok(a2.as_mat_ref()?.to_owned_mat());
    }
    if let Ok(a1) = Array1F64::extract(obj) {
        let s = a1.as_slice()?;
        return Ok(Mat::from_fn(s.len(), 1, |i, _| s[i]));
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a 1D or 2D float64 array-like"
    )))
}

/// Thread-safe Python callable adapter implementing [`GmmMomentFunction`].
struct PyGmmMomentAdapter {
    n_moments: usize,
    moments_fn: Py<PyAny>,
    jac_fn: Option<Py<PyAny>>,
}

impl GmmMomentFunction for PyGmmMomentAdapter {
    fn n_moments(&self) -> usize {
        self.n_moments
    }

    fn eval_moments(
        &self,
        data: MatRef<'_, f64>,
        theta: &[f64],
        g_out: &mut Mat<f64>,
    ) -> SoResult<()> {
        let n = data.nrows();
        let q = self.n_moments;
        if g_out.nrows() != n || g_out.ncols() != q {
            return Err(SoError::DimensionMismatch {
                context: "PyGmmMomentAdapter::eval_moments g_out".to_owned(),
                expected: n * q,
                actual: g_out.nrows() * g_out.ncols(),
            });
        }
        Python::attach(|py| -> SoResult<()> {
            let data_arr = mat_to_pyarray2(py, data)
                .map_err(|e| SoError::InvalidInput(format!("moments_fn data conversion: {e}")))?;
            let theta_arr = PyArray1::from_slice(py, theta);
            let res = self
                .moments_fn
                .bind(py)
                .call1((data_arr, theta_arr))
                .map_err(|e| SoError::InvalidInput(format!("moments_fn raised error: {e}")))?;
            if let Ok(a2) = Array2F64::extract(&res) {
                let mref = a2.as_mat_ref().map_err(|e| {
                    SoError::InvalidInput(format!("moments_fn output extraction: {e}"))
                })?;
                if mref.nrows() != n || mref.ncols() != q {
                    return Err(SoError::DimensionMismatch {
                        context: format!(
                            "moments_fn output shape (expected ({n}, {q}), got ({}, {}))",
                            mref.nrows(),
                            mref.ncols()
                        ),
                        expected: n * q,
                        actual: mref.nrows() * mref.ncols(),
                    });
                }
                for j in 0..q {
                    for i in 0..n {
                        let v = mref[(i, j)];
                        if !v.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "moments_fn returned non-finite value at ({i}, {j})"
                            )));
                        }
                        g_out[(i, j)] = v;
                    }
                }
                return Ok(());
            }
            if q == 1
                && let Ok(a1) = Array1F64::extract(&res)
            {
                let s = a1.as_slice().map_err(|e| {
                    SoError::InvalidInput(format!("moments_fn 1D output extraction: {e}"))
                })?;
                if s.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "moments_fn 1D output length".to_owned(),
                        expected: n,
                        actual: s.len(),
                    });
                }
                for (i, &v) in s.iter().enumerate() {
                    if !v.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "moments_fn returned non-finite value at ({i}, 0)"
                        )));
                    }
                    g_out[(i, 0)] = v;
                }
                return Ok(());
            }
            Err(SoError::InvalidInput(format!(
                "moments_fn must return a float64 array of shape ({n}, {q})"
            )))
        })
    }

    fn eval_moment_jacobians(
        &self,
        data: MatRef<'_, f64>,
        theta: &[f64],
        g_out: &mut Mat<f64>,
        g_jac_out: &mut [Mat<f64>],
    ) -> SoResult<()> {
        let Some(ref jf) = self.jac_fn else {
            // Fall back to scale-adaptive central finite differences
            let n = data.nrows();
            let q = self.n_moments;
            let p = theta.len();
            if g_jac_out.len() != p {
                return Err(SoError::DimensionMismatch {
                    context: "PyGmmMomentAdapter::eval_moment_jacobians g_jac_out".to_owned(),
                    expected: p,
                    actual: g_jac_out.len(),
                });
            }
            self.eval_moments(data, theta, g_out)?;
            let scale = f64::EPSILON.cbrt();
            let mut work = theta.to_vec();
            let mut g_plus = Mat::<f64>::zeros(n, q);
            let mut g_minus = Mat::<f64>::zeros(n, q);
            for (k, jac_k) in g_jac_out.iter_mut().enumerate() {
                let tk = theta[k];
                let hk = scale * tk.abs().max(1.0);
                let tp = tk + hk;
                let tm = tk - hk;
                let span = tp - tm;
                work[k] = tp;
                self.eval_moments(data, &work, &mut g_plus)?;
                work[k] = tm;
                self.eval_moments(data, &work, &mut g_minus)?;
                work[k] = tk;
                for m in 0..q {
                    for i in 0..n {
                        let d = (g_plus[(i, m)] - g_minus[(i, m)]) / span;
                        if !d.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "PyGmmMomentAdapter FD Jacobian non-finite at ({i}, {m}, {k})"
                            )));
                        }
                        jac_k[(i, m)] = d;
                    }
                }
            }
            return Ok(());
        };

        let n = data.nrows();
        let q = self.n_moments;
        let p = theta.len();
        if g_jac_out.len() != p {
            return Err(SoError::DimensionMismatch {
                context: "PyGmmMomentAdapter::eval_moment_jacobians g_jac_out".to_owned(),
                expected: p,
                actual: g_jac_out.len(),
            });
        }
        self.eval_moments(data, theta, g_out)?;
        Python::attach(|py| -> SoResult<()> {
            let data_arr = mat_to_pyarray2(py, data)
                .map_err(|e| SoError::InvalidInput(format!("jac_fn data conversion: {e}")))?;
            let theta_arr = PyArray1::from_slice(py, theta);
            let res = jf
                .bind(py)
                .call1((data_arr, theta_arr))
                .map_err(|e| SoError::InvalidInput(format!("jac_fn raised error: {e}")))?;
            let elems: Vec<Bound<'_, PyAny>> = res
                .try_iter()
                .map_err(|e| {
                    SoError::InvalidInput(format!(
                        "jac_fn must return a sequence or 3D array of shape (p={p}, n={n}, q={q}): {e}"
                    ))
                })?
                .collect::<PyResult<_>>()
                .map_err(|e| SoError::InvalidInput(format!("jac_fn iteration error: {e}")))?;
            if elems.len() != p {
                return Err(SoError::DimensionMismatch {
                    context: "jac_fn outer length (must equal n_params)".to_owned(),
                    expected: p,
                    actual: elems.len(),
                });
            }
            for (k, elem) in elems.iter().enumerate() {
                let a2 = Array2F64::extract(elem).map_err(|e| {
                    SoError::InvalidInput(format!("jac_fn[{k}] must be 2D float64 ({n}, {q}): {e}"))
                })?;
                let mref = a2
                    .as_mat_ref()
                    .map_err(|e| SoError::InvalidInput(format!("jac_fn[{k}] view error: {e}")))?;
                if mref.nrows() != n || mref.ncols() != q {
                    return Err(SoError::DimensionMismatch {
                        context: format!("jac_fn[{k}] shape"),
                        expected: n * q,
                        actual: mref.nrows() * mref.ncols(),
                    });
                }
                for m in 0..q {
                    for i in 0..n {
                        let v = mref[(i, m)];
                        if !v.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "jac_fn returned non-finite value at ({k}, {i}, {m})"
                            )));
                        }
                        g_jac_out[k][(i, m)] = v;
                    }
                }
            }
            Ok(())
        })
    }
}

/// Frozen Nonlinear GMM result handle returned by `fit_nonlinear_gmm`.
#[pyclass(
    frozen,
    mapping,
    name = "NonlinearGmmResult",
    module = "statoxide.panel"
)]
pub(crate) struct PyNonlinearGmmResult {
    inner: NonlinearGmmFit,
    func: Arc<PyGmmMomentAdapter>,
}

impl PyReadonlyMapping for PyNonlinearGmmResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("params", PyArray1::from_slice(py, &self.inner.params))?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item(
            "std_errors",
            PyArray1::from_slice(py, &self.inner.std_errors),
        )?;
        out.set_item("z_values", PyArray1::from_slice(py, &self.inner.z_values))?;
        out.set_item("p_values", PyArray1::from_slice(py, &self.inner.p_values))?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("objective_value", self.inner.objective_value)?;
        match &self.inner.j_test {
            Some(jt) => out.set_item("j_test", hypothesis_test_to_dict(py, jt.clone())?)?,
            None => out.set_item("j_test", py.None())?,
        }
        out.set_item(
            "mean_moments",
            PyArray1::from_slice(py, &self.inner.mean_moments),
        )?;
        out.set_item(
            "jacobian",
            mat_to_pyarray2(py, self.inner.jacobian.as_ref())?,
        )?;
        out.set_item(
            "moment_cov",
            mat_to_pyarray2(py, self.inner.moment_cov.as_ref())?,
        )?;
        out.set_item(
            "weight_matrix",
            mat_to_pyarray2(py, self.inner.weight_matrix.as_ref())?,
        )?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("n_moments", self.inner.n_moments)?;
        out.set_item("weighting", gmm_weighting_label(self.inner.weighting))?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("param_names", self.inner.param_names.clone())?;
        out.set_item("newey_west_lags", self.inner.newey_west_lags)?;
        Ok(out)
    }
}

#[pymethods]
impl PyNonlinearGmmResult {
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.params)
    }
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.std_errors)
    }
    #[getter]
    fn z_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.z_values)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.p_values)
    }
    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }
    #[getter]
    fn objective_value(&self) -> f64 {
        self.inner.objective_value
    }
    #[getter]
    fn j_test<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .j_test
            .as_ref()
            .map(|jt| hypothesis_test_to_dict(py, jt.clone()))
            .transpose()
    }
    #[getter]
    fn mean_moments<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.mean_moments)
    }
    #[getter]
    fn jacobian<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.jacobian.as_ref())
    }
    #[getter]
    fn moment_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.moment_cov.as_ref())
    }
    #[getter]
    fn weight_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.weight_matrix.as_ref())
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }
    #[getter]
    fn n_moments(&self) -> usize {
        self.inner.n_moments
    }
    #[getter]
    fn weighting(&self) -> &'static str {
        gmm_weighting_label(self.inner.weighting)
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names.clone()
    }
    #[getter]
    fn newey_west_lags(&self) -> Option<usize> {
        self.inner.newey_west_lags
    }

    /// Difference-in-Sargan / Eichenbaum-Hansen-Singleton C-test for suspect moment indices.
    #[pyo3(signature = (data, suspect_moment_indices, moments_fn = None, jac_fn = None))]
    fn c_test<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        suspect_moment_indices: &Bound<'py, PyAny>,
        moments_fn: Option<&Bound<'py, PyAny>>,
        jac_fn: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let data_mat = extract_2d_or_1d_mat(data, "data")?;
        let suspect = extract_usize_vec_no_bool(suspect_moment_indices, "suspect_moment_indices")?;
        let adapter = match moments_fn {
            Some(mf) => {
                if !mf.is_callable() {
                    return Err(PyTypeError::new_err("moments_fn must be callable"));
                }
                if let Some(jf) = jac_fn
                    && !jf.is_callable()
                {
                    return Err(PyTypeError::new_err("jac_fn must be callable"));
                }
                Arc::new(PyGmmMomentAdapter {
                    n_moments: self.inner.n_moments,
                    moments_fn: mf.clone().unbind(),
                    jac_fn: jac_fn.map(|j| j.clone().unbind()),
                })
            }
            None => Arc::clone(&self.func),
        };
        let inner = &self.inner;
        let ht = py
            .detach(|| inner.c_test(data_mat.as_ref(), adapter.as_ref(), &suspect))
            .map_err(so_err_to_py)?;
        hypothesis_test_to_dict(py, ht)
    }

    /// Export parameter estimates as a composable AutoInfer 2.0 `EstimateVec` aligned to `sample`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary())
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "NonlinearGmmResult(weighting='{}', n_obs={}, n_moments={}, n_params={}, converged={})",
            gmm_weighting_label(self.inner.weighting),
            self.inner.n_obs,
            self.inner.n_moments,
            self.inner.params.len(),
            self.inner.converged,
        )
    }
}

/// Fit Nonlinear GMM (`one_step`, `two_step`, `iterated`, or `cue`) with Python callable moments.
#[pyfunction]
#[pyo3(signature = (
    data,
    moments_fn,
    theta_init,
    n_moments = None,
    weighting = "two_step",
    moment_cov = "hc0",
    clusters = None,
    newey_west_lags = None,
    centered_moment_cov = false,
    efficient_vcov = true,
    init_weight = None,
    jac_fn = None,
    iterated_max_iter = 25,
    iterated_tol = 1e-7,
    max_iter = 400,
    tol = 1e-9,
    alpha = 0.05,
    param_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full NonlinearGmmConfig surface with weighting, moment_cov, and callbacks"
)]
fn fit_nonlinear_gmm<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    moments_fn: &Bound<'py, PyAny>,
    theta_init: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] n_moments: Option<usize>,
    weighting: &str,
    moment_cov: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] newey_west_lags: Option<usize>,
    #[pyo3(from_py_with = extract_strict_bool_py)] centered_moment_cov: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] efficient_vcov: bool,
    init_weight: Option<&Bound<'py, PyAny>>,
    jac_fn: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] iterated_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] iterated_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    param_names: Option<Vec<String>>,
) -> PyResult<PyNonlinearGmmResult> {
    if !moments_fn.is_callable() {
        return Err(PyTypeError::new_err("moments_fn must be callable"));
    }
    if let Some(jf) = jac_fn
        && !jf.is_callable()
    {
        return Err(PyTypeError::new_err("jac_fn must be callable"));
    }
    let data_mat = extract_2d_or_1d_mat(data, "data")?;
    let theta_h = extract_array1_f64_no_bool(theta_init, "theta_init")?;
    let theta_vec = theta_h.as_slice()?.to_vec();

    let q_inferred = match n_moments {
        Some(q) => q,
        None => {
            let probe_data = mat_to_pyarray2(py, data_mat.as_ref())?;
            let probe_theta = PyArray1::from_slice(py, &theta_vec);
            let probe_res = moments_fn.call1((probe_data, probe_theta))?;
            if let Ok(a2) = Array2F64::extract(&probe_res) {
                a2.as_mat_ref()?.ncols()
            } else if Array1F64::extract(&probe_res).is_ok() {
                1
            } else {
                return Err(PyTypeError::new_err(
                    "moments_fn must return a 1D or 2D float64 array of moments",
                ));
            }
        }
    };

    let init_w = match init_weight {
        Some(w) => Some(
            extract_design_2d_no_bool(w, "init_weight")?
                .as_mat_ref()?
                .to_owned_mat(),
        ),
        None => None,
    };

    let cfg = NonlinearGmmConfig {
        weighting: parse_gmm_weighting(weighting, iterated_max_iter, iterated_tol)?,
        moment_cov: parse_gmm_moment_cov(moment_cov, clusters, newey_west_lags)?,
        centered_moment_cov,
        efficient_vcov,
        init_weight: init_w,
        optim: OptimConfig {
            max_iter,
            grad_tol: tol,
            f_tol: tol * 1e-4,
            x_tol: tol * 1e-4,
        },
        alpha,
    };

    let adapter = Arc::new(PyGmmMomentAdapter {
        n_moments: q_inferred,
        moments_fn: moments_fn.clone().unbind(),
        jac_fn: jac_fn.map(|j| j.clone().unbind()),
    });

    let fit = py
        .detach(|| {
            NonlinearGmmModel::fit(
                data_mat.as_ref(),
                adapter.as_ref(),
                &theta_vec,
                &cfg,
                param_names.as_deref(),
            )
        })
        .map_err(so_err_to_py)?;

    Ok(PyNonlinearGmmResult {
        inner: fit,
        func: adapter,
    })
}

/// Frozen Owen (2001) Empirical Likelihood result handle.
#[pyclass(
    frozen,
    mapping,
    name = "EmpiricalLikelihoodResult",
    module = "statoxide.panel"
)]
pub(crate) struct PyEmpiricalLikelihoodResult {
    inner: EmpiricalLikelihoodResult,
}

impl PyReadonlyMapping for PyEmpiricalLikelihoodResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("neg_two_log_r", self.inner.neg_two_log_r)?;
        out.set_item("neg_two_log_r_bartlett", self.inner.neg_two_log_r_bartlett)?;
        out.set_item("bartlett_factor", self.inner.bartlett_factor)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("df", self.inner.df)?;
        out.set_item("lambda_", PyArray1::from_slice(py, &self.inner.lambda))?;
        out.set_item("weights", PyArray1::from_slice(py, &self.inner.weights))?;
        out.set_item("in_convex_hull", self.inner.in_convex_hull)?;
        out.set_item("moment_residual", self.inner.moment_residual)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("converged", self.inner.converged)?;
        Ok(out)
    }
}

#[pymethods]
impl PyEmpiricalLikelihoodResult {
    #[getter]
    fn neg_two_log_r(&self) -> f64 {
        self.inner.neg_two_log_r
    }
    #[getter]
    fn neg_two_log_r_bartlett(&self) -> Option<f64> {
        self.inner.neg_two_log_r_bartlett
    }
    #[getter]
    fn bartlett_factor(&self) -> Option<f64> {
        self.inner.bartlett_factor
    }
    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }
    #[getter]
    fn df(&self) -> usize {
        self.inner.df
    }
    #[getter]
    fn lambda_<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.lambda)
    }
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.weights)
    }
    #[getter]
    fn in_convex_hull(&self) -> bool {
        self.inner.in_convex_hull
    }
    #[getter]
    fn moment_residual(&self) -> f64 {
        self.inner.moment_residual
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __repr__(&self) -> String {
        format!(
            "EmpiricalLikelihoodResult(neg_two_log_r={:.6}, p_value={:.6}, df={}, in_convex_hull={}, converged={})",
            self.inner.neg_two_log_r,
            self.inner.p_value,
            self.inner.df,
            self.inner.in_convex_hull,
            self.inner.converged,
        )
    }
}

/// Frozen 1D profile Empirical Likelihood confidence interval handle returned by `el_mean_ci`.
#[pyclass(frozen, mapping, name = "ElCiResult", module = "statoxide.panel")]
pub(crate) struct PyElCiResult {
    inner: ConfInt,
    bartlett: bool,
}

impl PyReadonlyMapping for PyElCiResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("lower", self.inner.lower)?;
        out.set_item("upper", self.inner.upper)?;
        out.set_item("level", self.inner.level)?;
        out.set_item("bartlett", self.bartlett)?;
        Ok(out)
    }
}

#[pymethods]
impl PyElCiResult {
    #[getter]
    fn lower(&self) -> f64 {
        self.inner.lower
    }
    #[getter]
    fn upper(&self) -> f64 {
        self.inner.upper
    }
    #[getter]
    fn level(&self) -> f64 {
        self.inner.level
    }
    #[getter]
    fn bartlett(&self) -> bool {
        self.bartlett
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __repr__(&self) -> String {
        format!(
            "ElCiResult(lower={:.6}, upper={:.6}, level={:.4}, bartlett={})",
            self.inner.lower, self.inner.upper, self.inner.level, self.bartlett,
        )
    }
}

/// Evaluate Owen (2001) Empirical Likelihood for an `n x q` estimating-equation matrix `g`.
#[pyfunction]
#[pyo3(signature = (g, max_iter = 100, tol = 1e-11, bartlett = false))]
fn empirical_likelihood_estimating_eq<'py>(
    py: Python<'py>,
    g: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] bartlett: bool,
) -> PyResult<PyEmpiricalLikelihoodResult> {
    let g_mat = extract_2d_or_1d_mat(g, "g")?;
    let cfg = ElConfig {
        max_iter,
        tol,
        bartlett,
    };
    let res = py
        .detach(|| core_el_estimating_eq(g_mat.as_ref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyEmpiricalLikelihoodResult { inner: res })
}

/// Evaluate Owen (2001) Empirical Likelihood for multivariate mean hypothesis `E[X] = mu0`.
#[pyfunction]
#[pyo3(signature = (x, mu0, max_iter = 100, tol = 1e-11, bartlett = false))]
fn empirical_likelihood_mean<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    mu0: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] bartlett: bool,
) -> PyResult<PyEmpiricalLikelihoodResult> {
    let x_mat = extract_2d_or_1d_mat(x, "x")?;
    let mu_h = extract_array1_f64_no_bool(mu0, "mu0")?;
    let mu_s = mu_h.as_slice()?;
    let cfg = ElConfig {
        max_iter,
        tol,
        bartlett,
    };
    let res = py
        .detach(|| core_el_mean(x_mat.as_ref(), mu_s, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyEmpiricalLikelihoodResult { inner: res })
}

/// Evaluate Owen (2001) Empirical Likelihood for a univariate sample mean hypothesis `E[X] = mu0`.
#[pyfunction]
#[pyo3(signature = (x, mu0, max_iter = 100, tol = 1e-11, bartlett = false))]
fn empirical_likelihood_mean_1d<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] mu0: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] bartlett: bool,
) -> PyResult<PyEmpiricalLikelihoodResult> {
    let xh = extract_array1_f64_no_bool(x, "x")?;
    let xs = xh.as_slice()?;
    let cfg = ElConfig {
        max_iter,
        tol,
        bartlett,
    };
    let res = py
        .detach(|| core_el_mean_1d(xs, mu0, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyEmpiricalLikelihoodResult { inner: res })
}

/// Exact 1D profile Empirical Likelihood `(1 - alpha)` confidence interval for the population mean.
#[pyfunction]
#[pyo3(signature = (x, alpha = 0.05, bartlett = false))]
fn el_mean_ci<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] bartlett: bool,
) -> PyResult<PyElCiResult> {
    let xh = extract_array1_f64_no_bool(x, "x")?;
    let xs = xh.as_slice()?;
    let ci = py
        .detach(|| core_el_mean_ci(xs, alpha, bartlett))
        .map_err(so_err_to_py)?;
    Ok(PyElCiResult {
        inner: ci,
        bartlett,
    })
}

// ============================================================================
// Submodule registration
// ============================================================================

/// Register the `panel` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "panel")?;
    // Panel linear & dynamic GMM
    sub.add_class::<PyPreparedFeOls>()?;
    sub.add_class::<PyFeOlsResult>()?;
    sub.add_class::<PyFeGlmResult>()?;
    sub.add_class::<PyFeNegBinResult>()?;
    sub.add_class::<PyFixestMultiResult>()?;
    sub.add_class::<PyRiTestResult>()?;
    sub.add_class::<PyIvResult>()?;
    sub.add_class::<PyNonlinearGmmResult>()?;
    sub.add_class::<PyEmpiricalLikelihoodResult>()?;
    sub.add_class::<PyElCiResult>()?;
    // Track 5C: Frozen rich handles for legacy panel & causal econometrics endpoints
    sub.add_class::<PyRandomEffectsResult>()?;
    sub.add_class::<PyPanelLinearResult>()?;
    sub.add_class::<PyDynamicPanelGmmResult>()?;
    sub.add_class::<PySystemRegressionResult>()?;
    sub.add_class::<PyFamaMacBethResult>()?;
    sub.add_class::<PyCallawaySantAnnaResult>()?;
    sub.add_class::<PyEventStudyResult>()?;
    sub.add_class::<PyHonestDidResult>()?;
    sub.add_class::<PySyntheticControlResult>()?;
    sub.add_class::<PyRddResult>()?;
    sub.add_class::<PyRddDensityTestResult>()?;
    sub.add_function(wrap_pyfunction!(fit_fe_ols, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fe_ols_multi, &sub)?)?;
    sub.add_function(wrap_pyfunction!(prepare_fe_ols, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fe_ols_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fe_glm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fe_glm_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fe_poisson, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fe_poisson_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fe_negbin, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fe_negbin_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_feols_multi, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_feglm_multi, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fepois_multi, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fenegbin_multi, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ritest_feols, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ritest_ols, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_random_effects, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_first_difference, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_between, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_pooled_ols, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hausman_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(pesaran_cd_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dynamic_panel_gmm, &sub)?)?;
    // Instrumental variables
    sub.add_function(wrap_pyfunction!(fit_iv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_iv_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(iv_c_statistic, &sub)?)?;
    sub.add_function(wrap_pyfunction!(iv_endogeneity_c_statistic, &sub)?)?;
    // Multi-equation systems & asset pricing
    sub.add_function(wrap_pyfunction!(fit_sur, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_three_sls, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fama_macbeth, &sub)?)?;
    // Staggered DiD & HonestDiD
    sub.add_function(wrap_pyfunction!(fit_callaway_santanna, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sun_abraham, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_borusyak_imputation, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_event_study, &sub)?)?;
    sub.add_function(wrap_pyfunction!(honest_did_sensitivity, &sub)?)?;
    // Synthetic control & SDID
    sub.add_function(wrap_pyfunction!(fit_synthetic_control, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_synthetic_did, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_augmented_synth, &sub)?)?;
    // Regression discontinuity design
    sub.add_function(wrap_pyfunction!(fit_rdd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rdd_density_test, &sub)?)?;
    // Nonlinear GMM & Empirical Likelihood (Track 4 Slice 4A)
    sub.add_function(wrap_pyfunction!(fit_nonlinear_gmm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(empirical_likelihood_estimating_eq, &sub)?)?;
    sub.add_function(wrap_pyfunction!(empirical_likelihood_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(empirical_likelihood_mean_1d, &sub)?)?;
    sub.add_function(wrap_pyfunction!(el_mean_ci, &sub)?)?;

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.panel", &sub)?;
    Ok(())
}
