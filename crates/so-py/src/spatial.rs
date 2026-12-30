//! Python bindings (`statoxide.spatial`) for `so-spatial`.
//!
//! Exposes CSR spatial weights (`SpatialWeights`), log-determinant engines
//! (`spatial_log_det`), global and local ESDA (`moran_i`, `local_moran_lisa`,
//! `bivariate_moran`, `geary_c`, `getis_ord_g`, `getis_ord_gi_star`, `join_counts`),
//! spatial econometrics (`spatial_lm_tests`, `fit_slx`, `fit_sar`, `fit_sdm`,
//! `fit_sem`, `fit_sarar`, `fit_spatial_gm` and formula variants, LeSage–Pace impacts,
//! AutoInfer 2.0 `to_estimate_vec`), spatial heterogeneity (`fit_gwr`, `fit_mgwr`,
//! and formula variants), geostatistics (`empirical_variogram`, `fit_variogram`,
//! `fit_ordinary_kriging`, `fit_universal_kriging` with exact Dubrule LOO-CV),
//! and 2D triangular-mesh FEM SPDE Matérn GMRF inference (`TriangularMesh2d`,
//! `fit_fem_spde`).
//!
//! All 27 handle classes are frozen rich handles implementing Python read-only
//! `collections.abc.Mapping` semantics (`PyReadonlyMapping`) alongside `.to_dict()`,
//! with native compute executed with the GIL released (`py.detach`).

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyIterator, PyList, PyString};
use so_core::{Alternative, FitDiagnostics, MissingPolicy, SummaryTable, TabularFit};
use so_linalg::SparseCsc;
use so_spatial::{
    Contiguity, CsrEnvelopeConfig, CsrEnvelopeResult, CsrEnvelopeSummary, CsrProcessKind,
    EdgeCorrection, EmpiricalVariogram, EsdaConfig, FemSpdeMatern, GearyResult, GetisOrdGResult,
    GetisOrdLocalResult, GwrConfig, GwrCriterion, GwrFit, GwrKernel, GwrModel, GwrSigmaMode,
    IslandPolicy, JoinCountStat, JoinCountsResult, JoinSampling, KnnSymmetry, KrigingLooCv,
    KrigingPrediction, LisaConfig, LisaQuadrant, LisaResult, LogDetMethod, LogDetResult,
    MgwrConfig, MgwrConvergence, MgwrFit, MgwrModel, MoranResult, OrdinaryKriging,
    PairCorrelationResult, RectWindow, RipleyKResult, RipleyLResult, SarFit, SarModel, SararFit,
    SararModel, SdmFit, SdmModel, SemFit, SemModel, SlxFit, SlxModel, SpatialGmConfig,
    SpatialGmFit, SpatialGmMethod, SpatialGmModel, SpatialImpactRow, SpatialImpacts,
    SpatialLmTests, SpatialMlConfig, SpatialWeights, SpdePosterior, TriangularMesh2d,
    UniversalKriging, VarianceAssumption, VariogramEstimator, VariogramFit, VariogramModelKind,
    WeightStyle, bivariate_moran as core_bivariate_moran, csr_envelope as core_csr_envelope,
    empirical_variogram as core_empirical_variogram, fit_variogram as core_fit_variogram,
    geary_c as core_geary_c, getis_ord_g as core_getis_ord_g,
    getis_ord_gi_star as core_getis_ord_gi_star, join_counts as core_join_counts,
    local_moran_lisa as core_local_moran_lisa, moran_i as core_moran_i,
    pair_correlation_g as core_pair_correlation_g, ripley_k as core_ripley_k,
    ripley_l as core_ripley_l, spatial_lm_tests as core_spatial_lm_tests,
    spatial_log_det as core_spatial_log_det,
};

use crate::arrow_bridge::extract_table;
use crate::infer::{PyEstimateVec, PySample};
use crate::numpy_bridge::{
    extract_bool_vec, mat_to_pyarray2, vec_bool_to_pyarray1, vec_f64_to_pyarray1,
    vec_usize_to_pyarray1,
};
use crate::result_common::{
    PyReadonlyMapping, PyRichFit, PySummaryTable, extract_array1_f64_no_bool,
    extract_design_2d_no_bool, extract_f64_no_bool_py, extract_f64_vec_no_bool,
    extract_opt_f64_no_bool_py, extract_opt_usize_no_bool_py, extract_strict_bool_py,
    extract_u64_no_bool_py, extract_usize_no_bool_py, extract_usize_vec_no_bool, mapping_contains,
    mapping_get, mapping_getitem, mapping_items, mapping_iter, mapping_keys, mapping_len,
    mapping_values, parse_missing_policy, reject_bool_sequence,
};
use crate::{conf_int_to_dict, conf_ints_to_pylist, hypothesis_test_to_dict, so_err_to_py};

// ============================================================================
// Enum & argument parsing helpers
// ============================================================================

fn parse_contiguity(name: &str) -> PyResult<Contiguity> {
    match name.to_ascii_lowercase().as_str() {
        "rook" => Ok(Contiguity::Rook),
        "queen" => Ok(Contiguity::Queen),
        other => Err(PyValueError::new_err(format!(
            "invalid contiguity `{other}` (expected 'rook' or 'queen')"
        ))),
    }
}

fn parse_knn_symmetry(name: &str) -> PyResult<KnnSymmetry> {
    match name.to_ascii_lowercase().as_str() {
        "none" => Ok(KnnSymmetry::None),
        "mutual" => Ok(KnnSymmetry::Mutual),
        "union" => Ok(KnnSymmetry::Union),
        other => Err(PyValueError::new_err(format!(
            "invalid knn symmetry `{other}` (expected 'none', 'mutual', or 'union')"
        ))),
    }
}

fn parse_weight_style(name: &str) -> PyResult<WeightStyle> {
    match name.to_ascii_lowercase().as_str() {
        "binary" | "b" => Ok(WeightStyle::Binary),
        "row" | "w" => Ok(WeightStyle::Row),
        "global" | "c" => Ok(WeightStyle::Global),
        "variance_stabilizing" | "variance-stabilizing" | "s" | "v" => {
            Ok(WeightStyle::VarianceStabilizing)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid weight style `{other}` (expected 'binary', 'row', 'global', or 'variance_stabilizing')"
        ))),
    }
}

fn weight_style_str(style: WeightStyle) -> &'static str {
    match style {
        WeightStyle::Binary => "binary",
        WeightStyle::Row => "row",
        WeightStyle::Global => "global",
        WeightStyle::VarianceStabilizing => "variance_stabilizing",
    }
}

fn parse_island_policy(name: &str) -> PyResult<IslandPolicy> {
    match name.to_ascii_lowercase().as_str() {
        "error" => Ok(IslandPolicy::Error),
        "allow_zero" | "allow-zero" | "zero" => Ok(IslandPolicy::AllowZero),
        other => Err(PyValueError::new_err(format!(
            "invalid island_policy `{other}` (expected 'error' or 'allow_zero')"
        ))),
    }
}

fn island_policy_str(policy: IslandPolicy) -> &'static str {
    match policy {
        IslandPolicy::Error => "error",
        IslandPolicy::AllowZero => "allow_zero",
    }
}

fn parse_log_det_method(
    name: &str,
    order: Option<usize>,
    n_probes: Option<usize>,
    seed: u64,
) -> PyResult<LogDetMethod> {
    match name.to_ascii_lowercase().as_str() {
        "auto" => Ok(LogDetMethod::Auto),
        "exact_sparse_sym" | "exact-sparse-sym" => Ok(LogDetMethod::ExactSparseSym),
        "exact_dense_eig" | "exact-dense-eig" => Ok(LogDetMethod::ExactDenseEig),
        "chebyshev" => Ok(LogDetMethod::Chebyshev {
            order: order.unwrap_or(5),
            n_probes: n_probes.unwrap_or(64),
            seed,
        }),
        "barry_pace_mc" | "barry-pace-mc" | "mc" => Ok(LogDetMethod::BarryPaceMc {
            n_probes: n_probes.unwrap_or(30),
            order: order.unwrap_or(30),
            seed,
        }),
        "exact_sparse_lu" | "exact-sparse-lu" => Ok(LogDetMethod::ExactSparseLu),
        other => Err(PyValueError::new_err(format!(
            "invalid log_det method `{other}` (expected 'auto', 'exact_sparse_sym', 'exact_dense_eig', 'chebyshev', 'barry_pace_mc', or 'exact_sparse_lu')"
        ))),
    }
}

fn log_det_method_str(method: LogDetMethod) -> &'static str {
    match method {
        LogDetMethod::Auto => "auto",
        LogDetMethod::ExactSparseSym => "exact_sparse_sym",
        LogDetMethod::ExactDenseEig => "exact_dense_eig",
        LogDetMethod::Chebyshev { .. } => "chebyshev",
        LogDetMethod::BarryPaceMc { .. } => "barry_pace_mc",
        LogDetMethod::ExactSparseLu => "exact_sparse_lu",
    }
}

fn parse_variance_assumption(name: &str) -> PyResult<VarianceAssumption> {
    match name.to_ascii_lowercase().as_str() {
        "randomization" => Ok(VarianceAssumption::Randomization),
        "normality" => Ok(VarianceAssumption::Normality),
        other => Err(PyValueError::new_err(format!(
            "invalid assumption `{other}` (expected 'randomization' or 'normality')"
        ))),
    }
}

fn variance_assumption_str(assumption: VarianceAssumption) -> &'static str {
    match assumption {
        VarianceAssumption::Randomization => "randomization",
        VarianceAssumption::Normality => "normality",
    }
}

fn parse_alternative(name: &str) -> PyResult<Alternative> {
    match name.to_ascii_lowercase().as_str() {
        "two-sided" | "two_sided" | "two.sided" => Ok(Alternative::TwoSided),
        "less" => Ok(Alternative::Less),
        "greater" => Ok(Alternative::Greater),
        other => Err(PyValueError::new_err(format!(
            "invalid alternative `{other}` (expected 'two-sided', 'less', or 'greater')"
        ))),
    }
}

fn parse_join_sampling(name: &str) -> PyResult<JoinSampling> {
    match name.to_ascii_lowercase().as_str() {
        "free" => Ok(JoinSampling::Free),
        "non_free" | "non-free" | "nonfree" => Ok(JoinSampling::NonFree),
        other => Err(PyValueError::new_err(format!(
            "invalid sampling `{other}` (expected 'free' or 'non_free')"
        ))),
    }
}

fn join_sampling_str(sampling: JoinSampling) -> &'static str {
    match sampling {
        JoinSampling::Free => "free",
        JoinSampling::NonFree => "non_free",
    }
}

fn lisa_quadrant_str(q: LisaQuadrant) -> &'static str {
    match q {
        LisaQuadrant::HH => "hh",
        LisaQuadrant::LH => "lh",
        LisaQuadrant::LL => "ll",
        LisaQuadrant::HL => "hl",
        LisaQuadrant::Island => "island",
    }
}

fn parse_spatial_gm_method(name: &str) -> PyResult<SpatialGmMethod> {
    match name.to_ascii_lowercase().as_str() {
        "lag_2sls" | "lag-2sls" | "2sls" | "stsls" => Ok(SpatialGmMethod::Lag2Sls),
        "error_gm" | "error-gm" => Ok(SpatialGmMethod::ErrorGm),
        "error_gm_het" | "error-gm-het" => Ok(SpatialGmMethod::ErrorGmHet),
        "combo_gstsls" | "combo-gstsls" | "gstsls" => Ok(SpatialGmMethod::ComboGstsls),
        other => Err(PyValueError::new_err(format!(
            "invalid spatial GM method `{other}` (expected 'lag_2sls', 'error_gm', 'error_gm_het', or 'combo_gstsls')"
        ))),
    }
}

fn spatial_gm_method_str(method: SpatialGmMethod) -> &'static str {
    match method {
        SpatialGmMethod::Lag2Sls => "lag_2sls",
        SpatialGmMethod::ErrorGm => "error_gm",
        SpatialGmMethod::ErrorGmHet => "error_gm_het",
        SpatialGmMethod::ComboGstsls => "combo_gstsls",
    }
}

fn parse_gwr_kernel(name: &str) -> PyResult<GwrKernel> {
    match name.to_ascii_lowercase().as_str() {
        "gaussian" => Ok(GwrKernel::Gaussian),
        "exponential" => Ok(GwrKernel::Exponential),
        "bisquare" => Ok(GwrKernel::Bisquare),
        "tricube" => Ok(GwrKernel::Tricube),
        other => Err(PyValueError::new_err(format!(
            "invalid GWR kernel `{other}` (expected 'gaussian', 'exponential', 'bisquare', or 'tricube')"
        ))),
    }
}

fn gwr_kernel_str(kernel: GwrKernel) -> &'static str {
    match kernel {
        GwrKernel::Gaussian => "gaussian",
        GwrKernel::Exponential => "exponential",
        GwrKernel::Bisquare => "bisquare",
        GwrKernel::Tricube => "tricube",
    }
}

fn parse_gwr_criterion(name: &str) -> PyResult<GwrCriterion> {
    match name.to_ascii_lowercase().as_str() {
        "aicc" => Ok(GwrCriterion::Aicc),
        "cv" => Ok(GwrCriterion::Cv),
        other => Err(PyValueError::new_err(format!(
            "invalid GWR criterion `{other}` (expected 'aicc' or 'cv')"
        ))),
    }
}

fn gwr_criterion_str(criterion: GwrCriterion) -> &'static str {
    match criterion {
        GwrCriterion::Aicc => "aicc",
        GwrCriterion::Cv => "cv",
    }
}

fn parse_gwr_sigma_mode(name: &str) -> PyResult<GwrSigmaMode> {
    match name.to_ascii_lowercase().as_str() {
        "normalized_trace" | "normalized-trace" => Ok(GwrSigmaMode::NormalizedTrace),
        "simple_trace" | "simple-trace" => Ok(GwrSigmaMode::SimpleTrace),
        other => Err(PyValueError::new_err(format!(
            "invalid sigma_mode `{other}` (expected 'normalized_trace' or 'simple_trace')"
        ))),
    }
}

fn parse_mgwr_convergence(name: &str) -> PyResult<MgwrConvergence> {
    match name.to_ascii_lowercase().as_str() {
        "soc_f" | "soc-f" => Ok(MgwrConvergence::SocF),
        "soc_rss" | "soc-rss" => Ok(MgwrConvergence::SocRss),
        other => Err(PyValueError::new_err(format!(
            "invalid convergence `{other}` (expected 'soc_f' or 'soc_rss')"
        ))),
    }
}

fn parse_variogram_estimator(name: &str) -> PyResult<VariogramEstimator> {
    match name.to_ascii_lowercase().as_str() {
        "matheron" => Ok(VariogramEstimator::Matheron),
        "cressie_hawkins" | "cressie-hawkins" => Ok(VariogramEstimator::CressieHawkins),
        other => Err(PyValueError::new_err(format!(
            "invalid variogram estimator `{other}` (expected 'matheron' or 'cressie_hawkins')"
        ))),
    }
}

fn variogram_estimator_str(est: VariogramEstimator) -> &'static str {
    match est {
        VariogramEstimator::Matheron => "matheron",
        VariogramEstimator::CressieHawkins => "cressie_hawkins",
    }
}

fn parse_variogram_model_kind(name: &str, nu: f64) -> PyResult<VariogramModelKind> {
    match name.to_ascii_lowercase().as_str() {
        "spherical" | "sph" => Ok(VariogramModelKind::Spherical),
        "exponential" | "exp" => Ok(VariogramModelKind::Exponential),
        "gaussian" | "gau" => Ok(VariogramModelKind::Gaussian),
        "matern" | "mat" => Ok(VariogramModelKind::Matern { nu }),
        other => Err(PyValueError::new_err(format!(
            "invalid variogram model `{other}` (expected 'spherical', 'exponential', 'gaussian', or 'matern')"
        ))),
    }
}

fn variogram_model_str(kind: VariogramModelKind) -> &'static str {
    match kind {
        VariogramModelKind::Spherical => "spherical",
        VariogramModelKind::Exponential => "exponential",
        VariogramModelKind::Gaussian => "gaussian",
        VariogramModelKind::Matern { .. } => "matern",
    }
}

fn variogram_model_nu(kind: VariogramModelKind) -> Option<f64> {
    match kind {
        VariogramModelKind::Matern { nu } => Some(nu),
        _ => None,
    }
}

// ============================================================================
// Geometry & sparse marshaling helpers
// ============================================================================

fn extract_points_2d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<[f64; 2]>> {
    let mat_holder = extract_design_2d_no_bool(obj, name)?;
    let mat = mat_holder.as_mat_ref()?;
    if mat.ncols() != 2 {
        return Err(PyValueError::new_err(format!(
            "`{name}` must have shape (n, 2), got ({}, {})",
            mat.nrows(),
            mat.ncols()
        )));
    }
    let mut out = Vec::with_capacity(mat.nrows());
    for i in 0..mat.nrows() {
        out.push([mat[(i, 0)], mat[(i, 1)]]);
    }
    Ok(out)
}

fn extract_point_2d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; 2]> {
    let v = extract_f64_vec_no_bool(obj, name)?;
    if v.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "`{name}` must have length 2, got {}",
            v.len()
        )));
    }
    Ok([v[0], v[1]])
}

fn extract_polygon_rings(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<[f64; 2]>>> {
    reject_bool_sequence(obj, "rings")?;
    if obj.is_instance_of::<PyDict>()
        || obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
    {
        return Err(PyTypeError::new_err(
            "`rings` must be a sequence of polygon vertex arrays of shape (m, 2)",
        ));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err("`rings` must be a sequence of polygon vertex arrays of shape (m, 2)")
    })?;
    let mut rings = Vec::new();
    for (idx, item) in iter.enumerate() {
        let elem = item?;
        rings.push(extract_points_2d(&elem, &format!("rings[{idx}]"))?);
    }
    Ok(rings)
}

fn extract_triangles(obj: &Bound<'_, PyAny>) -> PyResult<Vec<[usize; 3]>> {
    reject_bool_sequence(obj, "triangles")?;
    if obj.is_instance_of::<PyDict>()
        || obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
    {
        return Err(PyTypeError::new_err(
            "`triangles` must be a (m, 3) non-negative integer array or sequence of 3-tuples",
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i64>>() {
        let shape = arr.shape();
        if shape[1] != 3 {
            return Err(PyValueError::new_err(format!(
                "`triangles` must have shape (m, 3), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let view = arr.as_array();
        let mut out = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            let mut tri = [0usize; 3];
            for c in 0..3 {
                let v = view[(i, c)];
                tri[c] = usize::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!(
                        "`triangles` requires non-negative integer indices, got {v}"
                    ))
                })?;
            }
            out.push(tri);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i32>>() {
        let shape = arr.shape();
        if shape[1] != 3 {
            return Err(PyValueError::new_err(format!(
                "`triangles` must have shape (m, 3), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let view = arr.as_array();
        let mut out = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            let mut tri = [0usize; 3];
            for c in 0..3 {
                let v = view[(i, c)];
                tri[c] = usize::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!(
                        "`triangles` requires non-negative integer indices, got {v}"
                    ))
                })?;
            }
            out.push(tri);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, usize>>() {
        let shape = arr.shape();
        if shape[1] != 3 {
            return Err(PyValueError::new_err(format!(
                "`triangles` must have shape (m, 3), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let view = arr.as_array();
        let mut out = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            out.push([view[(i, 0)], view[(i, 1)], view[(i, 2)]]);
        }
        return Ok(out);
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "`triangles` must be a (m, 3) non-negative integer array or sequence of 3-tuples",
        )
    })?;
    let mut out = Vec::new();
    for (idx, item) in iter.enumerate() {
        let elem = item?;
        let row = extract_usize_vec_no_bool(&elem, &format!("triangles[{idx}]"))?;
        if row.len() != 3 {
            return Err(PyValueError::new_err(format!(
                "`triangles[{idx}]` must have length 3, got {}",
                row.len()
            )));
        }
        out.push([row[0], row[1], row[2]]);
    }
    Ok(out)
}

fn extract_bounds_pair(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<(f64, f64)> {
    let v = extract_f64_vec_no_bool(obj, name)?;
    if v.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "`{name}` must be a (min, max) pair of length 2, got {}",
            v.len()
        )));
    }
    Ok((v[0], v[1]))
}

fn points_2d_to_pyarray2<'py>(
    py: Python<'py>,
    pts: &[[f64; 2]],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = pts.len();
    let mut flat = Vec::with_capacity(n * 2);
    for p in pts {
        flat.push(p[0]);
        flat.push(p[1]);
    }
    PyArray1::from_vec(py, flat).reshape([n, 2])
}

fn triangles_to_pyarray2<'py>(
    py: Python<'py>,
    tris: &[[usize; 3]],
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let m = tris.len();
    let mut flat = Vec::with_capacity(m * 3);
    for t in tris {
        for &idx in t {
            let v = i64::try_from(idx).map_err(|_| {
                PyValueError::new_err(format!("vertex index {idx} exceeds i64::MAX"))
            })?;
            flat.push(v);
        }
    }
    PyArray1::from_vec(py, flat).reshape([m, 3])
}

fn sparse_csc_to_dict<'py>(py: Python<'py>, csc: &SparseCsc) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("nrows", csc.nrows())?;
    out.set_item("ncols", csc.ncols())?;
    out.set_item("nnz", csc.nnz())?;
    out.set_item(
        "col_ptr",
        vec_usize_to_pyarray1(py, csc.col_ptr().to_vec())?,
    )?;
    out.set_item(
        "row_idx",
        vec_usize_to_pyarray1(py, csc.row_idx().to_vec())?,
    )?;
    out.set_item("values", vec_f64_to_pyarray1(py, csc.values().to_vec()))?;
    Ok(out)
}

fn join_count_stat_to_dict<'py>(
    py: Python<'py>,
    stat: JoinCountStat,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("observed", stat.observed)?;
    out.set_item("expected", stat.expected)?;
    out.set_item("variance", stat.variance)?;
    out.set_item("z_score", stat.z_score)?;
    out.set_item("p_value", stat.p_value)?;
    out.set_item("p_perm", stat.p_perm)?;
    Ok(out)
}

fn impact_row_to_dict<'py>(
    py: Python<'py>,
    row: &SpatialImpactRow,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("name", &row.name)?;
    out.set_item("direct", row.direct)?;
    out.set_item("direct_se", row.direct_se)?;
    out.set_item("direct_z", row.direct_z)?;
    out.set_item("direct_p", row.direct_p)?;
    out.set_item("direct_ci", conf_int_to_dict(py, row.direct_ci)?)?;
    out.set_item("indirect", row.indirect)?;
    out.set_item("indirect_se", row.indirect_se)?;
    out.set_item("indirect_z", row.indirect_z)?;
    out.set_item("indirect_p", row.indirect_p)?;
    out.set_item("indirect_ci", conf_int_to_dict(py, row.indirect_ci)?)?;
    out.set_item("total", row.total)?;
    out.set_item("total_se", row.total_se)?;
    out.set_item("total_z", row.total_z)?;
    out.set_item("total_p", row.total_p)?;
    out.set_item("total_ci", conf_int_to_dict(py, row.total_ci)?)?;
    Ok(out)
}

#[allow(
    clippy::too_many_arguments,
    reason = "builds full SpatialMlConfig from Python keyword arguments"
)]
fn build_spatial_ml_config(
    log_det: &str,
    log_det_order: Option<usize>,
    log_det_probes: Option<usize>,
    tol: f64,
    max_iter: usize,
    alpha: f64,
    hutchinson_probes: usize,
    seed: u64,
    col_names: Option<Vec<String>>,
) -> PyResult<SpatialMlConfig> {
    let method = parse_log_det_method(log_det, log_det_order, log_det_probes, seed)?;
    let cfg = SpatialMlConfig {
        log_det: method,
        tol,
        max_iter,
        alpha,
        hutchinson_probes,
        seed,
        col_names,
    };
    cfg.validate().map_err(so_err_to_py)?;
    Ok(cfg)
}

// ============================================================================
// 1. SpatialWeights
// ============================================================================

const SPATIAL_WEIGHTS_KEYS: &[&str] = &[
    "n",
    "nnz",
    "n_eff",
    "row_ptr",
    "col_idx",
    "weights",
    "row_sums",
    "col_sums",
    "s0",
    "s1",
    "s2",
    "islands",
    "has_islands",
    "is_symmetric",
    "is_symmetric_similar",
    "style",
    "island_policy",
    "has_zero_diag",
];

/// Frozen CSR spatial weights matrix (`so_spatial::SpatialWeights`).
#[pyclass(frozen, mapping, name = "SpatialWeights", module = "statoxide.spatial")]
pub(crate) struct PySpatialWeights {
    inner: SpatialWeights,
}

impl PyReadonlyMapping for PySpatialWeights {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SPATIAL_WEIGHTS_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n", self.inner.n())?;
        out.set_item("nnz", self.inner.nnz())?;
        out.set_item("n_eff", self.inner.n_eff())?;
        out.set_item(
            "row_ptr",
            vec_usize_to_pyarray1(py, self.inner.row_ptr().to_vec())?,
        )?;
        out.set_item(
            "col_idx",
            vec_usize_to_pyarray1(py, self.inner.col_idx().to_vec())?,
        )?;
        out.set_item(
            "weights",
            vec_f64_to_pyarray1(py, self.inner.values().to_vec()),
        )?;
        out.set_item(
            "row_sums",
            vec_f64_to_pyarray1(py, self.inner.row_sums().to_vec()),
        )?;
        out.set_item(
            "col_sums",
            vec_f64_to_pyarray1(py, self.inner.col_sums().to_vec()),
        )?;
        out.set_item("s0", self.inner.s0())?;
        out.set_item("s1", self.inner.s1())?;
        out.set_item("s2", self.inner.s2())?;
        out.set_item(
            "islands",
            vec_usize_to_pyarray1(py, self.inner.islands().to_vec())?,
        )?;
        out.set_item("has_islands", self.inner.has_islands())?;
        out.set_item("is_symmetric", self.inner.is_symmetric())?;
        out.set_item("is_symmetric_similar", self.inner.is_symmetric_similar())?;
        out.set_item("style", weight_style_str(self.inner.style()))?;
        out.set_item(
            "island_policy",
            island_policy_str(self.inner.island_policy()),
        )?;
        out.set_item("has_zero_diag", self.inner.has_zero_diag())?;
        Ok(out)
    }
}

#[pymethods]
impl PySpatialWeights {
    /// Construct regular `nrows x ncols` lattice weights (`contiguity`: `'queen'` | `'rook'`).
    #[staticmethod]
    #[pyo3(signature = (nrows, ncols, *, contiguity = "queen", style = "row"))]
    fn from_grid(
        py: Python<'_>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] nrows: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] ncols: usize,
        contiguity: &str,
        style: &str,
    ) -> PyResult<Self> {
        let c = parse_contiguity(contiguity)?;
        let s = parse_weight_style(style)?;
        let w = py
            .detach(|| SpatialWeights::from_grid(nrows, ncols, c, s))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: w })
    }

    /// Construct polygon contiguity weights from 2D exterior rings (`contiguity`: `'queen'` | `'rook'`).
    #[staticmethod]
    #[pyo3(signature = (rings, *, contiguity = "queen", snap_tol = 1e-9, style = "row", island_policy = "error"))]
    fn from_polygons(
        py: Python<'_>,
        rings: &Bound<'_, PyAny>,
        contiguity: &str,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] snap_tol: f64,
        style: &str,
        island_policy: &str,
    ) -> PyResult<Self> {
        let parsed_rings = extract_polygon_rings(rings)?;
        let c = parse_contiguity(contiguity)?;
        let s = parse_weight_style(style)?;
        let ip = parse_island_policy(island_policy)?;
        let w = py
            .detach(|| SpatialWeights::from_polygons(&parsed_rings, c, snap_tol, s, ip))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: w })
    }

    /// Construct exact $k$-nearest-neighbor spatial weights (`symmetry`: `'none'` | `'mutual'` | `'union'`).
    #[staticmethod]
    #[pyo3(signature = (coords, k, *, symmetry = "none", style = "row", island_policy = "error"))]
    fn from_knn(
        py: Python<'_>,
        coords: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] k: usize,
        symmetry: &str,
        style: &str,
        island_policy: &str,
    ) -> PyResult<Self> {
        let c_mat = extract_design_2d_no_bool(coords, "coords")?;
        let c_ref = c_mat.as_mat_ref()?;
        let sym = parse_knn_symmetry(symmetry)?;
        let s = parse_weight_style(style)?;
        let ip = parse_island_policy(island_policy)?;
        let w = py
            .detach(|| SpatialWeights::from_knn(c_ref, k, sym, s, ip))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: w })
    }

    /// Construct symmetric distance-band binary weights for `d_min < d_ij <= d_max`.
    #[staticmethod]
    #[pyo3(signature = (coords, d_min, d_max, *, style = "row", island_policy = "error"))]
    fn from_distance_band(
        py: Python<'_>,
        coords: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] d_min: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] d_max: f64,
        style: &str,
        island_policy: &str,
    ) -> PyResult<Self> {
        let c_mat = extract_design_2d_no_bool(coords, "coords")?;
        let c_ref = c_mat.as_mat_ref()?;
        let s = parse_weight_style(style)?;
        let ip = parse_island_policy(island_policy)?;
        let w = py
            .detach(|| SpatialWeights::from_distance_band(c_ref, d_min, d_max, s, ip))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: w })
    }

    /// Construct symmetric inverse-distance weights `d_ij^(-alpha)` with optional `cutoff` and `min_dist_floor`.
    #[staticmethod]
    #[pyo3(signature = (coords, *, alpha = 1.0, cutoff = None, min_dist_floor = None, style = "row", island_policy = "error"))]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors SpatialWeights::from_idw constructor parameters"
    )]
    fn from_idw(
        py: Python<'_>,
        coords: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] cutoff: Option<f64>,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] min_dist_floor: Option<f64>,
        style: &str,
        island_policy: &str,
    ) -> PyResult<Self> {
        let c_mat = extract_design_2d_no_bool(coords, "coords")?;
        let c_ref = c_mat.as_mat_ref()?;
        let s = parse_weight_style(style)?;
        let ip = parse_island_policy(island_policy)?;
        let w = py
            .detach(|| SpatialWeights::from_idw(c_ref, alpha, cutoff, min_dist_floor, s, ip))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: w })
    }

    /// Construct validated CSR spatial weights directly from `(n, row_ptr, col_idx, values)`.
    #[staticmethod]
    #[pyo3(signature = (n, row_ptr, col_idx, values, *, style = "binary", island_policy = "error"))]
    fn from_csr(
        py: Python<'_>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n: usize,
        row_ptr: &Bound<'_, PyAny>,
        col_idx: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
        style: &str,
        island_policy: &str,
    ) -> PyResult<Self> {
        let rp = extract_usize_vec_no_bool(row_ptr, "row_ptr")?;
        let ci = extract_usize_vec_no_bool(col_idx, "col_idx")?;
        let vals = extract_f64_vec_no_bool(values, "values")?;
        let s = parse_weight_style(style)?;
        let ip = parse_island_policy(island_policy)?;
        let w = py
            .detach(|| SpatialWeights::from_csr(n, rp, ci, vals, s, ip))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: w })
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.n()
    }

    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    #[getter]
    fn n_eff(&self) -> usize {
        self.inner.n_eff()
    }

    #[getter]
    fn row_ptr<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.row_ptr().to_vec())
    }

    #[getter]
    fn col_idx<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.col_idx().to_vec())
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.values().to_vec())
    }

    #[getter]
    fn row_sums<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.row_sums().to_vec())
    }

    #[getter]
    fn col_sums<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.col_sums().to_vec())
    }

    #[getter]
    fn s0(&self) -> f64 {
        self.inner.s0()
    }

    #[getter]
    fn s1(&self) -> f64 {
        self.inner.s1()
    }

    #[getter]
    fn s2(&self) -> f64 {
        self.inner.s2()
    }

    #[getter]
    fn islands<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.islands().to_vec())
    }

    #[getter]
    fn has_islands(&self) -> bool {
        self.inner.has_islands()
    }

    #[getter]
    fn is_symmetric(&self) -> bool {
        self.inner.is_symmetric()
    }

    #[getter]
    fn is_symmetric_similar(&self) -> bool {
        self.inner.is_symmetric_similar()
    }

    #[getter]
    fn style(&self) -> &'static str {
        weight_style_str(self.inner.style())
    }

    #[getter]
    fn island_policy(&self) -> &'static str {
        island_policy_str(self.inner.island_policy())
    }

    #[getter]
    fn has_zero_diag(&self) -> bool {
        self.inner.has_zero_diag()
    }

    /// Return a re-standardized copy of this spatial weight matrix.
    #[pyo3(signature = (style = "row", *, island_policy = None))]
    fn standardize(
        &self,
        py: Python<'_>,
        style: &str,
        island_policy: Option<&str>,
    ) -> PyResult<Self> {
        let s = parse_weight_style(style)?;
        let ip = match island_policy {
            Some(p) => parse_island_policy(p)?,
            None => self.inner.island_policy(),
        };
        let inner = &self.inner;
        let out = py
            .detach(|| inner.standardize(s, ip))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: out })
    }

    /// Return a copy with diagonal self-weights inserted/replaced and standardized.
    #[pyo3(signature = (self_weight = 1.0, *, style = None))]
    fn with_self_weights(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] self_weight: f64,
        style: Option<&str>,
    ) -> PyResult<Self> {
        let s = match style {
            Some(st) => parse_weight_style(st)?,
            None => self.inner.style(),
        };
        let inner = &self.inner;
        let out = py
            .detach(|| inner.with_self_weights(self_weight, s))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: out })
    }

    /// Compute the spatial lag `W @ x`.
    fn lag<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_arr = extract_array1_f64_no_bool(x, "x")?;
        let x_slice = x_arr.as_slice()?;
        let inner = &self.inner;
        let out = py.detach(|| inner.lag(x_slice)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
    }

    /// Compute the transposed spatial lag `W.T @ x`.
    fn lag_transpose<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_arr = extract_array1_f64_no_bool(x, "x")?;
        let x_slice = x_arr.as_slice()?;
        let inner = &self.inner;
        let out = py
            .detach(|| inner.lag_transpose(x_slice))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
    }

    /// Compute the matrix spatial lag `W @ X` for 2D `X`.
    fn lag_mat<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x_mat = extract_design_2d_no_bool(x, "x")?;
        let x_ref = x_mat.as_mat_ref()?;
        let inner = &self.inner;
        let out = py.detach(|| inner.lag_mat(x_ref)).map_err(so_err_to_py)?;
        mat_to_pyarray2(py, out.as_ref())
    }

    /// Materialize a dense `(n, n)` NumPy array copy of `W`.
    fn to_dense<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let inner = &self.inner;
        let out = py.detach(|| inner.to_dense()).map_err(so_err_to_py)?;
        mat_to_pyarray2(py, out.as_ref())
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "SpatialWeights(n={}, nnz={}, style={:?}, symmetric={}, ord_similar={})",
            self.inner.n(),
            self.inner.nnz(),
            weight_style_str(self.inner.style()),
            self.inner.is_symmetric(),
            self.inner.is_symmetric_similar()
        )
    }
}

// ============================================================================
// 2. LogDetResult
// ============================================================================

const LOG_DET_KEYS: &[&str] = &[
    "log_det",
    "derivative",
    "std_error",
    "rho_bounds",
    "method_used",
];

/// Frozen result of `spatial_log_det` (`so_spatial::LogDetResult`).
#[pyclass(frozen, mapping, name = "LogDetResult", module = "statoxide.spatial")]
pub(crate) struct PyLogDetResult {
    inner: LogDetResult,
}

impl PyReadonlyMapping for PyLogDetResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(LOG_DET_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("log_det", self.inner.log_det)?;
        out.set_item("derivative", self.inner.derivative)?;
        out.set_item("std_error", self.inner.std_error)?;
        out.set_item("rho_bounds", self.inner.rho_bounds)?;
        out.set_item("method_used", log_det_method_str(self.inner.method_used))?;
        Ok(out)
    }
}

#[pymethods]
impl PyLogDetResult {
    #[getter]
    fn log_det(&self) -> f64 {
        self.inner.log_det
    }

    #[getter]
    fn derivative(&self) -> f64 {
        self.inner.derivative
    }

    #[getter]
    fn std_error(&self) -> Option<f64> {
        self.inner.std_error
    }

    #[getter]
    fn rho_bounds(&self) -> (f64, f64) {
        self.inner.rho_bounds
    }

    #[getter]
    fn method_used(&self) -> &'static str {
        log_det_method_str(self.inner.method_used)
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "LogDetResult(log_det={:.6}, derivative={:.6}, method={:?})",
            self.inner.log_det,
            self.inner.derivative,
            log_det_method_str(self.inner.method_used)
        )
    }
}

// ============================================================================
// 3-8. ESDA Result Handles
// ============================================================================

const MORAN_KEYS: &[&str] = &[
    "statistic",
    "expected",
    "variance",
    "z_score",
    "p_value",
    "p_perm",
    "z_perm",
    "permutations",
    "assumption",
    "alternative",
];

/// Frozen result of `moran_i` or `bivariate_moran` (`so_spatial::MoranResult`).
#[pyclass(frozen, mapping, name = "MoranResult", module = "statoxide.spatial")]
pub(crate) struct PyMoranResult {
    inner: MoranResult,
}

impl PyReadonlyMapping for PyMoranResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(MORAN_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("statistic", self.inner.statistic)?;
        out.set_item("expected", self.inner.expected)?;
        out.set_item("variance", self.inner.variance)?;
        out.set_item("z_score", self.inner.z_score)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("p_perm", self.inner.p_perm)?;
        out.set_item("z_perm", self.inner.z_perm)?;
        out.set_item("permutations", self.inner.permutations)?;
        out.set_item("assumption", variance_assumption_str(self.inner.assumption))?;
        out.set_item("alternative", self.inner.alternative.to_string())?;
        Ok(out)
    }
}

#[pymethods]
impl PyMoranResult {
    #[getter]
    fn statistic(&self) -> f64 {
        self.inner.statistic
    }

    #[getter]
    fn expected(&self) -> f64 {
        self.inner.expected
    }

    #[getter]
    fn variance(&self) -> f64 {
        self.inner.variance
    }

    #[getter]
    fn z_score(&self) -> f64 {
        self.inner.z_score
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn p_perm(&self) -> Option<f64> {
        self.inner.p_perm
    }

    #[getter]
    fn z_perm(&self) -> Option<f64> {
        self.inner.z_perm
    }

    #[getter]
    fn permutations(&self) -> usize {
        self.inner.permutations
    }

    #[getter]
    fn assumption(&self) -> &'static str {
        variance_assumption_str(self.inner.assumption)
    }

    #[getter]
    fn alternative(&self) -> String {
        self.inner.alternative.to_string()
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "MoranResult(I={:.6}, z={:.4}, p={:.4e})",
            self.inner.statistic, self.inner.z_score, self.inner.p_value
        )
    }
}

const LISA_KEYS: &[&str] = &[
    "local_i",
    "expected",
    "variance",
    "z_scores",
    "p_values",
    "p_perm",
    "p_fdr",
    "quadrants",
    "significant_fdr",
    "permutations",
    "alpha",
];

/// Frozen result of `local_moran_lisa` (`so_spatial::LisaResult`).
#[pyclass(frozen, mapping, name = "LisaResult", module = "statoxide.spatial")]
pub(crate) struct PyLisaResult {
    inner: LisaResult,
}

impl PyReadonlyMapping for PyLisaResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(LISA_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "local_i",
            vec_f64_to_pyarray1(py, self.inner.local_i.clone()),
        )?;
        out.set_item(
            "expected",
            vec_f64_to_pyarray1(py, self.inner.expected.clone()),
        )?;
        out.set_item(
            "variance",
            vec_f64_to_pyarray1(py, self.inner.variance.clone()),
        )?;
        out.set_item(
            "z_scores",
            vec_f64_to_pyarray1(py, self.inner.z_scores.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        match &self.inner.p_perm {
            Some(v) => out.set_item("p_perm", vec_f64_to_pyarray1(py, v.clone()))?,
            None => out.set_item("p_perm", py.None())?,
        }
        out.set_item("p_fdr", vec_f64_to_pyarray1(py, self.inner.p_fdr.clone()))?;
        let quads: Vec<&'static str> = self
            .inner
            .quadrants
            .iter()
            .map(|&q| lisa_quadrant_str(q))
            .collect();
        out.set_item("quadrants", quads)?;
        out.set_item(
            "significant_fdr",
            vec_bool_to_pyarray1(py, self.inner.significant_fdr.clone()),
        )?;
        out.set_item("permutations", self.inner.permutations)?;
        out.set_item("alpha", self.inner.alpha)?;
        Ok(out)
    }
}

#[pymethods]
impl PyLisaResult {
    #[getter]
    fn local_i<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.local_i.clone())
    }

    #[getter]
    fn expected<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.expected.clone())
    }

    #[getter]
    fn variance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.variance.clone())
    }

    #[getter]
    fn z_scores<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.z_scores.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn p_perm<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .p_perm
            .as_ref()
            .map(|v| vec_f64_to_pyarray1(py, v.clone()))
    }

    #[getter]
    fn p_fdr<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_fdr.clone())
    }

    #[getter]
    fn quadrants(&self) -> Vec<&'static str> {
        self.inner
            .quadrants
            .iter()
            .map(|&q| lisa_quadrant_str(q))
            .collect()
    }

    #[getter]
    fn significant_fdr<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        vec_bool_to_pyarray1(py, self.inner.significant_fdr.clone())
    }

    #[getter]
    fn permutations(&self) -> usize {
        self.inner.permutations
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        let n_sig = self.inner.significant_fdr.iter().filter(|&&b| b).count();
        format!(
            "LisaResult(n={}, significant_fdr={}, permutations={})",
            self.inner.local_i.len(),
            n_sig,
            self.inner.permutations
        )
    }
}

const GEARY_KEYS: &[&str] = &[
    "statistic",
    "expected",
    "variance",
    "z_score",
    "p_value",
    "p_perm",
    "z_perm",
    "permutations",
    "assumption",
    "alternative",
];

/// Frozen result of `geary_c` (`so_spatial::GearyResult`).
#[pyclass(frozen, mapping, name = "GearyResult", module = "statoxide.spatial")]
pub(crate) struct PyGearyResult {
    inner: GearyResult,
}

impl PyReadonlyMapping for PyGearyResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(GEARY_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("statistic", self.inner.statistic)?;
        out.set_item("expected", self.inner.expected)?;
        out.set_item("variance", self.inner.variance)?;
        out.set_item("z_score", self.inner.z_score)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("p_perm", self.inner.p_perm)?;
        out.set_item("z_perm", self.inner.z_perm)?;
        out.set_item("permutations", self.inner.permutations)?;
        out.set_item("assumption", variance_assumption_str(self.inner.assumption))?;
        out.set_item("alternative", self.inner.alternative.to_string())?;
        Ok(out)
    }
}

#[pymethods]
impl PyGearyResult {
    #[getter]
    fn statistic(&self) -> f64 {
        self.inner.statistic
    }

    #[getter]
    fn expected(&self) -> f64 {
        self.inner.expected
    }

    #[getter]
    fn variance(&self) -> f64 {
        self.inner.variance
    }

    #[getter]
    fn z_score(&self) -> f64 {
        self.inner.z_score
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn p_perm(&self) -> Option<f64> {
        self.inner.p_perm
    }

    #[getter]
    fn z_perm(&self) -> Option<f64> {
        self.inner.z_perm
    }

    #[getter]
    fn permutations(&self) -> usize {
        self.inner.permutations
    }

    #[getter]
    fn assumption(&self) -> &'static str {
        variance_assumption_str(self.inner.assumption)
    }

    #[getter]
    fn alternative(&self) -> String {
        self.inner.alternative.to_string()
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "GearyResult(C={:.6}, z={:.4}, p={:.4e})",
            self.inner.statistic, self.inner.z_score, self.inner.p_value
        )
    }
}

const GETIS_ORD_G_KEYS: &[&str] = &[
    "statistic",
    "expected",
    "variance",
    "z_score",
    "p_value",
    "p_perm",
    "z_perm",
    "permutations",
    "alternative",
];

/// Frozen result of `getis_ord_g` (`so_spatial::GetisOrdGResult`).
#[pyclass(
    frozen,
    mapping,
    name = "GetisOrdGResult",
    module = "statoxide.spatial"
)]
pub(crate) struct PyGetisOrdGResult {
    inner: GetisOrdGResult,
}

impl PyReadonlyMapping for PyGetisOrdGResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(GETIS_ORD_G_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("statistic", self.inner.statistic)?;
        out.set_item("expected", self.inner.expected)?;
        out.set_item("variance", self.inner.variance)?;
        out.set_item("z_score", self.inner.z_score)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("p_perm", self.inner.p_perm)?;
        out.set_item("z_perm", self.inner.z_perm)?;
        out.set_item("permutations", self.inner.permutations)?;
        out.set_item("alternative", self.inner.alternative.to_string())?;
        Ok(out)
    }
}

#[pymethods]
impl PyGetisOrdGResult {
    #[getter]
    fn statistic(&self) -> f64 {
        self.inner.statistic
    }

    #[getter]
    fn expected(&self) -> f64 {
        self.inner.expected
    }

    #[getter]
    fn variance(&self) -> f64 {
        self.inner.variance
    }

    #[getter]
    fn z_score(&self) -> f64 {
        self.inner.z_score
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn p_perm(&self) -> Option<f64> {
        self.inner.p_perm
    }

    #[getter]
    fn z_perm(&self) -> Option<f64> {
        self.inner.z_perm
    }

    #[getter]
    fn permutations(&self) -> usize {
        self.inner.permutations
    }

    #[getter]
    fn alternative(&self) -> String {
        self.inner.alternative.to_string()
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "GetisOrdGResult(G={:.6}, z={:.4}, p={:.4e})",
            self.inner.statistic, self.inner.z_score, self.inner.p_value
        )
    }
}

const GETIS_ORD_LOCAL_KEYS: &[&str] = &[
    "z_scores",
    "p_values",
    "p_perm",
    "p_fdr",
    "star",
    "permutations",
];

/// Frozen result of `getis_ord_gi_star` (`so_spatial::GetisOrdLocalResult`).
#[pyclass(
    frozen,
    mapping,
    name = "GetisOrdLocalResult",
    module = "statoxide.spatial"
)]
pub(crate) struct PyGetisOrdLocalResult {
    inner: GetisOrdLocalResult,
}

impl PyReadonlyMapping for PyGetisOrdLocalResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(GETIS_ORD_LOCAL_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "z_scores",
            vec_f64_to_pyarray1(py, self.inner.z_scores.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        match &self.inner.p_perm {
            Some(v) => out.set_item("p_perm", vec_f64_to_pyarray1(py, v.clone()))?,
            None => out.set_item("p_perm", py.None())?,
        }
        out.set_item("p_fdr", vec_f64_to_pyarray1(py, self.inner.p_fdr.clone()))?;
        out.set_item("star", self.inner.star)?;
        out.set_item("permutations", self.inner.permutations)?;
        Ok(out)
    }
}

#[pymethods]
impl PyGetisOrdLocalResult {
    #[getter]
    fn z_scores<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.z_scores.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn p_perm<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .p_perm
            .as_ref()
            .map(|v| vec_f64_to_pyarray1(py, v.clone()))
    }

    #[getter]
    fn p_fdr<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_fdr.clone())
    }

    #[getter]
    fn star(&self) -> bool {
        self.inner.star
    }

    #[getter]
    fn permutations(&self) -> usize {
        self.inner.permutations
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "GetisOrdLocalResult(n={}, star={}, permutations={})",
            self.inner.z_scores.len(),
            self.inner.star,
            self.inner.permutations
        )
    }
}

const JOIN_COUNTS_KEYS: &[&str] = &[
    "bb",
    "ww",
    "bw",
    "n_black",
    "n_white",
    "sampling",
    "permutations",
];

/// Frozen result of `join_counts` (`so_spatial::JoinCountsResult`).
#[pyclass(
    frozen,
    mapping,
    name = "JoinCountsResult",
    module = "statoxide.spatial"
)]
pub(crate) struct PyJoinCountsResult {
    inner: JoinCountsResult,
}

impl PyReadonlyMapping for PyJoinCountsResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(JOIN_COUNTS_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("bb", join_count_stat_to_dict(py, self.inner.bb)?)?;
        out.set_item("ww", join_count_stat_to_dict(py, self.inner.ww)?)?;
        out.set_item("bw", join_count_stat_to_dict(py, self.inner.bw)?)?;
        out.set_item("n_black", self.inner.n_black)?;
        out.set_item("n_white", self.inner.n_white)?;
        out.set_item("sampling", join_sampling_str(self.inner.sampling))?;
        out.set_item("permutations", self.inner.permutations)?;
        Ok(out)
    }
}

#[pymethods]
impl PyJoinCountsResult {
    #[getter]
    fn bb<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        join_count_stat_to_dict(py, self.inner.bb)
    }

    #[getter]
    fn ww<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        join_count_stat_to_dict(py, self.inner.ww)
    }

    #[getter]
    fn bw<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        join_count_stat_to_dict(py, self.inner.bw)
    }

    #[getter]
    fn n_black(&self) -> usize {
        self.inner.n_black
    }

    #[getter]
    fn n_white(&self) -> usize {
        self.inner.n_white
    }

    #[getter]
    fn sampling(&self) -> &'static str {
        join_sampling_str(self.inner.sampling)
    }

    #[getter]
    fn permutations(&self) -> usize {
        self.inner.permutations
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "JoinCountsResult(bb={:.2}, ww={:.2}, bw={:.2}, sampling={:?})",
            self.inner.bb.observed,
            self.inner.ww.observed,
            self.inner.bw.observed,
            join_sampling_str(self.inner.sampling)
        )
    }
}

// ============================================================================
// 9-16. Spatial Econometrics Result Handles
// ============================================================================

const SPATIAL_LM_KEYS: &[&str] = &["lm_error", "lm_lag", "rlm_error", "rlm_lag", "lm_sarma"];

/// Frozen result of `spatial_lm_tests` (`so_spatial::SpatialLmTests`).
#[pyclass(
    frozen,
    mapping,
    name = "SpatialLmTestsResult",
    module = "statoxide.spatial"
)]
pub(crate) struct PySpatialLmTestsResult {
    inner: SpatialLmTests,
}

impl PyReadonlyMapping for PySpatialLmTestsResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SPATIAL_LM_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "lm_error",
            hypothesis_test_to_dict(py, self.inner.lm_error.clone())?,
        )?;
        out.set_item(
            "lm_lag",
            hypothesis_test_to_dict(py, self.inner.lm_lag.clone())?,
        )?;
        out.set_item(
            "rlm_error",
            hypothesis_test_to_dict(py, self.inner.rlm_error.clone())?,
        )?;
        out.set_item(
            "rlm_lag",
            hypothesis_test_to_dict(py, self.inner.rlm_lag.clone())?,
        )?;
        out.set_item(
            "lm_sarma",
            hypothesis_test_to_dict(py, self.inner.lm_sarma.clone())?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PySpatialLmTestsResult {
    #[getter]
    fn lm_error<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        hypothesis_test_to_dict(py, self.inner.lm_error.clone())
    }

    #[getter]
    fn lm_lag<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        hypothesis_test_to_dict(py, self.inner.lm_lag.clone())
    }

    #[getter]
    fn rlm_error<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        hypothesis_test_to_dict(py, self.inner.rlm_error.clone())
    }

    #[getter]
    fn rlm_lag<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        hypothesis_test_to_dict(py, self.inner.rlm_lag.clone())
    }

    #[getter]
    fn lm_sarma<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        hypothesis_test_to_dict(py, self.inner.lm_sarma.clone())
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "SpatialLmTestsResult(lm_error={:.3}, lm_lag={:.3}, rlm_error={:.3}, rlm_lag={:.3}, lm_sarma={:.3})",
            self.inner.lm_error.statistic,
            self.inner.lm_lag.statistic,
            self.inner.rlm_error.statistic,
            self.inner.rlm_lag.statistic,
            self.inner.lm_sarma.statistic
        )
    }
}

const SPATIAL_IMPACTS_KEYS: &[&str] = &[
    "rows",
    "n_sim",
    "alpha",
    "names",
    "direct",
    "direct_se",
    "indirect",
    "indirect_se",
    "total",
    "total_se",
];

/// Frozen result of LeSage–Pace spatial spillover impacts (`so_spatial::SpatialImpacts`).
#[pyclass(
    frozen,
    mapping,
    name = "SpatialImpactsResult",
    module = "statoxide.spatial"
)]
pub(crate) struct PySpatialImpactsResult {
    inner: SpatialImpacts,
}

impl PyReadonlyMapping for PySpatialImpactsResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SPATIAL_IMPACTS_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let list = PyList::empty(py);
        for row in &self.inner.rows {
            list.append(impact_row_to_dict(py, row)?)?;
        }
        out.set_item("rows", list)?;
        out.set_item("n_sim", self.inner.n_sim)?;
        out.set_item("alpha", self.inner.alpha)?;
        let names: Vec<String> = self.inner.rows.iter().map(|r| r.name.clone()).collect();
        out.set_item("names", names)?;
        out.set_item(
            "direct",
            vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.direct).collect()),
        )?;
        out.set_item(
            "direct_se",
            vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.direct_se).collect()),
        )?;
        out.set_item(
            "indirect",
            vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.indirect).collect()),
        )?;
        out.set_item(
            "indirect_se",
            vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.indirect_se).collect()),
        )?;
        out.set_item(
            "total",
            vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.total).collect()),
        )?;
        out.set_item(
            "total_se",
            vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.total_se).collect()),
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PySpatialImpactsResult {
    #[getter]
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for row in &self.inner.rows {
            list.append(impact_row_to_dict(py, row)?)?;
        }
        Ok(list)
    }

    #[getter]
    fn n_sim(&self) -> usize {
        self.inner.n_sim
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.rows.iter().map(|r| r.name.clone()).collect()
    }

    #[getter]
    fn direct<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.direct).collect())
    }

    #[getter]
    fn direct_se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.direct_se).collect())
    }

    #[getter]
    fn indirect<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.indirect).collect())
    }

    #[getter]
    fn indirect_se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.indirect_se).collect())
    }

    #[getter]
    fn total<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.total).collect())
    }

    #[getter]
    fn total_se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rows.iter().map(|r| r.total_se).collect())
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "SpatialImpactsResult(k={}, n_sim={})",
            self.inner.rows.len(),
            self.inner.n_sim
        )
    }
}

// --- SlxResult ---

const SLX_KEYS: &[&str] = &[
    "beta",
    "theta",
    "coefficients",
    "names",
    "std_errors",
    "t_stats",
    "p_values",
    "conf_int",
    "vcov",
    "residuals",
    "fitted_values",
    "sigma2",
    "r_squared",
    "adj_r_squared",
    "log_likelihood",
    "aic",
    "bic",
    "n_obs",
    "df_resid",
    "lag_col_indices",
    "alpha",
];

/// Frozen fitted Spatially Lagged X (SLX) model (`so_spatial::SlxFit`).
#[pyclass(frozen, mapping, name = "SlxResult", module = "statoxide.spatial")]
pub(crate) struct PySlxResult {
    inner: SlxFit,
}

impl PyRichFit for PySlxResult {
    fn summary_table(&self) -> SummaryTable {
        self.inner.summary()
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.inner.fit_diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.inner.names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.inner.coefficients
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.inner.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.inner.t_stats
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.inner.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        Some(self.inner.df_resid)
    }
}

impl PyReadonlyMapping for PySlxResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SLX_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("beta", vec_f64_to_pyarray1(py, self.inner.beta.clone()))?;
        out.set_item("theta", vec_f64_to_pyarray1(py, self.inner.theta.clone()))?;
        out.set_item(
            "coefficients",
            vec_f64_to_pyarray1(py, self.inner.coefficients.clone()),
        )?;
        out.set_item("names", self.inner.names.clone())?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item(
            "t_stats",
            vec_f64_to_pyarray1(py, self.inner.t_stats.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov())?)?;
        out.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        out.set_item(
            "fitted_values",
            vec_f64_to_pyarray1(py, self.inner.fitted_values.clone()),
        )?;
        out.set_item("sigma2", self.inner.sigma2)?;
        out.set_item("r_squared", self.inner.r_squared)?;
        out.set_item("adj_r_squared", self.inner.adj_r_squared)?;
        out.set_item("log_likelihood", self.inner.log_likelihood)?;
        out.set_item("aic", self.inner.aic)?;
        out.set_item("bic", self.inner.bic)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("df_resid", self.inner.df_resid)?;
        out.set_item(
            "lag_col_indices",
            vec_usize_to_pyarray1(py, self.inner.lag_col_indices.clone())?,
        )?;
        out.set_item("alpha", self.inner.alpha)?;
        Ok(out)
    }
}

#[pymethods]
impl PySlxResult {
    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta.clone())
    }

    #[getter]
    fn theta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.theta.clone())
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.coefficients.clone())
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn t_stats<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.t_stats.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted_values.clone())
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }

    #[getter]
    fn r_squared(&self) -> f64 {
        self.inner.r_squared
    }

    #[getter]
    fn adj_r_squared(&self) -> f64 {
        self.inner.adj_r_squared
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }

    #[getter]
    fn aic(&self) -> f64 {
        self.inner.aic
    }

    #[getter]
    fn bic(&self) -> f64 {
        self.inner.bic
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn df_resid(&self) -> f64 {
        self.inner.df_resid
    }

    #[getter]
    fn lag_col_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.lag_col_indices.clone())
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    /// Predict `X @ beta + W @ X_slx @ theta`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        weights: &PySpatialWeights,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_design_2d_no_bool(x, "x")?;
        let x_ref = x_mat.as_mat_ref()?;
        let inner = &self.inner;
        let w = &weights.inner;
        let out = py
            .detach(|| inner.predict(x_ref, w))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
    }

    /// Export all parameters as a composable AutoInfer 2.0 `EstimateVec`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    #[pyo3(signature = (*, conf_int = true, level = 0.95))]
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "SlxResult(n_obs={}, p={}, r_squared={:.4})",
            self.inner.n_obs,
            self.inner.coefficients.len(),
            self.inner.r_squared
        )
    }
}

// --- SarResult ---

const SAR_KEYS: &[&str] = &[
    "beta",
    "rho",
    "coefficients",
    "names",
    "std_errors",
    "z_stats",
    "p_values",
    "conf_int",
    "vcov",
    "residuals",
    "fitted_values",
    "sigma2",
    "log_likelihood",
    "aic",
    "bic",
    "pseudo_r_squared",
    "rho_bounds",
    "log_det_method",
    "n_obs",
    "alpha",
    "non_constant_cols",
];

/// Frozen fitted Spatial Autoregressive Lag (SAR) ML model (`so_spatial::SarFit`).
#[pyclass(frozen, mapping, name = "SarResult", module = "statoxide.spatial")]
pub(crate) struct PySarResult {
    inner: SarFit,
}

impl PyRichFit for PySarResult {
    fn summary_table(&self) -> SummaryTable {
        self.inner.summary()
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.inner.fit_diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.inner.names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.inner.coefficients
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.inner.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.inner.z_stats
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.inner.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        None
    }
}

impl PyReadonlyMapping for PySarResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SAR_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("beta", vec_f64_to_pyarray1(py, self.inner.beta.clone()))?;
        out.set_item("rho", self.inner.rho)?;
        out.set_item(
            "coefficients",
            vec_f64_to_pyarray1(py, self.inner.coefficients.clone()),
        )?;
        out.set_item("names", self.inner.names.clone())?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item(
            "z_stats",
            vec_f64_to_pyarray1(py, self.inner.z_stats.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov())?)?;
        out.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        out.set_item(
            "fitted_values",
            vec_f64_to_pyarray1(py, self.inner.fitted_values.clone()),
        )?;
        out.set_item("sigma2", self.inner.sigma2)?;
        out.set_item("log_likelihood", self.inner.log_likelihood)?;
        out.set_item("aic", self.inner.aic)?;
        out.set_item("bic", self.inner.bic)?;
        out.set_item("pseudo_r_squared", self.inner.pseudo_r_squared)?;
        out.set_item("rho_bounds", self.inner.rho_bounds)?;
        out.set_item(
            "log_det_method",
            log_det_method_str(self.inner.log_det_method),
        )?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item(
            "non_constant_cols",
            vec_usize_to_pyarray1(py, self.inner.non_constant_cols.clone())?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PySarResult {
    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta.clone())
    }

    #[getter]
    fn rho(&self) -> f64 {
        self.inner.rho
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.coefficients.clone())
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn z_stats<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.z_stats.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted_values.clone())
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }

    #[getter]
    fn aic(&self) -> f64 {
        self.inner.aic
    }

    #[getter]
    fn bic(&self) -> f64 {
        self.inner.bic
    }

    #[getter]
    fn pseudo_r_squared(&self) -> f64 {
        self.inner.pseudo_r_squared
    }

    #[getter]
    fn rho_bounds(&self) -> (f64, f64) {
        self.inner.rho_bounds
    }

    #[getter]
    fn log_det_method(&self) -> &'static str {
        log_det_method_str(self.inner.log_det_method)
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn non_constant_cols<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.non_constant_cols.clone())
    }

    /// Reduced-form prediction `(I - rho W)^{-1} X beta`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        weights: &PySpatialWeights,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_design_2d_no_bool(x, "x")?;
        let x_ref = x_mat.as_mat_ref()?;
        let inner = &self.inner;
        let w = &weights.inner;
        let out = py
            .detach(|| inner.predict(x_ref, w))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
    }

    /// Compute LeSage–Pace (2009) Direct, Indirect, and Total spatial spillover impacts.
    #[pyo3(signature = (weights, *, n_sim = 500, seed = 42, alpha = 0.05))]
    fn impacts(
        &self,
        py: Python<'_>,
        weights: &PySpatialWeights,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_sim: usize,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<PySpatialImpactsResult> {
        let inner = &self.inner;
        let w = &weights.inner;
        let res = py
            .detach(|| inner.impacts(w, n_sim, seed, alpha))
            .map_err(so_err_to_py)?;
        Ok(PySpatialImpactsResult { inner: res })
    }

    /// Export zero-sum ML score contributions as a composable AutoInfer 2.0 `EstimateVec`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    #[pyo3(signature = (*, conf_int = true, level = 0.95))]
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "SarResult(n_obs={}, rho={:.4}, log_lik={:.3})",
            self.inner.n_obs, self.inner.rho, self.inner.log_likelihood
        )
    }
}

// --- SdmResult ---

const SDM_KEYS: &[&str] = &[
    "beta",
    "theta",
    "rho",
    "coefficients",
    "names",
    "std_errors",
    "z_stats",
    "p_values",
    "conf_int",
    "vcov",
    "residuals",
    "fitted_values",
    "sigma2",
    "log_likelihood",
    "aic",
    "bic",
    "pseudo_r_squared",
    "rho_bounds",
    "log_det_method",
    "lag_col_indices",
    "n_obs",
    "alpha",
];

/// Frozen fitted Spatial Durbin Model (SDM) ML model (`so_spatial::SdmFit`).
#[pyclass(frozen, mapping, name = "SdmResult", module = "statoxide.spatial")]
pub(crate) struct PySdmResult {
    inner: SdmFit,
}

impl PyRichFit for PySdmResult {
    fn summary_table(&self) -> SummaryTable {
        self.inner.summary()
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.inner.fit_diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.inner.names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.inner.coefficients
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.inner.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.inner.z_stats
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.inner.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        None
    }
}

impl PyReadonlyMapping for PySdmResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SDM_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("beta", vec_f64_to_pyarray1(py, self.inner.beta.clone()))?;
        out.set_item("theta", vec_f64_to_pyarray1(py, self.inner.theta.clone()))?;
        out.set_item("rho", self.inner.rho)?;
        out.set_item(
            "coefficients",
            vec_f64_to_pyarray1(py, self.inner.coefficients.clone()),
        )?;
        out.set_item("names", self.inner.names.clone())?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item(
            "z_stats",
            vec_f64_to_pyarray1(py, self.inner.z_stats.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov())?)?;
        out.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        out.set_item(
            "fitted_values",
            vec_f64_to_pyarray1(py, self.inner.fitted_values.clone()),
        )?;
        out.set_item("sigma2", self.inner.sigma2)?;
        out.set_item("log_likelihood", self.inner.log_likelihood)?;
        out.set_item("aic", self.inner.aic)?;
        out.set_item("bic", self.inner.bic)?;
        out.set_item("pseudo_r_squared", self.inner.pseudo_r_squared)?;
        out.set_item("rho_bounds", self.inner.rho_bounds)?;
        out.set_item(
            "log_det_method",
            log_det_method_str(self.inner.log_det_method),
        )?;
        out.set_item(
            "lag_col_indices",
            vec_usize_to_pyarray1(py, self.inner.lag_col_indices.clone())?,
        )?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("alpha", self.inner.alpha)?;
        Ok(out)
    }
}

#[pymethods]
impl PySdmResult {
    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta.clone())
    }

    #[getter]
    fn theta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.theta.clone())
    }

    #[getter]
    fn rho(&self) -> f64 {
        self.inner.rho
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.coefficients.clone())
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn z_stats<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.z_stats.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted_values.clone())
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }

    #[getter]
    fn aic(&self) -> f64 {
        self.inner.aic
    }

    #[getter]
    fn bic(&self) -> f64 {
        self.inner.bic
    }

    #[getter]
    fn pseudo_r_squared(&self) -> f64 {
        self.inner.pseudo_r_squared
    }

    #[getter]
    fn rho_bounds(&self) -> (f64, f64) {
        self.inner.rho_bounds
    }

    #[getter]
    fn log_det_method(&self) -> &'static str {
        log_det_method_str(self.inner.log_det_method)
    }

    #[getter]
    fn lag_col_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.lag_col_indices.clone())
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    /// Reduced-form prediction `(I - rho W)^{-1} (X beta + W X_slx theta)`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        weights: &PySpatialWeights,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_design_2d_no_bool(x, "x")?;
        let x_ref = x_mat.as_mat_ref()?;
        let inner = &self.inner;
        let w = &weights.inner;
        let out = py
            .detach(|| inner.predict(x_ref, w))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
    }

    /// Compute LeSage–Pace (2009) Direct, Indirect, and Total spatial spillover impacts.
    #[pyo3(signature = (weights, *, n_sim = 500, seed = 42, alpha = 0.05))]
    fn impacts(
        &self,
        py: Python<'_>,
        weights: &PySpatialWeights,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_sim: usize,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<PySpatialImpactsResult> {
        let inner = &self.inner;
        let w = &weights.inner;
        let res = py
            .detach(|| inner.impacts(w, n_sim, seed, alpha))
            .map_err(so_err_to_py)?;
        Ok(PySpatialImpactsResult { inner: res })
    }

    /// Export zero-sum ML score contributions as a composable AutoInfer 2.0 `EstimateVec`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    #[pyo3(signature = (*, conf_int = true, level = 0.95))]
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "SdmResult(n_obs={}, rho={:.4}, log_lik={:.3})",
            self.inner.n_obs, self.inner.rho, self.inner.log_likelihood
        )
    }
}

// --- SemResult ---

const SEM_KEYS: &[&str] = &[
    "beta",
    "lambda",
    "coefficients",
    "names",
    "std_errors",
    "z_stats",
    "p_values",
    "conf_int",
    "vcov",
    "residuals",
    "spatial_errors",
    "fitted_values",
    "sigma2",
    "log_likelihood",
    "aic",
    "bic",
    "pseudo_r_squared",
    "lambda_bounds",
    "log_det_method",
    "n_obs",
    "alpha",
];

/// Frozen fitted Spatial Error Model (SEM) ML model (`so_spatial::SemFit`).
#[pyclass(frozen, mapping, name = "SemResult", module = "statoxide.spatial")]
pub(crate) struct PySemResult {
    inner: SemFit,
}

impl PyRichFit for PySemResult {
    fn summary_table(&self) -> SummaryTable {
        self.inner.summary()
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.inner.fit_diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.inner.names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.inner.coefficients
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.inner.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.inner.z_stats
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.inner.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        None
    }
}

impl PyReadonlyMapping for PySemResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SEM_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("beta", vec_f64_to_pyarray1(py, self.inner.beta.clone()))?;
        out.set_item("lambda", self.inner.lambda)?;
        out.set_item(
            "coefficients",
            vec_f64_to_pyarray1(py, self.inner.coefficients.clone()),
        )?;
        out.set_item("names", self.inner.names.clone())?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item(
            "z_stats",
            vec_f64_to_pyarray1(py, self.inner.z_stats.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov())?)?;
        out.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        out.set_item(
            "spatial_errors",
            vec_f64_to_pyarray1(py, self.inner.spatial_errors.clone()),
        )?;
        out.set_item(
            "fitted_values",
            vec_f64_to_pyarray1(py, self.inner.fitted_values.clone()),
        )?;
        out.set_item("sigma2", self.inner.sigma2)?;
        out.set_item("log_likelihood", self.inner.log_likelihood)?;
        out.set_item("aic", self.inner.aic)?;
        out.set_item("bic", self.inner.bic)?;
        out.set_item("pseudo_r_squared", self.inner.pseudo_r_squared)?;
        out.set_item("lambda_bounds", self.inner.lambda_bounds)?;
        out.set_item(
            "log_det_method",
            log_det_method_str(self.inner.log_det_method),
        )?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("alpha", self.inner.alpha)?;
        Ok(out)
    }
}

#[pymethods]
impl PySemResult {
    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta.clone())
    }

    #[getter]
    fn lambda_(&self) -> f64 {
        self.inner.lambda
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.coefficients.clone())
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn z_stats<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.z_stats.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn spatial_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.spatial_errors.clone())
    }

    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted_values.clone())
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }

    #[getter]
    fn aic(&self) -> f64 {
        self.inner.aic
    }

    #[getter]
    fn bic(&self) -> f64 {
        self.inner.bic
    }

    #[getter]
    fn pseudo_r_squared(&self) -> f64 {
        self.inner.pseudo_r_squared
    }

    #[getter]
    fn lambda_bounds(&self) -> (f64, f64) {
        self.inner.lambda_bounds
    }

    #[getter]
    fn log_det_method(&self) -> &'static str {
        log_det_method_str(self.inner.log_det_method)
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    /// Predict linear trend `X @ beta`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_design_2d_no_bool(x, "x")?;
        let x_ref = x_mat.as_mat_ref()?;
        let inner = &self.inner;
        let out = py.detach(|| inner.predict(x_ref)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
    }

    /// Export zero-sum ML score contributions as a composable AutoInfer 2.0 `EstimateVec`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    #[pyo3(signature = (*, conf_int = true, level = 0.95))]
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "SemResult(n_obs={}, lambda={:.4}, log_lik={:.3})",
            self.inner.n_obs, self.inner.lambda, self.inner.log_likelihood
        )
    }
}

// --- SararResult ---

const SARAR_KEYS: &[&str] = &[
    "beta",
    "rho",
    "lambda",
    "coefficients",
    "names",
    "std_errors",
    "z_stats",
    "p_values",
    "conf_int",
    "vcov",
    "residuals",
    "fitted_values",
    "sigma2",
    "log_likelihood",
    "aic",
    "bic",
    "pseudo_r_squared",
    "rho_bounds",
    "lambda_bounds",
    "log_det_method",
    "non_constant_cols",
    "n_obs",
    "alpha",
];

/// Frozen fitted SARAR / SAC ML model (`so_spatial::SararFit`).
#[pyclass(frozen, mapping, name = "SararResult", module = "statoxide.spatial")]
pub(crate) struct PySararResult {
    inner: SararFit,
}

impl PyRichFit for PySararResult {
    fn summary_table(&self) -> SummaryTable {
        self.inner.summary()
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.inner.fit_diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.inner.names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.inner.coefficients
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.inner.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.inner.z_stats
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.inner.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        None
    }
}

impl PyReadonlyMapping for PySararResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SARAR_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("beta", vec_f64_to_pyarray1(py, self.inner.beta.clone()))?;
        out.set_item("rho", self.inner.rho)?;
        out.set_item("lambda", self.inner.lambda)?;
        out.set_item(
            "coefficients",
            vec_f64_to_pyarray1(py, self.inner.coefficients.clone()),
        )?;
        out.set_item("names", self.inner.names.clone())?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item(
            "z_stats",
            vec_f64_to_pyarray1(py, self.inner.z_stats.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov())?)?;
        out.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        out.set_item(
            "fitted_values",
            vec_f64_to_pyarray1(py, self.inner.fitted_values.clone()),
        )?;
        out.set_item("sigma2", self.inner.sigma2)?;
        out.set_item("log_likelihood", self.inner.log_likelihood)?;
        out.set_item("aic", self.inner.aic)?;
        out.set_item("bic", self.inner.bic)?;
        out.set_item("pseudo_r_squared", self.inner.pseudo_r_squared)?;
        out.set_item("rho_bounds", self.inner.rho_bounds)?;
        out.set_item("lambda_bounds", self.inner.lambda_bounds)?;
        out.set_item(
            "log_det_method",
            log_det_method_str(self.inner.log_det_method),
        )?;
        out.set_item(
            "non_constant_cols",
            vec_usize_to_pyarray1(py, self.inner.non_constant_cols.clone())?,
        )?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("alpha", self.inner.alpha)?;
        Ok(out)
    }
}

#[pymethods]
impl PySararResult {
    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta.clone())
    }

    #[getter]
    fn rho(&self) -> f64 {
        self.inner.rho
    }

    #[getter]
    fn lambda_(&self) -> f64 {
        self.inner.lambda
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.coefficients.clone())
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn z_stats<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.z_stats.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted_values.clone())
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }

    #[getter]
    fn aic(&self) -> f64 {
        self.inner.aic
    }

    #[getter]
    fn bic(&self) -> f64 {
        self.inner.bic
    }

    #[getter]
    fn pseudo_r_squared(&self) -> f64 {
        self.inner.pseudo_r_squared
    }

    #[getter]
    fn rho_bounds(&self) -> (f64, f64) {
        self.inner.rho_bounds
    }

    #[getter]
    fn lambda_bounds(&self) -> (f64, f64) {
        self.inner.lambda_bounds
    }

    #[getter]
    fn log_det_method(&self) -> &'static str {
        log_det_method_str(self.inner.log_det_method)
    }

    #[getter]
    fn non_constant_cols<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.non_constant_cols.clone())
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    /// Reduced-form prediction `(I - rho W_lag)^{-1} X beta`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        w_lag: &PySpatialWeights,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_design_2d_no_bool(x, "x")?;
        let x_ref = x_mat.as_mat_ref()?;
        let inner = &self.inner;
        let w = &w_lag.inner;
        let out = py
            .detach(|| inner.predict(x_ref, w))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
    }

    /// Compute LeSage–Pace (2009) Direct, Indirect, and Total spatial spillover impacts.
    #[pyo3(signature = (w_lag, *, n_sim = 500, seed = 42, alpha = 0.05))]
    fn impacts(
        &self,
        py: Python<'_>,
        w_lag: &PySpatialWeights,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_sim: usize,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<PySpatialImpactsResult> {
        let inner = &self.inner;
        let w = &w_lag.inner;
        let res = py
            .detach(|| inner.impacts(w, n_sim, seed, alpha))
            .map_err(so_err_to_py)?;
        Ok(PySpatialImpactsResult { inner: res })
    }

    /// Export zero-sum ML score contributions as a composable AutoInfer 2.0 `EstimateVec`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    #[pyo3(signature = (*, conf_int = true, level = 0.95))]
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "SararResult(n_obs={}, rho={:.4}, lambda={:.4}, log_lik={:.3})",
            self.inner.n_obs, self.inner.rho, self.inner.lambda, self.inner.log_likelihood
        )
    }
}

// --- SpatialGmResult ---

const SPATIAL_GM_KEYS: &[&str] = &[
    "beta",
    "rho",
    "lambda",
    "coefficients",
    "names",
    "std_errors",
    "z_stats",
    "p_values",
    "conf_int",
    "vcov",
    "residuals",
    "fitted_values",
    "sigma2",
    "pseudo_r_squared",
    "method",
    "robust",
    "n_obs",
    "alpha",
];

/// Frozen fitted Kelejian–Prucha Spatial GM / 2SLS / GSTSLS model (`so_spatial::SpatialGmFit`).
#[pyclass(
    frozen,
    mapping,
    name = "SpatialGmResult",
    module = "statoxide.spatial"
)]
pub(crate) struct PySpatialGmResult {
    inner: SpatialGmFit,
}

impl PyRichFit for PySpatialGmResult {
    fn summary_table(&self) -> SummaryTable {
        self.inner.summary()
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.inner.fit_diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.inner.names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.inner.coefficients
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.inner.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.inner.z_stats
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.inner.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        None
    }
}

impl PyReadonlyMapping for PySpatialGmResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SPATIAL_GM_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("beta", vec_f64_to_pyarray1(py, self.inner.beta.clone()))?;
        out.set_item("rho", self.inner.rho)?;
        out.set_item("lambda", self.inner.lambda)?;
        out.set_item(
            "coefficients",
            vec_f64_to_pyarray1(py, self.inner.coefficients.clone()),
        )?;
        out.set_item("names", self.inner.names.clone())?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item(
            "z_stats",
            vec_f64_to_pyarray1(py, self.inner.z_stats.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov())?)?;
        out.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        out.set_item(
            "fitted_values",
            vec_f64_to_pyarray1(py, self.inner.fitted_values.clone()),
        )?;
        out.set_item("sigma2", self.inner.sigma2)?;
        out.set_item("pseudo_r_squared", self.inner.pseudo_r_squared)?;
        out.set_item("method", spatial_gm_method_str(self.inner.method))?;
        out.set_item("robust", self.inner.robust)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("alpha", self.inner.alpha)?;
        Ok(out)
    }
}

#[pymethods]
impl PySpatialGmResult {
    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta.clone())
    }

    #[getter]
    fn rho(&self) -> Option<f64> {
        self.inner.rho
    }

    #[getter]
    fn lambda_(&self) -> Option<f64> {
        self.inner.lambda
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.coefficients.clone())
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn z_stats<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.z_stats.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted_values.clone())
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }

    #[getter]
    fn pseudo_r_squared(&self) -> f64 {
        self.inner.pseudo_r_squared
    }

    #[getter]
    fn method(&self) -> &'static str {
        spatial_gm_method_str(self.inner.method)
    }

    #[getter]
    fn robust(&self) -> bool {
        self.inner.robust
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    /// Predict responses on `x` (pass `weights` when `rho` is estimated).
    #[pyo3(signature = (x, *, weights = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        weights: Option<&PySpatialWeights>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_design_2d_no_bool(x, "x")?;
        let x_ref = x_mat.as_mat_ref()?;
        let inner = &self.inner;
        let w_ref = weights.map(|w| &w.inner);
        let out = py
            .detach(|| inner.predict(x_ref, w_ref))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
    }

    /// Export structural parameters as a composable AutoInfer 2.0 `EstimateVec`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    #[pyo3(signature = (*, conf_int = true, level = 0.95))]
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "SpatialGmResult(method={:?}, n_obs={}, rho={:?}, lambda={:?})",
            spatial_gm_method_str(self.inner.method),
            self.inner.n_obs,
            self.inner.rho,
            self.inner.lambda
        )
    }
}

// ============================================================================
// 17-18. GWR & MGWR Result Handles
// ============================================================================

const GWR_KEYS: &[&str] = &[
    "params",
    "std_errors",
    "t_values",
    "p_values",
    "fitted_values",
    "residuals",
    "hat_diag",
    "bandwidth",
    "adaptive",
    "kernel",
    "criterion",
    "enp",
    "tr_sts",
    "df_resid",
    "sigma2",
    "rss",
    "r_squared",
    "adj_r_squared",
    "aicc",
    "cv_score",
    "names",
    "n_obs",
    "alpha",
];

/// Frozen fitted Geographically Weighted Regression model (`so_spatial::GwrFit`).
#[pyclass(frozen, mapping, name = "GwrResult", module = "statoxide.spatial")]
pub(crate) struct PyGwrResult {
    inner: GwrFit,
}

impl PyReadonlyMapping for PyGwrResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(GWR_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("params", mat_to_pyarray2(py, self.inner.params.as_ref())?)?;
        out.set_item(
            "std_errors",
            mat_to_pyarray2(py, self.inner.std_errors.as_ref())?,
        )?;
        out.set_item(
            "t_values",
            mat_to_pyarray2(py, self.inner.t_values.as_ref())?,
        )?;
        out.set_item(
            "p_values",
            mat_to_pyarray2(py, self.inner.p_values.as_ref())?,
        )?;
        out.set_item(
            "fitted_values",
            vec_f64_to_pyarray1(py, self.inner.fitted_values.clone()),
        )?;
        out.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        out.set_item(
            "hat_diag",
            vec_f64_to_pyarray1(py, self.inner.hat_diag.clone()),
        )?;
        out.set_item("bandwidth", self.inner.bandwidth)?;
        out.set_item("adaptive", self.inner.adaptive)?;
        out.set_item("kernel", gwr_kernel_str(self.inner.kernel))?;
        out.set_item("criterion", gwr_criterion_str(self.inner.criterion))?;
        out.set_item("enp", self.inner.enp)?;
        out.set_item("tr_sts", self.inner.tr_sts)?;
        out.set_item("df_resid", self.inner.df_resid)?;
        out.set_item("sigma2", self.inner.sigma2)?;
        out.set_item("rss", self.inner.rss)?;
        out.set_item("r_squared", self.inner.r_squared)?;
        out.set_item("adj_r_squared", self.inner.adj_r_squared)?;
        out.set_item("aicc", self.inner.aicc)?;
        out.set_item("cv_score", self.inner.cv_score)?;
        out.set_item("names", self.inner.names.clone())?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("alpha", self.inner.alpha)?;
        Ok(out)
    }
}

#[pymethods]
impl PyGwrResult {
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.params.as_ref())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.std_errors.as_ref())
    }

    #[getter]
    fn t_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.t_values.as_ref())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.p_values.as_ref())
    }

    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted_values.clone())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn hat_diag<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.hat_diag.clone())
    }

    #[getter]
    fn bandwidth(&self) -> f64 {
        self.inner.bandwidth
    }

    #[getter]
    fn adaptive(&self) -> bool {
        self.inner.adaptive
    }

    #[getter]
    fn kernel(&self) -> &'static str {
        gwr_kernel_str(self.inner.kernel)
    }

    #[getter]
    fn criterion(&self) -> &'static str {
        gwr_criterion_str(self.inner.criterion)
    }

    #[getter]
    fn enp(&self) -> f64 {
        self.inner.enp
    }

    #[getter]
    fn tr_sts(&self) -> f64 {
        self.inner.tr_sts
    }

    #[getter]
    fn df_resid(&self) -> f64 {
        self.inner.df_resid
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }

    #[getter]
    fn rss(&self) -> f64 {
        self.inner.rss
    }

    #[getter]
    fn r_squared(&self) -> f64 {
        self.inner.r_squared
    }

    #[getter]
    fn adj_r_squared(&self) -> f64 {
        self.inner.adj_r_squared
    }

    #[getter]
    fn aicc(&self) -> f64 {
        self.inner.aicc
    }

    #[getter]
    fn cv_score(&self) -> f64 {
        self.inner.cv_score
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    /// Out-of-sample local weighted regression prediction at `coords_new` with `x_new`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        coords_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_design_2d_no_bool(x_new, "x_new")?;
        let x_ref = x_mat.as_mat_ref()?;
        let c_mat = extract_design_2d_no_bool(coords_new, "coords_new")?;
        let c_ref = c_mat.as_mat_ref()?;
        let inner = &self.inner;
        let out = py
            .detach(|| inner.predict(x_ref, c_ref))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "GwrResult(n_obs={}, bw={:.3}, enp={:.2}, r_squared={:.4}, aicc={:.2})",
            self.inner.n_obs,
            self.inner.bandwidth,
            self.inner.enp,
            self.inner.r_squared,
            self.inner.aicc
        )
    }
}

const MGWR_KEYS: &[&str] = &[
    "params",
    "std_errors",
    "t_values",
    "p_values",
    "bandwidths",
    "enp_j",
    "enp",
    "tr_sts",
    "adj_alphas",
    "crit_t_values",
    "fitted_values",
    "residuals",
    "df_resid",
    "sigma2",
    "rss",
    "r_squared",
    "adj_r_squared",
    "aicc",
    "converged",
    "iterations",
    "names",
    "n_obs",
    "alpha",
];

/// Frozen fitted Multiscale GWR model (`so_spatial::MgwrFit`).
#[pyclass(frozen, mapping, name = "MgwrResult", module = "statoxide.spatial")]
pub(crate) struct PyMgwrResult {
    inner: MgwrFit,
}

impl PyReadonlyMapping for PyMgwrResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(MGWR_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("params", mat_to_pyarray2(py, self.inner.params.as_ref())?)?;
        out.set_item(
            "std_errors",
            mat_to_pyarray2(py, self.inner.std_errors.as_ref())?,
        )?;
        out.set_item(
            "t_values",
            mat_to_pyarray2(py, self.inner.t_values.as_ref())?,
        )?;
        out.set_item(
            "p_values",
            mat_to_pyarray2(py, self.inner.p_values.as_ref())?,
        )?;
        out.set_item(
            "bandwidths",
            vec_f64_to_pyarray1(py, self.inner.bandwidths.clone()),
        )?;
        out.set_item("enp_j", vec_f64_to_pyarray1(py, self.inner.enp_j.clone()))?;
        out.set_item("enp", self.inner.enp)?;
        out.set_item("tr_sts", self.inner.tr_sts)?;
        out.set_item(
            "adj_alphas",
            vec_f64_to_pyarray1(py, self.inner.adj_alphas.clone()),
        )?;
        out.set_item(
            "crit_t_values",
            vec_f64_to_pyarray1(py, self.inner.crit_t_values.clone()),
        )?;
        out.set_item(
            "fitted_values",
            vec_f64_to_pyarray1(py, self.inner.fitted_values.clone()),
        )?;
        out.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        out.set_item("df_resid", self.inner.df_resid)?;
        out.set_item("sigma2", self.inner.sigma2)?;
        out.set_item("rss", self.inner.rss)?;
        out.set_item("r_squared", self.inner.r_squared)?;
        out.set_item("adj_r_squared", self.inner.adj_r_squared)?;
        out.set_item("aicc", self.inner.aicc)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("names", self.inner.names.clone())?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("alpha", self.inner.alpha)?;
        Ok(out)
    }
}

#[pymethods]
impl PyMgwrResult {
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.params.as_ref())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.std_errors.as_ref())
    }

    #[getter]
    fn t_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.t_values.as_ref())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.p_values.as_ref())
    }

    #[getter]
    fn bandwidths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.bandwidths.clone())
    }

    #[getter]
    fn enp_j<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.enp_j.clone())
    }

    #[getter]
    fn enp(&self) -> f64 {
        self.inner.enp
    }

    #[getter]
    fn tr_sts(&self) -> f64 {
        self.inner.tr_sts
    }

    #[getter]
    fn adj_alphas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.adj_alphas.clone())
    }

    #[getter]
    fn crit_t_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.crit_t_values.clone())
    }

    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted_values.clone())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn df_resid(&self) -> f64 {
        self.inner.df_resid
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }

    #[getter]
    fn rss(&self) -> f64 {
        self.inner.rss
    }

    #[getter]
    fn r_squared(&self) -> f64 {
        self.inner.r_squared
    }

    #[getter]
    fn adj_r_squared(&self) -> f64 {
        self.inner.adj_r_squared
    }

    #[getter]
    fn aicc(&self) -> f64 {
        self.inner.aicc
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "MgwrResult(n_obs={}, converged={}, iter={}, enp={:.2}, r_squared={:.4})",
            self.inner.n_obs,
            self.inner.converged,
            self.inner.iterations,
            self.inner.enp,
            self.inner.r_squared
        )
    }
}

// ============================================================================
// 19-27. Geostatistics & 2D FEM SPDE Result Handles
// ============================================================================

const EMP_VARIOGRAM_KEYS: &[&str] = &[
    "lags",
    "semivariance",
    "pair_counts",
    "bin_edges",
    "estimator",
];

/// Frozen binned empirical semivariogram (`so_spatial::EmpiricalVariogram`).
#[pyclass(
    frozen,
    mapping,
    name = "EmpiricalVariogramResult",
    module = "statoxide.spatial"
)]
pub(crate) struct PyEmpiricalVariogramResult {
    inner: EmpiricalVariogram,
}

impl PyReadonlyMapping for PyEmpiricalVariogramResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(EMP_VARIOGRAM_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("lags", vec_f64_to_pyarray1(py, self.inner.lags.clone()))?;
        out.set_item(
            "semivariance",
            vec_f64_to_pyarray1(py, self.inner.semivariance.clone()),
        )?;
        out.set_item(
            "pair_counts",
            vec_usize_to_pyarray1(py, self.inner.pair_counts.clone())?,
        )?;
        out.set_item(
            "bin_edges",
            vec_f64_to_pyarray1(py, self.inner.bin_edges.clone()),
        )?;
        out.set_item("estimator", variogram_estimator_str(self.inner.estimator))?;
        Ok(out)
    }
}

#[pymethods]
impl PyEmpiricalVariogramResult {
    #[getter]
    fn lags<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.lags.clone())
    }

    #[getter]
    fn semivariance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.semivariance.clone())
    }

    #[getter]
    fn pair_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.pair_counts.clone())
    }

    #[getter]
    fn bin_edges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.bin_edges.clone())
    }

    #[getter]
    fn estimator(&self) -> &'static str {
        variogram_estimator_str(self.inner.estimator)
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "EmpiricalVariogramResult(n_bins={}, estimator={:?})",
            self.inner.lags.len(),
            variogram_estimator_str(self.inner.estimator)
        )
    }
}

const VARIOGRAM_FIT_KEYS: &[&str] = &[
    "model",
    "nu",
    "nugget",
    "partial_sill",
    "range",
    "sill",
    "wls_objective",
    "converged",
];

/// Frozen parametric isotropic semivariogram (`so_spatial::VariogramFit`).
#[pyclass(
    frozen,
    mapping,
    name = "VariogramFitResult",
    module = "statoxide.spatial"
)]
pub(crate) struct PyVariogramFitResult {
    inner: VariogramFit,
}

impl PyReadonlyMapping for PyVariogramFitResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(VARIOGRAM_FIT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("model", variogram_model_str(self.inner.model))?;
        out.set_item("nu", variogram_model_nu(self.inner.model))?;
        out.set_item("nugget", self.inner.nugget)?;
        out.set_item("partial_sill", self.inner.partial_sill)?;
        out.set_item("range", self.inner.range)?;
        out.set_item("sill", self.inner.sill)?;
        out.set_item("wls_objective", self.inner.wls_objective)?;
        out.set_item("converged", self.inner.converged)?;
        Ok(out)
    }
}

#[pymethods]
impl PyVariogramFitResult {
    /// Construct a validated parametric variogram directly from known parameters.
    #[staticmethod]
    #[pyo3(signature = (model, nugget, partial_sill, range, *, nu = 1.0))]
    fn new(
        model: &str,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] nugget: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] partial_sill: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] range: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] nu: f64,
    ) -> PyResult<Self> {
        let kind = parse_variogram_model_kind(model, nu)?;
        let fit = VariogramFit::new(kind, nugget, partial_sill, range).map_err(so_err_to_py)?;
        Ok(Self { inner: fit })
    }

    #[getter]
    fn model(&self) -> &'static str {
        variogram_model_str(self.inner.model)
    }

    #[getter]
    fn nu(&self) -> Option<f64> {
        variogram_model_nu(self.inner.model)
    }

    #[getter]
    fn nugget(&self) -> f64 {
        self.inner.nugget
    }

    #[getter]
    fn partial_sill(&self) -> f64 {
        self.inner.partial_sill
    }

    #[getter]
    fn range(&self) -> f64 {
        self.inner.range
    }

    #[getter]
    fn sill(&self) -> f64 {
        self.inner.sill
    }

    #[getter]
    fn wls_objective(&self) -> f64 {
        self.inner.wls_objective
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    /// Evaluate isotropic correlation `rho(h; range)`.
    fn correlation(&self, #[pyo3(from_py_with = extract_f64_no_bool_py)] h: f64) -> f64 {
        self.inner.correlation(h)
    }

    /// Evaluate semivariogram `gamma(h)`.
    fn semivariance(&self, #[pyo3(from_py_with = extract_f64_no_bool_py)] h: f64) -> f64 {
        self.inner.semivariance(h)
    }

    /// Evaluate covariance function `C(h)`.
    fn covariance(&self, #[pyo3(from_py_with = extract_f64_no_bool_py)] h: f64) -> f64 {
        self.inner.covariance(h)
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "VariogramFitResult(model={:?}, nugget={:.4}, partial_sill={:.4}, range={:.4})",
            variogram_model_str(self.inner.model),
            self.inner.nugget,
            self.inner.partial_sill,
            self.inner.range
        )
    }
}

const KRIGING_PRED_KEYS: &[&str] = &["mean", "variance", "std_error"];

/// Frozen Kriging or SPDE spatial prediction output (`so_spatial::KrigingPrediction`).
#[pyclass(
    frozen,
    mapping,
    name = "KrigingPredictionResult",
    module = "statoxide.spatial"
)]
pub(crate) struct PyKrigingPredictionResult {
    inner: KrigingPrediction,
}

impl PyReadonlyMapping for PyKrigingPredictionResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(KRIGING_PRED_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("mean", vec_f64_to_pyarray1(py, self.inner.mean.clone()))?;
        out.set_item(
            "variance",
            vec_f64_to_pyarray1(py, self.inner.variance.clone()),
        )?;
        out.set_item(
            "std_error",
            vec_f64_to_pyarray1(py, self.inner.std_error.clone()),
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyKrigingPredictionResult {
    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.mean.clone())
    }

    #[getter]
    fn variance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.variance.clone())
    }

    #[getter]
    fn std_error<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_error.clone())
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!("KrigingPredictionResult(n={})", self.inner.mean.len())
    }
}

const KRIGING_LOO_KEYS: &[&str] = &[
    "predicted",
    "residuals",
    "variance",
    "z_scores",
    "rmse",
    "mae",
    "mean_standardized_sq_error",
];

/// Frozen exact Dubrule (1983) leave-one-out cross-validation diagnostics (`so_spatial::KrigingLooCv`).
#[pyclass(
    frozen,
    mapping,
    name = "KrigingLooCvResult",
    module = "statoxide.spatial"
)]
pub(crate) struct PyKrigingLooCvResult {
    inner: KrigingLooCv,
}

impl PyReadonlyMapping for PyKrigingLooCvResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(KRIGING_LOO_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "predicted",
            vec_f64_to_pyarray1(py, self.inner.predicted.clone()),
        )?;
        out.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        out.set_item(
            "variance",
            vec_f64_to_pyarray1(py, self.inner.variance.clone()),
        )?;
        out.set_item(
            "z_scores",
            vec_f64_to_pyarray1(py, self.inner.z_scores.clone()),
        )?;
        out.set_item("rmse", self.inner.rmse)?;
        out.set_item("mae", self.inner.mae)?;
        out.set_item(
            "mean_standardized_sq_error",
            self.inner.mean_standardized_sq_error,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyKrigingLooCvResult {
    #[getter]
    fn predicted<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.predicted.clone())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn variance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.variance.clone())
    }

    #[getter]
    fn z_scores<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.z_scores.clone())
    }

    #[getter]
    fn rmse(&self) -> f64 {
        self.inner.rmse
    }

    #[getter]
    fn mae(&self) -> f64 {
        self.inner.mae
    }

    #[getter]
    fn mean_standardized_sq_error(&self) -> f64 {
        self.inner.mean_standardized_sq_error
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "KrigingLooCvResult(n={}, rmse={:.4}, msse={:.4})",
            self.inner.predicted.len(),
            self.inner.rmse,
            self.inner.mean_standardized_sq_error
        )
    }
}

const ORDINARY_KRIGING_KEYS: &[&str] = &["gls_mean", "variogram"];

/// Frozen fitted Ordinary Kriging interpolator (`so_spatial::OrdinaryKriging`).
#[pyclass(
    frozen,
    mapping,
    name = "OrdinaryKrigingResult",
    module = "statoxide.spatial"
)]
pub(crate) struct PyOrdinaryKrigingResult {
    inner: OrdinaryKriging,
}

impl PyReadonlyMapping for PyOrdinaryKrigingResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ORDINARY_KRIGING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("gls_mean", self.inner.gls_mean())?;
        let vgm = Py::new(
            py,
            PyVariogramFitResult {
                inner: self.inner.variogram(),
            },
        )?;
        out.set_item("variogram", vgm)?;
        Ok(out)
    }
}

#[pymethods]
impl PyOrdinaryKrigingResult {
    #[getter]
    fn gls_mean(&self) -> f64 {
        self.inner.gls_mean()
    }

    #[getter]
    fn variogram(&self) -> PyVariogramFitResult {
        PyVariogramFitResult {
            inner: self.inner.variogram(),
        }
    }

    /// Predict mean and kriging variance at `query_coords`.
    fn predict(
        &self,
        py: Python<'_>,
        query_coords: &Bound<'_, PyAny>,
    ) -> PyResult<PyKrigingPredictionResult> {
        let q_mat = extract_design_2d_no_bool(query_coords, "query_coords")?;
        let q_ref = q_mat.as_mat_ref()?;
        let inner = &self.inner;
        let pred = py.detach(|| inner.predict(q_ref)).map_err(so_err_to_py)?;
        Ok(PyKrigingPredictionResult { inner: pred })
    }

    /// Exact Dubrule (1983) leave-one-out cross-validation.
    fn loo_cv(&self, py: Python<'_>) -> PyResult<PyKrigingLooCvResult> {
        let inner = &self.inner;
        let cv = py.detach(|| inner.loo_cv()).map_err(so_err_to_py)?;
        Ok(PyKrigingLooCvResult { inner: cv })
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "OrdinaryKrigingResult(gls_mean={:.4}, model={:?})",
            self.inner.gls_mean(),
            variogram_model_str(self.inner.variogram().model)
        )
    }
}

const UNIVERSAL_KRIGING_KEYS: &[&str] = &["gls_beta", "variogram"];

/// Frozen fitted Universal Kriging interpolator (`so_spatial::UniversalKriging`).
#[pyclass(
    frozen,
    mapping,
    name = "UniversalKrigingResult",
    module = "statoxide.spatial"
)]
pub(crate) struct PyUniversalKrigingResult {
    inner: UniversalKriging,
}

impl PyReadonlyMapping for PyUniversalKrigingResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(UNIVERSAL_KRIGING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "gls_beta",
            vec_f64_to_pyarray1(py, self.inner.gls_beta().to_vec()),
        )?;
        let vgm = Py::new(
            py,
            PyVariogramFitResult {
                inner: self.inner.variogram(),
            },
        )?;
        out.set_item("variogram", vgm)?;
        Ok(out)
    }
}

#[pymethods]
impl PyUniversalKrigingResult {
    #[getter]
    fn gls_beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.gls_beta().to_vec())
    }

    #[getter]
    fn variogram(&self) -> PyVariogramFitResult {
        PyVariogramFitResult {
            inner: self.inner.variogram(),
        }
    }

    /// Predict mean and kriging variance at `query_coords` (with optional `query_drift`).
    #[pyo3(signature = (query_coords, *, query_drift = None))]
    fn predict(
        &self,
        py: Python<'_>,
        query_coords: &Bound<'_, PyAny>,
        query_drift: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyKrigingPredictionResult> {
        let q_mat = extract_design_2d_no_bool(query_coords, "query_coords")?;
        let q_ref = q_mat.as_mat_ref()?;
        let d_mat = match query_drift {
            Some(obj) => Some(extract_design_2d_no_bool(obj, "query_drift")?),
            None => None,
        };
        let d_ref = match &d_mat {
            Some(m) => Some(m.as_mat_ref()?),
            None => None,
        };
        let inner = &self.inner;
        let pred = py
            .detach(|| inner.predict(q_ref, d_ref))
            .map_err(so_err_to_py)?;
        Ok(PyKrigingPredictionResult { inner: pred })
    }

    /// Exact Dubrule (1983) leave-one-out cross-validation.
    fn loo_cv(&self, py: Python<'_>) -> PyResult<PyKrigingLooCvResult> {
        let inner = &self.inner;
        let cv = py.detach(|| inner.loo_cv()).map_err(so_err_to_py)?;
        Ok(PyKrigingLooCvResult { inner: cv })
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "UniversalKrigingResult(p_drift={}, model={:?})",
            self.inner.gls_beta().len(),
            variogram_model_str(self.inner.variogram().model)
        )
    }
}

const TRI_MESH_KEYS: &[&str] = &["n_vertices", "n_triangles", "vertices", "triangles"];

/// Frozen 2D triangular finite-element mesh (`so_spatial::TriangularMesh2d`).
#[pyclass(
    frozen,
    mapping,
    name = "TriangularMesh2d",
    module = "statoxide.spatial"
)]
pub(crate) struct PyTriangularMesh2d {
    inner: TriangularMesh2d,
}

impl PyReadonlyMapping for PyTriangularMesh2d {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(TRI_MESH_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n_vertices", self.inner.n_vertices())?;
        out.set_item("n_triangles", self.inner.n_triangles())?;
        out.set_item(
            "vertices",
            points_2d_to_pyarray2(py, self.inner.vertices())?,
        )?;
        out.set_item(
            "triangles",
            triangles_to_pyarray2(py, self.inner.triangles())?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyTriangularMesh2d {
    #[new]
    fn new(
        py: Python<'_>,
        vertices: &Bound<'_, PyAny>,
        triangles: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let verts = extract_points_2d(vertices, "vertices")?;
        let tris = extract_triangles(triangles)?;
        let mesh = py
            .detach(|| TriangularMesh2d::new(verts, tris))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: mesh })
    }

    /// Construct a regular triangulated rectangular grid of `nx x ny` vertices.
    #[staticmethod]
    #[pyo3(signature = (nx, ny, *, x_bounds = None, y_bounds = None))]
    fn from_regular_grid(
        py: Python<'_>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] nx: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] ny: usize,
        x_bounds: Option<&Bound<'_, PyAny>>,
        y_bounds: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let xb = match x_bounds {
            Some(obj) => extract_bounds_pair(obj, "x_bounds")?,
            None => (0.0, 1.0),
        };
        let yb = match y_bounds {
            Some(obj) => extract_bounds_pair(obj, "y_bounds")?,
            None => (0.0, 1.0),
        };
        let mesh = py
            .detach(|| TriangularMesh2d::from_regular_grid(nx, ny, xb, yb))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: mesh })
    }

    #[getter]
    fn n_vertices(&self) -> usize {
        self.inner.n_vertices()
    }

    #[getter]
    fn n_triangles(&self) -> usize {
        self.inner.n_triangles()
    }

    #[getter]
    fn vertices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        points_2d_to_pyarray2(py, self.inner.vertices())
    }

    #[getter]
    fn triangles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        triangles_to_pyarray2(py, self.inner.triangles())
    }

    /// Locate a 2D point inside the mesh, returning `(triangle_idx, barycentric_weights)` or `None`.
    fn barycentric_locate<'py>(
        &self,
        py: Python<'py>,
        point: &Bound<'py, PyAny>,
    ) -> PyResult<Option<(usize, Bound<'py, PyArray1<f64>>)>> {
        let pt = extract_point_2d(point, "point")?;
        Ok(self
            .inner
            .barycentric_locate(pt)
            .map(|(t_idx, bary)| (t_idx, vec_f64_to_pyarray1(py, bary.to_vec()))))
    }

    /// Build the sparse barycentric observation projection matrix `A` as a CSC dict.
    fn observation_matrix<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let pts = extract_points_2d(points, "points")?;
        let inner = &self.inner;
        let csc = py
            .detach(|| inner.observation_matrix(&pts))
            .map_err(so_err_to_py)?;
        sparse_csc_to_dict(py, &csc)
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "TriangularMesh2d(n_vertices={}, n_triangles={})",
            self.inner.n_vertices(),
            self.inner.n_triangles()
        )
    }
}

const FEM_SPDE_KEYS: &[&str] = &[
    "kappa",
    "tau",
    "theoretical_range",
    "theoretical_variance",
    "n_vertices",
    "n_triangles",
];

/// Frozen 2D FEM SPDE Matérn (`alpha=2, nu=1`) Gaussian Markov Random Field (`so_spatial::FemSpdeMatern`).
#[pyclass(frozen, mapping, name = "FemSpdeResult", module = "statoxide.spatial")]
pub(crate) struct PyFemSpdeResult {
    inner: FemSpdeMatern,
}

impl PyReadonlyMapping for PyFemSpdeResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(FEM_SPDE_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("kappa", self.inner.kappa())?;
        out.set_item("tau", self.inner.tau())?;
        out.set_item("theoretical_range", self.inner.theoretical_range())?;
        out.set_item("theoretical_variance", self.inner.theoretical_variance())?;
        out.set_item("n_vertices", self.inner.mesh().n_vertices())?;
        out.set_item("n_triangles", self.inner.mesh().n_triangles())?;
        Ok(out)
    }
}

#[pymethods]
impl PyFemSpdeResult {
    #[getter]
    fn kappa(&self) -> f64 {
        self.inner.kappa()
    }

    #[getter]
    fn tau(&self) -> f64 {
        self.inner.tau()
    }

    #[getter]
    fn theoretical_range(&self) -> f64 {
        self.inner.theoretical_range()
    }

    #[getter]
    fn theoretical_variance(&self) -> f64 {
        self.inner.theoretical_variance()
    }

    #[getter]
    fn n_vertices(&self) -> usize {
        self.inner.mesh().n_vertices()
    }

    #[getter]
    fn n_triangles(&self) -> usize {
        self.inner.mesh().n_triangles()
    }

    /// Exact log-determinant `ln det Q(kappa, tau)`.
    fn log_det(&self, py: Python<'_>) -> PyResult<f64> {
        let inner = &self.inner;
        py.detach(|| inner.precision_log_det())
            .map_err(so_err_to_py)
    }

    /// Exact prior marginal vertex variances `diag(Q^{-1})` via Takahashi selected inverse.
    fn prior_variances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let inner = &self.inner;
        let vars = py
            .detach(|| inner.prior_vertex_variances())
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, vars))
    }

    /// Materialize the lower-triangle sparse precision matrix `Q(kappa, tau)` as a CSC dict.
    fn precision_lower_csc<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let inner = &self.inner;
        let csc = py
            .detach(|| inner.precision_lower_csc())
            .map_err(so_err_to_py)?;
        sparse_csc_to_dict(py, &csc)
    }

    /// Return a new `FemSpdeResult` refactored at `(kappa, tau)` reusing the AMD symbolic analysis.
    fn with_params(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] kappa: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] tau: f64,
    ) -> PyResult<Self> {
        let mut cloned = self.inner.clone();
        py.detach(|| cloned.update_params(kappa, tau))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: cloned })
    }

    /// Condition the SPDE prior on Gaussian observations `y = A u + eps`, `Var(eps) = noise_var`.
    fn posterior(
        &self,
        py: Python<'_>,
        obs_points: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] noise_var: f64,
    ) -> PyResult<PySpdePosteriorResult> {
        let pts = extract_points_2d(obs_points, "obs_points")?;
        let y_arr = extract_array1_f64_no_bool(y, "y")?;
        let y_slice = y_arr.as_slice()?;
        let inner = &self.inner;
        let (post, vertex_variances) = py
            .detach(|| {
                let p = inner.condition(&pts, y_slice, noise_var)?;
                let vv = p.vertex_variances()?;
                Ok::<_, so_core::SoError>((p, vv))
            })
            .map_err(so_err_to_py)?;
        Ok(PySpdePosteriorResult {
            inner: post,
            vertex_variances,
        })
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "FemSpdeResult(n_vertices={}, kappa={:.4}, tau={:.4})",
            self.inner.mesh().n_vertices(),
            self.inner.kappa(),
            self.inner.tau()
        )
    }
}

const SPDE_POSTERIOR_KEYS: &[&str] =
    &["vertex_mean", "vertex_variances", "marginal_log_likelihood"];

/// Frozen posterior 2D FEM SPDE Matérn GMRF (`so_spatial::SpdePosterior`).
#[pyclass(
    frozen,
    mapping,
    name = "SpdePosteriorResult",
    module = "statoxide.spatial"
)]
pub(crate) struct PySpdePosteriorResult {
    inner: SpdePosterior,
    vertex_variances: Vec<f64>,
}

impl PyReadonlyMapping for PySpdePosteriorResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SPDE_POSTERIOR_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "vertex_mean",
            vec_f64_to_pyarray1(py, self.inner.vertex_mean().to_vec()),
        )?;
        out.set_item(
            "vertex_variances",
            vec_f64_to_pyarray1(py, self.vertex_variances.clone()),
        )?;
        out.set_item(
            "marginal_log_likelihood",
            self.inner.marginal_log_likelihood(),
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PySpdePosteriorResult {
    #[getter]
    fn vertex_mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.vertex_mean().to_vec())
    }

    #[getter]
    fn vertex_variances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.vertex_variances.clone())
    }

    #[getter]
    fn marginal_log_likelihood(&self) -> f64 {
        self.inner.marginal_log_likelihood()
    }

    /// Predict posterior mean and exact continuous pointwise variance at `query_points`.
    fn predict(
        &self,
        py: Python<'_>,
        query_points: &Bound<'_, PyAny>,
    ) -> PyResult<PyKrigingPredictionResult> {
        let pts = extract_points_2d(query_points, "query_points")?;
        let inner = &self.inner;
        let pred = py.detach(|| inner.predict(&pts)).map_err(so_err_to_py)?;
        Ok(PyKrigingPredictionResult { inner: pred })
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "SpdePosteriorResult(n_vertices={}, mll={:.4})",
            self.inner.vertex_mean().len(),
            self.inner.marginal_log_likelihood()
        )
    }
}

// ============================================================================
// Module-level functions
// ============================================================================

/// Evaluate `ln |det(I - rho W)|` and its derivative with respect to `rho`.
#[pyfunction]
#[pyo3(signature = (weights, rho, *, method = "auto", order = None, n_probes = None, seed = 42))]
fn spatial_log_det(
    py: Python<'_>,
    weights: &PySpatialWeights,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] rho: f64,
    method: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] order: Option<usize>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] n_probes: Option<usize>,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyLogDetResult> {
    let m = parse_log_det_method(method, order, n_probes, seed)?;
    let w = &weights.inner;
    let res = py
        .detach(|| core_spatial_log_det(w, rho, m))
        .map_err(so_err_to_py)?;
    Ok(PyLogDetResult { inner: res })
}

/// Compute global Moran's I spatial autocorrelation test.
#[pyfunction]
#[pyo3(signature = (x, weights, *, assumption = "randomization", alternative = "two-sided", permutations = 0, seed = 42))]
fn moran_i(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    assumption: &str,
    alternative: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] permutations: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyMoranResult> {
    let x_arr = extract_array1_f64_no_bool(x, "x")?;
    let x_slice = x_arr.as_slice()?;
    let cfg = EsdaConfig {
        assumption: parse_variance_assumption(assumption)?,
        alternative: parse_alternative(alternative)?,
        permutations,
        seed,
    };
    let w = &weights.inner;
    let res = py
        .detach(|| core_moran_i(x_slice, w, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyMoranResult { inner: res })
}

/// Compute Local Moran's I_i (LISA) with HH/LH/LL/HL quadrants, conditional permutations, and BH-FDR.
#[pyfunction]
#[pyo3(signature = (x, weights, *, assumption = "randomization", conditional = true, mlvar = true, permutations = 999, seed = 42, alpha = 0.05))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors spdep::localmoran and LisaConfig options"
)]
fn local_moran_lisa(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    assumption: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] conditional: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] mlvar: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] permutations: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyLisaResult> {
    let x_arr = extract_array1_f64_no_bool(x, "x")?;
    let x_slice = x_arr.as_slice()?;
    let cfg = LisaConfig {
        assumption: parse_variance_assumption(assumption)?,
        conditional,
        mlvar,
        permutations,
        seed,
        alpha,
    };
    let w = &weights.inner;
    let res = py
        .detach(|| core_local_moran_lisa(x_slice, w, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyLisaResult { inner: res })
}

/// Compute Bivariate Global Moran's I_xy (`esda.Moran_BV` parity).
#[pyfunction]
#[pyo3(signature = (x, y, weights, *, assumption = "randomization", alternative = "two-sided", permutations = 0, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors bivariate_moran and EsdaConfig options"
)]
fn bivariate_moran(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    assumption: &str,
    alternative: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] permutations: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyMoranResult> {
    let x_arr = extract_array1_f64_no_bool(x, "x")?;
    let x_slice = x_arr.as_slice()?;
    let y_arr = extract_array1_f64_no_bool(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let cfg = EsdaConfig {
        assumption: parse_variance_assumption(assumption)?,
        alternative: parse_alternative(alternative)?,
        permutations,
        seed,
    };
    let w = &weights.inner;
    let res = py
        .detach(|| core_bivariate_moran(x_slice, y_slice, w, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyMoranResult { inner: res })
}

/// Compute global Geary's C spatial autocorrelation test.
#[pyfunction]
#[pyo3(signature = (x, weights, *, assumption = "randomization", alternative = "two-sided", permutations = 0, seed = 42))]
fn geary_c(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    assumption: &str,
    alternative: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] permutations: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyGearyResult> {
    let x_arr = extract_array1_f64_no_bool(x, "x")?;
    let x_slice = x_arr.as_slice()?;
    let cfg = EsdaConfig {
        assumption: parse_variance_assumption(assumption)?,
        alternative: parse_alternative(alternative)?,
        permutations,
        seed,
    };
    let w = &weights.inner;
    let res = py
        .detach(|| core_geary_c(x_slice, w, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyGearyResult { inner: res })
}

/// Compute global Getis–Ord general G spatial clustering statistic (`x >= 0`).
#[pyfunction]
#[pyo3(signature = (x, weights, *, alternative = "two-sided", permutations = 0, seed = 42))]
fn getis_ord_g(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    alternative: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] permutations: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyGetisOrdGResult> {
    let x_arr = extract_array1_f64_no_bool(x, "x")?;
    let x_slice = x_arr.as_slice()?;
    let cfg = EsdaConfig {
        assumption: VarianceAssumption::Randomization,
        alternative: parse_alternative(alternative)?,
        permutations,
        seed,
    };
    let w = &weights.inner;
    let res = py
        .detach(|| core_getis_ord_g(x_slice, w, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyGetisOrdGResult { inner: res })
}

/// Compute local Getis–Ord G_i (`star=False`) or G_i* (`star=True`).
#[pyfunction]
#[pyo3(signature = (x, weights, *, star = true, self_weight = 1.0, permutations = 0, seed = 42))]
fn getis_ord_gi_star(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    #[pyo3(from_py_with = extract_strict_bool_py)] star: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] self_weight: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] permutations: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyGetisOrdLocalResult> {
    let x_arr = extract_array1_f64_no_bool(x, "x")?;
    let x_slice = x_arr.as_slice()?;
    let w = &weights.inner;
    let res = py
        .detach(|| core_getis_ord_gi_star(x_slice, w, star, self_weight, permutations, seed))
        .map_err(so_err_to_py)?;
    Ok(PyGetisOrdLocalResult { inner: res })
}

/// Compute binary Join Count tests (`BB`, `WW`, `BW`) under `'free'` or `'non_free'` sampling.
#[pyfunction]
#[pyo3(signature = (x, weights, *, sampling = "non_free", p_black = None, permutations = 0, seed = 42))]
fn join_counts(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    sampling: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] p_black: Option<f64>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] permutations: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyJoinCountsResult> {
    let x_bool = extract_bool_vec(x)?;
    let samp = parse_join_sampling(sampling)?;
    let w = &weights.inner;
    let res = py
        .detach(|| core_join_counts(&x_bool, w, samp, p_black, permutations, seed))
        .map_err(so_err_to_py)?;
    Ok(PyJoinCountsResult { inner: res })
}

/// Compute all 5 Anselin (1996) Lagrange Multiplier spatial specification diagnostics.
#[pyfunction]
fn spatial_lm_tests(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
) -> PyResult<PySpatialLmTestsResult> {
    let y_arr = extract_array1_f64_no_bool(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let x_mat = extract_design_2d_no_bool(x, "x")?;
    let x_ref = x_mat.as_mat_ref()?;
    let w = &weights.inner;
    let res = py
        .detach(|| core_spatial_lm_tests(y_slice, x_ref, w))
        .map_err(so_err_to_py)?;
    Ok(PySpatialLmTestsResult { inner: res })
}

/// Fit an SLX (Spatially Lagged X) linear regression model.
#[pyfunction]
#[pyo3(signature = (y, x, weights, *, col_names = None, alpha = 0.05))]
fn fit_slx(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    col_names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PySlxResult> {
    let y_arr = extract_array1_f64_no_bool(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let x_mat = extract_design_2d_no_bool(x, "x")?;
    let x_ref = x_mat.as_mat_ref()?;
    let w = &weights.inner;
    let fit = py
        .detach(|| SlxModel::fit(y_slice, x_ref, w, col_names, alpha))
        .map_err(so_err_to_py)?;
    Ok(PySlxResult { inner: fit })
}

/// Fit an SLX model from a Wilkinson–Rogers formula and DataFrame/table.
#[pyfunction]
#[pyo3(signature = (formula, data, weights, *, missing = "raise", alpha = 0.05))]
fn fit_slx_formula(
    py: Python<'_>,
    formula: &str,
    data: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    missing: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PySlxResult> {
    let table = extract_table(py, data)?;
    let mp: MissingPolicy = parse_missing_policy(missing)?;
    let view = table.as_view();
    let w = &weights.inner;
    let fit = py
        .detach(|| SlxModel::fit_formula(formula, &view, w, mp, alpha))
        .map_err(so_err_to_py)?;
    Ok(PySlxResult { inner: fit })
}

/// Fit a Spatial Autoregressive Lag (SAR) model via concentrated profile MLE.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    weights,
    *,
    log_det = "auto",
    log_det_order = None,
    log_det_probes = None,
    tol = 1e-8,
    max_iter = 200,
    alpha = 0.05,
    hutchinson_probes = 64,
    seed = 42,
    col_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors SpatialMlConfig options for SAR profile MLE"
)]
fn fit_sar(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    log_det: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_order: Option<usize>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_probes: Option<usize>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hutchinson_probes: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    col_names: Option<Vec<String>>,
) -> PyResult<PySarResult> {
    let y_arr = extract_array1_f64_no_bool(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let x_mat = extract_design_2d_no_bool(x, "x")?;
    let x_ref = x_mat.as_mat_ref()?;
    let cfg = build_spatial_ml_config(
        log_det,
        log_det_order,
        log_det_probes,
        tol,
        max_iter,
        alpha,
        hutchinson_probes,
        seed,
        col_names,
    )?;
    let w = &weights.inner;
    let fit = py
        .detach(|| SarModel::fit(y_slice, x_ref, w, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySarResult { inner: fit })
}

/// Fit a SAR model from a Wilkinson–Rogers formula and DataFrame/table.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    weights,
    *,
    missing = "raise",
    log_det = "auto",
    log_det_order = None,
    log_det_probes = None,
    tol = 1e-8,
    max_iter = 200,
    alpha = 0.05,
    hutchinson_probes = 64,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors SpatialMlConfig options for formula SAR profile MLE"
)]
fn fit_sar_formula(
    py: Python<'_>,
    formula: &str,
    data: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    missing: &str,
    log_det: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_order: Option<usize>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_probes: Option<usize>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hutchinson_probes: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PySarResult> {
    let table = extract_table(py, data)?;
    let mp = parse_missing_policy(missing)?;
    let cfg = build_spatial_ml_config(
        log_det,
        log_det_order,
        log_det_probes,
        tol,
        max_iter,
        alpha,
        hutchinson_probes,
        seed,
        None,
    )?;
    let view = table.as_view();
    let w = &weights.inner;
    let fit = py
        .detach(|| SarModel::fit_formula(formula, &view, w, mp, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySarResult { inner: fit })
}

/// Fit a Spatial Durbin Model (SDM) via concentrated profile MLE.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    weights,
    *,
    log_det = "auto",
    log_det_order = None,
    log_det_probes = None,
    tol = 1e-8,
    max_iter = 200,
    alpha = 0.05,
    hutchinson_probes = 64,
    seed = 42,
    col_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors SpatialMlConfig options for SDM profile MLE"
)]
fn fit_sdm(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    log_det: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_order: Option<usize>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_probes: Option<usize>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hutchinson_probes: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    col_names: Option<Vec<String>>,
) -> PyResult<PySdmResult> {
    let y_arr = extract_array1_f64_no_bool(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let x_mat = extract_design_2d_no_bool(x, "x")?;
    let x_ref = x_mat.as_mat_ref()?;
    let cfg = build_spatial_ml_config(
        log_det,
        log_det_order,
        log_det_probes,
        tol,
        max_iter,
        alpha,
        hutchinson_probes,
        seed,
        col_names,
    )?;
    let w = &weights.inner;
    let fit = py
        .detach(|| SdmModel::fit(y_slice, x_ref, w, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySdmResult { inner: fit })
}

/// Fit an SDM model from a Wilkinson–Rogers formula and DataFrame/table.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    weights,
    *,
    missing = "raise",
    log_det = "auto",
    log_det_order = None,
    log_det_probes = None,
    tol = 1e-8,
    max_iter = 200,
    alpha = 0.05,
    hutchinson_probes = 64,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors SpatialMlConfig options for formula SDM profile MLE"
)]
fn fit_sdm_formula(
    py: Python<'_>,
    formula: &str,
    data: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    missing: &str,
    log_det: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_order: Option<usize>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_probes: Option<usize>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hutchinson_probes: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PySdmResult> {
    let table = extract_table(py, data)?;
    let mp = parse_missing_policy(missing)?;
    let cfg = build_spatial_ml_config(
        log_det,
        log_det_order,
        log_det_probes,
        tol,
        max_iter,
        alpha,
        hutchinson_probes,
        seed,
        None,
    )?;
    let view = table.as_view();
    let w = &weights.inner;
    let fit = py
        .detach(|| SdmModel::fit_formula(formula, &view, w, mp, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySdmResult { inner: fit })
}

/// Fit a Spatial Error Model (SEM) via concentrated profile MLE.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    weights,
    *,
    log_det = "auto",
    log_det_order = None,
    log_det_probes = None,
    tol = 1e-8,
    max_iter = 200,
    alpha = 0.05,
    hutchinson_probes = 64,
    seed = 42,
    col_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors SpatialMlConfig options for SEM profile MLE"
)]
fn fit_sem(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    log_det: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_order: Option<usize>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_probes: Option<usize>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hutchinson_probes: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    col_names: Option<Vec<String>>,
) -> PyResult<PySemResult> {
    let y_arr = extract_array1_f64_no_bool(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let x_mat = extract_design_2d_no_bool(x, "x")?;
    let x_ref = x_mat.as_mat_ref()?;
    let cfg = build_spatial_ml_config(
        log_det,
        log_det_order,
        log_det_probes,
        tol,
        max_iter,
        alpha,
        hutchinson_probes,
        seed,
        col_names,
    )?;
    let w = &weights.inner;
    let fit = py
        .detach(|| SemModel::fit(y_slice, x_ref, w, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySemResult { inner: fit })
}

/// Fit an SEM model from a Wilkinson–Rogers formula and DataFrame/table.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    weights,
    *,
    missing = "raise",
    log_det = "auto",
    log_det_order = None,
    log_det_probes = None,
    tol = 1e-8,
    max_iter = 200,
    alpha = 0.05,
    hutchinson_probes = 64,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors SpatialMlConfig options for formula SEM profile MLE"
)]
fn fit_sem_formula(
    py: Python<'_>,
    formula: &str,
    data: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    missing: &str,
    log_det: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_order: Option<usize>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_probes: Option<usize>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hutchinson_probes: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PySemResult> {
    let table = extract_table(py, data)?;
    let mp = parse_missing_policy(missing)?;
    let cfg = build_spatial_ml_config(
        log_det,
        log_det_order,
        log_det_probes,
        tol,
        max_iter,
        alpha,
        hutchinson_probes,
        seed,
        None,
    )?;
    let view = table.as_view();
    let w = &weights.inner;
    let fit = py
        .detach(|| SemModel::fit_formula(formula, &view, w, mp, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySemResult { inner: fit })
}

/// Fit a combined SARAR / SAC model (`w_err` defaults to `w_lag` when `None`).
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    w_lag,
    w_err = None,
    *,
    log_det = "auto",
    log_det_order = None,
    log_det_probes = None,
    tol = 1e-8,
    max_iter = 200,
    alpha = 0.05,
    hutchinson_probes = 64,
    seed = 42,
    col_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors SpatialMlConfig options for SARAR / SAC profile MLE"
)]
fn fit_sarar(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    w_lag: &PySpatialWeights,
    w_err: Option<&PySpatialWeights>,
    log_det: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_order: Option<usize>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_probes: Option<usize>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hutchinson_probes: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    col_names: Option<Vec<String>>,
) -> PyResult<PySararResult> {
    let y_arr = extract_array1_f64_no_bool(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let x_mat = extract_design_2d_no_bool(x, "x")?;
    let x_ref = x_mat.as_mat_ref()?;
    let cfg = build_spatial_ml_config(
        log_det,
        log_det_order,
        log_det_probes,
        tol,
        max_iter,
        alpha,
        hutchinson_probes,
        seed,
        col_names,
    )?;
    let wl = &w_lag.inner;
    let we = w_err.map_or(wl, |w| &w.inner);
    let fit = py
        .detach(|| SararModel::fit(y_slice, x_ref, wl, we, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySararResult { inner: fit })
}

/// Fit a SARAR / SAC model from a Wilkinson–Rogers formula and DataFrame/table.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    w_lag,
    w_err = None,
    *,
    missing = "raise",
    log_det = "auto",
    log_det_order = None,
    log_det_probes = None,
    tol = 1e-8,
    max_iter = 200,
    alpha = 0.05,
    hutchinson_probes = 64,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors SpatialMlConfig options for formula SARAR / SAC profile MLE"
)]
fn fit_sarar_formula(
    py: Python<'_>,
    formula: &str,
    data: &Bound<'_, PyAny>,
    w_lag: &PySpatialWeights,
    w_err: Option<&PySpatialWeights>,
    missing: &str,
    log_det: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_order: Option<usize>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] log_det_probes: Option<usize>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] hutchinson_probes: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PySararResult> {
    let table = extract_table(py, data)?;
    let mp = parse_missing_policy(missing)?;
    let cfg = build_spatial_ml_config(
        log_det,
        log_det_order,
        log_det_probes,
        tol,
        max_iter,
        alpha,
        hutchinson_probes,
        seed,
        None,
    )?;
    let view = table.as_view();
    let wl = &w_lag.inner;
    let we = w_err.map_or(wl, |w| &w.inner);
    let fit = py
        .detach(|| SararModel::fit_formula(formula, &view, wl, we, mp, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySararResult { inner: fit })
}

/// Fit a Kelejian–Prucha spatial IV / GMM model (`lag_2sls`, `error_gm`, `error_gm_het`, `combo_gstsls`).
#[pyfunction]
#[pyo3(signature = (y, x, weights, *, method = "combo_gstsls", robust = true, w_lags = 2, alpha = 0.05, col_names = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors SpatialGmConfig options for Kelejian-Prucha IV/GMM estimators"
)]
fn fit_spatial_gm(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    method: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] robust: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] w_lags: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<PySpatialGmResult> {
    let y_arr = extract_array1_f64_no_bool(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let x_mat = extract_design_2d_no_bool(x, "x")?;
    let x_ref = x_mat.as_mat_ref()?;
    let cfg = SpatialGmConfig {
        method: parse_spatial_gm_method(method)?,
        robust,
        w_lags,
        alpha,
        col_names,
    };
    let w = &weights.inner;
    let fit = py
        .detach(|| SpatialGmModel::fit(y_slice, x_ref, w, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySpatialGmResult { inner: fit })
}

/// Fit a Kelejian–Prucha spatial GM model from a Wilkinson–Rogers formula and DataFrame/table.
#[pyfunction]
#[pyo3(signature = (formula, data, weights, *, method = "combo_gstsls", robust = true, w_lags = 2, missing = "raise", alpha = 0.05))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors SpatialGmConfig options for formula Kelejian-Prucha IV/GMM estimators"
)]
fn fit_spatial_gm_formula(
    py: Python<'_>,
    formula: &str,
    data: &Bound<'_, PyAny>,
    weights: &PySpatialWeights,
    method: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] robust: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] w_lags: usize,
    missing: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PySpatialGmResult> {
    let table = extract_table(py, data)?;
    let mp = parse_missing_policy(missing)?;
    let cfg = SpatialGmConfig {
        method: parse_spatial_gm_method(method)?,
        robust,
        w_lags,
        alpha,
        col_names: None,
    };
    let view = table.as_view();
    let w = &weights.inner;
    let fit = py
        .detach(|| SpatialGmModel::fit_formula(formula, &view, w, mp, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySpatialGmResult { inner: fit })
}

/// Fit a Geographically Weighted Regression (GWR) model.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    coords,
    *,
    kernel = "bisquare",
    adaptive = true,
    bandwidth = None,
    criterion = "aicc",
    sigma_mode = "normalized_trace",
    alpha = 0.05,
    tol = 1e-4,
    max_iter = 120,
    col_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors GwrConfig hyperparameters for GWR estimation"
)]
fn fit_gwr(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    coords: &Bound<'_, PyAny>,
    kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] adaptive: bool,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] bandwidth: Option<f64>,
    criterion: &str,
    sigma_mode: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    col_names: Option<Vec<String>>,
) -> PyResult<PyGwrResult> {
    let y_arr = extract_array1_f64_no_bool(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let x_mat = extract_design_2d_no_bool(x, "x")?;
    let x_ref = x_mat.as_mat_ref()?;
    let c_mat = extract_design_2d_no_bool(coords, "coords")?;
    let c_ref = c_mat.as_mat_ref()?;
    let cfg = GwrConfig {
        kernel: parse_gwr_kernel(kernel)?,
        adaptive,
        bandwidth,
        criterion: parse_gwr_criterion(criterion)?,
        sigma_mode: parse_gwr_sigma_mode(sigma_mode)?,
        alpha,
        tol,
        max_iter,
        col_names,
    };
    let fit = py
        .detach(|| GwrModel::fit(y_slice, x_ref, c_ref, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyGwrResult { inner: fit })
}

/// Fit a GWR model from a Wilkinson–Rogers formula and DataFrame/table.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    coords,
    *,
    kernel = "bisquare",
    adaptive = true,
    bandwidth = None,
    criterion = "aicc",
    sigma_mode = "normalized_trace",
    missing = "raise",
    alpha = 0.05,
    tol = 1e-4,
    max_iter = 120,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors GwrConfig hyperparameters for formula GWR estimation"
)]
fn fit_gwr_formula(
    py: Python<'_>,
    formula: &str,
    data: &Bound<'_, PyAny>,
    coords: &Bound<'_, PyAny>,
    kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] adaptive: bool,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] bandwidth: Option<f64>,
    criterion: &str,
    sigma_mode: &str,
    missing: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
) -> PyResult<PyGwrResult> {
    let table = extract_table(py, data)?;
    let c_mat = extract_design_2d_no_bool(coords, "coords")?;
    let c_ref = c_mat.as_mat_ref()?;
    let mp = parse_missing_policy(missing)?;
    let cfg = GwrConfig {
        kernel: parse_gwr_kernel(kernel)?,
        adaptive,
        bandwidth,
        criterion: parse_gwr_criterion(criterion)?,
        sigma_mode: parse_gwr_sigma_mode(sigma_mode)?,
        alpha,
        tol,
        max_iter,
        col_names: None,
    };
    let view = table.as_view();
    let fit = py
        .detach(|| GwrModel::fit_formula(formula, &view, c_ref, mp, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyGwrResult { inner: fit })
}

/// Fit a Multiscale Geographically Weighted Regression (MGWR) model.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    coords,
    *,
    kernel = "bisquare",
    adaptive = true,
    criterion = "aicc",
    sigma_mode = "simple_trace",
    convergence = "soc_f",
    tol = 1e-5,
    max_iter = 200,
    bw_tol = 1e-3,
    alpha = 0.05,
    col_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors MgwrConfig hyperparameters for multiscale GWR estimation"
)]
fn fit_mgwr(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    coords: &Bound<'_, PyAny>,
    kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] adaptive: bool,
    criterion: &str,
    sigma_mode: &str,
    convergence: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] bw_tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<PyMgwrResult> {
    let y_arr = extract_array1_f64_no_bool(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let x_mat = extract_design_2d_no_bool(x, "x")?;
    let x_ref = x_mat.as_mat_ref()?;
    let c_mat = extract_design_2d_no_bool(coords, "coords")?;
    let c_ref = c_mat.as_mat_ref()?;
    let cfg = MgwrConfig {
        kernel: parse_gwr_kernel(kernel)?,
        adaptive,
        criterion: parse_gwr_criterion(criterion)?,
        sigma_mode: parse_gwr_sigma_mode(sigma_mode)?,
        convergence: parse_mgwr_convergence(convergence)?,
        tol,
        max_iter,
        bw_tol,
        alpha,
        col_names,
    };
    let fit = py
        .detach(|| MgwrModel::fit(y_slice, x_ref, c_ref, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyMgwrResult { inner: fit })
}

/// Fit an MGWR model from a Wilkinson–Rogers formula and DataFrame/table.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    coords,
    *,
    kernel = "bisquare",
    adaptive = true,
    criterion = "aicc",
    sigma_mode = "simple_trace",
    convergence = "soc_f",
    missing = "raise",
    tol = 1e-5,
    max_iter = 200,
    bw_tol = 1e-3,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors MgwrConfig hyperparameters for formula multiscale GWR estimation"
)]
fn fit_mgwr_formula(
    py: Python<'_>,
    formula: &str,
    data: &Bound<'_, PyAny>,
    coords: &Bound<'_, PyAny>,
    kernel: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] adaptive: bool,
    criterion: &str,
    sigma_mode: &str,
    convergence: &str,
    missing: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] bw_tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyMgwrResult> {
    let table = extract_table(py, data)?;
    let c_mat = extract_design_2d_no_bool(coords, "coords")?;
    let c_ref = c_mat.as_mat_ref()?;
    let mp = parse_missing_policy(missing)?;
    let cfg = MgwrConfig {
        kernel: parse_gwr_kernel(kernel)?,
        adaptive,
        criterion: parse_gwr_criterion(criterion)?,
        sigma_mode: parse_gwr_sigma_mode(sigma_mode)?,
        convergence: parse_mgwr_convergence(convergence)?,
        tol,
        max_iter,
        bw_tol,
        alpha,
        col_names: None,
    };
    let view = table.as_view();
    let fit = py
        .detach(|| MgwrModel::fit_formula(formula, &view, c_ref, mp, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyMgwrResult { inner: fit })
}

/// Compute a binned empirical semivariogram (`'matheron'` or `'cressie_hawkins'`).
#[pyfunction]
#[pyo3(signature = (coords, z, *, n_bins = 15, max_dist = None, estimator = "matheron"))]
fn empirical_variogram(
    py: Python<'_>,
    coords: &Bound<'_, PyAny>,
    z: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_bins: usize,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] max_dist: Option<f64>,
    estimator: &str,
) -> PyResult<PyEmpiricalVariogramResult> {
    let c_mat = extract_design_2d_no_bool(coords, "coords")?;
    let c_ref = c_mat.as_mat_ref()?;
    let z_arr = extract_array1_f64_no_bool(z, "z")?;
    let z_slice = z_arr.as_slice()?;
    let est = parse_variogram_estimator(estimator)?;
    let res = py
        .detach(|| core_empirical_variogram(c_ref, z_slice, n_bins, max_dist, est))
        .map_err(so_err_to_py)?;
    Ok(PyEmpiricalVariogramResult { inner: res })
}

/// Fit a parametric isotropic variogram (`'spherical'`, `'exponential'`, `'gaussian'`, `'matern'`).
#[pyfunction]
#[pyo3(signature = (empirical, *, model = "spherical", nu = 1.0))]
fn fit_variogram(
    py: Python<'_>,
    empirical: &PyEmpiricalVariogramResult,
    model: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] nu: f64,
) -> PyResult<PyVariogramFitResult> {
    let kind = parse_variogram_model_kind(model, nu)?;
    let emp = &empirical.inner;
    let fit = py
        .detach(|| core_fit_variogram(emp, kind))
        .map_err(so_err_to_py)?;
    Ok(PyVariogramFitResult { inner: fit })
}

/// Fit an Ordinary Kriging interpolator on `(coords, z, variogram)`.
#[pyfunction]
fn fit_ordinary_kriging(
    py: Python<'_>,
    coords: &Bound<'_, PyAny>,
    z: &Bound<'_, PyAny>,
    variogram: &PyVariogramFitResult,
) -> PyResult<PyOrdinaryKrigingResult> {
    let c_mat = extract_design_2d_no_bool(coords, "coords")?;
    let c_ref = c_mat.as_mat_ref()?;
    let z_arr = extract_array1_f64_no_bool(z, "z")?;
    let z_slice = z_arr.as_slice()?;
    let vgm = variogram.inner;
    let ok = py
        .detach(|| OrdinaryKriging::fit(c_ref, z_slice, vgm))
        .map_err(so_err_to_py)?;
    Ok(PyOrdinaryKrigingResult { inner: ok })
}

/// Fit a Universal Kriging interpolator with either an explicit `drift` matrix or polynomial `degree` (`0`, `1`, or `2`).
#[pyfunction]
#[pyo3(signature = (coords, z, variogram, *, drift = None, degree = None))]
fn fit_universal_kriging(
    py: Python<'_>,
    coords: &Bound<'_, PyAny>,
    z: &Bound<'_, PyAny>,
    variogram: &PyVariogramFitResult,
    drift: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] degree: Option<usize>,
) -> PyResult<PyUniversalKrigingResult> {
    if drift.is_some() && degree.is_some() {
        return Err(PyValueError::new_err(
            "specify either `drift` or `degree`, not both",
        ));
    }
    let c_mat = extract_design_2d_no_bool(coords, "coords")?;
    let c_ref = c_mat.as_mat_ref()?;
    let z_arr = extract_array1_f64_no_bool(z, "z")?;
    let z_slice = z_arr.as_slice()?;
    let vgm = variogram.inner;
    let uk = match drift {
        Some(d_obj) => {
            let d_mat = extract_design_2d_no_bool(d_obj, "drift")?;
            let d_ref = d_mat.as_mat_ref()?;
            py.detach(|| UniversalKriging::fit(c_ref, z_slice, d_ref, vgm))
                .map_err(so_err_to_py)?
        }
        None => {
            let deg = degree.unwrap_or(1);
            py.detach(|| UniversalKriging::fit_polynomial(c_ref, z_slice, deg, vgm))
                .map_err(so_err_to_py)?
        }
    };
    Ok(PyUniversalKrigingResult { inner: uk })
}

/// Assemble and factor a 2D FEM SPDE Matérn (`nu=1`) GMRF from `(kappa, tau)` or `(range, marginal_std)`.
#[pyfunction]
#[pyo3(signature = (mesh, *, kappa = None, tau = None, range = None, marginal_std = None))]
fn fit_fem_spde(
    py: Python<'_>,
    mesh: &PyTriangularMesh2d,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] kappa: Option<f64>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] tau: Option<f64>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] range: Option<f64>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] marginal_std: Option<f64>,
) -> PyResult<PyFemSpdeResult> {
    let has_kt = kappa.is_some() || tau.is_some();
    let has_rs = range.is_some() || marginal_std.is_some();
    if has_kt && has_rs {
        return Err(PyValueError::new_err(
            "specify either (kappa, tau) or (range, marginal_std), not both",
        ));
    }
    let m_cloned = mesh.inner.clone();
    let spde = if has_kt {
        let k = kappa.ok_or_else(|| {
            PyValueError::new_err("both `kappa` and `tau` must be provided together")
        })?;
        let t = tau.ok_or_else(|| {
            PyValueError::new_err("both `kappa` and `tau` must be provided together")
        })?;
        py.detach(|| FemSpdeMatern::new(m_cloned, k, t))
            .map_err(so_err_to_py)?
    } else if has_rs {
        let r = range.ok_or_else(|| {
            PyValueError::new_err("both `range` and `marginal_std` must be provided together")
        })?;
        let s = marginal_std.ok_or_else(|| {
            PyValueError::new_err("both `range` and `marginal_std` must be provided together")
        })?;
        py.detach(|| FemSpdeMatern::from_range_and_sigma(m_cloned, r, s))
            .map_err(so_err_to_py)?
    } else {
        return Err(PyValueError::new_err(
            "specify either (kappa, tau) or (range, marginal_std)",
        ));
    };
    Ok(PyFemSpdeResult { inner: spde })
}

// ============================================================================
// Track 4 Slice 4D-1: 2D Spatial Point Processes (Ripley K/L, PCF g, CSR Envelopes)
// ============================================================================

fn parse_edge_correction(name: &str) -> PyResult<EdgeCorrection> {
    match name.to_ascii_lowercase().as_str() {
        "isotropic" | "iso" | "ripley" => Ok(EdgeCorrection::Isotropic),
        "translation" | "trans" => Ok(EdgeCorrection::Translation),
        "border" => Ok(EdgeCorrection::Border),
        "none" | "uncorrected" => Ok(EdgeCorrection::None),
        other => Err(PyValueError::new_err(format!(
            "invalid edge correction `{other}` (expected 'isotropic', 'translation', 'border', or 'none')"
        ))),
    }
}

fn edge_correction_str(corr: EdgeCorrection) -> &'static str {
    match corr {
        EdgeCorrection::Isotropic => "isotropic",
        EdgeCorrection::Translation => "translation",
        EdgeCorrection::Border => "border",
        EdgeCorrection::None => "none",
    }
}

fn parse_csr_summary(name: &str) -> PyResult<CsrEnvelopeSummary> {
    match name.to_ascii_lowercase().as_str() {
        "k" | "ripley_k" | "ripley-k" => Ok(CsrEnvelopeSummary::RipleyK),
        "l" | "ripley_l" | "ripley-l" => Ok(CsrEnvelopeSummary::RipleyL),
        "centered_l" | "centered-l" | "l_centered" | "l-centered" | "l_r" | "l-r" => {
            Ok(CsrEnvelopeSummary::CenteredL)
        }
        "g" | "pcf" | "pair_correlation_g" | "pair-correlation-g" => {
            Ok(CsrEnvelopeSummary::PairCorrelationG)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid CSR envelope summary `{other}` (expected 'k', 'l', 'centered_l', or 'g')"
        ))),
    }
}

fn csr_summary_str(summary: CsrEnvelopeSummary) -> &'static str {
    match summary {
        CsrEnvelopeSummary::RipleyK => "k",
        CsrEnvelopeSummary::RipleyL => "l",
        CsrEnvelopeSummary::CenteredL => "centered_l",
        CsrEnvelopeSummary::PairCorrelationG => "g",
    }
}

fn parse_csr_process(name: &str) -> PyResult<CsrProcessKind> {
    match name.to_ascii_lowercase().as_str() {
        "binomial_fixed_n" | "binomial-fixed-n" | "binomial" | "fixed_n" | "fixed-n" => {
            Ok(CsrProcessKind::BinomialFixedN)
        }
        "poisson" => Ok(CsrProcessKind::Poisson),
        other => Err(PyValueError::new_err(format!(
            "invalid CSR null process `{other}` (expected 'binomial_fixed_n' or 'poisson')"
        ))),
    }
}

fn rect_window_to_dict<'py>(py: Python<'py>, w: RectWindow) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("x_min", w.x_min)?;
    d.set_item("x_max", w.x_max)?;
    d.set_item("y_min", w.y_min)?;
    d.set_item("y_max", w.y_max)?;
    d.set_item("width", w.width())?;
    d.set_item("height", w.height())?;
    d.set_item("area", w.area())?;
    Ok(d)
}

fn extract_rect_window(
    window: Option<&Bound<'_, PyAny>>,
    coords: so_linalg::MatRef<'_, f64>,
) -> PyResult<RectWindow> {
    let Some(obj) = window else {
        return RectWindow::from_points_padded(coords, 0.0).map_err(so_err_to_py);
    };
    if obj.is_none() {
        return RectWindow::from_points_padded(coords, 0.0).map_err(so_err_to_py);
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        let get_f = |k: &str| -> PyResult<f64> {
            let val = d.get_item(k)?.ok_or_else(|| {
                PyValueError::new_err(format!("window dict missing required key `{k}`"))
            })?;
            extract_f64_no_bool_py(&val)
        };
        return RectWindow::new(
            get_f("x_min")?,
            get_f("x_max")?,
            get_f("y_min")?,
            get_f("y_max")?,
        )
        .map_err(so_err_to_py);
    }
    reject_bool_sequence(obj, "window")?;
    if let Ok(flat) = extract_f64_vec_no_bool(obj, "window") {
        if flat.len() == 4 {
            return RectWindow::new(flat[0], flat[1], flat[2], flat[3]).map_err(so_err_to_py);
        }
        return Err(PyValueError::new_err(format!(
            "`window` must be (x_min, x_max, y_min, y_max), ((x_min, x_max), (y_min, y_max)), or dict; got length {}",
            flat.len()
        )));
    }
    let items: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(
                "`window` must be (x_min, x_max, y_min, y_max), ((x_min, x_max), (y_min, y_max)), or dict",
            )
        })?
        .collect::<PyResult<Vec<_>>>()?;
    if items.len() == 2 {
        let (x_min, x_max) = extract_bounds_pair(&items[0], "window[0]")?;
        let (y_min, y_max) = extract_bounds_pair(&items[1], "window[1]")?;
        return RectWindow::new(x_min, x_max, y_min, y_max).map_err(so_err_to_py);
    }
    Err(PyValueError::new_err(
        "`window` must be (x_min, x_max, y_min, y_max), ((x_min, x_max), (y_min, y_max)), or dict",
    ))
}

const RIPLEY_K_MAPPING_KEYS: &[&str] = &[
    "radii",
    "k_hat",
    "k_theo",
    "correction",
    "intensity",
    "n_points",
    "window",
];

/// Frozen Ripley's $K(r)$ result handle returned by `ripley_k`.
#[pyclass(frozen, mapping, name = "RipleyKResult", module = "statoxide.spatial")]
struct PyRipleyKResult {
    inner: RipleyKResult,
}

impl PyReadonlyMapping for PyRipleyKResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(RIPLEY_K_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("radii", PyArray1::from_slice(py, &self.inner.radii))?;
        d.set_item("k_hat", PyArray1::from_slice(py, &self.inner.k_hat))?;
        d.set_item("k_theo", PyArray1::from_slice(py, &self.inner.k_theo))?;
        d.set_item("correction", edge_correction_str(self.inner.correction))?;
        d.set_item("intensity", self.inner.intensity)?;
        d.set_item("n_points", self.inner.n_points)?;
        d.set_item("window", rect_window_to_dict(py, self.inner.window)?)?;
        Ok(d)
    }
}

#[pymethods]
impl PyRipleyKResult {
    #[getter]
    fn radii<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.radii)
    }
    #[getter]
    fn k_hat<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.k_hat)
    }
    #[getter]
    fn k_theo<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.k_theo)
    }
    #[getter]
    fn correction(&self) -> &'static str {
        edge_correction_str(self.inner.correction)
    }
    #[getter]
    fn intensity(&self) -> f64 {
        self.inner.intensity
    }
    #[getter]
    fn n_points(&self) -> usize {
        self.inner.n_points
    }
    #[getter]
    fn window<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        rect_window_to_dict(py, self.inner.window)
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "RipleyKResult(n_points={}, n_radii={}, correction='{}', intensity={:.4})",
            self.inner.n_points,
            self.inner.radii.len(),
            edge_correction_str(self.inner.correction),
            self.inner.intensity,
        )
    }
}

const RIPLEY_L_MAPPING_KEYS: &[&str] = &[
    "radii",
    "l_hat",
    "l_centered",
    "k_hat",
    "correction",
    "intensity",
    "n_points",
    "window",
];

/// Frozen Besag's $L(r)$ result handle returned by `ripley_l`.
#[pyclass(frozen, mapping, name = "RipleyLResult", module = "statoxide.spatial")]
struct PyRipleyLResult {
    inner: RipleyLResult,
}

impl PyReadonlyMapping for PyRipleyLResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(RIPLEY_L_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("radii", PyArray1::from_slice(py, &self.inner.radii))?;
        d.set_item("l_hat", PyArray1::from_slice(py, &self.inner.l_hat))?;
        d.set_item(
            "l_centered",
            PyArray1::from_slice(py, &self.inner.l_centered),
        )?;
        d.set_item("k_hat", PyArray1::from_slice(py, &self.inner.k_hat))?;
        d.set_item("correction", edge_correction_str(self.inner.correction))?;
        d.set_item("intensity", self.inner.intensity)?;
        d.set_item("n_points", self.inner.n_points)?;
        d.set_item("window", rect_window_to_dict(py, self.inner.window)?)?;
        Ok(d)
    }
}

#[pymethods]
impl PyRipleyLResult {
    #[getter]
    fn radii<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.radii)
    }
    #[getter]
    fn l_hat<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.l_hat)
    }
    #[getter]
    fn l_centered<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.l_centered)
    }
    #[getter]
    fn k_hat<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.k_hat)
    }
    #[getter]
    fn correction(&self) -> &'static str {
        edge_correction_str(self.inner.correction)
    }
    #[getter]
    fn intensity(&self) -> f64 {
        self.inner.intensity
    }
    #[getter]
    fn n_points(&self) -> usize {
        self.inner.n_points
    }
    #[getter]
    fn window<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        rect_window_to_dict(py, self.inner.window)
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "RipleyLResult(n_points={}, n_radii={}, correction='{}', intensity={:.4})",
            self.inner.n_points,
            self.inner.radii.len(),
            edge_correction_str(self.inner.correction),
            self.inner.intensity,
        )
    }
}

const PAIR_CORRELATION_MAPPING_KEYS: &[&str] = &[
    "radii",
    "g_hat",
    "g_theo",
    "bandwidth",
    "correction",
    "intensity",
    "n_points",
    "window",
];

/// Frozen kernel pair-correlation function $g(r)$ result handle returned by `pair_correlation_g`.
#[pyclass(
    frozen,
    mapping,
    name = "PairCorrelationResult",
    module = "statoxide.spatial"
)]
struct PyPairCorrelationResult {
    inner: PairCorrelationResult,
}

impl PyReadonlyMapping for PyPairCorrelationResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(PAIR_CORRELATION_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("radii", PyArray1::from_slice(py, &self.inner.radii))?;
        d.set_item("g_hat", PyArray1::from_slice(py, &self.inner.g_hat))?;
        d.set_item("g_theo", PyArray1::from_slice(py, &self.inner.g_theo))?;
        d.set_item("bandwidth", self.inner.bandwidth)?;
        d.set_item("correction", edge_correction_str(self.inner.correction))?;
        d.set_item("intensity", self.inner.intensity)?;
        d.set_item("n_points", self.inner.n_points)?;
        d.set_item("window", rect_window_to_dict(py, self.inner.window)?)?;
        Ok(d)
    }
}

#[pymethods]
impl PyPairCorrelationResult {
    #[getter]
    fn radii<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.radii)
    }
    #[getter]
    fn g_hat<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.g_hat)
    }
    #[getter]
    fn g_theo<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.g_theo)
    }
    #[getter]
    fn bandwidth(&self) -> f64 {
        self.inner.bandwidth
    }
    #[getter]
    fn correction(&self) -> &'static str {
        edge_correction_str(self.inner.correction)
    }
    #[getter]
    fn intensity(&self) -> f64 {
        self.inner.intensity
    }
    #[getter]
    fn n_points(&self) -> usize {
        self.inner.n_points
    }
    #[getter]
    fn window<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        rect_window_to_dict(py, self.inner.window)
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "PairCorrelationResult(n_points={}, n_radii={}, bandwidth={:.4}, correction='{}')",
            self.inner.n_points,
            self.inner.radii.len(),
            self.inner.bandwidth,
            edge_correction_str(self.inner.correction),
        )
    }
}

const CSR_ENVELOPE_MAPPING_KEYS: &[&str] = &[
    "radii",
    "observed",
    "theoretical",
    "sim_mean",
    "pointwise_lower",
    "pointwise_upper",
    "global_lower",
    "global_upper",
    "mad_test",
    "dclf_test",
    "n_sim",
    "rank",
    "summary",
];

/// Frozen Complete Spatial Randomness (CSR) Monte Carlo envelope result handle returned by `csr_envelope`.
#[pyclass(
    frozen,
    mapping,
    name = "CsrEnvelopeResult",
    module = "statoxide.spatial"
)]
struct PyCsrEnvelopeResult {
    inner: CsrEnvelopeResult,
}

impl PyReadonlyMapping for PyCsrEnvelopeResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(CSR_ENVELOPE_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("radii", PyArray1::from_slice(py, &self.inner.radii))?;
        d.set_item("observed", PyArray1::from_slice(py, &self.inner.observed))?;
        d.set_item(
            "theoretical",
            PyArray1::from_slice(py, &self.inner.theoretical),
        )?;
        d.set_item("sim_mean", PyArray1::from_slice(py, &self.inner.sim_mean))?;
        d.set_item(
            "pointwise_lower",
            PyArray1::from_slice(py, &self.inner.pointwise_lower),
        )?;
        d.set_item(
            "pointwise_upper",
            PyArray1::from_slice(py, &self.inner.pointwise_upper),
        )?;
        d.set_item(
            "global_lower",
            PyArray1::from_slice(py, &self.inner.global_lower),
        )?;
        d.set_item(
            "global_upper",
            PyArray1::from_slice(py, &self.inner.global_upper),
        )?;
        d.set_item(
            "mad_test",
            hypothesis_test_to_dict(py, self.inner.mad_test.clone())?,
        )?;
        d.set_item(
            "dclf_test",
            hypothesis_test_to_dict(py, self.inner.dclf_test.clone())?,
        )?;
        d.set_item("n_sim", self.inner.n_sim)?;
        d.set_item("rank", self.inner.rank)?;
        d.set_item("summary", csr_summary_str(self.inner.summary))?;
        Ok(d)
    }
}

#[pymethods]
impl PyCsrEnvelopeResult {
    #[getter]
    fn radii<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.radii)
    }
    #[getter]
    fn observed<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.observed)
    }
    #[getter]
    fn theoretical<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.theoretical)
    }
    #[getter]
    fn sim_mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.sim_mean)
    }
    #[getter]
    fn pointwise_lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.pointwise_lower)
    }
    #[getter]
    fn pointwise_upper<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.pointwise_upper)
    }
    #[getter]
    fn global_lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.global_lower)
    }
    #[getter]
    fn global_upper<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.global_upper)
    }
    #[getter]
    fn mad_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        hypothesis_test_to_dict(py, self.inner.mad_test.clone())
    }
    #[getter]
    fn dclf_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        hypothesis_test_to_dict(py, self.inner.dclf_test.clone())
    }
    #[getter]
    fn n_sim(&self) -> usize {
        self.inner.n_sim
    }
    #[getter]
    fn rank(&self) -> usize {
        self.inner.rank
    }
    #[getter]
    fn summary(&self) -> &'static str {
        csr_summary_str(self.inner.summary)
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "CsrEnvelopeResult(summary='{}', n_sim={}, rank={}, mad_p={:.4}, dclf_p={:.4})",
            csr_summary_str(self.inner.summary),
            self.inner.n_sim,
            self.inner.rank,
            self.inner.mad_test.p_value,
            self.inner.dclf_test.p_value,
        )
    }
}

/// Estimate Ripley's $K(r)$ function for a 2D spatial point pattern (`isotropic`, `translation`,
/// `border`, or `none` edge correction).
#[pyfunction]
#[pyo3(signature = (coords, radii, window = None, *, correction = "isotropic"))]
fn ripley_k(
    py: Python<'_>,
    coords: &Bound<'_, PyAny>,
    radii: &Bound<'_, PyAny>,
    window: Option<&Bound<'_, PyAny>>,
    correction: &str,
) -> PyResult<PyRipleyKResult> {
    let c_mat = extract_design_2d_no_bool(coords, "coords")?;
    let c_ref = c_mat.as_mat_ref()?;
    let r_arr = extract_array1_f64_no_bool(radii, "radii")?;
    let r_slice = r_arr.as_slice()?;
    let win = extract_rect_window(window, c_ref)?;
    let corr = parse_edge_correction(correction)?;
    let inner = py
        .detach(|| core_ripley_k(c_ref, &win, r_slice, corr))
        .map_err(so_err_to_py)?;
    Ok(PyRipleyKResult { inner })
}

/// Estimate Besag's variance-stabilized $L(r)$ and centered $L(r) - r$ for a 2D spatial point pattern.
#[pyfunction]
#[pyo3(signature = (coords, radii, window = None, *, correction = "isotropic"))]
fn ripley_l(
    py: Python<'_>,
    coords: &Bound<'_, PyAny>,
    radii: &Bound<'_, PyAny>,
    window: Option<&Bound<'_, PyAny>>,
    correction: &str,
) -> PyResult<PyRipleyLResult> {
    let c_mat = extract_design_2d_no_bool(coords, "coords")?;
    let c_ref = c_mat.as_mat_ref()?;
    let r_arr = extract_array1_f64_no_bool(radii, "radii")?;
    let r_slice = r_arr.as_slice()?;
    let win = extract_rect_window(window, c_ref)?;
    let corr = parse_edge_correction(correction)?;
    let inner = py
        .detach(|| core_ripley_l(c_ref, &win, r_slice, corr))
        .map_err(so_err_to_py)?;
    Ok(PyRipleyLResult { inner })
}

/// Estimate the Epanechnikov kernel pair-correlation function $g(r)$ (`divisor = "d"` with exact
/// origin reflection-mass correction so $\mathbb{E}[\hat{g}(r)] \equiv 1$ under CSR).
#[pyfunction]
#[pyo3(signature = (coords, radii, window = None, *, correction = "isotropic", bandwidth = None))]
fn pair_correlation_g(
    py: Python<'_>,
    coords: &Bound<'_, PyAny>,
    radii: &Bound<'_, PyAny>,
    window: Option<&Bound<'_, PyAny>>,
    correction: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] bandwidth: Option<f64>,
) -> PyResult<PyPairCorrelationResult> {
    let c_mat = extract_design_2d_no_bool(coords, "coords")?;
    let c_ref = c_mat.as_mat_ref()?;
    let r_arr = extract_array1_f64_no_bool(radii, "radii")?;
    let r_slice = r_arr.as_slice()?;
    let win = extract_rect_window(window, c_ref)?;
    let corr = parse_edge_correction(correction)?;
    let inner = py
        .detach(|| core_pair_correlation_g(c_ref, &win, r_slice, corr, bandwidth))
        .map_err(so_err_to_py)?;
    Ok(PyPairCorrelationResult { inner })
}

/// Compute deterministic Rayon-parallel CSR pointwise & simultaneous global envelopes plus
/// exact Monte Carlo MAD and DCLF goodness-of-fit tests.
#[pyfunction]
#[pyo3(signature = (
    coords,
    radii,
    window = None,
    *,
    n_sim = 99,
    rank = 1,
    summary = "centered_l",
    correction = "isotropic",
    process = "binomial_fixed_n",
    bandwidth = None,
    use_theoretical_mean = false,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full CsrEnvelopeConfig hyperparameters for CSR envelope testing"
)]
fn csr_envelope(
    py: Python<'_>,
    coords: &Bound<'_, PyAny>,
    radii: &Bound<'_, PyAny>,
    window: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_sim: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] rank: usize,
    summary: &str,
    correction: &str,
    process: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] bandwidth: Option<f64>,
    #[pyo3(from_py_with = extract_strict_bool_py)] use_theoretical_mean: bool,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyCsrEnvelopeResult> {
    let c_mat = extract_design_2d_no_bool(coords, "coords")?;
    let c_ref = c_mat.as_mat_ref()?;
    let r_arr = extract_array1_f64_no_bool(radii, "radii")?;
    let r_slice = r_arr.as_slice()?;
    let win = extract_rect_window(window, c_ref)?;
    let cfg = CsrEnvelopeConfig::default()
        .with_n_sim(n_sim)
        .with_rank(rank)
        .with_summary(parse_csr_summary(summary)?)
        .with_correction(parse_edge_correction(correction)?)
        .with_process(parse_csr_process(process)?)
        .with_bandwidth(bandwidth)
        .with_use_theoretical_mean(use_theoretical_mean)
        .with_seed(seed);
    let inner = py
        .detach(|| core_csr_envelope(c_ref, &win, r_slice, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyCsrEnvelopeResult { inner })
}

// ============================================================================
// Submodule registration
// ============================================================================

pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "spatial")?;
    sub.add_class::<PySpatialWeights>()?;
    sub.add_class::<PyLogDetResult>()?;
    sub.add_class::<PyMoranResult>()?;
    sub.add_class::<PyLisaResult>()?;
    sub.add_class::<PyGearyResult>()?;
    sub.add_class::<PyGetisOrdGResult>()?;
    sub.add_class::<PyGetisOrdLocalResult>()?;
    sub.add_class::<PyJoinCountsResult>()?;
    sub.add_class::<PySpatialLmTestsResult>()?;
    sub.add_class::<PySpatialImpactsResult>()?;
    sub.add_class::<PySlxResult>()?;
    sub.add_class::<PySarResult>()?;
    sub.add_class::<PySdmResult>()?;
    sub.add_class::<PySemResult>()?;
    sub.add_class::<PySararResult>()?;
    sub.add_class::<PySpatialGmResult>()?;
    sub.add_class::<PyGwrResult>()?;
    sub.add_class::<PyMgwrResult>()?;
    sub.add_class::<PyEmpiricalVariogramResult>()?;
    sub.add_class::<PyVariogramFitResult>()?;
    sub.add_class::<PyKrigingPredictionResult>()?;
    sub.add_class::<PyKrigingLooCvResult>()?;
    sub.add_class::<PyOrdinaryKrigingResult>()?;
    sub.add_class::<PyUniversalKrigingResult>()?;
    sub.add_class::<PyTriangularMesh2d>()?;
    sub.add_class::<PyFemSpdeResult>()?;
    sub.add_class::<PySpdePosteriorResult>()?;
    // Track 4 Slice 4D-1: 2D Spatial Point Processes
    sub.add_class::<PyRipleyKResult>()?;
    sub.add_class::<PyRipleyLResult>()?;
    sub.add_class::<PyPairCorrelationResult>()?;
    sub.add_class::<PyCsrEnvelopeResult>()?;

    sub.add_function(wrap_pyfunction!(spatial_log_det, &sub)?)?;
    sub.add_function(wrap_pyfunction!(moran_i, &sub)?)?;
    sub.add_function(wrap_pyfunction!(local_moran_lisa, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bivariate_moran, &sub)?)?;
    sub.add_function(wrap_pyfunction!(geary_c, &sub)?)?;
    sub.add_function(wrap_pyfunction!(getis_ord_g, &sub)?)?;
    sub.add_function(wrap_pyfunction!(getis_ord_gi_star, &sub)?)?;
    sub.add_function(wrap_pyfunction!(join_counts, &sub)?)?;
    sub.add_function(wrap_pyfunction!(spatial_lm_tests, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_slx, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_slx_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sar, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sar_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sdm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sdm_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sem, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sem_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sarar, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sarar_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_spatial_gm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_spatial_gm_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_gwr, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_gwr_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_mgwr, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_mgwr_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(empirical_variogram, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_variogram, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_ordinary_kriging, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_universal_kriging, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fem_spde, &sub)?)?;
    // Track 4 Slice 4D-1: 2D Spatial Point Processes
    sub.add_function(wrap_pyfunction!(ripley_k, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ripley_l, &sub)?)?;
    sub.add_function(wrap_pyfunction!(pair_correlation_g, &sub)?)?;
    sub.add_function(wrap_pyfunction!(csr_envelope, &sub)?)?;

    parent.add_submodule(&sub)?;
    Ok(())
}
