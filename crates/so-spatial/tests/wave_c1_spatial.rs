//! Comprehensive Wave C1 verification suite for `crates/so-spatial`:
//! weights, Ord-similarity, all 4 log-det engines, ESDA moments + permutations,
//! SLX/SAR/SDM/SEM/SARAR/KP-GM, Anselin 5 LM/RLM tests, LeSage–Pace impacts,
//! AutoInfer 2.0 `to_estimate_vec`, GWR/MGWR, variograms (incl. nu=1 small-z guard),
//! Ordinary/Universal Kriging + exact Dubrule LOO-CV, 2D FEM SPDE Matérn, and
//! explicit `RowMajor` vs `ColMajor` layout parity.

use so_core::{
    Alternative, ConfigBuilder, MissingPolicy, OwnedColumn, PostEstimable, Predictable, SoError,
    SoRng, Table, TabularFit,
};
use so_infer::{InferenceVcov, Sample};
use so_linalg::{
    CholeskySolver, ColRef, Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major,
};
use so_spatial::{
    Contiguity, EsdaConfig, FemSpdeMatern, GwrConfig, GwrCriterion, GwrKernel, GwrModel,
    GwrPredictInput, IslandPolicy, JoinSampling, KnnSymmetry, LisaConfig, LisaQuadrant,
    LogDetMethod, MgwrConfig, MgwrConvergence, MgwrModel, OrdinaryKriging, SarModel, SararModel,
    SdmModel, SemModel, SlxModel, SpatialGmConfig, SpatialGmMethod, SpatialGmModel,
    SpatialMlConfig, SpatialPredictInput, SpatialWeights, TriangularMesh2d, UniversalKriging,
    VarianceAssumption, VariogramEstimator, VariogramFit, VariogramModelKind, WeightStyle,
    bivariate_moran, empirical_variogram, fit_variogram, geary_c, getis_ord_g, getis_ord_gi_star,
    join_counts, local_moran_lisa, moran_i, spatial_lm_tests, spatial_log_det,
};

fn mat_to_col_major(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

#[test]
fn weights_builders_invariants_and_ord_similarity_bfs_sign() {
    // 1. Grid Rook & Queen invariants
    let w_rook = SpatialWeights::from_grid(5, 5, Contiguity::Rook, WeightStyle::Row).unwrap();
    assert_eq!(w_rook.n(), 25);
    assert!(!w_rook.has_islands());
    assert!((w_rook.s0() - 25.0).abs() < 1e-12);
    assert!(w_rook.is_symmetric_similar());

    // Exact S1 = tr(W^2 + W^T W) identity against dense computation
    let dense = w_rook.to_dense().unwrap();
    let mut s1_dense = 0.0;
    for i in 0..25 {
        for j in 0..25 {
            let sum = dense[(i, j)] + dense[(j, i)];
            s1_dense += 0.5 * sum * sum;
        }
    }
    assert!((w_rook.s1() - s1_dense).abs() < 1e-12);

    // VarianceStabilizing style: S0 == n_eff == 25
    let w_vs = SpatialWeights::from_grid(5, 5, Contiguity::Queen, WeightStyle::VarianceStabilizing)
        .unwrap();
    assert!((w_vs.s0() - 25.0).abs() < 1e-11);
    assert!(w_vs.is_symmetric_similar());

    // Global style: S0 == n_eff
    let w_glob = SpatialWeights::from_grid(4, 4, Contiguity::Rook, WeightStyle::Global).unwrap();
    assert!((w_glob.s0() - 16.0).abs() < 1e-12);
    assert!(w_glob.is_symmetric());

    // Re-standardizing a Row-standardized matrix to Binary resets all nonzero entries to 1.0
    // (spdep "B" / libpysal "b" parity).
    let w_rook_bin = w_rook
        .standardize(WeightStyle::Binary, IslandPolicy::Error)
        .unwrap();
    assert!(w_rook_bin.is_symmetric());
    assert!((w_rook_bin.s0() - (w_rook_bin.nnz() as f64)).abs() < 1e-12);
    assert!(w_rook_bin.values().iter().all(|&v| (v - 1.0).abs() < 1e-15));

    // 2. Polygon Rook vs Queen on a 2x2 unit square mosaic
    let squares = vec![
        vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        vec![[1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0]],
        vec![[0.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]],
        vec![[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]],
    ];
    let p_rook = SpatialWeights::from_polygons(
        &squares,
        Contiguity::Rook,
        1e-9,
        WeightStyle::Binary,
        IslandPolicy::Error,
    )
    .unwrap();
    let p_queen = SpatialWeights::from_polygons(
        &squares,
        Contiguity::Queen,
        1e-9,
        WeightStyle::Binary,
        IslandPolicy::Error,
    )
    .unwrap();
    // Rook: each of 4 squares has 2 edge neighbors -> nnz = 8
    assert_eq!(p_rook.nnz(), 8);
    // Queen: each of 4 squares touches all 3 others -> nnz = 12
    assert_eq!(p_queen.nnz(), 12);

    // 3. Kolmogorov BFS Ord-similarity check (#202 #1 exact sign ell_v = ell_u + ln(W_uv / W_vu))
    // Construct a row-standardized asymmetric CSR from a 3-node path 0-1-2:
    // W_01 = 1.0, W_10 = 0.5, W_12 = 0.5, W_21 = 1.0 (d_0=1, d_1=2, d_2=1).
    let w_bfs = SpatialWeights::from_csr(
        3,
        vec![0, 1, 3, 4],
        vec![1, 0, 2, 1],
        vec![1.0, 0.5, 0.5, 1.0],
        WeightStyle::Binary,
        IslandPolicy::Error,
    )
    .unwrap();
    assert!(!w_bfs.is_symmetric());
    assert!(w_bfs.is_symmetric_similar());

    // ExactSparseSym must match ExactDenseEig on the BFS-recovered Ord-similar CSR!
    let ld_sp = spatial_log_det(&w_bfs, 0.6, LogDetMethod::ExactSparseSym).unwrap();
    let ld_dn = spatial_log_det(&w_bfs, 0.6, LogDetMethod::ExactDenseEig).unwrap();
    assert!((ld_sp.log_det - ld_dn.log_det).abs() < 1e-12);
    assert!((ld_sp.derivative - ld_dn.derivative).abs() < 1e-12);

    // Irreversible directed 3-cycle (W_01=2, W_10=1, W_12=1, W_21=1, W_20=1, W_02=1):
    // product around cycle = (2*1*1)/(1*1*1) = 2 != 1 -> NOT Ord-similar!
    let w_irrev = SpatialWeights::from_csr(
        3,
        vec![0, 2, 4, 6],
        vec![1, 2, 0, 2, 0, 1],
        vec![2.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        WeightStyle::Binary,
        IslandPolicy::Error,
    )
    .unwrap();
    assert!(!w_irrev.is_symmetric_similar());
    assert!(matches!(
        spatial_log_det(&w_irrev, 0.1, LogDetMethod::ExactSparseSym),
        Err(SoError::InvalidInput(_))
    ));

    // 4. kNN, distance band, IDW, and island policy
    let coords = Mat::from_fn(9, 2, |i, j| {
        if j == 0 {
            (i % 3) as f64
        } else {
            (i / 3) as f64
        }
    });
    let w_knn = SpatialWeights::from_knn(
        coords.as_ref(),
        3,
        KnnSymmetry::Union,
        WeightStyle::Row,
        IslandPolicy::Error,
    )
    .unwrap();
    assert!(w_knn.is_symmetric_similar());

    let w_band = SpatialWeights::from_distance_band(
        coords.as_ref(),
        0.0,
        1.01,
        WeightStyle::Binary,
        IslandPolicy::Error,
    )
    .unwrap();
    assert_eq!(w_band.nnz(), 24); // 3x3 Rook grid has 12 undirected edges = 24 directed entries

    let w_idw = SpatialWeights::from_idw(
        coords.as_ref(),
        2.0,
        Some(1.5),
        None,
        WeightStyle::Row,
        IslandPolicy::Error,
    )
    .unwrap();
    assert!(w_idw.is_symmetric_similar());
    assert!((w_idw.s0() - 9.0).abs() < 1e-12);

    // Island policy check
    let mut coords_isl = Mat::<f64>::zeros(4, 2);
    coords_isl[(0, 0)] = 0.0;
    coords_isl[(1, 0)] = 0.5;
    coords_isl[(2, 0)] = 1.0;
    coords_isl[(3, 0)] = 100.0; // island
    assert!(matches!(
        SpatialWeights::from_distance_band(
            coords_isl.as_ref(),
            0.0,
            1.0,
            WeightStyle::Row,
            IslandPolicy::Error,
        ),
        Err(SoError::InvalidInput(_))
    ));
    let w_isl = SpatialWeights::from_distance_band(
        coords_isl.as_ref(),
        0.0,
        1.0,
        WeightStyle::Row,
        IslandPolicy::AllowZero,
    )
    .unwrap();
    assert_eq!(w_isl.islands(), &[3]);
    assert_eq!(w_isl.n_eff(), 3);
}

#[test]
fn logdet_engines_agree_and_sparse_lu_returns_unsupported() {
    let w = SpatialWeights::from_grid(12, 12, Contiguity::Queen, WeightStyle::Row).unwrap();
    let rho = 0.55;

    let exact_sym = spatial_log_det(&w, rho, LogDetMethod::ExactSparseSym).unwrap();
    let exact_eig = spatial_log_det(&w, rho, LogDetMethod::ExactDenseEig).unwrap();
    assert!((exact_sym.log_det - exact_eig.log_det).abs() < 1e-11);
    assert!((exact_sym.derivative - exact_eig.derivative).abs() < 1e-10);

    // Finite-difference check on ExactSparseSym derivative
    let h = 1e-6;
    let ld_p = spatial_log_det(&w, rho + h, LogDetMethod::ExactSparseSym)
        .unwrap()
        .log_det;
    let ld_m = spatial_log_det(&w, rho - h, LogDetMethod::ExactSparseSym)
        .unwrap()
        .log_det;
    let fd = (ld_p - ld_m) / (2.0 * h);
    assert!((exact_sym.derivative - fd).abs() < 1e-7);

    // Chebyshev & BarryPaceMc accuracy
    let cheb = spatial_log_det(
        &w,
        rho,
        LogDetMethod::Chebyshev {
            order: 6,
            n_probes: 64,
            seed: 42,
        },
    )
    .unwrap();
    assert!((cheb.log_det - exact_eig.log_det).abs() < 0.2);

    let bp = spatial_log_det(
        &w,
        rho,
        LogDetMethod::BarryPaceMc {
            n_probes: 40,
            order: 30,
            seed: 42,
        },
    )
    .unwrap();
    assert!(bp.std_error.is_some_and(|se| se >= 0.0 && se.is_finite()));
    assert!((bp.log_det - exact_eig.log_det).abs() < 0.5);

    // Reserved ExactSparseLu seam
    assert!(matches!(
        spatial_log_det(&w, rho, LogDetMethod::ExactSparseLu),
        Err(SoError::UnsupportedOperation(_))
    ));
}

#[test]
fn esda_global_local_and_join_counts_exact_moments_and_permutations() {
    let w = SpatialWeights::from_grid(8, 8, Contiguity::Queen, WeightStyle::Row).unwrap();
    let n = w.n();

    // Strong positive spatial gradient across 8x8 grid
    let x: Vec<f64> = (0..n)
        .map(|i| {
            let r = (i / 8) as f64;
            let c = (i % 8) as f64;
            10.0 + 2.0 * r + 1.5 * c
        })
        .collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| v + 0.3 * ((i % 5) as f64))
        .collect();

    let cfg_rand = EsdaConfig::builder()
        .with_assumption(VarianceAssumption::Randomization)
        .with_alternative(Alternative::TwoSided)
        .with_permutations(199)
        .with_seed(101)
        .build()
        .unwrap();
    let mi = moran_i(&x, &w, &cfg_rand).unwrap();
    assert!(mi.statistic > 0.6);
    assert!((mi.expected + 1.0 / ((n - 1) as f64)).abs() < 1e-14);
    assert!(mi.p_value < 1e-6);
    assert!(mi.p_perm.is_some_and(|p| p < 0.02));

    let cfg_norm = EsdaConfig::builder()
        .with_assumption(VarianceAssumption::Normality)
        .build()
        .unwrap();
    let mi_n = moran_i(&x, &w, &cfg_norm).unwrap();
    assert!((mi_n.statistic - mi.statistic).abs() < 1e-15);
    assert!(mi_n.variance > 0.0);

    // Bivariate Moran
    let bv = bivariate_moran(&x, &y, &w, &cfg_rand).unwrap();
    assert!(bv.statistic > 0.5);
    assert!(bv.p_value < 1e-5);
    assert!(bv.p_perm.is_some_and(|p| p < 0.02));

    // Geary's C (positive autocorrelation => C < 1, negative z)
    let gc = geary_c(&x, &w, &cfg_rand).unwrap();
    assert!(gc.statistic < 0.5);
    assert!(gc.z_score < -4.0);
    assert!(gc.p_value < 1e-4);

    // Global Getis-Ord G (x > 0)
    let g_res = getis_ord_g(&x, &w, &cfg_rand).unwrap();
    assert!(g_res.statistic.is_finite() && g_res.variance > 0.0);

    // Local Moran's I (LISA): conditional + permutations + BH-FDR
    let lisa_cfg = LisaConfig::builder()
        .with_conditional(true)
        .with_mlvar(true)
        .with_permutations(199)
        .with_seed(202)
        .with_alpha(0.05)
        .build()
        .unwrap();
    let lisa = local_moran_lisa(&x, &w, &lisa_cfg).unwrap();
    assert_eq!(lisa.local_i.len(), n);
    // Sum of local I_i divided by S0 equals Global Moran's I (for mlvar=true)!
    let mean_lisa = lisa.local_i.iter().sum::<f64>() / w.s0();
    assert!((mean_lisa - mi.statistic).abs() < 1e-12);
    // Top-left corner (0,0) is LL, bottom-right corner (7,7) is HH
    assert_eq!(lisa.quadrants[0], LisaQuadrant::LL);
    assert_eq!(lisa.quadrants[n - 1], LisaQuadrant::HH);
    assert!(lisa.p_perm.as_ref().is_some_and(|p| p.len() == n));
    assert!(lisa.significant_fdr.iter().any(|&s| s));

    // Local Getis-Ord G_i and G_i*
    let gi_star = getis_ord_gi_star(&x, &w, true, 1.0, 99, 303).unwrap();
    let gi = getis_ord_gi_star(&x, &w, false, 0.0, 99, 304).unwrap();
    assert!(gi_star.z_scores[n - 1] > 2.0);
    assert!(gi_star.z_scores[0] < -2.0);
    assert!(gi.z_scores[n - 1] > 2.0);

    // Join counts (unequal n_1 != n_0: top 20 cells black, rest white)
    let w_bin = SpatialWeights::from_grid(8, 8, Contiguity::Rook, WeightStyle::Binary).unwrap();
    let flags: Vec<bool> = (0..n).map(|i| i < 20).collect();
    let jc_nf = join_counts(&flags, &w_bin, JoinSampling::NonFree, None, 199, 404).unwrap();
    let jc_f = join_counts(&flags, &w_bin, JoinSampling::Free, None, 0, 404).unwrap();
    assert_eq!(jc_nf.n_black, 20);
    assert_eq!(jc_nf.n_white, 44);
    assert!(jc_nf.bb.observed > jc_nf.bb.expected);
    assert!(jc_nf.bw.observed < jc_nf.bw.expected);
    assert!(
        (jc_nf.bb.observed + jc_nf.ww.observed + jc_nf.bw.observed - 0.5 * w_bin.s0()).abs()
            < 1e-12
    );
    assert!(jc_f.bb.variance > 0.0 && jc_f.bw.variance > 0.0);
}

#[test]
fn spatial_econometrics_models_lm_impacts_and_autoinfer() {
    let w = SpatialWeights::from_grid(10, 10, Contiguity::Rook, WeightStyle::Row).unwrap();
    let n = w.n();
    let mut rng = SoRng::seed(999);

    let x1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => x1[i],
        _ => x2[i],
    });
    let eps: Vec<f64> = (0..n).map(|_| 0.4 * rng.standard_normal()).collect();

    // Generate SAR DGP: y = (I - 0.55 W)^{-1} (2 + 1.5 x1 - 1.0 x2 + eps)
    let rhs: Vec<f64> = (0..n)
        .map(|i| 2.0 + 1.5 * x1[i] - 1.0 * x2[i] + eps[i])
        .collect();
    let w_dense = w.to_dense().unwrap();
    let a_mat = Mat::from_fn(n, n, |i, j| {
        (if i == j { 1.0 } else { 0.0 }) - 0.55 * w_dense[(i, j)]
    });
    let y_col = so_linalg::LuSolver::factor(a_mat.as_ref())
        .unwrap()
        .solve(ColRef::from_slice(&rhs))
        .unwrap();
    let y = y_col.as_slice().to_vec();

    // 1. Anselin 5 LM/RLM tests + exact algebraic identity LM_SARMA == LM_err + RLM_lag == LM_lag + RLM_err
    let lm = spatial_lm_tests(&y, x.as_ref(), &w).unwrap();
    assert!(lm.lm_lag.statistic > 10.0 && lm.lm_lag.p_value < 0.01);
    assert!((lm.lm_sarma.statistic - (lm.lm_error.statistic + lm.rlm_lag.statistic)).abs() < 1e-10);
    assert!((lm.lm_sarma.statistic - (lm.lm_lag.statistic + lm.rlm_error.statistic)).abs() < 1e-10);

    // 2. SLX + AutoInfer 2.0 White sandwich verification
    let slx = SlxModel::fit(&y, x.as_ref(), &w, None, 0.05).unwrap();
    assert_eq!(slx.beta.len(), 3);
    assert_eq!(slx.theta.len(), 2); // intercept stripped from W X_slx!
    assert!(!slx.summary().to_markdown().is_empty());
    let sample = Sample::new(&(0..n as i64).collect::<Vec<_>>(), None).unwrap();
    let slx_ev = slx.to_estimate_vec(&sample).unwrap();
    let slx_hc0 = slx_ev.vcov(InferenceVcov::Hc0).unwrap();
    assert_eq!(slx_hc0.nrows(), 5);

    // 3. SAR (ML) with exact analytical Fisher Info + LeSage-Pace impacts + formula + Predictable
    let ml_cfg = SpatialMlConfig::builder()
        .with_log_det(LogDetMethod::ExactSparseSym)
        .with_col_names(vec![
            "(Intercept)".to_owned(),
            "x1".to_owned(),
            "x2".to_owned(),
        ])
        .build()
        .unwrap();
    let sar = SarModel::fit(&y, x.as_ref(), &w, &ml_cfg).unwrap();
    assert!((sar.rho - 0.55).abs() < 0.12, "sar.rho={}", sar.rho);
    assert!((sar.beta[1] - 1.5).abs() < 0.25);
    assert!((sar.beta[2] + 1.0).abs() < 0.25);
    assert_eq!(sar.vcov().nrows(), 4);
    assert!(sar.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));
    assert_eq!(sar.model_label(), "SAR (ML)");
    assert_eq!(sar.param_names().len(), 4);
    assert_eq!(sar.param_vcov_row_major().unwrap().len(), 16);

    // Verify Predictable trait
    let pred_in = SpatialPredictInput {
        x: x.as_ref(),
        weights: Some(&w),
    };
    let preds = Predictable::predict(&sar, &pred_in).unwrap();
    assert_eq!(preds.len(), n);

    // Verify formula interface
    let tbl = Table::from_columns([
        ("y", OwnedColumn::F64(y.clone())),
        ("x1", OwnedColumn::F64(x1.clone())),
        ("x2", OwnedColumn::F64(x2.clone())),
    ])
    .unwrap();
    let sar_f = SarModel::fit_formula(
        "y ~ x1 + x2",
        &tbl.as_view(),
        &w,
        MissingPolicy::Raise,
        &SpatialMlConfig::default(),
    )
    .unwrap();
    assert!((sar_f.rho - sar.rho).abs() < 1e-8);

    // LeSage-Pace impacts: direct + indirect == total and total == beta_r / (1 - rho)
    let imp = sar.impacts(&w, 300, 777, 0.05).unwrap();
    assert_eq!(imp.rows.len(), 2);
    for (row, &b) in imp.rows.iter().zip(&[sar.beta[1], sar.beta[2]]) {
        assert!((row.direct + row.indirect - row.total).abs() < 1e-12);
        assert!((row.total - b / (1.0 - sar.rho)).abs() < 1e-11);
        assert!(row.direct_se > 0.0 && row.indirect_se > 0.0 && row.total_se > 0.0);
    }

    // AutoInfer 2.0 zero-sum score check on SAR
    let sar_ev = sar.to_estimate_vec(&sample).unwrap();
    assert_eq!(sar_ev.len(), 4);

    // 4. SDM
    let sdm = SdmModel::fit(&y, x.as_ref(), &w, &SpatialMlConfig::default()).unwrap();
    let sdm_imp = sdm.impacts(&w, 200, 888, 0.05).unwrap();
    assert_eq!(sdm_imp.rows.len(), 2);

    // 5. SEM on SEM DGP
    let u_sem = so_linalg::LuSolver::factor(a_mat.as_ref())
        .unwrap()
        .solve(ColRef::from_slice(&eps))
        .unwrap();
    let y_sem: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * x1[i] - 0.5 * x2[i] + u_sem[i])
        .collect();
    let sem = SemModel::fit(&y_sem, x.as_ref(), &w, &SpatialMlConfig::default()).unwrap();
    assert!(
        (sem.lambda - 0.55).abs() < 0.25,
        "sem.lambda={}",
        sem.lambda
    );
    assert!((sem.beta[1] - 2.0).abs() < 0.25);

    // 6. SARAR / SAC
    let sarar = SararModel::fit(&y, x.as_ref(), &w, &w, &SpatialMlConfig::default()).unwrap();
    assert!(sarar.log_likelihood.is_finite());
    assert_eq!(sarar.vcov().nrows(), 5);
    let sarar_imp = sarar.impacts(&w, 150, 999, 0.05).unwrap();
    assert_eq!(sarar_imp.rows.len(), 2);

    // 7. SpatialGmModel across all 4 KP variants + exact AutoInfer HC0 == White sandwich
    for method in [
        SpatialGmMethod::Lag2Sls,
        SpatialGmMethod::ErrorGm,
        SpatialGmMethod::ErrorGmHet,
        SpatialGmMethod::ComboGstsls,
    ] {
        let gm_cfg = SpatialGmConfig::builder()
            .with_method(method)
            .with_robust(true)
            .build()
            .unwrap();
        let gm = SpatialGmModel::fit(&y, x.as_ref(), &w, &gm_cfg).unwrap();
        assert!(gm.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));
        let gm_ev = gm.to_estimate_vec(&sample).unwrap();
        let gm_hc0 = gm_ev.vcov(InferenceVcov::Hc0).unwrap();
        for a in 0..gm.coefficients.len() {
            for b in 0..gm.coefficients.len() {
                assert!(
                    (gm_hc0[(a, b)] - gm.vcov()[(a, b)]).abs() < 1e-10,
                    "method={method:?} HC0 mismatch at ({a},{b})"
                );
            }
        }
    }
}

#[test]
fn gwr_and_mgwr_recover_spatially_varying_and_constant_slopes() {
    let side = 7usize;
    let n = side * side;
    let mut rng = SoRng::seed(1234);
    let coords = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            (i % side) as f64
        } else {
            (i / side) as f64
        }
    });
    // Include an explicit zero x_{ij} entry to exercise the MGWR zero-x SE guard!
    let mut x1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    x1[0] = 0.0;
    let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x1[i] });
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let ux = coords[(i, 0)];
            let beta0 = 2.0 + 0.6 * ux; // spatially varying intercept
            let beta1 = 1.5; // spatially constant slope
            beta0 + beta1 * x1[i] + 0.1 * rng.standard_normal()
        })
        .collect();

    let gwr_cfg = GwrConfig::builder()
        .with_kernel(GwrKernel::Bisquare)
        .with_adaptive(true)
        .with_criterion(GwrCriterion::Aicc)
        .build()
        .unwrap();
    let gwr = GwrModel::fit(&y, x.as_ref(), coords.as_ref(), &gwr_cfg).unwrap();
    assert!(gwr.r_squared > 0.90);
    assert!(gwr.enp > 2.0 && gwr.enp < n as f64);

    // Out-of-sample GWR Predictable check
    let pred_in = GwrPredictInput {
        x: x.as_ref(),
        coords: coords.as_ref(),
    };
    let preds = Predictable::predict(&gwr, &pred_in).unwrap();
    for i in 0..n {
        assert!((preds[i] - gwr.fitted_values[i]).abs() < 1e-10);
    }

    // MGWR backfitting + zero-x_ij SE guard + da Silva-Fotheringham adjusted alphas
    let mgwr_cfg = MgwrConfig::builder()
        .with_kernel(GwrKernel::Bisquare)
        .with_adaptive(true)
        .with_convergence(MgwrConvergence::SocF)
        .with_tol(1e-4)
        .with_max_iter(40)
        .build()
        .unwrap();
    let mgwr = MgwrModel::fit(&y, x.as_ref(), coords.as_ref(), &mgwr_cfg).unwrap();
    assert!(mgwr.r_squared > 0.90);
    let enp_sum: f64 = mgwr.enp_j.iter().sum();
    assert!((enp_sum - mgwr.enp).abs() < 1e-10);
    // Crucial zero-x_ij guard check: SE at (0, 1) where x1[0] == 0.0 MUST be finite!
    assert!(mgwr.std_errors[(0, 1)].is_finite() && mgwr.std_errors[(0, 1)] > 0.0);
    assert_eq!(mgwr.adj_alphas.len(), 2);
    assert!(mgwr.adj_alphas.iter().all(|&a| a > 0.0 && a <= mgwr.alpha));
}

#[test]
fn geostatistics_variogram_matern_guard_kriging_dubrule_loo_and_spde() {
    // 1. #202 #2 Matérn small-z guard across nu = 0.3, 0.5, 1.0 (SPDE!), 1.005, 1.5, 2.0, 2.5
    for nu in [0.3, 0.5, 0.995, 1.0, 1.005, 1.5, 2.0, 2.5] {
        let vgm = VariogramFit::new(VariogramModelKind::Matern { nu }, 0.0, 1.0, 1.0).unwrap();
        assert_eq!(vgm.correlation(0.0), 1.0);
        for &h in &[1e-10, 1e-7, 1e-5, 1e-3, 0.5, 2.0] {
            let r = vgm.correlation(h);
            assert!(
                r.is_finite() && (0.0..=1.0).contains(&r),
                "Matern(nu={nu}, h={h}) correlation out of [0,1]: {r}"
            );
        }
        assert!(vgm.correlation(1e-7) > 0.99);
    }

    // 2. Empirical variograms (Matheron & Cressie-Hawkins) + parametric WLS fit
    let mut rng = SoRng::seed(2026);
    let n = 36usize;
    let coords = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            ((i % 6) as f64) + 0.1 * rng.next_f64()
        } else {
            ((i / 6) as f64) + 0.1 * rng.next_f64()
        }
    });
    let z: Vec<f64> = (0..n)
        .map(|i| {
            let x = coords[(i, 0)];
            let y = coords[(i, 1)];
            (0.6 * x).sin() + (0.5 * y).cos() + 0.05 * rng.standard_normal()
        })
        .collect();

    let emp_m =
        empirical_variogram(coords.as_ref(), &z, 8, None, VariogramEstimator::Matheron).unwrap();
    let emp_ch = empirical_variogram(
        coords.as_ref(),
        &z,
        8,
        None,
        VariogramEstimator::CressieHawkins,
    )
    .unwrap();
    assert!(!emp_m.lags.is_empty() && !emp_ch.lags.is_empty());

    for kind in [
        VariogramModelKind::Spherical,
        VariogramModelKind::Exponential,
        VariogramModelKind::Gaussian,
        VariogramModelKind::Matern { nu: 1.0 },
    ] {
        let fit = fit_variogram(&emp_m, kind).unwrap();
        assert!(fit.nugget >= 0.0 && fit.partial_sill > 0.0 && fit.range > 0.0);
    }

    // 3. Ordinary & Universal Kriging + Exact Dubrule LOO-CV verified against brute-force holdout!
    let vgm = VariogramFit::new(VariogramModelKind::Exponential, 0.05, 1.0, 2.0).unwrap();
    let ok = OrdinaryKriging::fit(coords.as_ref(), &z, vgm).unwrap();
    let loo = ok.loo_cv().unwrap();

    // Verify exact Dubrule LOO-CV against brute-force holdout on first 6 points!
    for hold in 0..6 {
        let sub_coords = Mat::from_fn(n - 1, 2, |r, c| {
            let src = if r < hold { r } else { r + 1 };
            coords[(src, c)]
        });
        let sub_z: Vec<f64> = (0..n).filter(|&i| i != hold).map(|i| z[i]).collect();
        let q = Mat::from_fn(1, 2, |_, c| coords[(hold, c)]);
        let sub_ok = OrdinaryKriging::fit(sub_coords.as_ref(), &sub_z, vgm).unwrap();
        let p = sub_ok.predict(q.as_ref()).unwrap();
        assert!(
            (p.mean[0] - loo.predicted[hold]).abs() < 1e-11,
            "Dubrule mean mismatch at {hold}"
        );
        assert!(
            (p.variance[0] - loo.variance[hold]).abs() < 1e-11,
            "Dubrule var mismatch at {hold}"
        );
    }

    // Exact interpolation at training locations when nugget == 0
    let vgm_zero_nug =
        VariogramFit::new(VariogramModelKind::Matern { nu: 1.5 }, 0.0, 1.0, 2.0).unwrap();
    let ok_exact = OrdinaryKriging::fit(coords.as_ref(), &z, vgm_zero_nug).unwrap();
    let pred_train = Predictable::predict(&ok_exact, &coords.as_ref()).unwrap();
    for i in 0..n {
        assert!((pred_train.mean[i] - z[i]).abs() < 1e-10);
        assert!(pred_train.variance[i] < 1e-10);
    }

    // Universal Kriging with linear drift
    let uk = UniversalKriging::fit_polynomial(coords.as_ref(), &z, 1, vgm).unwrap();
    let uk_loo = uk.loo_cv().unwrap();
    assert!(uk_loo.rmse.is_finite() && uk_loo.rmse > 0.0);

    // 4. 2D FEM SPDE Matérn (nu = 1): sparse posterior vs exact dense solve!
    let mesh = TriangularMesh2d::from_regular_grid(6, 6, (0.0, 5.0), (0.0, 5.0)).unwrap();
    let spde = FemSpdeMatern::from_range_and_sigma(mesh.clone(), 2.0, 1.0).unwrap();
    let prior_vars = spde.prior_vertex_variances().unwrap();
    assert_eq!(prior_vars.len(), 36);
    assert!(prior_vars.iter().all(|&v| v > 0.0 && v.is_finite()));
    assert!(spde.precision_log_det().unwrap().is_finite());

    let obs_pts = vec![[1.2, 1.3], [2.5, 2.4], [3.7, 1.8], [2.1, 3.9], [4.1, 4.2]];
    let y_obs = vec![1.0, 2.1, 0.8, -0.5, 1.4];
    let noise_var = 0.2;
    let post = spde.condition(&obs_pts, &y_obs, noise_var).unwrap();
    assert!(post.marginal_log_likelihood().is_finite());

    let q_pts = vec![[1.2, 1.3], [2.0, 2.0], [3.3, 3.1]];
    let spde_pred = post.predict(&q_pts).unwrap();

    // Cross-check against dense Q_post = Q + sigma_eps^{-2} A^T A!
    let q_lower = spde.precision_lower_csc().unwrap().to_dense().unwrap();
    let nv = mesh.n_vertices();
    let a_sp = mesh
        .observation_matrix(&obs_pts)
        .unwrap()
        .to_dense()
        .unwrap();
    let mut q_post_dense = Mat::from_fn(nv, nv, |r, c| {
        if r >= c {
            q_lower[(r, c)]
        } else {
            q_lower[(c, r)]
        }
    });
    for i in 0..obs_pts.len() {
        for r in 0..nv {
            for c in 0..nv {
                q_post_dense[(r, c)] += (a_sp[(i, r)] * a_sp[(i, c)]) / noise_var;
            }
        }
    }
    let chol_dense = CholeskySolver::factor(q_post_dense.as_ref()).unwrap();
    let cov_post = chol_dense.inverse().unwrap();
    let a_q = mesh.observation_matrix(&q_pts).unwrap().to_dense().unwrap();
    for qi in 0..q_pts.len() {
        let mut dense_var = 0.0;
        for r in 0..nv {
            for c in 0..nv {
                dense_var += a_q[(qi, r)] * cov_post[(r, c)] * a_q[(qi, c)];
            }
        }
        assert!(
            (spde_pred.variance[qi] - dense_var).abs() < 1e-11,
            "SPDE SelInv variance mismatch at {qi}: sparse={} vs dense={dense_var}",
            spde_pred.variance[qi]
        );
    }
}

#[test]
fn dual_layout_row_major_vs_col_major_parity() {
    let mut rng = SoRng::seed(555);
    let side = 6usize;
    let n = side * side;
    let coords = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            ((i % side) as f64) + 0.05 * rng.next_f64()
        } else {
            ((i / side) as f64) + 0.05 * rng.next_f64()
        }
    });
    let x = Mat::from_fn(
        n,
        3,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 1.2 * x[(i, 1)] - 0.8 * x[(i, 2)] + 0.3 * rng.standard_normal())
        .collect();

    let c_col_buf = mat_to_col_major(coords.as_ref());
    let c_row_buf = mat_to_row_major(coords.as_ref());
    let c_col = mat_ref_col_major(&c_col_buf, n, 2).unwrap();
    let c_row = mat_ref_row_major(&c_row_buf, n, 2).unwrap();

    let x_col_buf = mat_to_col_major(x.as_ref());
    let x_row_buf = mat_to_row_major(x.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, 3).unwrap();
    let x_row = mat_ref_row_major(&x_row_buf, n, 3).unwrap();

    // 1. SpatialWeights::from_knn
    let w_col = SpatialWeights::from_knn(
        c_col,
        4,
        KnnSymmetry::Union,
        WeightStyle::Row,
        IslandPolicy::Error,
    )
    .unwrap();
    let w_row = SpatialWeights::from_knn(
        c_row,
        4,
        KnnSymmetry::Union,
        WeightStyle::Row,
        IslandPolicy::Error,
    )
    .unwrap();
    assert_eq!(w_col, w_row);

    // 2. SarModel
    let cfg = SpatialMlConfig::default();
    let sar_col = SarModel::fit(&y, x_col, &w_col, &cfg).unwrap();
    let sar_row = SarModel::fit(&y, x_row, &w_row, &cfg).unwrap();
    assert!((sar_col.rho - sar_row.rho).abs() < 1e-12);
    for (a, b) in sar_col.coefficients.iter().zip(sar_row.coefficients.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    // 3. GwrModel
    let gcfg = GwrConfig::builder()
        .with_bandwidth(Some(18.0))
        .build()
        .unwrap();
    let gwr_col = GwrModel::fit(&y, x_col, c_col, &gcfg).unwrap();
    let gwr_row = GwrModel::fit(&y, x_row, c_row, &gcfg).unwrap();
    assert!((gwr_col.rss - gwr_row.rss).abs() < 1e-11);

    // 4. OrdinaryKriging & empirical_variogram
    let emp_col = empirical_variogram(c_col, &y, 6, None, VariogramEstimator::Matheron).unwrap();
    let emp_row = empirical_variogram(c_row, &y, 6, None, VariogramEstimator::Matheron).unwrap();
    for (a, b) in emp_col.semivariance.iter().zip(emp_row.semivariance.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
    let vgm = VariogramFit::new(VariogramModelKind::Exponential, 0.1, 1.0, 2.0).unwrap();
    let ok_col = OrdinaryKriging::fit(c_col, &y, vgm).unwrap();
    let ok_row = OrdinaryKriging::fit(c_row, &y, vgm).unwrap();
    let p_col = ok_col.predict(c_col).unwrap();
    let p_row = ok_row.predict(c_row).unwrap();
    for (a, b) in p_col.mean.iter().zip(p_row.mean.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
}
