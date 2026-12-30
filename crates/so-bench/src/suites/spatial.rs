use std::hint::black_box;

use so_core::{ConfigBuilder, SoRng};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_spatial::{
    Contiguity, CsrEnvelopeConfig, EdgeCorrection, EsdaConfig, FemSpdeMatern, GwrConfig, GwrKernel,
    GwrModel, IslandPolicy, JoinSampling, KnnSymmetry, LisaConfig, LogDetMethod, MgwrConfig,
    MgwrModel, OrdinaryKriging, RectWindow, SarModel, SararModel, SdmModel, SemModel, SlxModel,
    SpatialGmConfig, SpatialGmMethod, SpatialGmModel, SpatialMlConfig, SpatialWeights,
    TriangularMesh2d, UniversalKriging, VariogramEstimator, VariogramFit, VariogramModelKind,
    WeightStyle, bivariate_moran, csr_envelope, empirical_variogram, fit_variogram, geary_c,
    getis_ord_g, getis_ord_gi_star, join_counts, local_moran_lisa, moran_i, pair_correlation_g,
    ripley_k, ripley_l, spatial_lm_tests, spatial_log_det,
};

use crate::harness::{BenchCaseResult, RunConfig, run_case};

const CRATE_NAME: &str = "so-spatial";
const BENCH_NAME: &str = "spatial_hot";

fn mat_to_col_major(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

fn bench_lisa_perm999_n10k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let side = if cfg.quick { 40usize } else { 100usize };
    let n = side * side;
    let w = SpatialWeights::from_grid(side, side, Contiguity::Queen, WeightStyle::Row)
        .map_err(|e| e.to_string())?;
    let mut rng = SoRng::seed(801);
    let x: Vec<f64> = (0..n)
        .map(|i| ((i / side) as f64) * 0.05 + rng.standard_normal())
        .collect();
    let lisa_cfg = LisaConfig::builder()
        .with_permutations(if cfg.quick { 199 } else { 999 })
        .with_seed(802)
        .build()
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "lisa_perm999_n10k",
        warmup,
        iters,
        || {
            let res = local_moran_lisa(black_box(&x), black_box(&w), &lisa_cfg)
                .map_err(|e| e.to_string())?;
            if res.local_i.len() != n || res.p_perm.is_none() {
                return Err("lisa_perm999_n10k invalid output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_sar_ml_sparse_sym_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let side = if cfg.quick { 40usize } else { 100usize };
    let n = side * side;
    let p = 5usize;
    let w = SpatialWeights::from_grid(side, side, Contiguity::Rook, WeightStyle::Row)
        .map_err(|e| e.to_string())?;
    let mut rng = SoRng::seed(803);
    let x_mat = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.8 * x_mat[(i, 1)] - 0.5 * x_mat[(i, 2)] + 0.4 * rng.standard_normal())
        .collect();
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let ml_cfg = SpatialMlConfig::builder()
        .with_log_det(LogDetMethod::ExactSparseSym)
        .with_tol(1e-6)
        .build()
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "sar_ml_sparse_sym_n10k_col_major",
        warmup,
        iters,
        || {
            let fit = SarModel::fit(black_box(&y), black_box(x_col), black_box(&w), &ml_cfg)
                .map_err(|e| e.to_string())?;
            if !fit.rho.is_finite() || !fit.log_likelihood.is_finite() {
                return Err("sar_ml_sparse_sym_n10k_col_major non-finite output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_sar_ml_sparse_sym_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let side = if cfg.quick { 40usize } else { 100usize };
    let n = side * side;
    let p = 5usize;
    let w = SpatialWeights::from_grid(side, side, Contiguity::Rook, WeightStyle::Row)
        .map_err(|e| e.to_string())?;
    let mut rng = SoRng::seed(803);
    let x_mat = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.8 * x_mat[(i, 1)] - 0.5 * x_mat[(i, 2)] + 0.4 * rng.standard_normal())
        .collect();
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let ml_cfg = SpatialMlConfig::builder()
        .with_log_det(LogDetMethod::ExactSparseSym)
        .with_tol(1e-6)
        .build()
        .map_err(|e| e.to_string())?;
    let ref_fit = SarModel::fit(&y, x_mat.as_ref(), &w, &ml_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "sar_ml_sparse_sym_n10k_row_major",
        warmup,
        iters,
        || {
            let fit = SarModel::fit(black_box(&y), black_box(x_row), black_box(&w), &ml_cfg)
                .map_err(|e| e.to_string())?;
            let diff = (fit.rho - ref_fit.rho).abs();
            if !diff.is_finite() || diff > 1e-11 {
                return Err(format!(
                    "sar_ml_sparse_sym_n10k_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_mgwr_backfit_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let side = if cfg.quick { 15usize } else { 45usize };
    let n = side * side;
    let p = 3usize;
    let mut rng = SoRng::seed(805);
    let coords = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            (i % side) as f64
        } else {
            (i / side) as f64
        }
    });
    let x_mat = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let ux = coords[(i, 0)] / (side as f64);
            (1.0 + 2.0 * ux) + 1.2 * x_mat[(i, 1)] - 0.6 * x_mat[(i, 2)]
                + 0.3 * rng.standard_normal()
        })
        .collect();
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let c_col_buf = mat_to_col_major(coords.as_ref());
    let c_col = mat_ref_col_major(&c_col_buf, n, 2).map_err(|e| e.to_string())?;
    let mcfg = MgwrConfig::builder()
        .with_kernel(GwrKernel::Bisquare)
        .with_adaptive(true)
        .with_tol(1e-3)
        .with_max_iter(10)
        .build()
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 2) } else { (1, 3) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "mgwr_backfit_n2k_col_major",
        warmup,
        iters,
        || {
            let fit = MgwrModel::fit(black_box(&y), black_box(x_col), black_box(c_col), &mcfg)
                .map_err(|e| e.to_string())?;
            if !fit.enp.is_finite() || fit.bandwidths.len() != p {
                return Err("mgwr_backfit_n2k_col_major invalid output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_mgwr_backfit_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let side = if cfg.quick { 15usize } else { 45usize };
    let n = side * side;
    let p = 3usize;
    let mut rng = SoRng::seed(805);
    let coords = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            (i % side) as f64
        } else {
            (i / side) as f64
        }
    });
    let x_mat = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let ux = coords[(i, 0)] / (side as f64);
            (1.0 + 2.0 * ux) + 1.2 * x_mat[(i, 1)] - 0.6 * x_mat[(i, 2)]
                + 0.3 * rng.standard_normal()
        })
        .collect();
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let c_row_buf = mat_to_row_major(coords.as_ref());
    let c_row = mat_ref_row_major(&c_row_buf, n, 2).map_err(|e| e.to_string())?;
    let mcfg = MgwrConfig::builder()
        .with_kernel(GwrKernel::Bisquare)
        .with_adaptive(true)
        .with_tol(1e-3)
        .with_max_iter(10)
        .build()
        .map_err(|e| e.to_string())?;
    let ref_fit =
        MgwrModel::fit(&y, x_mat.as_ref(), coords.as_ref(), &mcfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 2) } else { (1, 3) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "mgwr_backfit_n2k_row_major",
        warmup,
        iters,
        || {
            let fit = MgwrModel::fit(black_box(&y), black_box(x_row), black_box(c_row), &mcfg)
                .map_err(|e| e.to_string())?;
            let diff = (fit.rss - ref_fit.rss).abs();
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!(
                    "mgwr_backfit_n2k_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_ordinary_kriging_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 250usize } else { 1_000usize };
    let mut rng = SoRng::seed(807);
    let coords = Mat::from_fn(n, 2, |_, _| 10.0 * rng.next_f64());
    let z: Vec<f64> = (0..n)
        .map(|i| {
            (0.5 * coords[(i, 0)]).sin()
                + (0.4 * coords[(i, 1)]).cos()
                + 0.1 * rng.standard_normal()
        })
        .collect();
    let q_mat = Mat::from_fn(200, 2, |_, _| 10.0 * rng.next_f64());
    let c_col_buf = mat_to_col_major(coords.as_ref());
    let c_col = mat_ref_col_major(&c_col_buf, n, 2).map_err(|e| e.to_string())?;
    let q_col_buf = mat_to_col_major(q_mat.as_ref());
    let q_col = mat_ref_col_major(&q_col_buf, 200, 2).map_err(|e| e.to_string())?;
    let vgm = VariogramFit::new(VariogramModelKind::Matern { nu: 1.5 }, 0.05, 1.0, 2.5)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "ordinary_kriging_n1k_col_major",
        warmup,
        iters,
        || {
            let ok = OrdinaryKriging::fit(black_box(c_col), black_box(&z), vgm)
                .map_err(|e| e.to_string())?;
            let pred = ok.predict(black_box(q_col)).map_err(|e| e.to_string())?;
            if pred.mean.len() != 200 || !pred.variance.iter().all(|&v| v.is_finite() && v >= 0.0) {
                return Err("ordinary_kriging_n1k_col_major invalid output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_ordinary_kriging_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 250usize } else { 1_000usize };
    let mut rng = SoRng::seed(807);
    let coords = Mat::from_fn(n, 2, |_, _| 10.0 * rng.next_f64());
    let z: Vec<f64> = (0..n)
        .map(|i| {
            (0.5 * coords[(i, 0)]).sin()
                + (0.4 * coords[(i, 1)]).cos()
                + 0.1 * rng.standard_normal()
        })
        .collect();
    let q_mat = Mat::from_fn(200, 2, |_, _| 10.0 * rng.next_f64());
    let c_row_buf = mat_to_row_major(coords.as_ref());
    let c_row = mat_ref_row_major(&c_row_buf, n, 2).map_err(|e| e.to_string())?;
    let q_row_buf = mat_to_row_major(q_mat.as_ref());
    let q_row = mat_ref_row_major(&q_row_buf, 200, 2).map_err(|e| e.to_string())?;
    let vgm = VariogramFit::new(VariogramModelKind::Matern { nu: 1.5 }, 0.05, 1.0, 2.5)
        .map_err(|e| e.to_string())?;
    let ref_ok = OrdinaryKriging::fit(coords.as_ref(), &z, vgm).map_err(|e| e.to_string())?;
    let ref_pred = ref_ok.predict(q_mat.as_ref()).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "ordinary_kriging_n1k_row_major",
        warmup,
        iters,
        || {
            let ok = OrdinaryKriging::fit(black_box(c_row), black_box(&z), vgm)
                .map_err(|e| e.to_string())?;
            let pred = ok.predict(black_box(q_row)).map_err(|e| e.to_string())?;
            let diff = pred
                .mean
                .iter()
                .zip(ref_pred.mean.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-11 {
                return Err(format!(
                    "ordinary_kriging_n1k_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_esda_and_logdet_coverage(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let side = 12usize;
    let n = side * side;
    let w = SpatialWeights::from_grid(side, side, Contiguity::Queen, WeightStyle::Row)
        .map_err(|e| e.to_string())?;
    let mut rng = SoRng::seed(809);
    let x: Vec<f64> = (0..n)
        .map(|i| 10.0 + (i as f64) * 0.1 + rng.standard_normal())
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 5.0 + 0.5 * x[i] + rng.standard_normal())
        .collect();
    let flags: Vec<bool> = x.iter().map(|&v| v > 17.0).collect();
    let ecfg = EsdaConfig::default();
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "esda_global_local_and_logdet",
        warmup,
        iters,
        || {
            let ld = spatial_log_det(black_box(&w), 0.4, LogDetMethod::ExactSparseSym)
                .map_err(|e| e.to_string())?;
            let mi = moran_i(black_box(&x), black_box(&w), &ecfg).map_err(|e| e.to_string())?;
            let bv = bivariate_moran(black_box(&x), black_box(&y), black_box(&w), &ecfg)
                .map_err(|e| e.to_string())?;
            let gc = geary_c(black_box(&x), black_box(&w), &ecfg).map_err(|e| e.to_string())?;
            let gg = getis_ord_g(black_box(&x), black_box(&w), &ecfg).map_err(|e| e.to_string())?;
            let gi = getis_ord_gi_star(black_box(&x), black_box(&w), true, 1.0, 0, 42)
                .map_err(|e| e.to_string())?;
            let jc = join_counts(
                black_box(&flags),
                black_box(&w),
                JoinSampling::NonFree,
                None,
                0,
                42,
            )
            .map_err(|e| e.to_string())?;
            if !ld.log_det.is_finite()
                || !mi.statistic.is_finite()
                || !bv.statistic.is_finite()
                || !gc.statistic.is_finite()
                || !gg.statistic.is_finite()
                || gi.z_scores.len() != n
                || !jc.bb.observed.is_finite()
            {
                return Err("esda_global_local_and_logdet invalid output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_econometrics_and_gwr_coverage(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let side = 8usize;
    let n = side * side;
    let w = SpatialWeights::from_grid(side, side, Contiguity::Rook, WeightStyle::Row)
        .map_err(|e| e.to_string())?;
    let mut rng = SoRng::seed(811);
    let coords = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            (i % side) as f64
        } else {
            (i / side) as f64
        }
    });
    let x = Mat::from_fn(
        n,
        3,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y: Vec<f64> = (0..n)
        .map(|i| 1.5 + 1.1 * x[(i, 1)] - 0.7 * x[(i, 2)] + 0.4 * rng.standard_normal())
        .collect();
    let ml_cfg = SpatialMlConfig::default();
    let gm_cfg = SpatialGmConfig::builder()
        .with_method(SpatialGmMethod::ComboGstsls)
        .build()
        .map_err(|e| e.to_string())?;
    let gwr_cfg = GwrConfig::builder()
        .with_bandwidth(Some(24.0))
        .build()
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "econometrics_slx_sdm_sem_sarar_gm_lm_gwr",
        warmup,
        iters,
        || {
            let lm = spatial_lm_tests(black_box(&y), black_box(x.as_ref()), black_box(&w))
                .map_err(|e| e.to_string())?;
            let slx = SlxModel::fit(
                black_box(&y),
                black_box(x.as_ref()),
                black_box(&w),
                None,
                0.05,
            )
            .map_err(|e| e.to_string())?;
            let sdm = SdmModel::fit(black_box(&y), black_box(x.as_ref()), black_box(&w), &ml_cfg)
                .map_err(|e| e.to_string())?;
            let sem = SemModel::fit(black_box(&y), black_box(x.as_ref()), black_box(&w), &ml_cfg)
                .map_err(|e| e.to_string())?;
            let sarar = SararModel::fit(
                black_box(&y),
                black_box(x.as_ref()),
                black_box(&w),
                black_box(&w),
                &ml_cfg,
            )
            .map_err(|e| e.to_string())?;
            let gm =
                SpatialGmModel::fit(black_box(&y), black_box(x.as_ref()), black_box(&w), &gm_cfg)
                    .map_err(|e| e.to_string())?;
            let gwr = GwrModel::fit(
                black_box(&y),
                black_box(x.as_ref()),
                black_box(coords.as_ref()),
                &gwr_cfg,
            )
            .map_err(|e| e.to_string())?;
            let _w_knn = SpatialWeights::from_knn(
                coords.as_ref(),
                4,
                KnnSymmetry::Mutual,
                WeightStyle::Row,
                IslandPolicy::AllowZero,
            )
            .map_err(|e| e.to_string())?;
            if !lm.lm_sarma.statistic.is_finite()
                || slx.beta.len() != 3
                || !sdm.rho.is_finite()
                || !sem.lambda.is_finite()
                || !sarar.log_likelihood.is_finite()
                || gm.coefficients.is_empty()
                || !gwr.aicc.is_finite()
            {
                return Err("econometrics_slx_sdm_sem_sarar_gm_lm_gwr invalid output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_geostat_variogram_uk_spde_coverage(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = 64usize;
    let mut rng = SoRng::seed(813);
    let coords = Mat::from_fn(n, 2, |_, _| 5.0 * rng.next_f64());
    let z: Vec<f64> = (0..n)
        .map(|i| 0.5 * coords[(i, 0)] + (coords[(i, 1)]).sin() + 0.1 * rng.standard_normal())
        .collect();
    let mesh = TriangularMesh2d::from_regular_grid(12, 12, (0.0, 5.0), (0.0, 5.0))
        .map_err(|e| e.to_string())?;
    let obs_pts: Vec<[f64; 2]> = (0..20).map(|i| [coords[(i, 0)], coords[(i, 1)]]).collect();
    let obs_y = z[..20].to_vec();
    let q_pts = vec![[1.5, 1.5], [2.5, 2.5], [3.5, 3.5]];
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "geostat_variogram_uk_fem_spde",
        warmup,
        iters,
        || {
            let emp = empirical_variogram(
                black_box(coords.as_ref()),
                black_box(&z),
                8,
                None,
                VariogramEstimator::Matheron,
            )
            .map_err(|e| e.to_string())?;
            let vfit = fit_variogram(black_box(&emp), VariogramModelKind::Matern { nu: 1.0 })
                .map_err(|e| e.to_string())?;
            let uk = UniversalKriging::fit_polynomial(
                black_box(coords.as_ref()),
                black_box(&z),
                1,
                vfit,
            )
            .map_err(|e| e.to_string())?;
            let loo = uk.loo_cv().map_err(|e| e.to_string())?;
            let spde = FemSpdeMatern::from_range_and_sigma(mesh.clone(), 1.8, 1.0)
                .map_err(|e| e.to_string())?;
            let post = spde
                .condition(black_box(&obs_pts), black_box(&obs_y), 0.1)
                .map_err(|e| e.to_string())?;
            let spde_pred = post.predict(black_box(&q_pts)).map_err(|e| e.to_string())?;
            if !loo.rmse.is_finite()
                || !post.marginal_log_likelihood().is_finite()
                || spde_pred.mean.len() != 3
            {
                return Err("geostat_variogram_uk_fem_spde invalid output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_point_process_k_l_g_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 400usize } else { 1_500usize };
    let mut rng = SoRng::seed(815);
    let coords = Mat::from_fn(n, 2, |_, _| rng.next_f64());
    let col_buf = mat_to_col_major(coords.as_ref());
    let c_col = mat_ref_col_major(&col_buf, n, 2).map_err(|e| e.to_string())?;
    let win = RectWindow::unit_square();
    let radii: Vec<f64> = (1..=20).map(|k| 0.01 * (k as f64)).collect();
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "point_process_k_l_g_col_major",
        warmup,
        iters,
        || {
            let k_res = ripley_k(
                black_box(c_col),
                &win,
                black_box(&radii),
                EdgeCorrection::Isotropic,
            )
            .map_err(|e| e.to_string())?;
            let l_res = ripley_l(
                black_box(c_col),
                &win,
                black_box(&radii),
                EdgeCorrection::Translation,
            )
            .map_err(|e| e.to_string())?;
            let g_res = pair_correlation_g(
                black_box(c_col),
                &win,
                black_box(&radii),
                EdgeCorrection::Isotropic,
                None,
            )
            .map_err(|e| e.to_string())?;
            if !k_res.k_hat.iter().all(|v| v.is_finite())
                || !l_res.l_centered.iter().all(|v| v.is_finite())
                || !g_res.g_hat.iter().all(|v| v.is_finite())
            {
                return Err("point_process_k_l_g_col_major non-finite output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_point_process_k_l_g_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 400usize } else { 1_500usize };
    let mut rng = SoRng::seed(815);
    let coords = Mat::from_fn(n, 2, |_, _| rng.next_f64());
    let row_buf = mat_to_row_major(coords.as_ref());
    let c_row = mat_ref_row_major(&row_buf, n, 2).map_err(|e| e.to_string())?;
    let win = RectWindow::unit_square();
    let radii: Vec<f64> = (1..=20).map(|k| 0.01 * (k as f64)).collect();
    let ref_k = ripley_k(coords.as_ref(), &win, &radii, EdgeCorrection::Isotropic)
        .map_err(|e| e.to_string())?;
    let ref_g = pair_correlation_g(
        coords.as_ref(),
        &win,
        &radii,
        EdgeCorrection::Isotropic,
        None,
    )
    .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "point_process_k_l_g_row_major",
        warmup,
        iters,
        || {
            let k_res = ripley_k(
                black_box(c_row),
                &win,
                black_box(&radii),
                EdgeCorrection::Isotropic,
            )
            .map_err(|e| e.to_string())?;
            let g_res = pair_correlation_g(
                black_box(c_row),
                &win,
                black_box(&radii),
                EdgeCorrection::Isotropic,
                None,
            )
            .map_err(|e| e.to_string())?;
            let k_diff = k_res
                .k_hat
                .iter()
                .zip(ref_k.k_hat.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let g_diff = g_res
                .g_hat
                .iter()
                .zip(ref_g.g_hat.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let diff = k_diff.max(g_diff);
            if !diff.is_finite() || diff > 1e-12 {
                return Err(format!(
                    "point_process_k_l_g_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_csr_envelope_rayon(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, n_sim) = if cfg.quick { (150, 39) } else { (400, 99) };
    let mut rng = SoRng::seed(817);
    let coords = Mat::from_fn(n, 2, |_, _| rng.next_f64());
    let win = RectWindow::unit_square();
    let radii: Vec<f64> = (1..=15).map(|k| 0.015 * (k as f64)).collect();
    let env_cfg = CsrEnvelopeConfig::default().with_n_sim(n_sim).with_seed(42);
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "csr_envelope_rayon",
        warmup,
        iters,
        || {
            let env = csr_envelope(black_box(coords.as_ref()), &win, &radii, &env_cfg)
                .map_err(|e| e.to_string())?;
            if !env.mad_test.p_value.is_finite() || !env.dclf_test.p_value.is_finite() {
                return Err("csr_envelope_rayon non-finite p-value".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 13] = [
        bench_lisa_perm999_n10k,
        bench_sar_ml_sparse_sym_col_major,
        bench_sar_ml_sparse_sym_row_major,
        bench_mgwr_backfit_col_major,
        bench_mgwr_backfit_row_major,
        bench_ordinary_kriging_col_major,
        bench_ordinary_kriging_row_major,
        bench_esda_and_logdet_coverage,
        bench_econometrics_and_gwr_coverage,
        bench_geostat_variogram_uk_spde_coverage,
        bench_point_process_k_l_g_col_major,
        bench_point_process_k_l_g_row_major,
        bench_csr_envelope_rayon,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
