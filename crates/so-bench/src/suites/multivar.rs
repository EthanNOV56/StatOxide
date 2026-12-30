use std::hint::black_box;

use so_core::{MissingPolicy, SoRng, Weights};
use so_dist::{ContinuousDist, GeneralizedExtremeValue, GeneralizedPareto};
use so_linalg::{
    Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major, max_asymmetry,
};
use so_multivar::{
    DifType, EvtMethod, GaussianMixture, GevFit, GmmConfig, GmmCovType, GpdFit, ItemType,
    MirtConfig, MirtModel, Pca, PcaConfig, RandomizedPca, SemConfig, SemEstimator, SemMissing,
    SemModel, SemModelSpec, bivariate_normal_cdf, fit_fiml, fit_wlsmv, ledoit_wolf_cov, lr_dif,
    mantel_haenszel_dif, polychoric_corr, polychoric_matrix, polychoric_matrix_from_mat,
    polyserial_corr, tetrachoric_corr,
};

use crate::harness::{BenchCaseResult, RunConfig, run_case};

const CRATE_NAME: &str = "so-multivar";
const BENCH_NAME: &str = "multivar_hot";

fn make_factor_matrix(n: usize, p: usize, seed: u64) -> Mat<f64> {
    let mut rng = SoRng::seed(seed);
    let f1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let f2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    Mat::from_fn(n, p, |i, j| {
        let load1 = 0.7 * (((j % 7) as f64) - 3.0) / 3.0;
        let load2 = 0.5 * if j.is_multiple_of(2) { 1.0 } else { -1.0 };
        load1 * f1[i] + load2 * f2[i] + 0.8 * rng.standard_normal()
    })
}

fn mat_to_col_major(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

fn bench_ledoit_wolf_cov_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_000, 32) } else { (4_000, 64) };
    let x_mat = make_factor_matrix(n, p, 101);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "ledoit_wolf_cov_col_major",
        warmup,
        iters,
        || {
            let res = ledoit_wolf_cov(black_box(x_col)).map_err(|e| e.to_string())?;
            let asym = max_asymmetry(res.covariance.as_ref()).map_err(|e| e.to_string())?;
            let diag_ok = (0..p).all(|j| {
                let v = res.covariance[(j, j)];
                v.is_finite() && v > 0.0
            });
            if !diag_ok
                || !res.shrinkage.is_finite()
                || !(0.0..=1.0).contains(&res.shrinkage)
                || !res.target_scale.is_finite()
                || res.target_scale <= 0.0
                || asym > 1e-12
            {
                return Err(format!(
                    "ledoit_wolf_cov_col_major failed: shrink={:.4}, asym={asym:.3e}",
                    res.shrinkage
                ));
            }
            Ok(Some(asym))
        },
    )
}

fn bench_ledoit_wolf_cov_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_000, 32) } else { (4_000, 64) };
    let x_col = make_factor_matrix(n, p, 101);
    let x_row_buf = mat_to_row_major(x_col.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let ref_res = ledoit_wolf_cov(x_col.as_ref()).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "ledoit_wolf_cov_row_major",
        warmup,
        iters,
        || {
            let res = ledoit_wolf_cov(black_box(x_row)).map_err(|e| e.to_string())?;
            let mut max_diff = (res.shrinkage - ref_res.shrinkage)
                .abs()
                .max((res.target_scale - ref_res.target_scale).abs());
            for j in 0..p {
                for i in 0..p {
                    max_diff =
                        max_diff.max((res.covariance[(i, j)] - ref_res.covariance[(i, j)]).abs());
                }
            }
            if !max_diff.is_finite() || max_diff > 1e-10 {
                return Err(format!(
                    "ledoit_wolf_cov_row_major layout parity failed: max_diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_gmm_full_k3_n5k_p20(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_500, 12) } else { (5_000, 20) };
    let mut rng = SoRng::seed(202);
    let mut x = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        let cluster = i % 3;
        let common = 0.4 * rng.standard_normal();
        for j in 0..p {
            let shift = if j < 3 {
                match cluster {
                    0 => -3.5,
                    2 => 3.5,
                    _ => 0.0,
                }
            } else {
                0.0
            };
            x[(i, j)] = shift + common + 0.9 * rng.standard_normal();
        }
    }
    let gmm_cfg = GmmConfig {
        n_init: if cfg.quick { 2 } else { 3 },
        max_iter: 100,
        tol: 1e-5,
        reg_covar: 1e-5,
        seed: 42,
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gmm_full_k3_n5k_p20",
        warmup,
        iters,
        || {
            let gmm = GaussianMixture::fit(black_box(x.as_ref()), 3, GmmCovType::Full, &gmm_cfg)
                .map_err(|e| e.to_string())?;
            let w_sum: f64 = gmm.weights.iter().sum();
            let w_err = (w_sum - 1.0).abs();
            let balanced = gmm.weights.iter().all(|&w| w > 0.15 && w < 0.55);
            if !gmm.converged
                || !gmm.log_likelihood.is_finite()
                || !w_err.is_finite()
                || w_err > 1e-10
                || !balanced
            {
                return Err(format!(
                    "gmm_full_k3_n5k_p20 failed: conv={}, w_sum={w_sum:.6}, weights={:?}",
                    gmm.converged, gmm.weights
                ));
            }
            Ok(Some(w_err))
        },
    )
}

fn bench_randomized_pca_n5k_p32(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, k) = if cfg.quick {
        (1_500, 24, 6)
    } else {
        (5_000, 32, 8)
    };
    let mut rng = SoRng::seed(303);
    let factors = Mat::from_fn(n, k, |_, _| rng.standard_normal());
    let loadings = Mat::from_fn(k, p, |r, _| {
        let scale = 3.0 / ((r + 1) as f64).sqrt();
        scale * rng.standard_normal()
    });
    let mut x = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        for j in 0..p {
            let mut s = 0.0_f64;
            for r in 0..k {
                s += factors[(i, r)] * loadings[(r, j)];
            }
            x[(i, j)] = s + 0.25 * rng.standard_normal();
        }
    }
    let pca_ref = Pca::fit(x.as_ref(), k, false).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "randomized_pca_n5k_p32",
        warmup,
        iters,
        || {
            let rpca = RandomizedPca::fit(black_box(x.as_ref()), k, 8, 2, 42)
                .map_err(|e| e.to_string())?;
            let sv_rel_err = rpca
                .singular_values
                .iter()
                .zip(pca_ref.singular_values.iter())
                .map(|(&a, &b)| (a - b).abs() / b.max(1e-12))
                .fold(0.0_f64, f64::max);
            if !sv_rel_err.is_finite() || sv_rel_err > 1e-2 {
                return Err(format!(
                    "randomized_pca_n5k_p32 accuracy failed: sv_rel_err={sv_rel_err:.3e}"
                ));
            }
            Ok(Some(sv_rel_err))
        },
    )
}

fn bench_sem_cfa_ml_fit(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 800 } else { 2_500 };
    let mut rng = SoRng::seed(404);
    let mut data = Mat::<f64>::zeros(n, 6);
    for i in 0..n {
        let f1 = rng.standard_normal();
        let f2 = 0.4 * f1 + (1.0 - 0.16_f64).sqrt() * rng.standard_normal();
        data[(i, 0)] = 1.0 * f1 + 0.6 * rng.standard_normal();
        data[(i, 1)] = 0.8 * f1 + 0.6 * rng.standard_normal();
        data[(i, 2)] = 0.9 * f1 + 0.6 * rng.standard_normal();
        data[(i, 3)] = 1.0 * f2 + 0.6 * rng.standard_normal();
        data[(i, 4)] = 0.75 * f2 + 0.6 * rng.standard_normal();
        data[(i, 5)] = 1.1 * f2 + 0.6 * rng.standard_normal();
    }
    let syntax = "f1 =~ x1 + x2 + x3\nf2 =~ x4 + x5 + x6";
    let spec = SemModelSpec::parse(syntax).map_err(|e| e.to_string())?;
    let cols = ["x1", "x2", "x3", "x4", "x5", "x6"];
    let sem_cfg = SemConfig::default();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "sem_cfa_ml_fit",
        warmup,
        iters,
        || {
            let fit = SemModel::fit(&spec, black_box(data.as_ref()), &cols, &sem_cfg)
                .map_err(|e| e.to_string())?;
            let srmr = fit.fit_indices.srmr;
            if !fit.converged
                || !srmr.is_finite()
                || fit.fit_indices.cfi < 0.95
                || fit.fit_indices.rmsea > 0.08
                || srmr > 0.06
            {
                return Err(format!(
                    "sem_cfa_ml_fit failed: conv={}, cfi={:.4}, rmsea={:.4}, srmr={srmr:.4}",
                    fit.converged, fit.fit_indices.cfi, fit.fit_indices.rmsea
                ));
            }
            Ok(Some(srmr))
        },
    )
}

fn bench_gev_gpd_evt_mle(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 1_000 } else { 4_000 };
    let mut rng = SoRng::seed(505);
    let gev_true = GeneralizedExtremeValue::new(10.0, 2.0, 0.2).map_err(|e| e.to_string())?;
    let maxima = gev_true.sample_vec(&mut rng, n);

    let gpd_true = GeneralizedPareto::new(1.0, 2.0, 0.25).map_err(|e| e.to_string())?;
    let mut pot_data = Vec::with_capacity(2 * n);
    for _ in 0..n {
        pot_data.push(rng.next_f64());
    }
    for _ in 0..n {
        pot_data.push(gpd_true.sample(&mut rng));
    }
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gev_gpd_evt_mle",
        warmup,
        iters,
        || {
            let gev = GevFit::fit(black_box(&maxima), EvtMethod::Mle).map_err(|e| e.to_string())?;
            let gpd = GpdFit::fit(black_box(&pot_data), 1.0, EvtMethod::Mle)
                .map_err(|e| e.to_string())?;
            let param_err = (gev.loc - 10.0)
                .abs()
                .max((gev.scale - 2.0).abs())
                .max((gev.shape - 0.2).abs())
                .max((gpd.scale - 2.0).abs())
                .max((gpd.shape - 0.25).abs());
            if !gev.converged || !gpd.converged || !param_err.is_finite() || param_err > 0.45 {
                return Err(format!(
                    "gev_gpd_evt_mle failed: gev_conv={}, gpd_conv={}, param_err={param_err:.3e}",
                    gev.converged, gpd.converged
                ));
            }
            Ok(Some(param_err))
        },
    )
}

fn make_weighted_pca_fixture(n: usize, p: usize) -> (Mat<f64>, Vec<f64>) {
    let mut x = make_factor_matrix(n, p, 606);
    let mut rng = SoRng::seed(607);
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        if i % 250 == 13 {
            x[(i, 0)] = f64::NAN;
        }
        w.push(if i % 20 == 0 {
            0.0
        } else {
            0.5 + 2.5 * rng.next_f64()
        });
    }
    (x, w)
}

fn bench_weighted_pca_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, k) = if cfg.quick {
        (1_200, 24, 6)
    } else {
        (4_000, 32, 8)
    };
    let (x_mat, w_raw) = make_weighted_pca_fixture(n, p);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let pca_cfg = PcaConfig {
        n_components: Some(k),
        center: true,
        standardize: true,
        zero_pad_rank_deficient: false,
        weights: Weights::analytic(w_raw).map_err(|e| e.to_string())?,
        missing: MissingPolicy::Omit,
    };
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "weighted_pca_col_major",
        warmup,
        iters,
        || {
            let fit =
                Pca::fit_with_config(black_box(x_col), &pca_cfg).map_err(|e| e.to_string())?;
            let tot_err = (fit.total_variance - (p as f64)).abs();
            if !tot_err.is_finite() || tot_err > 1e-10 || fit.n_components != k {
                return Err(format!(
                    "weighted_pca_col_major failed: total_var={:.6}, err={tot_err:.3e}",
                    fit.total_variance
                ));
            }
            Ok(Some(tot_err))
        },
    )
}

fn bench_weighted_pca_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, k) = if cfg.quick {
        (1_200, 24, 6)
    } else {
        (4_000, 32, 8)
    };
    let (x_mat, w_raw) = make_weighted_pca_fixture(n, p);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let pca_cfg = PcaConfig {
        n_components: Some(k),
        center: true,
        standardize: true,
        zero_pad_rank_deficient: false,
        weights: Weights::analytic(w_raw).map_err(|e| e.to_string())?,
        missing: MissingPolicy::Omit,
    };
    let ref_fit = Pca::fit_with_config(x_mat.as_ref(), &pca_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "weighted_pca_row_major",
        warmup,
        iters,
        || {
            let fit =
                Pca::fit_with_config(black_box(x_row), &pca_cfg).map_err(|e| e.to_string())?;
            let max_diff = fit
                .explained_variance
                .iter()
                .zip(ref_fit.explained_variance.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !max_diff.is_finite() || max_diff > 1e-11 {
                return Err(format!(
                    "weighted_pca_row_major layout parity failed: max_diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn make_fiml_p12_fixture(
    n: usize,
    seed: u64,
) -> Result<(Mat<f64>, SemModelSpec, [&'static str; 12]), String> {
    let mut rng = SoRng::seed(seed);
    let mut data = Mat::<f64>::zeros(n, 12);
    for i in 0..n {
        let f1 = rng.standard_normal();
        let f2 = 0.4 * f1 + (1.0 - 0.16_f64).sqrt() * rng.standard_normal();
        let f3 = 0.3 * f1 + 0.3 * f2 + (1.0 - 0.252_f64).sqrt() * rng.standard_normal();
        for j in 0..4 {
            let lam = 0.8 + 0.1 * (j as f64);
            data[(i, j)] = lam * f1 + 0.6 * rng.standard_normal();
        }
        for j in 4..8 {
            let lam = 0.75 + 0.1 * ((j - 4) as f64);
            data[(i, j)] = lam * f2 + 0.6 * rng.standard_normal();
        }
        for j in 8..12 {
            let lam = 0.85 + 0.08 * ((j - 8) as f64);
            data[(i, j)] = lam * f3 + 0.6 * rng.standard_normal();
        }
        if i % 6 == 0 {
            data[(i, 3)] = f64::NAN;
        }
        if i % 9 == 0 {
            data[(i, 7)] = f64::NAN;
        }
        if i % 13 == 0 {
            data[(i, 11)] = f64::NAN;
        }
    }
    let syntax = "f1 =~ x1 + x2 + x3 + x4\nf2 =~ x5 + x6 + x7 + x8\nf3 =~ x9 + x10 + x11 + x12";
    let spec = SemModelSpec::parse(syntax).map_err(|e| e.to_string())?;
    let cols = [
        "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12",
    ];
    Ok((data, spec, cols))
}

fn bench_sem_fiml_n2k_p12_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 500 } else { 2_000 };
    let (data_mat, spec, cols) = make_fiml_p12_fixture(n, 801)?;
    let col_buf = mat_to_col_major(data_mat.as_ref());
    let x_col = mat_ref_col_major(&col_buf, n, 12).map_err(|e| e.to_string())?;
    let fiml_cfg = SemConfig {
        missing: SemMissing::Fiml,
        tol: 1e-7,
        ..SemConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "sem_fiml_n2k_p12_col_major",
        warmup,
        iters,
        || {
            let fit =
                fit_fiml(&spec, black_box(x_col), &cols, &fiml_cfg).map_err(|e| e.to_string())?;
            if !fit.sem_fit.converged || fit.sem_fit.fit_indices.cfi < 0.90 {
                return Err(format!(
                    "sem_fiml_n2k_p12_col_major failed: conv={}, cfi={:.4}",
                    fit.sem_fit.converged, fit.sem_fit.fit_indices.cfi
                ));
            }
            Ok(Some(fit.sem_fit.fit_indices.rmsea))
        },
    )
}

fn bench_sem_fiml_n2k_p12_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 500 } else { 2_000 };
    let (data_mat, spec, cols) = make_fiml_p12_fixture(n, 801)?;
    let row_buf = mat_to_row_major(data_mat.as_ref());
    let x_row = mat_ref_row_major(&row_buf, n, 12).map_err(|e| e.to_string())?;
    let fiml_cfg = SemConfig {
        missing: SemMissing::Fiml,
        tol: 1e-7,
        ..SemConfig::default()
    };
    let ref_fit = SemModel::fit_fiml(&spec, data_mat.as_ref(), &cols, &fiml_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "sem_fiml_n2k_p12_row_major",
        warmup,
        iters,
        || {
            let fit = SemModel::fit_fiml(&spec, black_box(x_row), &cols, &fiml_cfg)
                .map_err(|e| e.to_string())?;
            let max_diff = fit
                .sem_fit
                .free_theta
                .iter()
                .zip(ref_fit.sem_fit.free_theta.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !max_diff.is_finite() || max_diff > 1e-8 {
                return Err(format!(
                    "sem_fiml_n2k_p12_row_major layout parity failed: diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn make_mirt_2d_fixture(n: usize, j_cnt: usize, seed: u64) -> (Mat<f64>, Vec<Vec<bool>>) {
    let mut rng = SoRng::seed(seed);
    let mut resp = Mat::<f64>::zeros(n, j_cnt);
    let half = j_cnt / 2;
    let mut mask = vec![vec![false, false]; j_cnt];
    for (j, row) in mask.iter_mut().enumerate() {
        if j < half {
            row[0] = true;
        } else {
            row[1] = true;
        }
    }
    for i in 0..n {
        let f1 = rng.standard_normal();
        let f2 = 0.4 * f1 + (1.0 - 0.16_f64).sqrt() * rng.standard_normal();
        for j in 0..j_cnt {
            let eta = if j < half {
                1.2 * f1 + 0.15 * ((j as f64) - 0.5 * (half as f64))
            } else {
                1.2 * f2 + 0.15 * (((j - half) as f64) - 0.5 * (half as f64))
            };
            let p = 1.0 / (1.0 + (-eta).exp());
            resp[(i, j)] = if rng.next_f64() < p { 1.0 } else { 0.0 };
        }
    }
    (resp, mask)
}

fn bench_mirt_2pl_2d_n2k_j20_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, j_cnt, n_quad) = if cfg.quick {
        (400, 10, 7)
    } else {
        (2_000, 20, 11)
    };
    let (resp_mat, mask) = make_mirt_2d_fixture(n, j_cnt, 802);
    let col_buf = mat_to_col_major(resp_mat.as_ref());
    let x_col = mat_ref_col_major(&col_buf, n, j_cnt).map_err(|e| e.to_string())?;
    let mirt_cfg = MirtConfig {
        n_factors: 2,
        item_types: vec![ItemType::TwoPl],
        factor_mask: Some(mask),
        estimate_factor_cov: true,
        n_quad: Some(n_quad),
        max_iter: if cfg.quick { 40 } else { 100 },
        tol: 1e-4,
        ..MirtConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "mirt_2pl_2d_n2k_j20_col_major",
        warmup,
        iters,
        || {
            let fit = MirtModel::fit(black_box(x_col), &mirt_cfg).map_err(|e| e.to_string())?;
            if !fit.log_likelihood.is_finite() {
                return Err("mirt_2pl_2d_n2k_j20_col_major non-finite loglik".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_mirt_2pl_2d_n2k_j20_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, j_cnt, n_quad) = if cfg.quick {
        (400, 10, 7)
    } else {
        (2_000, 20, 11)
    };
    let (resp_mat, mask) = make_mirt_2d_fixture(n, j_cnt, 802);
    let row_buf = mat_to_row_major(resp_mat.as_ref());
    let x_row = mat_ref_row_major(&row_buf, n, j_cnt).map_err(|e| e.to_string())?;
    let mirt_cfg = MirtConfig {
        n_factors: 2,
        item_types: vec![ItemType::TwoPl],
        factor_mask: Some(mask),
        estimate_factor_cov: true,
        n_quad: Some(n_quad),
        max_iter: if cfg.quick { 40 } else { 100 },
        tol: 1e-4,
        ..MirtConfig::default()
    };
    let ref_fit = MirtModel::fit(resp_mat.as_ref(), &mirt_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "mirt_2pl_2d_n2k_j20_row_major",
        warmup,
        iters,
        || {
            let fit = MirtModel::fit(black_box(x_row), &mirt_cfg).map_err(|e| e.to_string())?;
            let diff = (fit.log_likelihood - ref_fit.log_likelihood).abs();
            if !diff.is_finite() || diff > 1e-8 {
                return Err(format!(
                    "mirt_2pl_2d_n2k_j20_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_wave_c4_multivar_coverage(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 240 } else { 500 };
    let mut rng = SoRng::seed(803);
    let mut x_cont = Vec::with_capacity(n);
    let mut x_ord = Vec::with_capacity(n);
    let mut y_ord = Vec::with_capacity(n);
    let mut x_bin = Vec::with_capacity(n);
    let mut y_bin = Vec::with_capacity(n);
    let mut ord_mat = Mat::<f64>::zeros(n, 4);
    let mut dif_resp = Mat::<f64>::zeros(n, 5);
    let focal: Vec<bool> = (0..n).map(|i| i >= n / 2).collect();

    for i in 0..n {
        let f = rng.standard_normal();
        let z1 = 0.8 * f + 0.6 * rng.standard_normal();
        let z2 = 0.8 * f + 0.6 * rng.standard_normal();
        let z3 = 0.8 * f + 0.6 * rng.standard_normal();
        let z4 = 0.8 * f + 0.6 * rng.standard_normal();
        x_cont.push(z1);
        let c1 = if z1 < -0.5 {
            0
        } else if z1 < 0.5 {
            1
        } else {
            2
        };
        let c2 = if z2 < -0.5 {
            0
        } else if z2 < 0.5 {
            1
        } else {
            2
        };
        x_ord.push(c1);
        y_ord.push(c2);
        x_bin.push(z1 >= 0.0);
        y_bin.push(z2 >= 0.0);
        ord_mat[(i, 0)] = c1 as f64;
        ord_mat[(i, 1)] = c2 as f64;
        ord_mat[(i, 2)] = (if z3 < -0.5 {
            0
        } else if z3 < 0.5 {
            1
        } else {
            2
        }) as f64;
        ord_mat[(i, 3)] = (if z4 < -0.5 {
            0
        } else if z4 < 0.5 {
            1
        } else {
            2
        }) as f64;
        for j in 0..5 {
            let p = 1.0 / (1.0 + (-1.1 * f).exp());
            dif_resp[(i, j)] = if rng.next_f64() < p { 1.0 } else { 0.0 };
        }
    }
    let poly_cols = vec![x_ord.clone(), y_ord.clone()];
    let spec_ord = SemModelSpec::parse("f =~ x1 + x2 + x3 + x4").map_err(|e| e.to_string())?;
    let cols_ord = ["x1", "x2", "x3", "x4"];
    let wlsmv_cfg = SemConfig {
        estimator: SemEstimator::Wlsmv,
        ..SemConfig::default()
    };
    let dif_cfg = MirtConfig {
        n_factors: 1,
        item_types: vec![ItemType::TwoPl],
        n_quad: Some(9),
        max_iter: 30,
        tol: 1e-3,
        ..MirtConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "wave_c4_multivar_coverage",
        warmup,
        iters,
        || {
            let bvn = bivariate_normal_cdf(black_box(0.3), black_box(-0.2), black_box(0.75));
            let pc = polychoric_corr(&x_ord, &y_ord, None).map_err(|e| e.to_string())?;
            let tc = tetrachoric_corr(&x_bin, &y_bin, Some(0.5)).map_err(|e| e.to_string())?;
            let ps = polyserial_corr(&x_cont, &y_ord).map_err(|e| e.to_string())?;
            let pm = polychoric_matrix(&poly_cols, None).map_err(|e| e.to_string())?;
            let pmm = polychoric_matrix_from_mat(ord_mat.as_ref(), Some(0.5))
                .map_err(|e| e.to_string())?;
            let wf = fit_wlsmv(&spec_ord, ord_mat.as_ref(), &cols_ord, &wlsmv_cfg)
                .map_err(|e| e.to_string())?;
            let mh =
                mantel_haenszel_dif(dif_resp.as_ref(), &focal, true).map_err(|e| e.to_string())?;
            let lr = lr_dif(dif_resp.as_ref(), &focal, &dif_cfg, DifType::Uniform)
                .map_err(|e| e.to_string())?;
            if !bvn.is_finite()
                || !pc.rho.is_finite()
                || !tc.rho.is_finite()
                || !ps.rho.is_finite()
                || !pm.corr[(0, 1)].is_finite()
                || !pmm.corr[(0, 1)].is_finite()
                || !wf.wlsmv_chi2.is_finite()
                || mh.is_empty()
                || lr.is_empty()
            {
                return Err("wave_c4_multivar_coverage produced non-finite output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 13] = [
        bench_ledoit_wolf_cov_col_major,
        bench_ledoit_wolf_cov_row_major,
        bench_gmm_full_k3_n5k_p20,
        bench_randomized_pca_n5k_p32,
        bench_sem_cfa_ml_fit,
        bench_gev_gpd_evt_mle,
        bench_weighted_pca_col_major,
        bench_weighted_pca_row_major,
        bench_sem_fiml_n2k_p12_col_major,
        bench_sem_fiml_n2k_p12_row_major,
        bench_mirt_2pl_2d_n2k_j20_col_major,
        bench_mirt_2pl_2d_n2k_j20_row_major,
        bench_wave_c4_multivar_coverage,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
