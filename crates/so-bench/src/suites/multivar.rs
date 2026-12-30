use std::hint::black_box;

use so_core::{MissingPolicy, SoRng, Weights};
use so_dist::{ContinuousDist, GeneralizedExtremeValue, GeneralizedPareto};
use so_linalg::{
    Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major, max_asymmetry,
};
use so_multivar::{
    CorrespondenceAnalysis, DifType, EvtMethod, GaussianMixture, GevFit, GmmConfig, GmmCovType,
    GpdFit, IlrBasis, ItemType, LcaConfig, LcaModel, LpaConfig, LpaCovProfile, LpaModel, McaMethod,
    Mds, MdsConfig, MdsMethod, MdsTieHandling, MirtConfig, MirtModel, Pca, PcaConfig,
    RandomizedPca, SemConfig, SemEstimator, SemMissing, SemModel, SemModelSpec, aitchison_center,
    aitchison_distance, alr, bivariate_normal_cdf, closure, clr,
    compositional_predictor_regression, compositional_regression, fit_fiml, fit_wlsmv, ilr,
    ilr_basis_matrix, inv_alr, inv_clr, inv_ilr, ledoit_wolf_cov, lr_dif, mantel_haenszel_dif,
    polychoric_corr, polychoric_matrix, polychoric_matrix_from_mat, polyserial_corr,
    replace_zeros_multiplicative, tetrachoric_corr, variation_matrix,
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

fn make_coda_fixture(n: usize, d: usize, seed: u64) -> (Mat<f64>, Mat<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let raw = Mat::from_fn(n, d, |_, _| 0.5 + 3.0 * rng.next_f64());
    let x_cov = Mat::from_fn(n, 3, |_, _| rng.standard_normal());
    let y_real: Vec<f64> = (0..n)
        .map(|i| 1.2 + 0.8 * (raw[(i, 0)] / raw[(i, 1)]).ln() + 0.3 * rng.standard_normal())
        .collect();
    (raw, x_cov, y_real)
}

fn run_coda_pipeline(
    comp: MatRef<'_, f64>,
    x_cov: MatRef<'_, f64>,
    y_real: &[f64],
) -> Result<f64, String> {
    let d = comp.ncols();
    let cl = closure(comp, 1.0).map_err(|e| e.to_string())?;
    let dl = vec![1e-3; d];
    let rep = replace_zeros_multiplicative(cl.as_ref(), &dl, 1.0).map_err(|e| e.to_string())?;
    let c = clr(rep.as_ref()).map_err(|e| e.to_string())?;
    let _ic = inv_clr(c.as_ref(), 1.0).map_err(|e| e.to_string())?;
    let a = alr(rep.as_ref(), None).map_err(|e| e.to_string())?;
    let _ia = inv_alr(a.as_ref(), None, 1.0).map_err(|e| e.to_string())?;
    let _psi = ilr_basis_matrix(d, &IlrBasis::Helmert).map_err(|e| e.to_string())?;
    let il = ilr(rep.as_ref(), &IlrBasis::Helmert).map_err(|e| e.to_string())?;
    let _iil = inv_ilr(il.as_ref(), &IlrBasis::Helmert, 1.0).map_err(|e| e.to_string())?;
    let r0: Vec<f64> = (0..d).map(|j| rep[(0, j)]).collect();
    let r1: Vec<f64> = (0..d).map(|j| rep[(1, j)]).collect();
    let da = aitchison_distance(&r0, &r1).map_err(|e| e.to_string())?;
    let cen = aitchison_center(rep.as_ref(), 1.0).map_err(|e| e.to_string())?;
    let t_mat = variation_matrix(rep.as_ref()).map_err(|e| e.to_string())?;
    let reg_y = compositional_regression(rep.as_ref(), x_cov, &IlrBasis::Helmert, 1.0)
        .map_err(|e| e.to_string())?;
    let _py = reg_y.predict(x_cov).map_err(|e| e.to_string())?;
    let reg_x = compositional_predictor_regression(y_real, rep.as_ref(), &IlrBasis::Helmert)
        .map_err(|e| e.to_string())?;
    let _px = reg_x.predict(rep.as_ref()).map_err(|e| e.to_string())?;
    if !da.is_finite()
        || !cen[0].is_finite()
        || !t_mat[(0, 1)].is_finite()
        || !reg_y.r_squared_aitchison.is_finite()
        || !reg_x.r_squared.is_finite()
    {
        return Err("coda pipeline produced non-finite result".to_owned());
    }
    Ok(reg_y.r_squared_aitchison + reg_x.r_squared)
}

fn bench_coda_suite_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, d) = if cfg.quick { (300, 6) } else { (1_500, 10) };
    let (raw, x_cov, y_real) = make_coda_fixture(n, d, 901);
    let col_buf = mat_to_col_major(raw.as_ref());
    let x_col = mat_ref_col_major(&col_buf, n, d).map_err(|e| e.to_string())?;
    let cov_buf = mat_to_col_major(x_cov.as_ref());
    let cov_col = mat_ref_col_major(&cov_buf, n, 3).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "coda_suite_col_major",
        warmup,
        iters,
        || {
            let score =
                run_coda_pipeline(black_box(x_col), black_box(cov_col), black_box(&y_real))?;
            Ok(Some(score))
        },
    )
}

fn bench_coda_suite_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, d) = if cfg.quick { (300, 6) } else { (1_500, 10) };
    let (raw, x_cov, y_real) = make_coda_fixture(n, d, 901);
    let row_buf = mat_to_row_major(raw.as_ref());
    let x_row = mat_ref_row_major(&row_buf, n, d).map_err(|e| e.to_string())?;
    let cov_buf = mat_to_row_major(x_cov.as_ref());
    let cov_row = mat_ref_row_major(&cov_buf, n, 3).map_err(|e| e.to_string())?;
    let ref_score = run_coda_pipeline(raw.as_ref(), x_cov.as_ref(), &y_real)?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "coda_suite_row_major",
        warmup,
        iters,
        || {
            let score =
                run_coda_pipeline(black_box(x_row), black_box(cov_row), black_box(&y_real))?;
            let diff = (score - ref_score).abs();
            if !diff.is_finite() || diff > 1e-11 {
                return Err(format!(
                    "coda_suite_row_major parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn make_lca_lpa_fixtures(n: usize, seed: u64) -> (Mat<f64>, Vec<Vec<usize>>, Mat<f64>) {
    let mut rng = SoRng::seed(seed);
    let mut y_cat = Mat::<f64>::zeros(n, 4);
    let mut rows_cat = Vec::with_capacity(n);
    let mut x_cont = Mat::<f64>::zeros(n, 3);
    for i in 0..n {
        let cls = if i.is_multiple_of(2) { 0 } else { 1 };
        let mut r = Vec::with_capacity(4);
        for j in 0..4 {
            let p_hi = if cls == 0 { 0.82 } else { 0.18 };
            let c = if rng.next_f64() < p_hi { 0 } else { 1 };
            y_cat[(i, j)] = c as f64;
            r.push(c);
        }
        rows_cat.push(r);
        let shift = if cls == 0 { -2.5 } else { 2.5 };
        for j in 0..3 {
            x_cont[(i, j)] = shift + 0.8 * rng.standard_normal();
        }
    }
    (y_cat, rows_cat, x_cont)
}

fn bench_lca_lpa_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, n_boot) = if cfg.quick { (200, 5) } else { (600, 11) };
    let (y_mat, y_rows, x_mat) = make_lca_lpa_fixtures(n, 902);
    let y_buf = mat_to_col_major(y_mat.as_ref());
    let y_col = mat_ref_col_major(&y_buf, n, 4).map_err(|e| e.to_string())?;
    let x_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_buf, n, 3).map_err(|e| e.to_string())?;
    let lca_cfg = LcaConfig {
        n_classes: 2,
        n_init: 3,
        max_iter: 100,
        seed: 42,
        ..LcaConfig::default()
    };
    let lpa_cfg = LpaConfig {
        n_profiles: 2,
        profile: LpaCovProfile::FreeFull,
        n_init: 3,
        max_iter: 100,
        seed: 42,
        ..LpaConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "lca_lpa_col_major",
        warmup,
        iters,
        || {
            let lca = LcaModel::fit(black_box(y_col), &lca_cfg).map_err(|e| e.to_string())?;
            let _lca_c = LcaModel::fit_categories(&y_rows, &lca_cfg).map_err(|e| e.to_string())?;
            let _lca_p = lca.predict(black_box(y_col)).map_err(|e| e.to_string())?;
            let blrt_lca =
                LcaModel::blrt(black_box(y_col), 1, n_boot, &lca_cfg).map_err(|e| e.to_string())?;
            let lpa = LpaModel::fit(black_box(x_col), &lpa_cfg).map_err(|e| e.to_string())?;
            let _lpa_p = lpa.predict(black_box(x_col)).map_err(|e| e.to_string())?;
            let blrt_lpa =
                LpaModel::blrt(black_box(x_col), 1, n_boot, &lpa_cfg).map_err(|e| e.to_string())?;
            if !lca.pearson_chi2.is_finite()
                || !lpa.bic.is_finite()
                || !blrt_lca.p_value.is_finite()
                || !blrt_lpa.p_value.is_finite()
            {
                return Err("lca_lpa_col_major non-finite output".to_owned());
            }
            Ok(Some(lca.entropy))
        },
    )
}

fn bench_lca_lpa_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 200 } else { 600 };
    let (y_mat, _, x_mat) = make_lca_lpa_fixtures(n, 902);
    let y_buf = mat_to_row_major(y_mat.as_ref());
    let y_row = mat_ref_row_major(&y_buf, n, 4).map_err(|e| e.to_string())?;
    let x_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_buf, n, 3).map_err(|e| e.to_string())?;
    let lca_cfg = LcaConfig {
        n_classes: 2,
        n_init: 3,
        max_iter: 100,
        seed: 42,
        ..LcaConfig::default()
    };
    let lpa_cfg = LpaConfig {
        n_profiles: 2,
        profile: LpaCovProfile::FreeFull,
        n_init: 3,
        max_iter: 100,
        seed: 42,
        ..LpaConfig::default()
    };
    let ref_lca = LcaModel::fit(y_mat.as_ref(), &lca_cfg).map_err(|e| e.to_string())?;
    let ref_lpa = LpaModel::fit(x_mat.as_ref(), &lpa_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "lca_lpa_row_major",
        warmup,
        iters,
        || {
            let lca = LcaModel::fit(black_box(y_row), &lca_cfg).map_err(|e| e.to_string())?;
            let lpa = LpaModel::fit(black_box(x_row), &lpa_cfg).map_err(|e| e.to_string())?;
            let diff = (lca.log_likelihood - ref_lca.log_likelihood)
                .abs()
                .max((lpa.log_likelihood - ref_lpa.log_likelihood).abs());
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("lca_lpa_row_major parity failed: diff={diff:.3e}"));
            }
            Ok(Some(diff))
        },
    )
}

fn make_ca_mca_fixtures(n_mca: usize, seed: u64) -> (Mat<f64>, Mat<f64>, Vec<Vec<usize>>) {
    let mut rng = SoRng::seed(seed);
    let ca_tbl = Mat::from_fn(8, 6, |i, j| {
        let diag = if i == j { 35.0 } else { 5.0 };
        diag + (15.0 * rng.next_f64()).round()
    });
    let mut mca_mat = Mat::<f64>::zeros(n_mca, 4);
    let mut mca_rows = Vec::with_capacity(n_mca);
    for i in 0..n_mca {
        let c0 = i % 3;
        let c1 = (i + (i / 5)) % 3;
        let c2 = if rng.next_f64() < 0.7 {
            c0
        } else {
            (c0 + 1) % 3
        };
        let c3 = i % 2;
        mca_mat[(i, 0)] = c0 as f64;
        mca_mat[(i, 1)] = c1 as f64;
        mca_mat[(i, 2)] = c2 as f64;
        mca_mat[(i, 3)] = c3 as f64;
        mca_rows.push(vec![c0, c1, c2, c3]);
    }
    (ca_tbl, mca_mat, mca_rows)
}

fn bench_correspondence_ca_mca_col_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n_mca = if cfg.quick { 200 } else { 1_000 };
    let (ca_mat, mca_mat, mca_rows) = make_ca_mca_fixtures(n_mca, 903);
    let ca_buf = mat_to_col_major(ca_mat.as_ref());
    let ca_col = mat_ref_col_major(&ca_buf, 8, 6).map_err(|e| e.to_string())?;
    let mca_buf = mat_to_col_major(mca_mat.as_ref());
    let mca_col = mat_ref_col_major(&mca_buf, n_mca, 4).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "correspondence_ca_mca_col_major",
        warmup,
        iters,
        || {
            let ca = CorrespondenceAnalysis::fit_ca(black_box(ca_col), None)
                .map_err(|e| e.to_string())?;
            let _sr = ca
                .project_supplementary_rows(black_box(ca_col))
                .map_err(|e| e.to_string())?;
            let _sc = ca
                .project_supplementary_cols(black_box(ca_col))
                .map_err(|e| e.to_string())?;
            let mca_i =
                CorrespondenceAnalysis::fit_mca(black_box(mca_col), Some(3), McaMethod::Indicator)
                    .map_err(|e| e.to_string())?;
            let mca_b =
                CorrespondenceAnalysis::fit_mca(black_box(mca_col), Some(3), McaMethod::Burt)
                    .map_err(|e| e.to_string())?;
            let _mca_c = CorrespondenceAnalysis::fit_mca_categories(
                &mca_rows,
                Some(3),
                McaMethod::Indicator,
            )
            .map_err(|e| e.to_string())?;
            if !ca.total_inertia.is_finite()
                || !mca_i.greenacre_total_inertia.is_finite()
                || !mca_b.total_inertia.is_finite()
            {
                return Err("correspondence_ca_mca_col_major non-finite output".to_owned());
            }
            Ok(Some(ca.total_inertia))
        },
    )
}

fn bench_correspondence_ca_mca_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n_mca = if cfg.quick { 200 } else { 1_000 };
    let (ca_mat, mca_mat, _) = make_ca_mca_fixtures(n_mca, 903);
    let ca_buf = mat_to_row_major(ca_mat.as_ref());
    let ca_row = mat_ref_row_major(&ca_buf, 8, 6).map_err(|e| e.to_string())?;
    let mca_buf = mat_to_row_major(mca_mat.as_ref());
    let mca_row = mat_ref_row_major(&mca_buf, n_mca, 4).map_err(|e| e.to_string())?;
    let ref_ca =
        CorrespondenceAnalysis::fit_ca(ca_mat.as_ref(), None).map_err(|e| e.to_string())?;
    let ref_mca = CorrespondenceAnalysis::fit_mca(mca_mat.as_ref(), Some(3), McaMethod::Indicator)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "correspondence_ca_mca_row_major",
        warmup,
        iters,
        || {
            let ca = CorrespondenceAnalysis::fit_ca(black_box(ca_row), None)
                .map_err(|e| e.to_string())?;
            let mca =
                CorrespondenceAnalysis::fit_mca(black_box(mca_row), Some(3), McaMethod::Indicator)
                    .map_err(|e| e.to_string())?;
            let diff = (ca.total_inertia - ref_ca.total_inertia)
                .abs()
                .max((mca.greenacre_total_inertia - ref_mca.greenacre_total_inertia).abs());
            if !diff.is_finite() || diff > 1e-12 {
                return Err(format!(
                    "correspondence_ca_mca_row_major parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn make_mds_fixture(n: usize, seed: u64) -> (Mat<f64>, Mat<f64>) {
    let mut rng = SoRng::seed(seed);
    let pts = Mat::from_fn(n, 2, |_, _| 2.0 * rng.standard_normal());
    let mut dissim = Mat::<f64>::zeros(n, n);
    let mut weights = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = pts[(i, 0)] - pts[(j, 0)];
            let dy = pts[(i, 1)] - pts[(j, 1)];
            let d = (dx * dx + dy * dy).sqrt();
            let warped = d + 0.15 * d * d;
            dissim[(i, j)] = warped;
            dissim[(j, i)] = warped;
            let w = 1.0 + ((i + j) % 3) as f64;
            weights[(i, j)] = w;
            weights[(j, i)] = w;
        }
    }
    (dissim, weights)
}

fn bench_mds_classical_smacof_col_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 25 } else { 55 };
    let (d_mat, w_mat) = make_mds_fixture(n, 904);
    let d_buf = mat_to_col_major(d_mat.as_ref());
    let d_col = mat_ref_col_major(&d_buf, n, n).map_err(|e| e.to_string())?;
    let w_buf = mat_to_col_major(w_mat.as_ref());
    let w_col = mat_ref_col_major(&w_buf, n, n).map_err(|e| e.to_string())?;
    let cfg_cl = MdsConfig {
        n_components: 2,
        method: MdsMethod::Classical,
        ..MdsConfig::default()
    };
    let cfg_m = MdsConfig {
        n_components: 2,
        method: MdsMethod::MetricSmacof,
        max_iter: 100,
        tol: 1e-6,
        ..MdsConfig::default()
    };
    let cfg_nm_p = MdsConfig {
        n_components: 2,
        method: MdsMethod::NonMetricSmacof,
        tie_handling: MdsTieHandling::Primary,
        max_iter: 100,
        tol: 1e-6,
        ..MdsConfig::default()
    };
    let cfg_nm_s = MdsConfig {
        tie_handling: MdsTieHandling::Secondary,
        ..cfg_nm_p.clone()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (2, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "mds_classical_smacof_col_major",
        warmup,
        iters,
        || {
            let f_cl = Mds::fit(black_box(d_col), &cfg_cl).map_err(|e| e.to_string())?;
            let f_mw = Mds::fit_weighted(black_box(d_col), Some(black_box(w_col)), &cfg_m)
                .map_err(|e| e.to_string())?;
            let f_nmp = Mds::fit(black_box(d_col), &cfg_nm_p).map_err(|e| e.to_string())?;
            let f_nms = Mds::fit(black_box(d_col), &cfg_nm_s).map_err(|e| e.to_string())?;
            if !f_cl.stress_1.is_finite()
                || !f_mw.stress_1.is_finite()
                || !f_nmp.stress_1.is_finite()
                || !f_nms.stress_1.is_finite()
                || f_nmp.stress_1 > 0.15
            {
                return Err(format!(
                    "mds_classical_smacof_col_major failed: nm_stress={:.4}",
                    f_nmp.stress_1
                ));
            }
            Ok(Some(f_nmp.stress_1))
        },
    )
}

fn bench_mds_classical_smacof_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 25 } else { 55 };
    let (d_mat, w_mat) = make_mds_fixture(n, 904);
    let d_buf = mat_to_row_major(d_mat.as_ref());
    let d_row = mat_ref_row_major(&d_buf, n, n).map_err(|e| e.to_string())?;
    let w_buf = mat_to_row_major(w_mat.as_ref());
    let w_row = mat_ref_row_major(&w_buf, n, n).map_err(|e| e.to_string())?;
    let cfg_nm = MdsConfig {
        n_components: 2,
        method: MdsMethod::NonMetricSmacof,
        tie_handling: MdsTieHandling::Primary,
        max_iter: 100,
        tol: 1e-6,
        ..MdsConfig::default()
    };
    let ref_fit = Mds::fit_weighted(d_mat.as_ref(), Some(w_mat.as_ref()), &cfg_nm)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (2, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "mds_classical_smacof_row_major",
        warmup,
        iters,
        || {
            let fit = Mds::fit_weighted(black_box(d_row), Some(black_box(w_row)), &cfg_nm)
                .map_err(|e| e.to_string())?;
            let diff = (fit.stress_1 - ref_fit.stress_1).abs();
            if !diff.is_finite() || diff > 1e-11 {
                return Err(format!(
                    "mds_classical_smacof_row_major parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 21] = [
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
        bench_coda_suite_col_major,
        bench_coda_suite_row_major,
        bench_lca_lpa_col_major,
        bench_lca_lpa_row_major,
        bench_correspondence_ca_mca_col_major,
        bench_correspondence_ca_mca_row_major,
        bench_mds_classical_smacof_col_major,
        bench_mds_classical_smacof_row_major,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
