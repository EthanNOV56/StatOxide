use std::hint::black_box;

use so_core::{ConfigBuilder, MissingPolicy, OwnedColumn, SoRng, Table};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_reg::GlmFamily;
use so_survey::{
    CalibrationFun, FpcSpec, QuantileCiMethod, QuantileRule, RakeMargin, ReplicateDesign,
    ReplicateMethod, SaeMethod, SurveyCoxConfig, SurveyDesign, SurveyGlmConfig, calibrate_greg,
    calibrate_greg_replicates, post_stratify, post_stratify_replicates, rake, rake_replicates,
    sae_fay_herriot, svy_coxph, svy_glm, svy_glm_formula, svy_km, svy_mean, svy_quantile,
    svy_ratio, svy_total,
};

use crate::harness::{BenchCaseResult, RunConfig, run_case};

const CRATE_NAME: &str = "so-survey";
const BENCH_NAME: &str = "survey_hot";

fn mat_to_col_major(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

fn make_strat_psu_design(
    n: usize,
    n_strata: usize,
    psus_per_stratum: usize,
    seed: u64,
) -> Result<SurveyDesign, String> {
    let mut rng = SoRng::seed(seed);
    let mut strata = Vec::with_capacity(n);
    let mut psu = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let mut fpc_pop = Vec::with_capacity(n);
    let total_psus = n_strata * psus_per_stratum;
    for i in 0..n {
        let g = i % total_psus;
        let h = g / psus_per_stratum;
        strata.push(h);
        psu.push(g);
        weights.push(5.0 + 10.0 * rng.next_f64());
        fpc_pop.push((psus_per_stratum * 5) as f64);
    }
    SurveyDesign::builder(n)
        .with_strata(strata)
        .with_psu(psu)
        .with_weights(weights)
        .with_stage1_fpc(FpcSpec::PopulationSize(fpc_pop))
        .build()
        .map_err(|e| e.to_string())
}

fn bench_svy_mean_strat_psu_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 10_000 } else { 100_000 };
    let k = 8usize;
    let design = make_strat_psu_design(n, 50, 10, 701)?;
    let mut rng = SoRng::seed(702);
    let y_mat = Mat::from_fn(n, k, |_, j| (j as f64) + rng.standard_normal());
    let y_col_buf = mat_to_col_major(y_mat.as_ref());
    let y_col = mat_ref_col_major(&y_col_buf, n, k).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "svy_mean_strat_psu_n100k_col_major",
        warmup,
        iters,
        || {
            let res = svy_mean(black_box(&design), black_box(y_col), None, false, 0.05)
                .map_err(|e| e.to_string())?;
            if res.estimates.len() != k
                || !res.estimates.iter().all(|v| v.is_finite())
                || !res.std_errors.iter().all(|&s| s.is_finite() && s > 0.0)
            {
                return Err("svy_mean_strat_psu_n100k_col_major invalid output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_svy_mean_strat_psu_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 10_000 } else { 100_000 };
    let k = 8usize;
    let design = make_strat_psu_design(n, 50, 10, 701)?;
    let mut rng = SoRng::seed(702);
    let y_mat = Mat::from_fn(n, k, |_, j| (j as f64) + rng.standard_normal());
    let y_row_buf = mat_to_row_major(y_mat.as_ref());
    let y_row = mat_ref_row_major(&y_row_buf, n, k).map_err(|e| e.to_string())?;
    let ref_res =
        svy_mean(&design, y_mat.as_ref(), None, false, 0.05).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "svy_mean_strat_psu_n100k_row_major",
        warmup,
        iters,
        || {
            let res = svy_mean(black_box(&design), black_box(y_row), None, false, 0.05)
                .map_err(|e| e.to_string())?;
            let est_diff = res
                .estimates
                .iter()
                .zip(ref_res.estimates.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let se_diff = res
                .std_errors
                .iter()
                .zip(ref_res.std_errors.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let diff = est_diff.max(se_diff);
            if !diff.is_finite() || diff > 1e-12 {
                return Err(format!(
                    "svy_mean_strat_psu_n100k_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_svy_glm_taylor_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 5_000 } else { 50_000 };
    let p = 6usize;
    let design = make_strat_psu_design(n, 40, 8, 703)?;
    let mut rng = SoRng::seed(704);
    let x_mat = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta = -0.2 + 0.5 * x_mat[(i, 1)] - 0.3 * x_mat[(i, 2)];
            let prob = 1.0 / (1.0 + (-eta).exp());
            if rng.next_f64() < prob { 1.0 } else { 0.0 }
        })
        .collect();
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let glm_cfg = SurveyGlmConfig::new(GlmFamily::Binomial);
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "svy_glm_taylor_n50k_col_major",
        warmup,
        iters,
        || {
            let fit = svy_glm(
                black_box(&design),
                black_box(x_col),
                black_box(&y),
                &glm_cfg,
            )
            .map_err(|e| e.to_string())?;
            if !fit.converged || !fit.std_errors.iter().all(|&s| s.is_finite() && s > 0.0) {
                return Err("svy_glm_taylor_n50k_col_major failed convergence".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_svy_glm_taylor_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 5_000 } else { 50_000 };
    let p = 6usize;
    let design = make_strat_psu_design(n, 40, 8, 703)?;
    let mut rng = SoRng::seed(704);
    let x_mat = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta = -0.2 + 0.5 * x_mat[(i, 1)] - 0.3 * x_mat[(i, 2)];
            let prob = 1.0 / (1.0 + (-eta).exp());
            if rng.next_f64() < prob { 1.0 } else { 0.0 }
        })
        .collect();
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let glm_cfg = SurveyGlmConfig::new(GlmFamily::Binomial);
    let ref_fit = svy_glm(&design, x_mat.as_ref(), &y, &glm_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "svy_glm_taylor_n50k_row_major",
        warmup,
        iters,
        || {
            let fit = svy_glm(
                black_box(&design),
                black_box(x_row),
                black_box(&y),
                &glm_cfg,
            )
            .map_err(|e| e.to_string())?;
            let diff = fit
                .coefficients
                .iter()
                .zip(ref_fit.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .chain(
                    fit.std_errors
                        .iter()
                        .zip(ref_fit.std_errors.iter())
                        .map(|(&a, &b)| (a - b).abs()),
                )
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-11 {
                return Err(format!(
                    "svy_glm_taylor_n50k_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_svy_calibrate_rake_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 5_000 } else { 50_000 };
    let design = make_strat_psu_design(n, 25, 8, 705)?;
    let w = design.weights();
    let total_w: f64 = w.iter().sum();

    let m1_strata: Vec<usize> = (0..n).map(|i| i % 4).collect();
    let m2_strata: Vec<usize> = (0..n).map(|i| (i / 3) % 5).collect();
    let margins = vec![
        RakeMargin::new(
            m1_strata,
            vec![
                0.20 * total_w,
                0.30 * total_w,
                0.25 * total_w,
                0.25 * total_w,
            ],
        ),
        RakeMargin::new(
            m2_strata,
            vec![
                0.15 * total_w,
                0.20 * total_w,
                0.25 * total_w,
                0.20 * total_w,
                0.20 * total_w,
            ],
        ),
    ];

    let x_aux_mat = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => ((i % 7) as f64) * 0.25,
        _ => {
            if i % 2 == 0 {
                1.0
            } else {
                0.0
            }
        }
    });
    let x_col_buf = mat_to_col_major(x_aux_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, 3).map_err(|e| e.to_string())?;
    let mut pop_totals = vec![0.0_f64; 3];
    for i in 0..n {
        for j in 0..3 {
            pop_totals[j] += w[i] * x_aux_mat[(i, j)];
        }
    }
    pop_totals[1] *= 1.02;
    pop_totals[2] *= 0.98;

    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "svy_calibrate_rake_n50k_col_major",
        warmup,
        iters,
        || {
            let raked = rake(black_box(&design), black_box(&margins), 50, 1e-8)
                .map_err(|e| e.to_string())?;
            let cal = calibrate_greg(
                black_box(&design),
                black_box(x_col),
                black_box(&pop_totals),
                CalibrationFun::Raking,
                50,
                1e-10,
            )
            .map_err(|e| e.to_string())?;
            let w_sum: f64 = raked.weights().iter().sum();
            let err = (w_sum - total_w).abs() / total_w;
            if !cal.is_calibrated() || !err.is_finite() || err > 1e-9 {
                return Err(format!(
                    "svy_calibrate_rake_n50k_col_major calibration error={err:.3e}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_svy_calibrate_rake_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 5_000 } else { 50_000 };
    let design = make_strat_psu_design(n, 25, 8, 705)?;
    let w = design.weights();

    let x_aux_mat = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => ((i % 7) as f64) * 0.25,
        _ => {
            if i % 2 == 0 {
                1.0
            } else {
                0.0
            }
        }
    });
    let x_row_buf = mat_to_row_major(x_aux_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, 3).map_err(|e| e.to_string())?;
    let mut pop_totals = vec![0.0_f64; 3];
    for i in 0..n {
        for j in 0..3 {
            pop_totals[j] += w[i] * x_aux_mat[(i, j)];
        }
    }
    pop_totals[1] *= 1.02;
    pop_totals[2] *= 0.98;

    let ref_cal = calibrate_greg(
        &design,
        x_aux_mat.as_ref(),
        &pop_totals,
        CalibrationFun::Raking,
        50,
        1e-10,
    )
    .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "svy_calibrate_rake_n50k_row_major",
        warmup,
        iters,
        || {
            let cal = calibrate_greg(
                black_box(&design),
                black_box(x_row),
                black_box(&pop_totals),
                CalibrationFun::Raking,
                50,
                1e-10,
            )
            .map_err(|e| e.to_string())?;
            let diff = cal
                .weights()
                .iter()
                .zip(ref_cal.weights().iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-11 {
                return Err(format!(
                    "svy_calibrate_rake_n50k_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_svy_replicates_brr_glm_col_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 2_000 } else { 20_000 };
    let p = 4usize;
    let design = make_strat_psu_design(n, 15, 2, 707)?;
    let rep =
        ReplicateDesign::from_design(&design, ReplicateMethod::Brr).map_err(|e| e.to_string())?;
    let mut rng = SoRng::seed(708);
    let x_mat = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y: Vec<f64> = (0..n)
        .map(|i| 1.5 + 0.8 * x_mat[(i, 1)] - 0.5 * x_mat[(i, 2)] + 0.5 * rng.standard_normal())
        .collect();
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let glm_cfg = SurveyGlmConfig::new(GlmFamily::Gaussian);
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "svy_replicates_brr_glm_n20k_col_major",
        warmup,
        iters,
        || {
            let res = rep
                .svy_glm(black_box(x_col), black_box(&y), &glm_cfg)
                .map_err(|e| e.to_string())?;
            if res.estimates.len() != p || !res.std_errors.iter().all(|&s| s.is_finite() && s > 0.0)
            {
                return Err("svy_replicates_brr_glm_n20k_col_major invalid output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_svy_replicates_brr_glm_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 2_000 } else { 20_000 };
    let p = 4usize;
    let design = make_strat_psu_design(n, 15, 2, 707)?;
    let rep =
        ReplicateDesign::from_design(&design, ReplicateMethod::Brr).map_err(|e| e.to_string())?;
    let mut rng = SoRng::seed(708);
    let x_mat = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let y: Vec<f64> = (0..n)
        .map(|i| 1.5 + 0.8 * x_mat[(i, 1)] - 0.5 * x_mat[(i, 2)] + 0.5 * rng.standard_normal())
        .collect();
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let glm_cfg = SurveyGlmConfig::new(GlmFamily::Gaussian);
    let ref_res = rep
        .svy_glm(x_mat.as_ref(), &y, &glm_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "svy_replicates_brr_glm_n20k_row_major",
        warmup,
        iters,
        || {
            let res = rep
                .svy_glm(black_box(x_row), black_box(&y), &glm_cfg)
                .map_err(|e| e.to_string())?;
            let diff = res
                .estimates
                .iter()
                .zip(ref_res.estimates.iter())
                .map(|(&a, &b)| (a - b).abs())
                .chain(
                    res.std_errors
                        .iter()
                        .zip(ref_res.std_errors.iter())
                        .map(|(&a, &b)| (a - b).abs()),
                )
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-12 {
                return Err(format!(
                    "svy_replicates_brr_glm_n20k_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_svy_total_ratio_quantile(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 2_000 } else { 10_000 };
    let design = make_strat_psu_design(n, 20, 5, 709)?;
    let mut rng = SoRng::seed(710);
    let y_vec: Vec<f64> = (0..n).map(|_| 10.0 + 3.0 * rng.standard_normal()).collect();
    let x_vec: Vec<f64> = (0..n).map(|_| 5.0 + rng.next_f64()).collect();
    let y_mat = Mat::from_fn(n, 1, |i, _| y_vec[i]);
    let x_mat = Mat::from_fn(n, 1, |i, _| x_vec[i]);
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "svy_total_ratio_quantile",
        warmup,
        iters,
        || {
            let tot = svy_total(
                black_box(&design),
                black_box(y_mat.as_ref()),
                None,
                false,
                0.05,
            )
            .map_err(|e| e.to_string())?;
            let rat = svy_ratio(
                black_box(&design),
                black_box(y_mat.as_ref()),
                black_box(x_mat.as_ref()),
                None,
                0.05,
            )
            .map_err(|e| e.to_string())?;
            let q = svy_quantile(
                black_box(&design),
                black_box(&y_vec),
                &[0.25, 0.5, 0.75],
                QuantileRule::Math,
                QuantileCiMethod::Woodruff,
                0.05,
            )
            .map_err(|e| e.to_string())?;
            if !tot.estimates[0].is_finite()
                || !rat.estimates[0].is_finite()
                || !q.quantiles[1].is_finite()
            {
                return Err("svy_total_ratio_quantile non-finite output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_svy_glm_formula_and_calibration_replicates(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 600 } else { 2_000 };
    let design = make_strat_psu_design(n, 8, 2, 711)?;
    let mut rng = SoRng::seed(712);
    let x1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let y: Vec<f64> = x1
        .iter()
        .map(|&v| 1.0 + 0.5 * v + 0.4 * rng.standard_normal())
        .collect();
    let tbl = Table::from_columns([("y", OwnedColumn::F64(y)), ("x1", OwnedColumn::F64(x1))])
        .map_err(|e| e.to_string())?;
    let view = tbl.as_view();
    let glm_cfg = SurveyGlmConfig::new(GlmFamily::Gaussian);

    let rep =
        ReplicateDesign::from_design(&design, ReplicateMethod::Brr).map_err(|e| e.to_string())?;
    let total_w: f64 = design.weights().iter().sum();
    // Spread post-strata across rows within every PSU (total_psus = 16) so every BRR replicate
    // retains strictly positive weight in every margin cell.
    let ps_strata: Vec<usize> = (0..n).map(|i| (i / 16) % 2).collect();
    let ps_targets = [0.48 * total_w, 0.52 * total_w];
    let margins = vec![
        RakeMargin::new(ps_strata.clone(), ps_targets.to_vec()),
        RakeMargin::new(
            (0..n).map(|i| (i / 32) % 2).collect(),
            vec![0.50 * total_w, 0.50 * total_w],
        ),
    ];
    let x_aux = Mat::from_fn(
        n,
        2,
        |i, j| if j == 0 { 1.0 } else { ((i / 16) % 3) as f64 },
    );
    let mut aux_totals = [0.0_f64; 2];
    for i in 0..n {
        aux_totals[0] += design.weights()[i];
        aux_totals[1] += design.weights()[i] * x_aux[(i, 1)];
    }
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "svy_glm_formula_cal_replicates",
        warmup,
        iters,
        || {
            let gfit = svy_glm_formula(
                black_box(&design),
                "y ~ x1",
                black_box(&view),
                &glm_cfg,
                MissingPolicy::Raise,
            )
            .map_err(|e| e.to_string())?;
            let ps_des = post_stratify(black_box(&design), &ps_strata, &ps_targets)
                .map_err(|e| e.to_string())?;
            let rep_ps = post_stratify_replicates(black_box(&rep), &ps_strata, &ps_targets)
                .map_err(|e| e.to_string())?;
            let rep_rk =
                rake_replicates(black_box(&rep), &margins, 50, 1e-8).map_err(|e| e.to_string())?;
            let rep_cal = calibrate_greg_replicates(
                black_box(&rep),
                black_box(x_aux.as_ref()),
                &aux_totals,
                CalibrationFun::Linear,
                50,
                1e-10,
            )
            .map_err(|e| e.to_string())?;
            if !gfit.converged
                || !ps_des.is_calibrated()
                || rep_ps.n_replicates() == 0
                || rep_rk.n_replicates() == 0
                || rep_cal.n_replicates() == 0
            {
                return Err("svy_glm_formula_cal_replicates invalid output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_svy_survival_and_sae(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 400 } else { 1_500 };
    let design = make_strat_psu_design(n, 10, 4, 713)?;
    let mut rng = SoRng::seed(714);
    let x = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    for i in 0..n {
        let rate = (0.4 * x[(i, 0)] - 0.3 * x[(i, 1)]).exp();
        let t = (rng.standard_exponential() / rate).max(1e-3);
        let c = (rng.standard_exponential() / 0.3).max(1e-3);
        if t <= c {
            times.push((t * 20.0).round() / 20.0);
            events.push(true);
        } else {
            times.push((c * 20.0).round() / 20.0);
            events.push(false);
        }
    }
    let cox_cfg = SurveyCoxConfig::default();

    let m = 50usize;
    let x_sae = Mat::from_fn(m, 2, |i, j| if j == 0 { 1.0 } else { (i as f64) * 0.1 });
    let d_var = vec![0.6_f64; m];
    let y_sae: Vec<f64> = (0..m)
        .map(|i| 1.5 + 0.4 * x_sae[(i, 1)] + 1.1 * rng.standard_normal())
        .collect();
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "svy_km_coxph_and_sae_fh",
        warmup,
        iters,
        || {
            let km = svy_km(
                black_box(&design),
                black_box(&times),
                black_box(&events),
                true,
                0.05,
            )
            .map_err(|e| e.to_string())?;
            let cox = svy_coxph(
                black_box(&design),
                black_box(x.as_ref()),
                black_box(&times),
                black_box(&events),
                &cox_cfg,
            )
            .map_err(|e| e.to_string())?;
            let fh = sae_fay_herriot(
                black_box(&y_sae),
                black_box(x_sae.as_ref()),
                black_box(&d_var),
                SaeMethod::Reml,
                100,
                1e-12,
                0.05,
                None,
            )
            .map_err(|e| e.to_string())?;
            if km.times.is_empty() || !cox.converged || !fh.converged {
                return Err("svy_km_coxph_and_sae_fh invalid output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 11] = [
        bench_svy_mean_strat_psu_col_major,
        bench_svy_mean_strat_psu_row_major,
        bench_svy_glm_taylor_col_major,
        bench_svy_glm_taylor_row_major,
        bench_svy_calibrate_rake_col_major,
        bench_svy_calibrate_rake_row_major,
        bench_svy_replicates_brr_glm_col_major,
        bench_svy_replicates_brr_glm_row_major,
        bench_svy_total_ratio_quantile,
        bench_svy_glm_formula_and_calibration_replicates,
        bench_svy_survival_and_sae,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
