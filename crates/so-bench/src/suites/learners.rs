use std::hint::black_box;

use so_core::SoRng;
use so_learners::{
    ForestConfig, GbdtConfig, GbdtLoss, GrfCausalForest, GrfConfig, HistGbdtRegressor,
    HistGbdtSurvival, IsotonicConfig, IsotonicRegression, RandomForestRegressor, RidgeLearner,
    SurvivalAftDist, SurvivalGbdtConfig, SurvivalGbdtLoss, SurvivalTieMethod, TreeShapAlgorithm,
    TreeShapExplainer,
};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_special::expit;

use crate::harness::{BenchCaseResult, RunConfig, run_case};

const CRATE_NAME: &str = "so-learners";
const BENCH_NAME: &str = "learners_hot";

fn rmse(preds: &[f64], truth: &[f64]) -> f64 {
    let mse = preds
        .iter()
        .zip(truth.iter())
        .map(|(&p, &t)| {
            let d = p - t;
            d * d
        })
        .sum::<f64>()
        / (truth.len().max(1) as f64);
    mse.sqrt()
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

fn make_ridge_data(n: usize, p: usize, seed: u64) -> (Mat<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.4 * if j.is_multiple_of(2) { 1.0 } else { -1.0 })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            1.25 + mu + 0.5 * rng.standard_normal()
        })
        .collect();
    (x, y)
}

fn bench_hist_gbdt_reg_n10k_p20(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_est) = if cfg.quick {
        (2_000, 15, 25)
    } else {
        (10_000, 20, 50)
    };
    let n_test = 400usize;
    let mut rng = SoRng::seed(101);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let y: Vec<f64> = (0..n)
        .map(|i| {
            2.0 * x[(i, 0)] - 1.5 * x[(i, 1)]
                + 0.8 * x[(i, 2)] * x[(i, 3)]
                + 0.6 * x[(i, 4)].sin()
                + 0.4 * rng.standard_normal()
        })
        .collect();
    let x_test = Mat::from_fn(n_test, p, |_, _| rng.standard_normal());
    let y_test_signal: Vec<f64> = (0..n_test)
        .map(|i| {
            2.0 * x_test[(i, 0)] - 1.5 * x_test[(i, 1)]
                + 0.8 * x_test[(i, 2)] * x_test[(i, 3)]
                + 0.6 * x_test[(i, 4)].sin()
        })
        .collect();

    let gbdt_cfg = GbdtConfig {
        n_estimators: n_est,
        learning_rate: 0.1,
        max_depth: 5,
        max_leaves: 31,
        seed: 42,
        ..GbdtConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "hist_gbdt_reg_n10k_p20",
        warmup,
        iters,
        || {
            let model =
                HistGbdtRegressor::fit(black_box(x.as_ref()), black_box(&y), None, &gbdt_cfg)
                    .map_err(|e| e.to_string())?;
            let preds = model
                .predict(black_box(x_test.as_ref()))
                .map_err(|e| e.to_string())?;
            let err = rmse(&preds, &y_test_signal);
            if !err.is_finite() || err > 1.5 {
                return Err(format!("hist_gbdt_reg_n10k_p20 failed: rmse={err:.3e}"));
            }
            Ok(Some(err))
        },
    )
}

fn bench_random_forest_honest_n2k_p15(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_trees) = if cfg.quick {
        (600, 12, 24)
    } else {
        (2_000, 15, 64)
    };
    let n_test = 300usize;
    let mut rng = SoRng::seed(202);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let y: Vec<f64> = (0..n)
        .map(|i| 2.0 * x[(i, 0)] - 1.5 * x[(i, 1)] + 0.5 * rng.standard_normal())
        .collect();
    let x_test = Mat::from_fn(n_test, p, |_, _| rng.standard_normal());
    let y_test_signal: Vec<f64> = (0..n_test)
        .map(|i| 2.0 * x_test[(i, 0)] - 1.5 * x_test[(i, 1)])
        .collect();

    let forest_cfg = ForestConfig {
        seed: 42,
        ..ForestConfig::honest(n_trees)
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "random_forest_honest_n2k_p15",
        warmup,
        iters,
        || {
            let rf =
                RandomForestRegressor::fit(black_box(x.as_ref()), black_box(&y), None, &forest_cfg)
                    .map_err(|e| e.to_string())?;
            let preds = rf
                .predict(black_box(x_test.as_ref()))
                .map_err(|e| e.to_string())?;
            let err = rmse(&preds, &y_test_signal);
            if !err.is_finite() || err > 2.0 {
                return Err(format!(
                    "random_forest_honest_n2k_p15 failed: rmse={err:.3e}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_grf_causal_forest_n2k_p10(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_trees) = if cfg.quick {
        (500, 8, 24)
    } else {
        (2_000, 10, 64)
    };
    let n_test = 128usize;
    let mut rng = SoRng::seed(303);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut w = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let x0 = x[(i, 0)];
        let x1 = x[(i, 1)];
        let prop = expit(0.5 * x0 - 0.3 * x1);
        let wi = if rng.next_f64() < prop { 1.0 } else { 0.0 };
        let tau = 1.5 + 0.6 * x0;
        let yi = x0 - 0.5 * x1 + tau * wi + 0.5 * rng.standard_normal();
        w.push(wi);
        y.push(yi);
    }
    let x_test = Mat::from_fn(n_test, p, |_, _| rng.standard_normal());
    let nuisance = RidgeLearner {
        lambda: Some(0.5),
        ..RidgeLearner::default()
    };
    let grf_cfg = GrfConfig {
        n_trees,
        num_groups: 12,
        max_depth: 10,
        min_node_size: 5,
        seed: 42,
        ..GrfConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "grf_causal_forest_n2k_p10",
        warmup,
        iters,
        || {
            let forest = GrfCausalForest::fit_with_nuisance(
                black_box(x.as_ref()),
                black_box(&y),
                black_box(&w),
                &nuisance,
                &nuisance,
                5,
                &grf_cfg,
            )
            .map_err(|e| e.to_string())?;
            let pred = forest
                .predict_with_se(black_box(x_test.as_ref()), 0.05)
                .map_err(|e| e.to_string())?;
            let mean_tau = pred.estimates.iter().sum::<f64>() / (pred.estimates.len() as f64);
            let ate_err = (mean_tau - 1.5).abs();
            let all_valid = pred.estimates.iter().all(|v| v.is_finite())
                && pred.std_errors.iter().all(|&s| s.is_finite() && s >= 0.0);
            if !all_valid || !ate_err.is_finite() || ate_err > 0.65 {
                return Err(format!(
                    "grf_causal_forest_n2k_p10 failed: mean_tau={mean_tau:.3}, ate_err={ate_err:.3e}"
                ));
            }
            Ok(Some(ate_err))
        },
    )
}

fn bench_ridge_learner_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 32) } else { (10_000, 64) };
    let (x_mat, y) = make_ridge_data(n, p, 404);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let learner = RidgeLearner {
        lambda: Some(2.0),
        ..RidgeLearner::default()
    };
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "ridge_learner_col_major",
        warmup,
        iters,
        || {
            let fitted = learner
                .fit_model(black_box(x_col), black_box(&y), None)
                .map_err(|e| e.to_string())?;
            let preds = fitted
                .predict(black_box(x_col))
                .map_err(|e| e.to_string())?;
            let err = rmse(&preds, &y);
            if !fitted.fit.intercept.is_finite() || !err.is_finite() || err > 1.0 {
                return Err(format!("ridge_learner_col_major failed: rmse={err:.3e}"));
            }
            Ok(Some(err))
        },
    )
}

fn bench_ridge_learner_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 32) } else { (10_000, 64) };
    let (x_col, y) = make_ridge_data(n, p, 404);
    let x_row_buf = mat_to_row_major(x_col.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let learner = RidgeLearner {
        lambda: Some(2.0),
        ..RidgeLearner::default()
    };
    let ref_fit = learner
        .fit_model(x_col.as_ref(), &y, None)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "ridge_learner_row_major",
        warmup,
        iters,
        || {
            let fitted = learner
                .fit_model(black_box(x_row), black_box(&y), None)
                .map_err(|e| e.to_string())?;
            let layout_diff = fitted
                .fit
                .coefficients
                .iter()
                .zip(ref_fit.fit.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(
                    (fitted.fit.intercept - ref_fit.fit.intercept).abs(),
                    f64::max,
                );
            if !layout_diff.is_finite() || layout_diff > 1e-10 {
                return Err(format!(
                    "ridge_learner_row_major layout parity failed: diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

fn bench_hist_gbdt_poisson_cat_n10k_p16(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_est) = if cfg.quick {
        (2_000, 12, 20)
    } else {
        (10_000, 16, 40)
    };
    let mut rng = SoRng::seed(505);
    let x = Mat::from_fn(n, p, |i, j| {
        if j == 0 {
            ((i * 7 + 3) % 16) as f64
        } else if j == 1 && i % 20 == 0 {
            f64::NAN
        } else {
            rng.standard_normal()
        }
    });
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let cat = x[(i, 0)] as usize;
            let cat_eff = if cat.is_multiple_of(2) { 0.35 } else { -0.35 };
            let x2 = x[(i, 2)];
            let lam = (0.4 + cat_eff + 0.3 * x2).exp();
            lam.round().max(0.0)
        })
        .collect();
    let gbdt_cfg = GbdtConfig::default()
        .with_loss(GbdtLoss::Poisson)
        .with_n_estimators(n_est)
        .with_learning_rate(0.1)
        .with_max_depth(5)
        .with_max_leaves(31)
        .with_categorical_features(Some(vec![0]))
        .with_allow_nan_features(true)
        .with_seed(42);
    let (warmup, iters) = if cfg.quick { (1, 4) } else { (2, 6) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "hist_gbdt_poisson_cat_n10k_p16",
        warmup,
        iters,
        || {
            let model =
                HistGbdtRegressor::fit(black_box(x.as_ref()), black_box(&y), None, &gbdt_cfg)
                    .map_err(|e| e.to_string())?;
            let preds = model
                .predict(black_box(x.as_ref()))
                .map_err(|e| e.to_string())?;
            let err = rmse(&preds, &y);
            if !err.is_finite() || preds.iter().any(|&v| v <= 0.0) {
                return Err(format!("hist_gbdt_poisson_cat failed: rmse={err:.3e}"));
            }
            Ok(Some(err))
        },
    )
}

fn bench_tree_shap_linear_n1k_p16(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_train, n_eval, p, n_est) = if cfg.quick {
        (800, 250, 12, 24)
    } else {
        (3_000, 1_000, 16, 48)
    };
    let mut rng = SoRng::seed(606);
    let x_tr = Mat::from_fn(n_train, p, |_, _| rng.standard_normal());
    let y_tr: Vec<f64> = (0..n_train)
        .map(|i| {
            1.8 * x_tr[(i, 0)] - 1.2 * x_tr[(i, 1)]
                + 0.7 * x_tr[(i, 2)] * x_tr[(i, 3)]
                + 0.3 * rng.standard_normal()
        })
        .collect();
    let x_ev = Mat::from_fn(n_eval, p, |_, _| rng.standard_normal());
    let gbdt_cfg = GbdtConfig::default()
        .with_n_estimators(n_est)
        .with_max_depth(5)
        .with_max_leaves(31)
        .with_seed(42);
    let model =
        HistGbdtRegressor::fit(x_tr.as_ref(), &y_tr, None, &gbdt_cfg).map_err(|e| e.to_string())?;
    let raw_preds = model
        .predict_raw(x_ev.as_ref())
        .map_err(|e| e.to_string())?;
    let explainer = TreeShapExplainer::from_gbdt_regressor(&model, TreeShapAlgorithm::Linear)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "tree_shap_linear_n1k_p16",
        warmup,
        iters,
        || {
            let sv = explainer
                .shap_values(black_box(x_ev.as_ref()))
                .map_err(|e| e.to_string())?;
            let mut max_eff = 0.0_f64;
            for (r, &pred) in raw_preds.iter().enumerate() {
                let row = sv.row_slice(r, 0).map_err(|e| e.to_string())?;
                let sum = sv.base_values[0] + row.iter().sum::<f64>();
                max_eff = max_eff.max((sum - pred).abs());
            }
            if !max_eff.is_finite() || max_eff > 1e-10 {
                return Err(format!("tree_shap_linear efficiency failed: {max_eff:.3e}"));
            }
            Ok(Some(max_eff))
        },
    )
}

fn bench_hist_gbdt_survival_cox_n4k_p12(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_est) = if cfg.quick {
        (800, 10, 20)
    } else {
        (4_000, 12, 40)
    };
    let mut rng = SoRng::seed(707);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut times = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    for i in 0..n {
        let eta = 0.9 * x[(i, 0)] - 0.7 * x[(i, 1)] + 0.4 * x[(i, 2)] * x[(i, 3)];
        let u = rng.next_f64().clamp(1e-9, 1.0 - 1e-9);
        let t_ev = (-u.ln() / eta.exp()).max(1e-6);
        let c_t = (-rng.next_f64().clamp(1e-9, 1.0 - 1e-9).ln() * 2.0).max(1e-6);
        times.push(t_ev.min(c_t));
        events.push(t_ev <= c_t);
    }
    let surv_cfg = SurvivalGbdtConfig::default()
        .with_loss(SurvivalGbdtLoss::Cox {
            tie_method: SurvivalTieMethod::Efron,
        })
        .with_n_estimators(n_est)
        .with_learning_rate(0.1)
        .with_max_depth(4)
        .with_max_leaves(15)
        .with_seed(42);
    let (warmup, iters) = if cfg.quick { (1, 4) } else { (2, 6) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "hist_gbdt_survival_cox_n4k_p12",
        warmup,
        iters,
        || {
            let model = HistGbdtSurvival::fit_cox(
                black_box(x.as_ref()),
                black_box(&times),
                black_box(&events),
                None,
                &surv_cfg,
            )
            .map_err(|e| e.to_string())?;
            let c = model
                .c_index(black_box(x.as_ref()), &times, &events, None)
                .map_err(|e| e.to_string())?;
            if !c.is_finite() || c < 0.70 {
                return Err(format!("hist_gbdt_survival_cox low c_index: {c:.4}"));
            }
            Ok(Some(1.0 - c))
        },
    )
}

fn bench_hist_gbdt_survival_aft_n4k_p12(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_est) = if cfg.quick {
        (800, 10, 20)
    } else {
        (4_000, 12, 40)
    };
    let mut rng = SoRng::seed(808);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut lower = Vec::with_capacity(n);
    let mut upper = Vec::with_capacity(n);
    for i in 0..n {
        let mu = 1.5 + 0.8 * x[(i, 0)] - 0.6 * x[(i, 1)];
        let t = (mu + 0.5 * rng.standard_normal()).exp();
        if i % 5 == 0 {
            lower.push(t * 0.7);
            upper.push(f64::INFINITY);
        } else if i % 7 == 0 {
            lower.push(t * 0.8);
            upper.push(t * 1.25);
        } else {
            lower.push(t);
            upper.push(t);
        }
    }
    let surv_cfg = SurvivalGbdtConfig::default()
        .with_loss(SurvivalGbdtLoss::Aft {
            dist: SurvivalAftDist::Normal,
            scale: 0.6,
        })
        .with_n_estimators(n_est)
        .with_learning_rate(0.1)
        .with_max_depth(4)
        .with_max_leaves(15)
        .with_seed(42);
    let (warmup, iters) = if cfg.quick { (1, 4) } else { (2, 6) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "hist_gbdt_survival_aft_n4k_p12",
        warmup,
        iters,
        || {
            let model = HistGbdtSurvival::fit_aft(
                black_box(x.as_ref()),
                black_box(&lower),
                black_box(&upper),
                None,
                &surv_cfg,
            )
            .map_err(|e| e.to_string())?;
            let preds = model
                .predict(black_box(x.as_ref()))
                .map_err(|e| e.to_string())?;
            let ok = preds.iter().all(|&v| v.is_finite() && v > 0.0);
            if !ok {
                return Err("hist_gbdt_survival_aft produced non-positive predictions".to_owned());
            }
            Ok(Some(preds[0]))
        },
    )
}

fn bench_isotonic_pava_n100k_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 20_000 } else { 100_000 };
    let mut rng = SoRng::seed(909);
    let x_vec: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let y_vec: Vec<f64> = x_vec
        .iter()
        .map(|&xi| 1.5 * xi + 0.4 * xi.sin() + 0.8 * rng.standard_normal())
        .collect();
    let x_col = mat_ref_col_major(&x_vec, n, 1).map_err(|e| e.to_string())?;
    let iso_cfg = IsotonicConfig::default();
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "isotonic_pava_n100k_col_major",
        warmup,
        iters,
        || {
            let model =
                IsotonicRegression::fit_mat(black_box(x_col), black_box(&y_vec), None, &iso_cfg)
                    .map_err(|e| e.to_string())?;
            let preds = model
                .predict_slice(black_box(&x_vec[..1_024]))
                .map_err(|e| e.to_string())?;
            let err = rmse(&preds, &y_vec[..1_024]);
            if !err.is_finite() || model.x_thresholds.is_empty() {
                return Err(format!(
                    "isotonic_pava_n100k_col_major failed: rmse={err:.3e}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_isotonic_pava_n100k_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 20_000 } else { 100_000 };
    let mut rng = SoRng::seed(909);
    let x_vec: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let y_vec: Vec<f64> = x_vec
        .iter()
        .map(|&xi| 1.5 * xi + 0.4 * xi.sin() + 0.8 * rng.standard_normal())
        .collect();
    let x_col = mat_ref_col_major(&x_vec, n, 1).map_err(|e| e.to_string())?;
    let x_row = mat_ref_row_major(&x_vec, n, 1).map_err(|e| e.to_string())?;
    let iso_cfg = IsotonicConfig::default();
    let ref_model =
        IsotonicRegression::fit_mat(x_col, &y_vec, None, &iso_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "isotonic_pava_n100k_row_major",
        warmup,
        iters,
        || {
            let model =
                IsotonicRegression::fit_mat(black_box(x_row), black_box(&y_vec), None, &iso_cfg)
                    .map_err(|e| e.to_string())?;
            let diff = model
                .y_thresholds
                .iter()
                .zip(ref_model.y_thresholds.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite()
                || diff > 1e-12
                || model.x_thresholds.len() != ref_model.x_thresholds.len()
            {
                return Err(format!(
                    "isotonic_pava_n100k_row_major parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 11] = [
        bench_hist_gbdt_reg_n10k_p20,
        bench_random_forest_honest_n2k_p15,
        bench_grf_causal_forest_n2k_p10,
        bench_ridge_learner_col_major,
        bench_ridge_learner_row_major,
        bench_hist_gbdt_poisson_cat_n10k_p16,
        bench_tree_shap_linear_n1k_p16,
        bench_hist_gbdt_survival_cox_n4k_p12,
        bench_hist_gbdt_survival_aft_n4k_p12,
        bench_isotonic_pava_n100k_col_major,
        bench_isotonic_pava_n100k_row_major,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
