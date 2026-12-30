use std::hint::black_box;

use so_causal::{
    AipwConfig, AipwEstimator, AnomalyAttributionConfig, AnomalyScorer, CausalGraph, CiTest, Cpdag,
    Dagma, DagmaConfig, DiscoveryGraph, DistributionChangeConfig, DistributionChangeMetric,
    DmlApos, DmlAposConfig, DmlConfig, DmlIrm, DmlPlr, EValueScale, IdentificationMethod,
    IdentificationResult, IntrinsicInfluenceConfig, IntrinsicMetric, IrmScore, LinearDml,
    LinearDmlConfig, PcAlgorithm, PcConfig, PlrScore, StructuralCausalModel, attribute_anomalies,
    ci_test, distribution_change_attribution, e_value, intrinsic_causal_influence, orientation_f1,
    placebo_treatment_refuter, skeleton_f1, structural_hamming_distance, varsortability,
};
use so_core::{SoRng, VcovKind};
use so_learners::{GbdtConfig, HistGbdtRegressorFactory, PenalizedLogitLearner, RidgeLearner};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

use crate::harness::{BenchCaseResult, RunConfig, run_case};

const CRATE_NAME: &str = "so-causal";
const BENCH_NAME: &str = "causal_hot";

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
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

fn make_plr_ridge_data(
    n: usize,
    p: usize,
    theta_true: f64,
    seed: u64,
) -> (Mat<f64>, Mat<f64>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let x0 = x[(i, 0)];
        let x1 = x[(i, 1)];
        let x2 = x[(i, 2)];
        let di = 0.6 * x0 - 0.4 * x1 + 0.5 * rng.standard_normal();
        let yi = theta_true * di + 1.2 * x0 - 0.8 * x1 + 0.5 * x2 + 0.6 * rng.standard_normal();
        d.push(di);
        y.push(yi);
    }
    let d_mat = Mat::from_fn(n, 1, |i, _| d[i]);
    (x, d_mat, y)
}

fn bench_dml_plr_ridge_5fold_n5k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_500, 15) } else { (5_000, 20) };
    let theta_true = 2.5_f64;
    let (x_mat, d_mat, y) = make_plr_ridge_data(n, p, theta_true, 101);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let ml_l = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };
    let ml_m = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };
    let dml_cfg = DmlConfig {
        n_folds: 5,
        n_rep: 1,
        seed: 42,
        ..DmlConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "dml_plr_ridge_5fold_n5k",
        warmup,
        iters,
        || {
            let res = DmlPlr::fit(
                black_box(&y),
                black_box(d_mat.as_ref()),
                black_box(x_col),
                &ml_l,
                &ml_m,
                PlrScore::PartiallingOut,
                &dml_cfg,
            )
            .map_err(|e| e.to_string())?;
            let err = (res.coef[0] - theta_true).abs();
            if !err.is_finite()
                || !res.std_error[0].is_finite()
                || res.std_error[0] <= 0.0
                || err > 0.25
            {
                return Err(format!(
                    "dml_plr_ridge_5fold_n5k failed: coef={:.4}, err={err:.3e}",
                    res.coef[0]
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_dml_plr_ridge_5fold_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_500, 15) } else { (5_000, 20) };
    let theta_true = 2.5_f64;
    let (x_mat, d_mat, y) = make_plr_ridge_data(n, p, theta_true, 101);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let ml_l = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };
    let ml_m = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };
    let dml_cfg = DmlConfig {
        n_folds: 5,
        n_rep: 1,
        seed: 42,
        ..DmlConfig::default()
    };
    let ref_res = DmlPlr::fit(
        &y,
        d_mat.as_ref(),
        x_mat.as_ref(),
        &ml_l,
        &ml_m,
        PlrScore::PartiallingOut,
        &dml_cfg,
    )
    .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "dml_plr_ridge_5fold_row_major",
        warmup,
        iters,
        || {
            let res = DmlPlr::fit(
                black_box(&y),
                black_box(d_mat.as_ref()),
                black_box(x_row),
                &ml_l,
                &ml_m,
                PlrScore::PartiallingOut,
                &dml_cfg,
            )
            .map_err(|e| e.to_string())?;
            let layout_diff = (res.coef[0] - ref_res.coef[0])
                .abs()
                .max((res.std_error[0] - ref_res.std_error[0]).abs());
            if !layout_diff.is_finite() || layout_diff > 1e-10 {
                return Err(format!(
                    "dml_plr_ridge_5fold_row_major layout parity failed: diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

fn bench_dml_plr_gbdt_5fold_n2k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_est) = if cfg.quick {
        (600, 10, 20)
    } else {
        (2_000, 12, 35)
    };
    let theta_true = 2.0_f64;
    let mut rng = SoRng::seed(202);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let x0 = x[(i, 0)];
        let x1 = x[(i, 1)];
        let di = 0.6 * x0.sin() - 0.4 * x1 + 0.6 * rng.standard_normal();
        let yi = theta_true * di + 1.0 * x0.cos() + 0.7 * x1 + 0.6 * rng.standard_normal();
        d.push(di);
        y.push(yi);
    }
    let d_mat = Mat::from_fn(n, 1, |i, _| d[i]);
    let gbdt = HistGbdtRegressorFactory::new(GbdtConfig {
        n_estimators: n_est,
        learning_rate: 0.1,
        max_depth: 4,
        max_leaves: 15,
        seed: 42,
        ..GbdtConfig::default()
    });
    let dml_cfg = DmlConfig {
        n_folds: 5,
        n_rep: 1,
        seed: 42,
        ..DmlConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "dml_plr_gbdt_5fold_n2k",
        warmup,
        iters,
        || {
            let res = DmlPlr::fit(
                black_box(&y),
                black_box(d_mat.as_ref()),
                black_box(x.as_ref()),
                &gbdt,
                &gbdt,
                PlrScore::PartiallingOut,
                &dml_cfg,
            )
            .map_err(|e| e.to_string())?;
            let err = (res.coef[0] - theta_true).abs();
            if !err.is_finite()
                || !res.std_error[0].is_finite()
                || res.std_error[0] <= 0.0
                || err > 0.35
            {
                return Err(format!(
                    "dml_plr_gbdt_5fold_n2k failed: coef={:.4}, err={err:.3e}",
                    res.coef[0]
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_dml_irm_5fold_n2k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (800, 10) } else { (2_000, 12) };
    let theta_true = 2.0_f64;
    let mut rng = SoRng::seed(303);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let x0 = x[(i, 0)];
        let x1 = x[(i, 1)];
        let prop = sigmoid(0.6 * x0 - 0.4 * x1);
        let di = if rng.next_f64() < prop { 1.0 } else { 0.0 };
        let yi = 1.0 + 1.2 * x0 - 0.7 * x1 + theta_true * di + 0.6 * rng.standard_normal();
        d.push(di);
        y.push(yi);
    }
    let ml_g = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };
    let ml_m = PenalizedLogitLearner {
        lambda: Some(0.05),
        alpha: 0.0,
        ..PenalizedLogitLearner::default()
    };
    let dml_cfg = DmlConfig {
        n_folds: 5,
        n_rep: 1,
        seed: 42,
        ..DmlConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "dml_irm_5fold_n2k",
        warmup,
        iters,
        || {
            let res = DmlIrm::fit(
                black_box(&y),
                black_box(&d),
                black_box(x.as_ref()),
                &ml_g,
                &ml_m,
                IrmScore::Ate,
                &dml_cfg,
            )
            .map_err(|e| e.to_string())?;
            let err = (res.coef[0] - theta_true).abs();
            if !err.is_finite()
                || !res.std_error[0].is_finite()
                || res.std_error[0] <= 0.0
                || err > 0.35
            {
                return Err(format!(
                    "dml_irm_5fold_n2k failed: coef={:.4}, err={err:.3e}",
                    res.coef[0]
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_linear_dml_5fold_n2k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p_het, p_ctrl) = if cfg.quick {
        (800, 3, 8)
    } else {
        (2_000, 4, 12)
    };
    let mut rng = SoRng::seed(404);
    let x_het = Mat::from_fn(n, p_het, |_, _| rng.standard_normal());
    let w_ctrl = Mat::from_fn(n, p_ctrl, |_, _| rng.standard_normal());
    let mut t = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let x0 = x_het[(i, 0)];
        let x1 = x_het[(i, 1)];
        let w0 = w_ctrl[(i, 0)];
        let w1 = w_ctrl[(i, 1)];
        let ti = 0.5 * w0 - 0.4 * w1 + 0.3 * x0 + 0.6 * rng.standard_normal();
        let tau = 1.5 + 0.8 * x0 - 0.5 * x1;
        let yi = 0.8 * w0 + 0.6 * w1 - 0.4 * x0 + tau * ti + 0.5 * rng.standard_normal();
        t.push(ti);
        y.push(yi);
    }
    let x_test = Mat::from_fn(64, p_het, |_, _| rng.standard_normal());
    let ml_y = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };
    let ml_t = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };
    let ldml_cfg = LinearDmlConfig {
        n_folds: 5,
        fit_intercept: true,
        vcov_kind: VcovKind::HC3,
        seed: 42,
        ..LinearDmlConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "linear_dml_5fold_n2k",
        warmup,
        iters,
        || {
            let fit = LinearDml::fit(
                black_box(&y),
                black_box(&t),
                black_box(x_het.as_ref()),
                Some(w_ctrl.as_ref()),
                &ml_y,
                &ml_t,
                &ldml_cfg,
            )
            .map_err(|e| e.to_string())?;
            let preds = fit
                .effect(black_box(x_test.as_ref()))
                .map_err(|e| e.to_string())?;
            let param_err = (fit.intercept - 1.5)
                .abs()
                .max((fit.coef[0] - 0.8).abs())
                .max((fit.coef[1] + 0.5).abs());
            if !param_err.is_finite() || param_err > 0.35 || preds.iter().any(|v| !v.is_finite()) {
                return Err(format!(
                    "linear_dml_5fold_n2k failed: intercept={:.3}, c0={:.3}, c1={:.3}",
                    fit.intercept, fit.coef[0], fit.coef[1]
                ));
            }
            Ok(Some(param_err))
        },
    )
}

fn bench_causal_graph_id_and_refute(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, n_sims) = if cfg.quick { (200, 6) } else { (400, 12) };
    let mut rng = SoRng::seed(505);
    let x = Mat::from_fn(n, 3, |_, _| rng.standard_normal());
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let x0 = x[(i, 0)];
        let x1 = x[(i, 1)];
        let prop = sigmoid(0.6 * x0 - 0.4 * x1);
        let di = if rng.next_f64() < prop { 1.0 } else { 0.0 };
        let yi = 1.0 + 1.2 * x0 - 0.6 * x1 + 2.0 * di + 0.5 * rng.standard_normal();
        d.push(di);
        y.push(yi);
    }
    let ridge = RidgeLearner {
        lambda: Some(0.05),
        ..RidgeLearner::default()
    };
    let logit = PenalizedLogitLearner {
        lambda: Some(0.05),
        alpha: 0.0,
        ..PenalizedLogitLearner::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "causal_graph_id_and_refute",
        warmup,
        iters,
        || {
            let g_bd = CausalGraph::from_edges(&[("Z", "X"), ("Z", "Y"), ("X", "Y")], &[])
                .map_err(|e| e.to_string())?;
            let g_fd = CausalGraph::from_edges(&[("X", "M"), ("M", "Y")], &[("X", "Y")])
                .map_err(|e| e.to_string())?;
            let g_napkin = CausalGraph::from_edges(
                &[("W", "Z"), ("Z", "X"), ("X", "Y")],
                &[("W", "X"), ("W", "Y")],
            )
            .map_err(|e| e.to_string())?;
            let g_bow =
                CausalGraph::from_edges(&[("X", "Y")], &[("X", "Y")]).map_err(|e| e.to_string())?;

            let id_bd = g_bd
                .identify_causal_effect("X", "Y")
                .map_err(|e| e.to_string())?;
            let id_fd = g_fd
                .identify_causal_effect("X", "Y")
                .map_err(|e| e.to_string())?;
            let id_np = g_napkin
                .identify_causal_effect("X", "Y")
                .map_err(|e| e.to_string())?;
            let id_bow = g_bow
                .identify_causal_effect("X", "Y")
                .map_err(|e| e.to_string())?;

            let id_ok = matches!(
                id_bd,
                IdentificationResult::Identifiable {
                    method: IdentificationMethod::Backdoor,
                    ..
                }
            ) && matches!(
                id_fd,
                IdentificationResult::Identifiable {
                    method: IdentificationMethod::Frontdoor,
                    ..
                }
            ) && matches!(
                id_np,
                IdentificationResult::Identifiable {
                    method: IdentificationMethod::GeneralId,
                    ..
                }
            ) && matches!(id_bow, IdentificationResult::NonIdentifiable { .. });

            let aipw_fn = |y_in: &[f64], t_in: &[f64], x_in: MatRef<'_, f64>| {
                let aipw_cfg = AipwConfig {
                    n_folds: 3,
                    seed: 7,
                    ..AipwConfig::default()
                };
                Ok(AipwEstimator::fit(y_in, t_in, x_in, &ridge, &logit, &aipw_cfg)?.estimate)
            };
            let placebo = placebo_treatment_refuter(
                black_box(&y),
                black_box(&d),
                black_box(x.as_ref()),
                aipw_fn,
                n_sims,
                0.05,
                11,
            )
            .map_err(|e| e.to_string())?;
            let ev = e_value(2.0, Some(1.5), EValueScale::RiskRatio).map_err(|e| e.to_string())?;
            let ev_err = (ev.e_value_point - (2.0 + 2.0_f64.sqrt())).abs();

            if !id_ok
                || !placebo.refuted_estimate.is_finite()
                || !placebo.p_value.is_finite()
                || placebo.refuted_estimate.abs() > 0.65
                || !ev_err.is_finite()
                || ev_err > 1e-12
            {
                return Err(format!(
                    "causal_graph_id_and_refute failed: id_ok={id_ok}, placebo={:.3}, ev_err={ev_err:.3e}",
                    placebo.refuted_estimate
                ));
            }
            Ok(Some(ev_err))
        },
    )
}

fn make_apos_data(n: usize, p: usize, seed: u64) -> (Mat<f64>, Vec<usize>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let effects = [1.0_f64, 2.5, 4.0];
    for i in 0..n {
        let u = rng.next_f64();
        let arm = if u < 0.34 {
            0usize
        } else if u < 0.67 {
            1usize
        } else {
            2usize
        };
        let yi = effects[arm] + 0.8 * x[(i, 0)] - 0.5 * x[(i, 1)] + 0.6 * rng.standard_normal();
        d.push(arm);
        y.push(yi);
    }
    (x, d, y)
}

fn make_dag_sem_data(n: usize, d: usize, seed: u64) -> Mat<f64> {
    let mut rng = SoRng::seed(seed);
    let mut x = Mat::<f64>::zeros(n, d);
    for i in 0..n {
        for j in 0..d {
            let mut val = 0.6 * rng.standard_normal();
            if j > 0 {
                val += 0.65 * x[(i, j - 1)];
            }
            if j >= 2 && j.is_multiple_of(3) {
                val -= 0.45 * x[(i, j - 2)];
            }
            x[(i, j)] = val;
        }
    }
    x
}

fn bench_dml_apos_n20k_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 8) } else { (20_000, 10) };
    let (x_mat, d, y) = make_apos_data(n, p, 601);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let reg = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };
    let clf = PenalizedLogitLearner {
        lambda: Some(0.05),
        alpha: 0.0,
        ..PenalizedLogitLearner::default()
    };
    let apos_cfg = DmlAposConfig {
        n_folds: 3,
        seed: 42,
        ..DmlAposConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "dml_apos_n20k_col_major",
        warmup,
        iters,
        || {
            let res = DmlApos::fit(
                black_box(&y),
                black_box(&d),
                black_box(x_col),
                &[0, 1, 2],
                &reg,
                &clf,
                &apos_cfg,
            )
            .map_err(|e| e.to_string())?;
            let err = (res.result.coef[0] - 1.0)
                .abs()
                .max((res.result.coef[1] - 2.5).abs())
                .max((res.result.coef[2] - 4.0).abs());
            if !err.is_finite() || err > 0.35 {
                return Err(format!("dml_apos_n20k_col_major failed: err={err:.3e}"));
            }
            Ok(Some(err))
        },
    )
}

fn bench_dml_apos_n20k_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (2_000, 8) } else { (20_000, 10) };
    let (x_mat, d, y) = make_apos_data(n, p, 601);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let reg = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };
    let clf = PenalizedLogitLearner {
        lambda: Some(0.05),
        alpha: 0.0,
        ..PenalizedLogitLearner::default()
    };
    let apos_cfg = DmlAposConfig {
        n_folds: 3,
        seed: 42,
        ..DmlAposConfig::default()
    };
    let ref_res = DmlApos::fit(&y, &d, x_mat.as_ref(), &[0, 1, 2], &reg, &clf, &apos_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "dml_apos_n20k_row_major",
        warmup,
        iters,
        || {
            let res = DmlApos::fit(
                black_box(&y),
                black_box(&d),
                black_box(x_row),
                &[0, 1, 2],
                &reg,
                &clf,
                &apos_cfg,
            )
            .map_err(|e| e.to_string())?;
            let diff = res
                .result
                .coef
                .iter()
                .zip(ref_res.result.coef.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!(
                    "dml_apos_n20k_row_major parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_pc_fisher_z_d20_n5k_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, d) = if cfg.quick { (1_500, 12) } else { (5_000, 20) };
    let x_mat = make_dag_sem_data(n, d, 701);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, d).map_err(|e| e.to_string())?;
    let pc_cfg = PcConfig {
        alpha: 0.01,
        max_cond_set: Some(3),
        ..PcConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "pc_fisher_z_d20_n5k_col_major",
        warmup,
        iters,
        || {
            let res =
                PcAlgorithm::fit(black_box(x_col), None, &pc_cfg).map_err(|e| e.to_string())?;
            if !res.varsortability.is_finite() || res.n_ci_tests == 0 {
                return Err("pc_fisher_z_d20_n5k_col_major invalid output".to_owned());
            }
            Ok(Some(res.varsortability))
        },
    )
}

fn bench_pc_fisher_z_d20_n5k_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, d) = if cfg.quick { (1_500, 12) } else { (5_000, 20) };
    let x_mat = make_dag_sem_data(n, d, 701);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, d).map_err(|e| e.to_string())?;
    let pc_cfg = PcConfig {
        alpha: 0.01,
        max_cond_set: Some(3),
        ..PcConfig::default()
    };
    let ref_res = PcAlgorithm::fit(x_mat.as_ref(), None, &pc_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "pc_fisher_z_d20_n5k_row_major",
        warmup,
        iters,
        || {
            let res =
                PcAlgorithm::fit(black_box(x_row), None, &pc_cfg).map_err(|e| e.to_string())?;
            if res.graph != ref_res.graph {
                return Err("pc_fisher_z_d20_n5k_row_major layout parity failed".to_owned());
            }
            Ok(Some((res.varsortability - ref_res.varsortability).abs()))
        },
    )
}

fn bench_dagma_d20_n5k_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, d) = if cfg.quick { (1_000, 8) } else { (5_000, 20) };
    let x_mat = make_dag_sem_data(n, d, 801);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, d).map_err(|e| e.to_string())?;
    let dagma_cfg = DagmaConfig {
        max_iter_per_stage: if cfg.quick { 40 } else { 100 },
        standardize_inputs: true,
        ..DagmaConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "dagma_d20_n5k_col_major",
        warmup,
        iters,
        || {
            let res = Dagma::fit(black_box(x_col), None, &dagma_cfg).map_err(|e| e.to_string())?;
            let vs_err = (res.varsortability - 0.5).abs();
            if !vs_err.is_finite() || vs_err > 1e-10 {
                return Err(format!(
                    "dagma_d20_n5k_col_major varsortability error: {vs_err:.3e}"
                ));
            }
            Ok(Some(vs_err))
        },
    )
}

fn bench_dagma_d20_n5k_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, d) = if cfg.quick { (1_000, 8) } else { (5_000, 20) };
    let x_mat = make_dag_sem_data(n, d, 801);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, d).map_err(|e| e.to_string())?;
    let dagma_cfg = DagmaConfig {
        max_iter_per_stage: if cfg.quick { 40 } else { 100 },
        standardize_inputs: true,
        ..DagmaConfig::default()
    };
    let ref_res = Dagma::fit(x_mat.as_ref(), None, &dagma_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "dagma_d20_n5k_row_major",
        warmup,
        iters,
        || {
            let res = Dagma::fit(black_box(x_row), None, &dagma_cfg).map_err(|e| e.to_string())?;
            let w_a = res.weights.as_ref().ok_or("missing dagma weights")?;
            let w_b = ref_res
                .weights
                .as_ref()
                .ok_or("missing ref dagma weights")?;
            let mut max_diff = 0.0_f64;
            for i in 0..d {
                for j in 0..d {
                    max_diff = max_diff.max((w_a[(i, j)] - w_b[(i, j)]).abs());
                }
            }
            if !max_diff.is_finite() || max_diff > 1e-8 {
                return Err(format!(
                    "dagma_d20_n5k_row_major parity failed: diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_gcm_anomaly_shapley_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, n_bg) = if cfg.quick {
        (400, 400)
    } else {
        (1_000, 2_000)
    };
    let x_mat = make_dag_sem_data(n, 4, 901);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, 4).map_err(|e| e.to_string())?;
    let g = CausalGraph::from_edges(&[("X0", "X1"), ("X1", "X2"), ("X2", "X3")], &[])
        .map_err(|e| e.to_string())?;
    let cols = vec![
        "X0".to_owned(),
        "X1".to_owned(),
        "X2".to_owned(),
        "X3".to_owned(),
    ];
    let anom_row = [0.0, 6.0, 4.0, 3.0];
    let anom_cfg = AnomalyAttributionConfig {
        scorer: AnomalyScorer::MedianCdfQuantile,
        n_background: n_bg,
        n_permutations: 100,
        seed: 42,
    };
    let (warmup, iters) = if cfg.quick { (1, 4) } else { (2, 6) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gcm_anomaly_shapley_col_major",
        warmup,
        iters,
        || {
            let mut scm = StructuralCausalModel::new(g.clone()).map_err(|e| e.to_string())?;
            scm.fit(black_box(x_col), &cols)
                .map_err(|e| e.to_string())?;
            let res = attribute_anomalies(&scm, "X3", black_box(&anom_row), &cols, &anom_cfg)
                .map_err(|e| e.to_string())?;
            let sum: f64 = res.attributions.values().sum();
            let eff_err = (sum - res.total_value).abs();
            if !eff_err.is_finite() || eff_err > 1e-10 || res.total_value <= 0.0 {
                return Err(format!(
                    "gcm_anomaly_shapley_col_major failed: eff_err={eff_err:.3e}"
                ));
            }
            Ok(Some(eff_err))
        },
    )
}

fn bench_gcm_anomaly_shapley_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, n_bg) = if cfg.quick {
        (400, 400)
    } else {
        (1_000, 2_000)
    };
    let x_mat = make_dag_sem_data(n, 4, 901);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, 4).map_err(|e| e.to_string())?;
    let g = CausalGraph::from_edges(&[("X0", "X1"), ("X1", "X2"), ("X2", "X3")], &[])
        .map_err(|e| e.to_string())?;
    let cols = vec![
        "X0".to_owned(),
        "X1".to_owned(),
        "X2".to_owned(),
        "X3".to_owned(),
    ];
    let anom_row = [0.0, 6.0, 4.0, 3.0];
    let anom_cfg = AnomalyAttributionConfig {
        scorer: AnomalyScorer::MedianCdfQuantile,
        n_background: n_bg,
        n_permutations: 100,
        seed: 42,
    };
    let mut ref_scm = StructuralCausalModel::new(g.clone()).map_err(|e| e.to_string())?;
    ref_scm
        .fit(x_mat.as_ref(), &cols)
        .map_err(|e| e.to_string())?;
    let ref_res = attribute_anomalies(&ref_scm, "X3", &anom_row, &cols, &anom_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 4) } else { (2, 6) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gcm_anomaly_shapley_row_major",
        warmup,
        iters,
        || {
            let mut scm = StructuralCausalModel::new(g.clone()).map_err(|e| e.to_string())?;
            scm.fit(black_box(x_row), &cols)
                .map_err(|e| e.to_string())?;
            let res = attribute_anomalies(&scm, "X3", black_box(&anom_row), &cols, &anom_cfg)
                .map_err(|e| e.to_string())?;
            let diff = res
                .attributions
                .values()
                .zip(ref_res.attributions.values())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!(
                    "gcm_anomaly_shapley_row_major parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_discovery_ci_and_metrics(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 800 } else { 2_000 };
    let mut rng = SoRng::seed(951);
    let mut x = Mat::<f64>::zeros(n, 4);
    for i in 0..n {
        let x0 = rng.standard_normal();
        let x1 = rng.standard_normal();
        let x2 = 0.8 * x0 + 0.8 * x1 + 0.5 * rng.standard_normal();
        let x3 = 0.9 * x2 + 0.5 * rng.standard_normal();
        x[(i, 0)] = x0;
        x[(i, 1)] = x1;
        x[(i, 2)] = x2;
        x[(i, 3)] = x3;
    }
    let truth = DiscoveryGraph::Cpdag(
        Cpdag::from_directed_edges(
            vec![
                "X0".to_owned(),
                "X1".to_owned(),
                "X2".to_owned(),
                "X3".to_owned(),
            ],
            &[(0, 2), (1, 2), (2, 3)],
        )
        .map_err(|e| e.to_string())?,
    );
    let pc_cfg = PcConfig {
        alpha: 0.01,
        ..PcConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "discovery_ci_and_metrics",
        warmup,
        iters,
        || {
            let p_ind = ci_test(black_box(x.as_ref()), 0, 3, &[2], CiTest::FisherZ)
                .map_err(|e| e.to_string())?;
            let p_dep = ci_test(black_box(x.as_ref()), 0, 1, &[2], CiTest::FisherZ)
                .map_err(|e| e.to_string())?;
            let pc_res = PcAlgorithm::fit(black_box(x.as_ref()), None, &pc_cfg)
                .map_err(|e| e.to_string())?;
            let shd =
                structural_hamming_distance(&pc_res.graph, &truth).map_err(|e| e.to_string())?;
            let skel = skeleton_f1(&pc_res.graph, &truth).map_err(|e| e.to_string())?;
            let orient = orientation_f1(&pc_res.graph, &truth).map_err(|e| e.to_string())?;
            let vs = varsortability(black_box(x.as_ref()), &pc_res.graph.to_directed_binary())
                .map_err(|e| e.to_string())?;
            if shd != 0
                || (skel - 1.0).abs() > 1e-12
                || (orient - 1.0).abs() > 1e-12
                || !vs.is_finite()
                || p_ind.p_value <= 0.01
                || p_dep.p_value >= 0.01
            {
                return Err(format!(
                    "discovery_ci_and_metrics failed: shd={shd}, skel={skel:.3}, orient={orient:.3}"
                ));
            }
            Ok(Some(vs))
        },
    )
}

fn bench_gcm_dist_change_and_intrinsic(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, n_mc, n_base, n_rand) = if cfg.quick {
        (400, 400, 60, 30)
    } else {
        (800, 1_000, 120, 60)
    };
    let g = CausalGraph::from_edges(&[("X", "M"), ("M", "Y")], &[]).map_err(|e| e.to_string())?;
    let cols = vec!["X".to_owned(), "M".to_owned(), "Y".to_owned()];
    let mut rng = SoRng::seed(952);
    let mut d_old = Mat::<f64>::zeros(n, 3);
    let mut d_new = Mat::<f64>::zeros(n, 3);
    for i in 0..n {
        let x0 = rng.standard_normal();
        let m0 = 2.0 * x0 + 0.5 * rng.standard_normal();
        let y0 = 1.5 * m0 + 0.5 * rng.standard_normal();
        d_old[(i, 0)] = x0;
        d_old[(i, 1)] = m0;
        d_old[(i, 2)] = y0;

        let x1 = rng.standard_normal();
        let m1 = 3.0 + 2.0 * x1 + 0.5 * rng.standard_normal();
        let y1 = 1.5 * m1 + 0.5 * rng.standard_normal();
        d_new[(i, 0)] = x1;
        d_new[(i, 1)] = m1;
        d_new[(i, 2)] = y1;
    }
    let mut scm_old = StructuralCausalModel::new(g.clone()).map_err(|e| e.to_string())?;
    scm_old
        .fit(d_old.as_ref(), &cols)
        .map_err(|e| e.to_string())?;
    let mut scm_new = StructuralCausalModel::new(g).map_err(|e| e.to_string())?;
    scm_new
        .fit(d_new.as_ref(), &cols)
        .map_err(|e| e.to_string())?;

    let dc_cfg = DistributionChangeConfig {
        metric: DistributionChangeMetric::MeanDiff,
        n_samples: n_mc,
        n_permutations: 100,
        fdr_alpha: None,
        seed: 42,
    };
    let ici_cfg = IntrinsicInfluenceConfig {
        metric: IntrinsicMetric::Variance,
        n_base,
        n_rand,
        n_permutations: 100,
        seed: 42,
    };
    let (warmup, iters) = if cfg.quick { (1, 4) } else { (2, 6) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "gcm_dist_change_and_intrinsic",
        warmup,
        iters,
        || {
            let dc = distribution_change_attribution(
                black_box(&scm_old),
                black_box(&scm_new),
                "Y",
                &dc_cfg,
            )
            .map_err(|e| e.to_string())?;
            let ici = intrinsic_causal_influence(black_box(&scm_old), "Y", &ici_cfg)
                .map_err(|e| e.to_string())?;
            let dc_eff = (dc.attributions.values().sum::<f64>() - dc.total_value).abs();
            let ici_eff = (ici.attributions.values().sum::<f64>() - ici.total_value).abs();
            let err = dc_eff.max(ici_eff);
            if !err.is_finite() || err > 1e-10 || dc.attributions["M"] <= 2.0 {
                return Err(format!(
                    "gcm_dist_change_and_intrinsic failed: err={err:.3e}, M={:.3}",
                    dc.attributions["M"]
                ));
            }
            Ok(Some(err))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 16] = [
        bench_dml_plr_ridge_5fold_n5k,
        bench_dml_plr_ridge_5fold_row_major,
        bench_dml_plr_gbdt_5fold_n2k,
        bench_dml_irm_5fold_n2k,
        bench_linear_dml_5fold_n2k,
        bench_causal_graph_id_and_refute,
        bench_dml_apos_n20k_col_major,
        bench_dml_apos_n20k_row_major,
        bench_pc_fisher_z_d20_n5k_col_major,
        bench_pc_fisher_z_d20_n5k_row_major,
        bench_dagma_d20_n5k_col_major,
        bench_dagma_d20_n5k_row_major,
        bench_gcm_anomaly_shapley_col_major,
        bench_gcm_anomaly_shapley_row_major,
        bench_discovery_ci_and_metrics,
        bench_gcm_dist_change_and_intrinsic,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
