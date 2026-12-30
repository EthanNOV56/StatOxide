use std::hint::black_box;

use so_core::{ConfigBuilder, SoRng, Weights};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_survival::{
    AalenAdditiveModel, AalenConfig, AftConfig, AftFamily, AftModel, CoxConfig, CoxPhModel,
    CoxnetConfig, CoxnetModel, CureLatency, CvCoxnetConfig, FineGrayConfig, FineGrayModel,
    FrailtyDist, KaplanMeier, MixtureCureConfig, MixtureCureModel, MultiStateCoxConfig,
    MultiStateEpisode, MultiStateModel, RandomSurvivalForest, RecurrentConfig, RecurrentEventModel,
    RecurrentMethod, RsfSplitRule, SharedFrailtyConfig, SharedFrailtyCox, SurvCalibMethod,
    TieMethod, TransitionCovariateMode, TransitionGraph, TurnbullConfig, TurnbullNpmle,
    concordance_index, cv_coxnet, mcf_ghosh_lin, mcf_nelson_aalen, survival_calibration,
};

use crate::harness::{BenchCaseResult, RunConfig, run_case};

const CRATE_NAME: &str = "so-survival";
const BENCH_NAME: &str = "survival_hot";

fn mat_to_col_major(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

fn make_cox_data(n: usize, p: usize, seed: u64) -> (Mat<f64>, Vec<f64>, Vec<bool>, Vec<f64>) {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.35 * if j.is_multiple_of(2) { 1.0 } else { -1.0 })
        .collect();
    let mut durations = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    for i in 0..n {
        let eta: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
        let rate = eta.exp();
        let t = rng.standard_exponential() / rate;
        let c = rng.standard_exponential() / 0.35;
        if t <= c {
            durations.push(t.max(1e-6));
            events.push(true);
        } else {
            durations.push(c.max(1e-6));
            events.push(false);
        }
    }
    (x, durations, events, beta_true)
}

fn bench_kaplan_meier_rmst(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 5_000 } else { 25_000 };
    let mut rng = SoRng::seed(101);
    let mut durations = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    for _ in 0..n {
        let t = rng.standard_exponential() / 0.5;
        let c = rng.standard_exponential() / 0.2;
        if t <= c {
            durations.push(t.max(1e-6));
            events.push(true);
        } else {
            durations.push(c.max(1e-6));
            events.push(false);
        }
    }
    let query_times = [0.25, 0.75, 1.5, 2.5, 4.0];
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "kaplan_meier_rmst",
        warmup,
        iters,
        || {
            let km = KaplanMeier::fit(black_box(&durations), black_box(&events), None, 0.05)
                .map_err(|e| e.to_string())?;
            let rmst = km.rmst(3.0).map_err(|e| e.to_string())?;
            let max_err = query_times
                .iter()
                .map(|&t| (km.survival_at(t) + km.cumulative_density_at(t) - 1.0).abs())
                .fold(0.0_f64, f64::max);
            if !rmst.rmst.is_finite() || !rmst.std_error.is_finite() || max_err > 1e-13 {
                return Err(format!(
                    "kaplan_meier_rmst identity failed: max_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_cox_ph_efron(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_500, 8) } else { (6_000, 12) };
    let (x, durations, events, beta_true) = make_cox_data(n, p, 202);
    let cox_cfg = CoxConfig::default().with_tie_method(TieMethod::Efron);
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "cox_ph_efron",
        warmup,
        iters,
        || {
            let fit = CoxPhModel::fit(
                black_box(x.as_ref()),
                black_box(&durations),
                black_box(&events),
                &cox_cfg,
            )
            .map_err(|e| e.to_string())?;
            let coef_err = fit
                .coefficients
                .iter()
                .zip(beta_true.iter())
                .map(|(&b, &bt)| (b - bt).abs())
                .fold(0.0_f64, f64::max);
            if !fit.log_partial_likelihood.is_finite() || !coef_err.is_finite() || coef_err > 0.25 {
                return Err(format!(
                    "cox_ph_efron accuracy failed: coef_err={coef_err:.3e}"
                ));
            }
            Ok(Some(coef_err))
        },
    )
}

fn bench_cox_ph_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_500, 8) } else { (6_000, 12) };
    let (x_mat, durations, events, beta_true) = make_cox_data(n, p, 202);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let cox_cfg = CoxConfig::default().with_tie_method(TieMethod::Efron);
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "cox_ph_col_major",
        warmup,
        iters,
        || {
            let fit = CoxPhModel::fit(
                black_box(x_col),
                black_box(&durations),
                black_box(&events),
                &cox_cfg,
            )
            .map_err(|e| e.to_string())?;
            let coef_err = fit
                .coefficients
                .iter()
                .zip(beta_true.iter())
                .map(|(&b, &bt)| (b - bt).abs())
                .fold(0.0_f64, f64::max);
            if !fit.log_partial_likelihood.is_finite() || !coef_err.is_finite() || coef_err > 0.25 {
                return Err(format!(
                    "cox_ph_col_major accuracy failed: coef_err={coef_err:.3e}"
                ));
            }
            Ok(Some(coef_err))
        },
    )
}

fn bench_cox_ph_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_500, 8) } else { (6_000, 12) };
    let (x_mat, durations, events, _) = make_cox_data(n, p, 202);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let cox_cfg = CoxConfig::default().with_tie_method(TieMethod::Efron);
    let ref_fit = CoxPhModel::fit(x_mat.as_ref(), &durations, &events, &cox_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "cox_ph_row_major",
        warmup,
        iters,
        || {
            let fit = CoxPhModel::fit(
                black_box(x_row),
                black_box(&durations),
                black_box(&events),
                &cox_cfg,
            )
            .map_err(|e| e.to_string())?;
            let coef_diff = fit
                .coefficients
                .iter()
                .zip(ref_fit.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let se_diff = fit
                .std_errors
                .iter()
                .zip(ref_fit.std_errors.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let ll_diff = (fit.log_partial_likelihood - ref_fit.log_partial_likelihood).abs();
            let layout_diff = coef_diff.max(se_diff).max(ll_diff);
            if !layout_diff.is_finite() || layout_diff > 1e-10 {
                return Err(format!(
                    "cox_ph_row_major layout parity failed: diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

fn bench_aft_weibull_mle(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_500, 6) } else { (5_000, 10) };
    let mut rng = SoRng::seed(303);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.3 * if j.is_multiple_of(2) { 1.0 } else { -1.0 })
        .collect();
    let sigma = 0.65_f64;
    let mut durations = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    for i in 0..n {
        let eta: f64 = 1.2 + (0..p).map(|j| x[(i, j)] * beta_true[j]).sum::<f64>();
        let w = rng.standard_exponential().ln();
        let t = (eta + sigma * w).exp();
        let c = (2.1 + 0.5 * rng.standard_normal()).exp();
        if t <= c {
            durations.push(t.max(1e-6));
            events.push(true);
        } else {
            durations.push(c.max(1e-6));
            events.push(false);
        }
    }
    let aft_cfg = AftConfig::default();
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "aft_weibull_mle",
        warmup,
        iters,
        || {
            let fit = AftModel::fit(
                black_box(x.as_ref()),
                black_box(&durations),
                black_box(&events),
                AftFamily::Weibull,
                &aft_cfg,
            )
            .map_err(|e| e.to_string())?;
            let coef_err = fit
                .coefficients
                .iter()
                .zip(beta_true.iter())
                .map(|(&b, &bt)| (b - bt).abs())
                .fold(0.0_f64, f64::max);
            if !fit.log_likelihood.is_finite() || !coef_err.is_finite() || coef_err > 0.25 {
                return Err(format!(
                    "aft_weibull_mle accuracy failed: coef_err={coef_err:.3e}"
                ));
            }
            Ok(Some(coef_err))
        },
    )
}

fn bench_concordance_index_nlogn(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 5_000 } else { 25_000 };
    let mut rng = SoRng::seed(404);
    let mut durations = Vec::with_capacity(n);
    let mut events = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    let mut neg_scores = Vec::with_capacity(n);
    for _ in 0..n {
        let s = rng.standard_normal();
        let t = (s + 0.6 * rng.standard_normal()).exp();
        let c = (0.8 + 0.7 * rng.standard_normal()).exp();
        scores.push(s);
        neg_scores.push(-s);
        if t <= c {
            durations.push(t.max(1e-6));
            events.push(true);
        } else {
            durations.push(c.max(1e-6));
            events.push(false);
        }
    }
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 13) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "concordance_index_nlogn",
        warmup,
        iters,
        || {
            let c_pos = concordance_index(
                black_box(&durations),
                black_box(&events),
                black_box(&scores),
            )
            .map_err(|e| e.to_string())?;
            let c_neg =
                concordance_index(&durations, &events, &neg_scores).map_err(|e| e.to_string())?;
            let sym_err = (c_pos + c_neg - 1.0).abs();
            if !c_pos.is_finite() || c_pos <= 0.6 || !sym_err.is_finite() || sym_err > 1e-13 {
                return Err(format!(
                    "concordance_index_nlogn identity failed: c_pos={c_pos}, sym_err={sym_err:.3e}"
                ));
            }
            Ok(Some(sym_err))
        },
    )
}

fn bench_fine_gray_competing_risks(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (500, 4) } else { (2_000, 6) };
    let mut rng = SoRng::seed(505);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let mut durations = Vec::with_capacity(n);
    let mut event_types = Vec::with_capacity(n);
    for i in 0..n {
        let eta1 = 0.5 * x[(i, 0)] - 0.35 * x[(i, 1)];
        let eta2 = -0.25 * x[(i, 0)] + 0.3 * x[(i, 2)];
        let t1 = rng.standard_exponential() / eta1.exp();
        let t2 = rng.standard_exponential() / eta2.exp();
        let c = rng.standard_exponential() / 0.4;
        if t1 <= t2 && t1 <= c {
            durations.push(t1.max(1e-6));
            event_types.push(1_usize);
        } else if t2 <= c {
            durations.push(t2.max(1e-6));
            event_types.push(2_usize);
        } else {
            durations.push(c.max(1e-6));
            event_types.push(0_usize);
        }
    }
    let fg_cfg = FineGrayConfig::default();
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "fine_gray_competing_risks",
        warmup,
        iters,
        || {
            let fit = FineGrayModel::fit(
                black_box(x.as_ref()),
                black_box(&durations),
                black_box(&event_types),
                1,
                &fg_cfg,
            )
            .map_err(|e| e.to_string())?;
            // Verify positive sign on strong cause-1 predictor and exact SHR = exp(coef) identity.
            let shr_err = fit
                .coefficients
                .iter()
                .zip(fit.subdistribution_hazard_ratios.iter())
                .map(|(&b, &shr)| (b.exp() - shr).abs())
                .fold(0.0_f64, f64::max);
            if !fit.log_partial_likelihood.is_finite()
                || fit.coefficients[0] <= 0.1
                || fit.std_errors.iter().any(|&s| !s.is_finite() || s <= 0.0)
                || shr_err > 1e-12
            {
                return Err(format!(
                    "fine_gray_competing_risks failed: b0={}, shr_err={shr_err:.3e}",
                    fit.coefficients[0]
                ));
            }
            Ok(Some(shr_err))
        },
    )
}

fn bench_cox_ph_weighted_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_500, 8) } else { (6_000, 12) };
    let (x_mat, durations, events, _) = make_cox_data(n, p, 209);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let mut rng = SoRng::seed(210);
    let pw: Vec<f64> = (0..n).map(|_| 0.5 + 2.0 * rng.next_f64()).collect();
    let cox_cfg = CoxConfig::default()
        .with_tie_method(TieMethod::Efron)
        .with_weights(Weights::sampling(pw).map_err(|e| e.to_string())?)
        .with_robust(true);
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "cox_ph_weighted_col_major",
        warmup,
        iters,
        || {
            let fit = CoxPhModel::fit(
                black_box(x_col),
                black_box(&durations),
                black_box(&events),
                &cox_cfg,
            )
            .map_err(|e| e.to_string())?;
            if !fit.converged
                || !fit.coefficients.iter().all(|v| v.is_finite())
                || !fit.std_errors.iter().all(|v| v.is_finite() && *v > 0.0)
            {
                return Err("cox_ph_weighted_col_major produced non-finite output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_cox_ph_weighted_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n, p) = if cfg.quick { (1_500, 8) } else { (6_000, 12) };
    let (x_mat, durations, events, _) = make_cox_data(n, p, 209);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let mut rng = SoRng::seed(210);
    let pw: Vec<f64> = (0..n).map(|_| 0.5 + 2.0 * rng.next_f64()).collect();
    let cox_cfg = CoxConfig::default()
        .with_tie_method(TieMethod::Efron)
        .with_weights(Weights::sampling(pw).map_err(|e| e.to_string())?)
        .with_robust(true);
    let ref_fit = CoxPhModel::fit(x_mat.as_ref(), &durations, &events, &cox_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "cox_ph_weighted_row_major",
        warmup,
        iters,
        || {
            let fit = CoxPhModel::fit(
                black_box(x_row),
                black_box(&durations),
                black_box(&events),
                &cox_cfg,
            )
            .map_err(|e| e.to_string())?;
            let coef_diff = fit
                .coefficients
                .iter()
                .zip(ref_fit.coefficients.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let se_diff = fit
                .std_errors
                .iter()
                .zip(ref_fit.std_errors.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let layout_diff = coef_diff.max(se_diff);
            if !layout_diff.is_finite() || layout_diff > 1e-12 {
                return Err(format!(
                    "cox_ph_weighted_row_major layout parity failed: diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

fn bench_rsf_logrank_n5k_t100_col_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_trees) = if cfg.quick {
        (600, 10, 20)
    } else {
        (5_000, 12, 100)
    };
    let (x_mat, durations, events, _) = make_cox_data(n, p, 701);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let rsf_cfg = RandomSurvivalForest::builder()
        .with_n_trees(n_trees)
        .with_min_node_size(15)
        .with_split_rule(RsfSplitRule::LogRank)
        .with_seed(42)
        .build()
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "rsf_logrank_n5k_t100_col_major",
        warmup,
        iters,
        || {
            let fit = RandomSurvivalForest::fit(
                black_box(x_col),
                black_box(&durations),
                black_box(&events),
                &rsf_cfg,
            )
            .map_err(|e| e.to_string())?;
            let risk = fit.predict_risk(x_col).map_err(|e| e.to_string())?;
            let oob_c = fit.oob_c_index.unwrap_or(0.0);
            if !oob_c.is_finite() || oob_c < 0.55 || !risk.iter().all(|v| v.is_finite()) {
                return Err(format!(
                    "rsf_logrank_n5k_t100_col_major failed: oob_c={oob_c}"
                ));
            }
            Ok(Some(1.0 - oob_c))
        },
    )
}

fn bench_rsf_logrank_n5k_t100_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_trees) = if cfg.quick {
        (600, 10, 20)
    } else {
        (5_000, 12, 100)
    };
    let (x_mat, durations, events, _) = make_cox_data(n, p, 701);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let rsf_cfg = RandomSurvivalForest::builder()
        .with_n_trees(n_trees)
        .with_min_node_size(15)
        .with_split_rule(RsfSplitRule::LogRank)
        .with_seed(42)
        .build()
        .map_err(|e| e.to_string())?;
    let ref_fit = RandomSurvivalForest::fit(x_mat.as_ref(), &durations, &events, &rsf_cfg)
        .map_err(|e| e.to_string())?;
    let ref_risk = ref_fit
        .predict_risk(x_mat.as_ref())
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "rsf_logrank_n5k_t100_row_major",
        warmup,
        iters,
        || {
            let fit = RandomSurvivalForest::fit(
                black_box(x_row),
                black_box(&durations),
                black_box(&events),
                &rsf_cfg,
            )
            .map_err(|e| e.to_string())?;
            let risk = fit.predict_risk(x_row).map_err(|e| e.to_string())?;
            let max_diff = risk
                .iter()
                .zip(ref_risk.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if !max_diff.is_finite() || max_diff > 1e-12 {
                return Err(format!(
                    "rsf_logrank_n5k_t100_row_major layout parity failed: diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_coxnet_path50_n5k_p50_col_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_lam) = if cfg.quick {
        (800, 20, 20)
    } else {
        (5_000, 50, 50)
    };
    let (x_mat, durations, events, _) = make_cox_data(n, p, 702);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let net_cfg = CoxnetConfig {
        l1_ratio: 0.8,
        n_lambdas: n_lam,
        tie_method: TieMethod::Breslow,
        tol: 1e-6,
        ..CoxnetConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "coxnet_path50_n5k_p50_col_major",
        warmup,
        iters,
        || {
            let fit = CoxnetModel::fit(
                black_box(x_col),
                black_box(&durations),
                black_box(&events),
                &net_cfg,
            )
            .map_err(|e| e.to_string())?;
            let max_kkt = fit.kkt_violations.iter().copied().fold(0.0_f64, f64::max);
            if !max_kkt.is_finite() || max_kkt > 1e-3 {
                return Err(format!(
                    "coxnet_path50_n5k_p50_col_major KKT failed: max_kkt={max_kkt:.3e}"
                ));
            }
            Ok(Some(max_kkt))
        },
    )
}

fn bench_coxnet_path50_n5k_p50_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let (n, p, n_lam) = if cfg.quick {
        (800, 20, 20)
    } else {
        (5_000, 50, 50)
    };
    let (x_mat, durations, events, _) = make_cox_data(n, p, 702);
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let net_cfg = CoxnetConfig {
        l1_ratio: 0.8,
        n_lambdas: n_lam,
        tie_method: TieMethod::Breslow,
        tol: 1e-6,
        ..CoxnetConfig::default()
    };
    let ref_fit = CoxnetModel::fit(x_mat.as_ref(), &durations, &events, &net_cfg)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "coxnet_path50_n5k_p50_row_major",
        warmup,
        iters,
        || {
            let fit = CoxnetModel::fit(
                black_box(x_row),
                black_box(&durations),
                black_box(&events),
                &net_cfg,
            )
            .map_err(|e| e.to_string())?;
            let mut max_diff = 0.0_f64;
            for k in 0..n_lam {
                for j in 0..p {
                    max_diff = max_diff
                        .max((fit.coefficients[(j, k)] - ref_fit.coefficients[(j, k)]).abs());
                }
            }
            if !max_diff.is_finite() || max_diff > 1e-9 {
                return Err(format!(
                    "coxnet_path50_n5k_p50_row_major layout parity failed: diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_wave_c4_survival_coverage(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 200 } else { 400 };
    let (x, durations, events, _) = make_cox_data(n, 4, 703);
    let clusters: Vec<usize> = (0..n).map(|i| i % 20).collect();
    let z = Mat::from_fn(n, 1, |i, _| x[(i, 0)]);
    let pred_s: Vec<f64> = (0..n)
        .map(|i| (-0.5 * (0.3 * x[(i, 0)]).exp()).exp().clamp(0.01, 0.99))
        .collect();
    let ic_left: Vec<f64> = durations.iter().map(|&t| (t * 0.8).max(0.0)).collect();
    let ic_right: Vec<f64> = durations
        .iter()
        .zip(events.iter())
        .map(|(&t, &e)| if e { t * 1.2 } else { f64::INFINITY })
        .collect();
    let cv_cfg = CvCoxnetConfig {
        coxnet: CoxnetConfig {
            n_lambdas: 10,
            tol: 1e-5,
            ..CoxnetConfig::default()
        },
        n_folds: 3,
        seed: 7,
    };
    let cure_cfg = MixtureCureConfig {
        latency: CureLatency::Weibull,
        max_iter: 80,
        tol: 1e-5,
        ..MixtureCureConfig::default()
    };
    let frailty_cfg = SharedFrailtyConfig {
        dist: FrailtyDist::Gamma,
        max_iter: 60,
        tol: 1e-6,
        ..SharedFrailtyConfig::default()
    };
    let aalen_cfg = AalenConfig::default();
    let tb_cfg = TurnbullConfig {
        max_iter: 200,
        tol: 1e-8,
        use_icm: true,
    };
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "wave_c4_survival_coverage",
        warmup,
        iters,
        || {
            let cv = cv_coxnet(black_box(x.as_ref()), &durations, &events, &cv_cfg)
                .map_err(|e| e.to_string())?;
            let cure = MixtureCureModel::fit(
                black_box(x.as_ref()),
                black_box(z.as_ref()),
                &durations,
                &events,
                &cure_cfg,
            )
            .map_err(|e| e.to_string())?;
            let cal = survival_calibration(
                &durations,
                &events,
                &pred_s,
                0.5,
                SurvCalibMethod::NaturalSpline,
            )
            .map_err(|e| e.to_string())?;
            let fr = SharedFrailtyCox::fit(
                black_box(x.as_ref()),
                &durations,
                &events,
                &clusters,
                &frailty_cfg,
            )
            .map_err(|e| e.to_string())?;
            let aa =
                AalenAdditiveModel::fit(black_box(x.as_ref()), &durations, &events, &aalen_cfg)
                    .map_err(|e| e.to_string())?;
            let tb = TurnbullNpmle::fit(&ic_left, &ic_right, None, &tb_cfg)
                .map_err(|e| e.to_string())?;
            if !cv.lambda_min.is_finite()
                || !cure.log_likelihood.is_finite()
                || !cal.ici.is_finite()
                || !fr.frailty_variance.is_finite()
                || aa.n_event_times == 0
                || !tb.log_likelihood.is_finite()
            {
                return Err("wave_c4_survival_coverage produced non-finite output".to_owned());
            }
            Ok(Some(tb.max_kkt_violation))
        },
    )
}

fn make_multistate_data(n_subj: usize, seed: u64) -> (Vec<MultiStateEpisode>, Mat<f64>) {
    let mut rng = SoRng::seed(seed);
    let mut episodes = Vec::with_capacity(n_subj * 2);
    let mut rows = Vec::with_capacity(n_subj * 2);
    for sid in 0..n_subj {
        let x0 = rng.standard_normal();
        let x1: f64 = if sid.is_multiple_of(2) { 1.0 } else { -1.0 };
        let t_ill = rng.standard_exponential() / (0.3 + 0.35 * x0).exp();
        let t_die0 = rng.standard_exponential() / (-0.5_f64 + 0.25 * x1).exp();
        let c = 2.0 + 3.0 * rng.next_f64();
        if t_ill < t_die0 && t_ill < c {
            episodes.push(MultiStateEpisode::new(sid, 0.0, t_ill, 0, Some(1)));
            rows.push([x0, x1]);
            let dt_die1 = rng.standard_exponential() / (0.2 + 0.3 * x0).exp();
            if t_ill + dt_die1 < c {
                episodes.push(MultiStateEpisode::new(
                    sid,
                    t_ill,
                    t_ill + dt_die1,
                    1,
                    Some(2),
                ));
            } else {
                episodes.push(MultiStateEpisode::new(sid, t_ill, c, 1, None));
            }
            rows.push([x0, x1]);
        } else if t_die0 < c {
            episodes.push(MultiStateEpisode::new(sid, 0.0, t_die0, 0, Some(2)));
            rows.push([x0, x1]);
        } else {
            episodes.push(MultiStateEpisode::new(sid, 0.0, c, 0, None));
            rows.push([x0, x1]);
        }
    }
    let x = Mat::from_fn(rows.len(), 2, |r, c| rows[r][c]);
    (episodes, x)
}

fn bench_multistate_aj_and_cox_col_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n_subj = if cfg.quick { 100 } else { 300 };
    let (episodes, x_mat) = make_multistate_data(n_subj, 709);
    let graph = TransitionGraph::illness_death(false);
    let col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&col_buf, x_mat.nrows(), 2).map_err(|e| e.to_string())?;
    let cox_cfg =
        MultiStateCoxConfig::default().with_mode(TransitionCovariateMode::TransitionSpecific);
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "multistate_aj_and_cox_col_major",
        warmup,
        iters,
        || {
            let aj = MultiStateModel::fit_aalen_johansen(black_box(&episodes), &graph, 0.0)
                .map_err(|e| e.to_string())?;
            let occ = aj
                .state_occupation(&[1.0, 0.0, 0.0], 2.0)
                .map_err(|e| e.to_string())?;
            let rmst = aj.rmst(2.0, 0.05).map_err(|e| e.to_string())?;
            let mcox =
                MultiStateModel::fit_cox(black_box(&episodes), black_box(x_col), &graph, &cox_cfg)
                    .map_err(|e| e.to_string())?;
            let p_pred = mcox
                .predict_transition_probs(&[0.2, 0.5], 0.0, 2.0)
                .map_err(|e| e.to_string())?;
            let err = (occ.probs.iter().sum::<f64>() - 1.0)
                .abs()
                .max((rmst.rmst[(0, 0)] + rmst.rmst[(0, 1)] + rmst.rmst[(0, 2)] - 2.0).abs())
                .max((p_pred[(0, 0)] + p_pred[(0, 1)] + p_pred[(0, 2)] - 1.0).abs());
            if !err.is_finite() || err > 1e-11 {
                return Err(format!(
                    "multistate_aj_and_cox_col_major invariant failed: err={err:.3e}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_multistate_aj_and_cox_row_major(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n_subj = if cfg.quick { 100 } else { 300 };
    let (episodes, x_mat) = make_multistate_data(n_subj, 709);
    let graph = TransitionGraph::illness_death(false);
    let row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&row_buf, x_mat.nrows(), 2).map_err(|e| e.to_string())?;
    let cox_cfg = MultiStateCoxConfig::default().with_mode(TransitionCovariateMode::Shared);
    let ref_fit = MultiStateModel::fit_cox(&episodes, x_mat.as_ref(), &graph, &cox_cfg)
        .map_err(|e| e.to_string())?;
    let ref_p = ref_fit
        .predict_transition_probs(&[0.2, 0.5], 0.0, 2.0)
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "multistate_aj_and_cox_row_major",
        warmup,
        iters,
        || {
            let fit =
                MultiStateModel::fit_cox(black_box(&episodes), black_box(x_row), &graph, &cox_cfg)
                    .map_err(|e| e.to_string())?;
            let p_pred = fit
                .predict_transition_probs(&[0.2, 0.5], 0.0, 2.0)
                .map_err(|e| e.to_string())?;
            let mut diff = 0.0_f64;
            for i in 0..3 {
                for j in 0..3 {
                    diff = diff.max((p_pred[(i, j)] - ref_p[(i, j)]).abs());
                }
            }
            if !diff.is_finite() || diff > 1e-11 {
                return Err(format!(
                    "multistate_aj_and_cox_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_recurrent_and_mcf_coverage(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n_subj = if cfg.quick { 80 } else { 200 };
    let mut rng = SoRng::seed(711);
    let mut sids = Vec::new();
    let mut start = Vec::new();
    let mut stop = Vec::new();
    let mut ev = Vec::new();
    let mut x_rows = Vec::new();
    let mut followups = Vec::with_capacity(n_subj);
    let mut deaths = Vec::with_capacity(n_subj);
    let mut rec_lists = Vec::with_capacity(n_subj);

    for sid in 0..n_subj {
        let x0 = rng.standard_normal();
        let x1 = if sid.is_multiple_of(2) { 1.0 } else { 0.0 };
        let rate = (0.5 * x0 - 0.3 * x1).exp() * 0.4;
        let t_death = rng.standard_exponential() / 0.15;
        let c = 2.0 + 3.0 * rng.next_f64();
        let fu = t_death.min(c);
        let died = t_death <= c;
        let mut t = 0.0_f64;
        let mut recs = Vec::new();
        while recs.len() < 3 {
            let dt = rng.standard_exponential() / rate;
            if t + dt < fu {
                sids.push(sid);
                start.push(t);
                stop.push(t + dt);
                ev.push(true);
                x_rows.push([x0, x1]);
                t += dt;
                recs.push(t);
            } else {
                break;
            }
        }
        sids.push(sid);
        start.push(t);
        stop.push(fu);
        ev.push(false);
        x_rows.push([x0, x1]);
        followups.push(fu);
        deaths.push(died);
        rec_lists.push(recs);
    }

    let x_mat = Mat::from_fn(x_rows.len(), 2, |r, c| x_rows[r][c]);
    let row_buf = mat_to_row_major(x_mat.as_ref());
    let x_row = mat_ref_row_major(&row_buf, x_rows.len(), 2).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "recurrent_and_mcf_coverage",
        warmup,
        iters,
        || {
            let ag = RecurrentEventModel::fit(
                black_box(x_mat.as_ref()),
                &sids,
                &start,
                &stop,
                &ev,
                &RecurrentConfig::new(RecurrentMethod::AndersenGill),
            )
            .map_err(|e| e.to_string())?;
            let ag_row = RecurrentEventModel::fit(
                black_box(x_row),
                &sids,
                &start,
                &stop,
                &ev,
                &RecurrentConfig::new(RecurrentMethod::AndersenGill),
            )
            .map_err(|e| e.to_string())?;
            let pwp_tt = RecurrentEventModel::fit(
                black_box(x_mat.as_ref()),
                &sids,
                &start,
                &stop,
                &ev,
                &RecurrentConfig::new(RecurrentMethod::PwpTotalTime).with_max_order(Some(3)),
            )
            .map_err(|e| e.to_string())?;
            let pwp_gt = RecurrentEventModel::fit(
                black_box(x_mat.as_ref()),
                &sids,
                &start,
                &stop,
                &ev,
                &RecurrentConfig::new(RecurrentMethod::PwpGapTime).with_max_order(Some(3)),
            )
            .map_err(|e| e.to_string())?;
            let wlw = RecurrentEventModel::fit(
                black_box(x_mat.as_ref()),
                &sids,
                &start,
                &stop,
                &ev,
                &RecurrentConfig::new(RecurrentMethod::WlwMarginal).with_max_order(Some(3)),
            )
            .map_err(|e| e.to_string())?;
            let na =
                mcf_nelson_aalen(&sids, &start, &stop, &ev, 0.05).map_err(|e| e.to_string())?;
            let gl =
                mcf_ghosh_lin(&followups, &deaths, &rec_lists, 0.05).map_err(|e| e.to_string())?;
            let diff = (ag.coefficients[0] - ag_row.coefficients[0]).abs();
            if !pwp_tt.converged
                || !pwp_gt.converged
                || !wlw.converged
                || na.mcf.is_empty()
                || gl.mcf.is_empty()
                || diff > 1e-12
            {
                return Err(format!(
                    "recurrent_and_mcf_coverage failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 17] = [
        bench_kaplan_meier_rmst,
        bench_cox_ph_efron,
        bench_cox_ph_col_major,
        bench_cox_ph_row_major,
        bench_cox_ph_weighted_col_major,
        bench_cox_ph_weighted_row_major,
        bench_aft_weibull_mle,
        bench_concordance_index_nlogn,
        bench_fine_gray_competing_risks,
        bench_rsf_logrank_n5k_t100_col_major,
        bench_rsf_logrank_n5k_t100_row_major,
        bench_coxnet_path50_n5k_p50_col_major,
        bench_coxnet_path50_n5k_p50_row_major,
        bench_wave_c4_survival_coverage,
        bench_multistate_aj_and_cox_col_major,
        bench_multistate_aj_and_cox_row_major,
        bench_recurrent_and_mcf_coverage,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
