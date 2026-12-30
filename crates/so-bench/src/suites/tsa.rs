use std::f64::consts::PI;
use std::hint::black_box;

use so_core::{Alternative, ConfigBuilder, SoRng};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_tsa::{
    ArdlCase, ArdlConfig, ArdlModel, ArimaConfig, ArimaModel, ArimaOrder, BatchModelSpec,
    BocpdModel, CpdCost, CpdPenalty, CscvConfig, CscvMetric, DfmMqConfig, DmLoss, DynamicFactorMq,
    ForecastRunner, ForecastRunnerConfig, GarchConfig, GarchModel, HawkesConfig, HawkesDecaySpec,
    HawkesProcess, HierarchyMatrix, HmmConfig, HmmEmission, HmmModel, MidasConfig, MidasModel,
    MidasWeight, MinTraceMethod, PanelSeries, ReconcileMethod, SeasonalOrder, StateInit,
    StateSpaceSpec, StlConfig, VarModel, VarTrend, binseg_detect, bocpd_detect, clark_west_test,
    cscv_overfitting_test, diebold_mariano_test, es_acerbi_szekely_test, es_mcneil_frey_test,
    kalman_filter, kalman_smoother, kernel_cpd_detect, pelt_detect, politis_white_block_length,
    reconcile_forecasts, reconcile_permbu, seasonal_naive_forecast, stl_decompose,
    var_christoffersen_test, var_kupiec_test,
};

use crate::harness::{BenchCaseResult, RunConfig, run_case};

const CRATE_NAME: &str = "so-tsa";
const BENCH_NAME: &str = "tsa_hot";

fn mat_to_col_major(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

fn make_var_data(t_len: usize, k: usize, seed: u64) -> (Mat<f64>, f64) {
    let mut rng = SoRng::seed(seed);
    let mut y = Mat::<f64>::zeros(t_len, k);
    let a1_diag = 0.55_f64;
    let a2_diag = -0.15_f64;
    for t in 2..t_len {
        for j in 0..k {
            let cross = 0.08 * y[(t - 1, (j + 1) % k)];
            y[(t, j)] =
                a1_diag * y[(t - 1, j)] + a2_diag * y[(t - 2, j)] + cross + rng.standard_normal();
        }
    }
    (y, a1_diag)
}

fn bench_kalman_filter_smoother(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (t_len, state_dim) = if cfg.quick { (400, 4) } else { (1_600, 8) };
    let mut rng = SoRng::seed(101);
    let y = Mat::from_fn(t_len, 1, |_, _| rng.standard_normal());
    let z = Mat::from_fn(1, state_dim, |_, _| 1.0 / (state_dim as f64));
    let t_mat = Mat::from_fn(state_dim, state_dim, |i, j| if i == j { 0.7 } else { 0.0 });
    let r = Mat::from_fn(state_dim, state_dim, |i, j| if i == j { 1.0 } else { 0.0 });
    let q = Mat::from_fn(state_dim, state_dim, |i, j| if i == j { 0.25 } else { 0.0 });
    let h = Mat::from_fn(1, 1, |_, _| 0.5);
    let spec = StateSpaceSpec::time_invariant(z, t_mat, r, q, h, StateInit::Stationary);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "kalman_filter_smoother",
        warmup,
        iters,
        || {
            let filt = kalman_filter(black_box(y.as_ref()), &spec).map_err(|e| e.to_string())?;
            let smooth =
                kalman_smoother(black_box(y.as_ref()), &spec).map_err(|e| e.to_string())?;

            // Exact boundary identity: final smoothed state equals final filtered state a_{T|T}.
            let last_f = &filt.filtered_states[t_len - 1];
            let last_s = &smooth.smoothed_states[t_len - 1];
            let max_err = last_f
                .iter()
                .zip(last_s.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let ll_diff = (filt.log_likelihood - smooth.filter.log_likelihood).abs();
            let err = max_err.max(ll_diff);
            if !filt.log_likelihood.is_finite() || !err.is_finite() || err > 1e-10 {
                return Err(format!(
                    "kalman_filter_smoother identity failed: err={err:.3e}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_arima_101_mle(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let t_len = if cfg.quick { 300 } else { 1_000 };
    let mut rng = SoRng::seed(202);
    let phi_true = 0.65_f64;
    let theta_true = 0.30_f64;
    let mut y = vec![0.0_f64; t_len];
    let mut prev_e = 0.0_f64;
    let mut prev_y = 0.0_f64;
    for yt in &mut y {
        let e = rng.standard_normal();
        let cur = phi_true * prev_y + e + theta_true * prev_e;
        *yt = 1.5 + cur;
        prev_y = cur;
        prev_e = e;
    }
    let arima_cfg = ArimaConfig {
        compute_se: false,
        max_iter: 150,
        ..ArimaConfig::default()
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "arima_101_mle",
        warmup,
        iters,
        || {
            let fit = ArimaModel::fit(
                black_box(&y),
                ArimaOrder::new(1, 0, 1),
                SeasonalOrder::none(),
                None,
                &arima_cfg,
            )
            .map_err(|e| e.to_string())?;
            let phi_err = (fit.ar_coefs[0] - phi_true).abs();
            let theta_err = (fit.ma_coefs[0] - theta_true).abs();
            let max_err = phi_err.max(theta_err);
            if !fit.log_likelihood.is_finite() || !max_err.is_finite() || max_err > 0.35 {
                return Err(format!(
                    "arima_101_mle accuracy failed: phi={}, theta={}, err={max_err:.3e}",
                    fit.ar_coefs[0], fit.ma_coefs[0]
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_garch_11_mle(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let t_len = if cfg.quick { 500 } else { 2_500 };
    let mut rng = SoRng::seed(303);
    let omega = 0.05_f64;
    let alpha = 0.08_f64;
    let beta = 0.84_f64;
    let mut h = omega / (1.0 - alpha - beta);
    let mut returns = Vec::with_capacity(t_len);
    for _ in 0..t_len {
        let eps = h.sqrt() * rng.standard_normal();
        returns.push(0.02 + eps);
        h = omega + alpha * eps * eps + beta * h;
    }
    let garch_cfg = GarchConfig::default();
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "garch_11_mle",
        warmup,
        iters,
        || {
            let fit =
                GarchModel::fit(black_box(&returns), &garch_cfg).map_err(|e| e.to_string())?;
            let persistence = fit.vol_params[1] + fit.vol_params[2];
            let err = (persistence - (alpha + beta)).abs();
            if !fit.log_likelihood.is_finite()
                || !persistence.is_finite()
                || !(0.0..1.0).contains(&persistence)
                || err > 0.3
            {
                return Err(format!(
                    "garch_11_mle accuracy failed: persistence={persistence}, err={err:.3e}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_var_p4_oirf(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (t_len, k) = if cfg.quick { (600, 4) } else { (2_500, 5) };
    let lags = 4_usize;
    let (y, a1_diag) = make_var_data(t_len, k, 404);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "var_p4_oirf",
        warmup,
        iters,
        || {
            let fit = VarModel::fit(black_box(y.as_ref()), lags, VarTrend::Const)
                .map_err(|e| e.to_string())?;
            let irf = fit.oirf(12, None).map_err(|e| e.to_string())?;
            let a1 = &fit.coefs_ar[0];
            let max_err = (0..k)
                .map(|j| (a1[(j, j)] - a1_diag).abs())
                .fold(0.0_f64, f64::max);
            if !fit.is_stable || irf.responses.len() != 13 || !max_err.is_finite() || max_err > 0.25
            {
                return Err(format!(
                    "var_p4_oirf accuracy failed: stable={}, max_err={max_err:.3e}",
                    fit.is_stable
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_var_p4_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (t_len, k) = if cfg.quick { (600, 4) } else { (2_500, 5) };
    let lags = 4_usize;
    let (y_mat, a1_diag) = make_var_data(t_len, k, 404);
    let y_col_buf = mat_to_col_major(y_mat.as_ref());
    let y_col = mat_ref_col_major(&y_col_buf, t_len, k).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "var_p4_col_major",
        warmup,
        iters,
        || {
            let fit = VarModel::fit(black_box(y_col), lags, VarTrend::Const)
                .map_err(|e| e.to_string())?;
            let a1 = &fit.coefs_ar[0];
            let max_err = (0..k)
                .map(|j| (a1[(j, j)] - a1_diag).abs())
                .fold(0.0_f64, f64::max);
            if !fit.is_stable || !max_err.is_finite() || max_err > 0.25 {
                return Err(format!(
                    "var_p4_col_major accuracy failed: stable={}, max_err={max_err:.3e}",
                    fit.is_stable
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn bench_var_p4_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (t_len, k) = if cfg.quick { (600, 4) } else { (2_500, 5) };
    let lags = 4_usize;
    let (y_mat, _) = make_var_data(t_len, k, 404);
    let y_row_buf = mat_to_row_major(y_mat.as_ref());
    let y_row = mat_ref_row_major(&y_row_buf, t_len, k).map_err(|e| e.to_string())?;
    let ref_fit =
        VarModel::fit(y_mat.as_ref(), lags, VarTrend::Const).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "var_p4_row_major",
        warmup,
        iters,
        || {
            let fit = VarModel::fit(black_box(y_row), lags, VarTrend::Const)
                .map_err(|e| e.to_string())?;
            let mut layout_diff = (fit.log_likelihood - ref_fit.log_likelihood).abs();
            for j in 0..fit.coef_matrix.ncols() {
                for i in 0..fit.coef_matrix.nrows() {
                    layout_diff = layout_diff
                        .max((fit.coef_matrix[(i, j)] - ref_fit.coef_matrix[(i, j)]).abs());
                }
            }
            for j in 0..fit.sigma.ncols() {
                for i in 0..fit.sigma.nrows() {
                    layout_diff =
                        layout_diff.max((fit.sigma[(i, j)] - ref_fit.sigma[(i, j)]).abs());
                }
            }
            if !fit.is_stable || !layout_diff.is_finite() || layout_diff > 1e-10 {
                return Err(format!(
                    "var_p4_row_major layout parity failed: stable={}, diff={layout_diff:.3e}",
                    fit.is_stable
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

fn bench_stl_decompose_seasonal(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let t_len = if cfg.quick { 240 } else { 1_200 };
    let period = 12_usize;
    let mut rng = SoRng::seed(505);
    let y: Vec<f64> = (0..t_len)
        .map(|t| {
            let tf = t as f64;
            10.0 + 0.05 * tf
                + 2.5 * (2.0 * PI * tf / (period as f64)).sin()
                + 0.3 * rng.standard_normal()
        })
        .collect();
    let stl_cfg = StlConfig::new(period);
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "stl_decompose_seasonal",
        warmup,
        iters,
        || {
            let res = stl_decompose(black_box(&y), &stl_cfg).map_err(|e| e.to_string())?;
            let max_err = (0..t_len)
                .map(|t| ((res.trend[t] + res.seasonal[t] + res.resid[t]) - y[t]).abs())
                .fold(0.0_f64, f64::max);
            if !max_err.is_finite() || max_err > 1e-10 {
                return Err(format!(
                    "stl_decompose_seasonal identity failed: max_err={max_err:.3e}"
                ));
            }
            Ok(Some(max_err))
        },
    )
}

fn make_cscv_scores(t_len: usize, n_models: usize, seed: u64) -> Mat<f64> {
    let mut rng = SoRng::seed(seed);
    Mat::from_fn(t_len, n_models, |_, j| {
        let z = rng.standard_normal();
        if j == 0 { 1.25 + z } else { z }
    })
}

fn bench_cscv_studentized_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (t_len, n_models, n_blocks, expected_c) = if cfg.quick {
        (504, 32, 12, 924)
    } else {
        (1_024, 64, 16, 12_870)
    };
    let scores_mat = make_cscv_scores(t_len, n_models, 606);
    let scores_col_buf = mat_to_col_major(scores_mat.as_ref());
    let scores_col =
        mat_ref_col_major(&scores_col_buf, t_len, n_models).map_err(|e| e.to_string())?;
    let cscv_cfg = CscvConfig {
        n_blocks,
        metric: CscvMetric::studentized(),
        max_combinations: None,
        oos_threshold: 0.0,
        seed: 42,
    };
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "cscv_studentized_col_major",
        warmup,
        iters,
        || {
            let res = cscv_overfitting_test(black_box(scores_col), &cscv_cfg)
                .map_err(|e| e.to_string())?;
            if res.n_combinations != expected_c
                || !res.p_overfit.is_finite()
                || !res.logit_median.is_finite()
                || res.p_overfit > 0.01
            {
                return Err(format!(
                    "cscv_studentized_col_major accuracy failed: c={}, p_overfit={}",
                    res.n_combinations, res.p_overfit
                ));
            }
            Ok(Some(res.p_overfit))
        },
    )
}

fn bench_cscv_studentized_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (t_len, n_models, n_blocks) = if cfg.quick {
        (504, 32, 12)
    } else {
        (1_024, 64, 16)
    };
    let scores_mat = make_cscv_scores(t_len, n_models, 606);
    let scores_row_buf = mat_to_row_major(scores_mat.as_ref());
    let scores_row =
        mat_ref_row_major(&scores_row_buf, t_len, n_models).map_err(|e| e.to_string())?;
    let cscv_cfg = CscvConfig {
        n_blocks,
        metric: CscvMetric::studentized(),
        max_combinations: None,
        oos_threshold: 0.0,
        seed: 42,
    };
    let ref_res =
        cscv_overfitting_test(scores_mat.as_ref(), &cscv_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "cscv_studentized_row_major",
        warmup,
        iters,
        || {
            let res = cscv_overfitting_test(black_box(scores_row), &cscv_cfg)
                .map_err(|e| e.to_string())?;
            let mut layout_diff = (res.p_overfit - ref_res.p_overfit)
                .abs()
                .max((res.logit_mean - ref_res.logit_mean).abs())
                .max((res.logit_std - ref_res.logit_std).abs())
                .max((res.degradation_slope - ref_res.degradation_slope).abs())
                .max((res.degradation_intercept - ref_res.degradation_intercept).abs());
            for (&a, &b) in res.logits.iter().zip(ref_res.logits.iter()) {
                layout_diff = layout_diff.max((a - b).abs());
            }
            if !layout_diff.is_finite() || layout_diff > 1e-14 {
                return Err(format!(
                    "cscv_studentized_row_major layout parity failed: diff={layout_diff:.3e}"
                ));
            }
            Ok(Some(layout_diff))
        },
    )
}

fn bench_batch_forecast_1000_series(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n_series = if cfg.quick { 120 } else { 1_000 };
    let t_len = 48usize;
    let mut rng = SoRng::seed(707);
    let mut panel = Vec::with_capacity(n_series);
    for idx in 0..n_series {
        let ds: Vec<f64> = (0..t_len).map(|t| t as f64).collect();
        let mut y = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let v = if (t + idx) % 4 == 0 {
                5.0 + 2.0 * rng.next_f64()
            } else {
                0.0
            };
            y.push(v);
        }
        panel.push(PanelSeries::new(format!("s_{idx:04}"), ds, y).map_err(|e| e.to_string())?);
    }
    let runner_cfg = ForecastRunnerConfig::builder()
        .add_model(BatchModelSpec::CrostonSba { alpha: 0.1 })
        .add_model(BatchModelSpec::Adida)
        .add_model(BatchModelSpec::SeasonalNaive { period: 4 })
        .with_horizon(6)
        .with_alpha(0.05)
        .build()
        .map_err(|e| e.to_string())?;
    let runner = ForecastRunner::new(runner_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "batch_forecast_1000_series",
        warmup,
        iters,
        || {
            let out = runner
                .forecast_panel(black_box(&panel))
                .map_err(|e| e.to_string())?;
            if out.series.len() != n_series
                || out.series[0].unique_id != "s_0000"
                || out.series[n_series - 1].unique_id != format!("s_{:04}", n_series - 1)
            {
                return Err("batch_forecast_1000_series deterministic order mismatch".to_owned());
            }
            let all_finite = out.series.iter().all(|s| {
                s.forecasts
                    .iter()
                    .all(|f| f.mean.iter().all(|v| v.is_finite()))
            });
            if !all_finite {
                return Err("batch_forecast_1000_series produced non-finite forecast".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn bench_mintrace_shrink_reconcile(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (n_groups, per_group, t_len, h) = if cfg.quick {
        (4, 4, 120, 6)
    } else {
        (8, 8, 250, 12)
    };
    let n_bot = n_groups * per_group;
    let n_up = 1 + n_groups;
    let n_all = n_up + n_bot;
    let s_up = Mat::from_fn(n_up, n_bot, |r, c| {
        if r == 0 || c / per_group == r - 1 {
            1.0
        } else {
            0.0
        }
    });
    let hier = HierarchyMatrix::from_upper(s_up.as_ref()).map_err(|e| e.to_string())?;
    let mut rng = SoRng::seed(808);
    let base_mat = Mat::from_fn(n_all, h, |r, j| {
        10.0 + 0.5 * (r as f64) + 0.2 * (j as f64) + rng.standard_normal()
    });
    let resid_mat = Mat::from_fn(t_len, n_all, |t, r| {
        0.3 * ((t as f64) * 0.05).sin() + (0.5 + 0.01 * (r as f64)) * rng.standard_normal()
    });
    let base_col_buf = mat_to_col_major(base_mat.as_ref());
    let base_col = mat_ref_col_major(&base_col_buf, n_all, h).map_err(|e| e.to_string())?;
    let base_row_buf = mat_to_row_major(base_mat.as_ref());
    let base_row = mat_ref_row_major(&base_row_buf, n_all, h).map_err(|e| e.to_string())?;
    let res_col_buf = mat_to_col_major(resid_mat.as_ref());
    let res_col = mat_ref_col_major(&res_col_buf, t_len, n_all).map_err(|e| e.to_string())?;
    let res_row_buf = mat_to_row_major(resid_mat.as_ref());
    let res_row = mat_ref_row_major(&res_row_buf, t_len, n_all).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (2, 7) } else { (3, 11) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "mintrace_shrink_reconcile",
        warmup,
        iters,
        || {
            let rc = reconcile_forecasts(
                &hier,
                black_box(base_col),
                ReconcileMethod::MinTrace(MinTraceMethod::Shrink),
                Some(black_box(res_col)),
                None,
                None,
            )
            .map_err(|e| e.to_string())?;
            let rr = reconcile_forecasts(
                &hier,
                black_box(base_row),
                ReconcileMethod::MinTrace(MinTraceMethod::Shrink),
                Some(black_box(res_row)),
                None,
                None,
            )
            .map_err(|e| e.to_string())?;

            let mut diff = rc.coherence_error.max(rr.coherence_error);
            for j in 0..h {
                for i in 0..n_all {
                    diff = diff.max((rc.reconciled[(i, j)] - rr.reconciled[(i, j)]).abs());
                }
            }
            if !diff.is_finite() || diff > 1e-10 {
                return Err(format!("mintrace_shrink_reconcile failed: diff={diff:.3e}"));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_pelt_l2_n50k(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 10_000 } else { 50_000 };
    let n_breaks = 5usize;
    let step = n / n_breaks;
    let mut rng = SoRng::seed(909);
    let y_mat = Mat::from_fn(n, 1, |i, _| {
        let regime = (i / step) as f64;
        let mu = if (i / step).is_multiple_of(2) {
            3.5 * regime
        } else {
            -2.5 * regime
        };
        mu + 0.8 * rng.standard_normal()
    });
    let col_buf = mat_to_col_major(y_mat.as_ref());
    let y_col = mat_ref_col_major(&col_buf, n, 1).map_err(|e| e.to_string())?;
    let row_buf = mat_to_row_major(y_mat.as_ref());
    let y_row = mat_ref_row_major(&row_buf, n, 1).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "pelt_l2_n50k",
        warmup,
        iters,
        || {
            let rc = pelt_detect(black_box(y_col), CpdCost::L2, CpdPenalty::Bic, 50)
                .map_err(|e| e.to_string())?;
            let rr = pelt_detect(black_box(y_row), CpdCost::L2, CpdPenalty::Bic, 50)
                .map_err(|e| e.to_string())?;
            if rc.changepoints != rr.changepoints || rc.changepoints.len() < n_breaks - 1 {
                return Err(format!(
                    "pelt_l2_n50k mismatch: col={:?} row={:?}",
                    rc.changepoints, rr.changepoints
                ));
            }
            let diff = (rc.total_cost - rr.total_cost).abs();
            if !diff.is_finite() || diff > 1e-9 {
                return Err(format!("pelt_l2_n50k cost parity failed: diff={diff:.3e}"));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_dynamic_factor_mq_em(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let (t_len, n_m, n_q) = if cfg.quick { (72, 4, 2) } else { (144, 6, 3) };
    let n_all = n_m + n_q;
    let mut rng = SoRng::seed(1010);
    let mut f = vec![0.0_f64; t_len];
    for t in 1..t_len {
        f[t] = 0.7 * f[t - 1] + rng.standard_normal();
    }
    let y_mat = Mat::from_fn(t_len, n_all, |t, col| {
        if col < n_m {
            if t == t_len - 1 && col == n_m - 1 {
                f64::NAN
            } else {
                (0.7 + 0.1 * (col as f64)) * f[t] + 0.3 * rng.standard_normal()
            }
        } else if t >= 4 && (t + 1).is_multiple_of(3) {
            let mm = (f[t] + 2.0 * f[t - 1] + 3.0 * f[t - 2] + 2.0 * f[t - 3] + f[t - 4]) / 3.0;
            0.9 * mm + 0.25 * rng.standard_normal()
        } else {
            f64::NAN
        }
    });
    let col_buf = mat_to_col_major(y_mat.as_ref());
    let y_col = mat_ref_col_major(&col_buf, t_len, n_all).map_err(|e| e.to_string())?;
    let row_buf = mat_to_row_major(y_mat.as_ref());
    let y_row = mat_ref_row_major(&row_buf, t_len, n_all).map_err(|e| e.to_string())?;
    let mq_cfg = DfmMqConfig::builder()
        .with_n_factors(1)
        .with_factor_order(1)
        .with_frequencies(n_m, n_q)
        .with_max_iter(25)
        .build()
        .map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "dynamic_factor_mq_em",
        warmup,
        iters,
        || {
            let fc = DynamicFactorMq::fit(black_box(y_col), &mq_cfg).map_err(|e| e.to_string())?;
            let fr = DynamicFactorMq::fit(black_box(y_row), &mq_cfg).map_err(|e| e.to_string())?;
            let diff = (fc.log_likelihood - fr.log_likelihood).abs();
            if !fc.log_likelihood.is_finite() || !diff.is_finite() || diff > 1e-10 {
                return Err(format!(
                    "dynamic_factor_mq_em layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_changepoint_suite_binseg_kernel_bocpd(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let n = if cfg.quick { 240 } else { 600 };
    let mid = n / 2;
    let mut rng = SoRng::seed(1101);
    let y_vec: Vec<f64> = (0..n)
        .map(|i| (if i < mid { 0.0 } else { 5.0 }) + 0.5 * rng.standard_normal())
        .collect();
    let y_mat = Mat::from_fn(n, 1, |i, _| y_vec[i]);
    let col_buf = mat_to_col_major(y_mat.as_ref());
    let y_col = mat_ref_col_major(&col_buf, n, 1).map_err(|e| e.to_string())?;
    let row_buf = mat_to_row_major(y_mat.as_ref());
    let y_row = mat_ref_row_major(&row_buf, n, 1).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "changepoint_suite_binseg_kernel_bocpd",
        warmup,
        iters,
        || {
            let bs_c = binseg_detect(black_box(y_col), CpdCost::L2, CpdPenalty::Bic, 15, Some(5))
                .map_err(|e| e.to_string())?;
            let bs_r = binseg_detect(black_box(y_row), CpdCost::L2, CpdPenalty::Bic, 15, Some(5))
                .map_err(|e| e.to_string())?;
            let k_c = kernel_cpd_detect(
                black_box(y_col),
                None,
                CpdPenalty::Manual(12.0),
                15,
                200,
                48,
            )
            .map_err(|e| e.to_string())?;
            let bocpd = bocpd_detect(
                black_box(&y_vec),
                BocpdModel::NormalUnknownMeanVar {
                    mu0: 0.0,
                    kappa0: 0.1,
                    alpha0: 1.0,
                    beta0: 1.0,
                },
                1.0 / 100.0,
                1e-12,
                0.5,
            )
            .map_err(|e| e.to_string())?;
            if bs_c.changepoints != bs_r.changepoints
                || bs_c.changepoints.is_empty()
                || k_c.changepoints.is_empty()
                || bocpd.detected_changepoints.is_empty()
            {
                return Err("changepoint_suite_binseg_kernel_bocpd failed detection".to_owned());
            }
            Ok(Some((bs_c.total_cost - bs_r.total_cost).abs()))
        },
    )
}

fn bench_reconcile_permbu_and_seasonal_naive(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let m_draws = if cfg.quick { 80 } else { 200 };
    let s_upper = Mat::from_fn(3, 4, |r, c| match r {
        0 => 1.0,
        1 => {
            if c < 2 {
                1.0
            } else {
                0.0
            }
        }
        _ => {
            if c >= 2 {
                1.0
            } else {
                0.0
            }
        }
    });
    let hier = HierarchyMatrix::from_upper(s_upper.as_ref()).map_err(|e| e.to_string())?;
    let mut rng = SoRng::seed(1202);
    let resid = Mat::from_fn(m_draws, 7, |_, _| rng.standard_normal());
    let marg = Mat::from_fn(7, m_draws, |r, k| {
        10.0 + (r as f64) + 0.05 * ((k as f64) - 0.5 * (m_draws as f64))
    });
    let y_sn: Vec<f64> = (0..72)
        .map(|t| 5.0 + 2.0 * ((t % 12) as f64) + 0.1 * rng.standard_normal())
        .collect();
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 9) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "reconcile_permbu_and_seasonal_naive",
        warmup,
        iters,
        || {
            let p_res = reconcile_permbu(
                &hier,
                &[black_box(marg.as_ref())],
                black_box(resid.as_ref()),
                Some(42),
            )
            .map_err(|e| e.to_string())?;
            let sn = seasonal_naive_forecast(black_box(&y_sn), 12, 6, 0.05)
                .map_err(|e| e.to_string())?;
            let sn_err = (sn.mean[0] - y_sn[60]).abs();
            let err = p_res.coherence_error.max(sn_err);
            if !err.is_finite() || err > 1e-10 {
                return Err(format!(
                    "reconcile_permbu_and_seasonal_naive failed: err={err:.3e}"
                ));
            }
            Ok(Some(err))
        },
    )
}

fn bench_macro_fin_midas_ardl_and_risk_tests(
    cfg: &RunConfig,
) -> Result<Option<BenchCaseResult>, String> {
    let t_len = if cfg.quick { 140 } else { 260 };
    let mut rng = SoRng::seed(1303);
    let x_hf = Mat::from_fn(t_len, 6, |_, _| rng.standard_normal());
    let y_midas: Vec<f64> = (0..t_len)
        .map(|t| {
            1.0 + 2.0 * (0.5 * x_hf[(t, 0)] + 0.3 * x_hf[(t, 1)] + 0.2 * x_hf[(t, 2)])
                + 0.3 * rng.standard_normal()
        })
        .collect();
    let midas_cfg = MidasConfig::builder()
        .with_weight(MidasWeight::ExpAlmon { degree: 2 })
        .with_max_iter(60)
        .build()
        .map_err(|e| e.to_string())?;

    let mut x_coint = Mat::<f64>::zeros(t_len, 1);
    let mut y_coint = vec![0.0_f64; t_len];
    for t in 1..t_len {
        x_coint[(t, 0)] = x_coint[(t - 1, 0)] + rng.standard_normal();
        let ect = y_coint[t - 1] - (1.0 + 1.8 * x_coint[(t - 1, 0)]);
        y_coint[t] = y_coint[t - 1] - 0.4 * ect + 0.4 * rng.standard_normal();
    }
    let ardl_cfg = ArdlConfig::builder()
        .with_case(ArdlCase::CaseIII)
        .with_p(2)
        .with_q(vec![2])
        .build()
        .map_err(|e| e.to_string())?;

    let e1: Vec<f64> = (0..t_len).map(|_| 1.4 * rng.standard_normal()).collect();
    let e2: Vec<f64> = (0..t_len).map(|_| 0.7 * rng.standard_normal()).collect();
    let yh1 = vec![0.0_f64; t_len];
    let yh2: Vec<f64> = y_midas.iter().map(|&v| 0.7 * v).collect();
    let losses: Vec<f64> = (0..t_len).map(|_| rng.standard_normal()).collect();
    let var_5 = vec![1.644_853_626_951_472_2; t_len];
    let es_5 = vec![2.062_712_807_507_425_7; t_len];
    let (warmup, iters) = if cfg.quick { (1, 5) } else { (2, 7) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "macro_fin_midas_ardl_and_risk_tests",
        warmup,
        iters,
        || {
            let m_fit = MidasModel::fit(black_box(&y_midas), x_hf.as_ref(), None, &midas_cfg)
                .map_err(|e| e.to_string())?;
            let a_fit = ArdlModel::fit(black_box(&y_coint), x_coint.as_ref(), &ardl_cfg)
                .map_err(|e| e.to_string())?;
            let pw = politis_white_block_length(black_box(&y_coint)).map_err(|e| e.to_string())?;
            let dm = diebold_mariano_test(
                black_box(&e1),
                black_box(&e2),
                1,
                DmLoss::Squared,
                true,
                false,
                Alternative::Greater,
            )
            .map_err(|e| e.to_string())?;
            let cw =
                clark_west_test(black_box(&y_midas), &yh1, &yh2, 1).map_err(|e| e.to_string())?;
            let kup =
                var_kupiec_test(black_box(&losses), &var_5, 0.05).map_err(|e| e.to_string())?;
            let chr = var_christoffersen_test(black_box(&losses), &var_5, 0.05)
                .map_err(|e| e.to_string())?;
            let mf = es_mcneil_frey_test(black_box(&losses), &var_5, &es_5, None, 0, 7)
                .map_err(|e| e.to_string())?;
            let as_res = es_acerbi_szekely_test(black_box(&losses), &var_5, &es_5, 0.05, None)
                .map_err(|e| e.to_string())?;

            if !m_fit.log_likelihood.is_finite()
                || !a_fit.bounds_test.f_stat.is_finite()
                || !pw.stationary_block_length.is_finite()
                || !dm.statistic.is_finite()
                || !cw.statistic.is_finite()
                || !kup.lr_uc.is_finite()
                || !chr.lr_cc.is_finite()
                || !mf.statistic.is_finite()
                || !as_res.z2.is_finite()
            {
                return Err("macro_fin_midas_ardl_and_risk_tests non-finite output".to_owned());
            }
            Ok(Some(0.0))
        },
    )
}

fn make_hmm_data(t_len: usize, seed: u64) -> Mat<f64> {
    let mut rng = SoRng::seed(seed);
    let mut state = 0usize;
    let mut y = Mat::<f64>::zeros(t_len, 2);
    for t in 0..t_len {
        if t > 0 && rng.next_f64() < 0.08 {
            state = 1 - state;
        }
        let mu = if state == 0 { -2.0 } else { 2.0 };
        let z0 = rng.standard_normal();
        let z1 = rng.standard_normal();
        y[(t, 0)] = mu + 0.7 * z0;
        y[(t, 1)] = 0.8 * mu + 0.3 * z0 + 0.6 * z1;
    }
    y
}

fn bench_hmm_gaussian_full_col_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let t_len = if cfg.quick { 400 } else { 1_500 };
    let y_mat = make_hmm_data(t_len, 1404);
    let col_buf = mat_to_col_major(y_mat.as_ref());
    let y_col = mat_ref_col_major(&col_buf, t_len, 2).map_err(|e| e.to_string())?;
    let hmm_cfg = HmmConfig::new(2, HmmEmission::GaussianFull { dim: 2 })
        .with_n_init(2)
        .with_max_iter(80)
        .with_tol(1e-6)
        .with_seed(42);
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "hmm_gaussian_full_col_major",
        warmup,
        iters,
        || {
            let fit = HmmModel::fit(black_box(y_col), &hmm_cfg).map_err(|e| e.to_string())?;
            let path = fit.predict(black_box(y_col)).map_err(|e| e.to_string())?;
            let proba = fit
                .predict_proba(black_box(y_col))
                .map_err(|e| e.to_string())?;
            let scored = fit.score(black_box(y_col)).map_err(|e| e.to_string())?;
            let diff = (scored - fit.log_likelihood).abs();
            if !fit.log_likelihood.is_finite()
                || path.len() != t_len
                || proba.nrows() != t_len
                || diff > 1e-9
            {
                return Err(format!(
                    "hmm_gaussian_full_col_major failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_hmm_gaussian_full_row_major(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let t_len = if cfg.quick { 400 } else { 1_500 };
    let y_mat = make_hmm_data(t_len, 1404);
    let row_buf = mat_to_row_major(y_mat.as_ref());
    let y_row = mat_ref_row_major(&row_buf, t_len, 2).map_err(|e| e.to_string())?;
    let hmm_cfg = HmmConfig::new(2, HmmEmission::GaussianFull { dim: 2 })
        .with_n_init(2)
        .with_max_iter(80)
        .with_tol(1e-6)
        .with_seed(42);
    let ref_fit = HmmModel::fit(y_mat.as_ref(), &hmm_cfg).map_err(|e| e.to_string())?;
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "hmm_gaussian_full_row_major",
        warmup,
        iters,
        || {
            let fit = HmmModel::fit(black_box(y_row), &hmm_cfg).map_err(|e| e.to_string())?;
            let cat = HmmModel::fit_concatenated(
                black_box(y_row),
                &[t_len / 2, t_len - t_len / 2],
                &hmm_cfg,
            )
            .map_err(|e| e.to_string())?;
            let diff = (fit.log_likelihood - ref_fit.log_likelihood).abs();
            if !diff.is_finite() || diff > 1e-10 || !cat.log_likelihood.is_finite() {
                return Err(format!(
                    "hmm_gaussian_full_row_major layout parity failed: diff={diff:.3e}"
                ));
            }
            Ok(Some(diff))
        },
    )
}

fn bench_hawkes_mle_and_ogata_ks(cfg: &RunConfig) -> Result<Option<BenchCaseResult>, String> {
    let horizon = if cfg.quick { 400.0 } else { 1_200.0 };
    let mu_true = [0.6, 0.5];
    let alpha_true = vec![Mat::from_fn(2, 2, |i, j| if i == j { 0.7 } else { 0.2 })];
    let beta_true = [1.8];
    let sim = HawkesProcess::simulate(&mu_true, &alpha_true, &beta_true, horizon, 25_000, 1505)
        .map_err(|e| e.to_string())?;
    let uni_times: Vec<f64> = sim
        .times
        .iter()
        .zip(sim.dims.iter())
        .filter_map(|(&t, &d)| (d == 0).then_some(t))
        .collect();
    let h_cfg_uni = HawkesConfig::default().with_n_restarts(2).with_seed(17);
    let h_cfg_bi = HawkesConfig::default()
        .with_decay(HawkesDecaySpec::Fixed(vec![1.8]))
        .with_n_restarts(2)
        .with_seed(17);
    let (warmup, iters) = if cfg.quick { (1, 3) } else { (1, 5) };

    run_case(
        cfg,
        CRATE_NAME,
        BENCH_NAME,
        "hawkes_mle_and_ogata_ks",
        warmup,
        iters,
        || {
            let uni =
                HawkesProcess::fit_univariate(black_box(&uni_times), Some(sim.t_end), &h_cfg_uni)
                    .map_err(|e| e.to_string())?;
            let bi = HawkesProcess::fit(
                black_box(&sim.times),
                black_box(&sim.dims),
                2,
                Some(sim.t_end),
                &h_cfg_bi,
            )
            .map_err(|e| e.to_string())?;
            let gof = bi
                .ks_goodness_of_fit(&sim.times, &sim.dims)
                .map_err(|e| e.to_string())?;
            let (ll_chk, _, _, _) = HawkesProcess::log_likelihood_and_grad(
                &sim.times,
                &sim.dims,
                sim.t_end,
                &bi.baseline,
                &bi.alpha,
                &bi.beta,
            )
            .map_err(|e| e.to_string())?;
            let err = (ll_chk - bi.log_likelihood).abs();
            if !uni.log_likelihood.is_finite()
                || !bi.is_stable
                || !gof.pooled.p_value.is_finite()
                || err > 1e-10
            {
                return Err(format!("hawkes_mle_and_ogata_ks failed: err={err:.3e}"));
            }
            Ok(Some(err))
        },
    )
}

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 19] = [
        bench_kalman_filter_smoother,
        bench_arima_101_mle,
        bench_garch_11_mle,
        bench_var_p4_oirf,
        bench_var_p4_col_major,
        bench_var_p4_row_major,
        bench_stl_decompose_seasonal,
        bench_cscv_studentized_col_major,
        bench_cscv_studentized_row_major,
        bench_batch_forecast_1000_series,
        bench_mintrace_shrink_reconcile,
        bench_pelt_l2_n50k,
        bench_dynamic_factor_mq_em,
        bench_changepoint_suite_binseg_kernel_bocpd,
        bench_reconcile_permbu_and_seasonal_naive,
        bench_macro_fin_midas_ardl_and_risk_tests,
        bench_hmm_gaussian_full_col_major,
        bench_hmm_gaussian_full_row_major,
        bench_hawkes_mle_and_ogata_ks,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
