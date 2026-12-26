use std::f64::consts::PI;
use std::hint::black_box;

use so_core::SoRng;
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_tsa::{
    ArimaConfig, ArimaModel, ArimaOrder, CscvConfig, CscvMetric, GarchConfig, GarchModel,
    SeasonalOrder, StateInit, StateSpaceSpec, StlConfig, VarModel, VarTrend, cscv_overfitting_test,
    kalman_filter, kalman_smoother, stl_decompose,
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

pub(crate) fn run(cfg: &RunConfig) -> Result<Vec<BenchCaseResult>, String> {
    type CaseFn = fn(&RunConfig) -> Result<Option<BenchCaseResult>, String>;
    let cases: [CaseFn; 9] = [
        bench_kalman_filter_smoother,
        bench_arima_101_mle,
        bench_garch_11_mle,
        bench_var_p4_oirf,
        bench_var_p4_col_major,
        bench_var_p4_row_major,
        bench_stl_decompose_seasonal,
        bench_cscv_studentized_col_major,
        bench_cscv_studentized_row_major,
    ];
    let mut results = Vec::with_capacity(cases.len());
    for func in cases {
        if let Some(res) = func(cfg)? {
            results.push(res);
        }
    }
    Ok(results)
}
