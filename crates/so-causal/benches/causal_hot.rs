#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    reason = "benchmark binary does not import every crate dependency"
)]
#![allow(
    clippy::print_stdout,
    reason = "benchmark binary outputs timing tables and JSON"
)]
#![allow(
    clippy::print_stderr,
    reason = "benchmark binary reports CLI or runtime errors"
)]

use std::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;

use so_causal::{
    AipwConfig, AipwEstimator, CausalGraph, DmlConfig, DmlIrm, DmlPlr, EValueScale,
    IdentificationMethod, IdentificationResult, IrmScore, LinearDml, LinearDmlConfig, PlrScore,
    e_value, placebo_treatment_refuter,
};
use so_core::{SoRng, VcovKind};
use so_learners::{GbdtConfig, HistGbdtRegressorFactory, PenalizedLogitLearner, RidgeLearner};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

const CRATE_NAME: &str = "so-causal";
const BENCH_NAME: &str = "causal_hot";

struct Cli {
    quick: bool,
    json: bool,
    filter: Option<String>,
    show_help: bool,
}

struct BenchStats {
    name: &'static str,
    iters: usize,
    median_us: f64,
    iqr_us: f64,
    min_us: f64,
    max_abs_err: Option<f64>,
}

fn configured_threads() -> usize {
    std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
        })
}

fn parse_cli() -> Result<Cli, String> {
    let mut cli = Cli {
        quick: false,
        json: false,
        filter: None,
        show_help: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bench" => {}
            "--quick" => cli.quick = true,
            "--json" => cli.json = true,
            "-h" | "--help" => cli.show_help = true,
            "--filter" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value for --filter".to_owned())?;
                cli.filter = Some(value);
            }
            _ => {
                if let Some(value) = arg.strip_prefix("--filter=") {
                    cli.filter = Some(value.to_owned());
                } else {
                    return Err(format!("unknown argument: {arg}"));
                }
            }
        }
    }
    Ok(cli)
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn run_case<F>(
    name: &'static str,
    warmup: usize,
    iters: usize,
    inner_reps: usize,
    mut f: F,
) -> Result<BenchStats, String>
where
    F: FnMut() -> Result<Option<f64>, String>,
{
    let reps = inner_reps.max(1);
    for _ in 0..warmup {
        let _ = black_box(f()?);
    }

    let mut samples = Vec::with_capacity(iters.max(1));
    let mut worst_err: Option<f64> = None;
    for _ in 0..iters.max(1) {
        let start = Instant::now();
        let mut iter_err: Option<f64> = None;
        for _ in 0..reps {
            let err = f()?;
            if let Some(e) = err {
                if !e.is_finite() {
                    return Err(format!("{name}: non-finite accuracy error {e}"));
                }
                iter_err = Some(iter_err.map_or(e, |prev| prev.max(e)));
            }
            black_box(iter_err);
        }
        let elapsed_us = (start.elapsed().as_secs_f64() * 1e6) / (reps as f64);
        samples.push(elapsed_us);
        if let Some(e) = iter_err {
            worst_err = Some(worst_err.map_or(e, |prev| prev.max(e)));
        }
    }

    samples.sort_by(f64::total_cmp);
    let min_us = samples[0];
    let median_us = percentile_sorted(&samples, 0.50);
    let q1 = percentile_sorted(&samples, 0.25);
    let q3 = percentile_sorted(&samples, 0.75);
    let iqr_us = (q3 - q1).max(0.0);

    Ok(BenchStats {
        name,
        iters: samples.len(),
        median_us,
        iqr_us,
        min_us,
        max_abs_err: worst_err,
    })
}

fn emit_result(stats: &BenchStats, threads: usize, json: bool) -> Result<(), String> {
    if !stats.median_us.is_finite() || !stats.iqr_us.is_finite() || !stats.min_us.is_finite() {
        return Err(format!("{}: non-finite timing statistic", stats.name));
    }
    if json {
        let err_json = match stats.max_abs_err {
            Some(v) if v.is_finite() => format!("{v:.6e}"),
            Some(v) => return Err(format!("{}: non-finite max_abs_err {v}", stats.name)),
            None => "null".to_owned(),
        };
        println!(
            "BENCH_JSON:{{\"crate\":\"{CRATE_NAME}\",\"bench\":\"{BENCH_NAME}\",\"name\":\"{}\",\"iters\":{},\"median_us\":{:.3},\"iqr_us\":{:.3},\"min_us\":{:.3},\"max_abs_err\":{err_json},\"threads\":{threads}}}",
            stats.name, stats.iters, stats.median_us, stats.iqr_us, stats.min_us
        );
    } else {
        let err_str = match stats.max_abs_err {
            Some(v) => format!("{v:.3e}"),
            None => "-".to_owned(),
        };
        println!(
            "{:<30} iters={:<3} median={:>10.2} us  iqr={:>9.2} us  min={:>10.2} us  max_abs_err={}",
            stats.name, stats.iters, stats.median_us, stats.iqr_us, stats.min_us, err_str
        );
    }
    Ok(())
}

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

fn bench_dml_plr_ridge_5fold_n5k(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (1_500, 15) } else { (5_000, 20) };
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
    let cfg = DmlConfig {
        n_folds: 5,
        n_rep: 1,
        seed: 42,
        ..DmlConfig::default()
    };
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("dml_plr_ridge_5fold_n5k", warmup, iters, reps, || {
        let res = DmlPlr::fit(
            black_box(&y),
            black_box(d_mat.as_ref()),
            black_box(x_col),
            &ml_l,
            &ml_m,
            PlrScore::PartiallingOut,
            &cfg,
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
    })
}

fn bench_dml_plr_ridge_5fold_row_major(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (1_500, 15) } else { (5_000, 20) };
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
    let cfg = DmlConfig {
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
        &cfg,
    )
    .map_err(|e| e.to_string())?;
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("dml_plr_ridge_5fold_row_major", warmup, iters, reps, || {
        let res = DmlPlr::fit(
            black_box(&y),
            black_box(d_mat.as_ref()),
            black_box(x_row),
            &ml_l,
            &ml_m,
            PlrScore::PartiallingOut,
            &cfg,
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
    })
}

fn bench_dml_plr_gbdt_5fold_n2k(quick: bool) -> Result<BenchStats, String> {
    let (n, p, n_est) = if quick {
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
    let cfg = DmlConfig {
        n_folds: 5,
        n_rep: 1,
        seed: 42,
        ..DmlConfig::default()
    };
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 7, 1) };

    run_case("dml_plr_gbdt_5fold_n2k", warmup, iters, reps, || {
        let res = DmlPlr::fit(
            black_box(&y),
            black_box(d_mat.as_ref()),
            black_box(x.as_ref()),
            &gbdt,
            &gbdt,
            PlrScore::PartiallingOut,
            &cfg,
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
    })
}

fn bench_dml_irm_5fold_n2k(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (800, 10) } else { (2_000, 12) };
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
    let cfg = DmlConfig {
        n_folds: 5,
        n_rep: 1,
        seed: 42,
        ..DmlConfig::default()
    };
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 9, 1) };

    run_case("dml_irm_5fold_n2k", warmup, iters, reps, || {
        let res = DmlIrm::fit(
            black_box(&y),
            black_box(&d),
            black_box(x.as_ref()),
            &ml_g,
            &ml_m,
            IrmScore::Ate,
            &cfg,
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
    })
}

fn bench_linear_dml_5fold_n2k(quick: bool) -> Result<BenchStats, String> {
    let (n, p_het, p_ctrl) = if quick { (800, 3, 8) } else { (2_000, 4, 12) };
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
    let cfg = LinearDmlConfig {
        n_folds: 5,
        fit_intercept: true,
        vcov_kind: VcovKind::HC3,
        seed: 42,
        ..LinearDmlConfig::default()
    };
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("linear_dml_5fold_n2k", warmup, iters, reps, || {
        let fit = LinearDml::fit(
            black_box(&y),
            black_box(&t),
            black_box(x_het.as_ref()),
            Some(w_ctrl.as_ref()),
            &ml_y,
            &ml_t,
            &cfg,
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
    })
}

fn bench_causal_graph_id_and_refute(quick: bool) -> Result<BenchStats, String> {
    let (n, n_sims) = if quick { (200, 6) } else { (400, 12) };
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
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 7, 1) };

    run_case("causal_graph_id_and_refute", warmup, iters, reps, || {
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
            let cfg = AipwConfig {
                n_folds: 3,
                seed: 7,
                ..AipwConfig::default()
            };
            Ok(AipwEstimator::fit(y_in, t_in, x_in, &ridge, &logit, &cfg)?.estimate)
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
    })
}

fn main() -> ExitCode {
    let cli = match parse_cli() {
        Ok(cli) => cli,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    if cli.show_help {
        println!("Usage: {BENCH_NAME} [--bench] [--quick] [--json] [--filter <substr>]");
        return ExitCode::SUCCESS;
    }

    let threads = configured_threads();
    type CaseFn = fn(bool) -> Result<BenchStats, String>;
    let cases: [(&str, CaseFn); 6] = [
        ("dml_plr_ridge_5fold_n5k", bench_dml_plr_ridge_5fold_n5k),
        (
            "dml_plr_ridge_5fold_row_major",
            bench_dml_plr_ridge_5fold_row_major,
        ),
        ("dml_plr_gbdt_5fold_n2k", bench_dml_plr_gbdt_5fold_n2k),
        ("dml_irm_5fold_n2k", bench_dml_irm_5fold_n2k),
        ("linear_dml_5fold_n2k", bench_linear_dml_5fold_n2k),
        (
            "causal_graph_id_and_refute",
            bench_causal_graph_id_and_refute,
        ),
    ];

    if !cli.json {
        println!(
            "=== {CRATE_NAME} :: {BENCH_NAME} (mode={}, threads={threads}) ===",
            if cli.quick { "quick" } else { "full" }
        );
    }

    for (name, func) in cases {
        if let Some(ref f) = cli.filter {
            let needle = f.to_ascii_lowercase();
            let hay = format!("{CRATE_NAME}/{BENCH_NAME}/{name}").to_ascii_lowercase();
            if !hay.contains(&needle) {
                continue;
            }
        }
        match func(cli.quick) {
            Ok(stats) => {
                if let Err(err) = emit_result(&stats, threads, cli.json) {
                    eprintln!("error: {err}");
                    return ExitCode::FAILURE;
                }
            }
            Err(err) => {
                eprintln!("error in {name}: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}
