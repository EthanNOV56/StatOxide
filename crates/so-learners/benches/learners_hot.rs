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

use so_core::SoRng;
use so_learners::{
    ForestConfig, GbdtConfig, GrfCausalForest, GrfConfig, HistGbdtRegressor, RandomForestRegressor,
    RidgeLearner,
};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_special::expit;

const CRATE_NAME: &str = "so-learners";
const BENCH_NAME: &str = "learners_hot";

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

fn bench_hist_gbdt_reg_n10k_p20(quick: bool) -> Result<BenchStats, String> {
    let (n, p, n_est) = if quick {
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

    let cfg = GbdtConfig {
        n_estimators: n_est,
        learning_rate: 0.1,
        max_depth: 5,
        max_leaves: 31,
        seed: 42,
        ..GbdtConfig::default()
    };
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 7, 1) };

    run_case("hist_gbdt_reg_n10k_p20", warmup, iters, reps, || {
        let model = HistGbdtRegressor::fit(black_box(x.as_ref()), black_box(&y), None, &cfg)
            .map_err(|e| e.to_string())?;
        let preds = model
            .predict(black_box(x_test.as_ref()))
            .map_err(|e| e.to_string())?;
        let err = rmse(&preds, &y_test_signal);
        if !err.is_finite() || err > 1.5 {
            return Err(format!("hist_gbdt_reg_n10k_p20 failed: rmse={err:.3e}"));
        }
        Ok(Some(err))
    })
}

fn bench_random_forest_honest_n2k_p15(quick: bool) -> Result<BenchStats, String> {
    let (n, p, n_trees) = if quick {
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

    let cfg = ForestConfig {
        seed: 42,
        ..ForestConfig::honest(n_trees)
    };
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 7, 1) };

    run_case("random_forest_honest_n2k_p15", warmup, iters, reps, || {
        let rf = RandomForestRegressor::fit(black_box(x.as_ref()), black_box(&y), None, &cfg)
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
    })
}

fn bench_grf_causal_forest_n2k_p10(quick: bool) -> Result<BenchStats, String> {
    let (n, p, n_trees) = if quick { (500, 8, 24) } else { (2_000, 10, 64) };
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
    let cfg = GrfConfig {
        n_trees,
        num_groups: 12,
        max_depth: 10,
        min_node_size: 5,
        seed: 42,
        ..GrfConfig::default()
    };
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 7, 1) };

    run_case("grf_causal_forest_n2k_p10", warmup, iters, reps, || {
        let forest = GrfCausalForest::fit_with_nuisance(
            black_box(x.as_ref()),
            black_box(&y),
            black_box(&w),
            &nuisance,
            &nuisance,
            5,
            &cfg,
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
    })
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

fn mat_to_col_major(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

fn bench_ridge_learner_col_major(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (2_000, 32) } else { (10_000, 64) };
    let (x_mat, y) = make_ridge_data(n, p, 404);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let learner = RidgeLearner {
        lambda: Some(2.0),
        ..RidgeLearner::default()
    };
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("ridge_learner_col_major", warmup, iters, reps, || {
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
    })
}

fn bench_ridge_learner_row_major(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (2_000, 32) } else { (10_000, 64) };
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
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("ridge_learner_row_major", warmup, iters, reps, || {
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
    let cases: [(&str, CaseFn); 5] = [
        ("hist_gbdt_reg_n10k_p20", bench_hist_gbdt_reg_n10k_p20),
        (
            "random_forest_honest_n2k_p15",
            bench_random_forest_honest_n2k_p15,
        ),
        ("grf_causal_forest_n2k_p10", bench_grf_causal_forest_n2k_p10),
        ("ridge_learner_col_major", bench_ridge_learner_col_major),
        ("ridge_learner_row_major", bench_ridge_learner_row_major),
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
