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

use std::f64::consts::PI;
use std::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;

use so_core::SoRng;
use so_linalg::Mat;
use so_tsa::{
    ArimaConfig, ArimaModel, ArimaOrder, GarchConfig, GarchModel, SeasonalOrder, StateInit,
    StateSpaceSpec, StlConfig, VarModel, VarTrend, kalman_filter, kalman_smoother, stl_decompose,
};

const CRATE_NAME: &str = "so-tsa";
const BENCH_NAME: &str = "tsa_hot";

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
            "{:<28} iters={:<3} median={:>10.2} us  iqr={:>9.2} us  min={:>10.2} us  max_abs_err={}",
            stats.name, stats.iters, stats.median_us, stats.iqr_us, stats.min_us, err_str
        );
    }
    Ok(())
}

fn bench_kalman_filter_smoother(quick: bool) -> Result<BenchStats, String> {
    let (t_len, state_dim) = if quick { (400, 4) } else { (1_600, 8) };
    let mut rng = SoRng::seed(101);
    let y = Mat::from_fn(t_len, 1, |_, _| rng.standard_normal());
    let z = Mat::from_fn(1, state_dim, |_, _| 1.0 / (state_dim as f64));
    let t_mat = Mat::from_fn(state_dim, state_dim, |i, j| if i == j { 0.7 } else { 0.0 });
    let r = Mat::from_fn(state_dim, state_dim, |i, j| if i == j { 1.0 } else { 0.0 });
    let q = Mat::from_fn(state_dim, state_dim, |i, j| if i == j { 0.25 } else { 0.0 });
    let h = Mat::from_fn(1, 1, |_, _| 0.5);
    let spec = StateSpaceSpec::time_invariant(z, t_mat, r, q, h, StateInit::Stationary);
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("kalman_filter_smoother", warmup, iters, reps, || {
        let filt = kalman_filter(black_box(y.as_ref()), &spec).map_err(|e| e.to_string())?;
        let smooth = kalman_smoother(black_box(y.as_ref()), &spec).map_err(|e| e.to_string())?;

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
    })
}

fn bench_arima_101_mle(quick: bool) -> Result<BenchStats, String> {
    let t_len = if quick { 300 } else { 1_000 };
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
    let cfg = ArimaConfig {
        compute_se: false,
        max_iter: 150,
        ..ArimaConfig::default()
    };
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 7, 1) };

    run_case("arima_101_mle", warmup, iters, reps, || {
        let fit = ArimaModel::fit(
            black_box(&y),
            ArimaOrder::new(1, 0, 1),
            SeasonalOrder::none(),
            None,
            &cfg,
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
    })
}

fn bench_garch_11_mle(quick: bool) -> Result<BenchStats, String> {
    let t_len = if quick { 500 } else { 2_500 };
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
    let cfg = GarchConfig::default();
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 7, 1) };

    run_case("garch_11_mle", warmup, iters, reps, || {
        let fit = GarchModel::fit(black_box(&returns), &cfg).map_err(|e| e.to_string())?;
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
    })
}

fn bench_var_p4_oirf(quick: bool) -> Result<BenchStats, String> {
    let (t_len, k) = if quick { (600, 4) } else { (2_500, 5) };
    let lags = 4_usize;
    let mut rng = SoRng::seed(404);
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
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("var_p4_oirf", warmup, iters, reps, || {
        let fit = VarModel::fit(black_box(y.as_ref()), lags, VarTrend::Const)
            .map_err(|e| e.to_string())?;
        let irf = fit.oirf(12, None).map_err(|e| e.to_string())?;
        let a1 = &fit.coefs_ar[0];
        let max_err = (0..k)
            .map(|j| (a1[(j, j)] - a1_diag).abs())
            .fold(0.0_f64, f64::max);
        if !fit.is_stable || irf.responses.len() != 13 || !max_err.is_finite() || max_err > 0.25 {
            return Err(format!(
                "var_p4_oirf accuracy failed: stable={}, max_err={max_err:.3e}",
                fit.is_stable
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_stl_decompose_seasonal(quick: bool) -> Result<BenchStats, String> {
    let t_len = if quick { 240 } else { 1_200 };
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
    let cfg = StlConfig::new(period);
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("stl_decompose_seasonal", warmup, iters, reps, || {
        let res = stl_decompose(black_box(&y), &cfg).map_err(|e| e.to_string())?;
        let max_err = (0..t_len)
            .map(|t| ((res.trend[t] + res.seasonal[t] + res.resid[t]) - y[t]).abs())
            .fold(0.0_f64, f64::max);
        if !max_err.is_finite() || max_err > 1e-10 {
            return Err(format!(
                "stl_decompose_seasonal identity failed: max_err={max_err:.3e}"
            ));
        }
        Ok(Some(max_err))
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
        ("kalman_filter_smoother", bench_kalman_filter_smoother),
        ("arima_101_mle", bench_arima_101_mle),
        ("garch_11_mle", bench_garch_11_mle),
        ("var_p4_oirf", bench_var_p4_oirf),
        ("stl_decompose_seasonal", bench_stl_decompose_seasonal),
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
