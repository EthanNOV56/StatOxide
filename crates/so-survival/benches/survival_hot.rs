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
use so_linalg::Mat;
use so_survival::{
    AftConfig, AftFamily, AftModel, CoxConfig, CoxPhModel, FineGrayConfig, FineGrayModel,
    KaplanMeier, TieMethod, concordance_index,
};

const CRATE_NAME: &str = "so-survival";
const BENCH_NAME: &str = "survival_hot";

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

fn bench_kaplan_meier_rmst(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 5_000 } else { 25_000 };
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
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 13, 1) };

    run_case("kaplan_meier_rmst", warmup, iters, reps, || {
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
    })
}

fn bench_cox_ph_efron(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (1_500, 8) } else { (6_000, 12) };
    let mut rng = SoRng::seed(202);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.35 * if j % 2 == 0 { 1.0 } else { -1.0 })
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
    let cfg = CoxConfig::default().with_tie_method(TieMethod::Efron);
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 9, 1) };

    run_case("cox_ph_efron", warmup, iters, reps, || {
        let fit = CoxPhModel::fit(
            black_box(x.as_ref()),
            black_box(&durations),
            black_box(&events),
            &cfg,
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
    })
}

fn bench_aft_weibull_mle(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (1_500, 6) } else { (5_000, 10) };
    let mut rng = SoRng::seed(303);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.3 * if j % 2 == 0 { 1.0 } else { -1.0 })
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
    let cfg = AftConfig::default();
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 9, 1) };

    run_case("aft_weibull_mle", warmup, iters, reps, || {
        let fit = AftModel::fit(
            black_box(x.as_ref()),
            black_box(&durations),
            black_box(&events),
            AftFamily::Weibull,
            &cfg,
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
    })
}

fn bench_concordance_index_nlogn(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 5_000 } else { 25_000 };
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
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 13, 1) };

    run_case("concordance_index_nlogn", warmup, iters, reps, || {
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
    })
}

fn bench_fine_gray_competing_risks(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (500, 4) } else { (2_000, 6) };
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
    let cfg = FineGrayConfig::default();
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 7, 1) };

    run_case("fine_gray_competing_risks", warmup, iters, reps, || {
        let fit = FineGrayModel::fit(
            black_box(x.as_ref()),
            black_box(&durations),
            black_box(&event_types),
            1,
            &cfg,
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
        ("kaplan_meier_rmst", bench_kaplan_meier_rmst),
        ("cox_ph_efron", bench_cox_ph_efron),
        ("aft_weibull_mle", bench_aft_weibull_mle),
        ("concordance_index_nlogn", bench_concordance_index_nlogn),
        ("fine_gray_competing_risks", bench_fine_gray_competing_risks),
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
