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

use so_core::{OwnedColumn, SoRng, Table, Weights, validate_finite_slice};

const CRATE_NAME: &str = "so-core";
const BENCH_NAME: &str = "core_kernels";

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
            "{:<34} iters={:<3} median={:>10.2} us  iqr={:>9.2} us  min={:>10.2} us  max_abs_err={}",
            stats.name, stats.iters, stats.median_us, stats.iqr_us, stats.min_us, err_str
        );
    }
    Ok(())
}

fn bench_so_rng_standard_normal_100k(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 25_000 } else { 100_000 };
    let (warmup, iters, reps) = if quick { (2, 7, 2) } else { (3, 13, 2) };

    // Precompute reference sum from the exact same seed to verify bit-reproducibility.
    let mut ref_rng = SoRng::seed(101);
    let mut ref_sum = 0.0_f64;
    for _ in 0..n {
        ref_sum += ref_rng.standard_normal();
    }

    run_case("so_rng_standard_normal_100k", warmup, iters, reps, || {
        let mut rng = SoRng::seed(black_box(101));
        let mut sum = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for _ in 0..n {
            let z = rng.standard_normal();
            sum += z;
            sum_sq += z * z;
        }
        let mean = sum / (n as f64);
        let var = sum_sq / (n as f64) - mean * mean;
        let det_err = (sum - ref_sum).abs();
        if !mean.is_finite()
            || !var.is_finite()
            || det_err > 0.0
            || mean.abs() > 0.08
            || (var - 1.0).abs() > 0.12
        {
            return Err(format!(
                "so_rng_standard_normal_100k failed: mean={mean:.4}, var={var:.4}, det_err={det_err:.3e}"
            ));
        }
        Ok(Some(det_err))
    })
}

fn bench_so_rng_replicate_stream_2k(quick: bool) -> Result<BenchStats, String> {
    let n_reps: u64 = if quick { 500 } else { 2_000 };
    let draws_per_rep = 32usize;
    let domain_tag: u64 = 0xCAFE_BABE_1234_5678;

    let mut ref_acc = 0.0_f64;
    for r in 0..n_reps {
        let mut rng = SoRng::replicate_stream(2026, domain_tag, r);
        for _ in 0..draws_per_rep {
            ref_acc += rng.next_f64();
            let idx = rng.gen_range_usize(1_024).map_err(|e| e.to_string())?;
            ref_acc += (idx as f64) * 1e-4;
        }
    }
    let (warmup, iters, reps) = if quick { (2, 7, 2) } else { (3, 13, 2) };

    run_case("so_rng_replicate_stream_2k", warmup, iters, reps, || {
        let mut acc = 0.0_f64;
        for r in 0..n_reps {
            let mut rng = SoRng::replicate_stream(black_box(2026), domain_tag, r);
            for _ in 0..draws_per_rep {
                acc += rng.next_f64();
                let idx = rng.gen_range_usize(1_024).map_err(|e| e.to_string())?;
                acc += (idx as f64) * 1e-4;
            }
        }
        let err = (acc - ref_acc).abs();
        if !acc.is_finite() || err > 0.0 {
            return Err(format!(
                "so_rng_replicate_stream_2k determinism failed: err={err:.3e}"
            ));
        }
        Ok(Some(err))
    })
}

fn bench_table_view_column_scan(quick: bool) -> Result<BenchStats, String> {
    let n: usize = if quick { 25_000 } else { 100_000 };
    let mut rng = SoRng::seed(303);
    let y: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x3: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let ids: Vec<i64> = (0..n).map(|i| (i % 500) as i64).collect();
    let codes: Vec<i32> = (0..n).map(|i| (i % 8) as i32).collect();
    let levels: Vec<String> = (0..8).map(|k| format!("grp_{k}")).collect();
    let cat = OwnedColumn::categorical(codes, levels).map_err(|e| e.to_string())?;

    let table = Table::from_columns([
        ("y", OwnedColumn::F64(y)),
        ("x1", OwnedColumn::F64(x1)),
        ("x2", OwnedColumn::F64(x2)),
        ("x3", OwnedColumn::F64(x3)),
        ("id", OwnedColumn::I64(ids)),
        ("grp", cat),
    ])
    .map_err(|e| e.to_string())?;

    let ref_view = table.as_view();
    let ref_y = ref_view.f64_column("y").map_err(|e| e.to_string())?;
    let ref_x1 = ref_view.f64_column("x1").map_err(|e| e.to_string())?;
    let ref_x2 = ref_view.f64_column("x2").map_err(|e| e.to_string())?;
    let ref_x3 = ref_view.f64_column("x3").map_err(|e| e.to_string())?;
    let mut ref_total = 0.0_f64;
    for (((&yi, &a), &b), &c) in ref_y
        .iter()
        .zip(ref_x1.iter())
        .zip(ref_x2.iter())
        .zip(ref_x3.iter())
    {
        ref_total += yi * (a + 0.5 * b - 0.25 * c);
    }

    let (warmup, iters, reps) = if quick { (2, 7, 2) } else { (3, 13, 2) };

    run_case("table_view_column_scan", warmup, iters, reps, || {
        let view = black_box(&table).as_view();
        let vy = view.f64_column("y").map_err(|e| e.to_string())?;
        let vx1 = view.f64_column("x1").map_err(|e| e.to_string())?;
        let vx2 = view.f64_column("x2").map_err(|e| e.to_string())?;
        let vx3 = view.f64_column("x3").map_err(|e| e.to_string())?;
        let vid = view.i64_column("id").map_err(|e| e.to_string())?;
        let (vcodes, vlevels) = view.categorical_column("grp").map_err(|e| e.to_string())?;

        validate_finite_slice("y", vy).map_err(|e| e.to_string())?;
        validate_finite_slice("x1", vx1).map_err(|e| e.to_string())?;
        validate_finite_slice("x2", vx2).map_err(|e| e.to_string())?;
        validate_finite_slice("x3", vx3).map_err(|e| e.to_string())?;

        let mut total = 0.0_f64;
        let mut grp_sums = vec![0.0_f64; vlevels.len()];
        let mut id_sum = 0_i64;
        for (idx, (((&yi, &a), &b), &c)) in vy
            .iter()
            .zip(vx1.iter())
            .zip(vx2.iter())
            .zip(vx3.iter())
            .enumerate()
        {
            total += yi * (a + 0.5 * b - 0.25 * c);
            grp_sums[vcodes[idx] as usize] += yi;
            id_sum += vid[idx];
        }
        black_box((&grp_sums, id_sum));
        let err = (total - ref_total).abs();
        if !total.is_finite() || err > 1e-10 {
            return Err(format!("table_view_column_scan drift: err={err:.3e}"));
        }
        Ok(Some(err))
    })
}

fn bench_so_rng_stratified_kfold_50k(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 10_000 } else { 50_000 };
    let k = 5usize;
    let strata: Vec<i32> = (0..n).map(|i| (i % 5) as i32).collect();
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("so_rng_stratified_kfold_50k", warmup, iters, reps, || {
        let mut rng = SoRng::seed(black_box(404));
        let folds = rng
            .stratified_kfold_indices(black_box(&strata), k)
            .map_err(|e| e.to_string())?;
        let total_len: usize = folds.iter().map(Vec::len).sum();
        let expected_each = n / k;
        let balanced = folds.iter().all(|f| f.len() == expected_each);
        if folds.len() != k || total_len != n || !balanced {
            return Err(format!(
                "so_rng_stratified_kfold_50k invalid partition: total={total_len}, balanced={balanced}"
            ));
        }
        Ok(Some(0.0))
    })
}

fn bench_weights_validate_and_normalize_100k(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 25_000 } else { 100_000 };
    let mut rng = SoRng::seed(505);
    let raw: Vec<f64> = (0..n).map(|_| 0.1 + 3.0 * rng.next_f64()).collect();
    let weights = Weights::analytic(raw).map_err(|e| e.to_string())?;
    let (warmup, iters, reps) = if quick { (2, 7, 2) } else { (3, 13, 2) };

    run_case(
        "weights_validate_and_normalize_100k",
        warmup,
        iters,
        reps,
        || {
            weights.validate_len(n).map_err(|e| e.to_string())?;
            let norm = black_box(&weights)
                .normalized(n)
                .map_err(|e| e.to_string())?;
            let sum: f64 = norm.iter().sum();
            let rel_err = (sum - (n as f64)).abs() / (n as f64);
            if !rel_err.is_finite() || rel_err > 1e-11 {
                return Err(format!(
                    "weights_validate_and_normalize_100k rel_err={rel_err:.3e}"
                ));
            }
            Ok(Some(rel_err))
        },
    )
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
        (
            "so_rng_standard_normal_100k",
            bench_so_rng_standard_normal_100k,
        ),
        (
            "so_rng_replicate_stream_2k",
            bench_so_rng_replicate_stream_2k,
        ),
        ("table_view_column_scan", bench_table_view_column_scan),
        (
            "so_rng_stratified_kfold_50k",
            bench_so_rng_stratified_kfold_50k,
        ),
        (
            "weights_validate_and_normalize_100k",
            bench_weights_validate_and_normalize_100k,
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
