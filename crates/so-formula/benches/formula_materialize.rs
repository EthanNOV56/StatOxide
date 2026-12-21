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

use so_core::{MissingPolicy, OwnedColumn, SoRng, Table};
use so_formula::{BSplineBasis, Formula, NaturalSplineBasis};
use so_linalg::validate_finite_mat;

const CRATE_NAME: &str = "so-formula";
const BENCH_NAME: &str = "formula_materialize";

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

fn make_formula_table(n: usize, seed: u64) -> Result<Table, String> {
    let mut rng = SoRng::seed(seed);
    let y: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x3: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let reg_codes: Vec<i32> = (0..n).map(|i| (i % 6) as i32).collect();
    let reg_levels: Vec<String> = (0..6).map(|k| format!("reg_{k}")).collect();
    let region = OwnedColumn::categorical(reg_codes, reg_levels).map_err(|e| e.to_string())?;
    let tier_codes: Vec<i32> = (0..n).map(|i| ((i * 3 + 1) % 4) as i32).collect();
    let tier_levels: Vec<String> = (0..4).map(|k| format!("tier_{k}")).collect();
    let tier = OwnedColumn::categorical(tier_codes, tier_levels).map_err(|e| e.to_string())?;
    let fe1: Vec<i64> = (0..n).map(|i| (i % 100) as i64).collect();
    let fe2: Vec<i64> = (0..n).map(|i| ((i / 100 + i * 7) % 25) as i64).collect();

    Table::from_columns([
        ("y", OwnedColumn::F64(y)),
        ("x1", OwnedColumn::F64(x1)),
        ("x2", OwnedColumn::F64(x2)),
        ("x3", OwnedColumn::F64(x3)),
        ("region", region),
        ("tier", tier),
        ("fe1", OwnedColumn::I64(fe1)),
        ("fe2", OwnedColumn::I64(fe2)),
    ])
    .map_err(|e| e.to_string())
}

fn bench_parse_complex_wilkinson_hdfe(quick: bool) -> Result<BenchStats, String> {
    let formulas = [
        "y ~ (x1 + x2 + x3)^2 + C(region, Treatment) * x1 + poly(x2, 3) + ns(x3, 5) + I(x1^2 + 2*x2)",
        "y ~ x1 * x2 + bs(x3, 6, 3) | fe1 + fe2 | (endog ~ z1 + z2)",
        "log(y) ~ center(x1) + scale(x2) + C(sector, Sum) + (1 + x1 | group) + offset(log(expo))",
        "y ~ (a + b + c + d)^2 - a:d + a / b",
    ];
    let inner_loops = if quick { 25 } else { 100 };
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 13, 1) };

    run_case("parse_complex_wilkinson_hdfe", warmup, iters, reps, || {
        for _ in 0..inner_loops {
            let f0 = Formula::parse(black_box(formulas[0])).map_err(|e| e.to_string())?;
            let f1 = Formula::parse(black_box(formulas[1])).map_err(|e| e.to_string())?;
            let f2 = Formula::parse(black_box(formulas[2])).map_err(|e| e.to_string())?;
            let f3 = Formula::parse(black_box(formulas[3])).map_err(|e| e.to_string())?;
            if !f0.has_intercept
                || f1.has_intercept
                || f1.fe_terms.len() != 2
                || f1.iv.is_none()
                || f2.random_effects.len() != 1
                || f2.offsets.len() != 1
                || f3.terms.len() < 9
            {
                return Err("parse_complex_wilkinson_hdfe AST invariant failed".to_owned());
            }
            black_box((f0, f1, f2, f3));
        }
        Ok(Some(0.0))
    })
}

fn bench_formula_encoding_fit_n20k(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 5_000 } else { 20_000 };
    let table = make_formula_table(n, 202)?;
    let view = table.as_view();
    let formula = Formula::parse(
        "y ~ center(x1) + scale(x2) + x1:x2 + poly(x3, 3) + bs(x1, 5) + ns(x2, 4) + C(region, Sum) + tier | fe1 + fe2",
    )
    .map_err(|e| e.to_string())?;
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("formula_encoding_fit_n20k", warmup, iters, reps, || {
        let dm = formula
            .materialize(black_box(&view), MissingPolicy::Raise)
            .map_err(|e| e.to_string())?;
        validate_finite_mat("dm.x", dm.x.as_ref()).map_err(|e| e.to_string())?;
        if dm.nrows() != n || dm.ncols() < 20 || dm.fe_groups.len() != 2 || dm.y.is_none() {
            return Err(format!(
                "formula_encoding_fit_n20k unexpected shape: {}x{}, fe={}",
                dm.nrows(),
                dm.ncols(),
                dm.fe_groups.len()
            ));
        }
        Ok(Some(0.0))
    })
}

fn bench_formula_encoding_transform_n20k(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 5_000 } else { 20_000 };
    let table = make_formula_table(n, 303)?;
    let view = table.as_view();
    let formula = Formula::parse(
        "y ~ center(x1) + scale(x2) + x1:x2 + poly(x3, 3) + bs(x1, 5) + ns(x2, 4) + C(region, Sum) + tier | fe1 + fe2",
    )
    .map_err(|e| e.to_string())?;
    let fitted = formula
        .materialize(&view, MissingPolicy::Raise)
        .map_err(|e| e.to_string())?;
    let encoding = fitted.encoding.clone();
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case(
        "formula_encoding_transform_n20k",
        warmup,
        iters,
        reps,
        || {
            let dm = encoding
                .transform(black_box(&view))
                .map_err(|e| e.to_string())?;
            if dm.nrows() != fitted.nrows()
                || dm.ncols() != fitted.ncols()
                || dm.col_names != fitted.col_names
            {
                return Err("formula_encoding_transform_n20k schema mismatch".to_owned());
            }
            let mut max_diff = 0.0_f64;
            for j in 0..dm.ncols() {
                for i in 0..dm.nrows() {
                    max_diff = max_diff.max((dm.x[(i, j)] - fitted.x[(i, j)]).abs());
                }
            }
            if !max_diff.is_finite() || max_diff > 1e-12 {
                return Err(format!(
                    "formula_encoding_transform_n20k drift: max_diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_bspline_natural_spline_basis_n20k(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 5_000 } else { 20_000 };
    let mut rng = SoRng::seed(404);
    let x: Vec<f64> = (0..n).map(|_| 10.0 * rng.next_f64()).collect();
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case(
        "bspline_natural_spline_basis_n20k",
        warmup,
        iters,
        reps,
        || {
            let bs = BSplineBasis::fit(black_box(&x), 8, 3, true).map_err(|e| e.to_string())?;
            let bs_mat = bs.eval(black_box(&x)).map_err(|e| e.to_string())?;
            let ns = NaturalSplineBasis::fit(black_box(&x), 7, true).map_err(|e| e.to_string())?;
            let ns_mat = ns.eval(black_box(&x)).map_err(|e| e.to_string())?;
            validate_finite_mat("ns_mat", ns_mat.as_ref()).map_err(|e| e.to_string())?;

            // Exact partition-of-unity invariant for clamped B-splines with intercept: sum_j B_j(x) == 1.
            let mut max_pou_err = 0.0_f64;
            for i in 0..n {
                let row_sum: f64 = (0..bs_mat.ncols()).map(|j| bs_mat[(i, j)]).sum();
                max_pou_err = max_pou_err.max((row_sum - 1.0).abs());
            }
            if bs_mat.ncols() != 8
                || ns_mat.ncols() != 7
                || !max_pou_err.is_finite()
                || max_pou_err > 1e-12
            {
                return Err(format!(
                    "bspline_natural_spline_basis_n20k failed: pou_err={max_pou_err:.3e}"
                ));
            }
            Ok(Some(max_pou_err))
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
    let cases: [(&str, CaseFn); 4] = [
        (
            "parse_complex_wilkinson_hdfe",
            bench_parse_complex_wilkinson_hdfe,
        ),
        ("formula_encoding_fit_n20k", bench_formula_encoding_fit_n20k),
        (
            "formula_encoding_transform_n20k",
            bench_formula_encoding_transform_n20k,
        ),
        (
            "bspline_natural_spline_basis_n20k",
            bench_bspline_natural_spline_basis_n20k,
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
