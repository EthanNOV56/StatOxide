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

use so_special::{
    Complex64, autocovariance_fft, bessel_i0e, bessel_i1e, bessel_j0, bessel_j1, bessel_k0,
    bessel_k0e, bessel_k1, bessel_k1e, betainc, betaincinv, erf, erfinv, fft, gammainc,
    gammaincinv, gauss_hermite_nodes_weights, ifft, norm_cdf, norm_ppf, quad_adaptive, rfft,
};

const CRATE_NAME: &str = "so-special";
const BENCH_NAME: &str = "special_kernels";

struct Cli {
    quick: bool,
    json: bool,
    filter: Option<String>,
    show_help: bool,
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit_open(&mut self) -> f64 {
        let bits = self.next_u64() >> 12;
        ((bits as f64) + 0.5) / ((1_u64 << 52) as f64)
    }
}

struct BenchStats {
    name: &'static str,
    iters: usize,
    median_us: f64,
    iqr_us: f64,
    min_us: f64,
    max_abs_err: Option<f64>,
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

fn bench_norm_ppf_erf_roundtrip(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 4_096 } else { 16_384 };
    let mut rng = SplitMix64::new(101);
    let zs: Vec<f64> = (0..n).map(|_| -5.0 + 10.0 * rng.next_unit_open()).collect();
    let (warmup, iters, reps) = if quick { (2, 7, 2) } else { (3, 15, 4) };

    run_case("norm_ppf_erf_roundtrip", warmup, iters, reps, || {
        let mut max_err = 0.0_f64;
        for &z in &zs {
            let z_hat = norm_ppf(norm_cdf(black_box(z)));
            let e_hat = erfinv(erf(black_box(0.5 * z)));
            let err1 = (z_hat - z).abs();
            let err2 = (e_hat - 0.5 * z).abs();
            max_err = max_err.max(err1).max(err2);
        }
        if !max_err.is_finite() || max_err > 1e-10 {
            return Err(format!(
                "norm_ppf_erf_roundtrip accuracy failed: max_abs_err={max_err:.3e}"
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_gammainc_and_inv(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 512 } else { 2_048 };
    let mut rng = SplitMix64::new(202);
    let pairs: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let a = match i % 4 {
                0 => 0.25 + 1.5 * rng.next_unit_open(),
                1 => 2.0 + 25.0 * rng.next_unit_open(),
                2 => 50.0 + 400.0 * rng.next_unit_open(),
                _ => 500.0 + 2_000.0 * rng.next_unit_open(),
            };
            let p = 1e-6 + (1.0 - 2e-6) * rng.next_unit_open();
            (a, p)
        })
        .collect();
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 15, 2) };

    run_case("gammainc_and_inv", warmup, iters, reps, || {
        let mut max_err = 0.0_f64;
        for &(a, p) in &pairs {
            let x = gammaincinv(black_box(a), black_box(p));
            let p_hat = gammainc(a, x);
            max_err = max_err.max((p_hat - p).abs());
        }
        if !max_err.is_finite() || max_err > 1e-10 {
            return Err(format!(
                "gammainc_and_inv accuracy failed: max_abs_err={max_err:.3e}"
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_betainc_and_inv(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 512 } else { 2_048 };
    let mut rng = SplitMix64::new(303);
    let triples: Vec<(f64, f64, f64)> = (0..n)
        .map(|i| {
            let (a, b) = match i % 3 {
                0 => (
                    0.35 + 2.0 * rng.next_unit_open(),
                    0.35 + 2.0 * rng.next_unit_open(),
                ),
                1 => (
                    3.0 + 30.0 * rng.next_unit_open(),
                    3.0 + 30.0 * rng.next_unit_open(),
                ),
                _ => (
                    40.0 + 400.0 * rng.next_unit_open(),
                    40.0 + 400.0 * rng.next_unit_open(),
                ),
            };
            let p = 1e-5 + (1.0 - 2e-5) * rng.next_unit_open();
            (a, b, p)
        })
        .collect();
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 15, 2) };

    run_case("betainc_and_inv", warmup, iters, reps, || {
        let mut max_err = 0.0_f64;
        for &(a, b, p) in &triples {
            let x = betaincinv(black_box(a), black_box(b), black_box(p));
            let p_hat = betainc(a, b, x);
            max_err = max_err.max((p_hat - p).abs());
        }
        if !max_err.is_finite() || max_err > 1e-10 {
            return Err(format!(
                "betainc_and_inv accuracy failed: max_abs_err={max_err:.3e}"
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_bessel_j_k_wronskian(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 2_048 } else { 8_192 };
    let mut rng = SplitMix64::new(404);
    let xs: Vec<f64> = (0..n).map(|_| 0.15 + 35.0 * rng.next_unit_open()).collect();
    let (warmup, iters, reps) = if quick { (2, 7, 2) } else { (3, 15, 4) };

    run_case("bessel_j_k_wronskian", warmup, iters, reps, || {
        let mut max_err = 0.0_f64;
        let mut sink = 0.0_f64;
        for &x in &xs {
            let xb = black_box(x);
            sink += bessel_j0(xb) + bessel_j1(xb) + bessel_k0(xb) + bessel_k1(xb);
            let wronskian = bessel_i0e(xb) * bessel_k1e(xb) + bessel_i1e(xb) * bessel_k0e(xb);
            let err = (wronskian - 1.0 / xb).abs();
            max_err = max_err.max(err);
        }
        black_box(sink);
        if !sink.is_finite() || !max_err.is_finite() || max_err > 1e-11 {
            return Err(format!(
                "bessel_j_k_wronskian accuracy failed: max_abs_err={max_err:.3e}"
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_fft_rfft_autocov(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 4_096 } else { 16_384 };
    let mut rng = SplitMix64::new(505);
    let signal: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / (n as f64);
            (2.0 * PI * 7.0 * t).sin()
                + 0.4 * (2.0 * PI * 19.0 * t).cos()
                + 0.1 * rng.next_unit_open()
        })
        .collect();
    let complex_in: Vec<Complex64> = signal.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 15, 2) };

    run_case("fft_rfft_autocov", warmup, iters, reps, || {
        let spec = rfft(black_box(&signal));
        let acov = autocovariance_fft(black_box(&signal));
        let freq = fft(black_box(&complex_in));
        let recon = ifft(&freq);

        let mut max_err = 0.0_f64;
        for (&orig, &rec) in signal.iter().zip(recon.iter()) {
            max_err = max_err.max((orig - rec.re).abs()).max(rec.im.abs());
        }
        if spec.is_empty() || acov.is_empty() || !acov[0].is_finite() || max_err > 1e-11 {
            return Err(format!(
                "fft_rfft_autocov accuracy failed: max_abs_err={max_err:.3e}"
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_quad_adaptive_and_gh(quick: bool) -> Result<BenchStats, String> {
    let gh_n = if quick { 24 } else { 48 };
    let exact_erf4 = 0.5 * PI.sqrt() * erf(4.0);
    let (warmup, iters, reps) = if quick { (2, 7, 2) } else { (3, 15, 5) };

    run_case("quad_adaptive_and_gh", warmup, iters, reps, || {
        let (nodes, weights) = gauss_hermite_nodes_weights(black_box(gh_n));
        let gh_int: f64 = nodes
            .iter()
            .zip(weights.iter())
            .map(|(&x, &w)| w * (x * x))
            .sum();
        let gh_err = (gh_int - 0.5 * PI.sqrt()).abs();

        let (val, est_err) = quad_adaptive(|x| (-x * x).exp(), 0.0, 4.0, 1e-13, 1e-13, 200);
        let quad_err = (val - exact_erf4).abs();
        let max_err = gh_err.max(quad_err);
        if !est_err.is_finite() || !max_err.is_finite() || max_err > 1e-11 {
            return Err(format!(
                "quad_adaptive_and_gh accuracy failed: max_abs_err={max_err:.3e}"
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

    // `so-special` has zero workspace/parallel dependencies and runs strictly single-threaded.
    let threads = 1_usize;
    type CaseFn = fn(bool) -> Result<BenchStats, String>;
    let cases: [(&str, CaseFn); 6] = [
        ("norm_ppf_erf_roundtrip", bench_norm_ppf_erf_roundtrip),
        ("gammainc_and_inv", bench_gammainc_and_inv),
        ("betainc_and_inv", bench_betainc_and_inv),
        ("bessel_j_k_wronskian", bench_bessel_j_k_wronskian),
        ("fft_rfft_autocov", bench_fft_rfft_autocov),
        ("quad_adaptive_and_gh", bench_quad_adaptive_and_gh),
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
