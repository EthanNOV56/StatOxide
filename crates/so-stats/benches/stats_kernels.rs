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

use std::f64::consts::{FRAC_2_PI, SQRT_2};
use std::hint::black_box;
use std::process::ExitCode;
use std::time::Instant;

use so_core::{Alternative, SoRng};
use so_dist::{ContinuousDist, Normal};
use so_linalg::{Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};
use so_stats::{
    BandwidthRule, Kde1d, KendallVariant, KernelKind, QuantileMethod, WelfordAccumulator,
    cqr_intervals, jackknife_plus_intervals, kendall_tau, mann_whitney_u, mean, pearson_corr,
    pearson_r, quantile_sorted, romano_wolf_stepdown, variance,
};

const CRATE_NAME: &str = "so-stats";
const BENCH_NAME: &str = "stats_kernels";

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

fn bench_kendall_tau_n20k(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 5_000 } else { 20_000 };
    let rho = 0.6_f64;
    let scale = (1.0 - rho * rho).sqrt();
    let tau_true = FRAC_2_PI * rho.asin();
    let mut rng = SoRng::seed(101);
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let z1 = rng.standard_normal();
        let z2 = rng.standard_normal();
        x.push(z1);
        y.push(rho * z1 + scale * z2);
    }
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("kendall_tau_n20k", warmup, iters, reps, || {
        let res = kendall_tau(
            black_box(&x),
            black_box(&y),
            KendallVariant::TauB,
            Alternative::TwoSided,
        )
        .map_err(|e| e.to_string())?;
        let err = (res.statistic - tau_true).abs();
        if !res.statistic.is_finite() || !res.p_value.is_finite() || err > 0.08 {
            return Err(format!(
                "kendall_tau_n20k failed: tau={:.4}, err={err:.3e}",
                res.statistic
            ));
        }
        Ok(Some(err))
    })
}

fn bench_mann_whitney_u_n50k(quick: bool) -> Result<BenchStats, String> {
    let n_half = if quick { 5_000 } else { 25_000 };
    let shift = 0.3_f64;
    let p_true = Normal::standard().cdf(-shift / SQRT_2);
    let mut rng = SoRng::seed(202);
    let x: Vec<f64> = (0..n_half).map(|_| rng.standard_normal()).collect();
    let y: Vec<f64> = (0..n_half).map(|_| shift + rng.standard_normal()).collect();
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("mann_whitney_u_n50k", warmup, iters, reps, || {
        let res = mann_whitney_u(black_box(&x), black_box(&y), Alternative::TwoSided, true)
            .map_err(|e| e.to_string())?;
        let est = res
            .estimate
            .ok_or_else(|| "mann_whitney_u missing estimate".to_owned())?;
        let err = (est - p_true).abs();
        if !res.statistic.is_finite()
            || !res.p_value.is_finite()
            || res.p_value > 1e-6
            || err > 0.06
        {
            return Err(format!(
                "mann_whitney_u_n50k failed: est={est:.4}, p={:.3e}, err={err:.3e}",
                res.p_value
            ));
        }
        Ok(Some(err))
    })
}

fn bench_kde1d_fft_n50k(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 10_000 } else { 50_000 };
    let mut rng = SoRng::seed(303);
    let data: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("kde1d_fft_n50k", warmup, iters, reps, || {
        let kde = Kde1d::fit(
            black_box(&data),
            KernelKind::Gaussian,
            BandwidthRule::Silverman,
        )
        .map_err(|e| e.to_string())?;
        let (grid, dens) = kde
            .evaluate_grid_fft(-5.0, 5.0, 1_024)
            .map_err(|e| e.to_string())?;
        let mut integral = 0.0_f64;
        for (gw, dw) in grid.windows(2).zip(dens.windows(2)) {
            let d0 = dw[0];
            let d1 = dw[1];
            if !d0.is_finite() || !d1.is_finite() || d0 < -1e-12 || d1 < -1e-12 {
                return Err("kde1d_fft_n50k produced non-finite or negative density".to_owned());
            }
            integral += 0.5 * (d0 + d1) * (gw[1] - gw[0]);
        }
        let err = (integral - 1.0).abs();
        if !err.is_finite() || err > 0.03 {
            return Err(format!(
                "kde1d_fft_n50k integral failed: integral={integral:.4}"
            ));
        }
        Ok(Some(err))
    })
}

fn bench_quantile_sorted_and_pearson(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 20_000 } else { 100_000 };
    let rho = 0.7_f64;
    let scale = (1.0 - rho * rho).sqrt();
    let mut rng = SoRng::seed(404);
    let mut u = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let a = rng.standard_normal();
        let b = rng.standard_normal();
        u.push(a);
        v.push(rho * a + scale * b);
    }
    let mut sorted = u.clone();
    sorted.sort_by(f64::total_cmp);
    let qs: Vec<f64> = (1..100).map(|k| (k as f64) * 0.01).collect();
    let (warmup, iters, reps) = if quick { (2, 7, 2) } else { (3, 13, 2) };

    run_case("quantile_sorted_and_pearson", warmup, iters, reps, || {
        let mut prev = f64::NEG_INFINITY;
        for &q in &qs {
            let val = quantile_sorted(black_box(&sorted), q, QuantileMethod::R7)
                .map_err(|e| e.to_string())?;
            if !val.is_finite() || val < prev {
                return Err("quantile_sorted_and_pearson monotonicity failed".to_owned());
            }
            prev = val;
        }
        let r_fast = pearson_corr(black_box(&u), black_box(&v)).map_err(|e| e.to_string())?;
        let r_test = pearson_r(black_box(&u), black_box(&v), Alternative::TwoSided)
            .map_err(|e| e.to_string())?;
        let parity_err = (r_fast - r_test.statistic).abs();
        if !r_fast.is_finite()
            || !r_test.p_value.is_finite()
            || parity_err > 1e-12
            || (r_fast - rho).abs() > 0.05
        {
            return Err(format!(
                "quantile_sorted_and_pearson failed: r={r_fast:.4}, parity={parity_err:.3e}"
            ));
        }
        Ok(Some(parity_err))
    })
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

fn bench_conformal_cqr_and_jackknife_plus(quick: bool) -> Result<BenchStats, String> {
    let (n_cal, n_test) = if quick {
        (2_000, 1_000)
    } else {
        (10_000, 4_000)
    };
    let (n_loo, m_test) = if quick { (160, 160) } else { (500, 400) };
    let mut rng = SoRng::seed(505);

    let mut cal_y = Vec::with_capacity(n_cal);
    let mut cal_q_lo = Vec::with_capacity(n_cal);
    let mut cal_q_hi = Vec::with_capacity(n_cal);
    for _ in 0..n_cal {
        let mu = 2.0 * rng.standard_normal();
        cal_y.push(mu + rng.standard_normal());
        cal_q_lo.push(mu - 1.2);
        cal_q_hi.push(mu + 1.2);
    }
    let mut test_q_lo = Vec::with_capacity(n_test);
    let mut test_q_hi = Vec::with_capacity(n_test);
    for _ in 0..n_test {
        let mu = 2.0 * rng.standard_normal();
        test_q_lo.push(mu - 1.2);
        test_q_hi.push(mu + 1.2);
    }

    let loo_residuals: Vec<f64> = (0..n_loo).map(|_| rng.standard_normal().abs()).collect();
    let loo_preds_mat = Mat::from_fn(m_test, n_loo, |i, _| {
        0.01 * (i as f64) + 0.15 * rng.standard_normal()
    });
    let loo_preds_col_buf = mat_to_col_major(loo_preds_mat.as_ref());
    let loo_preds_col =
        mat_ref_col_major(&loo_preds_col_buf, m_test, n_loo).map_err(|e| e.to_string())?;
    let loo_preds_row_buf = mat_to_row_major(loo_preds_mat.as_ref());
    let loo_preds_row =
        mat_ref_row_major(&loo_preds_row_buf, m_test, n_loo).map_err(|e| e.to_string())?;
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case(
        "conformal_cqr_and_jackknife_plus",
        warmup,
        iters,
        reps,
        || {
            let cqr = cqr_intervals(
                black_box(&cal_y),
                &cal_q_lo,
                &cal_q_hi,
                &test_q_lo,
                &test_q_hi,
                0.1,
            )
            .map_err(|e| e.to_string())?;
            let jp_col = jackknife_plus_intervals(black_box(&loo_residuals), loo_preds_col, 0.1)
                .map_err(|e| e.to_string())?;
            let jp_row = jackknife_plus_intervals(black_box(&loo_residuals), loo_preds_row, 0.1)
                .map_err(|e| e.to_string())?;

            let mut max_diff = 0.0_f64;
            for ((&lo_c, &hi_c), (&lo_r, &hi_r)) in jp_col
                .lower
                .iter()
                .zip(jp_col.upper.iter())
                .zip(jp_row.lower.iter().zip(jp_row.upper.iter()))
            {
                if lo_c > hi_c || !lo_c.is_finite() || !hi_c.is_finite() {
                    return Err("jackknife_plus invalid interval ordering".to_owned());
                }
                max_diff = max_diff.max((lo_c - lo_r).abs()).max((hi_c - hi_r).abs());
            }
            if cqr.len() != n_test
                || cqr.quantile.is_none_or(|q| !q.is_finite())
                || !max_diff.is_finite()
                || max_diff > 1e-12
            {
                return Err(format!(
                    "conformal_cqr_and_jackknife_plus failed: layout_diff={max_diff:.3e}"
                ));
            }
            Ok(Some(max_diff))
        },
    )
}

fn bench_romano_wolf_stepdown(quick: bool) -> Result<BenchStats, String> {
    let (b_boot, s_hyp) = if quick { (1_000, 20) } else { (4_000, 50) };
    let mut rng = SoRng::seed(606);
    let t_obs: Vec<f64> = (0..s_hyp)
        .map(|k| if k < 5 { 4.2 - 0.15 * (k as f64) } else { 0.4 })
        .collect();
    let t_boot_mat = Mat::from_fn(b_boot, s_hyp, |_, _| rng.standard_normal().abs());
    let t_boot_col_buf = mat_to_col_major(t_boot_mat.as_ref());
    let t_boot_col =
        mat_ref_col_major(&t_boot_col_buf, b_boot, s_hyp).map_err(|e| e.to_string())?;
    let t_boot_row_buf = mat_to_row_major(t_boot_mat.as_ref());
    let t_boot_row =
        mat_ref_row_major(&t_boot_row_buf, b_boot, s_hyp).map_err(|e| e.to_string())?;
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("romano_wolf_stepdown", warmup, iters, reps, || {
        let p_col = romano_wolf_stepdown(black_box(&t_obs), black_box(t_boot_col))
            .map_err(|e| e.to_string())?;
        let p_row = romano_wolf_stepdown(black_box(&t_obs), black_box(t_boot_row))
            .map_err(|e| e.to_string())?;
        let max_diff = p_col
            .iter()
            .zip(p_row.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let valid_probs = p_col
            .iter()
            .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p));
        if !valid_probs || p_col[0] > 0.05 || !max_diff.is_finite() || max_diff > 1e-13 {
            return Err(format!(
                "romano_wolf_stepdown failed: p0={:.4}, layout_diff={max_diff:.3e}",
                p_col[0]
            ));
        }
        Ok(Some(max_diff))
    })
}

fn bench_welford_accumulator_100k(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 25_000 } else { 100_000 };
    let mut rng = SoRng::seed(707);
    let data: Vec<f64> = (0..n).map(|_| 1e9 + rng.standard_normal()).collect();
    let ref_mean = mean(&data).map_err(|e| e.to_string())?;
    let ref_var = variance(&data, 1).map_err(|e| e.to_string())?;
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("welford_accumulator_100k", warmup, iters, reps, || {
        let mut acc = WelfordAccumulator::new();
        for &v in black_box(&data) {
            acc.update(v).map_err(|e| e.to_string())?;
        }
        let m = acc.mean().map_err(|e| e.to_string())?;
        let v = acc.variance(1).map_err(|e| e.to_string())?;
        let err = ((m - ref_mean).abs() / ref_mean.abs().max(1.0)).max((v - ref_var).abs());
        if !err.is_finite() || err > 1e-6 {
            return Err(format!("welford_accumulator_100k failed: err={err:.3e}"));
        }
        Ok(Some(err))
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
    let cases: [(&str, CaseFn); 7] = [
        ("kendall_tau_n20k", bench_kendall_tau_n20k),
        ("mann_whitney_u_n50k", bench_mann_whitney_u_n50k),
        ("kde1d_fft_n50k", bench_kde1d_fft_n50k),
        (
            "quantile_sorted_and_pearson",
            bench_quantile_sorted_and_pearson,
        ),
        (
            "conformal_cqr_and_jackknife_plus",
            bench_conformal_cqr_and_jackknife_plus,
        ),
        ("romano_wolf_stepdown", bench_romano_wolf_stepdown),
        ("welford_accumulator_100k", bench_welford_accumulator_100k),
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
