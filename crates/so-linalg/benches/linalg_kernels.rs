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
use so_linalg::{
    CholeskySolver, ColPivQrSolver, HdfeSpec, Mat, SparseCsc, SvdSolver, col_ref_from_slice,
    frobenius_norm, gram_xtx, max_asymmetry, solve_banded_spd,
};

const CRATE_NAME: &str = "so-linalg";
const BENCH_NAME: &str = "linalg_kernels";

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

fn bench_gram_xtx_dense(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (2_000, 32) } else { (10_000, 64) };
    let mut rng = SoRng::seed(101);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let frob_sq = frobenius_norm(x.as_ref())
        .map_err(|e| e.to_string())?
        .powi(2);
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 13, 1) };

    run_case("gram_xtx_dense", warmup, iters, reps, || {
        let g = gram_xtx(black_box(x.as_ref())).map_err(|e| e.to_string())?;
        let asym = max_asymmetry(g.as_ref()).map_err(|e| e.to_string())?;
        let tr: f64 = (0..p).map(|j| g[(j, j)]).sum();
        let rel_tr_err = (tr - frob_sq).abs() / frob_sq.max(1.0);
        let max_err = asym.max(rel_tr_err);
        if !max_err.is_finite() || max_err > 1e-9 {
            return Err(format!("gram_xtx_dense accuracy failed: {max_err:.3e}"));
        }
        Ok(Some(max_err))
    })
}

fn bench_col_piv_qr_ls(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (1_000, 24) } else { (4_000, 48) };
    let mut rng = SoRng::seed(202);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.5 * ((j as f64) - 0.5 * (p as f64)) / (p as f64))
        .collect();
    let mut y = vec![0.0_f64; n];
    for (i, yi) in y.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for (j, &bj) in beta_true.iter().enumerate() {
            s += x[(i, j)] * bj;
        }
        *yi = s;
    }
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("col_piv_qr_ls", warmup, iters, reps, || {
        let qr = ColPivQrSolver::factor(black_box(x.as_ref()), None).map_err(|e| e.to_string())?;
        let beta_hat = qr
            .solve_ls(col_ref_from_slice(&y))
            .map_err(|e| e.to_string())?;
        let max_err = beta_true
            .iter()
            .enumerate()
            .map(|(j, &bt)| (beta_hat[j] - bt).abs())
            .fold(0.0_f64, f64::max);
        if qr.rank() != p || !max_err.is_finite() || max_err > 1e-10 {
            return Err(format!(
                "col_piv_qr_ls accuracy failed: rank={}, max_abs_err={max_err:.3e}",
                qr.rank()
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_cholesky_factor_solve(quick: bool) -> Result<BenchStats, String> {
    let d = if quick { 128 } else { 384 };
    let mut rng = SoRng::seed(303);
    let m = Mat::from_fn(d, d, |_, _| rng.standard_normal() / (d as f64).sqrt());
    let mut a = gram_xtx(m.as_ref()).map_err(|e| e.to_string())?;
    for i in 0..d {
        a[(i, i)] += 2.0;
    }
    let x_true: Vec<f64> = (0..d).map(|_| rng.standard_normal()).collect();
    let mut b = vec![0.0_f64; d];
    for (i, bi) in b.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for (j, &xj) in x_true.iter().enumerate() {
            s += a[(i, j)] * xj;
        }
        *bi = s;
    }
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("cholesky_factor_solve", warmup, iters, reps, || {
        let chol = CholeskySolver::factor(black_box(a.as_ref())).map_err(|e| e.to_string())?;
        let x_hat = chol
            .solve(col_ref_from_slice(&b))
            .map_err(|e| e.to_string())?;
        let max_err = x_true
            .iter()
            .enumerate()
            .map(|(i, &xt)| (x_hat[i] - xt).abs())
            .fold(0.0_f64, f64::max);
        if !chol.log_det().is_finite() || !max_err.is_finite() || max_err > 1e-9 {
            return Err(format!(
                "cholesky_factor_solve accuracy failed: max_abs_err={max_err:.3e}"
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_svd_thin_factor(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (400, 32) } else { (1_500, 64) };
    let mut rng = SoRng::seed(404);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let frob_sq = frobenius_norm(x.as_ref())
        .map_err(|e| e.to_string())?
        .powi(2);
    let (warmup, iters, reps) = if quick { (2, 5, 1) } else { (2, 9, 1) };

    run_case("svd_thin_factor", warmup, iters, reps, || {
        let svd = SvdSolver::factor_thin(black_box(x.as_ref())).map_err(|e| e.to_string())?;
        let s_sq: f64 = svd.singular_values().iter().map(|&s| s * s).sum();
        let rel_err = (s_sq - frob_sq).abs() / frob_sq.max(1.0);
        if !rel_err.is_finite() || rel_err > 1e-10 {
            return Err(format!(
                "svd_thin_factor accuracy failed: rel_err={rel_err:.3e}"
            ));
        }
        Ok(Some(rel_err))
    })
}

fn bench_hdfe_two_way_demean(quick: bool) -> Result<BenchStats, String> {
    let (n, g1_count, g2_count) = if quick {
        (4_000, 200, 40)
    } else {
        (25_000, 1_000, 100)
    };
    let mut rng = SoRng::seed(505);
    let mut g1 = Vec::with_capacity(n);
    let mut g2 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    for i in 0..n {
        let u = i % g1_count;
        let t = (i / g1_count + (i * 7)) % g2_count;
        g1.push(u);
        g2.push(t);
        let fe1 = ((u % 17) as f64) * 0.25;
        let fe2 = ((t % 11) as f64) * -0.15;
        let v1 = rng.standard_normal() + 0.3 * fe1;
        let v2 = rng.standard_normal() + 0.2 * fe2;
        x1.push(v1);
        x2.push(v2);
        y.push(fe1 + fe2 + 1.5 * v1 - 0.8 * v2 + 0.5 * rng.standard_normal());
    }
    let spec = HdfeSpec::new(&[&g1, &g2])
        .map_err(|e| e.to_string())?
        .with_tol(1e-10)
        .map_err(|e| e.to_string())?;
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("hdfe_two_way_demean", warmup, iters, reps, || {
        let prep = spec.prepare().map_err(|e| e.to_string())?;
        let (demeaned, _iters, max_res) = prep
            .demean_slices(black_box(&[&y, &x1, &x2]))
            .map_err(|e| e.to_string())?;
        if demeaned.len() != 3 || !max_res.is_finite() || max_res > 1e-8 {
            return Err(format!(
                "hdfe_two_way_demean accuracy failed: max_res={max_res:.3e}"
            ));
        }
        Ok(Some(max_res))
    })
}

fn bench_sparse_spd_cg_and_banded(quick: bool) -> Result<BenchStats, String> {
    let n_band = if quick { 4_096 } else { 16_384 };
    let n_cg = if quick { 512 } else { 2_048 };
    let mut rng = SoRng::seed(606);

    // Pentadiagonal SPD matrix: diag = 6, sub1 = -1.5, sub2 = 0.25.
    let lower_bands = vec![
        vec![6.0_f64; n_band],
        vec![-1.5_f64; n_band.saturating_sub(1)],
        vec![0.25_f64; n_band.saturating_sub(2)],
    ];
    let x_band_true: Vec<f64> = (0..n_band).map(|_| rng.standard_normal()).collect();
    let mut b_band = vec![0.0_f64; n_band];
    for i in 0..n_band {
        let mut s = 6.0 * x_band_true[i];
        if i >= 1 {
            s += -1.5 * x_band_true[i - 1];
        }
        if i + 1 < n_band {
            s += -1.5 * x_band_true[i + 1];
        }
        if i >= 2 {
            s += 0.25 * x_band_true[i - 2];
        }
        if i + 2 < n_band {
            s += 0.25 * x_band_true[i + 2];
        }
        b_band[i] = s;
    }

    // Sparse SPD tridiagonal + periodic coupling for CG.
    let mut triplets = Vec::with_capacity(n_cg * 4);
    for i in 0..n_cg {
        triplets.push((i, i, 5.0_f64));
        if i + 1 < n_cg {
            triplets.push((i, i + 1, -1.0_f64));
            triplets.push((i + 1, i, -1.0_f64));
        }
    }
    let sp = SparseCsc::from_triplets(n_cg, n_cg, &triplets).map_err(|e| e.to_string())?;
    let x_cg_true: Vec<f64> = (0..n_cg).map(|_| rng.standard_normal()).collect();
    let b_cg = sp.spmv(&x_cg_true).map_err(|e| e.to_string())?;

    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 13, 1) };

    run_case("sparse_spd_cg_and_banded", warmup, iters, reps, || {
        let x_band = solve_banded_spd(black_box(&lower_bands), black_box(&b_band))
            .map_err(|e| e.to_string())?;
        let x_cg = sp
            .solve_spd_cg(black_box(&b_cg), 1e-11, 500)
            .map_err(|e| e.to_string())?;
        let err_band = x_band
            .iter()
            .zip(x_band_true.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let err_cg = x_cg
            .iter()
            .zip(x_cg_true.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_err = err_band.max(err_cg);
        if !max_err.is_finite() || max_err > 1e-7 {
            return Err(format!(
                "sparse_spd_cg_and_banded accuracy failed: max_abs_err={max_err:.3e}"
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
    let cases: [(&str, CaseFn); 6] = [
        ("gram_xtx_dense", bench_gram_xtx_dense),
        ("col_piv_qr_ls", bench_col_piv_qr_ls),
        ("cholesky_factor_solve", bench_cholesky_factor_solve),
        ("svd_thin_factor", bench_svd_thin_factor),
        ("hdfe_two_way_demean", bench_hdfe_two_way_demean),
        ("sparse_spd_cg_and_banded", bench_sparse_spd_cg_and_banded),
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
