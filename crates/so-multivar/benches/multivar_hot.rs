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
use so_dist::{ContinuousDist, GeneralizedExtremeValue, GeneralizedPareto};
use so_linalg::{
    Mat, MatRef, mat_ref_col_major, mat_ref_row_major, mat_to_row_major, max_asymmetry,
};
use so_multivar::{
    EvtMethod, GaussianMixture, GevFit, GmmConfig, GmmCovType, GpdFit, Pca, RandomizedPca,
    SemConfig, SemModel, SemModelSpec, ledoit_wolf_cov,
};

const CRATE_NAME: &str = "so-multivar";
const BENCH_NAME: &str = "multivar_hot";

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

fn make_factor_matrix(n: usize, p: usize, seed: u64) -> Mat<f64> {
    let mut rng = SoRng::seed(seed);
    let f1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let f2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    Mat::from_fn(n, p, |i, j| {
        let load1 = 0.7 * (((j % 7) as f64) - 3.0) / 3.0;
        let load2 = 0.5 * if j.is_multiple_of(2) { 1.0 } else { -1.0 };
        load1 * f1[i] + load2 * f2[i] + 0.8 * rng.standard_normal()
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

fn bench_ledoit_wolf_cov_col_major(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (1_000, 32) } else { (4_000, 64) };
    let x_mat = make_factor_matrix(n, p, 101);
    let x_col_buf = mat_to_col_major(x_mat.as_ref());
    let x_col = mat_ref_col_major(&x_col_buf, n, p).map_err(|e| e.to_string())?;
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("ledoit_wolf_cov_col_major", warmup, iters, reps, || {
        let res = ledoit_wolf_cov(black_box(x_col)).map_err(|e| e.to_string())?;
        let asym = max_asymmetry(res.covariance.as_ref()).map_err(|e| e.to_string())?;
        let diag_ok = (0..p).all(|j| {
            let v = res.covariance[(j, j)];
            v.is_finite() && v > 0.0
        });
        if !diag_ok
            || !res.shrinkage.is_finite()
            || !(0.0..=1.0).contains(&res.shrinkage)
            || !res.target_scale.is_finite()
            || res.target_scale <= 0.0
            || asym > 1e-12
        {
            return Err(format!(
                "ledoit_wolf_cov_col_major failed: shrink={:.4}, asym={asym:.3e}",
                res.shrinkage
            ));
        }
        Ok(Some(asym))
    })
}

fn bench_ledoit_wolf_cov_row_major(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (1_000, 32) } else { (4_000, 64) };
    let x_col = make_factor_matrix(n, p, 101);
    let x_row_buf = mat_to_row_major(x_col.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, n, p).map_err(|e| e.to_string())?;
    let ref_res = ledoit_wolf_cov(x_col.as_ref()).map_err(|e| e.to_string())?;
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("ledoit_wolf_cov_row_major", warmup, iters, reps, || {
        let res = ledoit_wolf_cov(black_box(x_row)).map_err(|e| e.to_string())?;
        let mut max_diff = (res.shrinkage - ref_res.shrinkage)
            .abs()
            .max((res.target_scale - ref_res.target_scale).abs());
        for j in 0..p {
            for i in 0..p {
                max_diff =
                    max_diff.max((res.covariance[(i, j)] - ref_res.covariance[(i, j)]).abs());
            }
        }
        if !max_diff.is_finite() || max_diff > 1e-10 {
            return Err(format!(
                "ledoit_wolf_cov_row_major layout parity failed: max_diff={max_diff:.3e}"
            ));
        }
        Ok(Some(max_diff))
    })
}

fn bench_gmm_full_k3_n5k_p20(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (1_500, 12) } else { (5_000, 20) };
    let mut rng = SoRng::seed(202);
    let mut x = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        let cluster = i % 3;
        let common = 0.4 * rng.standard_normal();
        for j in 0..p {
            let shift = if j < 3 {
                match cluster {
                    0 => -3.5,
                    2 => 3.5,
                    _ => 0.0,
                }
            } else {
                0.0
            };
            x[(i, j)] = shift + common + 0.9 * rng.standard_normal();
        }
    }
    let cfg = GmmConfig {
        n_init: if quick { 2 } else { 3 },
        max_iter: 100,
        tol: 1e-5,
        reg_covar: 1e-5,
        seed: 42,
    };
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 7, 1) };

    run_case("gmm_full_k3_n5k_p20", warmup, iters, reps, || {
        let gmm = GaussianMixture::fit(black_box(x.as_ref()), 3, GmmCovType::Full, &cfg)
            .map_err(|e| e.to_string())?;
        let w_sum: f64 = gmm.weights.iter().sum();
        let w_err = (w_sum - 1.0).abs();
        let balanced = gmm.weights.iter().all(|&w| w > 0.15 && w < 0.55);
        if !gmm.converged
            || !gmm.log_likelihood.is_finite()
            || !w_err.is_finite()
            || w_err > 1e-10
            || !balanced
        {
            return Err(format!(
                "gmm_full_k3_n5k_p20 failed: conv={}, w_sum={w_sum:.6}, weights={:?}",
                gmm.converged, gmm.weights
            ));
        }
        Ok(Some(w_err))
    })
}

fn bench_randomized_pca_n5k_p32(quick: bool) -> Result<BenchStats, String> {
    let (n, p, k) = if quick {
        (1_500, 24, 6)
    } else {
        (5_000, 32, 8)
    };
    let mut rng = SoRng::seed(303);
    let factors = Mat::from_fn(n, k, |_, _| rng.standard_normal());
    let loadings = Mat::from_fn(k, p, |r, _| {
        let scale = 3.0 / ((r + 1) as f64).sqrt();
        scale * rng.standard_normal()
    });
    let mut x = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        for j in 0..p {
            let mut s = 0.0_f64;
            for r in 0..k {
                s += factors[(i, r)] * loadings[(r, j)];
            }
            x[(i, j)] = s + 0.25 * rng.standard_normal();
        }
    }
    let pca_ref = Pca::fit(x.as_ref(), k, false).map_err(|e| e.to_string())?;
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("randomized_pca_n5k_p32", warmup, iters, reps, || {
        let rpca =
            RandomizedPca::fit(black_box(x.as_ref()), k, 8, 2, 42).map_err(|e| e.to_string())?;
        let sv_rel_err = rpca
            .singular_values
            .iter()
            .zip(pca_ref.singular_values.iter())
            .map(|(&a, &b)| (a - b).abs() / b.max(1e-12))
            .fold(0.0_f64, f64::max);
        if !sv_rel_err.is_finite() || sv_rel_err > 1e-2 {
            return Err(format!(
                "randomized_pca_n5k_p32 accuracy failed: sv_rel_err={sv_rel_err:.3e}"
            ));
        }
        Ok(Some(sv_rel_err))
    })
}

fn bench_sem_cfa_ml_fit(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 800 } else { 2_500 };
    let mut rng = SoRng::seed(404);
    let mut data = Mat::<f64>::zeros(n, 6);
    for i in 0..n {
        let f1 = rng.standard_normal();
        let f2 = 0.4 * f1 + (1.0 - 0.16_f64).sqrt() * rng.standard_normal();
        data[(i, 0)] = 1.0 * f1 + 0.6 * rng.standard_normal();
        data[(i, 1)] = 0.8 * f1 + 0.6 * rng.standard_normal();
        data[(i, 2)] = 0.9 * f1 + 0.6 * rng.standard_normal();
        data[(i, 3)] = 1.0 * f2 + 0.6 * rng.standard_normal();
        data[(i, 4)] = 0.75 * f2 + 0.6 * rng.standard_normal();
        data[(i, 5)] = 1.1 * f2 + 0.6 * rng.standard_normal();
    }
    let syntax = "f1 =~ x1 + x2 + x3\nf2 =~ x4 + x5 + x6";
    let spec = SemModelSpec::parse(syntax).map_err(|e| e.to_string())?;
    let cols = ["x1", "x2", "x3", "x4", "x5", "x6"];
    let cfg = SemConfig::default();
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("sem_cfa_ml_fit", warmup, iters, reps, || {
        let fit = SemModel::fit(&spec, black_box(data.as_ref()), &cols, &cfg)
            .map_err(|e| e.to_string())?;
        let srmr = fit.fit_indices.srmr;
        if !fit.converged
            || !srmr.is_finite()
            || fit.fit_indices.cfi < 0.95
            || fit.fit_indices.rmsea > 0.08
            || srmr > 0.06
        {
            return Err(format!(
                "sem_cfa_ml_fit failed: conv={}, cfi={:.4}, rmsea={:.4}, srmr={srmr:.4}",
                fit.converged, fit.fit_indices.cfi, fit.fit_indices.rmsea
            ));
        }
        Ok(Some(srmr))
    })
}

fn bench_gev_gpd_evt_mle(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 1_000 } else { 4_000 };
    let mut rng = SoRng::seed(505);
    let gev_true = GeneralizedExtremeValue::new(10.0, 2.0, 0.2).map_err(|e| e.to_string())?;
    let maxima = gev_true.sample_vec(&mut rng, n);

    let gpd_true = GeneralizedPareto::new(1.0, 2.0, 0.25).map_err(|e| e.to_string())?;
    let mut pot_data = Vec::with_capacity(2 * n);
    for _ in 0..n {
        pot_data.push(rng.next_f64());
    }
    for _ in 0..n {
        pot_data.push(gpd_true.sample(&mut rng));
    }
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("gev_gpd_evt_mle", warmup, iters, reps, || {
        let gev = GevFit::fit(black_box(&maxima), EvtMethod::Mle).map_err(|e| e.to_string())?;
        let gpd =
            GpdFit::fit(black_box(&pot_data), 1.0, EvtMethod::Mle).map_err(|e| e.to_string())?;
        let param_err = (gev.loc - 10.0)
            .abs()
            .max((gev.scale - 2.0).abs())
            .max((gev.shape - 0.2).abs())
            .max((gpd.scale - 2.0).abs())
            .max((gpd.shape - 0.25).abs());
        if !gev.converged || !gpd.converged || !param_err.is_finite() || param_err > 0.45 {
            return Err(format!(
                "gev_gpd_evt_mle failed: gev_conv={}, gpd_conv={}, param_err={param_err:.3e}",
                gev.converged, gpd.converged
            ));
        }
        Ok(Some(param_err))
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
        ("ledoit_wolf_cov_col_major", bench_ledoit_wolf_cov_col_major),
        ("ledoit_wolf_cov_row_major", bench_ledoit_wolf_cov_row_major),
        ("gmm_full_k3_n5k_p20", bench_gmm_full_k3_n5k_p20),
        ("randomized_pca_n5k_p32", bench_randomized_pca_n5k_p32),
        ("sem_cfa_ml_fit", bench_sem_cfa_ml_fit),
        ("gev_gpd_evt_mle", bench_gev_gpd_evt_mle),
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
