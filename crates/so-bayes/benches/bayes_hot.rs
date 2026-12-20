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

use so_bayes::{
    AdviConfig, AdviMode, BayesLinearConfig, CompiledBayesModel, LaplaceConfig, ModelBuilder,
    NutsConfig, PathfinderConfig, bayesian_linear_regression, fit_advi, fit_laplace,
    fit_pathfinder, hierarchical_normal_model, r_hat, sample_nuts,
};
use so_core::SoRng;
use so_linalg::Mat;
use so_special::expit;

const CRATE_NAME: &str = "so-bayes";
const BENCH_NAME: &str = "bayes_hot";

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

fn build_logistic_model(
    n: usize,
    p: usize,
    seed: u64,
) -> Result<(CompiledBayesModel, Vec<f64>), String> {
    let mut rng = SoRng::seed(seed);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.55 * if j % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            if rng.next_f64() < expit(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();

    let mut mb = ModelBuilder::new();
    let beta = mb
        .normal_vec("beta", p, 0.0, 2.5)
        .map_err(|e| e.to_string())?;
    mb.observe_linear_bernoulli_logit("y", x.as_ref(), beta.vars(), None, &y)
        .map_err(|e| e.to_string())?;
    let model = mb.compile().map_err(|e| e.to_string())?;
    Ok((model, beta_true))
}

fn bench_nuts_linear_regression(quick: bool) -> Result<BenchStats, String> {
    let (n, p, n_chains, n_warmup, n_draws) = if quick {
        (160, 4, 2, 100, 100)
    } else {
        (400, 6, 4, 250, 250)
    };
    let mut rng = SoRng::seed(101);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let intercept_true = 1.2_f64;
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.7 * if j % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = intercept_true + (0..p).map(|j| x[(i, j)] * beta_true[j]).sum::<f64>();
            mu + 0.6 * rng.standard_normal()
        })
        .collect();

    let cfg = BayesLinearConfig {
        nuts: NutsConfig {
            n_chains,
            n_warmup,
            n_draws,
            max_treedepth: 7,
            seed: 42,
            ..NutsConfig::default()
        },
        ..BayesLinearConfig::default()
    };
    let (warmup, iters, reps) = if quick { (1, 3, 1) } else { (1, 5, 1) };

    run_case("nuts_linear_regression", warmup, iters, reps, || {
        let res = bayesian_linear_regression(black_box(x.as_ref()), black_box(&y), &cfg)
            .map_err(|e| e.to_string())?;
        let mut max_err = 0.0_f64;
        for (j, &bt) in beta_true.iter().enumerate() {
            let name = format!("beta[{j}]");
            let row = res
                .summary
                .get(&name)
                .ok_or_else(|| format!("missing summary param {name}"))?;
            max_err = max_err.max((row.mean - bt).abs());
        }
        if !max_err.is_finite() || !res.loo.elpd_loo.is_finite() || max_err > 0.45 {
            return Err(format!(
                "nuts_linear_regression accuracy failed: max_err={max_err:.3e}"
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_nuts_eight_schools_ncp(quick: bool) -> Result<BenchStats, String> {
    let y = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
    let sigma = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];
    let model = hierarchical_normal_model(&y, &sigma, false).map_err(|e| e.to_string())?;
    let cfg = NutsConfig {
        n_chains: if quick { 2 } else { 4 },
        n_warmup: if quick { 150 } else { 400 },
        n_draws: if quick { 150 } else { 400 },
        target_accept: 0.90,
        max_treedepth: 8,
        seed: 77,
        ..NutsConfig::default()
    };
    let (warmup, iters, reps) = if quick { (1, 3, 1) } else { (1, 5, 1) };

    run_case("nuts_eight_schools_ncp", warmup, iters, reps, || {
        let idata = sample_nuts(black_box(&model), &cfg).map_err(|e| e.to_string())?;
        let mu_chains = idata.param_chains("mu").map_err(|e| e.to_string())?;
        let rhat_mu = r_hat(&mu_chains).map_err(|e| e.to_string())?;
        let mu_flat = idata.param_flat("mu").map_err(|e| e.to_string())?;
        let mu_mean = mu_flat.iter().sum::<f64>() / (mu_flat.len() as f64);
        let err = (mu_mean - 4.4).abs();
        if !rhat_mu.is_finite() || rhat_mu > 1.25 || !err.is_finite() || err > 5.0 {
            return Err(format!(
                "nuts_eight_schools_ncp sanity failed: mu={mu_mean}, rhat={rhat_mu}"
            ));
        }
        Ok(Some(err))
    })
}

fn bench_advi_meanfield_logistic(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (240, 5) } else { (600, 8) };
    let (model, beta_true) = build_logistic_model(n, p, 303)?;
    let cfg = AdviConfig {
        mode: AdviMode::MeanField,
        max_iter: if quick { 400 } else { 1_200 },
        n_draws: if quick { 200 } else { 500 },
        seed: 42,
        ..AdviConfig::default()
    };
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 7, 1) };

    run_case("advi_meanfield_logistic", warmup, iters, reps, || {
        let res = fit_advi(black_box(&model), &cfg).map_err(|e| e.to_string())?;
        let max_err = res
            .mean
            .iter()
            .zip(beta_true.iter())
            .map(|(&m, &bt)| (m - bt).abs())
            .fold(0.0_f64, f64::max);
        if !res.final_elbo.is_finite() || !max_err.is_finite() || max_err > 0.85 {
            return Err(format!(
                "advi_meanfield_logistic failed: elbo={}, max_err={max_err:.3e}",
                res.final_elbo
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_pathfinder_multipath_logistic(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (240, 5) } else { (600, 8) };
    let (model, beta_true) = build_logistic_model(n, p, 404)?;
    let cfg = PathfinderConfig {
        n_paths: if quick { 2 } else { 4 },
        max_iter: if quick { 80 } else { 150 },
        draws_per_path: if quick { 150 } else { 300 },
        n_draws: if quick { 200 } else { 500 },
        seed: 42,
        ..PathfinderConfig::default()
    };
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 7, 1) };

    run_case("pathfinder_multipath_logistic", warmup, iters, reps, || {
        let res = fit_pathfinder(black_box(&model), &cfg).map_err(|e| e.to_string())?;
        let max_err = res
            .mean
            .iter()
            .zip(beta_true.iter())
            .map(|(&m, &bt)| (m - bt).abs())
            .fold(0.0_f64, f64::max);
        if !res.best_elbo.is_finite() || !max_err.is_finite() || max_err > 0.85 {
            return Err(format!(
                "pathfinder_multipath_logistic failed: elbo={}, max_err={max_err:.3e}",
                res.best_elbo
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_laplace_exact_hessian(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (240, 5) } else { (600, 8) };
    let (model, beta_true) = build_logistic_model(n, p, 505)?;
    let cfg = LaplaceConfig {
        n_draws: if quick { 200 } else { 500 },
        seed: 42,
        ..LaplaceConfig::default()
    };
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 9, 1) };

    run_case("laplace_exact_hessian", warmup, iters, reps, || {
        let res = fit_laplace(black_box(&model), &cfg).map_err(|e| e.to_string())?;
        let max_err = res
            .mode_unconstrained
            .iter()
            .zip(beta_true.iter())
            .map(|(&m, &bt)| (m - bt).abs())
            .fold(0.0_f64, f64::max);
        if !max_err.is_finite() || max_err > 0.75 {
            return Err(format!(
                "laplace_exact_hessian failed: max_err={max_err:.3e}"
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
        ("nuts_linear_regression", bench_nuts_linear_regression),
        ("nuts_eight_schools_ncp", bench_nuts_eight_schools_ncp),
        ("advi_meanfield_logistic", bench_advi_meanfield_logistic),
        (
            "pathfinder_multipath_logistic",
            bench_pathfinder_multipath_logistic,
        ),
        ("laplace_exact_hessian", bench_laplace_exact_hessian),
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
