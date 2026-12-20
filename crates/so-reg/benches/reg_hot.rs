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

use so_core::{SoRng, VcovKind};
use so_linalg::Mat;
use so_optim::CoordinateDescentConfig;
use so_reg::{
    ElasticNetModel, GlmConfig, GlmFamily, GlmLink, GlmModel, LmmConfig, LmmModel, OlsModel,
    QuantRegConfig, QuantRegModel, RidgeModel, VcovRequest,
};
use so_special::expit;

const CRATE_NAME: &str = "so-reg";
const BENCH_NAME: &str = "reg_hot";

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

fn sample_poisson(rng: &mut SoRng, lambda: f64) -> f64 {
    let limit = (-lambda).exp();
    let mut k = 0_u32;
    let mut p = 1.0_f64;
    loop {
        k += 1;
        p *= rng.next_f64_open01();
        if p <= limit {
            return f64::from(k - 1);
        }
    }
}

fn bench_ols_fit_hc3(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (2_000, 12) } else { (10_000, 24) };
    let mut rng = SoRng::seed(101);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta_true: Vec<f64> = (0..p)
        .map(|j| {
            if j == 0 {
                1.5
            } else {
                0.4 * if j % 2 == 0 { 1.0 } else { -1.0 }
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            mu + 0.8 * rng.standard_normal()
        })
        .collect();
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("ols_fit_hc3", warmup, iters, reps, || {
        let fit =
            OlsModel::fit(black_box(x.as_ref()), black_box(&y), None).map_err(|e| e.to_string())?;
        let req = VcovRequest::new(VcovKind::HC3, fit.df_resid).with_hat_diag(&fit.hat_diag);
        let fit_hc3 = fit.with_vcov(x.as_ref(), &req).map_err(|e| e.to_string())?;

        // Check exact normal-equation orthogonality ||X^T e||_inf / n.
        let mut max_orth = 0.0_f64;
        for j in 0..p {
            let dot_je: f64 = (0..n).map(|i| x[(i, j)] * fit_hc3.residuals[i]).sum();
            max_orth = max_orth.max(dot_je.abs() / (n as f64));
        }
        let coef_err = fit_hc3
            .coefficients
            .iter()
            .zip(beta_true.iter())
            .map(|(&b, &bt)| (b - bt).abs())
            .fold(0.0_f64, f64::max);
        if !max_orth.is_finite()
            || max_orth > 1e-10
            || coef_err > 0.25
            || fit_hc3
                .std_errors
                .iter()
                .any(|&s| !s.is_finite() || s <= 0.0)
        {
            return Err(format!(
                "ols_fit_hc3 accuracy failed: orth={max_orth:.3e}, coef_err={coef_err:.3e}"
            ));
        }
        Ok(Some(max_orth))
    })
}

fn bench_glm_binomial_logit_irls(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (2_000, 10) } else { (10_000, 16) };
    let mut rng = SoRng::seed(202);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta_true: Vec<f64> = (0..p)
        .map(|j| {
            if j == 0 {
                -0.2
            } else {
                0.35 * if j % 2 == 0 { 1.0 } else { -1.0 }
            }
        })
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
    let cfg = GlmConfig::new(GlmFamily::Binomial).with_link(GlmLink::Logit);
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("glm_binomial_logit_irls", warmup, iters, reps, || {
        let fit = GlmModel::fit(black_box(x.as_ref()), black_box(&y), &cfg, None)
            .map_err(|e| e.to_string())?;
        // Canonical logit MLE score condition: X^T (y - mu) = 0.
        let mut max_score = 0.0_f64;
        for j in 0..p {
            let s: f64 = (0..n).map(|i| x[(i, j)] * (y[i] - fit.mu[i])).sum();
            max_score = max_score.max(s.abs() / (n as f64));
        }
        if !fit.converged || !max_score.is_finite() || max_score > 1e-6 {
            return Err(format!(
                "glm_binomial_logit_irls failed: converged={}, score={max_score:.3e}",
                fit.converged
            ));
        }
        Ok(Some(max_score))
    })
}

fn bench_glm_poisson_log_irls(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (2_000, 10) } else { (10_000, 16) };
    let mut rng = SoRng::seed(303);
    let x = Mat::from_fn(n, p, |_, j| {
        if j == 0 {
            1.0
        } else {
            0.35 * rng.standard_normal()
        }
    });
    let beta_true: Vec<f64> = (0..p)
        .map(|j| {
            if j == 0 {
                0.8
            } else {
                0.25 * if j % 2 == 0 { 1.0 } else { -1.0 }
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            sample_poisson(&mut rng, eta.clamp(-2.0, 2.2).exp())
        })
        .collect();
    let cfg = GlmConfig::new(GlmFamily::Poisson).with_link(GlmLink::Log);
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("glm_poisson_log_irls", warmup, iters, reps, || {
        let fit = GlmModel::fit(black_box(x.as_ref()), black_box(&y), &cfg, None)
            .map_err(|e| e.to_string())?;
        // Canonical Poisson log-link MLE score condition: X^T (y - mu) = 0.
        let mut max_score = 0.0_f64;
        for j in 0..p {
            let s: f64 = (0..n).map(|i| x[(i, j)] * (y[i] - fit.mu[i])).sum();
            max_score = max_score.max(s.abs() / (n as f64));
        }
        if !fit.converged || !max_score.is_finite() || max_score > 1e-6 {
            return Err(format!(
                "glm_poisson_log_irls failed: converged={}, score={max_score:.3e}",
                fit.converged
            ));
        }
        Ok(Some(max_score))
    })
}

fn bench_lmm_reml_random_intercept(quick: bool) -> Result<BenchStats, String> {
    let (n_groups, per_group, p) = if quick { (50, 20, 4) } else { (100, 40, 6) };
    let n = n_groups * per_group;
    let mut rng = SoRng::seed(404);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let z = Mat::from_fn(n, 1, |_, _| 1.0);
    let groups: Vec<usize> = (0..n).map(|i| i / per_group).collect();
    let re: Vec<f64> = (0..n_groups).map(|_| 0.9 * rng.standard_normal()).collect();
    let beta_true: Vec<f64> = (0..p)
        .map(|j| if j == 0 { 2.0 } else { 0.6 * (j as f64) })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            mu + re[groups[i]] + 0.7 * rng.standard_normal()
        })
        .collect();
    let cfg = LmmConfig::default();
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 9, 1) };

    run_case("lmm_reml_random_intercept", warmup, iters, reps, || {
        let fit = LmmModel::fit(
            black_box(x.as_ref()),
            black_box(&y),
            z.as_ref(),
            &groups,
            &cfg,
            None,
        )
        .map_err(|e| e.to_string())?;
        let slope_err = fit
            .beta
            .iter()
            .skip(1)
            .zip(beta_true.iter().skip(1))
            .map(|(&b, &bt)| (b - bt).abs())
            .fold(0.0_f64, f64::max);
        if !fit.sigma2.is_finite() || fit.sigma2 <= 0.0 || !slope_err.is_finite() || slope_err > 0.3
        {
            return Err(format!(
                "lmm_reml_random_intercept failed: sigma2={}, slope_err={slope_err:.3e}",
                fit.sigma2
            ));
        }
        Ok(Some(slope_err))
    })
}

fn bench_ridge_and_elastic_net(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (1_000, 32) } else { (4_000, 64) };
    let mut rng = SoRng::seed(505);
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let beta_true: Vec<f64> = (0..p)
        .map(|j| {
            if j < 6 {
                0.8 * if j % 2 == 0 { 1.0 } else { -1.0 }
            } else {
                0.0
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            1.2 + mu + 0.6 * rng.standard_normal()
        })
        .collect();
    let lambda = 5.0_f64;
    let cd_cfg = CoordinateDescentConfig {
        alpha: 0.5,
        ..CoordinateDescentConfig::default()
    };
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("ridge_and_elastic_net", warmup, iters, reps, || {
        let ridge = RidgeModel::fit(black_box(x.as_ref()), black_box(&y), lambda, true)
            .map_err(|e| e.to_string())?;
        let enet = ElasticNetModel::fit(black_box(x.as_ref()), black_box(&y), 0.08, &cd_cfg)
            .map_err(|e| e.to_string())?;

        // Check Ridge first-order optimality: X_c^T (y_c - X_c beta) - lambda * beta = 0.
        let mut x_means = vec![0.0_f64; p];
        for (j, xm) in x_means.iter_mut().enumerate() {
            let s: f64 = (0..n).map(|i| x[(i, j)]).sum();
            *xm = s / (n as f64);
        }
        let mut max_kkt = 0.0_f64;
        for (j, &xm) in x_means.iter().enumerate() {
            let grad_j: f64 = (0..n)
                .map(|i| (x[(i, j)] - xm) * ridge.residuals[i])
                .sum::<f64>()
                - lambda * ridge.coefficients[j];
            max_kkt = max_kkt.max(grad_j.abs() / (n as f64));
        }
        if !enet.converged || !enet.intercept.is_finite() || !max_kkt.is_finite() || max_kkt > 1e-8
        {
            return Err(format!(
                "ridge_and_elastic_net failed: enet_conv={}, kkt={max_kkt:.3e}",
                enet.converged
            ));
        }
        Ok(Some(max_kkt))
    })
}

fn bench_quantreg_ipm_median(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (800, 6) } else { (2_500, 10) };
    let mut rng = SoRng::seed(606);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta_true: Vec<f64> = (0..p)
        .map(|j| {
            if j == 0 {
                1.0
            } else {
                0.5 * if j % 2 == 0 { 1.0 } else { -1.0 }
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta_true[j]).sum();
            mu + 0.7 * rng.standard_normal()
        })
        .collect();
    let cfg = QuantRegConfig::default();
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 9, 1) };

    run_case("quantreg_ipm_median", warmup, iters, reps, || {
        let fit = QuantRegModel::fit(black_box(x.as_ref()), black_box(&y), 0.5, &cfg, None)
            .map_err(|e| e.to_string())?;
        let coef_err = fit
            .coefficients
            .iter()
            .zip(beta_true.iter())
            .map(|(&b, &bt)| (b - bt).abs())
            .fold(0.0_f64, f64::max);
        if !fit.converged || !fit.check_loss.is_finite() || coef_err > 0.35 {
            return Err(format!(
                "quantreg_ipm_median failed: converged={}, coef_err={coef_err:.3e}",
                fit.converged
            ));
        }
        Ok(Some(coef_err))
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
        ("ols_fit_hc3", bench_ols_fit_hc3),
        ("glm_binomial_logit_irls", bench_glm_binomial_logit_irls),
        ("glm_poisson_log_irls", bench_glm_poisson_log_irls),
        ("lmm_reml_random_intercept", bench_lmm_reml_random_intercept),
        ("ridge_and_elastic_net", bench_ridge_and_elastic_net),
        ("quantreg_ipm_median", bench_quantreg_ipm_median),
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
