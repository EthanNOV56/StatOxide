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

use so_autodiff::{
    GraphBuilder, HyperDual, forward_value_grad_hessian, lower_tri_index, lower_tri_len,
};
use so_core::SoRng;
use so_linalg::{CholeskySolver, Mat, gram_xtx};
use so_special::expit;

const CRATE_NAME: &str = "so-autodiff";
const BENCH_NAME: &str = "autodiff_graph";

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

fn bench_graph_logistic_val_grad(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (1_000, 16) } else { (5_000, 32) };
    let mut rng = SoRng::seed(101);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta: Vec<f64> = (0..p)
        .map(|j| 0.15 * if j % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
            if rng.next_f64() < expit(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();

    let prior_var = 4.0_f64;
    let mut gb = GraphBuilder::new();
    let b_vars = gb.params("beta", p);
    let ll = gb
        .linear_bernoulli_logit_logpmf_sum(&b_vars, x.as_ref(), &y)
        .map_err(|e| e.to_string())?;
    let b_sq = gb.dot(&b_vars, &b_vars).map_err(|e| e.to_string())?;
    let inv_2v = gb.constant(-0.5 / prior_var);
    let prior = gb.mul(inv_2v, b_sq);
    let out = gb.add(ll, prior);
    let graph = gb.compile(out).map_err(|e| e.to_string())?;
    let mut ws = graph.new_workspace();

    // Analytic gradient at `beta` for verification.
    let mut g_exact = vec![0.0_f64; p];
    for i in 0..n {
        let eta: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
        let diff = y[i] - expit(eta);
        for (j, gj) in g_exact.iter_mut().enumerate() {
            *gj += diff * x[(i, j)];
        }
    }
    for (j, gj) in g_exact.iter_mut().enumerate() {
        *gj -= beta[j] / prior_var;
    }

    // Prime workspace once before verifying zero reallocation.
    let _ = graph
        .eval_value_and_grad(&beta, &mut ws)
        .map_err(|e| e.to_string())?;
    let caps_initial = ws.buffer_capacities();
    let (warmup, iters, reps) = if quick { (2, 7, 4) } else { (3, 15, 8) };

    run_case("graph_logistic_val_grad", warmup, iters, reps, || {
        let (val, grad) = graph
            .eval_value_and_grad(black_box(&beta), &mut ws)
            .map_err(|e| e.to_string())?;
        let max_err = grad
            .iter()
            .zip(g_exact.iter())
            .map(|(&g, &ge)| (g - ge).abs())
            .fold(0.0_f64, f64::max);
        if ws.buffer_capacities() != caps_initial {
            return Err("workspace reallocated in graph_logistic_val_grad".to_owned());
        }
        if !val.is_finite() || !max_err.is_finite() || max_err > 1e-9 {
            return Err(format!(
                "graph_logistic_val_grad accuracy failed: max_abs_err={max_err:.3e}"
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_graph_normal_val_grad(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (1_000, 16) } else { (5_000, 32) };
    let mut rng = SoRng::seed(202);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta: Vec<f64> = (0..p).map(|j| 0.25 * ((j as f64) % 3.0 - 1.0)).collect();
    let sigma = 1.35_f64;
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mu: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
            mu + sigma * rng.standard_normal()
        })
        .collect();

    let mut gb = GraphBuilder::new();
    let b_vars = gb.params("beta", p);
    let log_sigma = gb.param("log_sigma");
    let sigma_v = gb.exp(log_sigma);
    let ll = gb
        .linear_normal_logpdf_sum(&b_vars, sigma_v, x.as_ref(), &y)
        .map_err(|e| e.to_string())?;
    let graph = gb.compile(ll).map_err(|e| e.to_string())?;
    let mut ws = graph.new_workspace();

    let mut params = beta.clone();
    params.push(sigma.ln());

    let inv_s2 = 1.0 / (sigma * sigma);
    let mut g_exact = vec![0.0_f64; p + 1];
    let mut rss = 0.0_f64;
    for i in 0..n {
        let mu: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
        let r = y[i] - mu;
        rss += r * r;
        for j in 0..p {
            g_exact[j] += r * x[(i, j)] * inv_s2;
        }
    }
    g_exact[p] = -(n as f64) + rss * inv_s2;

    let _ = graph
        .eval_value_and_grad(&params, &mut ws)
        .map_err(|e| e.to_string())?;
    let caps_initial = ws.buffer_capacities();
    let (warmup, iters, reps) = if quick { (2, 7, 4) } else { (3, 15, 8) };

    run_case("graph_normal_val_grad", warmup, iters, reps, || {
        let (val, grad) = graph
            .eval_value_and_grad(black_box(&params), &mut ws)
            .map_err(|e| e.to_string())?;
        let max_err = grad
            .iter()
            .zip(g_exact.iter())
            .map(|(&g, &ge)| (g - ge).abs())
            .fold(0.0_f64, f64::max);
        if ws.buffer_capacities() != caps_initial {
            return Err("workspace reallocated in graph_normal_val_grad".to_owned());
        }
        if !val.is_finite() || !max_err.is_finite() || max_err > 1e-8 {
            return Err(format!(
                "graph_normal_val_grad accuracy failed: max_abs_err={max_err:.3e}"
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_graph_logistic_hvp(quick: bool) -> Result<BenchStats, String> {
    let (n, p) = if quick { (500, 16) } else { (2_500, 32) };
    let mut rng = SoRng::seed(303);
    let x = Mat::from_fn(
        n,
        p,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let beta: Vec<f64> = (0..p)
        .map(|j| 0.1 * ((j as f64) - 4.0) / (p as f64))
        .collect();
    let tangent: Vec<f64> = (0..p).map(|_| rng.standard_normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
            if rng.next_f64() < expit(eta) {
                1.0
            } else {
                0.0
            }
        })
        .collect();

    let mut gb = GraphBuilder::new();
    let b_vars = gb.params("beta", p);
    let ll = gb
        .linear_bernoulli_logit_logpmf_sum(&b_vars, x.as_ref(), &y)
        .map_err(|e| e.to_string())?;
    let graph = gb.compile(ll).map_err(|e| e.to_string())?;
    let mut ws = graph.new_workspace();

    // Analytic Hessian-vector product: H*v = -X^T diag(p_i (1 - p_i)) (X v).
    let mut hv_exact = vec![0.0_f64; p];
    for i in 0..n {
        let mut eta = 0.0_f64;
        let mut xv = 0.0_f64;
        for j in 0..p {
            let xij = x[(i, j)];
            eta += xij * beta[j];
            xv += xij * tangent[j];
        }
        let prob = expit(eta);
        let w = prob * (1.0 - prob);
        for (j, hvj) in hv_exact.iter_mut().enumerate() {
            *hvj -= w * xv * x[(i, j)];
        }
    }

    let (warmup, iters, reps) = if quick { (2, 7, 2) } else { (3, 15, 4) };

    run_case("graph_logistic_hvp", warmup, iters, reps, || {
        let (val, _grad, hv) = graph
            .eval_hvp(black_box(&beta), black_box(&tangent), &mut ws)
            .map_err(|e| e.to_string())?;
        let max_err = hv
            .iter()
            .zip(hv_exact.iter())
            .map(|(&h, &he)| (h - he).abs())
            .fold(0.0_f64, f64::max);
        if !val.is_finite() || !max_err.is_finite() || max_err > 1e-8 {
            return Err(format!(
                "graph_logistic_hvp accuracy failed: max_abs_err={max_err:.3e}"
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_graph_cholesky_logdet_quad(quick: bool) -> Result<BenchStats, String> {
    let d = if quick { 8 } else { 16 };
    let mut rng = SoRng::seed(404);
    let m = Mat::from_fn(d, d, |_, _| rng.standard_normal() / (d as f64).sqrt());
    let mut a = gram_xtx(m.as_ref()).map_err(|e| e.to_string())?;
    for i in 0..d {
        a[(i, i)] += 2.5;
    }
    let vec_d: Vec<f64> = (0..d).map(|_| rng.standard_normal()).collect();

    let mut gb = GraphBuilder::new();
    let a_vars = gb.params("A", lower_tri_len(d));
    let d_vars = gb.params("d", d);
    let (logdet, quad) = gb
        .cholesky_logdet_and_quad(d, &a_vars, &d_vars)
        .map_err(|e| e.to_string())?;
    let out = gb.add(logdet, quad);
    let graph = gb.compile(out).map_err(|e| e.to_string())?;
    let mut ws = graph.new_workspace();

    let mut pt = vec![0.0_f64; lower_tri_len(d) + d];
    for i in 0..d {
        for j in 0..=i {
            pt[lower_tri_index(i, j)] = a[(i, j)];
        }
    }
    pt[lower_tri_len(d)..].copy_from_slice(&vec_d);

    let chol = CholeskySolver::factor(a.as_ref()).map_err(|e| e.to_string())?;
    let a_inv = chol.inverse().map_err(|e| e.to_string())?;
    let mut a_inv_d = vec![0.0_f64; d];
    let mut q_exact = 0.0_f64;
    for i in 0..d {
        for j in 0..d {
            a_inv_d[i] += a_inv[(i, j)] * vec_d[j];
        }
        q_exact += vec_d[i] * a_inv_d[i];
    }
    let val_exact = chol.log_det() + q_exact;

    let (warmup, iters, reps) = if quick { (2, 7, 10) } else { (3, 15, 25) };

    run_case("graph_cholesky_logdet_quad", warmup, iters, reps, || {
        let (val, grad) = graph
            .eval_value_and_grad(black_box(&pt), &mut ws)
            .map_err(|e| e.to_string())?;
        let mut max_err = (val - val_exact).abs();
        let offset = lower_tri_len(d);
        for (i, &aid) in a_inv_d.iter().enumerate() {
            max_err = max_err.max((grad[offset + i] - 2.0 * aid).abs());
        }
        if !max_err.is_finite() || max_err > 1e-9 {
            return Err(format!(
                "graph_cholesky_logdet_quad accuracy failed: max_abs_err={max_err:.3e}"
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_forward_hyperdual_hessian(quick: bool) -> Result<BenchStats, String> {
    let d = if quick { 8 } else { 14 };
    let pt: Vec<f64> = (0..d)
        .map(|i| 0.25 + 0.1 * ((i % 5) as f64) - 0.15)
        .collect();
    let (warmup, iters, reps) = if quick { (2, 7, 5) } else { (3, 15, 10) };

    run_case("forward_hyperdual_hessian", warmup, iters, reps, || {
        let (val, grad, hess) = forward_value_grad_hessian(
            |p: &[HyperDual]| {
                let mut acc = HyperDual::constant(0.0);
                for i in 0..p.len() {
                    let xi = p[i];
                    acc += (xi.square() + 1.5).lgamma() + xi.softplus();
                    if i + 1 < p.len() {
                        acc += (xi * p[i + 1]).sin() * 0.5;
                    }
                }
                acc
            },
            black_box(&pt),
        )
        .map_err(|e| e.to_string())?;

        let mut max_asym = 0.0_f64;
        for i in 0..d {
            for j in (i + 1)..d {
                max_asym = max_asym.max((hess[(i, j)] - hess[(j, i)]).abs());
            }
        }
        let all_finite = val.is_finite() && grad.iter().all(|v| v.is_finite());
        if !all_finite || !max_asym.is_finite() || max_asym > 1e-12 {
            return Err(format!(
                "forward_hyperdual_hessian accuracy failed: max_asym={max_asym:.3e}"
            ));
        }
        Ok(Some(max_asym))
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
        ("graph_logistic_val_grad", bench_graph_logistic_val_grad),
        ("graph_normal_val_grad", bench_graph_normal_val_grad),
        ("graph_logistic_hvp", bench_graph_logistic_hvp),
        (
            "graph_cholesky_logdet_quad",
            bench_graph_cholesky_logdet_quad,
        ),
        ("forward_hyperdual_hessian", bench_forward_hyperdual_hessian),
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
