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

use so_core::{HacKernel, SoRng};
use so_infer::{
    BootstrapCiMethod, BootstrapEstimate, Estimate, HacSpec, InferenceRequest, InferenceStatus,
    InferenceVcov, ResamplingPlan, Sample, ess_bulk_chains, ess_tail_chains, hdi_samples,
    mcse_mean_chains, r_hat_chains,
};

const CRATE_NAME: &str = "so-infer";
const BENCH_NAME: &str = "infer_kernels";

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

fn bench_estimate_compose_hc0_cr0(quick: bool) -> Result<BenchStats, String> {
    let (n, n_clusters) = if quick { (4_000, 100) } else { (25_000, 500) };
    let mut rng = SoRng::seed(101);
    let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();
    let clusters: Vec<i64> = (0..n).map(|i| (i % n_clusters) as i64).collect();
    let scale = 1.0 / (n as f64);
    let ca: Vec<f64> = (0..n).map(|_| rng.standard_normal() * scale).collect();
    let cb: Vec<f64> = (0..n)
        .map(|i| 0.6 * ca[i] + 0.8 * rng.standard_normal() * scale)
        .collect();
    let cm: Vec<f64> = (0..n)
        .map(|_| 0.4 * rng.standard_normal() * scale)
        .collect();

    let a_val = 2.0_f64;
    let b_val = 4.5_f64;
    let m_val = 3.0_f64;
    let lift_val = (b_val - a_val) / m_val;

    // Exact delta-method HC0 variance for lift = (b - a) / m.
    let mut exact_hc0 = 0.0_f64;
    let mut cluster_sums = vec![0.0_f64; n_clusters];
    for i in 0..n {
        let d_i = (cb[i] - ca[i]) / m_val - (lift_val / m_val) * cm[i];
        exact_hc0 += d_i * d_i;
        cluster_sums[i % n_clusters] += d_i;
    }
    let exact_cr0: f64 = cluster_sums.iter().map(|&s| s * s).sum();

    let sample = Sample::new(&ids, Some(&clusters)).map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let a = Estimate::from_contributions(&rows, a_val, &ca, "a").map_err(|e| e.to_string())?;
    let b = Estimate::from_contributions(&rows, b_val, &cb, "b").map_err(|e| e.to_string())?;
    let m = Estimate::from_contributions(&rows, m_val, &cm, "m").map_err(|e| e.to_string())?;

    let hc0_req = InferenceRequest::new(InferenceVcov::Hc0);
    let cr0_req = InferenceRequest::new(InferenceVcov::Cr0);
    let (warmup, iters, reps) = if quick { (2, 7, 4) } else { (3, 15, 6) };

    run_case("estimate_compose_hc0_cr0", warmup, iters, reps, || {
        let diff = b.try_sub(&a).map_err(|e| e.to_string())?;
        let lift = diff.try_div(&m).map_err(|e| e.to_string())?;
        let inf_hc0 = lift.infer(&hc0_req).map_err(|e| e.to_string())?;
        let inf_cr0 = lift.infer(&cr0_req).map_err(|e| e.to_string())?;
        if inf_hc0.status != InferenceStatus::Ok || inf_cr0.status != InferenceStatus::Ok {
            return Err("unexpected non-Ok inference status".to_owned());
        }
        let se_hc0 = inf_hc0
            .std_error
            .ok_or_else(|| "missing HC0 std_error".to_owned())?;
        let se_cr0 = inf_cr0
            .std_error
            .ok_or_else(|| "missing CR0 std_error".to_owned())?;
        let err_hc0 = (se_hc0 * se_hc0 - exact_hc0).abs();
        let err_cr0 = (se_cr0 * se_cr0 - exact_cr0).abs();
        let max_err = err_hc0.max(err_cr0);
        if !max_err.is_finite() || max_err > 1e-12 {
            return Err(format!(
                "estimate_compose_hc0_cr0 accuracy failed: max_abs_err={max_err:.3e}"
            ));
        }
        Ok(Some(max_err))
    })
}

fn bench_estimate_hac_newey_west(quick: bool) -> Result<BenchStats, String> {
    let t_len = if quick { 2_000 } else { 10_000 };
    let lags = 8_usize;
    let mut rng = SoRng::seed(202);
    let ids: Vec<i64> = (0..t_len).map(|i| (i as i64) + 1).collect();
    let ts: Vec<i64> = (0..t_len).map(|i| i as i64).collect();
    let scale = 1.0 / (t_len as f64);
    let mut contrib = Vec::with_capacity(t_len);
    let mut prev = 0.0_f64;
    for _ in 0..t_len {
        prev = 0.65 * prev + rng.standard_normal();
        contrib.push(prev * scale);
    }

    // Exact Bartlett Newey-West variance for fixed lags.
    let mut exact_var: f64 = contrib.iter().map(|&c| c * c).sum();
    for lag in 1..=lags {
        let w = 1.0 - (lag as f64) / ((lags + 1) as f64);
        let cov: f64 = contrib
            .iter()
            .skip(lag)
            .zip(contrib.iter())
            .map(|(&ct, &cl)| ct * cl)
            .sum();
        exact_var += 2.0 * w * cov;
    }

    let sample = Sample::new(&ids, None)
        .map_err(|e| e.to_string())?
        .with_time_axis(&ts)
        .map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let est = Estimate::from_contributions(&rows, 1.25, &contrib, "mean:ar1")
        .map_err(|e| e.to_string())?;
    let req_fixed = InferenceRequest::new(InferenceVcov::Hac(HacSpec::newey_west(lags)));
    let req_auto = InferenceRequest::new(InferenceVcov::Hac(HacSpec::andrews(HacKernel::Bartlett)));
    let (warmup, iters, reps) = if quick { (2, 7, 4) } else { (3, 15, 6) };

    run_case("estimate_hac_newey_west", warmup, iters, reps, || {
        let inf_fixed = est
            .infer(black_box(&req_fixed))
            .map_err(|e| e.to_string())?;
        let inf_auto = est.infer(black_box(&req_auto)).map_err(|e| e.to_string())?;
        let se_fixed = inf_fixed
            .std_error
            .ok_or_else(|| "missing HAC fixed std_error".to_owned())?;
        let se_auto = inf_auto
            .std_error
            .ok_or_else(|| "missing HAC auto std_error".to_owned())?;
        let err = (se_fixed * se_fixed - exact_var).abs();
        if !se_auto.is_finite() || se_auto <= 0.0 || !err.is_finite() || err > 1e-12 {
            return Err(format!(
                "estimate_hac_newey_west accuracy failed: err={err:.3e}"
            ));
        }
        Ok(Some(err))
    })
}

fn bench_estimate_driscoll_kraay(quick: bool) -> Result<BenchStats, String> {
    let (n_units, t_periods) = if quick { (20, 100) } else { (50, 200) };
    let n = n_units * t_periods;
    let lags = 4_usize;
    let mut rng = SoRng::seed(303);
    let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();
    let mut ts = Vec::with_capacity(n);
    let mut contrib = Vec::with_capacity(n);
    let mut period_sums = vec![0.0_f64; t_periods];
    let scale = 1.0 / (n as f64);

    let mut common = vec![0.0_f64; t_periods];
    let mut prev = 0.0_f64;
    for c in &mut common {
        prev = 0.6 * prev + rng.standard_normal();
        *c = prev;
    }

    for u in 0..n_units {
        for (t, &ct) in common.iter().enumerate() {
            ts.push(t as i64);
            let val = (0.7 * ct + 0.7 * rng.standard_normal() + 0.01 * (u as f64)) * scale;
            contrib.push(val);
            period_sums[t] += val;
        }
    }

    let mut exact_var: f64 = period_sums.iter().map(|&s| s * s).sum();
    for lag in 1..=lags {
        let w = 1.0 - (lag as f64) / ((lags + 1) as f64);
        let cov: f64 = period_sums
            .iter()
            .skip(lag)
            .zip(period_sums.iter())
            .map(|(&a, &b)| a * b)
            .sum();
        exact_var += 2.0 * w * cov;
    }

    let sample = Sample::new(&ids, None)
        .map_err(|e| e.to_string())?
        .with_time_axis(&ts)
        .map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let est = Estimate::from_contributions(&rows, 0.75, &contrib, "panel:dk")
        .map_err(|e| e.to_string())?;
    let req = InferenceRequest::new(InferenceVcov::DriscollKraay(HacSpec::newey_west(lags)));
    let (warmup, iters, reps) = if quick { (2, 7, 4) } else { (3, 15, 6) };

    run_case("estimate_driscoll_kraay", warmup, iters, reps, || {
        let inf = est.infer(black_box(&req)).map_err(|e| e.to_string())?;
        let se = inf
            .std_error
            .ok_or_else(|| "missing Driscoll-Kraay std_error".to_owned())?;
        let err = (se * se - exact_var).abs();
        if !err.is_finite() || err > 1e-12 {
            return Err(format!(
                "estimate_driscoll_kraay accuracy failed: err={err:.3e}"
            ));
        }
        Ok(Some(err))
    })
}

fn bench_resampling_cluster_bca(quick: bool) -> Result<BenchStats, String> {
    let (n, n_clusters, n_reps) = if quick {
        (2_000, 50, 199)
    } else {
        (8_000, 100, 799)
    };
    let mut rng = SoRng::seed(404);
    let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();
    let clusters: Vec<i64> = (0..n).map(|i| (i % n_clusters) as i64).collect();
    let cluster_eff: Vec<f64> = (0..n_clusters)
        .map(|_| 0.4 * rng.standard_normal())
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 2.0 + cluster_eff[i % n_clusters] + rng.standard_normal())
        .collect();

    let total_sum: f64 = y.iter().sum();
    let point_mean = total_sum / (n as f64);

    let sample = Sample::new(&ids, Some(&clusters)).map_err(|e| e.to_string())?;
    let rows = sample.rows();
    let plan = ResamplingPlan::one_way_cluster(&rows, n_reps, 777).map_err(|e| e.to_string())?;

    // Exact cluster delete-1 jackknife means for BCa acceleration.
    let mut jackknife_loo = Vec::with_capacity(n_clusters);
    for c in 0..n_clusters {
        let members = plan
            .cluster_members(c)
            .ok_or_else(|| format!("missing cluster members for cluster {c}"))?;
        let c_sum: f64 = members.iter().map(|&idx| y[idx]).sum();
        let rem_n = n - members.len();
        jackknife_loo.push((total_sum - c_sum) / (rem_n as f64));
    }

    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 9, 1) };

    run_case("resampling_cluster_bca", warmup, iters, reps, || {
        let mut counts = vec![0_u32; n];
        let mut boot_vals = Vec::with_capacity(n_reps);
        for b in 0..n_reps {
            let total_m = plan
                .draw_replicate_multiplicities(b, &mut counts)
                .map_err(|e| e.to_string())?;
            let weighted_sum: f64 = counts
                .iter()
                .zip(y.iter())
                .map(|(&w, &yi)| (w as f64) * yi)
                .sum();
            boot_vals.push(weighted_sum / (total_m as f64));
        }
        let boot = BootstrapEstimate::from_replicates(
            plan.clone(),
            point_mean,
            boot_vals,
            Some(jackknife_loo.clone()),
        )
        .map_err(|e| e.to_string())?;
        let ci = boot
            .ci(BootstrapCiMethod::Bca, 0.05)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "missing BCa confidence interval".to_owned())?;
        let se = boot.std_error();
        let err = (boot.replicate_mean() - point_mean).abs();
        if !se.is_finite() || se <= 0.0 || !(ci.lower < point_mean && point_mean < ci.upper) {
            return Err(format!(
                "resampling_cluster_bca sanity failed: se={se}, ci=[{}, {}], est={point_mean}",
                ci.lower, ci.upper
            ));
        }
        Ok(Some(err))
    })
}

fn bench_posterior_rhat_ess(quick: bool) -> Result<BenchStats, String> {
    let n_chains = 4_usize;
    let n_draws = if quick { 500 } else { 2_000 };
    let mut rng = SoRng::seed(505);
    let mut chains = Vec::with_capacity(n_chains);
    let mut flat = Vec::with_capacity(n_chains * n_draws);
    for _ in 0..n_chains {
        let mut chain = Vec::with_capacity(n_draws);
        let mut cur = rng.standard_normal();
        for _ in 0..n_draws {
            cur = 0.5 * cur + 0.866_025_403_784_438_6 * rng.standard_normal();
            chain.push(cur);
            flat.push(cur);
        }
        chains.push(chain);
    }
    let (warmup, iters, reps) = if quick { (2, 7, 2) } else { (3, 15, 4) };

    run_case("posterior_rhat_ess", warmup, iters, reps, || {
        let rhat = r_hat_chains(black_box(&chains)).map_err(|e| e.to_string())?;
        let ess_b = ess_bulk_chains(black_box(&chains)).map_err(|e| e.to_string())?;
        let ess_t = ess_tail_chains(black_box(&chains)).map_err(|e| e.to_string())?;
        let mcse = mcse_mean_chains(black_box(&chains)).map_err(|e| e.to_string())?;
        let (hdi_lo, hdi_hi) = hdi_samples(black_box(&flat), 0.94).map_err(|e| e.to_string())?;
        let err = (rhat - 1.0).abs();
        if !rhat.is_finite()
            || !ess_b.is_finite()
            || !ess_t.is_finite()
            || !mcse.is_finite()
            || !hdi_lo.is_finite()
            || !hdi_hi.is_finite()
            || hdi_lo >= hdi_hi
            || err > 0.15
        {
            return Err(format!(
                "posterior_rhat_ess sanity failed: rhat={rhat}, ess_b={ess_b}, ess_t={ess_t}"
            ));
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
    let cases: [(&str, CaseFn); 5] = [
        ("estimate_compose_hc0_cr0", bench_estimate_compose_hc0_cr0),
        ("estimate_hac_newey_west", bench_estimate_hac_newey_west),
        ("estimate_driscoll_kraay", bench_estimate_driscoll_kraay),
        ("resampling_cluster_bca", bench_resampling_cluster_bca),
        ("posterior_rhat_ess", bench_posterior_rhat_ess),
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
