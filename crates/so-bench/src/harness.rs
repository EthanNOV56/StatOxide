//! Shared pure-Rust Layer-1 benchmark harness for `so-bench`.

use std::hint::black_box;
use std::time::Instant;

/// Runtime configuration passed to every Layer-1 benchmark suite.
#[derive(Debug, Clone)]
pub(crate) struct RunConfig {
    pub(crate) quick: bool,
    pub(crate) filter: Option<String>,
    pub(crate) threads: usize,
}

/// Summary timing and numerical accuracy record for one benchmark case.
#[derive(Debug, Clone)]
pub(crate) struct BenchCaseResult {
    pub(crate) crate_name: &'static str,
    pub(crate) bench_name: &'static str,
    pub(crate) case_name: &'static str,
    pub(crate) iters: usize,
    pub(crate) median_us: f64,
    pub(crate) iqr_us: f64,
    pub(crate) min_us: f64,
    pub(crate) max_abs_err: Option<f64>,
    pub(crate) threads: usize,
}

/// Return `true` if `(crate_name, bench_name, case_name)` passes `cfg.filter`.
pub(crate) fn matches_filter(
    cfg: &RunConfig,
    crate_name: &str,
    bench_name: &str,
    case_name: &str,
) -> bool {
    let Some(sub) = cfg.filter.as_deref() else {
        return true;
    };
    if sub.is_empty() {
        return true;
    }
    let needle = sub.to_ascii_lowercase();
    let hay = format!("{crate_name}/{bench_name}/{case_name}").to_ascii_lowercase();
    hay.contains(&needle)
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

/// Execute a single benchmark case with warmup, timing statistics, and accuracy checks.
pub(crate) fn run_case<F>(
    cfg: &RunConfig,
    crate_name: &'static str,
    bench_name: &'static str,
    case_name: &'static str,
    warmup: usize,
    iters: usize,
    mut f: F,
) -> Result<Option<BenchCaseResult>, String>
where
    F: FnMut() -> Result<Option<f64>, String>,
{
    if !matches_filter(cfg, crate_name, bench_name, case_name) {
        return Ok(None);
    }

    let eff_warmup = if cfg.quick { warmup.min(2) } else { warmup };
    let eff_iters = if cfg.quick {
        iters.div_ceil(2).clamp(3, 7).min(iters.max(1))
    } else {
        iters.max(1)
    };

    for _ in 0..eff_warmup {
        let _ = black_box(f()?);
    }

    let mut samples = Vec::with_capacity(eff_iters);
    let mut worst_err: Option<f64> = None;
    for _ in 0..eff_iters {
        let start = Instant::now();
        let err = black_box(f()?);
        let elapsed_us = start.elapsed().as_secs_f64() * 1e6;
        if !elapsed_us.is_finite() {
            return Err(format!(
                "{crate_name}/{bench_name}/{case_name}: non-finite timing sample {elapsed_us}"
            ));
        }
        if let Some(e) = err {
            if !e.is_finite() {
                return Err(format!(
                    "{crate_name}/{bench_name}/{case_name}: non-finite accuracy error {e}"
                ));
            }
            worst_err = Some(worst_err.map_or(e, |prev| prev.max(e)));
        }
        samples.push(elapsed_us);
    }

    samples.sort_by(f64::total_cmp);
    let min_us = samples[0];
    let median_us = percentile_sorted(&samples, 0.50);
    let q1 = percentile_sorted(&samples, 0.25);
    let q3 = percentile_sorted(&samples, 0.75);
    let iqr_us = (q3 - q1).max(0.0);

    if !median_us.is_finite() || !iqr_us.is_finite() || !min_us.is_finite() {
        return Err(format!(
            "{crate_name}/{bench_name}/{case_name}: non-finite timing statistic"
        ));
    }

    Ok(Some(BenchCaseResult {
        crate_name,
        bench_name,
        case_name,
        iters: samples.len(),
        median_us,
        iqr_us,
        min_us,
        max_abs_err: worst_err,
        threads: cfg.threads,
    }))
}

/// Emit one machine-readable `BENCH_JSON:{...}` line matching `tools/run_benchmarks.py`.
#[allow(
    clippy::print_stdout,
    reason = "benchmark harness emits structured BENCH_JSON records to stdout"
)]
pub(crate) fn emit_json_line(r: &BenchCaseResult) {
    let err_json = match r.max_abs_err {
        Some(v) if v.is_finite() => format!("{v:.6e}"),
        _ => "null".to_owned(),
    };
    println!(
        "BENCH_JSON:{{\"crate\":\"{}\",\"bench\":\"{}\",\"name\":\"{}\",\"iters\":{},\"median_us\":{:.3},\"iqr_us\":{:.3},\"min_us\":{:.3},\"max_abs_err\":{err_json},\"threads\":{}}}",
        r.crate_name,
        r.bench_name,
        r.case_name,
        r.iters,
        r.median_us,
        r.iqr_us,
        r.min_us,
        r.threads
    );
}

/// Emit one human-readable timing table row to stdout.
#[allow(
    clippy::print_stdout,
    reason = "benchmark harness emits human-readable timing rows to stdout"
)]
pub(crate) fn emit_human_line(r: &BenchCaseResult) {
    let err_str = match r.max_abs_err {
        Some(v) => format!("{v:.3e}"),
        None => "-".to_owned(),
    };
    println!(
        "  {:<36} iters={:<3} median={:>10.2} us  iqr={:>9.2} us  min={:>10.2} us  max_abs_err={err_str}",
        r.case_name, r.iters, r.median_us, r.iqr_us, r.min_us
    );
}
