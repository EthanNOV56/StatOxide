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
use so_linalg::Mat;
use so_panel::{
    CallawaySantAnna, CallawaySantAnnaConfig, DidAggregation, FeOlsConfig, FeOlsModel, IvConfig,
    IvEstimator, IvModel, PanelVcovSpec, RddConfig, RddModel,
};

const CRATE_NAME: &str = "so-panel";
const BENCH_NAME: &str = "panel_hot";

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

fn bench_fe_ols_two_way_hdfe(quick: bool) -> Result<BenchStats, String> {
    let (n_firms, n_years, p) = if quick { (200, 20, 5) } else { (1_000, 20, 8) };
    let n = n_firms * n_years;
    let mut rng = SoRng::seed(101);
    let firm_fe: Vec<f64> = (0..n_firms).map(|_| 1.5 * rng.standard_normal()).collect();
    let year_fe: Vec<f64> = (0..n_years).map(|_| 0.8 * rng.standard_normal()).collect();
    let beta_true: Vec<f64> = (0..p)
        .map(|j| 0.7 * if j % 2 == 0 { 1.0 } else { -1.0 })
        .collect();

    let mut firms = Vec::with_capacity(n);
    let mut years = Vec::with_capacity(n);
    let mut x = Mat::<f64>::zeros(n, p);
    let mut y = Vec::with_capacity(n);
    for (f, &fe_f) in firm_fe.iter().enumerate() {
        for (t, &fe_t) in year_fe.iter().enumerate() {
            let row = f * n_years + t;
            firms.push(f);
            years.push(t);
            let mut lin = fe_f + fe_t;
            for (j, &bj) in beta_true.iter().enumerate() {
                let xij = rng.standard_normal() + 0.25 * fe_f;
                x[(row, j)] = xij;
                lin += bj * xij;
            }
            y.push(lin + 0.5 * rng.standard_normal());
        }
    }

    let cfg = FeOlsConfig {
        vcov: PanelVcovSpec::OneWayCluster {
            clusters: firms.clone(),
            small_sample_correction: true,
        },
        ..FeOlsConfig::default()
    };
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 9, 1) };

    run_case("fe_ols_two_way_hdfe", warmup, iters, reps, || {
        let fit = FeOlsModel::fit(
            black_box(&y),
            black_box(x.as_ref()),
            &[&firms, &years],
            &cfg,
        )
        .map_err(|e| e.to_string())?;
        let coef_err = fit
            .coefficients
            .iter()
            .zip(beta_true.iter())
            .map(|(&b, &bt)| (b - bt).abs())
            .fold(0.0_f64, f64::max);
        if !coef_err.is_finite()
            || coef_err > 0.2
            || fit.std_errors.iter().any(|&s| !s.is_finite() || s <= 0.0)
        {
            return Err(format!(
                "fe_ols_two_way_hdfe accuracy failed: coef_err={coef_err:.3e}"
            ));
        }
        Ok(Some(coef_err))
    })
}

fn bench_fe_ols_prepared_multi_outcome(quick: bool) -> Result<BenchStats, String> {
    let (n_firms, n_years, p, k_out) = if quick {
        (160, 20, 4, 8)
    } else {
        (600, 20, 6, 16)
    };
    let n = n_firms * n_years;
    let mut rng = SoRng::seed(202);
    let firm_fe: Vec<f64> = (0..n_firms).map(|_| rng.standard_normal()).collect();
    let year_fe: Vec<f64> = (0..n_years).map(|_| 0.5 * rng.standard_normal()).collect();
    let mut firms = Vec::with_capacity(n);
    let mut years = Vec::with_capacity(n);
    let mut x = Mat::<f64>::zeros(n, p);
    for (f, &fe_f) in firm_fe.iter().enumerate() {
        for t in 0..n_years {
            let row = f * n_years + t;
            firms.push(f);
            years.push(t);
            for j in 0..p {
                x[(row, j)] = rng.standard_normal() + 0.2 * fe_f;
            }
        }
    }
    let ys: Vec<Vec<f64>> = (0..k_out)
        .map(|k| {
            let slope = 0.5 + 0.1 * (k as f64);
            (0..n)
                .map(|row| {
                    firm_fe[firms[row]] + year_fe[years[row]] + slope * x[(row, 0)]
                        - 0.4 * x[(row, 1)]
                        + 0.5 * rng.standard_normal()
                })
                .collect()
        })
        .collect();

    let cfg = FeOlsConfig::default();
    let ref_fit0 =
        FeOlsModel::fit(&ys[0], x.as_ref(), &[&firms, &years], &cfg).map_err(|e| e.to_string())?;
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 9, 1) };

    run_case("fe_ols_prepared_multi_outcome", warmup, iters, reps, || {
        let prepared = FeOlsModel::prepare(black_box(x.as_ref()), &[&firms, &years], &cfg)
            .map_err(|e| e.to_string())?;
        let mut max_diff = 0.0_f64;
        for (k, yk) in ys.iter().enumerate() {
            let fit = prepared
                .fit_outcome(black_box(yk), None)
                .map_err(|e| e.to_string())?;
            if k == 0 {
                for (&a, &b) in fit.coefficients.iter().zip(ref_fit0.coefficients.iter()) {
                    max_diff = max_diff.max((a - b).abs());
                }
            }
            if fit.coefficients.iter().any(|c| !c.is_finite()) {
                return Err("non-finite prepared FE-OLS coefficient".to_owned());
            }
        }
        if !max_diff.is_finite() || max_diff > 1e-11 {
            return Err(format!(
                "fe_ols_prepared_multi_outcome parity failed: max_diff={max_diff:.3e}"
            ));
        }
        Ok(Some(max_diff))
    })
}

fn bench_iv_2sls_clustered(quick: bool) -> Result<BenchStats, String> {
    let (n, n_clusters, k_exog, k_excl) = if quick {
        (2_000, 100, 4, 3)
    } else {
        (10_000, 250, 6, 4)
    };
    let mut rng = SoRng::seed(303);
    let mut x_exog = Mat::<f64>::zeros(n, k_exog);
    let mut x_endog = Mat::<f64>::zeros(n, 1);
    let mut z_excl = Mat::<f64>::zeros(n, k_excl);
    let mut y = Vec::with_capacity(n);
    let clusters: Vec<usize> = (0..n).map(|i| i % n_clusters).collect();

    let true_endog = 2.0_f64;
    for i in 0..n {
        x_exog[(i, 0)] = 1.0;
        let mut exog_lin = 1.0_f64;
        for j in 1..k_exog {
            let v = rng.standard_normal();
            x_exog[(i, j)] = v;
            exog_lin += 0.3 * v;
        }
        let mut z_sig = 0.0_f64;
        for j in 0..k_excl {
            let zv = rng.standard_normal();
            z_excl[(i, j)] = zv;
            z_sig += 0.6 * zv;
        }
        let u = rng.standard_normal();
        let v_err = 0.6 * u + 0.8 * rng.standard_normal();
        let d = 0.3 * x_exog[(i, 1)] + z_sig + v_err;
        x_endog[(i, 0)] = d;
        y.push(exog_lin + true_endog * d + u);
    }

    let cfg = IvConfig {
        estimator: IvEstimator::TwoSls,
        vcov: PanelVcovSpec::OneWayCluster {
            clusters,
            small_sample_correction: true,
        },
        ..IvConfig::default()
    };
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("iv_2sls_clustered", warmup, iters, reps, || {
        let fit = IvModel::fit(
            black_box(&y),
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cfg,
        )
        .map_err(|e| e.to_string())?;
        let endog_hat = fit.coefficients[k_exog];
        let err = (endog_hat - true_endog).abs();
        if !err.is_finite()
            || err > 0.25
            || fit.std_errors.iter().any(|&s| !s.is_finite() || s <= 0.0)
        {
            return Err(format!("iv_2sls_clustered accuracy failed: err={err:.3e}"));
        }
        Ok(Some(err))
    })
}

fn bench_did_callaway_santanna(quick: bool) -> Result<BenchStats, String> {
    let (n_units, t_periods, n_boot) = if quick { (120, 6, 99) } else { (400, 8, 299) };
    let n = n_units * t_periods;
    let mut rng = SoRng::seed(404);
    let mut y = Vec::with_capacity(n);
    let mut unit_id = Vec::with_capacity(n);
    let mut time_id = Vec::with_capacity(n);
    let mut first_treat = Vec::with_capacity(n);
    let true_att = 2.5_f64;

    for u in 0..n_units {
        let cohort = match u % 3 {
            0 => None,
            1 => Some(3_usize),
            _ => Some(5_usize),
        };
        let alpha_u = rng.standard_normal();
        for t in 1..=t_periods {
            unit_id.push(u);
            time_id.push(t);
            first_treat.push(cohort);
            let treated = cohort.is_some_and(|g| t >= g);
            let eff = if treated { true_att } else { 0.0 };
            y.push(alpha_u + 0.3 * (t as f64) + eff + 0.6 * rng.standard_normal());
        }
    }

    let cfg = CallawaySantAnnaConfig {
        n_boot,
        seed: 42,
        ..CallawaySantAnnaConfig::default()
    };
    let (warmup, iters, reps) = if quick { (1, 5, 1) } else { (2, 7, 1) };

    run_case("did_callaway_santanna", warmup, iters, reps, || {
        let fit =
            CallawaySantAnna::fit(black_box(&y), &unit_id, &time_id, &first_treat, None, &cfg)
                .map_err(|e| e.to_string())?;
        let agg = fit
            .aggregate(DidAggregation::Simple)
            .map_err(|e| e.to_string())?;
        let err = (agg.overall_att - true_att).abs();
        if !err.is_finite() || !agg.overall_se.is_finite() || agg.overall_se <= 0.0 || err > 0.45 {
            return Err(format!(
                "did_callaway_santanna accuracy failed: att={}, err={err:.3e}",
                agg.overall_att
            ));
        }
        Ok(Some(err))
    })
}

fn bench_rdd_sharp_cct(quick: bool) -> Result<BenchStats, String> {
    let n = if quick { 1_500 } else { 6_000 };
    let mut rng = SoRng::seed(505);
    let true_tau = 1.8_f64;
    let mut running = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let r = -1.5 + 3.0 * rng.next_f64();
        let jump = if r >= 0.0 { true_tau } else { 0.0 };
        running.push(r);
        y.push(0.5 + 1.2 * r + 0.4 * r * r + jump + 0.6 * rng.standard_normal());
    }
    let cfg = RddConfig::default();
    let (warmup, iters, reps) = if quick { (2, 7, 1) } else { (3, 11, 1) };

    run_case("rdd_sharp_cct", warmup, iters, reps, || {
        let fit = RddModel::fit(black_box(&y), black_box(&running), None, 0.0, &cfg)
            .map_err(|e| e.to_string())?;
        let err = (fit.tau_bias_corrected - true_tau).abs();
        if !err.is_finite() || !fit.se_robust.is_finite() || fit.se_robust <= 0.0 || err > 0.5 {
            return Err(format!(
                "rdd_sharp_cct accuracy failed: tau_bc={}, err={err:.3e}",
                fit.tau_bias_corrected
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
        ("fe_ols_two_way_hdfe", bench_fe_ols_two_way_hdfe),
        (
            "fe_ols_prepared_multi_outcome",
            bench_fe_ols_prepared_multi_outcome,
        ),
        ("iv_2sls_clustered", bench_iv_2sls_clustered),
        ("did_callaway_santanna", bench_did_callaway_santanna),
        ("rdd_sharp_cct", bench_rdd_sharp_cct),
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
