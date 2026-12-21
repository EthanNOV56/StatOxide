//! Unified pure-Rust Layer-1 benchmark runner for StatOxide (`so-bench`).

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

mod harness;
mod suites;

use std::process::{Command, ExitCode};

use crate::harness::{RunConfig, emit_human_line, emit_json_line};
use crate::suites::{SUITES, SuiteEntry};

struct Cli {
    suites: Vec<String>,
    quick: bool,
    filter: Option<String>,
    threads: Option<usize>,
    json: bool,
    list: bool,
    show_help: bool,
}

#[allow(
    clippy::print_stdout,
    reason = "CLI binary prints usage, suite listing, and human benchmark banners"
)]
fn out_println(msg: &str) {
    println!("{msg}");
}

#[allow(
    clippy::print_stderr,
    reason = "CLI binary reports argument or benchmark failures to stderr"
)]
fn err_eprintln(msg: &str) {
    eprintln!("{msg}");
}

fn print_usage() {
    out_println(
        "so-bench — Unified pure-Rust Layer-1 benchmark runner for StatOxide

USAGE:
  so-bench [--suite <all|kernel|domain|so-<crate>|<crate>|...>]...
           [--quick] [--filter <substr>] [--threads <N>] [--json] [--list]

OPTIONS:
  --suite <name>    Suite selector (all, kernel, domain, crate name, short name, or comma-separated list)
  --quick           Scale workload sizes and iterations down for fast smoke runs
  --filter <substr> Case/bench/crate substring filter (case-insensitive)
  --threads <N>     Pin Rayon worker thread pool to N threads (defaults to RAYON_NUM_THREADS or logical CPUs)
  --json            Emit machine-readable BENCH_JSON lines to stdout
  --list            List all registered Layer-1 suites and exit
  -h, --help        Show this help text",
    );
}

fn parse_threads_value(raw: &str) -> Result<usize, String> {
    let n = raw
        .parse::<usize>()
        .map_err(|_| format!("invalid --threads value `{raw}` (expected positive integer)"))?;
    if n == 0 {
        return Err("--threads must be >= 1".to_owned());
    }
    Ok(n)
}

fn parse_cli() -> Result<Cli, String> {
    let mut cli = Cli {
        suites: Vec::new(),
        quick: false,
        filter: None,
        threads: None,
        json: false,
        list: false,
        show_help: false,
    };

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bench" => {}
            "--quick" => cli.quick = true,
            "--json" => cli.json = true,
            "--list" => cli.list = true,
            "-h" | "--help" => cli.show_help = true,
            "--suite" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value for --suite".to_owned())?;
                cli.suites.push(value);
            }
            "--filter" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value for --filter".to_owned())?;
                cli.filter = Some(value);
            }
            "--threads" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value for --threads".to_owned())?;
                cli.threads = Some(parse_threads_value(&value)?);
            }
            _ => {
                if let Some(value) = arg.strip_prefix("--suite=") {
                    cli.suites.push(value.to_owned());
                } else if let Some(value) = arg.strip_prefix("--filter=") {
                    cli.filter = Some(value.to_owned());
                } else if let Some(value) = arg.strip_prefix("--threads=") {
                    cli.threads = Some(parse_threads_value(value)?);
                } else {
                    return Err(format!("unknown argument: {arg}"));
                }
            }
        }
    }
    Ok(cli)
}

fn init_threads(cli_threads: Option<usize>) -> Result<usize, String> {
    let env_threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0);
    if let Some(n) = cli_threads.or(env_threads) {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .map_err(|e| format!("failed to initialize Rayon pool ({n} threads): {e}"))?;
    }
    Ok(rayon::current_num_threads())
}

fn resolve_suites(selectors: &[String]) -> Result<Vec<&'static SuiteEntry>, String> {
    if selectors.is_empty() {
        return Ok(SUITES.iter().collect());
    }

    let mut selected = vec![false; SUITES.len()];
    for raw in selectors {
        for part in raw.split(',') {
            let token = part.trim().to_ascii_lowercase();
            if token.is_empty() {
                continue;
            }
            match token.as_str() {
                "all" => selected.fill(true),
                "kernel" => {
                    for (idx, suite) in SUITES.iter().enumerate() {
                        if suite.tier == "kernel" {
                            selected[idx] = true;
                        }
                    }
                }
                "domain" => {
                    for (idx, suite) in SUITES.iter().enumerate() {
                        if suite.tier == "domain" {
                            selected[idx] = true;
                        }
                    }
                }
                _ => {
                    let normalized = token.replace('_', "-");
                    let mut matched = false;
                    for (idx, suite) in SUITES.iter().enumerate() {
                        if suite.short_name == token
                            || suite.crate_name == token
                            || suite.crate_name == normalized
                        {
                            selected[idx] = true;
                            matched = true;
                        }
                    }
                    if !matched {
                        return Err(format!(
                            "unknown suite `{part}` (run with --list to see valid suites)"
                        ));
                    }
                }
            }
        }
    }

    let chosen: Vec<&'static SuiteEntry> = SUITES
        .iter()
        .enumerate()
        .filter_map(|(idx, suite)| selected[idx].then_some(suite))
        .collect();
    if chosen.is_empty() {
        return Err("no suites selected (run with --list to see valid suites)".to_owned());
    }
    Ok(chosen)
}

fn read_cpu_model() -> String {
    let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") else {
        return "unknown".to_owned();
    };
    for key in ["model name", "Hardware", "Processor"] {
        for line in text.lines() {
            if let Some((lhs, rhs)) = line.split_once(':')
                && lhs.trim().eq_ignore_ascii_case(key)
            {
                let val = rhs.trim();
                if !val.is_empty() {
                    return val.to_owned();
                }
            }
        }
    }
    "unknown".to_owned()
}

fn read_total_ram_gib() -> String {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return "unknown".to_owned();
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:")
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<f64>()
            && kb.is_finite()
            && kb > 0.0
        {
            let gib = kb / (1024.0 * 1024.0);
            return format!("{gib:.1} GiB");
        }
    }
    "unknown".to_owned()
}

fn read_git_short_sha() -> String {
    let sha = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let Some(sha) = sha else {
        return "unknown".to_owned();
    };
    let dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .is_some_and(|o| !o.stdout.is_empty());
    if dirty { format!("{sha}-dirty") } else { sha }
}

fn print_banner(cfg: &RunConfig, suite_count: usize) {
    let cpu = read_cpu_model();
    let ram = read_total_ram_gib();
    let git = read_git_short_sha();
    let logical_cpus = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    let mode = if cfg.quick { "quick" } else { "full" };
    let filter_desc = cfg.filter.as_deref().unwrap_or("-");

    out_println("==========================================================================");
    out_println(&format!(
        "StatOxide Layer-1 Benchmarks (so-bench v{}, git={git}, profile={profile})",
        so_core::VERSION
    ));
    out_println(&format!(
        "Hardware: {cpu} | {logical_cpus} logical CPUs | RAM {ram} | {}/{}",
        std::env::consts::OS,
        std::env::consts::ARCH
    ));
    out_println(&format!(
        "Run: suites={suite_count} | mode={mode} | threads={} | filter={filter_desc}",
        cfg.threads
    ));
    out_println("==========================================================================");
}

fn run_main() -> Result<(), String> {
    let cli = parse_cli()?;
    if cli.show_help {
        print_usage();
        return Ok(());
    }
    if cli.list {
        out_println("Registered StatOxide Layer-1 suites:");
        for suite in SUITES {
            out_println(&format!(
                "  {:<12} {:<10} (tier={})",
                suite.crate_name, suite.short_name, suite.tier
            ));
        }
        return Ok(());
    }

    let selected = resolve_suites(&cli.suites)?;
    let threads = init_threads(cli.threads)?;
    let cfg = RunConfig {
        quick: cli.quick,
        filter: cli.filter,
        threads,
    };

    if !cli.json {
        print_banner(&cfg, selected.len());
    }

    for suite in selected {
        let results = (suite.run_fn)(&cfg)?;
        if results.is_empty() {
            continue;
        }
        if !cli.json {
            out_println(&format!(
                "\n=== {} ({}) [mode={}, threads={}] ===",
                suite.crate_name,
                suite.tier,
                if cfg.quick { "quick" } else { "full" },
                cfg.threads
            ));
        }
        for res in &results {
            if cli.json {
                emit_json_line(res);
            } else {
                emit_human_line(res);
            }
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    match run_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            err_eprintln(&format!("error: {err}"));
            ExitCode::FAILURE
        }
    }
}
