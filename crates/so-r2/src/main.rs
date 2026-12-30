//! Command-line interface for `so-r2` (StatOxide Pure-Rust R-to-Rust Compiler).

#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    reason = "CLI binary delegates to the so_r2 library crate"
)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use so_r2::{
    AutodiffMode, CodegenConfig, ScaffoldConfig, SoR2Error, TraceArtifact, TracerConfig,
    audit_path, compile_r_package_dir, compile_r_to_ir_and_rust, compile_r_to_rust,
    generate_rpkg_scaffold, trace_r_script,
};

#[allow(clippy::print_stdout, reason = "CLI stdout reporting")]
fn out_println(msg: &str) {
    println!("{msg}");
}

#[allow(clippy::print_stderr, reason = "CLI stderr diagnostic reporting")]
fn err_eprintln(msg: &str) {
    eprintln!("{msg}");
}

fn print_usage() {
    out_println(
        "so-r2 — Pure-Rust R-to-Rust statistical compiler for StatOxide (v2.0)

USAGE:
  so-r2 audit <path.R | pkg_dir> [--json] [-o <report>]
  so-r2 scaffold-rpkg <src.R | pkg_dir> [--out <dir>] [--pkg-name <name>]
        [--emit-savvy] [--emit-pyo3] [--trace <trace.json> | --example <example.R>]
        [--override <name=type>]... [--ad-mode auto|forward|reverse|hyperdual|fd]
        [--require-ad] [--parallel]
  so-r2 trace <estimator.R> --example <example.R> [-o <trace.json>] [--fn <name>] [--timeout-secs <n>]
  so-r2 translate <estimator.R | pkg_dir> [--trace <trace.json> | --example <example.R>]
        [--override <name=type>]... [-o <out.rs>] [--test-out <test.rs>]
        [--ad-mode auto|forward|reverse|hyperdual|fd] [--require-ad] [--parallel]
        [--rtol <f64>] [--atol <f64>] [--infer-adapter] [--infer-obs-param <name>]...
  so-r2 absorb <estimator.R> --example <example.R> --into <target.rs> [--test-into <test.rs>]
        [--override <name=type>]... [--ad-mode auto|forward|reverse|hyperdual|fd] [--require-ad]
        [--parallel] [--dry-run] [--infer-adapter] [--infer-obs-param <name>]...
  so-r2 verify <estimator.R | pkg_dir> [--example <example.R> | --trace <trace.json>]
        [--override <name=type>]... [--ad-mode auto|forward|reverse|hyperdual|fd] [--require-ad]
        [--parallel] [--infer-adapter] [--infer-obs-param <name>]...",
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let result = match args[0].as_str() {
        "audit" => cmd_audit(&args[1..]),
        "scaffold-rpkg" => cmd_scaffold_rpkg(&args[1..]),
        "trace" => cmd_trace(&args[1..]),
        "translate" => cmd_translate(&args[1..]),
        "absorb" => cmd_absorb(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        other => Err(SoR2Error::InvalidArgument(format!(
            "unknown subcommand `{other}` (expected `audit`, `scaffold-rpkg`, `trace`, `translate`, `absorb`, or `verify`)"
        ))),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(SoR2Error::CompileFailed(diags)) => {
            for d in &diags {
                err_eprintln(&d.to_string());
            }
            ExitCode::FAILURE
        }
        Err(err) => {
            err_eprintln(&format!("error: {err}"));
            ExitCode::FAILURE
        }
    }
}

fn next_val<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, SoR2Error> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| SoR2Error::InvalidArgument(format!("missing value for `{flag}`")))
}

fn cmd_audit(args: &[String]) -> Result<(), SoR2Error> {
    let mut target: Option<PathBuf> = None;
    let mut as_json = false;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => as_json = true,
            "-o" | "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            flag if flag.starts_with('-') => {
                return Err(SoR2Error::InvalidArgument(format!("unknown flag `{flag}`")));
            }
            pos => {
                if target.is_none() {
                    target = Some(PathBuf::from(pos));
                } else {
                    return Err(SoR2Error::InvalidArgument(format!(
                        "unexpected positional argument `{pos}`"
                    )));
                }
            }
        }
        i += 1;
    }

    let path = target
        .ok_or_else(|| SoR2Error::InvalidArgument("missing `<path>` for `audit`".to_owned()))?;
    let report = audit_path(&path)?;
    let rendered = if as_json {
        report.to_json_pretty()?
    } else {
        report.render_markdown()
    };

    if let Some(out) = out_path {
        write_with_parents(&out, &rendered)?;
        out_println(&format!(
            "Wrote audit report ({} file(s), {} function(s)) to {}",
            report.files_scanned.len(),
            report.functions.len(),
            out.display()
        ));
    } else {
        out_println(&rendered);
    }
    Ok(())
}

fn cmd_scaffold_rpkg(args: &[String]) -> Result<(), SoR2Error> {
    let mut src_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut trace_path: Option<PathBuf> = None;
    let mut example_path: Option<PathBuf> = None;
    let mut emit_savvy = false;
    let mut emit_pyo3 = false;
    let mut pkg_name: Option<String> = None;
    let mut cfg = CodegenConfig::default();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--src" => src_path = Some(PathBuf::from(next_val(args, &mut i, "--src")?)),
            "-o" | "--out" => out_dir = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            "--pkg-name" => pkg_name = Some(next_val(args, &mut i, "--pkg-name")?.to_owned()),
            "--emit-savvy" => emit_savvy = true,
            "--emit-pyo3" => emit_pyo3 = true,
            "--trace" => trace_path = Some(PathBuf::from(next_val(args, &mut i, "--trace")?)),
            "--example" => example_path = Some(PathBuf::from(next_val(args, &mut i, "--example")?)),
            "--override" => {
                let spec = next_val(args, &mut i, "--override")?;
                cfg.overrides.insert_spec(spec)?;
            }
            "--ad-mode" => {
                let raw = next_val(args, &mut i, "--ad-mode")?;
                cfg.ad_mode = AutodiffMode::parse(raw).ok_or_else(|| {
                    SoR2Error::InvalidArgument(format!("invalid --ad-mode `{raw}`"))
                })?;
            }
            "--require-ad" => cfg.require_ad = true,
            "--parallel" => cfg.parallel = true,
            "--rustfmt" => cfg.run_rustfmt = true,
            flag if flag.starts_with('-') => {
                return Err(SoR2Error::InvalidArgument(format!("unknown flag `{flag}`")));
            }
            pos => {
                if src_path.is_none() {
                    src_path = Some(PathBuf::from(pos));
                } else if out_dir.is_none() {
                    out_dir = Some(PathBuf::from(pos));
                } else {
                    return Err(SoR2Error::InvalidArgument(format!(
                        "unexpected positional argument `{pos}`"
                    )));
                }
            }
        }
        i += 1;
    }

    if !emit_savvy && !emit_pyo3 {
        emit_savvy = true;
    }

    let input = src_path.ok_or_else(|| {
        SoR2Error::InvalidArgument("missing `<src.R | pkg_dir>` for `scaffold-rpkg`".to_owned())
    })?;
    let inferred_name = input
        .file_stem()
        .and_then(|s| s.to_str())
        .map_or_else(|| "so_r2_pkg".to_owned(), so_r2::to_rust_ident);
    let package_name = pkg_name.unwrap_or(inferred_name);
    cfg.module_name = package_name.clone();

    let target_dir = out_dir.unwrap_or_else(|| PathBuf::from(format!("{package_name}_rpkg")));

    let (ir_mod, artifact) = if input.is_dir() {
        let trace = load_or_run_trace(&input, trace_path.as_deref(), example_path.as_deref())?;
        compile_r_package_dir(&input, &trace, &cfg)?
    } else {
        let trace = load_or_run_trace(&input, trace_path.as_deref(), example_path.as_deref())?;
        let source = fs::read_to_string(&input)?;
        let filename = input
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("estimator.R");
        compile_r_to_ir_and_rust(&source, filename, &trace, &cfg)
            .map_err(SoR2Error::CompileFailed)?
    };

    for diag in &artifact.diagnostics {
        err_eprintln(&diag.to_string());
    }

    let scaf_cfg = ScaffoldConfig {
        package_name: package_name.clone(),
        emit_savvy,
        emit_pyo3,
        enable_parallel: cfg.parallel,
        ..ScaffoldConfig::default()
    };
    let bundle = generate_rpkg_scaffold(&ir_mod, &artifact, &scaf_cfg);
    bundle.write_to_dir(&target_dir)?;

    out_println(&format!(
        "Scaffolded `{package_name}` ({} file(s), savvy={emit_savvy}, pyo3={emit_pyo3}) into {}",
        bundle.files.len(),
        target_dir.display()
    ));
    Ok(())
}

fn cmd_trace(args: &[String]) -> Result<(), SoR2Error> {
    let mut estimator: Option<PathBuf> = None;
    let mut example: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut cfg = TracerConfig::default();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--example" => example = Some(PathBuf::from(next_val(args, &mut i, "--example")?)),
            "-o" | "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            "--fn" => cfg
                .target_functions
                .push(next_val(args, &mut i, "--fn")?.to_owned()),
            "--timeout-secs" => {
                let raw = next_val(args, &mut i, "--timeout-secs")?;
                cfg.timeout_secs = raw.parse::<u64>().map_err(|_| {
                    SoR2Error::InvalidArgument(format!("invalid --timeout-secs `{raw}`"))
                })?;
            }
            "--rscript" => cfg.rscript_bin = PathBuf::from(next_val(args, &mut i, "--rscript")?),
            flag if flag.starts_with('-') => {
                return Err(SoR2Error::InvalidArgument(format!("unknown flag `{flag}`")));
            }
            pos => {
                if estimator.is_none() {
                    estimator = Some(PathBuf::from(pos));
                } else {
                    return Err(SoR2Error::InvalidArgument(format!(
                        "unexpected positional argument `{pos}`"
                    )));
                }
            }
        }
        i += 1;
    }

    let est = estimator
        .ok_or_else(|| SoR2Error::InvalidArgument("missing `<estimator.R>` path".to_owned()))?;
    let ex = example
        .ok_or_else(|| SoR2Error::InvalidArgument("missing `--example <example.R>`".to_owned()))?;

    let artifact = trace_r_script(&est, &ex, &cfg)?;
    let json = artifact.to_json_pretty()?;

    if let Some(out) = out_path {
        write_with_parents(&out, &json)?;
        out_println(&format!(
            "Wrote trace ({} call(s), R `{}`) to {}",
            artifact.calls.len(),
            artifact.metadata.r_version,
            out.display()
        ));
    } else {
        out_println(&json);
    }
    Ok(())
}

fn cmd_translate(args: &[String]) -> Result<(), SoR2Error> {
    let mut estimator: Option<PathBuf> = None;
    let mut trace_path: Option<PathBuf> = None;
    let mut example_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut test_out: Option<PathBuf> = None;
    let mut cfg = CodegenConfig::default();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--trace" => trace_path = Some(PathBuf::from(next_val(args, &mut i, "--trace")?)),
            "--example" => example_path = Some(PathBuf::from(next_val(args, &mut i, "--example")?)),
            "-o" | "--out" => out_path = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            "--test-out" => test_out = Some(PathBuf::from(next_val(args, &mut i, "--test-out")?)),
            "--module-name" => {
                cfg.module_name = next_val(args, &mut i, "--module-name")?.to_owned();
            }
            "--override" => {
                let spec = next_val(args, &mut i, "--override")?;
                cfg.overrides.insert_spec(spec)?;
            }
            "--ad-mode" => {
                let raw = next_val(args, &mut i, "--ad-mode")?;
                cfg.ad_mode = AutodiffMode::parse(raw).ok_or_else(|| {
                    SoR2Error::InvalidArgument(format!("invalid --ad-mode `{raw}`"))
                })?;
            }
            "--require-ad" => cfg.require_ad = true,
            "--parallel" => cfg.parallel = true,
            "--infer-adapter" => cfg.emit_infer_adapter = true,
            "--infer-obs-param" => {
                let name = next_val(args, &mut i, "--infer-obs-param")?.to_owned();
                cfg.infer_obs_params.get_or_insert_with(Vec::new).push(name);
            }
            "--rustfmt" => cfg.run_rustfmt = true,
            "--rtol" => {
                let raw = next_val(args, &mut i, "--rtol")?;
                cfg.rtol = raw
                    .parse::<f64>()
                    .map_err(|_| SoR2Error::InvalidArgument(format!("invalid --rtol `{raw}`")))?;
            }
            "--atol" => {
                let raw = next_val(args, &mut i, "--atol")?;
                cfg.atol = raw
                    .parse::<f64>()
                    .map_err(|_| SoR2Error::InvalidArgument(format!("invalid --atol `{raw}`")))?;
            }
            flag if flag.starts_with('-') => {
                return Err(SoR2Error::InvalidArgument(format!("unknown flag `{flag}`")));
            }
            pos => {
                if estimator.is_none() {
                    estimator = Some(PathBuf::from(pos));
                } else {
                    return Err(SoR2Error::InvalidArgument(format!(
                        "unexpected positional argument `{pos}`"
                    )));
                }
            }
        }
        i += 1;
    }

    let est = estimator
        .ok_or_else(|| SoR2Error::InvalidArgument("missing `<estimator.R>` path".to_owned()))?;
    if cfg.module_name == "translated_estimator"
        && let Some(stem) = est.file_stem().and_then(|s| s.to_str())
    {
        cfg.module_name = so_r2::to_rust_ident(stem);
    }

    let trace = load_or_run_trace(&est, trace_path.as_deref(), example_path.as_deref())?;
    let generated = if est.is_dir() {
        compile_r_package_dir(&est, &trace, &cfg)?.1
    } else {
        let source = fs::read_to_string(&est)?;
        let filename = est
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("estimator.R");
        compile_r_to_rust(&source, filename, &trace, &cfg).map_err(SoR2Error::CompileFailed)?
    };

    for diag in &generated.diagnostics {
        err_eprintln(&diag.to_string());
    }

    if let Some(out) = out_path {
        write_with_parents(&out, &generated.rust_source)?;
        out_println(&format!("Wrote Rust module to {}", out.display()));
    } else {
        out_println(&generated.rust_source);
    }

    if let Some(tout) = test_out {
        write_with_parents(&tout, &generated.oracle_test_source)?;
        out_println(&format!("Wrote golden parity tests to {}", tout.display()));
    }
    Ok(())
}

fn cmd_absorb(args: &[String]) -> Result<(), SoR2Error> {
    let mut estimator: Option<PathBuf> = None;
    let mut example: Option<PathBuf> = None;
    let mut into: Option<PathBuf> = None;
    let mut test_into: Option<PathBuf> = None;
    let mut target_crate: Option<String> = None;
    let mut module_name: Option<String> = None;
    let mut dry_run = false;
    let mut cfg = CodegenConfig {
        run_rustfmt: true,
        ..CodegenConfig::default()
    };

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--example" => example = Some(PathBuf::from(next_val(args, &mut i, "--example")?)),
            "--into" => into = Some(PathBuf::from(next_val(args, &mut i, "--into")?)),
            "--test-into" => {
                test_into = Some(PathBuf::from(next_val(args, &mut i, "--test-into")?));
            }
            "--target-crate" => {
                target_crate = Some(next_val(args, &mut i, "--target-crate")?.to_owned());
            }
            "--module" => module_name = Some(next_val(args, &mut i, "--module")?.to_owned()),
            "--override" => cfg
                .overrides
                .insert_spec(next_val(args, &mut i, "--override")?)?,
            "--ad-mode" => {
                let raw = next_val(args, &mut i, "--ad-mode")?;
                cfg.ad_mode = AutodiffMode::parse(raw).ok_or_else(|| {
                    SoR2Error::InvalidArgument(format!("invalid --ad-mode `{raw}`"))
                })?;
            }
            "--require-ad" => cfg.require_ad = true,
            "--parallel" => cfg.parallel = true,
            "--infer-adapter" => cfg.emit_infer_adapter = true,
            "--infer-obs-param" => {
                let name = next_val(args, &mut i, "--infer-obs-param")?.to_owned();
                cfg.infer_obs_params.get_or_insert_with(Vec::new).push(name);
            }
            "--dry-run" => dry_run = true,
            flag if flag.starts_with('-') => {
                return Err(SoR2Error::InvalidArgument(format!("unknown flag `{flag}`")));
            }
            pos => {
                if estimator.is_none() {
                    estimator = Some(PathBuf::from(pos));
                } else {
                    return Err(SoR2Error::InvalidArgument(format!(
                        "unexpected positional argument `{pos}`"
                    )));
                }
            }
        }
        i += 1;
    }

    let est = estimator
        .ok_or_else(|| SoR2Error::InvalidArgument("missing `<estimator.R>` path".to_owned()))?;
    let ex = example
        .ok_or_else(|| SoR2Error::InvalidArgument("missing `--example <example.R>`".to_owned()))?;

    let target_rs = if let Some(p) = into {
        p
    } else if let (Some(krate), Some(mname)) = (&target_crate, &module_name) {
        PathBuf::from("crates")
            .join(krate)
            .join("src")
            .join(format!("{mname}.rs"))
    } else {
        return Err(SoR2Error::InvalidArgument(
            "provide either `--into <target.rs>` or `--target-crate <crate> --module <name>`"
                .to_owned(),
        ));
    };

    if let Some(mname) = &module_name {
        cfg.module_name = mname.clone();
    } else if let Some(stem) = target_rs.file_stem().and_then(|s| s.to_str()) {
        cfg.module_name = so_r2::to_rust_ident(stem);
    }

    let trace = trace_r_script(&est, &ex, &TracerConfig::default())?;
    let source = fs::read_to_string(&est)?;
    let filename = est
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("estimator.R");

    let generated =
        compile_r_to_rust(&source, filename, &trace, &cfg).map_err(SoR2Error::CompileFailed)?;

    for diag in &generated.diagnostics {
        err_eprintln(&diag.to_string());
    }

    if dry_run {
        out_println(&format!(
            "[dry-run] Would write {} bytes to {}",
            generated.rust_source.len(),
            target_rs.display()
        ));
        if let Some(tpath) = &test_into {
            out_println(&format!(
                "[dry-run] Would write {} bytes to {}",
                generated.oracle_test_source.len(),
                tpath.display()
            ));
        }
        return Ok(());
    }

    let combined = if test_into.is_some() {
        generated.rust_source.clone()
    } else {
        format!(
            "{}\n{}\n",
            generated.rust_source, generated.oracle_test_source
        )
    };
    write_with_parents(&target_rs, &combined)?;
    out_println(&format!(
        "Absorbed Rust module into {}",
        target_rs.display()
    ));

    if let Some(tpath) = test_into {
        write_with_parents(&tpath, &generated.oracle_test_source)?;
        out_println(&format!(
            "Absorbed golden parity test into {}",
            tpath.display()
        ));
    }
    if let Some(krate) = target_crate {
        out_println(&format!(
            "Next steps: register `pub mod {};`, then run `CARGO_BUILD_JOBS=4 cargo test -p {krate}` and `just check`.",
            cfg.module_name
        ));
    }
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), SoR2Error> {
    let mut estimator: Option<PathBuf> = None;
    let mut example_path: Option<PathBuf> = None;
    let mut trace_path: Option<PathBuf> = None;
    let mut cfg = CodegenConfig::default();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--example" => example_path = Some(PathBuf::from(next_val(args, &mut i, "--example")?)),
            "--trace" => trace_path = Some(PathBuf::from(next_val(args, &mut i, "--trace")?)),
            "--override" => cfg
                .overrides
                .insert_spec(next_val(args, &mut i, "--override")?)?,
            "--ad-mode" => {
                let raw = next_val(args, &mut i, "--ad-mode")?;
                cfg.ad_mode = AutodiffMode::parse(raw).ok_or_else(|| {
                    SoR2Error::InvalidArgument(format!("invalid --ad-mode `{raw}`"))
                })?;
            }
            "--require-ad" => cfg.require_ad = true,
            "--parallel" => cfg.parallel = true,
            "--infer-adapter" => cfg.emit_infer_adapter = true,
            "--infer-obs-param" => {
                let name = next_val(args, &mut i, "--infer-obs-param")?.to_owned();
                cfg.infer_obs_params.get_or_insert_with(Vec::new).push(name);
            }
            "--rtol" => {
                let raw = next_val(args, &mut i, "--rtol")?;
                cfg.rtol = raw
                    .parse::<f64>()
                    .map_err(|_| SoR2Error::InvalidArgument(format!("invalid --rtol `{raw}`")))?;
            }
            "--atol" => {
                let raw = next_val(args, &mut i, "--atol")?;
                cfg.atol = raw
                    .parse::<f64>()
                    .map_err(|_| SoR2Error::InvalidArgument(format!("invalid --atol `{raw}`")))?;
            }
            flag if flag.starts_with('-') => {
                return Err(SoR2Error::InvalidArgument(format!("unknown flag `{flag}`")));
            }
            pos => {
                if estimator.is_none() {
                    estimator = Some(PathBuf::from(pos));
                } else {
                    return Err(SoR2Error::InvalidArgument(format!(
                        "unexpected positional argument `{pos}`"
                    )));
                }
            }
        }
        i += 1;
    }

    let est = estimator
        .ok_or_else(|| SoR2Error::InvalidArgument("missing `<estimator.R>` path".to_owned()))?;
    let trace = load_or_run_trace(&est, trace_path.as_deref(), example_path.as_deref())?;
    let filename = est
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("estimator.R");

    let generated = if est.is_dir() {
        compile_r_package_dir(&est, &trace, &cfg)?.1
    } else {
        let source = fs::read_to_string(&est)?;
        compile_r_to_rust(&source, filename, &trace, &cfg).map_err(SoR2Error::CompileFailed)?
    };

    for diag in &generated.diagnostics {
        err_eprintln(&diag.to_string());
    }

    let hygiene_issues = audit_generated_hygiene(&generated.rust_source);
    if !hygiene_issues.is_empty() {
        return Err(SoR2Error::InvalidArgument(format!(
            "generated Rust failed hygiene audit: {}",
            hygiene_issues.join(", ")
        )));
    }

    out_println(&format!(
        "so-r2 verify PASS: file={filename}, calls={}, ad_strategy={:?}, warnings={}, rust_bytes={}, test_bytes={}",
        trace.calls.len(),
        generated.ad_strategy_used,
        generated.diagnostics.len(),
        generated.rust_source.len(),
        generated.oracle_test_source.len(),
    ));
    Ok(())
}

fn load_or_run_trace(
    estimator: &Path,
    trace_path: Option<&Path>,
    example_path: Option<&Path>,
) -> Result<TraceArtifact, SoR2Error> {
    if let Some(tp) = trace_path {
        let raw = fs::read_to_string(tp)?;
        return TraceArtifact::from_json_str(&raw);
    }
    if let Some(ep) = example_path {
        return trace_r_script(estimator, ep, &TracerConfig::default());
    }
    let name = estimator
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("estimator.R");
    Ok(TraceArtifact::empty(name, "offline"))
}

fn write_with_parents(path: &Path, content: &str) -> Result<(), SoR2Error> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, content)?;
    Ok(())
}

fn audit_generated_hygiene(src: &str) -> Vec<&'static str> {
    let mut issues = Vec::new();
    if !src.contains("#![forbid(unsafe_code)]") {
        issues.push("missing #![forbid(unsafe_code)]");
    }
    if src.contains(".unwra") && src.contains("p(") {
        // Avoid writing the forbidden token sequence directly while still detecting it.
        let needle = concat!(".un", "wrap(");
        if src.contains(needle) {
            issues.push("contains unwrap call");
        }
    }
    let exp_needle = concat!(".ex", "pect(");
    if src.contains(exp_needle) {
        issues.push("contains expect call");
    }
    let pan_needle = concat!("pan", "ic!(");
    if src.contains(pan_needle) {
        issues.push("contains panic macro");
    }
    issues
}
