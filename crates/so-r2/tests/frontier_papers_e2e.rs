//! End-to-End Verification Suite for the 12 Curated Frontier Papers (2020-2024)
//! compiled through `so-r2` 2.0 (`audit`, `compile_r_to_ir_and_rust`,
//! `compile_r_package_sources`, `generate_rpkg_scaffold`, `ReverseGraph`,
//! `ForwardDual`, `HyperDual`, numerical hardening, S3 dispatch, `--parallel`,
//! and `--infer-adapter`).
//!
//! Every paper fixture under `tests/frontier_papers/` obeys strict clean-room
//! licensing hygiene:
//! - **Tier A (MIT / BSD-3-Clause):** `p01_synthdid.R`, `p02_honest_did.R`,
//!   `p04_cfcausal.R`, `p05_cfsurvival.R`, `p08_derandom_knockoffs.R`.
//! - **Tier B (Clean-Room Paper Equations, zero GPL code):** `p03_auto_dml.R`,
//!   `p06_scpc_spatial.R`, `p07_adjusted_el.R`, `p09_lag_augmented_lp.R`,
//!   `p10_gas_volatility.R`, `p11_adaptive_huber.R`, `p12_gaussian_vi.R`.

#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    clippy::panic_in_result_fn,
    reason = "integration test harness links workspace kernel crates and uses standard assert! macros alongside ? error propagation"
)]

mod common;

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use so_r2::{
    AdEligibility, AutodiffMode, CodegenConfig, GeneratedArtifact, HotspotKind, ScaffoldConfig,
    TraceArtifact, TracerConfig, TypeOverrides, audit_r_source, compile_r_package_sources,
    compile_r_to_ir_and_rust, generate_rpkg_scaffold, trace_r_sources,
};

type TestResult = Result<(), Box<dyn Error>>;

static E2E_COUNTER: AtomicU64 = AtomicU64::new(1);

const ALL_12_PAPERS: [(&str, &str); 12] = [
    ("p01_synthdid", "p01_synthdid.R"),
    ("p02_honest_did", "p02_honest_did.R"),
    ("p03_auto_dml", "p03_auto_dml.R"),
    ("p04_cfcausal", "p04_cfcausal.R"),
    ("p05_cfsurvival", "p05_cfsurvival.R"),
    ("p06_scpc_spatial", "p06_scpc_spatial.R"),
    ("p07_adjusted_el", "p07_adjusted_el.R"),
    ("p08_derandom_knockoffs", "p08_derandom_knockoffs.R"),
    ("p09_lag_augmented_lp", "p09_lag_augmented_lp.R"),
    ("p10_gas_volatility", "p10_gas_volatility.R"),
    ("p11_adaptive_huber", "p11_adaptive_huber.R"),
    ("p12_gaussian_vi", "p12_gaussian_vi.R"),
];

fn frontier_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("frontier_papers")
}

fn read_paper_source(filename: &str) -> Result<String, Box<dyn Error>> {
    let path = frontier_dir().join(filename);
    Ok(fs::read_to_string(&path)?)
}

fn find_rscript() -> Result<PathBuf, Box<dyn Error>> {
    if let Ok(out) = Command::new("Rscript").arg("--version").output()
        && out.status.success()
    {
        return Ok(PathBuf::from("Rscript"));
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let r_462 = PathBuf::from(&local_app_data)
            .join("Programs")
            .join("R")
            .join("R-4.6.2")
            .join("bin")
            .join("Rscript.exe");
        if r_462.is_file() {
            return Ok(r_462);
        }
        let r_root = PathBuf::from(&local_app_data).join("Programs").join("R");
        if let Ok(entries) = fs::read_dir(&r_root) {
            for entry in entries.flatten() {
                let cand = entry.path().join("bin").join("Rscript.exe");
                if cand.is_file() {
                    return Ok(cand);
                }
            }
        }
    }
    let pf_root = PathBuf::from(r"C:\Program Files\R");
    if let Ok(entries) = fs::read_dir(&pf_root) {
        for entry in entries.flatten() {
            let cand = entry.path().join("bin").join("Rscript.exe");
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    Err("could not locate Rscript executable on PATH or standard install locations".into())
}

fn tracer_config_with_targets(targets: Vec<String>) -> Result<TracerConfig, Box<dyn Error>> {
    let rscript_bin = find_rscript()?;
    Ok(TracerConfig {
        rscript_bin,
        timeout_secs: 90,
        target_functions: targets,
    })
}

fn assert_generated_hygiene(paper_id: &str, artifact: &GeneratedArtifact) -> TestResult {
    assert!(
        artifact.rust_source.contains("#![forbid(unsafe_code)]"),
        "{paper_id}: generated Rust missing `#![forbid(unsafe_code)]`"
    );
    for forbidden in [".unwrap(", ".expect(", "panic!(", "unsafe {", ".mul_add("] {
        assert!(
            !artifact.rust_source.contains(forbidden),
            "{paper_id}: generated Rust contains forbidden `{forbidden}`"
        );
    }
    Ok(())
}

/// Compile `combined_rs` via `rustc @rustc_args.rsp` (using a response file to
/// avoid Windows' 32 KiB `CreateProcess` command-line limit `code: 206`) with
/// `--edition 2024 --test -D warnings`, then execute the generated parity tests!
fn compile_and_run_generated_rust(test_id: &str, combined_rs: &str) -> TestResult {
    let (search_dirs, rlibs) = common::discover_kernel_rlibs();
    let seq = E2E_COUNTER.fetch_add(1, Ordering::Relaxed);
    let work_dir = std::env::temp_dir().join(format!(
        "so_r2_frontier_{test_id}_{}_{seq}",
        std::process::id()
    ));
    fs::create_dir_all(&work_dir)?;

    let src_path = work_dir.join(format!("{test_id}.rs"));
    let bin_name = if cfg!(windows) {
        format!("{test_id}_test_bin.exe")
    } else {
        format!("{test_id}_test_bin")
    };
    let bin_path = work_dir.join(bin_name);
    let rsp_path = work_dir.join("rustc_args.rsp");

    fs::write(&src_path, combined_rs)?;

    let mut args: Vec<String> = vec![
        "--edition".to_owned(),
        "2024".to_owned(),
        "--test".to_owned(),
        "-D".to_owned(),
        "warnings".to_owned(),
    ];
    for dir in &search_dirs {
        args.push("-L".to_owned());
        args.push(format!("dependency={}", dir.display()));
    }
    for (krate, path) in &rlibs {
        args.push("--extern".to_owned());
        args.push(format!("{krate}={}", path.display()));
    }
    args.push(src_path.display().to_string());
    args.push("-o".to_owned());
    args.push(bin_path.display().to_string());

    fs::write(&rsp_path, args.join("\n"))?;

    let compile_out = Command::new("rustc")
        .arg(format!("@{}", rsp_path.display()))
        .output()?;
    if !compile_out.status.success() {
        let stderr = String::from_utf8_lossy(&compile_out.stderr).to_string();
        let _ = fs::remove_dir_all(&work_dir);
        return Err(format!(
            "generated Rust for `{test_id}` failed `rustc --edition 2024 --test -D warnings`:\n--- STDERR ---\n{stderr}\n--- GENERATED CODE ---\n{combined_rs}"
        )
        .into());
    }

    let run_out = Command::new(&bin_path).arg("--nocapture").output()?;
    let stdout = String::from_utf8_lossy(&run_out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&run_out.stderr).to_string();
    let _ = fs::remove_dir_all(&work_dir);

    if !run_out.status.success() {
        return Err(format!(
            "generated oracle parity tests failed for `{test_id}`:\n--- STDOUT ---\n{stdout}\n--- STDERR ---\n{stderr}\n--- GENERATED CODE ---\n{combined_rs}"
        )
        .into());
    }
    Ok(())
}

fn compile_diags_err(paper_id: &str, diags: Vec<so_r2::SoR2Diagnostic>) -> Box<dyn Error> {
    let rendered: Vec<String> = diags
        .into_iter()
        .map(|d| format!("[{}] {}:{} {}", d.code, d.filename, d.span.line, d.message))
        .collect();
    format!("{paper_id} compilation failed:\n{}", rendered.join("\n")).into()
}

// ============================================================================
// Portfolio-Wide Static Audit Gate (ALL 12 Frontier Papers, Zero Blockers)
// ============================================================================

#[test]
fn frontier_all_12_papers_static_audit_zero_blockers() -> TestResult {
    let mut total_hardening = 0usize;
    let mut total_parallel = 0usize;
    let mut total_ad_upgradable = 0usize;

    for (paper_id, filename) in ALL_12_PAPERS {
        let src = read_paper_source(filename)?;
        let report = audit_r_source(&src, filename);

        assert!(
            report.parse_diagnostics.is_empty(),
            "{paper_id}: unexpected parse diagnostics: {:?}",
            report.parse_diagnostics
        );
        assert!(
            report.summary.total_functions >= 1,
            "{paper_id}: expected at least 1 top-level function"
        );
        assert_eq!(
            report.summary.blocked_functions, 0,
            "{paper_id}: expected 0 blocked functions (E001/E002/E005), got {:?}",
            report.functions
        );
        assert_eq!(
            report.summary.compilable_functions, report.summary.total_functions,
            "{paper_id}: all functions must be compilable"
        );

        let md = report.render_markdown();
        assert!(md.contains("Summary"), "{paper_id}: markdown summary");
        let js = report.to_json_pretty()?;
        assert!(
            js.contains("overall_speedup_band"),
            "{paper_id}: json output"
        );

        total_hardening += report.summary.hardening_count;
        total_parallel += report.summary.parallel_candidates;
        total_ad_upgradable += report.summary.ad_upgradable_functions;

        match paper_id {
            "p01_synthdid" => {
                assert!(report.summary.hardening_count >= 1);
                assert!(report.summary.parallel_candidates >= 1);
                assert!(report.summary.ad_upgradable_functions >= 1);
            }
            "p02_honest_did" => {
                assert!(report.summary.parallel_candidates >= 1);
                assert!(report.summary.ad_upgradable_functions >= 1);
            }
            "p04_cfcausal" => {
                assert!(report.summary.hardening_count >= 1);
                assert!(report.summary.parallel_candidates >= 1);
                assert!(report.summary.ad_upgradable_functions >= 1);
            }
            "p05_cfsurvival" => {
                assert!(report.summary.parallel_candidates >= 1);
                assert!(report.summary.ad_upgradable_functions >= 1);
            }
            "p07_adjusted_el" => {
                assert_eq!(report.functions[0].ad_eligibility, AdEligibility::HyperDual);
            }
            "p08_derandom_knockoffs" => {
                assert!(report.summary.parallel_candidates >= 1);
                assert!(
                    report.functions[0]
                        .hotspots
                        .contains(&HotspotKind::MatrixHeavy)
                );
            }
            "p09_lag_augmented_lp" => {
                assert!(report.summary.parallel_candidates >= 1);
                assert!(
                    report.functions[0]
                        .hotspots
                        .contains(&HotspotKind::SequentialLoop)
                );
            }
            "p10_gas_volatility" => {
                assert!(report.summary.hardening_count >= 2);
                assert_eq!(report.functions[0].ad_eligibility, AdEligibility::HyperDual);
                assert!(
                    report.functions[0]
                        .hotspots
                        .contains(&HotspotKind::SequentialLoop)
                );
            }
            "p11_adaptive_huber" => {
                assert_eq!(
                    report.functions[0].ad_eligibility,
                    AdEligibility::ForwardDual
                );
            }
            "p12_gaussian_vi" => {
                assert!(report.summary.hardening_count >= 2);
                assert_eq!(report.functions[0].ad_eligibility, AdEligibility::HyperDual);
            }
            _ => {}
        }
    }

    assert!(
        total_hardening >= 6,
        "expected >= 6 hardening opportunities"
    );
    assert!(total_parallel >= 6, "expected >= 6 parallel candidates");
    assert!(total_ad_upgradable >= 9, "expected >= 9 AD upgradable fns");
    Ok(())
}

// ============================================================================
// Wave 1: Compiler Core & AD Stress-Test (Papers 10, 11, 7, 9)
// ============================================================================

#[test]
fn frontier_wave1_p10_gas_volatility_e2e() -> TestResult {
    let src = read_paper_source("p10_gas_volatility.R")?;
    let example_r = r#"
set.seed(202610)
T_len <- 400L
y <- numeric(T_len)
f_t <- 0.0
for (t in seq_len(T_len)) {
  y[t] <- sqrt(exp(f_t)) * rt(1, df = 6.0) * sqrt(4.0 / 6.0)
  s_t <- 0.5 * (7.0 * y[t]^2 / (4.0 * exp(f_t) + y[t]^2) - 1.0)
  f_t <- 0.02 + 0.18 * s_t + 0.85 * f_t
}
res <- gas_t_mle(y)
"#;
    let trace = trace_r_sources(
        &src,
        "p10_gas_volatility.R",
        example_r,
        "p10_example.R",
        &tracer_config_with_targets(vec!["gas_t_mle".to_owned()])?,
    )?;

    let cfg = CodegenConfig {
        module_name: "p10_gas_volatility".to_owned(),
        ad_mode: AutodiffMode::ReverseGraph,
        require_ad: true,
        rtol: 3e-3,
        atol: 2e-3,
        ..CodegenConfig::default()
    };
    let (_, artifact) = compile_r_to_ir_and_rust(&src, "p10_gas_volatility.R", &trace, &cfg)
        .map_err(|d| compile_diags_err("p10_gas_volatility", d))?;

    assert_generated_hygiene("p10_gas_volatility", &artifact)?;
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ReverseGraph));
    assert!(artifact.rust_source.contains("so_autodiff::GraphBuilder"));
    assert!(artifact.rust_source.contains("expit("));
    assert!(artifact.rust_source.contains("ln_1p("));
    assert!(artifact.rust_source.contains("eval_hessian"));

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("p10_gas_volatility", &combined)
}

#[test]
fn frontier_wave1_p11_adaptive_huber_e2e() -> TestResult {
    let src = read_paper_source("p11_adaptive_huber.R")?;
    let example_r = r#"
set.seed(1111)
n <- 90L
x1 <- seq(-2.0, 2.0, length.out = n)
x2 <- sin(seq(0.1, 5.0, length.out = n))
x3 <- cos(seq(0.2, 4.0, length.out = n))
X <- cbind(1.0, x1, x2, x3)
y <- 1.0 + 2.0 * x1 - 1.5 * x2 + 0.8 * x3 + rt(n, df = 3.0) * 0.35
res <- adaptive_huber_fit(X, y)
"#;
    let trace = trace_r_sources(
        &src,
        "p11_adaptive_huber.R",
        example_r,
        "p11_example.R",
        &tracer_config_with_targets(vec!["adaptive_huber_fit".to_owned()])?,
    )?;

    let cfg = CodegenConfig {
        module_name: "p11_adaptive_huber".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        emit_infer_adapter: true,
        rtol: 1e-5,
        atol: 1e-6,
        ..CodegenConfig::default()
    };
    let (_, artifact) = compile_r_to_ir_and_rust(&src, "p11_adaptive_huber.R", &trace, &cfg)
        .map_err(|d| compile_diags_err("p11_adaptive_huber", d))?;

    assert_generated_hygiene("p11_adaptive_huber", &artifact)?;
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ForwardDual));
    assert!(artifact.rust_source.contains("so_autodiff::Dual"));
    assert!(artifact.rust_source.contains("so_optim::brent_root_try"));
    assert!(
        artifact
            .rust_source
            .contains("pub fn adaptive_huber_fit_estimate_coef(")
    );

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("p11_adaptive_huber", &combined)
}

#[test]
fn frontier_wave1_p07_adjusted_el_e2e() -> TestResult {
    let src = read_paper_source("p07_adjusted_el.R")?;
    let example_r = r#"
set.seed(707)
G <- matrix(rnorm(80L * 4L, mean = 0.08, sd = 0.9), 80L, 4L)
res <- adjusted_el_fit(G, 1.5)
"#;
    let trace = trace_r_sources(
        &src,
        "p07_adjusted_el.R",
        example_r,
        "p07_example.R",
        &tracer_config_with_targets(vec!["adjusted_el_fit".to_owned()])?,
    )?;

    let cfg = CodegenConfig {
        module_name: "p07_adjusted_el".to_owned(),
        ad_mode: AutodiffMode::HyperDual,
        require_ad: true,
        rtol: 1e-5,
        atol: 1e-6,
        ..CodegenConfig::default()
    };
    let (_, artifact) = compile_r_to_ir_and_rust(&src, "p07_adjusted_el.R", &trace, &cfg)
        .map_err(|d| compile_diags_err("p07_adjusted_el", d))?;

    assert_generated_hygiene("p07_adjusted_el", &artifact)?;
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::HyperDual));
    assert!(artifact.rust_source.contains("so_autodiff::HyperDual"));
    assert!(
        artifact
            .rust_source
            .contains("so_optim::TwiceDiffObjective")
    );
    assert!(
        artifact
            .rust_source
            .contains("so_optim::minimize_trust_region_ncg(")
    );

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("p07_adjusted_el", &combined)
}

#[test]
fn frontier_wave1_p09_lag_augmented_lp_e2e() -> TestResult {
    let src = read_paper_source("p09_lag_augmented_lp.R")?;
    let example_r = r#"
set.seed(909)
T_len <- 140L
x <- rnorm(T_len)
W <- matrix(rnorm(T_len * 2L), T_len, 2L)
y <- numeric(T_len)
for (t in 3L:T_len) {
  y[t] <- 0.7 * y[t - 1L] + 1.2 * x[t] + 0.5 * x[t - 1L] + 0.25 * W[t - 1L, 1L] + rnorm(1, 0, 0.4)
}
fit <- lag_augmented_lp(y, x, W, 3L, 6L, 0.05)
s <- summary.lp_fit(fit)
ci <- confint.lp_fit(fit)
"#;
    let trace = trace_r_sources(
        &src,
        "p09_lag_augmented_lp.R",
        example_r,
        "p09_example.R",
        &tracer_config_with_targets(vec!["lag_augmented_lp".to_owned()])?,
    )?;

    let cfg = CodegenConfig {
        module_name: "p09_lag_augmented_lp".to_owned(),
        rtol: 1e-10,
        atol: 1e-12,
        ..CodegenConfig::default()
    };
    let (_, artifact) = compile_r_to_ir_and_rust(&src, "p09_lag_augmented_lp.R", &trace, &cfg)
        .map_err(|d| compile_diags_err("p09_lag_augmented_lp", d))?;

    assert_generated_hygiene("p09_lag_augmented_lp", &artifact)?;
    assert!(artifact.rust_source.contains("ColPivQrSolver"));
    assert!(artifact.rust_source.contains("impl LagAugmentedLpResult"));
    assert!(artifact.rust_source.contains("pub fn summary(&self)"));
    assert!(artifact.rust_source.contains("pub fn confint(&self)"));

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("p09_lag_augmented_lp", &combined)
}

// ============================================================================
// Wave 2: Package-Level S3, Parallel Loops & Conformal (Papers 1, 4, 5, 8)
// ============================================================================

#[test]
fn frontier_wave2_p01_synthdid_e2e() -> TestResult {
    let src = read_paper_source("p01_synthdid.R")?;
    let example_r = r#"
set.seed(101)
N0 <- 14L; N1 <- 5L; T0 <- 10L; T1 <- 4L
Y <- matrix(rnorm((N0 + N1) * (T0 + T1), 0.0, 0.4), N0 + N1, T0 + T1)
for (i in seq_len(N0 + N1)) Y[i, ] <- Y[i, ] + 0.3 * (i / 10.0)
for (t in seq_len(T0 + T1)) Y[, t] <- Y[, t] + 0.15 * t
Y[(N0 + 1L):(N0 + N1), (T0 + 1L):(T0 + T1)] <- Y[(N0 + 1L):(N0 + N1), (T0 + 1L):(T0 + T1)] + 2.0
fit <- synthdid_fit(Y, N0, T0)
v <- vcov.synthdid_fit(fit)
s <- summary.synthdid_fit(fit)
"#;
    let trace = trace_r_sources(
        &src,
        "p01_synthdid.R",
        example_r,
        "p01_example.R",
        &tracer_config_with_targets(vec!["synthdid_fit".to_owned()])?,
    )?;

    let cfg = CodegenConfig {
        module_name: "p01_synthdid".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        rtol: 5e-4,
        atol: 2e-4,
        ..CodegenConfig::default()
    };
    let (_, artifact) = compile_r_to_ir_and_rust(&src, "p01_synthdid.R", &trace, &cfg)
        .map_err(|d| compile_diags_err("p01_synthdid", d))?;

    assert_generated_hygiene("p01_synthdid", &artifact)?;
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ReverseGraph));
    assert!(artifact.rust_source.contains("logsumexp"));
    assert!(artifact.rust_source.contains("impl SynthdidFitResult"));
    assert!(artifact.rust_source.contains("pub fn vcov(&self)"));
    assert!(artifact.rust_source.contains("pub fn summary(&self)"));

    // Verify `--parallel` Rayon lowering on the jackknife `vapply`!
    let cfg_par = CodegenConfig {
        parallel: true,
        ..cfg
    };
    let (_, art_par) = compile_r_to_ir_and_rust(&src, "p01_synthdid.R", &trace, &cfg_par)
        .map_err(|d| compile_diags_err("p01_synthdid_par", d))?;
    assert!(art_par.rust_source.contains("rayon::prelude::*"));

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("p01_synthdid", &combined)
}

#[test]
fn frontier_wave2_p04_cfcausal_e2e() -> TestResult {
    let src = read_paper_source("p04_cfcausal.R")?;
    let example_r = r#"
set.seed(404)
X_tr <- cbind(1.0, matrix(rnorm(90L * 3L), 90L, 3L))
T_tr <- as.numeric(runif(90L) < plogis(0.4 * X_tr[, 2L]))
Y_tr <- 1.0 + 1.5 * X_tr[, 2L] - 0.7 * X_tr[, 3L] + rnorm(90L, 0.0, 0.5)
X_cal <- cbind(1.0, matrix(rnorm(60L * 3L), 60L, 3L))
T_cal <- as.numeric(runif(60L) < plogis(0.4 * X_cal[, 2L]))
Y_cal <- 1.0 + 1.5 * X_cal[, 2L] - 0.7 * X_cal[, 3L] + rnorm(60L, 0.0, 0.5)
X_test <- cbind(1.0, matrix(rnorm(12L * 3L), 12L, 3L))
fit <- cfcausal_ite(X_tr, Y_tr, T_tr, X_cal, Y_cal, T_cal, X_test, 0.1)
preds <- predict.cfcausal_fit(fit, X_test)
"#;
    let trace = trace_r_sources(
        &src,
        "p04_cfcausal.R",
        example_r,
        "p04_example.R",
        &tracer_config_with_targets(vec!["cfcausal_ite".to_owned()])?,
    )?;

    let mut ov = TypeOverrides::default();
    ov.insert_spec("X_new=mat_f64")?;
    let cfg = CodegenConfig {
        module_name: "p04_cfcausal".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        overrides: ov,
        rtol: 1e-4,
        atol: 1e-4,
        ..CodegenConfig::default()
    };
    let (_, artifact) = compile_r_to_ir_and_rust(&src, "p04_cfcausal.R", &trace, &cfg)
        .map_err(|d| compile_diags_err("p04_cfcausal", d))?;

    assert_generated_hygiene("p04_cfcausal", &artifact)?;
    assert!(artifact.rust_source.contains("so_autodiff::GraphBuilder"));
    assert!(artifact.rust_source.contains("so_autodiff::Dual"));
    assert!(artifact.rust_source.contains("softplus"));
    assert!(artifact.rust_source.contains("so_special::expit("));
    assert!(artifact.rust_source.contains("impl CfcausalIteResult"));
    assert!(artifact.rust_source.contains("pub fn predict(&self"));

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("p04_cfcausal", &combined)
}

#[test]
fn frontier_wave2_p05_cfsurvival_e2e() -> TestResult {
    let src = read_paper_source("p05_cfsurvival.R")?;
    let example_r = r#"
set.seed(505)
X_tr <- cbind(1.0, matrix(rnorm(90L * 2L), 90L, 2L))
T_lat <- exp(1.0 + 0.5 * X_tr[, 2L] - 0.3 * X_tr[, 3L] + rnorm(90L, 0.0, 0.4))
C_lat <- exp(1.3 + 0.2 * X_tr[, 2L] + rnorm(90L, 0.0, 0.5))
time_tr <- pmin(T_lat, C_lat)
event_tr <- as.numeric(T_lat <= C_lat)
X_cal <- cbind(1.0, matrix(rnorm(60L * 2L), 60L, 2L))
T_lc <- exp(1.0 + 0.5 * X_cal[, 2L] - 0.3 * X_cal[, 3L] + rnorm(60L, 0.0, 0.4))
C_lc <- exp(1.3 + 0.2 * X_cal[, 2L] + rnorm(60L, 0.0, 0.5))
time_cal <- pmin(T_lc, C_lc)
event_cal <- as.numeric(T_lc <= C_lc)
X_test <- cbind(1.0, matrix(rnorm(10L * 2L), 10L, 2L))
res <- cfsurvival_lpb(X_tr, time_tr, event_tr, X_cal, time_cal, event_cal, X_test, 2.0, 0.1)
"#;
    let trace = trace_r_sources(
        &src,
        "p05_cfsurvival.R",
        example_r,
        "p05_example.R",
        &tracer_config_with_targets(vec!["cfsurvival_lpb".to_owned()])?,
    )?;

    let cfg = CodegenConfig {
        module_name: "p05_cfsurvival".to_owned(),
        ad_mode: AutodiffMode::HyperDual,
        require_ad: true,
        rtol: 1e-4,
        atol: 1e-4,
        ..CodegenConfig::default()
    };
    let (_, artifact) = compile_r_to_ir_and_rust(&src, "p05_cfsurvival.R", &trace, &cfg)
        .map_err(|d| compile_diags_err("p05_cfsurvival", d))?;

    assert_generated_hygiene("p05_cfsurvival", &artifact)?;
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::HyperDual));
    assert!(artifact.rust_source.contains("so_autodiff::HyperDual"));
    assert!(artifact.rust_source.contains("log_norm_sf"));

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("p05_cfsurvival", &combined)
}

#[test]
fn frontier_wave2_p08_derandom_knockoffs_e2e() -> TestResult {
    let src = read_paper_source("p08_derandom_knockoffs.R")?;
    let example_r = r#"
set.seed(808)
n <- 60L; p <- 8L; M <- 6L
X <- matrix(rnorm(n * p), n, p)
y <- 2.5 * X[, 1L] - 2.0 * X[, 2L] + 1.8 * X[, 3L] + rnorm(n, 0.0, 0.4)
Z_stack <- matrix(rnorm(M * n * p), M * n, p)
res <- derandom_knockoffs_core(X, y, Z_stack, M, 0.2, 0.5)
"#;
    let trace = trace_r_sources(
        &src,
        "p08_derandom_knockoffs.R",
        example_r,
        "p08_example.R",
        &tracer_config_with_targets(vec!["derandom_knockoffs_core".to_owned()])?,
    )?;

    let mut ov = TypeOverrides::default();
    ov.insert_spec("derandom_knockoffs_mc_power.X=mat_f64")?;
    ov.insert_spec("derandom_knockoffs_mc_power.y=vec_f64")?;
    ov.insert_spec("derandom_knockoffs_mc_power.M=i64")?;
    ov.insert_spec("derandom_knockoffs_mc_power.lambda_reg=f64")?;

    let cfg = CodegenConfig {
        module_name: "p08_derandom_knockoffs".to_owned(),
        overrides: ov.clone(),
        rtol: 1e-10,
        atol: 1e-12,
        ..CodegenConfig::default()
    };
    let (_, artifact) = compile_r_to_ir_and_rust(&src, "p08_derandom_knockoffs.R", &trace, &cfg)
        .map_err(|d| compile_diags_err("p08_derandom_knockoffs", d))?;

    assert_generated_hygiene("p08_derandom_knockoffs", &artifact)?;
    assert!(artifact.rust_source.contains("SymEigSolver"));
    assert!(artifact.rust_source.contains("CholeskySolver"));
    assert!(artifact.rust_source.contains("rng: &mut so_core::SoRng"));

    // Verify `--parallel` Rayon lowering + deterministic `rng.split_streams(` on MC entrypoint!
    let cfg_par = CodegenConfig {
        module_name: "p08_derandom_knockoffs_par".to_owned(),
        overrides: ov,
        parallel: true,
        ..CodegenConfig::default()
    };
    let (_, art_par) = compile_r_to_ir_and_rust(&src, "p08_derandom_knockoffs.R", &trace, &cfg_par)
        .map_err(|d| compile_diags_err("p08_derandom_knockoffs_par", d))?;
    assert!(art_par.rust_source.contains("rayon::prelude::*"));
    assert!(art_par.rust_source.contains("into_par_iter()"));
    assert!(art_par.rust_source.contains("rng.split_streams("));

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("p08_derandom_knockoffs", &combined)
}

// ============================================================================
// Wave 3: High-Complexity Econometrics & VI (Papers 2, 3, 6, 12)
// ============================================================================

#[test]
fn frontier_wave3_p02_honest_did_e2e() -> TestResult {
    let src = read_paper_source("p02_honest_did.R")?;
    let example_r = r#"
set.seed(202)
beta_hat <- c(0.04, -0.03, 0.02, -0.01, 1.25)
A <- matrix(rnorm(25L), 5L, 5L)
sigma_hat <- crossprod(A) / 50.0 + 0.04 * diag(5L)
M_grid <- c(0.0, 0.05, 0.1, 0.2)
fit <- honest_did_flci(beta_hat, sigma_hat, 4L, M_grid, 0.05)
s <- summary.honest_did(fit)
"#;
    let trace = trace_r_sources(
        &src,
        "p02_honest_did.R",
        example_r,
        "p02_example.R",
        &tracer_config_with_targets(vec!["honest_did_flci".to_owned()])?,
    )?;

    let cfg = CodegenConfig {
        module_name: "p02_honest_did".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        rtol: 1e-4,
        atol: 1e-5,
        ..CodegenConfig::default()
    };
    let (_, artifact) = compile_r_to_ir_and_rust(&src, "p02_honest_did.R", &trace, &cfg)
        .map_err(|d| compile_diags_err("p02_honest_did", d))?;

    assert_generated_hygiene("p02_honest_did", &artifact)?;
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ForwardDual));
    assert!(artifact.rust_source.contains("so_autodiff::Dual"));
    assert!(artifact.rust_source.contains("so_optim::brent_root_try"));
    assert!(artifact.rust_source.contains("impl HonestDidFlciResult"));
    assert!(artifact.rust_source.contains("pub fn summary(&self)"));

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("p02_honest_did", &combined)
}

#[test]
fn frontier_wave3_p03_auto_dml_e2e() -> TestResult {
    let src = read_paper_source("p03_auto_dml.R")?;
    let example_r = r#"
set.seed(303)
n <- 100L; p <- 4L
X <- matrix(rnorm(n * p), n, p)
D <- as.numeric(runif(n) < plogis(0.5 * X[, 1L] - 0.3 * X[, 2L]))
Y <- 1.5 * D + 0.8 * X[, 1L] - 0.6 * X[, 2L] + 0.4 * D * X[, 1L] + rnorm(n, 0.0, 0.45)
res <- auto_dml_ate(X, D, Y, 4L, 0.05, 0.05)
"#;
    let trace = trace_r_sources(
        &src,
        "p03_auto_dml.R",
        example_r,
        "p03_example.R",
        &tracer_config_with_targets(vec!["auto_dml_ate".to_owned()])?,
    )?;

    let cfg = CodegenConfig {
        module_name: "p03_auto_dml".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        emit_infer_adapter: true,
        rtol: 1e-6,
        atol: 1e-7,
        ..CodegenConfig::default()
    };
    let (_, artifact) = compile_r_to_ir_and_rust(&src, "p03_auto_dml.R", &trace, &cfg)
        .map_err(|d| compile_diags_err("p03_auto_dml", d))?;

    assert_generated_hygiene("p03_auto_dml", &artifact)?;
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ReverseGraph));
    assert!(artifact.rust_source.contains("so_autodiff::GraphBuilder"));
    assert!(
        artifact
            .rust_source
            .contains("pub fn auto_dml_ate_estimate_coef(")
    );

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("p03_auto_dml", &combined)
}

#[test]
fn frontier_wave3_p06_scpc_spatial_e2e() -> TestResult {
    let src = read_paper_source("p06_scpc_spatial.R")?;
    let example_r = r#"
set.seed(606)
n <- 35L
coords <- cbind(runif(n, 0.0, 10.0), runif(n, 0.0, 10.0))
x <- rnorm(n)
u <- rnorm(n)
res <- scpc_spatial_inference(coords, x, u, 6L, 0.5, 2.0, 0.05)
"#;
    let trace = trace_r_sources(
        &src,
        "p06_scpc_spatial.R",
        example_r,
        "p06_example.R",
        &tracer_config_with_targets(vec!["scpc_spatial_inference".to_owned()])?,
    )?;

    let cfg = CodegenConfig {
        module_name: "p06_scpc_spatial".to_owned(),
        rtol: 1e-6,
        atol: 1e-7,
        ..CodegenConfig::default()
    };
    let (_, artifact) = compile_r_to_ir_and_rust(&src, "p06_scpc_spatial.R", &trace, &cfg)
        .map_err(|d| compile_diags_err("p06_scpc_spatial", d))?;

    assert_generated_hygiene("p06_scpc_spatial", &artifact)?;
    assert!(artifact.rust_source.contains("SymEigSolver"));
    assert!(artifact.rust_source.contains("so_optim::brent_min_try"));
    assert!(artifact.rust_source.contains("so_special::quad_adaptive"));
    assert!(artifact.rust_source.contains("so_optim::brent_root_try"));

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("p06_scpc_spatial", &combined)
}

#[test]
fn frontier_wave3_p12_gaussian_vi_e2e() -> TestResult {
    let src = read_paper_source("p12_gaussian_vi.R")?;
    let example_r = r#"
set.seed(1212)
X <- cbind(1.0, matrix(rnorm(70L * 2L), 70L, 2L))
y <- as.numeric(runif(70L) < plogis(-0.2 + 1.1 * X[, 2L] - 0.8 * X[, 3L]))
Z_qmc <- matrix(rnorm(20L * 3L), 20L, 3L)
res <- gaussian_vi_logistic(X, y, Z_qmc, 2.5)
"#;
    let trace = trace_r_sources(
        &src,
        "p12_gaussian_vi.R",
        example_r,
        "p12_example.R",
        &tracer_config_with_targets(vec!["gaussian_vi_logistic".to_owned()])?,
    )?;

    let cfg = CodegenConfig {
        module_name: "p12_gaussian_vi".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        rtol: 1e-4,
        atol: 1e-4,
        ..CodegenConfig::default()
    };
    let (_, artifact) = compile_r_to_ir_and_rust(&src, "p12_gaussian_vi.R", &trace, &cfg)
        .map_err(|d| compile_diags_err("p12_gaussian_vi", d))?;

    assert_generated_hygiene("p12_gaussian_vi", &artifact)?;
    assert!(artifact.rust_source.contains("so_autodiff::GraphBuilder"));
    assert!(artifact.rust_source.contains("softplus"));
    assert!(artifact.rust_source.contains("eval_hessian"));

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("p12_gaussian_vi", &combined)
}

// ============================================================================
// End-to-End Turnkey `scaffold-rpkg` (--emit-savvy + --emit-pyo3) + S3 Package
// ============================================================================

#[test]
fn frontier_scaffold_rpkg_savvy_and_pyo3_synthdid() -> TestResult {
    let src = read_paper_source("p01_synthdid.R")?;
    let mut ov = TypeOverrides::default();
    ov.insert_spec("Y=mat_f64")?;
    ov.insert_spec("N0=i64")?;
    ov.insert_spec("T0=i64")?;

    let cfg = CodegenConfig {
        module_name: "synthdid_pkg".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        overrides: ov,
        parallel: true,
        ..CodegenConfig::default()
    };
    let (ir_mod, artifact) = compile_r_package_sources(
        &[("p01_synthdid.R", &src)],
        &TraceArtifact::empty("synthdid_pkg", "offline"),
        &cfg,
    )
    .map_err(|d| compile_diags_err("synthdid_pkg", d))?;

    assert_generated_hygiene("synthdid_pkg", &artifact)?;

    let scaf_cfg = ScaffoldConfig {
        package_name: "synthdid_pkg".to_owned(),
        version: "0.9.0".to_owned(),
        title: "Synthetic Difference-in-Differences (so-r2 Compiled)".to_owned(),
        description: "Turnkey StatOxide Rust acceleration for synthdid.".to_owned(),
        emit_savvy: true,
        emit_pyo3: true,
        statoxide_version: "0.9.0".to_owned(),
        enable_parallel: true,
    };
    let bundle = generate_rpkg_scaffold(&ir_mod, &artifact, &scaf_cfg);

    let desc = bundle
        .get("DESCRIPTION")
        .ok_or("missing DESCRIPTION in scaffold")?;
    assert!(desc.contains("Package: synthdid_pkg"));

    let ns = bundle
        .get("NAMESPACE")
        .ok_or("missing NAMESPACE in scaffold")?;
    assert!(ns.contains("useDynLib(synthdid_pkg, .registration = TRUE)"));
    assert!(ns.contains("export(synthdid_fit)"));
    assert!(ns.contains("S3method(vcov, synthdid_fit)"));
    assert!(ns.contains("S3method(summary, synthdid_fit)"));

    let savvy_lib = bundle
        .get("src/rust/src/lib.rs")
        .ok_or("missing src/rust/src/lib.rs in scaffold")?;
    assert!(savvy_lib.contains("#![forbid(unsafe_code)]"));
    assert!(savvy_lib.contains("#[savvy]"));
    assert!(!savvy_lib.contains(".unwrap("));
    assert!(!savvy_lib.contains(".expect("));
    assert!(!savvy_lib.contains("panic!("));

    let py_lib = bundle
        .get("python/src/lib.rs")
        .ok_or("missing python/src/lib.rs in scaffold")?;
    assert!(py_lib.contains("#![forbid(unsafe_code)]"));
    assert!(py_lib.contains("#[pyfunction]"));
    assert!(py_lib.contains("#[pymodule]"));
    assert!(!py_lib.contains(".unwrap("));
    assert!(!py_lib.contains(".expect("));
    assert!(!py_lib.contains("panic!("));

    // Verify disk materialization into an isolated temp dir and clean removal.
    let seq = E2E_COUNTER.fetch_add(1, Ordering::Relaxed);
    let out_dir = std::env::temp_dir().join(format!(
        "so_r2_scaffold_synthdid_{}_{seq}",
        std::process::id()
    ));
    bundle.write_to_dir(&out_dir)?;
    assert!(out_dir.join("DESCRIPTION").is_file());
    assert!(out_dir.join("NAMESPACE").is_file());
    assert!(out_dir.join("src/Makevars").is_file());
    assert!(out_dir.join("src/rust/Cargo.toml").is_file());
    assert!(out_dir.join("src/rust/src/estimator.rs").is_file());
    assert!(out_dir.join("python/pyproject.toml").is_file());
    assert!(out_dir.join("python/src/lib.rs").is_file());
    let _ = fs::remove_dir_all(&out_dir);

    Ok(())
}
