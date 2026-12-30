//! Live end-to-end R dogfood integration tests for `so-r2`.
//!
//! Each dogfood test:
//! 1. Executes an unmodified pure-R statistical estimator + runnable example
//!    via live `Rscript --vanilla` (`so_r2::trace_r_sources`).
//! 2. Compiles the R estimator through Stages 2–5 (`so_r2::compile_r_to_rust`),
//!    including automatic `so-autodiff` gradient lowering for `optim(..., gr = NULL)`.
//! 3. Compiles the dynamically generated Rust module AND its auto-generated
//!    golden oracle parity tests using `rustc --edition 2024 --test -D warnings`
//!    linked against the workspace's compiled StatOxide kernel crates.
//! 4. Executes the compiled Rust test binary and verifies exact numerical parity
//!    against live R golden outputs!

#![allow(
    unused_crate_dependencies,
    clippy::expect_used,
    clippy::panic,
    reason = "integration test harness exercises generated artifacts against workspace kernel crates"
)]

mod common;

use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use so_r2::{AutodiffMode, CodegenConfig, TracerConfig, compile_r_to_rust, trace_r_sources};

static HARNESS_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Compile `combined_rs` via `rustc --edition 2024 --test -D warnings` and execute it,
/// asserting zero compiler warnings and all tests passing!
fn compile_and_run_generated_rust(test_id: &str, combined_rs: &str) {
    let (search_dirs, rlibs) = common::discover_kernel_rlibs();
    let seq = HARNESS_COUNTER.fetch_add(1, Ordering::Relaxed);
    let work_dir =
        std::env::temp_dir().join(format!("so_r2_e2e_{test_id}_{}_{seq}", std::process::id()));
    fs::create_dir_all(&work_dir).expect("create e2e temp dir");

    let src_path = work_dir.join(format!("{test_id}.rs"));
    let bin_path = work_dir.join(format!("{test_id}_test_bin"));
    fs::write(&src_path, combined_rs).expect("write generated rust");

    let mut rustc_args: Vec<String> = vec![
        "--edition".to_owned(),
        "2024".to_owned(),
        "--test".to_owned(),
        "-D".to_owned(),
        "warnings".to_owned(),
    ];

    for dir in &search_dirs {
        rustc_args.push("-L".to_owned());
        rustc_args.push(format!("dependency={}", dir.display()));
    }

    for (krate, path) in &rlibs {
        rustc_args.push("--extern".to_owned());
        rustc_args.push(format!("{krate}={}", path.display()));
    }

    rustc_args.push(src_path.display().to_string());
    rustc_args.push("-o".to_owned());
    rustc_args.push(bin_path.display().to_string());

    let rsp_path = work_dir.join("rustc_args.rsp");
    fs::write(&rsp_path, rustc_args.join("\n")).expect("write rustc_args.rsp");

    let compile_out = Command::new("rustc")
        .arg(format!("@{}", rsp_path.display()))
        .output()
        .expect("spawn rustc");
    if !compile_out.status.success() {
        let stderr = String::from_utf8_lossy(&compile_out.stderr);
        let _ = fs::remove_dir_all(&work_dir);
        panic!(
            "generated Rust for `{test_id}` failed `rustc --test -D warnings`!\n--- STDERR ---\n{stderr}\n--- GENERATED CODE ---\n{combined_rs}"
        );
    }

    let run_out = Command::new(&bin_path)
        .arg("--nocapture")
        .output()
        .expect("execute generated test binary");
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    let stderr = String::from_utf8_lossy(&run_out.stderr);
    let _ = fs::remove_dir_all(&work_dir);

    assert!(
        run_out.status.success(),
        "generated oracle parity tests failed for `{test_id}`!\n--- STDOUT ---\n{stdout}\n--- STDERR ---\n{stderr}\n--- GENERATED CODE ---\n{combined_rs}"
    );
}

#[test]
fn dogfood_live_r_ridge_regression_exact_parity_under_1e10() {
    let estimator_r = r#"
# Ridge regression estimator with classical standard errors, Student-t p-values, and R-squared.
ridge_fit <- function(X, y, lambda) {
  n <- nrow(X)
  p <- ncol(X)
  xtx <- crossprod(X)
  xty <- crossprod(X, y)
  A <- xtx + lambda * diag(p)
  beta <- solve(A, xty)
  fitted <- as.vector(X %*% beta)
  resid <- y - fitted
  rss <- sum(resid^2)
  tss <- sum((y - mean(y))^2)
  df <- n - p
  s2 <- rss / df
  A_inv <- solve(A)
  cov_mat <- s2 * (A_inv %*% xtx %*% A_inv)
  se <- sqrt(diag(cov_mat))
  t_stat <- beta / se
  pvals <- 2 * pt(-abs(t_stat), df = df)
  r2 <- 1 - rss / tss
  list(
    coef = beta,
    resid_var = s2,
    se = se,
    p_values = pvals,
    r_squared = r2
  )
}
"#;

    let example_r = r#"
set.seed(2026)
n <- 30L
x1 <- seq(-1.5, 1.5, length.out = n)
x2 <- sin(seq(0.1, 3.0, length.out = n))
x3 <- cos(seq(0.2, 2.5, length.out = n))
X <- cbind(1.0, x1, x2, x3)
y <- 2.5 + 1.8 * x1 - 0.9 * x2 + 0.6 * x3 + rnorm(n, 0, 0.15)
res <- ridge_fit(X, y, 0.5)
"#;

    let trace = trace_r_sources(
        estimator_r,
        "ridge_fit.R",
        example_r,
        "ridge_example.R",
        &TracerConfig::default(),
    )
    .expect("live R trace of ridge_fit must succeed");

    assert_eq!(trace.calls.len(), 1);
    assert_eq!(trace.calls[0].function, "ridge_fit");

    // Verify TraceArtifact JSON round-trip.
    let json = trace.to_json_pretty().expect("serialize trace");
    let roundtrip = so_r2::TraceArtifact::from_json_str(&json).expect("deserialize trace");
    assert_eq!(roundtrip.calls.len(), 1);

    let cfg = CodegenConfig {
        module_name: "ridge_fit".to_owned(),
        rtol: 1e-10,
        atol: 1e-12,
        ..CodegenConfig::default()
    };
    let artifact = compile_r_to_rust(estimator_r, "ridge_fit.R", &roundtrip, &cfg)
        .expect("compile ridge_fit.R to Rust");

    assert!(artifact.diagnostics.is_empty());
    assert!(artifact.rust_source.contains("#![forbid(unsafe_code)]"));
    assert!(artifact.rust_source.contains("pub struct RidgeFitResult"));
    assert!(artifact.rust_source.contains("so_linalg::gram_xtx"));
    assert!(artifact.rust_source.contains("so_linalg::LuSolver::factor"));
    assert!(artifact.rust_source.contains("so_dist::StudentT::new"));
    assert!(!artifact.rust_source.contains(".unwrap("));
    assert!(!artifact.rust_source.contains(".expect("));
    assert!(!artifact.rust_source.contains("panic!("));

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("dogfood_ridge_fit", &combined);
}

#[test]
fn dogfood_live_r_logistic_mle_optim_autodiff_graph_builder_parity() {
    let estimator_r = r#"
# Binary logistic regression MLE via unannotated optim(..., gr = NULL).
logistic_mle <- function(X, y) {
  p <- ncol(X)
  init_beta <- rep(0.0, p)
  nll <- function(beta) {
    eta <- as.vector(X %*% beta)
    sum(log(1 + exp(eta)) - y * eta)
  }
  fit <- optim(par = init_beta, fn = nll, method = "BFGS", control = list(reltol = 1e-13))
  list(
    coef = fit$par,
    neg_loglik = fit$value,
    converged = fit$convergence == 0L
  )
}
"#;

    let example_r = r#"
set.seed(42)
n <- 60L
x1 <- seq(-2.0, 2.0, length.out = n)
x2 <- sin(seq(0.0, 6.0, length.out = n))
X <- cbind(1.0, x1, x2)
prob <- plogis(-0.3 + 1.4 * x1 - 0.8 * x2)
y <- as.numeric(runif(n) < prob)
fit <- logistic_mle(X, y)
"#;

    let trace = trace_r_sources(
        estimator_r,
        "logistic_mle.R",
        example_r,
        "logistic_example.R",
        &TracerConfig::default(),
    )
    .expect("live R trace of logistic_mle must succeed");

    assert_eq!(trace.calls.len(), 1);
    assert_eq!(trace.calls[0].function, "logistic_mle");

    let cfg = CodegenConfig {
        module_name: "logistic_mle".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        rtol: 1e-5,
        atol: 1e-6,
        ..CodegenConfig::default()
    };
    let artifact = compile_r_to_rust(estimator_r, "logistic_mle.R", &trace, &cfg)
        .expect("compile logistic_mle.R with automatic so-autodiff GraphBuilder");

    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ReverseGraph));
    assert!(artifact.diagnostics.is_empty());
    assert!(artifact.rust_source.contains("so_autodiff::GraphBuilder"));
    assert!(artifact.rust_source.contains("__gb.softplus"));
    assert!(artifact.rust_source.contains("so_optim::minimize_lbfgs_b"));
    assert!(!artifact.rust_source.contains("FiniteDiffObjective"));
    assert!(!artifact.rust_source.contains(".unwrap("));
    assert!(!artifact.rust_source.contains(".expect("));
    assert!(!artifact.rust_source.contains("panic!("));

    // Add an extra tightened < 1e-7 log-likelihood parity check inside the test binary!
    let expected_nll = match &trace.calls[0].result {
        so_r2::TracedValue::ListStruct { fields } => match fields.get("neg_loglik") {
            Some(so_r2::TracedValue::ScalarF64 { value }) => value.0,
            other => panic!("unexpected neg_loglik traced value: {other:?}"),
        },
        other => panic!("unexpected logistic_mle result: {other:?}"),
    };
    let (x_nrow, x_ncol, x_vals) = match trace.calls[0].args.get("X") {
        Some(so_r2::TracedValue::MatF64 { nrow, ncol, data }) => (
            *nrow,
            *ncol,
            data.iter()
                .map(|v| so_r2::format_f64_lit(v.0))
                .collect::<Vec<_>>()
                .join(", "),
        ),
        other => panic!("unexpected X arg: {other:?}"),
    };
    let y_vals = match trace.calls[0].args.get("y") {
        Some(so_r2::TracedValue::VecF64 { values, .. }) => values
            .iter()
            .map(|v| so_r2::format_f64_lit(v.0))
            .collect::<Vec<_>>()
            .join(", "),
        other => panic!("unexpected y arg: {other:?}"),
    };
    let tight_nll_test = format!(
        r#"
#[cfg(test)]
mod tight_nll_parity {{
    use super::*;

    #[test]
    fn logistic_nll_matches_live_r_within_1e7() -> so_core::SoResult<()> {{
        let x_data = vec![{x_vals}];
        let x = so_linalg::mat_ref_col_major(&x_data, {x_nrow}, {x_ncol})?;
        let y = vec![{y_vals}];
        let got = logistic_mle(x, &y)?;
        assert!(got.converged);
        let diff = (got.neg_loglik - {}).abs();
        assert!(diff < 1e-7, "neg_loglik diff={{diff:.3e}} >= 1e-7");
        Ok(())
    }}
}}
"#,
        so_r2::format_f64_lit(expected_nll)
    );

    let combined = format!(
        "{}\n{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source, tight_nll_test
    );
    compile_and_run_generated_rust("dogfood_logistic_mle", &combined);
}

#[test]
fn dogfood_live_r_huber_mle_piecewise_smooth_forward_dual_parity() {
    let estimator_r = r#"
# Piecewise-smooth Huber M-estimator via optim(..., gr = NULL) -> ForwardDual AD!
huber_fit <- function(X, y, delta) {
  p <- ncol(X)
  init_beta <- rep(0.0, p)
  loss_fn <- function(beta) {
    r <- y - as.vector(X %*% beta)
    ar <- abs(r)
    terms <- ifelse(ar <= delta, 0.5 * r^2, delta * (ar - 0.5 * delta))
    sum(terms)
  }
  fit <- optim(par = init_beta, fn = loss_fn, method = "BFGS")
  list(
    coef = fit$par,
    objective = fit$value,
    converged = fit$convergence == 0L
  )
}
"#;

    let example_r = r#"
set.seed(7)
n <- 35L
x1 <- seq(-2.0, 2.0, length.out = n)
X <- cbind(1.0, x1)
y <- 1.2 + 2.5 * x1 + rnorm(n, 0, 0.2)
y[5] <- y[5] + 8.0
y[20] <- y[20] - 9.0
res <- huber_fit(X, y, 1.345)
"#;

    let trace = trace_r_sources(
        estimator_r,
        "huber_fit.R",
        example_r,
        "huber_example.R",
        &TracerConfig::default(),
    )
    .expect("live R trace of huber_fit must succeed");

    let cfg = CodegenConfig {
        module_name: "huber_fit".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        rtol: 1e-5,
        atol: 1e-6,
        ..CodegenConfig::default()
    };
    let artifact = compile_r_to_rust(estimator_r, "huber_fit.R", &trace, &cfg)
        .expect("compile huber_fit.R with automatic ForwardDual AD");

    // `ifelse` on active residual automatically selects ForwardDual (exact piecewise gradient)!
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ForwardDual));
    assert!(artifact.rust_source.contains("so_autodiff::Dual"));
    assert!(artifact.rust_source.contains("so_optim::minimize_lbfgs_b"));

    let combined = format!(
        "{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source
    );
    compile_and_run_generated_rust("dogfood_huber_fit", &combined);
}

#[test]
fn cli_binary_smoke_trace_translate_absorb_and_verify() {
    let bin = env!("CARGO_BIN_EXE_so-r2");
    let seq = HARNESS_COUNTER.fetch_add(1, Ordering::Relaxed);
    let work_dir =
        std::env::temp_dir().join(format!("so_r2_cli_smoke_{}_{seq}", std::process::id()));
    fs::create_dir_all(&work_dir).expect("create cli temp dir");

    let est_path = work_dir.join("ols_simple.R");
    let ex_path = work_dir.join("example.R");
    let trace_path = work_dir.join("trace.json");
    let out_rs = work_dir.join("ols_simple.rs");
    let test_rs = work_dir.join("ols_simple_test.rs");

    fs::write(
        &est_path,
        "ols_simple <- function(X, y) {\n  beta <- qr.solve(X, y)\n  list(coef = beta, rss = sum((y - as.vector(X %*% beta))^2))\n}\n",
    )
    .expect("write estimator");
    fs::write(
        &ex_path,
        "X <- cbind(1, c(1, 2, 3, 4, 5))\ny <- c(2.1, 3.9, 6.2, 7.8, 10.1)\nols_simple(X, y)\n",
    )
    .expect("write example");

    // 1. trace
    let st = Command::new(bin)
        .args([
            "trace",
            est_path.to_str().expect("utf8"),
            "--example",
            ex_path.to_str().expect("utf8"),
            "-o",
            trace_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run so-r2 trace");
    assert!(
        st.status.success(),
        "so-r2 trace failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    assert!(trace_path.is_file());

    // 2. translate (offline from trace.json)
    let st = Command::new(bin)
        .args([
            "translate",
            est_path.to_str().expect("utf8"),
            "--trace",
            trace_path.to_str().expect("utf8"),
            "-o",
            out_rs.to_str().expect("utf8"),
            "--test-out",
            test_rs.to_str().expect("utf8"),
        ])
        .output()
        .expect("run so-r2 translate");
    assert!(
        st.status.success(),
        "so-r2 translate failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    assert!(out_rs.is_file());
    assert!(test_rs.is_file());

    // 3. absorb --dry-run
    let st = Command::new(bin)
        .args([
            "absorb",
            est_path.to_str().expect("utf8"),
            "--example",
            ex_path.to_str().expect("utf8"),
            "--into",
            work_dir.join("absorbed.rs").to_str().expect("utf8"),
            "--dry-run",
        ])
        .output()
        .expect("run so-r2 absorb --dry-run");
    assert!(
        st.status.success(),
        "so-r2 absorb failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );

    // 4. verify
    let st = Command::new(bin)
        .args([
            "verify",
            est_path.to_str().expect("utf8"),
            "--trace",
            trace_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run so-r2 verify");
    assert!(
        st.status.success(),
        "so-r2 verify failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let verify_stdout = String::from_utf8_lossy(&st.stdout);
    assert!(verify_stdout.contains("so-r2 verify PASS"));

    // 5. translate + verify with `--infer-adapter --infer-obs-param X --infer-obs-param y`
    let infer_out_rs = work_dir.join("ols_simple_infer.rs");
    let infer_test_rs = work_dir.join("ols_simple_infer_test.rs");
    let st = Command::new(bin)
        .args([
            "translate",
            est_path.to_str().expect("utf8"),
            "--trace",
            trace_path.to_str().expect("utf8"),
            "--infer-adapter",
            "--infer-obs-param",
            "X",
            "--infer-obs-param",
            "y",
            "-o",
            infer_out_rs.to_str().expect("utf8"),
            "--test-out",
            infer_test_rs.to_str().expect("utf8"),
        ])
        .output()
        .expect("run so-r2 translate --infer-adapter");
    assert!(
        st.status.success(),
        "so-r2 translate --infer-adapter failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let infer_src = fs::read_to_string(&infer_out_rs).expect("read infer adapter output");
    assert!(infer_src.contains("pub fn ols_simple_bootstrap_with_plan"));
    assert!(!infer_src.contains("ols_simple_estimate"));

    let st = Command::new(bin)
        .args([
            "verify",
            est_path.to_str().expect("utf8"),
            "--trace",
            trace_path.to_str().expect("utf8"),
            "--infer-adapter",
            "--infer-obs-param",
            "X",
            "--infer-obs-param",
            "y",
        ])
        .output()
        .expect("run so-r2 verify --infer-adapter");
    assert!(
        st.status.success(),
        "so-r2 verify --infer-adapter failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );

    let _ = fs::remove_dir_all(&work_dir);
}

#[test]
fn dogfood_live_r_poisson_qmle_infer_adapter_sandwich_and_bootstrap_parity() {
    let estimator_r = r#"
# Canonical Poisson log-link QMLE returning explicit m x p signed contributions.
poisson_qmle <- function(X, y) {
  p <- ncol(X)
  init_beta <- rep(0.0, p)
  nll <- function(beta) {
    eta <- as.vector(X %*% beta)
    sum(exp(eta) - y * eta)
  }
  fit <- optim(par = init_beta, fn = nll, method = "BFGS", control = list(reltol = 1e-13))
  beta <- fit$par
  mu <- exp(as.vector(X %*% beta))
  XtWX <- crossprod(X, sweep(X, 1, mu, "*"))
  bread_inv <- solve(XtWX)
  scores <- sweep(X, 1, y - mu, "*")
  contributions <- scores %*% bread_inv
  list(
    coef = beta,
    neg_loglik = fit$value,
    contributions = contributions
  )
}
"#;

    let example_r = r#"
set.seed(202605)
n <- 48L
x1 <- seq(-1.5, 1.5, length.out = n)
x2 <- sin(seq(0.2, 4.8, length.out = n))
X <- cbind(1.0, x1, x2)
mu_true <- exp(0.4 + 0.65 * x1 - 0.45 * x2)
y <- as.numeric(rpois(n, lambda = mu_true))
res <- poisson_qmle(X, y)
"#;

    let trace = trace_r_sources(
        estimator_r,
        "poisson_qmle.R",
        example_r,
        "poisson_qmle_example.R",
        &TracerConfig::default(),
    )
    .expect("live R trace of poisson_qmle must succeed");

    assert_eq!(trace.calls.len(), 1);
    assert_eq!(trace.calls[0].function, "poisson_qmle");

    let cfg = CodegenConfig {
        module_name: "poisson_qmle".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        rtol: 1e-5,
        atol: 1e-6,
        emit_infer_adapter: true,
        ..CodegenConfig::default()
    };
    let artifact = compile_r_to_rust(estimator_r, "poisson_qmle.R", &trace, &cfg)
        .expect("compile poisson_qmle.R with ReverseGraph AD and --infer-adapter");

    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ReverseGraph));
    assert!(artifact.diagnostics.is_empty());
    assert!(artifact.rust_source.contains("#![forbid(unsafe_code)]"));
    assert!(artifact.rust_source.contains("so_autodiff::GraphBuilder"));
    assert!(
        artifact
            .rust_source
            .contains("pub fn poisson_qmle_estimate_coef(")
    );
    assert!(
        artifact
            .rust_source
            .contains("pub fn poisson_qmle_bootstrap_with_plan(")
    );
    assert!(
        artifact
            .oracle_test_source
            .contains("fn oracle_so_infer_adapter_smoke()")
    );
    assert!(!artifact.rust_source.contains(".unwrap("));
    assert!(!artifact.rust_source.contains(".expect("));
    assert!(!artifact.rust_source.contains("panic!("));

    // Query authoritative live R `stats::glm` + `sandwich::{vcovHC, NeweyWest}` on the exact same dataset.
    let r_oracle_script = r#"
set.seed(202605)
n <- 48L
x1 <- seq(-1.5, 1.5, length.out = n)
x2 <- sin(seq(0.2, 4.8, length.out = n))
X <- cbind(1.0, x1, x2)
mu_true <- exp(0.4 + 0.65 * x1 - 0.45 * x2)
y <- as.numeric(rpois(n, lambda = mu_true))
g <- stats::glm(y ~ x1 + x2, family = stats::poisson(), control = stats::glm.control(epsilon = 1e-12))
if (requireNamespace("sandwich", quietly = TRUE)) {
  se_hc0 <- sqrt(diag(sandwich::vcovHC(g, type = "HC0")))[2]
  se_hac3 <- sqrt(diag(sandwich::NeweyWest(g, lag = 3, prewhite = FALSE, adjust = FALSE)))[2]
} else {
  mu <- stats::fitted(g)
  bread_inv <- solve(crossprod(X, sweep(X, 1, mu, "*")))
  c1 <- (sweep(X, 1, y - mu, "*") %*% bread_inv)[, 2]
  se_hc0 <- sqrt(sum(c1^2))
  v_hac <- sum(c1^2)
  for (l in 1:3) v_hac <- v_hac + 2 * (1 - l / 4) * sum(c1[(l + 1):n] * c1[1:(n - l)])
  se_hac3 <- sqrt(v_hac)
}
cat(sprintf("%.17g %.17g %.17g\n", unname(stats::coef(g)[2]), unname(se_hc0), unname(se_hac3)))
"#;
    let r_out = Command::new("Rscript")
        .args(["--vanilla", "-e", r_oracle_script])
        .output()
        .expect("run live R glm/sandwich oracle");
    assert!(
        r_out.status.success(),
        "live R glm/sandwich oracle failed: {}",
        String::from_utf8_lossy(&r_out.stderr)
    );
    let r_stdout = String::from_utf8_lossy(&r_out.stdout);
    let nums: Vec<f64> = r_stdout
        .split_whitespace()
        .map(|tok| tok.parse::<f64>().expect("parse R oracle f64"))
        .collect();
    assert_eq!(nums.len(), 3, "unexpected R oracle output: {r_stdout}");
    let (r_beta1, r_se_hc0, r_se_hac3) = (nums[0], nums[1], nums[2]);

    let (x_nrow, x_ncol, x_vals) = match trace.calls[0].args.get("X") {
        Some(so_r2::TracedValue::MatF64 { nrow, ncol, data }) => (
            *nrow,
            *ncol,
            data.iter()
                .map(|v| so_r2::format_f64_lit(v.0))
                .collect::<Vec<_>>()
                .join(", "),
        ),
        other => panic!("unexpected X arg: {other:?}"),
    };
    let y_vals = match trace.calls[0].args.get("y") {
        Some(so_r2::TracedValue::VecF64 { values, .. }) => values
            .iter()
            .map(|v| so_r2::format_f64_lit(v.0))
            .collect::<Vec<_>>()
            .join(", "),
        other => panic!("unexpected y arg: {other:?}"),
    };

    let parity_test_mod = format!(
        r#"
#[cfg(test)]
mod sandwich_and_bootstrap_parity {{
    use super::*;

    #[test]
    fn infer_adapter_matches_live_r_glm_sandwich_and_paired_bca() -> so_core::SoResult<()> {{
        let x_data = vec![{x_vals}];
        let x = so_linalg::mat_ref_col_major(&x_data, {x_nrow}, {x_ncol})?;
        let y = vec![{y_vals}];
        let ids: Vec<i64> = (0..{x_nrow} as i64).collect();
        let ts: Vec<i64> = (0..{x_nrow} as i64).map(|t| 100 + 5 * t).collect();
        // Unbalanced interleaved clusters (8 clusters of sizes 4..=9) spanning x1 so every
        // variable-M*(b) OneWayCluster replicate and LOCO jackknife is well-conditioned!
        let clusters: Vec<i64> = (0..{x_nrow})
            .map(|i| match i % 11 {{
                0 | 1 => 0,
                2 | 3 => 1,
                4 => 2,
                5 | 6 => 3,
                7 => 4,
                8 => 5,
                9 => 6,
                _ => 7,
            }})
            .collect();
        let sample = so_infer::Sample::new(&ids, Some(&clusters))?.with_time_axis(&ts)?;
        let rows = sample.rows();

        // Path A: Estimate matches live R stats::glm + sandwich::vcovHC(HC0) + sandwich::NeweyWest(lag=3)!
        let est_b1 = poisson_qmle_estimate_coef(&rows, x, &y, 1)?;
        let inf_hc0 = est_b1.infer(&so_infer::InferenceRequest::new(so_infer::InferenceVcov::Hc0))?;
        let inf_hac3 = est_b1.infer(&so_infer::InferenceRequest::new(
            so_infer::InferenceVcov::Hac(so_infer::HacSpec::newey_west(3)),
        ))?;

        let r_beta1 = {r_beta1_lit};
        let r_se_hc0 = {r_se_hc0_lit};
        let r_se_hac3 = {r_se_hac3_lit};
        assert!((inf_hc0.estimate - r_beta1).abs() < 1e-5);
        assert!((inf_hc0.std_error.expect("hc0 se") - r_se_hc0).abs() < 1e-5);
        assert!((inf_hac3.std_error.expect("hac3 se") - r_se_hac3).abs() < 1e-5);

        let rep_fo = est_b1.evidence(&so_infer::InferenceRequest::new(
            so_infer::InferenceVcov::Hac(so_infer::HacSpec::newey_west(3)),
        ))?;
        let json_fo = serde_json::to_string(&rep_fo).expect("serialize first-order EvidenceReport");
        let rt_fo: so_infer::EvidenceReport =
            serde_json::from_str(&json_fo).expect("roundtrip first-order EvidenceReport");
        assert_eq!(rt_fo.schema_version, so_infer::EVIDENCE_SCHEMA_VERSION);

        // Path B: Paired ResamplingPlan (IID + unbalanced OneWayCluster) BCa & EvidenceReport round-trip!
        for plan in [
            so_infer::ResamplingPlan::iid(&rows, 59, 202605)?,
            so_infer::ResamplingPlan::one_way_cluster(&rows, 59, 202605)?,
        ] {{
            let joint = poisson_qmle_bootstrap_with_plan(&plan, x, &y)?;
            let b0 = joint.component(0)?;
            let b1 = joint.component(1)?;
            let b2 = joint.component(2)?;
            let diff = b1.try_sub(&b2)?;
            let ci_diff = diff
                .ci(so_infer::BootstrapCiMethod::Bca, 0.95)?
                .expect("paired diff BCa");
            assert!(ci_diff.lower < diff.estimate() && diff.estimate() < ci_diff.upper);

            let denom_pos = b0.shift(2.0)?;
            let ratio = b1.try_div(&denom_pos)?;
            let ci_ratio = ratio
                .ci(so_infer::BootstrapCiMethod::Bca, 0.95)?
                .expect("paired ratio BCa");
            assert!(ci_ratio.lower < ratio.estimate() && ratio.estimate() < ci_ratio.upper);

            let rep_bs = ratio.evidence("b1 / (b0 + 2)", so_infer::BootstrapCiMethod::Bca, 0.95)?;
            let json_bs = serde_json::to_string(&rep_bs).expect("serialize bootstrap EvidenceReport");
            let rt_bs: so_infer::EvidenceReport =
                serde_json::from_str(&json_bs).expect("roundtrip bootstrap EvidenceReport");
            assert_eq!(rt_bs.schema_version, so_infer::EVIDENCE_SCHEMA_VERSION);
        }}

        Ok(())
    }}
}}
"#,
        r_beta1_lit = so_r2::format_f64_lit(r_beta1),
        r_se_hc0_lit = so_r2::format_f64_lit(r_se_hc0),
        r_se_hac3_lit = so_r2::format_f64_lit(r_se_hac3),
    );

    let combined = format!(
        "{}\n{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source, parity_test_mod
    );
    compile_and_run_generated_rust("dogfood_poisson_qmle_infer_adapter", &combined);
}

#[test]
fn infer_adapter_round1_compiled_rustc_override_vec_i64_and_joint_nan() {
    // 1. Live-compiled `--override grp=vec_i64 --infer-adapter` with R-traced VecF64 `grp`
    //    and `Formula` parameter: must compile under `rustc --edition 2024 --test -D warnings`
    //    and resample `grp` jointly with `y` (never pairing resampled `y` with un-resampled `grp`).
    let src_grp = r#"
grp_mean <- function(y, grp, spec) {
  s <- 0.0
  n <- length(y)
  for (i in seq_len(n)) {
    if (grp[i] == 1L) {
      s <- s + y[i]
    }
  }
  list(estimate = s / n, spec = spec)
}
"#;
    let ex_grp = r#"
y <- c(10.0, 12.0, 1.0, 2.0, 11.0, 13.0)
grp <- c(1, 1, 2, 2, 1, 1)
grp_mean(y, grp, y ~ grp)
"#;
    let tr_grp = trace_r_sources(
        src_grp,
        "grp_mean.R",
        ex_grp,
        "grp_mean_ex.R",
        &TracerConfig::default(),
    )
    .expect("trace grp_mean");
    let mut overrides = so_r2::TypeOverrides::default();
    overrides.insert_spec("grp=vec_i64").expect("override");
    let art_grp = compile_r_to_rust(
        src_grp,
        "grp_mean.R",
        &tr_grp,
        &CodegenConfig {
            module_name: "grp_mean".to_owned(),
            overrides,
            emit_infer_adapter: true,
            ..CodegenConfig::default()
        },
    )
    .expect("compile grp_mean with --override grp=vec_i64 --infer-adapter");
    let combined_grp = format!("{}\n{}\n", art_grp.rust_source, art_grp.oracle_test_source);
    compile_and_run_generated_rust("infer_adapter_override_vec_i64", &combined_grp);

    // 2. Live-compiled `MultiCoef` adapter rejects partially-NaN joint fit `[1.25, NaN]` even
    //    when caller queries `coef_index = 0`!
    let src_nan = r#"
joint_fit <- function(X, y) {
  n <- nrow(X)
  p <- ncol(X)
  b0 <- mean(y)
  b1 <- ifelse(y[1] < 0.0, 0.0 / 0.0, mean(y) * 2.0)
  C <- matrix(0.0, nrow = n, ncol = p)
  for (i in seq_len(n)) {
    C[i, 1] <- (y[i] - b0) / n
    C[i, 2] <- (y[i] - b0) / n
  }
  list(coef = c(b0, b1), contributions = C)
}
"#;
    let ex_nan = r#"
X <- cbind(1.0, c(1.0, 2.0, 3.0, 4.0))
y <- c(1.0, 2.0, 3.0, 4.0)
joint_fit(X, y)
"#;
    let tr_nan = trace_r_sources(
        src_nan,
        "joint_fit.R",
        ex_nan,
        "joint_fit_ex.R",
        &TracerConfig::default(),
    )
    .expect("trace joint_fit");
    let art_nan = compile_r_to_rust(
        src_nan,
        "joint_fit.R",
        &tr_nan,
        &CodegenConfig {
            module_name: "joint_fit".to_owned(),
            emit_infer_adapter: true,
            ..CodegenConfig::default()
        },
    )
    .expect("compile joint_fit with --infer-adapter");
    let nan_test = r#"
#[cfg(test)]
mod joint_nan_guard_tests {
    use super::*;

    #[test]
    fn estimate_coef_rejects_partial_nan_in_other_coef() -> so_core::SoResult<()> {
        let x_data = vec![1.0_f64, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0];
        let x = so_linalg::mat_ref_col_major(&x_data, 4, 2)?;
        // y[0] < 0 triggers `coef = [b0, NaN]`; querying coef_index = 0 MUST fail with NonFiniteInput!
        let y_bad = vec![-1.0_f64, 2.0, 3.0, 4.0];
        let s = so_infer::Sample::new(&[1, 2, 3, 4], None)?;
        let rows = s.rows();
        let err = joint_fit_estimate_coef(&rows, x, &y_bad, 0)
            .expect_err("partial NaN in coef[1] must reject estimate_coef(..., 0)");
        assert!(matches!(err, so_core::SoError::NonFiniteInput { .. }));
        Ok(())
    }
}
"#;
    let combined_nan = format!(
        "{}\n{}\n{}\n",
        art_nan.rust_source, art_nan.oracle_test_source, nan_test
    );
    compile_and_run_generated_rust("infer_adapter_joint_nan_guard", &combined_nan);
}
