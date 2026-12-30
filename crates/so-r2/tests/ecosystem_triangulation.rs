//! 10-Estimator Mature-R Ecosystem 3-Way Triangulation Suite for `so-r2`.
//!
//! Core epistemic rule: **Original live R (`stats`, `MASS`, `survival`, base R)**
//! is the SOLE authoritative ground truth. Neither `so-r2` nor existing `so-*`
//! domain crates are treated as infallible.
//!
//! Every test runs a complete 3-way triangulation on the EXACT same dataset:
//! 1. **Authoritative Ground Truth:** Live mature R (`Rscript --vanilla`) running
//!    `stats::lm`, `stats::glm`, `MASS::rlm`, `survival::coxph`, `survival::survreg`,
//!    `stats::prcomp`, `MASS::lda`, `stats::ar.yw`, `stats::arima`, and live R QML.
//! 2. **`so-r2` Compiled Rust:** Unmodified pure-R reference estimator + example
//!    (ZERO annotations!) traced via live `Rscript --vanilla`, compiled to Rust
//!    (with automatic `so-autodiff` `ReverseGraph` or `ForwardDual` for `optim()`),
//!    checked for strict hygiene (zero `unwrap`/`expect`/`panic!`/`unsafe`), compiled
//!    with `rustc --edition 2024 --test -D warnings`, and executed!
//! 3. **Existing `so-*` Domain Crate:** `so-reg`, `so-survival`, `so-multivar`, and
//!    `so-tsa` evaluated on the exact same input dataset.

#![allow(
    unused_crate_dependencies,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stderr,
    reason = "integration triangulation harness compares live R oracles, compiled so-r2 binaries, and workspace domain crates"
)]

mod common;

use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use so_core::VcovKind;
use so_linalg::{Mat, mat_ref_col_major};
use so_multivar::{LdaModel, Pca};
use so_r2::{
    AutodiffMode, CodegenConfig, GeneratedArtifact, TracerConfig, compile_r_to_rust,
    format_f64_lit, trace_r_sources,
};
use so_reg::{
    GlmConfig, GlmFamily, GlmModel, OlsModel, RlmConfig, RlmModel, RobustNorm, VcovRequest,
    WlsModel,
};
use so_survival::{AftConfig, AftFamily, AftModel, CoxConfig, CoxPhModel, TieMethod};
use so_tsa::{
    ArimaConfig, ArimaModel, ArimaOrder, GarchConfig, GarchModel, InnovationDist, MeanSpec,
    SeasonalOrder, VolSpec, yule_walker,
};

static TRI_COUNTER: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Shared Triangulation Harness (Live R Oracle + rustc Compiler + Numeric Diff)
// ============================================================================

/// Base-R zero-dependency JSON serializer preamble for live R oracle scripts.
const R_JSON_PREAMBLE: &str = r#"
.__fmt_num <- function(v) {
  if (is.na(v) || is.nan(v)) "null"
  else if (is.infinite(v)) "null"
  else sprintf("%.17g", v)
}
.__to_json <- function(x) {
  if (is.null(x)) return("null")
  if (is.matrix(x)) {
    vals <- vapply(as.double(x), .__fmt_num, character(1))
    return(paste0("{\"nrow\":", nrow(x), ",\"ncol\":", ncol(x), ",\"data\":[", paste(vals, collapse = ","), "]}"))
  }
  if (is.list(x)) {
    nms <- names(x)
    parts <- character(length(x))
    for (i in seq_along(x)) {
      parts[[i]] <- paste0("\"", nms[[i]], "\":", .__to_json(x[[i]]))
    }
    return(paste0("{", paste(parts, collapse = ","), "}"))
  }
  if (is.logical(x)) {
    if (length(x) == 1L) return(if (x) "true" else "false")
    return(paste0("[", paste(ifelse(x, "true", "false"), collapse = ","), "]"))
  }
  if (is.numeric(x)) {
    if (length(x) == 1L) return(.__fmt_num(as.double(x)))
    vals <- vapply(as.double(x), .__fmt_num, character(1))
    return(paste0("[", paste(vals, collapse = ","), "]"))
  }
  "null"
}
"#;

/// Run a live `Rscript --vanilla` oracle script whose last expression calls `cat(.__to_json(...))`.
fn run_live_r_oracle(script: &str) -> Value {
    let seq = TRI_COUNTER.fetch_add(1, Ordering::Relaxed);
    let work_dir = std::env::temp_dir().join(format!("so_r2_tri_r_{}_{seq}", std::process::id()));
    fs::create_dir_all(&work_dir).expect("create r oracle temp dir");
    let r_path = work_dir.join("oracle.R");
    fs::write(&r_path, format!("{R_JSON_PREAMBLE}\n{script}\n")).expect("write oracle.R");

    let out = Command::new("Rscript")
        .args(["--vanilla", "--no-restore", "--no-save"])
        .arg(&r_path)
        .current_dir(&work_dir)
        .env("R_PROFILE_USER", "")
        .env("R_ENVIRON_USER", "")
        .output()
        .expect("spawn Rscript for oracle");

    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    let _ = fs::remove_dir_all(&work_dir);

    assert!(
        out.status.success(),
        "live R oracle script failed!\n--- STDERR ---\n{stderr}\n--- STDOUT ---\n{stdout}"
    );
    serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!("failed to parse live R oracle JSON: {e}\n--- STDOUT ---\n{stdout}\n--- STDERR ---\n{stderr}")
    })
}

fn assert_strict_hygiene(test_id: &str, artifact: &GeneratedArtifact) {
    assert!(
        artifact.rust_source.contains("#![forbid(unsafe_code)]"),
        "{test_id}: generated Rust missing `#![forbid(unsafe_code)]`"
    );
    for forbidden in [".unwrap(", ".expect(", "panic!(", "unsafe {"] {
        assert!(
            !artifact.rust_source.contains(forbidden),
            "{test_id}: generated Rust contains forbidden `{forbidden}`!\n{}",
            artifact.rust_source
        );
    }
}

/// Compile generated Rust + its oracle parity tests + a dump test writing computed JSON outputs
/// to `out_json_path`, execute with `rustc --edition 2024 --test -D warnings`, and return the
/// parsed JSON outputs computed by the compiled `so-r2` Rust function!
fn compile_run_and_extract(
    test_id: &str,
    artifact: &GeneratedArtifact,
    dump_test_template: &str,
) -> Value {
    assert_strict_hygiene(test_id, artifact);
    let (search_dirs, rlibs) = common::discover_kernel_rlibs();
    let seq = TRI_COUNTER.fetch_add(1, Ordering::Relaxed);
    let work_dir =
        std::env::temp_dir().join(format!("so_r2_tri_{test_id}_{}_{seq}", std::process::id()));
    fs::create_dir_all(&work_dir).expect("create tri temp dir");

    let out_json_path = work_dir.join("so_r2_out.json");
    let dump_code = dump_test_template.replace(
        "__OUT_JSON_PATH__",
        &format!("{:?}", out_json_path.to_string_lossy().as_ref()),
    );

    let combined = format!(
        "{}\n{}\n{}\n",
        artifact.rust_source, artifact.oracle_test_source, dump_code
    );
    let src_path = work_dir.join(format!("{test_id}.rs"));
    let bin_path = work_dir.join(format!("{test_id}_bin"));
    fs::write(&src_path, &combined).expect("write generated rust");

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
            "generated Rust for `{test_id}` failed `rustc --edition 2024 --test -D warnings`!\n--- STDERR ---\n{stderr}\n--- GENERATED CODE ---\n{combined}"
        );
    }

    let run_out = Command::new(&bin_path)
        .arg("--nocapture")
        .output()
        .expect("execute compiled binary");
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    let stderr = String::from_utf8_lossy(&run_out.stderr);
    let json_raw = fs::read_to_string(&out_json_path);
    let _ = fs::remove_dir_all(&work_dir);

    assert!(
        run_out.status.success(),
        "compiled test binary failed for `{test_id}`!\n--- STDOUT ---\n{stdout}\n--- STDERR ---\n{stderr}\n--- GENERATED CODE ---\n{combined}"
    );
    let raw = json_raw.unwrap_or_else(|e| {
        panic!("`{test_id}` did not write so_r2_out.json ({e})\n--- STDOUT ---\n{stdout}")
    });
    serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse `{test_id}` so_r2_out.json ({e}):\n{raw}"))
}

fn json_f64(v: &Value, key: &str) -> f64 {
    v.get(key)
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("missing f64 `{key}` in {v}"))
}

fn json_vec(v: &Value, key: &str) -> Vec<f64> {
    let field = v
        .get(key)
        .unwrap_or_else(|| panic!("missing vec `{key}` in {v}"));
    if let Some(arr) = field.as_array() {
        arr.iter()
            .map(|x| x.as_f64().expect("f64 element"))
            .collect()
    } else if let Some(s) = field.as_f64() {
        vec![s]
    } else {
        panic!("field `{key}` is not array or f64: {field}")
    }
}

fn json_mat_col_major(v: &Value, key: &str) -> (usize, usize, Vec<f64>) {
    let m = v
        .get(key)
        .unwrap_or_else(|| panic!("missing mat `{key}` in {v}"));
    let nrow = m.get("nrow").and_then(Value::as_u64).expect("nrow") as usize;
    let ncol = m.get("ncol").and_then(Value::as_u64).expect("ncol") as usize;
    let data = json_vec(m, "data");
    assert_eq!(data.len(), nrow * ncol);
    (nrow, ncol, data)
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn fmt_f64_slice_rust(xs: &[f64]) -> String {
    xs.iter()
        .map(|&v| format_f64_lit(v))
        .collect::<Vec<_>>()
        .join(", ")
}

fn fmt_i64_slice_rust(xs: &[i64]) -> String {
    xs.iter()
        .map(|&v| format!("{v}_i64"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn mat_to_col_major_vec(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)]);
        }
    }
    out
}

/// Rust helper snippets injected into generated dump tests for lossless JSON formatting.
const RUST_DUMP_HELPERS: &str = r#"
    #[allow(dead_code, reason = "used by vector-returning triangulation tests")]
    fn fmt_json_vec(xs: &[f64]) -> String {
        let parts: Vec<String> = xs.iter().map(|v| format!("{v:.17e}")).collect();
        format!("[{}]", parts.join(","))
    }
    #[allow(dead_code, reason = "used by matrix-returning triangulation tests")]
    fn fmt_json_mat(m: &so_linalg::Mat<f64>) -> String {
        let mut vals = Vec::with_capacity(m.nrows() * m.ncols());
        for j in 0..m.ncols() {
            for i in 0..m.nrows() {
                vals.push(format!("{:.17e}", m[(i, j)]));
            }
        }
        format!("{{\"nrow\":{},\"ncol\":{},\"data\":[{}]}}", m.nrows(), m.ncols(), vals.join(","))
    }
"#;

// ============================================================================
// 1. OLS + HC3 Sandwich SE (stats::lm + exact HC3 vs so-r2 vs so-reg::OlsModel)
// ============================================================================

#[test]
fn triangulate_01_ols_hc3_sandwich() {
    let data_setup_r = r#"
set.seed(101)
n <- 45L
x1 <- seq(-2.0, 2.0, length.out = n)
x2 <- sin(seq(0.1, 4.5, length.out = n))
x3 <- cos(seq(0.3, 3.8, length.out = n))
X <- cbind(1.0, x1, x2, x3)
# Heteroskedastic errors so HC3 differs markedly from classical SEs
sd_i <- 0.25 + 0.45 * abs(x1)
y <- 1.75 + 2.3 * x1 - 1.15 * x2 + 0.85 * x3 + rnorm(n, 0.0, sd_i)
"#;

    // 1. Authoritative Ground Truth: Live R `stats::lm` + exact MacKinnon-White HC3 formula
    let oracle_r = format!(
        r#"{data_setup_r}
fit <- stats::lm(y ~ x1 + x2 + x3)
e <- as.numeric(stats::residuals(fit))
h <- as.numeric(stats::hatvalues(fit))
xtx_inv <- chol2inv(fit$qr$qr)
meat <- t(X) %*% diag(e^2 / (1.0 - h)^2) %*% X
vcov_hc3 <- xtx_inv %*% meat %*% xtx_inv
se_hc3 <- sqrt(diag(vcov_hc3))
beta <- as.numeric(stats::coef(fit))
df <- fit$df.residual
p_hc3 <- 2.0 * stats::pt(-abs(beta / se_hc3), df = df)
cat(.__to_json(list(
  X = X,
  y = y,
  coef = beta,
  se_hc3 = se_hc3,
  p_values_hc3 = p_hc3,
  hat_diag = h,
  sigma = summary(fit)$sigma,
  r_squared = summary(fit)$r.squared
)))
"#
    );
    let r_gt = run_live_r_oracle(&oracle_r);
    let (nrow, ncol, x_data) = json_mat_col_major(&r_gt, "X");
    let y = json_vec(&r_gt, "y");

    // 2. Unmodified pure-R estimator -> so-r2 trace -> compile -> rustc --test -D warnings
    let estimator_r = r#"
ols_hc3_fit <- function(X, y) {
  n <- nrow(X)
  p <- ncol(X)
  xtx <- crossprod(X)
  xtx_inv <- solve(xtx)
  beta <- solve(xtx, crossprod(X, y))
  fitted <- as.vector(X %*% beta)
  resid <- y - fitted
  rss <- sum(resid^2)
  tss <- sum((y - mean(y))^2)
  df <- n - p
  s2 <- rss / df
  h <- diag(X %*% xtx_inv %*% t(X))
  meat <- t(X) %*% diag(resid^2 / (1.0 - h)^2) %*% X
  vcov_hc3 <- xtx_inv %*% meat %*% xtx_inv
  se_hc3 <- sqrt(diag(vcov_hc3))
  t_hc3 <- beta / se_hc3
  p_hc3 <- 2.0 * pt(-abs(t_hc3), df = df)
  r2 <- 1.0 - rss / tss
  list(
    coef = beta,
    se_hc3 = se_hc3,
    p_values_hc3 = p_hc3,
    hat_diag = h,
    sigma = sqrt(s2),
    r_squared = r2
  )
}
"#;
    let example_r = format!("{data_setup_r}\nres <- ols_hc3_fit(X, y)\n");
    let trace = trace_r_sources(
        estimator_r,
        "ols_hc3_fit.R",
        &example_r,
        "ols_hc3_example.R",
        &TracerConfig::default(),
    )
    .expect("trace ols_hc3_fit");
    let cfg = CodegenConfig {
        module_name: "ols_hc3_fit".to_owned(),
        rtol: 1e-10,
        atol: 1e-12,
        ..CodegenConfig::default()
    };
    let artifact =
        compile_r_to_rust(estimator_r, "ols_hc3_fit.R", &trace, &cfg).expect("compile ols_hc3_fit");
    assert_eq!(artifact.ad_strategy_used, None);

    let dump_rs = format!(
        r#"
#[cfg(test)]
mod dump_tri {{
    use super::*;
{RUST_DUMP_HELPERS}
    #[test]
    fn dump_outputs() -> so_core::SoResult<()> {{
        let x_data = vec![{x_vals}];
        let x = so_linalg::mat_ref_col_major(&x_data, {nrow}, {ncol})?;
        let y = vec![{y_vals}];
        let got = ols_hc3_fit(x, &y)?;
        let json = format!(
            "{{{{ \"coef\":{{}},\"se_hc3\":{{}},\"p_values_hc3\":{{}},\"hat_diag\":{{}},\"sigma\":{{:.17e}},\"r_squared\":{{:.17e}} }}}}",
            fmt_json_vec(&got.coef),
            fmt_json_vec(&got.se_hc3),
            fmt_json_vec(&got.p_values_hc3),
            fmt_json_vec(&got.hat_diag),
            got.sigma,
            got.r_squared
        );
        std::fs::write(__OUT_JSON_PATH__, json).map_err(|e| so_core::SoError::InvalidInput(e.to_string()))?;
        Ok(())
    }}
}}
"#,
        x_vals = fmt_f64_slice_rust(&x_data),
        y_vals = fmt_f64_slice_rust(&y),
    );
    let r2_out = compile_run_and_extract("tri_01_ols_hc3", &artifact, &dump_rs);

    // 3. Existing StatOxide crate: `so_reg::OlsModel` + `VcovKind::HC3`
    let x_mat = mat_ref_col_major(&x_data, nrow, ncol).expect("x matref");
    let so_fit = OlsModel::fit(x_mat, &y, None)
        .expect("OlsModel::fit")
        .with_vcov(x_mat, &VcovRequest::new(VcovKind::HC3, 0.0))
        .expect("with_vcov HC3");

    let r_coef = json_vec(&r_gt, "coef");
    let r_se = json_vec(&r_gt, "se_hc3");
    let r_p = json_vec(&r_gt, "p_values_hc3");
    let r_h = json_vec(&r_gt, "hat_diag");
    let r_sigma = json_f64(&r_gt, "sigma");
    let r_r2 = json_f64(&r_gt, "r_squared");

    let d_r2 = max_abs_diff(&json_vec(&r2_out, "coef"), &r_coef)
        .max(max_abs_diff(&json_vec(&r2_out, "se_hc3"), &r_se))
        .max(max_abs_diff(&json_vec(&r2_out, "p_values_hc3"), &r_p))
        .max(max_abs_diff(&json_vec(&r2_out, "hat_diag"), &r_h))
        .max((json_f64(&r2_out, "sigma") - r_sigma).abs())
        .max((json_f64(&r2_out, "r_squared") - r_r2).abs());

    let d_so = max_abs_diff(&so_fit.coefficients, &r_coef)
        .max(max_abs_diff(&so_fit.std_errors, &r_se))
        .max(max_abs_diff(&so_fit.p_values, &r_p))
        .max(max_abs_diff(&so_fit.hat_diag, &r_h))
        .max((so_fit.sigma - r_sigma).abs())
        .max((so_fit.r_squared - r_r2).abs());

    eprintln!("[TRI 01 OLS+HC3] max|so-r2 - R| = {d_r2:.3e} | max|so-reg - R| = {d_so:.3e}");
    assert!(d_r2 < 1e-11, "so-r2 OLS+HC3 drift: {d_r2:.3e}");
    assert!(d_so < 1e-11, "so-reg OLS+HC3 drift: {d_so:.3e}");
}

// ============================================================================
// 2. Weighted Least Squares (stats::lm(..., weights = w) vs so-r2 vs so-reg::WlsModel)
// ============================================================================

#[test]
fn triangulate_02_wls() {
    let data_setup_r = r#"
set.seed(202)
n <- 45L
x1 <- seq(-1.8, 2.2, length.out = n)
x2 <- cos(seq(0.2, 5.0, length.out = n))
X <- cbind(1.0, x1, x2)
w <- 0.5 + 1.5 * seq(0.1, 1.0, length.out = n)^2
y <- -0.8 + 1.9 * x1 + 1.25 * x2 + rnorm(n, 0.0, 0.4 / sqrt(w))
"#;

    let oracle_r = format!(
        r#"{data_setup_r}
fit <- stats::lm(y ~ x1 + x2, weights = w)
sm <- summary(fit)
cat(.__to_json(list(
  X = X,
  y = y,
  w = w,
  coef = as.numeric(stats::coef(fit)),
  se = as.numeric(sm$coefficients[, 2]),
  p_values = as.numeric(sm$coefficients[, 4]),
  sigma = sm$sigma,
  r_squared = sm$r.squared
)))
"#
    );
    let r_gt = run_live_r_oracle(&oracle_r);
    let (nrow, ncol, x_data) = json_mat_col_major(&r_gt, "X");
    let y = json_vec(&r_gt, "y");
    let w = json_vec(&r_gt, "w");

    let estimator_r = r#"
wls_fit <- function(X, y, w) {
  n <- nrow(X)
  p <- ncol(X)
  sw <- sqrt(w)
  Xw <- sw * X
  yw <- sw * y
  xtwx <- crossprod(Xw)
  beta <- solve(xtwx, crossprod(Xw, yw))
  fitted <- as.vector(X %*% beta)
  resid <- y - fitted
  wrss <- sum(w * resid^2)
  w_mean <- sum(w * y) / sum(w)
  wtss <- sum(w * (y - w_mean)^2)
  df <- n - p
  s2 <- wrss / df
  vcov <- s2 * solve(xtwx)
  se <- sqrt(diag(vcov))
  t_stat <- beta / se
  pvals <- 2.0 * pt(-abs(t_stat), df = df)
  r2 <- 1.0 - wrss / wtss
  list(
    coef = beta,
    se = se,
    p_values = pvals,
    sigma = sqrt(s2),
    r_squared = r2
  )
}
"#;
    let example_r = format!("{data_setup_r}\nres <- wls_fit(X, y, w)\n");
    let trace = trace_r_sources(
        estimator_r,
        "wls_fit.R",
        &example_r,
        "wls_example.R",
        &TracerConfig::default(),
    )
    .expect("trace wls_fit");
    let cfg = CodegenConfig {
        module_name: "wls_fit".to_owned(),
        rtol: 1e-10,
        atol: 1e-12,
        ..CodegenConfig::default()
    };
    let artifact =
        compile_r_to_rust(estimator_r, "wls_fit.R", &trace, &cfg).expect("compile wls_fit");

    let dump_rs = format!(
        r#"
#[cfg(test)]
mod dump_tri {{
    use super::*;
{RUST_DUMP_HELPERS}
    #[test]
    fn dump_outputs() -> so_core::SoResult<()> {{
        let x_data = vec![{x_vals}];
        let x = so_linalg::mat_ref_col_major(&x_data, {nrow}, {ncol})?;
        let y = vec![{y_vals}];
        let w = vec![{w_vals}];
        let got = wls_fit(x, &y, &w)?;
        let json = format!(
            "{{{{ \"coef\":{{}},\"se\":{{}},\"p_values\":{{}},\"sigma\":{{:.17e}},\"r_squared\":{{:.17e}} }}}}",
            fmt_json_vec(&got.coef),
            fmt_json_vec(&got.se),
            fmt_json_vec(&got.p_values),
            got.sigma,
            got.r_squared
        );
        std::fs::write(__OUT_JSON_PATH__, json).map_err(|e| so_core::SoError::InvalidInput(e.to_string()))?;
        Ok(())
    }}
}}
"#,
        x_vals = fmt_f64_slice_rust(&x_data),
        y_vals = fmt_f64_slice_rust(&y),
        w_vals = fmt_f64_slice_rust(&w),
    );
    let r2_out = compile_run_and_extract("tri_02_wls", &artifact, &dump_rs);

    let x_mat = mat_ref_col_major(&x_data, nrow, ncol).expect("x matref");
    let so_fit = WlsModel::fit(x_mat, &y, &w, None).expect("WlsModel::fit");

    let r_coef = json_vec(&r_gt, "coef");
    let r_se = json_vec(&r_gt, "se");
    let r_p = json_vec(&r_gt, "p_values");
    let r_sigma = json_f64(&r_gt, "sigma");
    let r_r2 = json_f64(&r_gt, "r_squared");

    let d_r2 = max_abs_diff(&json_vec(&r2_out, "coef"), &r_coef)
        .max(max_abs_diff(&json_vec(&r2_out, "se"), &r_se))
        .max(max_abs_diff(&json_vec(&r2_out, "p_values"), &r_p))
        .max((json_f64(&r2_out, "sigma") - r_sigma).abs())
        .max((json_f64(&r2_out, "r_squared") - r_r2).abs());

    let d_so = max_abs_diff(&so_fit.coefficients, &r_coef)
        .max(max_abs_diff(&so_fit.std_errors, &r_se))
        .max(max_abs_diff(&so_fit.p_values, &r_p))
        .max((so_fit.sigma - r_sigma).abs())
        .max((so_fit.r_squared - r_r2).abs());

    eprintln!("[TRI 02 WLS]     max|so-r2 - R| = {d_r2:.3e} | max|so-reg - R| = {d_so:.3e}");
    assert!(d_r2 < 1e-11, "so-r2 WLS drift: {d_r2:.3e}");
    assert!(d_so < 1e-11, "so-reg WLS drift: {d_so:.3e}");
}

// ============================================================================
// 3. Poisson GLM via IRLS (stats::glm(poisson) vs so-r2 vs so-reg::GlmModel)
// ============================================================================

#[test]
fn triangulate_03_poisson_glm_irls() {
    let data_setup_r = r#"
set.seed(303)
n <- 60L
x1 <- seq(-1.5, 1.5, length.out = n)
x2 <- sin(seq(0.0, 5.0, length.out = n))
X <- cbind(1.0, x1, x2)
mu_true <- exp(0.4 + 0.65 * x1 - 0.5 * x2)
y <- as.numeric(stats::rpois(n, lambda = mu_true))
"#;

    let oracle_r = format!(
        r#"{data_setup_r}
fit <- stats::glm(y ~ x1 + x2, family = stats::poisson(), control = stats::glm.control(epsilon = 1e-13, maxit = 100L))
sm <- summary(fit)
cat(.__to_json(list(
  X = X,
  y = y,
  coef = as.numeric(stats::coef(fit)),
  se = as.numeric(sm$coefficients[, 2]),
  p_values = as.numeric(sm$coefficients[, 4]),
  deviance = stats::deviance(fit)
)))
"#
    );
    let r_gt = run_live_r_oracle(&oracle_r);
    let (nrow, ncol, x_data) = json_mat_col_major(&r_gt, "X");
    let y = json_vec(&r_gt, "y");

    let estimator_r = r#"
poisson_glm_irls <- function(X, y) {
  p <- ncol(X)
  beta <- rep(0.0, p)
  beta[1] <- log(mean(y))
  iter <- 0L
  while (iter < 100L) {
    iter <- iter + 1L
    eta <- as.vector(X %*% beta)
    mu <- exp(eta)
    z <- eta + (y - mu) / mu
    sw <- sqrt(mu)
    Xw <- sw * X
    zw <- sw * z
    beta_new <- solve(crossprod(Xw), crossprod(Xw, zw))
    step <- max(abs(beta_new - beta))
    beta <- beta_new
    if (step < 1e-12) {
      break
    }
  }
  eta <- as.vector(X %*% beta)
  mu <- exp(eta)
  info <- crossprod(sqrt(mu) * X)
  se <- sqrt(diag(solve(info)))
  z_stat <- beta / se
  pvals <- 2.0 * pnorm(-abs(z_stat))
  y_safe <- pmax(y, 1e-300)
  dev_terms <- ifelse(y > 0.0, 2.0 * (y * log(y_safe / mu) - (y - mu)), 2.0 * mu)
  deviance <- sum(dev_terms)
  list(
    coef = beta,
    se = se,
    p_values = pvals,
    deviance = deviance
  )
}
"#;
    let example_r = format!("{data_setup_r}\nres <- poisson_glm_irls(X, y)\n");
    let trace = trace_r_sources(
        estimator_r,
        "poisson_glm_irls.R",
        &example_r,
        "poisson_example.R",
        &TracerConfig::default(),
    )
    .expect("trace poisson_glm_irls");
    let cfg = CodegenConfig {
        module_name: "poisson_glm_irls".to_owned(),
        rtol: 1e-10,
        atol: 1e-12,
        ..CodegenConfig::default()
    };
    let artifact = compile_r_to_rust(estimator_r, "poisson_glm_irls.R", &trace, &cfg)
        .expect("compile poisson_glm_irls");

    let dump_rs = format!(
        r#"
#[cfg(test)]
mod dump_tri {{
    use super::*;
{RUST_DUMP_HELPERS}
    #[test]
    fn dump_outputs() -> so_core::SoResult<()> {{
        let x_data = vec![{x_vals}];
        let x = so_linalg::mat_ref_col_major(&x_data, {nrow}, {ncol})?;
        let y = vec![{y_vals}];
        let got = poisson_glm_irls(x, &y)?;
        let json = format!(
            "{{{{ \"coef\":{{}},\"se\":{{}},\"p_values\":{{}},\"deviance\":{{:.17e}} }}}}",
            fmt_json_vec(&got.coef),
            fmt_json_vec(&got.se),
            fmt_json_vec(&got.p_values),
            got.deviance
        );
        std::fs::write(__OUT_JSON_PATH__, json).map_err(|e| so_core::SoError::InvalidInput(e.to_string()))?;
        Ok(())
    }}
}}
"#,
        x_vals = fmt_f64_slice_rust(&x_data),
        y_vals = fmt_f64_slice_rust(&y),
    );
    let r2_out = compile_run_and_extract("tri_03_poisson_glm", &artifact, &dump_rs);

    let x_mat = mat_ref_col_major(&x_data, nrow, ncol).expect("x matref");
    let so_fit =
        GlmModel::fit(x_mat, &y, &GlmConfig::new(GlmFamily::Poisson), None).expect("Glm Poisson");

    let r_coef = json_vec(&r_gt, "coef");
    let r_se = json_vec(&r_gt, "se");
    let r_p = json_vec(&r_gt, "p_values");
    let r_dev = json_f64(&r_gt, "deviance");

    let d_r2 = max_abs_diff(&json_vec(&r2_out, "coef"), &r_coef)
        .max(max_abs_diff(&json_vec(&r2_out, "se"), &r_se))
        .max(max_abs_diff(&json_vec(&r2_out, "p_values"), &r_p))
        .max((json_f64(&r2_out, "deviance") - r_dev).abs());

    let d_so = max_abs_diff(&so_fit.coefficients, &r_coef)
        .max(max_abs_diff(&so_fit.std_errors, &r_se))
        .max(max_abs_diff(&so_fit.p_values, &r_p))
        .max((so_fit.deviance - r_dev).abs());

    eprintln!("[TRI 03 Poisson] max|so-r2 - R| = {d_r2:.3e} | max|so-reg - R| = {d_so:.3e}");
    assert!(d_r2 < 1e-10, "so-r2 Poisson GLM drift: {d_r2:.3e}");
    assert!(d_so < 1e-8, "so-reg Poisson GLM drift: {d_so:.3e}");
}

// ============================================================================
// 4. Binomial Logistic GLM via IRLS AND via optim(..., gr = NULL) ReverseGraph AD
// ============================================================================

#[test]
fn triangulate_04_binomial_logistic_glm_irls_and_ad() {
    let data_setup_r = r#"
set.seed(404)
n <- 80L
x1 <- seq(-2.0, 2.0, length.out = n)
x2 <- cos(seq(0.0, 6.0, length.out = n))
X <- cbind(1.0, x1, x2)
prob <- stats::plogis(-0.25 + 1.35 * x1 - 0.9 * x2)
y <- as.numeric(stats::runif(n) < prob)
"#;

    let oracle_r = format!(
        r#"{data_setup_r}
fit <- stats::glm(y ~ x1 + x2, family = stats::binomial(), control = stats::glm.control(epsilon = 1e-15, maxit = 100L))
sm <- summary(fit)
cat(.__to_json(list(
  X = X,
  y = y,
  coef = as.numeric(stats::coef(fit)),
  se = as.numeric(sm$coefficients[, 2]),
  deviance = stats::deviance(fit),
  loglik = as.numeric(stats::logLik(fit))
)))
"#
    );
    let r_gt = run_live_r_oracle(&oracle_r);
    let (nrow, ncol, x_data) = json_mat_col_major(&r_gt, "X");
    let y = json_vec(&r_gt, "y");

    // 4a. Logistic IRLS via so-r2
    let irls_r = r#"
logistic_glm_irls <- function(X, y) {
  p <- ncol(X)
  beta <- rep(0.0, p)
  iter <- 0L
  while (iter < 100L) {
    iter <- iter + 1L
    eta <- as.vector(X %*% beta)
    mu <- plogis(eta)
    w <- mu * (1.0 - mu)
    z <- eta + (y - mu) / w
    sw <- sqrt(w)
    Xw <- sw * X
    zw <- sw * z
    beta_new <- solve(crossprod(Xw), crossprod(Xw, zw))
    step <- max(abs(beta_new - beta))
    beta <- beta_new
    if (step < 1e-12) {
      break
    }
  }
  eta <- as.vector(X %*% beta)
  mu <- plogis(eta)
  info <- crossprod(sqrt(mu * (1.0 - mu)) * X)
  se <- sqrt(diag(solve(info)))
  nll <- sum(log(1.0 + exp(eta)) - y * eta)
  list(
    coef = beta,
    se = se,
    deviance = 2.0 * nll,
    loglik = -nll
  )
}
"#;
    let ex_irls = format!("{data_setup_r}\nres <- logistic_glm_irls(X, y)\n");
    let trace_irls = trace_r_sources(
        irls_r,
        "logistic_irls.R",
        &ex_irls,
        "ex_irls.R",
        &TracerConfig::default(),
    )
    .expect("trace logistic_glm_irls");
    let art_irls = compile_r_to_rust(
        irls_r,
        "logistic_irls.R",
        &trace_irls,
        &CodegenConfig {
            module_name: "logistic_glm_irls".to_owned(),
            rtol: 1e-10,
            atol: 1e-12,
            ..CodegenConfig::default()
        },
    )
    .expect("compile logistic_glm_irls");
    assert!(art_irls.rust_source.contains("so_special::softplus"));

    // 4b. Logistic MLE via optim(..., gr = NULL) -> ReverseGraph AD + softplus fusion!
    let ad_r = r#"
logistic_glm_ad <- function(X, y) {
  p <- ncol(X)
  nll <- function(beta) {
    eta <- as.vector(X %*% beta)
    sum(log(1.0 + exp(eta)) - y * eta)
  }
  fit <- optim(
    par = rep(0.0, p),
    fn = nll,
    method = "BFGS",
    hessian = TRUE,
    control = list(reltol = 1e-14, maxit = 500L)
  )
  beta <- fit$par
  se <- sqrt(diag(solve(fit$hessian)))
  list(
    coef = beta,
    se = se,
    deviance = 2.0 * fit$value,
    loglik = -fit$value
  )
}
"#;
    let ex_ad = format!("{data_setup_r}\nres <- logistic_glm_ad(X, y)\n");
    let trace_ad = trace_r_sources(
        ad_r,
        "logistic_ad.R",
        &ex_ad,
        "ex_ad.R",
        &TracerConfig::default(),
    )
    .expect("trace logistic_glm_ad");
    let art_ad = compile_r_to_rust(
        ad_r,
        "logistic_ad.R",
        &trace_ad,
        &CodegenConfig {
            module_name: "logistic_glm_ad".to_owned(),
            ad_mode: AutodiffMode::Auto,
            require_ad: true,
            rtol: 1e-5,
            atol: 1e-6,
            ..CodegenConfig::default()
        },
    )
    .expect("compile logistic_glm_ad");
    assert_eq!(art_ad.ad_strategy_used, Some(AutodiffMode::ReverseGraph));
    assert!(art_ad.rust_source.contains("so_autodiff::GraphBuilder"));
    assert!(art_ad.rust_source.contains("__gb.softplus"));

    let make_dump = |fn_name: &str| {
        format!(
            r#"
#[cfg(test)]
mod dump_tri {{
    use super::*;
{RUST_DUMP_HELPERS}
    #[test]
    fn dump_outputs() -> so_core::SoResult<()> {{
        let x_data = vec![{x_vals}];
        let x = so_linalg::mat_ref_col_major(&x_data, {nrow}, {ncol})?;
        let y = vec![{y_vals}];
        let got = {fn_name}(x, &y)?;
        let json = format!(
            "{{{{ \"coef\":{{}},\"se\":{{}},\"deviance\":{{:.17e}},\"loglik\":{{:.17e}} }}}}",
            fmt_json_vec(&got.coef),
            fmt_json_vec(&got.se),
            got.deviance,
            got.loglik
        );
        std::fs::write(__OUT_JSON_PATH__, json).map_err(|e| so_core::SoError::InvalidInput(e.to_string()))?;
        Ok(())
    }}
}}
"#,
            x_vals = fmt_f64_slice_rust(&x_data),
            y_vals = fmt_f64_slice_rust(&y),
        )
    };
    let r2_irls = compile_run_and_extract(
        "tri_04a_logistic_irls",
        &art_irls,
        &make_dump("logistic_glm_irls"),
    );
    let r2_ad = compile_run_and_extract(
        "tri_04b_logistic_ad",
        &art_ad,
        &make_dump("logistic_glm_ad"),
    );

    // 3. Existing `so_reg::GlmModel` (Binomial)
    let x_mat = mat_ref_col_major(&x_data, nrow, ncol).expect("x matref");
    let so_fit =
        GlmModel::fit(x_mat, &y, &GlmConfig::new(GlmFamily::Binomial), None).expect("Glm Binomial");

    let r_coef = json_vec(&r_gt, "coef");
    let r_se = json_vec(&r_gt, "se");
    let r_dev = json_f64(&r_gt, "deviance");
    let r_ll = json_f64(&r_gt, "loglik");

    let d_irls = max_abs_diff(&json_vec(&r2_irls, "coef"), &r_coef)
        .max(max_abs_diff(&json_vec(&r2_irls, "se"), &r_se))
        .max((json_f64(&r2_irls, "deviance") - r_dev).abs())
        .max((json_f64(&r2_irls, "loglik") - r_ll).abs());

    let d_ad = max_abs_diff(&json_vec(&r2_ad, "coef"), &r_coef)
        .max(max_abs_diff(&json_vec(&r2_ad, "se"), &r_se))
        .max((json_f64(&r2_ad, "deviance") - r_dev).abs())
        .max((json_f64(&r2_ad, "loglik") - r_ll).abs());

    let d_so = max_abs_diff(&so_fit.coefficients, &r_coef)
        .max(max_abs_diff(&so_fit.std_errors, &r_se))
        .max((so_fit.deviance - r_dev).abs())
        .max((so_fit.log_likelihood - r_ll).abs());

    eprintln!(
        "[TRI 04 Logit]   max|so-r2 IRLS - R| = {d_irls:.3e} | max|so-r2 AD - R| = {d_ad:.3e} | max|so-reg - R| = {d_so:.3e}"
    );
    assert!(d_irls < 1e-12, "so-r2 Logistic IRLS drift: {d_irls:.3e}");
    assert!(d_ad < 1e-12, "so-r2 Logistic AD drift: {d_ad:.3e}");
    assert!(d_so < 1e-12, "so-reg Logistic GLM drift: {d_so:.3e}");
}

// ============================================================================
// 5. Huber Robust M-Estimator (MASS::rlm vs so-r2 IRLS + ForwardDual AD vs so-reg::RlmModel)
// ============================================================================

#[test]
fn triangulate_05_huber_rlm() {
    let data_setup_r = r#"
set.seed(505)
n <- 50L
x1 <- seq(-2.0, 2.0, length.out = n)
x2 <- sin(seq(0.0, 4.0, length.out = n))
X <- cbind(1.0, x1, x2)
y <- 1.5 + 2.2 * x1 - 1.1 * x2 + rnorm(n, 0.0, 0.25)
y[4] <- y[4] + 7.5
y[19] <- y[19] - 8.2
y[37] <- y[37] + 6.4
"#;

    let oracle_r = format!(
        r#"{data_setup_r}
fit <- MASS::rlm(X, y, psi = MASS::psi.huber, k = 1.345, scale.est = "MAD", maxit = 200L, acc = 1e-13)
sm <- summary(fit)
cat(.__to_json(list(
  X = X,
  y = y,
  coef = as.numeric(stats::coef(fit)),
  se = as.numeric(sm$coefficients[, 2]),
  scale = fit$s
)))
"#
    );
    let r_gt = run_live_r_oracle(&oracle_r);
    let (nrow, ncol, x_data) = json_mat_col_major(&r_gt, "X");
    let y = json_vec(&r_gt, "y");
    let r_coef = json_vec(&r_gt, "coef");
    let r_se = json_vec(&r_gt, "se");
    let r_scale = json_f64(&r_gt, "scale");

    // 5a. Pure-R Huber IRLS matching MASS::rlm exact MAD scale (0.6745) and summary.rlm H1 SE
    let irls_r = r#"
huber_rlm_irls <- function(X, y, k) {
  n <- nrow(X)
  p <- ncol(X)
  beta <- qr.solve(X, y)
  resid <- y - as.vector(X %*% beta)
  s <- median(abs(resid)) / 0.6745
  iter <- 0L
  while (iter < 200L) {
    iter <- iter + 1L
    s <- median(abs(resid)) / 0.6745
    u <- abs(resid / s)
    w <- ifelse(u <= k, 1.0, k / u)
    sw <- sqrt(w)
    beta_new <- qr.solve(sw * X, sw * y)
    resid_new <- y - as.vector(X %*% beta_new)
    delta <- sqrt(sum((resid_new - resid)^2) / max(1e-20, sum(resid^2)))
    beta <- beta_new
    resid <- resid_new
    if (delta < 1e-13) {
      break
    }
  }
  u <- abs(resid / s)
  w <- ifelse(u <= k, 1.0, k / u)
  psiprime <- ifelse(u <= k, 1.0, 0.0)
  mn <- mean(psiprime)
  kappa <- 1.0 + p * var(psiprime) / (n * mn^2)
  S_val <- sum((resid * w)^2) / (n - p)
  stddev <- sqrt(S_val) * (kappa / mn)
  xtx_inv <- solve(crossprod(X))
  se <- sqrt(diag(xtx_inv)) * stddev
  list(
    coef = beta,
    se = se,
    scale = s
  )
}
"#;
    let ex_irls = format!("{data_setup_r}\nres <- huber_rlm_irls(X, y, 1.345)\n");
    let trace_irls = trace_r_sources(
        irls_r,
        "huber_rlm_irls.R",
        &ex_irls,
        "huber_irls_ex.R",
        &TracerConfig::default(),
    )
    .expect("trace huber_rlm_irls");
    let art_irls = compile_r_to_rust(
        irls_r,
        "huber_rlm_irls.R",
        &trace_irls,
        &CodegenConfig {
            module_name: "huber_rlm_irls".to_owned(),
            rtol: 1e-10,
            atol: 1e-12,
            ..CodegenConfig::default()
        },
    )
    .expect("compile huber_rlm_irls");

    let dump_irls = format!(
        r#"
#[cfg(test)]
mod dump_tri {{
    use super::*;
{RUST_DUMP_HELPERS}
    #[test]
    fn dump_outputs() -> so_core::SoResult<()> {{
        let x_data = vec![{x_vals}];
        let x = so_linalg::mat_ref_col_major(&x_data, {nrow}, {ncol})?;
        let y = vec![{y_vals}];
        let got = huber_rlm_irls(x, &y, 1.345_f64)?;
        let json = format!(
            "{{{{ \"coef\":{{}},\"se\":{{}},\"scale\":{{:.17e}} }}}}",
            fmt_json_vec(&got.coef),
            fmt_json_vec(&got.se),
            got.scale
        );
        std::fs::write(__OUT_JSON_PATH__, json).map_err(|e| so_core::SoError::InvalidInput(e.to_string()))?;
        Ok(())
    }}
}}
"#,
        x_vals = fmt_f64_slice_rust(&x_data),
        y_vals = fmt_f64_slice_rust(&y),
    );
    let r2_irls = compile_run_and_extract("tri_05a_huber_irls", &art_irls, &dump_irls);

    // 5b. Piecewise-smooth Huber loss via optim(..., gr = NULL) -> automatic ForwardDual AD!
    let ad_r = r#"
huber_fixed_scale_ad <- function(X, y, k, scale) {
  beta0 <- qr.solve(X, y)
  loss_fn <- function(beta) {
    r <- (y - as.vector(X %*% beta)) / scale
    ar <- abs(r)
    terms <- ifelse(ar <= k, 0.5 * r^2, k * (ar - 0.5 * k))
    sum(terms)
  }
  fit <- optim(
    par = beta0,
    fn = loss_fn,
    method = "BFGS",
    control = list(reltol = 1e-14, maxit = 500L)
  )
  list(
    coef = fit$par,
    objective = fit$value,
    converged = fit$convergence == 0L
  )
}
"#;
    let ex_ad =
        format!("{data_setup_r}\nres <- huber_fixed_scale_ad(X, y, 1.345, {r_scale:.17e})\n");
    let trace_ad = trace_r_sources(
        ad_r,
        "huber_ad.R",
        &ex_ad,
        "huber_ad_ex.R",
        &TracerConfig::default(),
    )
    .expect("trace huber_fixed_scale_ad");
    let art_ad = compile_r_to_rust(
        ad_r,
        "huber_ad.R",
        &trace_ad,
        &CodegenConfig {
            module_name: "huber_fixed_scale_ad".to_owned(),
            ad_mode: AutodiffMode::Auto,
            require_ad: true,
            rtol: 1e-5,
            atol: 1e-6,
            ..CodegenConfig::default()
        },
    )
    .expect("compile huber_fixed_scale_ad");
    assert_eq!(art_ad.ad_strategy_used, Some(AutodiffMode::ForwardDual));
    assert!(art_ad.rust_source.contains("so_autodiff::Dual"));

    let dump_ad = format!(
        r#"
#[cfg(test)]
mod dump_tri {{
    use super::*;
{RUST_DUMP_HELPERS}
    #[test]
    fn dump_outputs() -> so_core::SoResult<()> {{
        let x_data = vec![{x_vals}];
        let x = so_linalg::mat_ref_col_major(&x_data, {nrow}, {ncol})?;
        let y = vec![{y_vals}];
        let got = huber_fixed_scale_ad(x, &y, 1.345_f64, {scale_lit})?;
        assert!(got.converged);
        let json = format!("{{{{ \"coef\":{{}} }}}}", fmt_json_vec(&got.coef));
        std::fs::write(__OUT_JSON_PATH__, json).map_err(|e| so_core::SoError::InvalidInput(e.to_string()))?;
        Ok(())
    }}
}}
"#,
        x_vals = fmt_f64_slice_rust(&x_data),
        y_vals = fmt_f64_slice_rust(&y),
        scale_lit = format_f64_lit(r_scale),
    );
    let r2_ad = compile_run_and_extract("tri_05b_huber_ad", &art_ad, &dump_ad);

    // 3. Existing `so_reg::RlmModel` (statsmodels convention: qnorm(0.75) = 0.6744897501960817 vs MASS 0.6745)
    let x_mat = mat_ref_col_major(&x_data, nrow, ncol).expect("x matref");
    let so_fit = RlmModel::fit(
        x_mat,
        &y,
        &RlmConfig {
            norm: RobustNorm::HuberT(1.345),
            max_iter: 200,
            tol: 1e-13,
            ..RlmConfig::default()
        },
        None,
    )
    .expect("RlmModel::fit");

    let d_r2_irls = max_abs_diff(&json_vec(&r2_irls, "coef"), &r_coef)
        .max(max_abs_diff(&json_vec(&r2_irls, "se"), &r_se))
        .max((json_f64(&r2_irls, "scale") - r_scale).abs());
    let d_r2_ad = max_abs_diff(&json_vec(&r2_ad, "coef"), &r_coef);
    let d_so_coef = max_abs_diff(&so_fit.coefficients, &r_coef);
    let d_so_se = max_abs_diff(&so_fit.std_errors, &r_se);
    let d_so_scale = (so_fit.scale - r_scale).abs();

    eprintln!(
        "[TRI 05 Huber]   max|so-r2 IRLS - MASS::rlm| = {d_r2_irls:.3e} | max|so-r2 ForwardDual - MASS::rlm| = {d_r2_ad:.3e} | max|so-reg coef - MASS::rlm| = {d_so_coef:.3e} (scale diff = {d_so_scale:.3e}, se diff = {d_so_se:.3e}; MASS uses 0.6745 & n-1 var(psi'), so-reg follows statsmodels qnorm(0.75) & n var(psi'))"
    );
    assert!(d_r2_irls < 1e-11, "so-r2 Huber IRLS drift: {d_r2_irls:.3e}");
    assert!(
        d_r2_ad < 1e-8,
        "so-r2 Huber ForwardDual drift: {d_r2_ad:.3e}"
    );
    // Documented convention difference: MASS uses hardcoded 0.6745 vs exact Phi^-1(0.75) = 0.67448975... (~1.5e-5 rel diff)
    assert!(d_so_coef < 1e-4, "so-reg Huber coef drift: {d_so_coef:.3e}");
    assert!(d_so_se < 1e-3, "so-reg Huber SE drift: {d_so_se:.3e}");
}

// ============================================================================
// 6. Cox PH Partial Log-Likelihood MLE (survival::coxph(breslow) vs so-r2 AD vs so-survival::CoxPhModel)
// ============================================================================

#[test]
fn triangulate_06_cox_ph_breslow_autodiff() {
    let data_setup_r = r#"
set.seed(606)
n <- 60L
x1 <- stats::rnorm(n)
x2 <- stats::rnorm(n)
X <- cbind(x1, x2)
# Rounded times intentionally create tied failure times to test Breslow tie handling!
times <- round(stats::rexp(n, rate = 0.12 * exp(0.65 * x1 - 0.5 * x2)), 1) + 0.1
status <- as.numeric(stats::runif(n) < 0.78)
"#;

    let oracle_r = format!(
        r#"{data_setup_r}
fit <- survival::coxph(survival::Surv(times, status) ~ x1 + x2, ties = "breslow")
cat(.__to_json(list(
  X = X,
  times = times,
  status = status,
  coef = as.numeric(stats::coef(fit)),
  se = sqrt(diag(stats::vcov(fit))),
  loglik = as.numeric(fit$loglik[2])
)))
"#
    );
    let r_gt = run_live_r_oracle(&oracle_r);
    let (nrow, ncol, x_data) = json_mat_col_major(&r_gt, "X");
    let times = json_vec(&r_gt, "times");
    let status = json_vec(&r_gt, "status");
    let events: Vec<bool> = status.iter().map(|&v| v > 0.5).collect();

    let estimator_r = r#"
cox_breslow_mle <- function(X, times, status) {
  n <- nrow(X)
  p <- ncol(X)
  ord <- order(times)
  ts <- times[ord]
  st <- status[ord]
  Xs <- X[ord, , drop = FALSE]
  nll <- function(beta) {
    eta <- as.vector(Xs %*% beta)
    exp_eta <- exp(eta)
    rcs <- numeric(n)
    acc <- 0.0
    for (i in n:1) {
      acc <- acc + exp_eta[i]
      rcs[i] <- acc
    }
    risk_sum <- numeric(n)
    risk_sum[1] <- rcs[1]
    for (i in 2:n) {
      if (ts[i] == ts[i - 1]) {
        risk_sum[i] <- risk_sum[i - 1]
      } else {
        risk_sum[i] <- rcs[i]
      }
    }
    -sum(st * (eta - log(risk_sum)))
  }
  fit <- optim(
    par = rep(0.0, p),
    fn = nll,
    method = "BFGS",
    hessian = TRUE,
    control = list(reltol = 1e-13, maxit = 500L)
  )
  se <- sqrt(diag(solve(fit$hessian)))
  list(
    coef = fit$par,
    se = se,
    loglik = -fit$value,
    converged = fit$convergence == 0L
  )
}
"#;
    let example_r = format!("{data_setup_r}\nres <- cox_breslow_mle(X, times, status)\n");
    let trace = trace_r_sources(
        estimator_r,
        "cox_breslow_mle.R",
        &example_r,
        "cox_example.R",
        &TracerConfig::default(),
    )
    .expect("trace cox_breslow_mle");
    let artifact = compile_r_to_rust(
        estimator_r,
        "cox_breslow_mle.R",
        &trace,
        &CodegenConfig {
            module_name: "cox_breslow_mle".to_owned(),
            ad_mode: AutodiffMode::Auto,
            require_ad: true,
            rtol: 1e-5,
            atol: 1e-6,
            ..CodegenConfig::default()
        },
    )
    .expect("compile cox_breslow_mle with ReverseGraph AD");
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ReverseGraph));
    assert!(artifact.rust_source.contains("so_autodiff::GraphBuilder"));

    let dump_rs = format!(
        r#"
#[cfg(test)]
mod dump_tri {{
    use super::*;
{RUST_DUMP_HELPERS}
    #[test]
    fn dump_outputs() -> so_core::SoResult<()> {{
        let x_data = vec![{x_vals}];
        let x = so_linalg::mat_ref_col_major(&x_data, {nrow}, {ncol})?;
        let times = vec![{t_vals}];
        let status = vec![{s_vals}];
        let got = cox_breslow_mle(x, &times, &status)?;
        assert!(got.converged);
        let json = format!(
            "{{{{ \"coef\":{{}},\"se\":{{}},\"loglik\":{{:.17e}} }}}}",
            fmt_json_vec(&got.coef),
            fmt_json_vec(&got.se),
            got.loglik
        );
        std::fs::write(__OUT_JSON_PATH__, json).map_err(|e| so_core::SoError::InvalidInput(e.to_string()))?;
        Ok(())
    }}
}}
"#,
        x_vals = fmt_f64_slice_rust(&x_data),
        t_vals = fmt_f64_slice_rust(&times),
        s_vals = fmt_f64_slice_rust(&status),
    );
    let r2_out = compile_run_and_extract("tri_06_cox_breslow", &artifact, &dump_rs);

    let x_mat = mat_ref_col_major(&x_data, nrow, ncol).expect("x matref");
    let so_fit = CoxPhModel::fit(
        x_mat,
        &times,
        &events,
        &CoxConfig::default().with_tie_method(TieMethod::Breslow),
    )
    .expect("CoxPhModel::fit");

    let r_coef = json_vec(&r_gt, "coef");
    let r_se = json_vec(&r_gt, "se");
    let r_ll = json_f64(&r_gt, "loglik");

    let d_r2 = max_abs_diff(&json_vec(&r2_out, "coef"), &r_coef)
        .max(max_abs_diff(&json_vec(&r2_out, "se"), &r_se))
        .max((json_f64(&r2_out, "loglik") - r_ll).abs());

    let d_so = max_abs_diff(&so_fit.coefficients, &r_coef)
        .max(max_abs_diff(&so_fit.std_errors, &r_se))
        .max((so_fit.log_partial_likelihood - r_ll).abs());

    eprintln!(
        "[TRI 06 CoxPH]   max|so-r2 AD - survival::coxph| = {d_r2:.3e} | max|so-survival - survival::coxph| = {d_so:.3e}"
    );
    assert!(d_r2 < 1e-12, "so-r2 Cox PH Breslow drift: {d_r2:.3e}");
    assert!(d_so < 1e-12, "so-survival Cox PH Breslow drift: {d_so:.3e}");
}

// ============================================================================
// 7. Weibull AFT Survival MLE (survival::survreg vs so-r2 AD vs so-survival::AftModel)
// ============================================================================

#[test]
fn triangulate_07_weibull_aft_autodiff() {
    let data_setup_r = r#"
set.seed(707)
n <- 65L
x1 <- stats::rnorm(n)
x2 <- stats::rnorm(n)
X <- cbind(1.0, x1, x2)
X_cov <- cbind(x1, x2)
linpred <- 1.8 + 0.55 * x1 - 0.35 * x2
sigma_true <- 0.75
times <- exp(linpred + sigma_true * log(stats::rexp(n)))
status <- as.numeric(stats::runif(n) < 0.78)
"#;

    let oracle_r = format!(
        r#"{data_setup_r}
fit <- survival::survreg(survival::Surv(times, status) ~ x1 + x2, dist = "weibull")
cat(.__to_json(list(
  X = X,
  X_cov = X_cov,
  times = times,
  status = status,
  coef = as.numeric(stats::coef(fit)),
  scale = fit$scale,
  log_scale = log(fit$scale),
  se = sqrt(diag(stats::vcov(fit))),
  loglik = as.numeric(fit$loglik[2])
)))
"#
    );
    let r_gt = run_live_r_oracle(&oracle_r);
    let (nrow, ncol, x_data) = json_mat_col_major(&r_gt, "X");
    let (cov_nrow, cov_ncol, x_cov_data) = json_mat_col_major(&r_gt, "X_cov");
    let times = json_vec(&r_gt, "times");
    let status = json_vec(&r_gt, "status");
    let events: Vec<bool> = status.iter().map(|&v| v > 0.5).collect();

    let estimator_r = r#"
weibull_aft_mle <- function(X, times, status) {
  p <- ncol(X)
  log_t <- log(times)
  is_event <- status == 1.0
  nll <- function(par) {
    beta <- par[1:p]
    log_sigma <- par[p + 1L]
    sigma <- exp(log_sigma)
    mu <- as.vector(X %*% beta)
    z <- (log_t - mu) / sigma
    ez <- exp(z)
    log_f <- z - ez - log_sigma - log_t
    log_s <- -ez
    -sum(ifelse(is_event, log_f, log_s))
  }
  fit <- optim(
    par = rep(0.0, p + 1L),
    fn = nll,
    method = "BFGS",
    hessian = TRUE,
    control = list(reltol = 1e-13, maxit = 500L)
  )
  beta <- fit$par[1:p]
  log_sigma <- fit$par[p + 1L]
  se <- sqrt(diag(solve(fit$hessian)))
  list(
    coef = beta,
    scale = exp(log_sigma),
    log_scale = log_sigma,
    se = se,
    loglik = -fit$value,
    converged = fit$convergence == 0L
  )
}
"#;
    let example_r = format!("{data_setup_r}\nres <- weibull_aft_mle(X, times, status)\n");
    let trace = trace_r_sources(
        estimator_r,
        "weibull_aft_mle.R",
        &example_r,
        "weibull_example.R",
        &TracerConfig::default(),
    )
    .expect("trace weibull_aft_mle");
    let artifact = compile_r_to_rust(
        estimator_r,
        "weibull_aft_mle.R",
        &trace,
        &CodegenConfig {
            module_name: "weibull_aft_mle".to_owned(),
            ad_mode: AutodiffMode::Auto,
            require_ad: true,
            rtol: 1e-4,
            atol: 1e-5,
            ..CodegenConfig::default()
        },
    )
    .expect("compile weibull_aft_mle with ReverseGraph AD");
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ReverseGraph));
    assert!(artifact.rust_source.contains("so_autodiff::GraphBuilder"));

    let dump_rs = format!(
        r#"
#[cfg(test)]
mod dump_tri {{
    use super::*;
{RUST_DUMP_HELPERS}
    #[test]
    fn dump_outputs() -> so_core::SoResult<()> {{
        let x_data = vec![{x_vals}];
        let x = so_linalg::mat_ref_col_major(&x_data, {nrow}, {ncol})?;
        let times = vec![{t_vals}];
        let status = vec![{s_vals}];
        let got = weibull_aft_mle(x, &times, &status)?;
        assert!(got.converged);
        let json = format!(
            "{{{{ \"coef\":{{}},\"scale\":{{:.17e}},\"log_scale\":{{:.17e}},\"se\":{{}},\"loglik\":{{:.17e}} }}}}",
            fmt_json_vec(&got.coef),
            got.scale,
            got.log_scale,
            fmt_json_vec(&got.se),
            got.loglik
        );
        std::fs::write(__OUT_JSON_PATH__, json).map_err(|e| so_core::SoError::InvalidInput(e.to_string()))?;
        Ok(())
    }}
}}
"#,
        x_vals = fmt_f64_slice_rust(&x_data),
        t_vals = fmt_f64_slice_rust(&times),
        s_vals = fmt_f64_slice_rust(&status),
    );
    let r2_out = compile_run_and_extract("tri_07_weibull_aft", &artifact, &dump_rs);

    let x_cov_mat = mat_ref_col_major(&x_cov_data, cov_nrow, cov_ncol).expect("x_cov matref");
    let so_fit = AftModel::fit(
        x_cov_mat,
        &times,
        &events,
        AftFamily::Weibull,
        &AftConfig::default(),
    )
    .expect("AftModel::fit Weibull");

    let r_coef = json_vec(&r_gt, "coef");
    let r_scale = json_f64(&r_gt, "scale");
    let r_log_scale = json_f64(&r_gt, "log_scale");
    let r_se = json_vec(&r_gt, "se");
    let r_ll = json_f64(&r_gt, "loglik");

    let mut so_coef_all = vec![so_fit.intercept.expect("intercept")];
    so_coef_all.extend_from_slice(&so_fit.coefficients);

    let d_r2 = max_abs_diff(&json_vec(&r2_out, "coef"), &r_coef)
        .max((json_f64(&r2_out, "scale") - r_scale).abs())
        .max((json_f64(&r2_out, "log_scale") - r_log_scale).abs())
        .max(max_abs_diff(&json_vec(&r2_out, "se"), &r_se))
        .max((json_f64(&r2_out, "loglik") - r_ll).abs());

    let d_so = max_abs_diff(&so_coef_all, &r_coef)
        .max((so_fit.scale - r_scale).abs())
        .max((so_fit.log_scale - r_log_scale).abs())
        .max(max_abs_diff(&so_fit.std_errors, &r_se))
        .max((so_fit.log_likelihood - r_ll).abs());

    eprintln!(
        "[TRI 07 Weibull] max|so-r2 AD - survival::survreg| = {d_r2:.3e} | max|so-survival - survival::survreg| = {d_so:.3e}"
    );
    assert!(d_r2 < 1e-10, "so-r2 Weibull AFT drift: {d_r2:.3e}");
    assert!(d_so < 1e-10, "so-survival Weibull AFT drift: {d_so:.3e}");
}

// ============================================================================
// 8. PCA via SVD (stats::prcomp(..., center = TRUE, scale. = TRUE) vs so-r2 vs so-multivar::Pca)
// ============================================================================

#[test]
fn triangulate_08_pca_svd() {
    let data_setup_r = r#"
set.seed(808)
n <- 40L
z1 <- stats::rnorm(n)
z2 <- stats::rnorm(n)
X <- cbind(
  2.0 * z1 + stats::rnorm(n, 0, 0.3),
  1.5 * z1 - 0.8 * z2 + stats::rnorm(n, 0, 0.4),
  -0.6 * z1 + 1.8 * z2 + stats::rnorm(n, 0, 0.35),
  0.5 * z2 + stats::rnorm(n, 0, 0.6)
)
"#;

    let oracle_r = format!(
        r#"{data_setup_r}
pc <- stats::prcomp(X, center = TRUE, scale. = TRUE)
rot <- pc$rotation
for (j in seq_len(ncol(rot))) {{
  idx <- which.max(abs(rot[, j]))
  if (rot[idx, j] < 0) rot[, j] <- -rot[, j]
}}
prop_var <- (pc$sdev^2) / sum(pc$sdev^2)
cat(.__to_json(list(
  X = X,
  center = as.numeric(pc$center),
  scale = as.numeric(pc$scale),
  sdev = as.numeric(pc$sdev),
  prop_var = as.numeric(prop_var),
  rotation = unname(rot)
)))
"#
    );
    let r_gt = run_live_r_oracle(&oracle_r);
    let (nrow, ncol, x_data) = json_mat_col_major(&r_gt, "X");

    let estimator_r = r#"
pca_svd_fit <- function(X) {
  n <- nrow(X)
  p <- ncol(X)
  mu <- colMeans(X)
  Z <- matrix(0.0, n, p)
  sds <- numeric(p)
  for (j in seq_len(p)) {
    col_j <- X[, j]
    s_j <- sd(col_j)
    sds[j] <- s_j
    Z[, j] <- (col_j - mu[j]) / s_j
  }
  sv <- svd(Z)
  sdev <- sv$d / sqrt(n - 1.0)
  var_exp <- sdev^2
  prop_var <- var_exp / sum(var_exp)
  rot <- sv$v
  for (j in seq_len(p)) {
    col_v <- rot[, j]
    best_i <- 1L
    best_a <- abs(col_v[1])
    for (i in 2:p) {
      ai <- abs(col_v[i])
      if (ai > best_a) {
        best_a <- ai
        best_i <- i
      }
    }
    if (col_v[best_i] < 0.0) {
      rot[, j] <- -col_v
    }
  }
  list(
    center = mu,
    scale = sds,
    sdev = sdev,
    prop_var = prop_var,
    rotation = rot
  )
}
"#;
    let example_r = format!("{data_setup_r}\nres <- pca_svd_fit(X)\n");
    let trace = trace_r_sources(
        estimator_r,
        "pca_svd_fit.R",
        &example_r,
        "pca_example.R",
        &TracerConfig::default(),
    )
    .expect("trace pca_svd_fit");
    let artifact = compile_r_to_rust(
        estimator_r,
        "pca_svd_fit.R",
        &trace,
        &CodegenConfig {
            module_name: "pca_svd_fit".to_owned(),
            rtol: 1e-10,
            atol: 1e-12,
            ..CodegenConfig::default()
        },
    )
    .expect("compile pca_svd_fit");
    assert!(artifact.rust_source.contains("SvdSolver::factor_thin"));

    let dump_rs = format!(
        r#"
#[cfg(test)]
mod dump_tri {{
    use super::*;
{RUST_DUMP_HELPERS}
    #[test]
    fn dump_outputs() -> so_core::SoResult<()> {{
        let x_data = vec![{x_vals}];
        let x = so_linalg::mat_ref_col_major(&x_data, {nrow}, {ncol})?;
        let got = pca_svd_fit(x)?;
        let json = format!(
            "{{{{ \"center\":{{}},\"scale\":{{}},\"sdev\":{{}},\"prop_var\":{{}},\"rotation\":{{}} }}}}",
            fmt_json_vec(&got.center),
            fmt_json_vec(&got.scale),
            fmt_json_vec(&got.sdev),
            fmt_json_vec(&got.prop_var),
            fmt_json_mat(&got.rotation)
        );
        std::fs::write(__OUT_JSON_PATH__, json).map_err(|e| so_core::SoError::InvalidInput(e.to_string()))?;
        Ok(())
    }}
}}
"#,
        x_vals = fmt_f64_slice_rust(&x_data),
    );
    let r2_out = compile_run_and_extract("tri_08_pca_svd", &artifact, &dump_rs);

    let x_mat = mat_ref_col_major(&x_data, nrow, ncol).expect("x matref");
    let so_pca = Pca::fit(x_mat, ncol, true).expect("Pca::fit");
    let so_sdev: Vec<f64> = so_pca.explained_variance.iter().map(|v| v.sqrt()).collect();
    let so_rot = mat_to_col_major_vec(&so_pca.components);

    let r_center = json_vec(&r_gt, "center");
    let r_scale = json_vec(&r_gt, "scale");
    let r_sdev = json_vec(&r_gt, "sdev");
    let r_prop = json_vec(&r_gt, "prop_var");
    let (_, _, r_rot) = json_mat_col_major(&r_gt, "rotation");
    let (_, _, r2_rot) = json_mat_col_major(&r2_out, "rotation");

    let d_r2 = max_abs_diff(&json_vec(&r2_out, "center"), &r_center)
        .max(max_abs_diff(&json_vec(&r2_out, "scale"), &r_scale))
        .max(max_abs_diff(&json_vec(&r2_out, "sdev"), &r_sdev))
        .max(max_abs_diff(&json_vec(&r2_out, "prop_var"), &r_prop))
        .max(max_abs_diff(&r2_rot, &r_rot));

    let d_so = max_abs_diff(&so_pca.mean, &r_center)
        .max(max_abs_diff(&so_pca.scale, &r_scale))
        .max(max_abs_diff(&so_sdev, &r_sdev))
        .max(max_abs_diff(&so_pca.explained_variance_ratio, &r_prop))
        .max(max_abs_diff(&so_rot, &r_rot));

    eprintln!(
        "[TRI 08 PCA]     max|so-r2 - stats::prcomp| = {d_r2:.3e} | max|so-multivar - stats::prcomp| = {d_so:.3e}"
    );
    assert!(d_r2 < 1e-11, "so-r2 PCA drift: {d_r2:.3e}");
    assert!(d_so < 1e-11, "so-multivar PCA drift: {d_so:.3e}");
}

// ============================================================================
// 9. Linear Discriminant Analysis (MASS::lda vs so-r2 vs so-multivar::LdaModel)
// ============================================================================

#[test]
fn triangulate_09_lda() {
    let data_setup_r = r#"
set.seed(909)
X <- rbind(
  matrix(stats::rnorm(60, mean = 0.0, sd = 1.0), 20L, 3L),
  matrix(stats::rnorm(60, mean = 1.6, sd = 1.0), 20L, 3L),
  matrix(stats::rnorm(60, mean = -1.4, sd = 1.0), 20L, 3L)
)
X[21:40, 2] <- X[21:40, 2] - 2.2
X[41:60, 3] <- X[41:60, 3] + 2.5
y <- as.integer(rep(1:3, each = 20L))
"#;

    let oracle_r = format!(
        r#"{data_setup_r}
fit <- MASS::lda(X, y)
pred <- stats::predict(fit, X)
cat(.__to_json(list(
  X = X,
  y = y,
  priors = as.numeric(fit$prior),
  means = unname(fit$means),
  posterior = unname(pred$posterior)
)))
"#
    );
    let r_gt = run_live_r_oracle(&oracle_r);
    let (nrow, ncol, x_data) = json_mat_col_major(&r_gt, "X");
    let y_f64 = json_vec(&r_gt, "y");
    let y_i64: Vec<i64> = y_f64.iter().map(|&v| v.round() as i64).collect();
    let y_usize: Vec<usize> = y_i64.iter().map(|&v| v as usize).collect();

    let estimator_r = r#"
lda_fit <- function(X, y, n_classes) {
  n <- nrow(X)
  p <- ncol(X)
  priors <- numeric(n_classes)
  means <- matrix(0.0, n_classes, p)
  Sw <- matrix(0.0, p, p)
  for (k in seq_len(n_classes)) {
    idx <- which(y == k)
    nk <- length(idx)
    priors[k] <- nk / n
    Xk <- X[idx, , drop = FALSE]
    mu_k <- colMeans(Xk)
    means[k, ] <- mu_k
    Xc <- sweep(Xk, 2, mu_k, "-")
    Sw <- Sw + crossprod(Xc)
  }
  Sw <- Sw / (n - n_classes)
  Sw_inv <- solve(Sw)
  scores <- matrix(0.0, n, n_classes)
  for (k in seq_len(n_classes)) {
    mu_k <- means[k, ]
    w_k <- as.vector(Sw_inv %*% mu_k)
    b_k <- -0.5 * sum(mu_k * w_k) + log(priors[k])
    scores[, k] <- as.vector(X %*% w_k) + b_k
  }
  posterior <- matrix(0.0, n, n_classes)
  for (i in seq_len(n)) {
    row_s <- scores[i, ]
    lse <- log(sum(exp(row_s)))
    posterior[i, ] <- exp(row_s - lse)
  }
  list(
    priors = priors,
    means = means,
    posterior = posterior
  )
}
"#;
    let example_r = format!("{data_setup_r}\nres <- lda_fit(X, y, 3L)\n");
    let trace = trace_r_sources(
        estimator_r,
        "lda_fit.R",
        &example_r,
        "lda_example.R",
        &TracerConfig::default(),
    )
    .expect("trace lda_fit");
    let artifact = compile_r_to_rust(
        estimator_r,
        "lda_fit.R",
        &trace,
        &CodegenConfig {
            module_name: "lda_fit".to_owned(),
            rtol: 1e-10,
            atol: 1e-12,
            ..CodegenConfig::default()
        },
    )
    .expect("compile lda_fit");
    assert!(artifact.rust_source.contains("so_special::logsumexp"));

    let dump_rs = format!(
        r#"
#[cfg(test)]
mod dump_tri {{
    use super::*;
{RUST_DUMP_HELPERS}
    #[test]
    fn dump_outputs() -> so_core::SoResult<()> {{
        let x_data = vec![{x_vals}];
        let x = so_linalg::mat_ref_col_major(&x_data, {nrow}, {ncol})?;
        let y = vec![{y_vals}];
        let got = lda_fit(x, &y, 3_i64)?;
        let json = format!(
            "{{{{ \"priors\":{{}},\"means\":{{}},\"posterior\":{{}} }}}}",
            fmt_json_vec(&got.priors),
            fmt_json_mat(&got.means),
            fmt_json_mat(&got.posterior)
        );
        std::fs::write(__OUT_JSON_PATH__, json).map_err(|e| so_core::SoError::InvalidInput(e.to_string()))?;
        Ok(())
    }}
}}
"#,
        x_vals = fmt_f64_slice_rust(&x_data),
        y_vals = fmt_i64_slice_rust(&y_i64),
    );
    let r2_out = compile_run_and_extract("tri_09_lda", &artifact, &dump_rs);

    let x_mat = mat_ref_col_major(&x_data, nrow, ncol).expect("x matref");
    let so_lda = LdaModel::fit(x_mat, &y_usize, None).expect("LdaModel::fit");
    let so_post = so_lda.predict_proba(x_mat).expect("predict_proba");

    let r_priors = json_vec(&r_gt, "priors");
    let (_, _, r_means) = json_mat_col_major(&r_gt, "means");
    let (_, _, r_post) = json_mat_col_major(&r_gt, "posterior");
    let (_, _, r2_means) = json_mat_col_major(&r2_out, "means");
    let (_, _, r2_post) = json_mat_col_major(&r2_out, "posterior");

    let d_r2 = max_abs_diff(&json_vec(&r2_out, "priors"), &r_priors)
        .max(max_abs_diff(&r2_means, &r_means))
        .max(max_abs_diff(&r2_post, &r_post));

    let d_so = max_abs_diff(&so_lda.priors, &r_priors)
        .max(max_abs_diff(&mat_to_col_major_vec(&so_lda.means), &r_means))
        .max(max_abs_diff(&mat_to_col_major_vec(&so_post), &r_post));

    eprintln!(
        "[TRI 09 LDA]     max|so-r2 - MASS::lda| = {d_r2:.3e} | max|so-multivar - MASS::lda| = {d_so:.3e}"
    );
    assert!(d_r2 < 1e-11, "so-r2 LDA drift: {d_r2:.3e}");
    assert!(d_so < 1e-11, "so-multivar LDA drift: {d_so:.3e}");
}

// ============================================================================
// 10. GARCH(1,1)-Normal QML (Recurrent Loop AD) + AR(2) Yule-Walker + AR(1) Exact MLE
// ============================================================================

#[test]
fn triangulate_10a_garch11_qml_recurrent_autodiff() {
    let data_setup_r = r#"
set.seed(1010)
n <- 240L
omega_t <- 0.08
alpha_t <- 0.14
beta_t <- 0.78
z <- stats::rnorm(n)
r <- numeric(n)
h_sim <- numeric(n)
h_sim[1] <- omega_t / (1.0 - alpha_t - beta_t)
r[1] <- sqrt(h_sim[1]) * z[1]
for (t in 2:n) {
  h_sim[t] <- omega_t + alpha_t * r[t - 1]^2 + beta_t * h_sim[t - 1]
  r[t] <- sqrt(h_sim[t]) * z[t]
}
"#;

    // 1. Live R ground truth: exact analytical gradient BFGS in R on the textbook GARCH(1,1) QML
    let oracle_r = format!(
        r#"{data_setup_r}
e2 <- r^2
tau <- min(n, 75L)
w <- 0.94^(0:(tau - 1L))
h0 <- sum(w * e2[1:tau]) / sum(w)
nll <- function(theta) {{
  omega <- exp(theta[1])
  alpha <- plogis(theta[2])
  beta <- (1.0 - alpha) * plogis(theta[3])
  h <- numeric(n)
  h[1] <- omega + alpha * h0 + beta * h0
  for (t in 2:n) {{
    h[t] <- omega + alpha * e2[t - 1] + beta * h[t - 1]
  }}
  0.5 * sum(log(2.0 * pi) + log(h) + e2 / h)
}}
# Exact analytical gradient in R so the R oracle is machine-precision converged!
grad_nll <- function(theta) {{
  omega <- exp(theta[1])
  p2 <- plogis(theta[2])
  p3 <- plogis(theta[3])
  alpha <- p2
  beta <- (1.0 - alpha) * p3
  h <- numeric(n)
  dh_do <- numeric(n)
  dh_da <- numeric(n)
  dh_db <- numeric(n)
  h[1] <- omega + (alpha + beta) * h0
  dh_do[1] <- 1.0
  dh_da[1] <- h0
  dh_db[1] <- h0
  for (t in 2:n) {{
    h[t] <- omega + alpha * e2[t - 1] + beta * h[t - 1]
    dh_do[t] <- 1.0 + beta * dh_do[t - 1]
    dh_da[t] <- e2[t - 1] + beta * dh_da[t - 1]
    dh_db[t] <- h[t - 1] + beta * dh_db[t - 1]
  }}
  dl_dh <- 0.5 * (1.0 / h - e2 / h^2)
  g_o <- sum(dl_dh * dh_do)
  g_a <- sum(dl_dh * dh_da)
  g_b <- sum(dl_dh * dh_db)
  d_t1 <- g_o * omega
  dp2 <- p2 * (1.0 - p2)
  dp3 <- p3 * (1.0 - p3)
  d_t2 <- (g_a - g_b * p3) * dp2
  d_t3 <- g_b * (1.0 - alpha) * dp3
  c(d_t1, d_t2, d_t3)
}}
init_theta <- c(log(0.05 * h0), qlogis(0.10), qlogis(0.85))
fit <- stats::optim(init_theta, fn = nll, gr = grad_nll, method = "BFGS", control = list(reltol = 1e-15, maxit = 1000L))
omega_hat <- exp(fit$par[1])
alpha_hat <- plogis(fit$par[2])
beta_hat <- (1.0 - alpha_hat) * plogis(fit$par[3])
cat(.__to_json(list(
  r = r,
  omega = omega_hat,
  alpha = alpha_hat,
  beta = beta_hat,
  loglik = -fit$value,
  backcast = h0
)))
"#
    );
    let r_gt = run_live_r_oracle(&oracle_r);
    let r_vec = json_vec(&r_gt, "r");

    // 2. Unmodified pure-R GARCH(1,1) QML with ZERO gradient supplied -> so-r2 ReverseGraph AD through recurrent loop!
    let estimator_r = r#"
garch11_qml <- function(r) {
  n <- length(r)
  e2 <- r^2
  tau <- min(n, 75L)
  w <- 1.0
  num <- 0.0
  den <- 0.0
  for (i in seq_len(tau)) {
    num <- num + w * e2[i]
    den <- den + w
    w <- w * 0.94
  }
  h0 <- num / den
  nll <- function(theta) {
    omega <- exp(theta[1])
    alpha <- plogis(theta[2])
    beta <- (1.0 - alpha) * plogis(theta[3])
    h <- numeric(n)
    h[1] <- omega + alpha * h0 + beta * h0
    for (t in 2:n) {
      h[t] <- omega + alpha * e2[t - 1] + beta * h[t - 1]
    }
    0.5 * sum(log(2.0 * pi) + log(h) + e2 / h)
  }
  init_theta <- c(log(0.05 * h0), qlogis(0.10), qlogis(0.85))
  fit <- optim(
    par = init_theta,
    fn = nll,
    method = "BFGS",
    control = list(reltol = 1e-13, maxit = 500L)
  )
  omega <- exp(fit$par[1])
  alpha <- plogis(fit$par[2])
  beta <- (1.0 - alpha) * plogis(fit$par[3])
  list(
    omega = omega,
    alpha = alpha,
    beta = beta,
    loglik = -fit$value,
    backcast = h0,
    converged = fit$convergence == 0L
  )
}
"#;
    let example_r = format!("{data_setup_r}\nres <- garch11_qml(r)\n");
    let trace = trace_r_sources(
        estimator_r,
        "garch11_qml.R",
        &example_r,
        "garch_example.R",
        &TracerConfig::default(),
    )
    .expect("trace garch11_qml");
    let artifact = compile_r_to_rust(
        estimator_r,
        "garch11_qml.R",
        &trace,
        &CodegenConfig {
            module_name: "garch11_qml".to_owned(),
            ad_mode: AutodiffMode::Auto,
            require_ad: true,
            rtol: 1e-4,
            atol: 1e-5,
            ..CodegenConfig::default()
        },
    )
    .expect("compile garch11_qml with recurrent ReverseGraph AD");
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ReverseGraph));
    assert!(artifact.rust_source.contains("so_autodiff::GraphBuilder"));

    let dump_rs = format!(
        r#"
#[cfg(test)]
mod dump_tri {{
    use super::*;
{RUST_DUMP_HELPERS}
    #[test]
    fn dump_outputs() -> so_core::SoResult<()> {{
        let r = vec![{r_vals}];
        let got = garch11_qml(&r)?;
        assert!(got.converged);
        let json = format!(
            "{{{{ \"omega\":{{:.17e}},\"alpha\":{{:.17e}},\"beta\":{{:.17e}},\"loglik\":{{:.17e}},\"backcast\":{{:.17e}} }}}}",
            got.omega, got.alpha, got.beta, got.loglik, got.backcast
        );
        std::fs::write(__OUT_JSON_PATH__, json).map_err(|e| so_core::SoError::InvalidInput(e.to_string()))?;
        Ok(())
    }}
}}
"#,
        r_vals = fmt_f64_slice_rust(&r_vec),
    );
    let r2_out = compile_run_and_extract("tri_10a_garch11", &artifact, &dump_rs);

    // 3. Existing `so_tsa::GarchModel` (Zero mean, GARCH(1,1), Normal)
    let so_fit = GarchModel::fit(
        &r_vec,
        &GarchConfig {
            mean: MeanSpec::Zero,
            vol: VolSpec::Garch { p: 1, q: 1 },
            dist: InnovationDist::Normal,
            max_iter: 500,
        },
    )
    .expect("GarchModel::fit");

    let r_omega = json_f64(&r_gt, "omega");
    let r_alpha = json_f64(&r_gt, "alpha");
    let r_beta = json_f64(&r_gt, "beta");
    let r_ll = json_f64(&r_gt, "loglik");
    let r_h0 = json_f64(&r_gt, "backcast");

    let d_r2 = (json_f64(&r2_out, "omega") - r_omega)
        .abs()
        .max((json_f64(&r2_out, "alpha") - r_alpha).abs())
        .max((json_f64(&r2_out, "beta") - r_beta).abs())
        .max((json_f64(&r2_out, "loglik") - r_ll).abs())
        .max((json_f64(&r2_out, "backcast") - r_h0).abs());

    let d_so = (so_fit.vol_params[0] - r_omega)
        .abs()
        .max((so_fit.vol_params[1] - r_alpha).abs())
        .max((so_fit.vol_params[2] - r_beta).abs())
        .max((so_fit.log_likelihood - r_ll).abs())
        .max((so_fit.backcast_variance - r_h0).abs());

    eprintln!(
        "[TRI 10a GARCH]  max|so-r2 AD - R QML| = {d_r2:.3e} | max|so-tsa - R QML| = {d_so:.3e}"
    );
    assert!(d_r2 < 1e-7, "so-r2 GARCH(1,1) drift: {d_r2:.3e}");
    assert!(d_so < 1e-7, "so-tsa GARCH(1,1) drift: {d_so:.3e}");
}

#[test]
fn triangulate_10b_ar_yule_walker_and_ar1_mle() {
    let data_setup_r = r#"
set.seed(1020)
y_ar2 <- as.numeric(stats::arima.sim(model = list(ar = c(0.65, -0.25)), n = 180L)) + 1.5
y_ar1 <- as.numeric(stats::arima.sim(model = list(ar = 0.72), n = 180L)) + 2.2
"#;

    let oracle_r = format!(
        r#"{data_setup_r}
fit_yw <- stats::ar.yw(y_ar2, aic = FALSE, order.max = 2L)
fit_ar1 <- stats::arima(y_ar1, order = c(1L, 0L, 0L), method = "ML", optim.control = list(reltol = 1e-14, maxit = 1000L))
cat(.__to_json(list(
  y_ar2 = y_ar2,
  yw_ar = as.numeric(fit_yw$ar),
  yw_var_pred = fit_yw$var.pred,
  yw_mean = fit_yw$x.mean,
  y_ar1 = y_ar1,
  ar1_phi = as.numeric(fit_ar1$coef[["ar1"]]),
  ar1_mean = as.numeric(fit_ar1$coef[["intercept"]]),
  ar1_sigma2 = fit_ar1$sigma2,
  ar1_loglik = as.numeric(fit_ar1$loglik)
)))
"#
    );
    let r_gt = run_live_r_oracle(&oracle_r);
    let y_ar2 = json_vec(&r_gt, "y_ar2");
    let y_ar1 = json_vec(&r_gt, "y_ar1");

    // Pure-R Yule-Walker + Exact Gaussian AR(1) MLE (using optim + ReverseGraph AD!)
    let estimator_r = r#"
ar_yw_fit <- function(y, order) {
  n <- length(y)
  mu <- mean(y)
  yc <- y - mu
  acov <- numeric(order + 1L)
  for (k in 0:order) {
    s <- 0.0
    for (t in 1:(n - k)) {
      s <- s + yc[t] * yc[t + k]
    }
    acov[k + 1L] <- s / n
  }
  R <- matrix(0.0, order, order)
  rhs <- numeric(order)
  for (i in seq_len(order)) {
    rhs[i] <- acov[i + 1L]
    for (j in seq_len(order)) {
      d <- abs(i - j)
      R[i, j] <- acov[d + 1L]
    }
  }
  phi <- solve(R, rhs)
  sigma2_mle <- acov[1] - sum(phi * rhs)
  list(
    phi = phi,
    sigma_mle = sqrt(sigma2_mle),
    var_pred_r = sigma2_mle * n / (n - order - 1L),
    mean = mu
  )
}

ar1_exact_mle <- function(y) {
  n <- length(y)
  y_prev <- y[1:(n - 1L)]
  y_curr <- y[2:n]
  y1 <- y[1]
  mu0 <- mean(y)
  s0 <- sd(y)
  nll <- function(theta) {
    phi <- tanh(theta[1])
    mu <- theta[2]
    s2 <- exp(theta[3])
    one_m_phi2 <- 1.0 - phi^2
    e1 <- y1 - mu
    e_rest <- (y_curr - mu) - phi * (y_prev - mu)
    ll1 <- -0.5 * (log(2.0 * pi) + log(s2) - log(one_m_phi2) + one_m_phi2 * e1^2 / s2)
    ll_rest <- -0.5 * ((n - 1.0) * (log(2.0 * pi) + log(s2)) + sum(e_rest^2) / s2)
    -(ll1 + ll_rest)
  }
  fit <- optim(
    par = c(0.5, mu0, log(s0^2)),
    fn = nll,
    method = "BFGS",
    control = list(reltol = 1e-14, maxit = 500L)
  )
  list(
    phi = tanh(fit$par[1]),
    mean = fit$par[2],
    sigma2 = exp(fit$par[3]),
    loglik = -fit$value,
    converged = fit$convergence == 0L
  )
}
"#;
    let example_r =
        format!("{data_setup_r}\nr1 <- ar_yw_fit(y_ar2, 2L)\nr2 <- ar1_exact_mle(y_ar1)\n");
    let trace = trace_r_sources(
        estimator_r,
        "ar_models.R",
        &example_r,
        "ar_example.R",
        &TracerConfig::default(),
    )
    .expect("trace ar_models");
    let artifact = compile_r_to_rust(
        estimator_r,
        "ar_models.R",
        &trace,
        &CodegenConfig {
            module_name: "ar_models".to_owned(),
            ad_mode: AutodiffMode::Auto,
            require_ad: true,
            rtol: 1e-5,
            atol: 1e-6,
            ..CodegenConfig::default()
        },
    )
    .expect("compile ar_models with ReverseGraph AD");
    assert_eq!(artifact.ad_strategy_used, Some(AutodiffMode::ReverseGraph));

    let dump_rs = format!(
        r#"
#[cfg(test)]
mod dump_tri {{
    use super::*;
{RUST_DUMP_HELPERS}
    #[test]
    fn dump_outputs() -> so_core::SoResult<()> {{
        let y2 = vec![{y2_vals}];
        let y1 = vec![{y1_vals}];
        let r_yw = ar_yw_fit(&y2, 2_i64)?;
        let r_ar1 = ar1_exact_mle(&y1)?;
        assert!(r_ar1.converged);
        let json = format!(
            "{{{{ \"yw_ar\":{{}},\"yw_sigma_mle\":{{:.17e}},\"yw_var_pred\":{{:.17e}},\"yw_mean\":{{:.17e}},\"ar1_phi\":{{:.17e}},\"ar1_mean\":{{:.17e}},\"ar1_sigma2\":{{:.17e}},\"ar1_loglik\":{{:.17e}} }}}}",
            fmt_json_vec(&r_yw.phi),
            r_yw.sigma_mle,
            r_yw.var_pred_r,
            r_yw.mean,
            r_ar1.phi,
            r_ar1.mean,
            r_ar1.sigma2,
            r_ar1.loglik
        );
        std::fs::write(__OUT_JSON_PATH__, json).map_err(|e| so_core::SoError::InvalidInput(e.to_string()))?;
        Ok(())
    }}
}}
"#,
        y2_vals = fmt_f64_slice_rust(&y_ar2),
        y1_vals = fmt_f64_slice_rust(&y_ar1),
    );
    let r2_out = compile_run_and_extract("tri_10b_ar_models", &artifact, &dump_rs);

    // 3. Existing `so_tsa::yule_walker` & `so_tsa::ArimaModel`
    let so_yw = yule_walker(&y_ar2, 2, false, true).expect("yule_walker");
    let so_ar1 = ArimaModel::fit(
        &y_ar1,
        ArimaOrder::new(1, 0, 0),
        SeasonalOrder::none(),
        None,
        &ArimaConfig::default(),
    )
    .expect("ArimaModel::fit AR(1)");

    let r_yw_ar = json_vec(&r_gt, "yw_ar");
    let r_yw_vp = json_f64(&r_gt, "yw_var_pred");
    let r_yw_mu = json_f64(&r_gt, "yw_mean");

    let r_ar1_phi = json_f64(&r_gt, "ar1_phi");
    let r_ar1_mu = json_f64(&r_gt, "ar1_mean");
    let r_ar1_s2 = json_f64(&r_gt, "ar1_sigma2");
    let r_ar1_ll = json_f64(&r_gt, "ar1_loglik");

    // Both `stats::arima` and `so_tsa::ArimaModel` use the mean-adjusted parameterization
    // `z_t = y_t - mu`, so `so_ar1.constant` directly equals `stats::arima`'s `intercept` (`mu`).
    let so_ar1_phi = so_ar1.ar_coefs[0];
    let so_ar1_mean = so_ar1.constant.expect("constant");
    let so_yw_var_pred =
        so_yw.sigma * so_yw.sigma * (y_ar2.len() as f64) / ((y_ar2.len() - 2 - 1) as f64);

    let d_r2_yw = max_abs_diff(&json_vec(&r2_out, "yw_ar"), &r_yw_ar)
        .max((json_f64(&r2_out, "yw_var_pred") - r_yw_vp).abs())
        .max((json_f64(&r2_out, "yw_mean") - r_yw_mu).abs());
    let d_so_yw = max_abs_diff(&so_yw.rho, &r_yw_ar)
        .max((so_yw_var_pred - r_yw_vp).abs())
        .max((so_yw.mean - r_yw_mu).abs());

    let d_r2_ar1 = (json_f64(&r2_out, "ar1_phi") - r_ar1_phi)
        .abs()
        .max((json_f64(&r2_out, "ar1_mean") - r_ar1_mu).abs())
        .max((json_f64(&r2_out, "ar1_sigma2") - r_ar1_s2).abs())
        .max((json_f64(&r2_out, "ar1_loglik") - r_ar1_ll).abs());
    let d_so_ar1 = (so_ar1_phi - r_ar1_phi)
        .abs()
        .max((so_ar1_mean - r_ar1_mu).abs())
        .max((so_ar1.sigma2 - r_ar1_s2).abs())
        .max((so_ar1.log_likelihood - r_ar1_ll).abs());

    let d_r2_vs_so_ar1 = (json_f64(&r2_out, "ar1_phi") - so_ar1_phi)
        .abs()
        .max((json_f64(&r2_out, "ar1_mean") - so_ar1_mean).abs())
        .max((json_f64(&r2_out, "ar1_sigma2") - so_ar1.sigma2).abs())
        .max((json_f64(&r2_out, "ar1_loglik") - so_ar1.log_likelihood).abs());

    eprintln!(
        "[TRI 10b AR-YW]  max|so-r2 - stats::ar.yw| = {d_r2_yw:.3e} | max|so-tsa - stats::ar.yw| = {d_so_yw:.3e}"
    );
    eprintln!(
        "[TRI 10b AR(1)]  max|so-r2 AD - stats::arima| = {d_r2_ar1:.3e} | max|so-tsa - stats::arima| = {d_so_ar1:.3e} | max|so-r2 - so-tsa| = {d_r2_vs_so_ar1:.3e}"
    );
    assert!(d_r2_yw < 1e-11, "so-r2 AR-YW drift: {d_r2_yw:.3e}");
    assert!(d_so_yw < 1e-11, "so-tsa AR-YW drift: {d_so_yw:.3e}");
    assert!(d_r2_ar1 < 1e-6, "so-r2 AR(1) MLE drift: {d_r2_ar1:.3e}");
    assert!(d_so_ar1 < 1e-6, "so-tsa AR(1) MLE drift: {d_so_ar1:.3e}");
    assert!(
        d_r2_vs_so_ar1 < 1e-7,
        "so-r2 vs so-tsa AR(1) exact MLE drift: {d_r2_vs_so_ar1:.3e}"
    );
}
