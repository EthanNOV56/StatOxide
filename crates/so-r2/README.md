# `so-r2`

[![Crates.io](https://img.shields.io/crates/v/so-r2.svg)](https://crates.io/crates/so-r2)
[![Documentation](https://docs.rs/so-r2/badge.svg)](https://docs.rs/so-r2)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT)

**Pure-Rust R-to-Rust statistical compiler and golden oracle verification toolchain for [StatOxide](https://github.com/EthanNOV56/StatOxide).**

`so-r2` translates **unmodified** numerical and statistical R scripts paired with runnable usage examples into readable, `#![forbid(unsafe_code)]`, panic-free StatOxide Rust modules (`SoResult<T>`, zero `unwrap()` / `expect()` / `panic!`), automatically lowers unannotated `optim(..., gr = NULL)` objectives into exact analytical **`so-autodiff`** gradients (**`ReverseGraph`** &amp; **`ForwardDual`**, including recurrent time-series loops), optionally generates composable **`so-infer`** adapters (`--infer-adapter`), and emits standalone offline R-oracle parity tests.

- **100% Pure Rust:** `#![forbid(unsafe_code)]`, no `build.rs`, zero C/C++ build dependencies — **never links `libR`**.
- **Zero Annotations Required:** Runs `Rscript --vanilla` in an isolated temporary directory to capture argument/return schemas, dimensions, named `list(...)` structs, and 17-digit IEEE-754 golden outputs into a portable JSON `TraceArtifact`. Offline compilation (`translate`) needs **no R installation**.
- **Automatic `so-autodiff` Gradient Synthesis:** Audits `optim(..., gr = NULL)` objectives and upgrades R's finite-difference optimization into compiled static reverse-mode `so_autodiff::GraphBuilder` (`ReverseGraph`, including recurrent loops such as GARCH(1,1) QML) or forward-mode `so_autodiff::Dual` (`ForwardDual`, for piecewise-smooth objectives such as Huber M-estimation) wired directly into `so-optim`.
- **Opt-In `so-infer` Adapter Bridge (`--infer-adapter` / `--infer-obs-param`):** Generates mathematically honest wrappers into StatOxide's composable inference kernel (`so-infer`) without adding any production dependency on `so-infer` to `so-r2`:
  - **Path A (First-Order `so_infer::Estimate`):** Emitted *only* when the R estimator explicitly returns observation-level signed contributions (`list(estimate = ..., contributions = c_vec)` or `list(coef = ..., contributions = C_mat)`), producing `<fn>_estimate` or `<fn>_estimate_coef` — never guessing or finite-differencing influence functions from scalar summaries.
  - **Path B (Paired `so_infer::ResamplingPlan` Bootstrap):** Emitted for any row-indexable observation estimator returning a scalar or `coef` vector, producing `<fn>_bootstrap_with_plan` supporting `IidUnits`, variable $M^{*(b)}$ `OneWayCluster`, and `TimeBlock` with centered delete-1 / leave-one-cluster-out `jackknife_deltas` and deterministic smallest $b_{\min}$ failure propagation.
  - **Loud Diagnostics:** If `--infer-adapter` is requested and no function qualifies for Path A or Path B, compilation fails loudly with a span-located `SoR2Diagnostic` instead of silently ignoring the flag.
- **Contributor-Ready Output:** Emits idiomatic, `rustc --edition 2024 -D warnings` clean Rust modules with checked 1-based &rarr; 0-based indexing, explicit finite-input validation, and companion offline golden parity tests ready for review and absorption into StatOxide domain crates.

---

## Install

```bash
cargo install so-r2
```

Or add as a library dependency:

```bash
cargo add so-r2
```

> **Optional runtime tool:** `so-r2 trace` and `so-r2 absorb` (and `so-r2 verify --example ...`) invoke `Rscript --vanilla` as an external subprocess. `so-r2 translate --trace trace.json` and `so-r2 verify --trace trace.json` operate 100% offline with zero R installation.

---

## CLI Quickstart

```bash
# 1. Trace an unmodified R estimator + example into a portable 17-digit golden TraceArtifact
so-r2 trace estimator.R --example example.R -o trace.json

# 2. Translate offline into panic-free StatOxide Rust + so-infer adapters + golden parity test
so-r2 translate estimator.R --trace trace.json \
  -o estimator.rs --test-out estimator_oracle_test.rs \
  --ad-mode auto --require-ad --infer-adapter --rustfmt

# 3. Contributor absorb workflow into a target crate module (never auto-commits)
so-r2 absorb estimator.R --example example.R \
  --target-crate so-reg --module my_estimator \
  --test-into crates/so-reg/tests/my_estimator_oracle.rs \
  --require-ad --infer-adapter

# 4. Trace/load, compile, and run hygiene audit (forbid(unsafe_code), zero unwrap/expect/panic!)
so-r2 verify estimator.R --example example.R --ad-mode auto --require-ad --infer-adapter
```

### Supported CLI Flags

- `--trace <trace.json>` / `--example <example.R>` — Use a pre-recorded offline trace or run live sandboxed tracing.
- `--override <name=type>` — Disambiguate or widen inferred types (e.g., `--override x=vec_f64`, `--override X=mat_f64`).
- `--ad-mode auto|forward|reverse|fd` — Select automatic `so-autodiff` strategy (`ReverseGraph` vs. `ForwardDual`) or finite-difference fallback.
- `--require-ad` — Promote finite-difference fallback warnings (`W001`) into hard diagnostics so every `optim()` call must lower to exact analytical AD.
- `--infer-adapter` — Emit opt-in `so-infer` Path A (`Estimate`) and/or Path B (`ResamplingPlan` bootstrap) adapters plus companion smoke/oracle tests.
- `--infer-obs-param <name>` (repeatable) — Explicitly specify observation-indexed parameter names when disambiguating square $m = p$ traces for `--infer-adapter`.
- `--rtol <f64>` / `--atol <f64>` — Configure golden parity test tolerances.
- `--dry-run` (`absorb`) — Preview generated output sizes and paths without writing files.

---

## Library Quickstart

```rust,no_run
use std::path::Path;
use so_r2::{AutodiffMode, CodegenConfig, TracerConfig, compile_r_to_rust, trace_r_script};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let trace = trace_r_script(
        Path::new("estimator.R"),
        Path::new("example.R"),
        &TracerConfig::default(),
    )?;
    let source = std::fs::read_to_string("estimator.R")?;
    let cfg = CodegenConfig {
        module_name: "my_estimator".to_owned(),
        ad_mode: AutodiffMode::Auto,
        require_ad: true,
        emit_infer_adapter: true,
        run_rustfmt: true,
        ..CodegenConfig::default()
    };
    let artifact = compile_r_to_rust(&source, "estimator.R", &trace, &cfg)
        .map_err(|diags| format!("compile failed with {} diagnostic(s)", diags.len()))?;
    println!("AD strategy: {:?}", artifact.ad_strategy_used);
    std::fs::write("my_estimator.rs", artifact.rust_source)?;
    std::fs::write("my_estimator_oracle_test.rs", artifact.oracle_test_source)?;
    Ok(())
}
```

---

## Five-Stage Compiler Architecture

`so-r2` sits in StatOxide's Tier-3 `surface` layer as an independent sibling of `statoxide` and `so-py`:

1. **Stage 1 — Sandboxed Runtime Tracer (`so_r2::tracer`):** Executes `Rscript --vanilla --no-restore --no-save` inside an isolated temporary directory using a zero-dependency base-R harness (not even `jsonlite`) to record observed types, shapes, named `list(...)` schemas, and 17-digit IEEE-754 golden inputs/outputs into a versioned JSON `TraceArtifact`.
2. **Stage 2 — Pure-Rust R Lexer &amp; Parser (`so_r2::lexer`, `so_r2::parser`):** Span-tracked lexer and Pratt/recursive-descent parser covering R's statistical/numerical subset with exact operator precedence.
3. **Stage 3 — Hybrid Type Resolver &amp; Typed Statistical IR (`so_r2::ir`):** Unifies `TraceArtifact` profiles with static AST dataflow (disambiguating scalars vs. length-1 vectors, synthesizing public result structs for named `list(...)` returns, applying `--override` rules), lowers primitives onto `so-linalg`/`so-special`/`so-dist`/`so-optim`, converts 1-based indexing to bounds-checked 0-based indexing, and emits span-located `SoR2Diagnostic` errors (`E001`–`E006`, `W001`–`W002`) for unsupported dynamic metaprogramming (`eval`, `parse`, NSE, `<<-`, external `.Call`).
4. **Stage 4 — Automatic Differentiation Lowering Pass (`so_r2::autodiff_pass`):** Audits `optim(par, fn)` objectives lacking analytical `gr` and lowers them to compiled static reverse-mode `so_autodiff::GraphBuilder` (`ReverseGraph`, including recurrent time-series loops) or forward-mode `so_autodiff::Dual` (`ForwardDual`, including piecewise-smooth branches), normalizing `control = list(fnscale = -1)` maximization and box bounds cleanly.
5. **Stage 5 — Idiomatic Rust, Optional `so-infer` Adapters &amp; Golden Parity Codegen (`so_r2::codegen`):** Emits formatted, `#![forbid(unsafe_code)]`, zero-`unwrap()` `.rs` modules, optional `so-infer` Path A / Path B adapters, and offline R-oracle parity tests.

---

## Verified Mature-R 3-Way Triangulation &amp; `--infer-adapter` Suite (`26/26` Tests)

`so-r2` is verified by **26/26** passing Rust tests (6 compiler unit/diagnostic/hardening tests, 9 live-R dogfood E2E tests including Poisson QMLE `--infer-adapter` + `sandwich` parity and adversarial boundary tests, and 11 tests spanning a **10-estimator mature-R 3-way triangulation suite**). Every triangulation compiles the generated Rust with `rustc --edition 2024 --test -D warnings`, enforces `#![forbid(unsafe_code)]` with zero `unwrap()`/`expect()`/`panic!`, and compares **Live R Ground Truth** vs. **`so-r2` Compiled Rust** vs. **Native StatOxide Crates** on identical datasets:

| # | Estimator | Live R Ground Truth | `so-r2` Lowering / AD Mode | Native Crate | Verified Max Diff (`so-r2` vs. R) |
| :-: | :--- | :--- | :--- | :--- | ---: |
| 1 | OLS + MacKinnon–White HC3 SEs | `stats::lm` + exact HC3 | QR / matrix contractions (`so-linalg`) | `so-reg::OlsModel` | `< 1e-11` |
| 2 | Weighted Least Squares (WLS) | `stats::lm(..., weights = w)` | Weighted QR (`so-linalg`) | `so-reg::WlsModel` | `< 1e-11` |
| 3 | Poisson GLM (IRLS) | `stats::glm(poisson)` | Iterative IRLS (`so-linalg`) | `so-reg::GlmModel` | `< 1e-10` |
| 4 | Binomial Logistic GLM (IRLS &amp; MLE) | `stats::glm(binomial)` | IRLS (`softplus`) &amp; **`ReverseGraph` AD** | `so-reg::GlmModel` | `< 1e-12` |
| 5 | Huber Robust M-Estimator | `MASS::rlm(psi.huber)` | IRLS &amp; piecewise-smooth **`ForwardDual` AD** | `so-reg::RlmModel` | `< 1e-11` (IRLS) / `< 1e-8` (AD) |
| 6 | Cox PH Partial Log-Likelihood (Breslow) | `survival::coxph(ties = "breslow")` | Unannotated `optim` &rarr; **`ReverseGraph` AD** | `so-survival::CoxPhModel` | `< 1e-12` |
| 7 | Weibull AFT Survival MLE | `survival::survreg(dist = "weibull")` | Unannotated `optim` &rarr; **`ReverseGraph` AD** | `so-survival::AftModel` | `< 1e-10` |
| 8 | PCA via Thin SVD (centered &amp; scaled) | `stats::prcomp(..., scale. = TRUE)` | `SvdSolver::factor_thin` (`so-linalg`) | `so-multivar::Pca` | `< 1e-11` |
| 9 | Linear Discriminant Analysis (LDA) | `MASS::lda` | `logsumexp` + covariance (`so-special`/`so-linalg`) | `so-multivar::LdaModel` | `< 1e-11` |
| 10a | GARCH(1,1)-Normal QML | Live R analytical-gradient QML | Recurrent-loop `optim` &rarr; **`ReverseGraph` AD** | `so-tsa::GarchModel` | `< 1e-7` |
| 10b | AR(2) Yule–Walker &amp; AR(1) Exact MLE | `stats::ar.yw` &amp; `stats::arima(..., method = "ML")` | Levinson–Durbin &amp; **`ReverseGraph` AD** | `so-tsa::{yule_walker, ArimaModel}` | `< 1e-11` (YW) / `< 1e-6` (AR(1)) |
| 11 | Poisson QMLE `--infer-adapter` | `stats::glm(poisson)` + `sandwich::{vcovHC, NeweyWest}` | Unannotated `optim` &rarr; **`ReverseGraph` AD** + Path A/B adapters | `so-infer` (`HC0`, `HAC`, paired BCa, `EvidenceReport`) | `< 1e-5` (live R) |

---

## Links &amp; Documentation

- **Documentation Site:** <https://statoxide.ethannov56.dev>
- **API Docs (docs.rs):** <https://docs.rs/so-r2>
- **Verification Corpus (V10):** <https://github.com/EthanNOV56/StatOxide/tree/main/docs/verification>
- **StatOxide Repository:** <https://github.com/EthanNOV56/StatOxide>
- **Compiler Specification:** <https://github.com/EthanNOV56/StatOxide/blob/main/docs/developer/specifications/surface/so-r2.md>
- **Architectural Decision (ADR-002):** <https://github.com/EthanNOV56/StatOxide/blob/main/docs/developer/decisions/ADR-002-r-surface-and-so-r2-compiler.md>
- **Companion Native R Package (`r-statoxide`):** <https://github.com/EthanNOV56/r-statoxide>

## License

Dual-licensed under **MIT OR Apache-2.0**. See [LICENSE-MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT) and [LICENSE-APACHE](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) for details.
