# AGENTS.md — StatOxide Engineering & Agent Guidelines

This document defines the non-negotiable engineering standards, architectural invariants, agent delegation protocol, resource budgets, and verification gates for **StatOxide** (`statoxide`).

> **Scope separation:** This file governs engineering workflow and AI-agent execution. Human-oriented user and developer documentation lives under [docs/](docs/README.md) and must remain free of AI-agent coordination chatter.

### How to make engineering decisions

Prioritize **correctness, usefulness, speed, then composability**, in that order. Begin with a real caller, a small reproducible input and the result or failure they need. Deliver the smallest end-to-end change that solves it. A narrower supported domain, an extra pass over the data or a specialized implementation can be a good trade. Preserve the statistical target, numerical safeguards and explicit failure behavior.

Before adding a public abstraction, crate, compiler pass or dependency, answer these questions in the relevant existing design note or ADR. A short paragraph or table is enough.

1. What concrete user operation is difficult or wrong today?
2. What is the simplest solution using the current code?
3. What work or code disappears for the caller?
4. Which existing or immediate consumers share the implementation?
5. What are the time, memory and maintenance costs? Distinguish measured results from estimates.
6. Which independent reference, invariant and failure case can run in CI?
7. How can the implementation change without forcing callers to migrate?

When the benefit is speculative, keep the implementation local and revisit it after another use case or a measured bottleneck. Avoid unused traits, empty crates, speculative backends and parallel implementations. Formal proofs and research prototypes are optional tools. A paper alone does not justify a runtime dependency, public API or release gate.

---

## 1. Project Identity & Zero-Legacy Policy

- **Identity:** StatOxide is a pure-Rust statistical computing library (**Rust as a first-class library**, `statoxide`), paired with an ultra-thin zero-copy **Python `abi3-py311`** facade (`so-py`, with Rust extension crate in `crates/so-py/` and Python packaging/tests in `py-statoxide/`), a pure-Rust **R-to-Rust contributor compiler** (`so-r2` in `crates/so-r2/`), and a Polars-style companion native **R package repository** (`EthanNOV56/r-statoxide`, built on `savvy` + `{nanoarrow}`).
- **Reboot baseline:** Version `0.4.0` is the clean-slate rewrite public release baseline (superseding pre-reboot `0.3.0`, archived on `archive/v0.3.0-legacy` / `archive/v0.3-pre-reboot`, and legacy `v0.2`, archived on `archive/v0.2-final`).
- **License:** Dual-licensed under `MIT OR Apache-2.0` (see [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE)).
- **Permanent zero-legacy rule:** Never introduce compatibility shims, deprecated wrappers, or parallel legacy paths. **Replace, don't append.**

---

## 2. Human-in-the-Loop & Honesty Discipline

1. **Design before code:** Non-trivial API, crate, or algorithmic work starts with an ADR ([docs/developer/decisions/](docs/developer/decisions/README.md)), a crate specification ([docs/developer/specifications/](docs/developer/specifications/README.md)), or an algorithm design note ([docs/developer/algorithms/](docs/developer/algorithms/README.md)).
2. **Strict honesty:** Never claim an unbuilt crate, unverified oracle parity, unshipped registry listing, or unexecuted check as complete. Distinguish **shipped `0.4.0` releases** (17 crates.io crates + PyPI `0.4.0`), **implemented & verified components** (`so-r2` ready for crates.io; companion `r-statoxide` 14/14 launching via R-universe & GitHub Releases), and **planned future work** (e.g., `R-multiverse`, `so-capi`) in every report, doc, and commit.
3. **OSS-clean red line:** Never commit absolute local home-directory paths, personal email addresses, credentials, machine-specific artifacts, or temporary scratch files.
4. **Link integrity red line:** Every relative markdown link in `README.md`, `AGENTS.md`, and `docs/**` must resolve to an existing tracked file. Use inline code formatting for planned future paths.
5. **Research handoff:** Translate any mathematical work into an implementable algorithm, its assumptions and unsupported cases, a reproducible reference answer, tolerances and a command that can become a test. Record unresolved questions precisely and continue independent work. Keep unsupported cases explicit until resolved.

---

## 3. Three-Tier Architecture (`kernel` → `domain` → `surface`)

StatOxide uses a **21-crate** acyclic three-tier statistical computing workspace topology (`20` public/published crates + `1` internal `publish = false` pure-Rust Layer-1 benchmark runner `so-bench`; see [Architecture Overview](docs/developer/architecture/overview.md), [ADR-001](docs/developer/decisions/ADR-001-first-principles-statistical-workspace.md), [ADR-002](docs/developer/decisions/ADR-002-r-surface-and-so-r2-compiler.md), and [ADR-003](docs/developer/decisions/ADR-003-composable-inference.md)), paired with the external companion R package repository `EthanNOV56/r-statoxide`:

| Tier | Crates | Dependency Rule |
| :--- | :--- | :--- |
| **Kernel (`kernel`, 8)** | `so-core`, `so-special`, `so-linalg`, `so-autodiff`, `so-optim`, `so-dist`, `so-formula`, `so-infer` | May depend only on lower `kernel` crates; **never** on `domain` or `surface`. |
| **Modeling Domains (`domain`, 9)** | `so-stats`, `so-reg`, `so-panel`, `so-tsa`, `so-survival`, `so-multivar`, `so-learners`, `so-causal`, `so-bayes` | Depend on `kernel` and strictly whitelisted peer `domain` edges declared in [tools/policy.toml](tools/policy.toml). **Never** on `surface`. |
| **Surfaces (`surface`, 4)** | `statoxide` (pure-Rust umbrella crate), `so-py` (PyO3 `abi3-py311` facade: `crates/so-py/` + `py-statoxide/`), `so-r2` (pure-Rust R-to-Rust contributor compiler: `crates/so-r2/`), `so-bench` (internal `publish = false` pure-Rust Layer-1 benchmark runner: `crates/so-bench/`) | Independent sibling surfaces (`independent_siblings = ["statoxide", "so-py", "so-r2", "so-bench"]`): depend directly on `kernel` (and `domain` for `statoxide`/`so-py`/`so-bench`), never on each other. Zero duplicated math. |

### Structural Invariants

- **Clean root kernel (`so-core`):** `so-core` has zero workspace dependencies and no `build.rs` (enforced by [tools/policy.toml](tools/policy.toml)).
- **Independent sibling surfaces:** `statoxide`, `so-py`, `so-r2`, and `so-bench` are mutually independent siblings (`tools/policy.toml`); `so-py` binds directly to `kernel` and `domain` crates rather than depending on `statoxide`, `so-r2` never depends on `statoxide` or `so-py`, and `crates/so-bench/` stays 100% pure Rust (`Cargo.toml` + `src/` only, `#![forbid(unsafe_code)]`, `no_build_rs`, `publish = false`), while Python benchmark scripts and the isolated Python 3.12 `uv` oracle/rival environment live at top-level `benches/` (`benches/pyproject.toml` + `benches/uv.lock`, synced via `just sync-oracles`).
- **Pure-Rust `so-r2` compiler invariants:** `crates/so-r2` enforces `#![forbid(unsafe_code)]`, `no_build_rs`, zero C/C++ build dependencies (never linking `libR`; `Rscript` is strictly an optional runtime subprocess), and the full workspace lint ratchet. Production `kernel`/`domain` crates absorb human-reviewed `.rs` output and never depend on `so-r2`.
- **Polars-style companion R repository (`EthanNOV56/r-statoxide`):** Lives in a separate repository with `DESCRIPTION` at root, binds directly to published `so-*` crates via `savvy` + `{nanoarrow}` (zero duplicated statistical math, single-truth `so-formula`), and isolates any Arrow C Data Interface `unsafe` to a single audited `arrow_bridge.rs` file.
- **No toy built-in DataFrame:** Operate on zero-copy columnar/table views (`ColumnView`, `TableView`) in `so-core` and exchange data at language boundaries via zero-copy NumPy buffers, Arrow PyCapsule (`__arrow_c_array__` / `__arrow_c_stream__` in `so-py`), and `{nanoarrow}` / column-major `so_linalg::MatRef` (in `r-statoxide`).
- **Thin language facades:** `so-py` and `r-statoxide` must contain **zero statistical algorithms**—only zero-copy marshaling, explicit missing-value/NA validation, thread/GIL safety around Rust compute, optional Python `NuisanceLearner` callback bridging, and typed result wrappers.
- **Vertical wave synchronization:** Each wave/release delivers Rust first-class API + `statoxide` feature re-export + language surface bindings + mature-ecosystem oracle verification + benchmarks as one closed vertical slice.

---

## 4. Heavy-Dependency Isolation & Supply-Chain Policy

Dependency boundaries are mechanically enforced by [tools/policy.toml](tools/policy.toml), [tools/check_policy.py](tools/check_policy.py), and [deny.toml](deny.toml):

- **Single authoritative linalg core:** Direct dependencies on `linearspan` and its component crates are confined to `so-linalg`. Forbidden: `faer`, unnecessary matrix copies, system BLAS/LAPACK (`blas-src`, `lapack-src`, `openblas-src`), `nalgebra`. Never hand-roll dense or sparse linear-algebra loops (matrix scaling, GEMV/GEMM, Gram products, triangular solves, eigensolvers, or low-rank/Woodbury kernels) whenever `linearspan` / `so-linalg` provides the primitive.
- **Pure-Rust special functions:** `libm` is isolated inside `so-special`. Forbidden: `statrs`.
- **Pure-Rust nuisance learners:** `so-learners` is 100% pure Rust. Forbidden: C/C++ ML FFI bindings (e.g., LightGBM/XGBoost/GRF C++ wrappers).
- **FFI isolation:** `pyo3`, `numpy`, and Arrow C Data Interface bindings live exclusively inside `so-py`, never in `kernel`, `domain`, `statoxide`, or `so-r2`. `so-r2` has zero C/C++ build dependencies and never links `libR`.
- **Licenses & advisories:** All crates must pass `cargo deny check` under `MIT OR Apache-2.0`-compatible licensing rules in [deny.toml](deny.toml).

---

## 5. Numerical & Statistical Red Lines

1. **No silent corruption:** Never silently drop `NaN`/`Inf`, swallow non-convergence, or invert singular/ill-conditioned matrices without explicit diagnostics. Return typed `SoError` variants.
2. **Numerically stable algorithms first:** Prefer column-pivoted QR / SVD over normal equations ($X^\top X$), Welford/Chan moments, log-space likelihoods with log-sum-exp, Cholesky/LDLT positive-definiteness checks, and compensated accumulation where cancellation threatens precision.
3. **Deterministic reproducibility:** Every stochastic routine (resampling, cross-fitting, trees/forests, MCMC, ADVI, SMC) must accept an explicit deterministic seed (`SoRng` / `u64`) and produce bit-reproducible or seed-deterministic results independent of Rayon thread scheduling where specified.
4. **Zero-allocation hot paths:** `so-autodiff` compiled graph evaluation and inner optimizer/MCMC leapfrog loops must operate over pre-allocated buffers without heap allocation per step.
5. **No panics in library code:** `unwrap()`, `expect()`, `panic!()`, `todo!()`, and `unimplemented!()` are forbidden in non-test library code. `unsafe` is forbidden outside audited zero-copy buffer/FFI boundaries and requires an explicit `// SAFETY:` justification.
6. **Authoritative oracle parity:** Every statistical estimator must be validated against mature reference ecosystems (NIST StRD, SciPy, statsmodels, linearmodels, arch, lifelines, DoWhy/DoubleML/EconML, PyMC/ArviZ, R `stats`/`MASS`/`sandwich`/`fixest`/`survival`/`did`/`grf`/`rdrobust`/`lavaan`, Stata) per [Verification & Oracles](docs/developer/architecture/verification-and-oracles.md).

### Statistical interfaces and optimization

- **Capabilities.** Use ordinary Rust types and small traits to express what a computation can supply, such as signed contributions, leverage or a refit operation. Expose only estimator and inference combinations with a tested derivation.
- **Runtime checks.** Validate actual inputs, unit identities, retained rows, rank, convergence and required group or time metadata. Give a specific error or diagnostic when a requested calculation is undefined. Never silently switch methods, assume independence or substitute a generic bootstrap.
- **Assumptions.** State the target, sampling unit, dependence assumptions, approximation and correction choices where the caller can inspect them. A type or successful diagnostic cannot certify independence, identification or finite-sample coverage.
- **Optimization.** Preserve all information needed by the requested outputs, including sample alignment and diagnostics. Compare optimized and direct results on adversarial inputs. If a summary loses information, retain the needed state, rescan or decline the request. Benchmark fast paths against the same outputs, precision and missing-data policy.

### Evidence for implementation changes

Use the [verification framework](docs/developer/architecture/verification-and-oracles.md) with evidence proportional to the change. Attach the applicable results to the implementation review. These checks complement the workspace gates in section 10.

| Evidence | What to provide |
| --- | --- |
| Reference agreement | An independent oracle, version, conventions, compact offline case and explicit tolerances for each new estimator or inference method |
| Mathematical properties | A test that survives a valid transformation and a negative test that catches a plausible silent error |
| Numerical stability | Relevant boundary cases such as collinearity, extreme scales, cancellation, invalid inputs or a failed solve |
| Statistical validity | For new coverage, size or bias claims, a seeded simulation with data-generating process, sampling design, replication count, Monte Carlo uncertainty and predeclared acceptance bounds |
| Engineering cost | For performance claims and release benchmarks, a reproducible workload, baseline, build profile, hardware, thread count, timing and memory or allocation evidence |

Keep a permanent regression test for every bug fix. Check affected behavior and compare performance-sensitive paths against the previous implementation on the same inputs, with the same outputs and build settings.

Keep compact deterministic cases in routine CI. Run expensive simulations and scale benchmarks as reproducible extended checks. Report what ran, what failed and what remains unverified. A documentation-only change needs link, policy, diff and applicable example checks. Preserve the full release checks for implementation slices.

### Three-Tier API Verification & Benchmark Governance

Every public API and optimization slice falls into one of three verification tiers (see [4-Layer Benchmark & Accuracy-Oracle Specification](docs/developer/roadmap/benchmarks.md)):

| Tier | Scope | Mandatory Gate |
| :--- | :--- | :--- |
| **Tier A** | Core mathematical estimators, algorithmic fast-paths (e.g., Gram coordinate descent, Cholesky-IRLS, minimax rational approximations, analytic score recursions, single-QR projections, batched triangular solves), SIMD/vectorized slice paths, and multi-layout matrix entry points | **Independent Mature-Rival Oracle + `1T`/`4T` & Layout Bench Gate.** Must test and benchmark **both** `RowMajor` (C-order) and `ColMajor` (F-order) inputs on multi-layout entry points, plus **both** `1T` and `4T` (`RAYON_NUM_THREADS=1` and `4`) to catch single-thread regressions and thread-scaling cliffs. Every new Tier-A estimator or fast-path PR MUST ship its independent oracle AND Tier-A benchmark in the same vertical slice. |
| **Tier B** | Cross-feature combinations (`weights × offset × missing × cluster × non_negative × penalty_factors`), convergence/early-stopping boundaries, scale/shift/permutation equivariance, and `1T == 4T` determinism | **Property, Combinatorial & Adversarial Oracle.** No separate micro-benchmark required. |
| **Tier C** | Builders, configuration structs, getters, display/formatting helpers, and re-exports | **Standard Unit Tests only.** Explicitly do **not** add low-signal micro-benchmarks for Tier-C APIs. |

**Internal Regression Benches vs. Mandatory Mature-Rival Pairing (Red Line):**

- **Internal Regression Benches** — Layer-1 unified pure-Rust suites (`crates/so-bench/src/suites/*.rs`) and `benches/bench_dense_products.py` catch self-regressions, `RowMajor`/`ColMajor` layout cliffs, heap allocations, and `1T`/`4T` thread-scaling drops. They are necessary but **never sufficient** to establish external competitiveness or statistical correctness.
- **Mandatory Mature-Rival Paired Benchmarks & Oracles** — Layer-2 cross-ecosystem benchmarks (`benches/bench_wave*.py`, `benches/bench_rivals_*.py`) and live external oracle suites (`py-statoxide/tests/oracles/`), executed via the isolated Python 3.12 `uv` environment in `benches/` (`just sync-oracles`). A Tier-A estimator or fast-path is **NOT** considered performance-validated or accuracy-validated until it is paired head-to-head against a mature external rival (`SciPy`, `statsmodels`, `linearmodels`, `pyfixest`/`fixest`, `arch`, `statsforecast`, `lifelines`, `scikit-learn`, `LightGBM`/`XGBoost`, `DoubleML`, `EconML`, `PyMC`/`ArviZ`/`Stan`/`nutpie`, or R `stats`/`MASS`/`survival`/`sandwich`/`lavaan`/`grf`), reporting **both** speedup **and** `Max Abs Err` on identical inputs, convergence tolerances, and pinned thread budgets.

**Zero Host-Specific Performance Hacking (Portable-First Performance Red Line):**

- **No machine-specific compiler or ISA flags:** Never add `-C target-cpu=native`, hardcoded `+avx2`/`+avx512f`/`+fma`, or other host-tied `RUSTFLAGS` to workspace config, build scripts, packaging, or benchmark harnesses. Default portable release builds (`cargo build --release` / distributable crates.io, PyPI, and R binaries across x86-64 and aarch64) must achieve competitive speed out of the box. Any future architecture-specific kernel acceleration must use safe runtime CPU feature dispatch with a bit-consistent or tolerance-verified portable fallback.
- **No host-topology or scheduling tricks:** Never hardcode machine-local core counts, L1/L2/L3 cache sizes, NUMA layouts, or asymmetric `taskset`/CPU-affinity pinning to inflate benchmark results. Cross-ecosystem comparisons must use symmetric thread budgets (`1T` or `4T`) for StatOxide and every rival.
- **No benchmark-shape overfitting or accuracy shortcuts:** Never special-case exact benchmark dimensions `(n, p)`, drop required diagnostics/outputs, or relax convergence tolerances to beat a specific workload. Every speedup must come from general algorithmic improvements, memory layout/locality, zero-allocation hot loops, or compiler-friendly portable Rust code.

**Banned Anti-Pattern — Homologous / Shared-Pruning Oracles:** A differential reference or oracle implementation in tests MUST **never** share any non-trivial pruning rule, threshold guard, reparameterization, cancellation check, active-set heuristic, or fast-path helper with the optimized implementation under test. Always verify fast paths against a genuinely independent, unpruned textbook/direct reference or an external statistical ecosystem oracle (R, SciPy, statsmodels, `mpmath`, NIST StRD).

**Standard Adversarial Numerical Vector Checklist (Tier A & Tier B):** Cover all applicable boundary inputs for each estimator or kernel:

- Extreme magnitudes (`1e-140`, `1e-8`, `1e8`, `1e140`) and IEEE-754 subnormals (`< 1e-290`).
- Large constant shifts (`+1e7`) and $2^{40}$ accumulation/catastrophic-cancellation drift.
- Constant, all-zero, perfectly collinear, rank-deficient, and underdetermined ($p > n$) design matrices.
- Complete and quasi-complete separation (Logit, Probit, Cox PH, FE-GLM).
- Single-cluster, single-group, singleton-FE, and zero-weight boundaries.
- `NaN` and `±Inf` inputs verifying canonical typed `SoError` reporting (zero silent dropping or panics).

Run `just coverage-audit` (`python3 tools/coverage_report.py --verify`) and `just cov-check` (`python3 tools/check_line_coverage.py --check`) before opening a PR. Every **new public Tier-A API** must pass all six permanent mechanical gates (ratchet-only, never weakened):

| Gate | Mechanical Scope | Enforced By |
| :--- | :--- | :--- |
| **1. Symbol Oracles** | `100.0%` AST-verified `.pyi` Symbol Oracle coverage across all non-private submodules | `tools/coverage_report.py --verify` |
| **2. Cross-Surface Parity** | `17/17` crates in `statoxide`, `0/15` `so-py` ↔ `.pyi` drift, `0/0` Rust→Py Tier-A gaps, `0` enum variant gaps, `0/0` zero-test Rust-only Tier-A APIs | `tools/coverage_report.py --verify` (`tools/rust_surface_parity.py`) |
| **3. Rust Layer-1 Bench & Dual-Layout** | `17/17` non-surface `so-bench` suites, `11/11` dual-layout (`RowMajor` + `ColMajor`) Rust benches & non-empty `RowMajor` Rust tests, plus per-symbol Rust Tier-A shrinking ratchet (`0` new unbenched, `0` stale) | `tools/coverage_report.py --verify` (`tools/bench_coverage_ratchet.json`) |
| **4. Python Layer-2 Mature-Rival Bench** | `0` self-only-without-rival symbols, non-regressing rival-paired symbol floor, plus per-symbol `.pyi` callable shrinking ratchet (`0` new unbenched, `0` stale) | `tools/coverage_report.py --verify` (`tools/bench_coverage_ratchet.json`) |
| **5. Companion R Parity** | `0` genuine Tier-A parity gaps in companion `r-statoxide` when sibling checkout is present (single-repo CI passes `--no-r-repo`) | `tools/coverage_report.py --verify` |
| **6. Line-Coverage Floors** | Non-regressing Python & Rust line-coverage floors (`>= 85%` on newly added Tier-A Rust modules) | `just cov-rust && just cov-py && just cov-check` (`tools/check_line_coverage.py`) |

---

## 6. Coordinator–Subagent Delegation Protocol

When executing multi-crate or cross-cutting waves with subagents:

1. **Disjoint ownership:** Assign each subagent an explicit, non-overlapping set of files/crates before spawning. No two concurrent subagents may edit the same file.
2. **Vertical slices:** Decompose work by coherent vertical slices (spec → kernel/domain implementation → surface binding → oracle tests) rather than disconnected horizontal stubs.
3. **Coordinator responsibility:** The coordinator owns architectural integration, cross-crate API coherence, final workspace verification, and pre-commit deduplication audit.
4. **Pre-commit audit checklist:** Before committing any wave or slice:
   - Zero dead code / zero-caller internal helpers.
   - Zero duplicated math across crates (shared primitives belong in `kernel`).
   - Full policy, lint, format, doc-link, and OSS-hygiene pass.
   - `README.md`, `CHANGELOG.md`, and `docs/` accurately reflect shipped vs. planned state.

---

## 7. CPU, RAM & Build Resource Budget

- **Mandatory job cap:** Always run Cargo with `CARGO_BUILD_JOBS=4` to bound RAM spikes during LinearSpan, Rayon, and PyO3 compilation.
- **No concurrent Cargo builds:** Never launch two `cargo` invocations concurrently against the same workspace `target/` directory (causes lock contention and OOM pressure). Serialize workspace builds and tests.
- **Targeted iteration:** Use `CARGO_BUILD_JOBS=4 cargo test -p <crate>` while iterating on a single crate; run full workspace checks once per completed slice.
- **Thread discipline in tests:** Cap `RAYON_NUM_THREADS=4` during heavy parallel test suites on constrained developer machines.

---

## 8. Lint Ratchet & Policy Gates

- **Zero-warning policy:** All Rust code compiles with `-D warnings` under workspace lint rules, `clippy.toml`, and crate-root strict lint denials enforced by [tools/policy.toml](tools/policy.toml) (`unreachable_pub`, `unused_crate_dependencies`, `clippy::unwrap_used`, `clippy::expect_used`, `clippy::print_stdout`, `clippy::print_stderr`, `clippy::unused_self`, `clippy::allow_attributes_without_reason`, and `#![forbid(unsafe_code)]` outside allowlisted FFI boundary files).
- **Ratchet rule:** Lints and policy rules only tighten over time. Never weaken `clippy.toml`, `deny.toml`, or [tools/policy.toml](tools/policy.toml) to make a failing check pass. Localized `#[allow(...)]` attributes must include an explicit `reason = "..."`.
- **Automated policy gate:** [tools/check_policy.py](tools/check_policy.py) validates workspace tier dependencies, forbidden crates, OSS hygiene, and structural invariants defined in [tools/policy.toml](tools/policy.toml).

---

## 9. Living Documentation Separation

| Path | Audience | Purpose |
| :--- | :--- | :--- |
| [README.md](README.md) | Users & Contributors | Honest project overview, capability matrix by wave status, quickstart |
| [CHANGELOG.md](CHANGELOG.md) | Users & Maintainers | Chronological record of shipped changes per version |
| `AGENTS.md` (this file) | Engineers & AI Agents | Engineering red lines, delegation rules, build budgets, verification commands |
| [docs/user-guide/](docs/user-guide/README.md) | End Users | Rust, Python, R (`r-statoxide`), and `so-r2` usage guides (authored strictly for implemented features) |
| [docs/developer/](docs/developer/README.md) | Contributors | Architecture, oracle verification, ADRs, crate specs, algorithm derivations |

---

## 10. Verification Commands

Run all gates sequentially (never concurrently) before completing a slice or opening a PR. Prefer the unified recipes in [justfile](justfile) (which export `CARGO_BUILD_JOBS=4` and `RAYON_NUM_THREADS=4`):

```bash
# 1. Full static verification (fmt, clippy + ruff lint, cargo-deny, policy, cargo check)
just check

# 2. Individual gates
just policy        # python3 tools/check_policy.py (tier DAG, forbidden deps, OSS hygiene)
just fmt           # cargo fmt --all -- --check
just lint          # cargo clippy --workspace --lib --no-deps -- -D warnings + ruff check
just deny          # cargo deny check advisories bans sources licenses
just doc-check     # RUSTDOCFLAGS="-D warnings" cargo doc --workspace --exclude so-py --no-deps
just docs-site     # python3 tools/build_docs_site.py --verify (target/docs-site/)

# 3. Rust & Python test suites (note: Rust tests exclude the PyO3 cdylib `so-py`)
just test-rust     # CARGO_BUILD_JOBS=4 cargo test --workspace --exclude so-py
just build-dev     # build `so-py` extension module via maturin
just test-py       # pytest suite (non-oracle unit/integration tests)
just sync-oracles  # uv --directory benches sync --python 3.12 (isolated oracle & rival venv)
just oracle        # external oracle parity test suite (`pytest -m oracle` via `benches/` uv env)

# 4. Mechanical New-API coverage, benchmark & line-coverage gates
just coverage-audit  # python3 tools/coverage_report.py --verify (Gates 1-5; pass --no-r-repo in single-repo CI)
just cov-py          # pytest-cov Python surface line coverage -> target/coverage/python-coverage.xml
just cov-rust        # Rust LCOV via cargo-llvm-cov or sysroot llvm-cov -> target/coverage/rust.lcov
just cov-check       # python3 tools/check_line_coverage.py --check (Gate 6 line-coverage floors)
just bench-quick     # quick Layer-1 Rust + Python smoke benchmarks
just bench-macro     # full Layer-2 mature-rival Python benchmark suite
```
