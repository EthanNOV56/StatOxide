# StatOxide Documentation

Welcome to the documentation hub for **StatOxide `0.8.0`** ([`https://statoxide.ethannov56.dev`](https://statoxide.ethannov56.dev)): a **21-crate** (`20` public crates + internal `publish = false` Layer-1 benchmark runner `so-bench`; **54** external Cargo dependencies, **0** `rand` crates, `LinearSpan 0.1.6` + `ArborSum 0.3.0`) pure-Rust statistical computing library (**1,110** curated `prelude` symbols), paired with an ultra-thin zero-copy Python (`abi3-py311`) facade (**685** API symbols / **679/679** submodule `.pyi` Symbol Oracles across **16** native submodules incl. **`statoxide.post`** + `statoxide.bayes_dsl.Model`), the pure-Rust **`so-r2`** R-to-Rust compiler (**26/26** tests incl. **10** mature-R 3-way triangulations + `--infer-adapter`), and the companion native R package repository **[`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide)** (`0.5.0` on R-universe; `0` Tier-A parity gaps in sibling checkout, `1,580` `testthat` tests, `R CMD check` `0/0/0`).

---

## Documentation Map

### For Users &amp; Evaluators
- **[User Guide](user-guide/README.md)** — Installation (`cargo add statoxide`, `pip install statoxide`, R via `https://ethannov56.r-universe.dev`, `cargo install so-r2`, and source builds), Cargo feature selection, API conventions, zero-copy `TableView` / NumPy / Arrow PyCapsule / `{nanoarrow}` interoperability, and practical Rust, Python, R, and `so-r2` recipes across the numerical kernel (including composable `so-infer`) and all 9 modeling domains.
- **[Benchmark Report (`0.8.0`)](BENCHMARKS.md)** — Fresh quiet-host `0.8.0` (`LinearSpan 0.1.6` + `ArborSum 0.3.0`) portable `--release` cross-ecosystem rival benchmarks at symmetric `4T` and `1T`, pinned rival versions, honest *Where Rivals Tie or Lead* caveats, and the `161`-case Layer-1 `so-bench` dual-layout (`RowMajor`/`ColMajor`) summary.
- **[Public Verification Corpus (V1–V18)](verification/README.md)** — Reproducible proof matrix covering [Cross-Ecosystem Parity](verification/cross-ecosystem-parity.md), [Composable Inference &amp; Resampling](verification/composable-inference-and-resampling.md), [Adversarial Numerical Boundaries (V1–V18)](verification/adversarial-numerical-boundaries.md), and [Reproducibility Manifest &amp; Benchmarks](verification/reproducibility-manifest.md).
- **[Standalone `so-autodiff`](../crates/so-autodiff/README.md)** — Pure-Rust `#![forbid(unsafe_code)]` forward `Dual`/`HyperDual`, static compiled reverse `CompiledGraph`, reverse Cholesky pullback, and exact $O(|G|)$ Forward-over-Reverse HVP.

### For Contributors &amp; Maintainers
- **[Developer Documentation](developer/README.md)** — Central entry point for architecture, oracle verification, ADRs, crate specifications, and algorithm design notes.
  - [Architecture Overview](developer/architecture/overview.md) — 3-tier **21-crate** workspace DAG (`kernel` &rarr; `domain` &rarr; `surface`) + companion `r-statoxide` repository, zero-copy memory model, numerical &amp; autodiff engine, and multi-surface synchronization contract.
  - [Verification &amp; Oracle Parity Framework](developer/architecture/verification-and-oracles.md) — Live cross-ecosystem oracle verification (**944** Rust tests, **58/58** Python surface tests, **784/784** full-suite live Python/R ecosystem oracles across **32** suites, and **1,580** R `testthat` tests), numerical tolerances, benchmarks, and automated policy gates.
  - [ADR Index](developer/decisions/README.md) &bull; [ADR-001](developer/decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [ADR-002](developer/decisions/ADR-002-r-surface-and-so-r2-compiler.md) &bull; [ADR-003](developer/decisions/ADR-003-composable-inference.md) &bull; [ADR-004](developer/decisions/ADR-004-linearspan.md) &bull; [ADR-005](developer/decisions/ADR-005-typed-weights-and-missing-policy.md) &bull; [ADR-006](developer/decisions/ADR-006-post-estimation-and-model-tables.md) &bull; [ADR-007](developer/decisions/ADR-007-fixest-hdfe-glm-and-multi-estimation.md) &bull; [ADR-008](developer/decisions/ADR-008-bayes-fisher-walnuts-sparse-laplace.md)
  - [Crate Specifications](developer/specifications/README.md) — Caller-first API contracts for all 17 `kernel` &amp; `domain` crates (including [so-infer](developer/specifications/kernel/so-infer.md)) plus surface specs for [so-r2](developer/specifications/surface/so-r2.md) and [r-statoxide](developer/specifications/surface/r-statoxide.md).
  - [Algorithm Design Notes](developer/algorithms/README.md) — Mathematical derivations, numerical stability analyses, and complexity bounds across all kernel and domain topic notes.
  - [Roadmap, Coverage &amp; Benchmarks](developer/roadmap/README.md) — Multi-wave vertical roadmap (`v0.8` &rarr; `v1.0+` GPU architecture), machine-parseable [21-crate Coverage &amp; Gap Matrix](developer/roadmap/coverage-matrix.md), and [4-Layer Benchmark &amp; Accuracy-Oracle Specification](developer/roadmap/benchmarks.md).

### Project Root
- [Project README](../README.md) — Capability matrix across all 21 workspace crates + companion `r-statoxide`, Verification Corpus highlights, and Rust/Python/R/`so-r2` quickstarts
- [Changelog](../CHANGELOG.md) — Release notes through `0.8.0`
- [Task Runner (`justfile`)](../justfile) — Cross-platform build, test, lint, policy, rustdoc, and static docs site commands
- [Engineering Guidelines](../AGENTS.md) — Repository invariants, resource budgets, and verification commands
- **Licenses:** Dual-licensed under [LICENSE-MIT](../LICENSE-MIT) and [LICENSE-APACHE](../LICENSE-APACHE) (`MIT OR Apache-2.0`)
