# Developer Documentation

This section holds the authoritative architecture, verification, decision, crate specification, and mathematical algorithm design documentation for **StatOxide** (published **`0.6.0`** on crates.io &amp; PyPI; development branch targeting the next release) ([`https://statoxide.ethannov56.dev`](https://statoxide.ethannov56.dev)) contributors and maintainers across the **20-crate** workspace (`52` external Cargo dependencies, **0** `rand` crates, **875** Rust `prelude` symbols, **561** Python symbols across **15** native submodules + `statoxide.bayes_dsl`, **26/26** `so-r2` tests incl. `--infer-adapter`, **648** Rust tests, **54** Python surface tests, and **607** full-suite live Python/R oracles) and companion R repository **[`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide)** (**15/15** locked domains, **135** exports, **168** `so$` bindings, **49** user S3 methods, **1,580** `testthat` tests, `R CMD check` `0/0/0`).

---

## Sections

### Architecture &amp; Verification
- **[Architecture Overview](architecture/overview.md)** — Complete 3-tier **20-crate** workspace DAG (`kernel` &rarr; `domain` &rarr; `surface`) + companion `r-statoxide` repository, zero-copy memory &amp; Arrow PyCapsule / `{nanoarrow}` interop model, pure-Rust numerical &amp; autodiff engine, and multi-surface synchronization contract.
- **[Verification &amp; Oracle Parity Framework](architecture/verification-and-oracles.md)** — Live cross-ecosystem verification oracles (**648** Rust tests, **54** Python surface tests, **607** full-suite live Python/R ecosystem oracles, and **1,580** R `testthat` tests), numerical tolerance matrix, `--release` benchmark suite, and automated policy gates.
- **[Public Verification Corpus (V1–V18)](../verification/README.md)** — Reproducible adversarial numerical boundary proofs, multi-stage pullback &amp; resampling verification, and reproducibility manifest.

### Architecture Decision Records (ADRs)
- **[ADR Index](decisions/README.md)** — Append-only record of structural architectural decisions.
- **[ADR-001: First-Principles Statistical Workspace](decisions/ADR-001-first-principles-statistical-workspace.md)** — Clean-slate architecture, rejected alternatives, and Wave 0–5 vertical delivery blueprint (core shipped in `0.4.0`).
- **[ADR-002: Native R Surface (`r-statoxide`) &amp; Pure-Rust R-to-Rust Compiler (`so-r2`)](decisions/ADR-002-r-surface-and-so-r2-compiler.md)** — Accepted &amp; Implemented: Tier-3 `crates/so-r2` pure-Rust R-to-Rust compiler (`26/26` tests incl. `--infer-adapter`) and companion Polars-style R package `EthanNOV56/r-statoxide` (`15/15` domains, `135` exports, `168` `so$` bindings, `1,580` `testthat` tests, `R CMD check` `0/0/0`).
- **[ADR-003: Composable Statistical Estimates (`so-infer`)](decisions/ADR-003-composable-inference.md)** — Accepted &amp; Implemented (`0.5.0`): 8th `kernel` crate covering first-order multi-stage pullbacks, HC0/CR0/HAC/Driscoll–Kraay, $O(m)$-scratch paired `ResamplingPlan` BCa, joint `PosteriorEstimate`, `EvidenceReport` (`schema_version = 1`), and kernel-only external plugin decoupling. ([Design notes](architecture/autoinference-start.md) &bull; [Delivery plan](architecture/autoinference-plan.md).)
- **[ADR-004: LinearSpan as the Linear Algebra Backend](decisions/ADR-004-linearspan.md)** — Accepted (development branch, targeting next release): Delegates dense, sparse, banded, and matrix-equation kernels in `so-linalg` to `LinearSpan 0.1.4` and CART, Honest RF, GRF, and native `f64` HistGBDT in `so-learners` to `ArborSum 0.2.0` (`arborsum-core`, `arborsum-forest`, `arborsum-gbdt`).

### Roadmap, Coverage &amp; Benchmarks
- **[Master Roadmap &amp; GPU Architecture Blueprint (v0.7 &rarr; v1.0+)](roadmap/README.md)** — Multi-wave vertical roadmap (Wave A–D), cross-surface ergonomics plan, architectural placement matrix, and opt-in GPU architecture (`StrictF64` contract &amp; isolated `so-gpu-*` crates).
- **[Ecosystem Coverage &amp; Gap Matrix](roadmap/coverage-matrix.md)** — Machine-parseable **20-crate** coverage &amp; benchmark registry (`just coverage-audit`), deduplicated capability matrices across all kernel/domain/cross-cutting areas, cross-surface ergonomics parity, and rival numerical pitfalls inventory.
- **[4-Layer Benchmark &amp; Accuracy-Oracle Specification](roadmap/benchmarks.md)** — Pure-Rust Layer-1 microbenchmarks (`just bench` / `just bench-quick`), cross-ecosystem macro CPU suite (`just bench-macro`), accuracy-vs-speed Pareto validation, and future GPU crossover harness.

### Specifications &amp; Algorithms
- **[Crate Specifications](specifications/README.md)** — Caller-first public API contracts, error taxonomies, invariants, and surface exposure mappings for all **17** `kernel/` and `domain/` crates (including [so-infer](specifications/kernel/so-infer.md)) plus surface specifications for [so-r2](specifications/surface/so-r2.md) and [r-statoxide](specifications/surface/r-statoxide.md).
- **[Algorithm Design Notes](algorithms/README.md)** — Mathematical derivations, numerical stability analyses, complexity bounds, and edge-case specifications across all kernel and domain design notes (including [Influence Functions](algorithms/kernel/influence-functions.md)).

---

## Repository Tooling &amp; Policy References

- [Task Runner (`justfile`)](../../justfile) — Cross-platform build, test, lint, rustdoc, oracle, docs-site, and policy recipes (`CARGO_BUILD_JOBS=4`, `RAYON_NUM_THREADS=4`)
- [Policy Configuration](../../tools/policy.toml) — Declarative **20-crate** 3-tier dependency DAG, forbidden crates, heavy-dependency isolation, and workspace hygiene rules
- [Policy Checker](../../tools/check_policy.py) — Automated verification script enforcing `tools/policy.toml`
- [Static Docs Site Builder](../../tools/build_docs_site.py) — Zero-Node pure-Python static site generator and HTML link/OSS-hygiene verifier (`just docs-site` &rarr; `target/docs-site/`)
- [Supply-Chain Policy](../../deny.toml) — `cargo-deny` license (`MIT OR Apache-2.0`), advisory, and banned-crate rules
- [Engineering Guidelines](../../AGENTS.md) — Engineering red lines, delegation protocol, and verification workflow

---

[Back to Documentation Hub](../README.md)
