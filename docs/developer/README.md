# Developer Documentation

This section holds the authoritative architecture, verification, decision, crate specification, and mathematical algorithm design documentation for **StatOxide `0.8.0`** ([`https://statoxide.ethannov56.dev`](https://statoxide.ethannov56.dev)) contributors and maintainers across the **21-crate** workspace (`20` public crates + internal `so-bench`, `54` external Cargo dependencies, **0** `rand` crates, **1,110** Rust `prelude` symbols, **685** Python API symbols / **679/679** submodule Symbol Oracles across **16** native submodules incl. **`statoxide.post`** + `statoxide.bayes_dsl`, **26/26** `so-r2` tests incl. `--infer-adapter`, **944** Rust tests, **58/58** Python surface tests, and **784/784** full-suite live Python/R oracles across **32** suites) and companion R repository **[`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide)** (`0.5.0` on R-universe; `0` Tier-A parity gaps in sibling checkout, **1,580** `testthat` tests, `R CMD check` `0/0/0`).

---

## Sections

### Architecture &amp; Verification
- **[Architecture Overview](architecture/overview.md)** — Complete 3-tier **21-crate** workspace DAG (`kernel` &rarr; `domain` &rarr; `surface`) + companion `r-statoxide` repository, zero-copy memory &amp; Arrow PyCapsule / `{nanoarrow}` interop model, pure-Rust numerical &amp; autodiff engine, and multi-surface synchronization contract.
- **[Verification &amp; Oracle Parity Framework](architecture/verification-and-oracles.md)** — Live cross-ecosystem verification oracles (**944** Rust tests, **58/58** Python surface tests, **784/784** full-suite live Python/R ecosystem oracles, and **1,580** R `testthat` tests), numerical tolerance matrix, `--release` benchmark suite, and automated policy gates.
- **[Public Verification Corpus (V1–V18)](../verification/README.md)** — Reproducible adversarial numerical boundary proofs, multi-stage pullback &amp; resampling verification, and reproducibility manifest.

### Architecture Decision Records (ADRs)
- **[ADR Index](decisions/README.md)** — Append-only record of structural architectural decisions.
- **[ADR-001: First-Principles Statistical Workspace](decisions/ADR-001-first-principles-statistical-workspace.md)** — Clean-slate architecture, rejected alternatives, and Wave 0–5 vertical delivery blueprint (core shipped in `0.4.0`).
- **[ADR-002: Native R Surface (`r-statoxide`) &amp; Pure-Rust R-to-Rust Compiler (`so-r2`)](decisions/ADR-002-r-surface-and-so-r2-compiler.md)** — Accepted &amp; Implemented: Tier-3 `crates/so-r2` pure-Rust R-to-Rust compiler (`26/26` tests incl. `--infer-adapter`) and companion Polars-style R package `EthanNOV56/r-statoxide` (`15/15` domains, `135` exports, `168` `so$` bindings, `1,580` `testthat` tests, `R CMD check` `0/0/0`).
- **[ADR-003: Composable Statistical Estimates (`so-infer`)](decisions/ADR-003-composable-inference.md)** — Accepted &amp; Implemented (`0.5.0`): 8th `kernel` crate covering first-order multi-stage pullbacks, HC0/CR0/HAC/Driscoll–Kraay, $O(m)$-scratch paired `ResamplingPlan` BCa, joint `PosteriorEstimate`, `EvidenceReport` (`schema_version = 1`), and kernel-only external plugin decoupling. ([Design notes](architecture/autoinference-start.md) &bull; [Delivery plan](architecture/autoinference-plan.md).)
- **[ADR-004: LinearSpan as the Linear Algebra Backend](decisions/ADR-004-linearspan.md)** — Accepted &amp; Shipped (`0.7.0`–`0.8.0`): Delegates dense, sparse, banded, and matrix-equation kernels in `so-linalg` to `LinearSpan` (`0.1.6`) and CART, Honest RF, GRF, and native `f64` HistGBDT in `so-learners` to `ArborSum` (`0.3.0`).
- **[ADR-005: Typed Observation Weights &amp; Missing-Data Policy Contract](decisions/ADR-005-typed-weights-and-missing-policy.md)** — Accepted &amp; Shipped (`0.8.0`, Wave A1): Typed `Weights` (`Frequency`/`Analytic`/`Sampling`), `Weights × VcovKind` matrix, formula transform guards, and frozen PyO3 rich handles.
- **[ADR-006: Post-Estimation Inference (`so-infer::post`) &amp; Multi-Model Tables (`etable`)](decisions/ADR-006-post-estimation-and-model-tables.md)** — Accepted &amp; Shipped (`0.8.0`, Wave A2): Exact-AD `predictions`/`comparisons`/`slopes`/`hypotheses`/`datagrid`, `statoxide.post` (16th Python submodule), and 5-renderer `ModelTable`/`etable`.
- **[ADR-007: `fixest` / `pyfixest` Parity: HDFE GLM / PPML / NegBin &amp; Multi-Estimation](decisions/ADR-007-fixest-hdfe-glm-and-multi-estimation.md)** — Accepted &amp; Shipped (`0.8.0`, Wave A3): Concentrated HDFE-IRLS GLM/PPML/NegBin with 2-stage CGZ separation, 2-core XOR peeling, varying slopes, `sw`/`csw`/`i()`/`sunab`/`FixestMulti`, and FWL `ritest`.
- **[ADR-008: `so-bayes` Algorithmic Leap](decisions/ADR-008-bayes-fisher-walnuts-sparse-laplace.md)** — Accepted &amp; Shipped (`0.8.0`, Wave A4): `PrevalidatedMat` GEMV, `FisherDiag`/`LowRank` mass matrices, WALNUTS, MCLMC, TMB sparse marginal Laplace, `BayesFormulaModel`, SBC/LOO-PIT/BH calibration, and zero-copy Arrow `to_arviz()`.

### Roadmap, Coverage &amp; Benchmarks
- **[Master Roadmap &amp; GPU Architecture Blueprint (v0.8 &rarr; v1.0+)](roadmap/README.md)** — Multi-wave vertical roadmap (Wave A5 / Wave B–D), cross-surface ergonomics plan, architectural placement matrix, and opt-in GPU architecture (`StrictF64` contract &amp; isolated `so-gpu-*` crates).
- **[Ecosystem Coverage &amp; Gap Matrix](roadmap/coverage-matrix.md)** — Machine-parseable **21-crate** coverage &amp; benchmark registry (`just coverage-audit`), deduplicated capability matrices across all kernel/domain/cross-cutting areas, cross-surface ergonomics parity, and rival numerical pitfalls inventory.
- **[4-Layer Benchmark &amp; Accuracy-Oracle Specification](roadmap/benchmarks.md)** — Pure-Rust Layer-1 microbenchmarks (`just bench` / `just bench-quick`), cross-ecosystem macro CPU suite (`just bench-macro`), accuracy-vs-speed Pareto validation, and future GPU crossover harness.

### Specifications &amp; Algorithms
- **[Crate Specifications](specifications/README.md)** — Caller-first public API contracts, error taxonomies, invariants, and surface exposure mappings for all **17** `kernel/` and `domain/` crates (including [so-infer](specifications/kernel/so-infer.md)) plus surface specifications for [so-r2](specifications/surface/so-r2.md) and [r-statoxide](specifications/surface/r-statoxide.md).
- **[Algorithm Design Notes](algorithms/README.md)** — Mathematical derivations, numerical stability analyses, complexity bounds, and edge-case specifications across all kernel and domain design notes (including [Influence Functions](algorithms/kernel/influence-functions.md)).

---

## Repository Tooling &amp; Policy References

- [Task Runner (`justfile`)](../../justfile) — Cross-platform build, test, lint, rustdoc, oracle, docs-site, and policy recipes (`CARGO_BUILD_JOBS=4`, `RAYON_NUM_THREADS=4`)
- [Policy Configuration](../../tools/policy.toml) — Declarative **21-crate** 3-tier dependency DAG, forbidden crates, heavy-dependency isolation, and workspace hygiene rules
- [Policy Checker](../../tools/check_policy.py) — Automated verification script enforcing `tools/policy.toml`
- [Static Docs Site Builder](../../tools/build_docs_site.py) — Zero-Node pure-Python static site generator and HTML link/OSS-hygiene verifier (`just docs-site` &rarr; `target/docs-site/`)
- [Supply-Chain Policy](../../deny.toml) — `cargo-deny` license (`MIT OR Apache-2.0`), advisory, and banned-crate rules
- [Engineering Guidelines](../../AGENTS.md) — Engineering red lines, delegation protocol, and verification workflow

---

[Back to Documentation Hub](../README.md)
