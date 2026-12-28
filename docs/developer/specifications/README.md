# Crate Specifications

Before implementing each crate or vertical domain slice across **Waves 1–5**, contributors authored a **Caller-First Specification** under this directory. Each specification locks the public API surface (both Rust first-class types and Python facade mapping), error taxonomy, numerical invariants, and external oracle test cases before implementation.

---

## Standard Specification Structure

Every crate specification (`<tier>/<crate>.md`) follows a uniform outline:

1. **Scope & Non-Goals** — Exact statistical/numerical scope, explicit exclusions, and tier dependency boundaries.
2. **Public Rust API Contract** — `ModelSpec`, builders, Formula/Array entry points, `FittedResult` traits, and `SoError` variants.
3. **Mathematical & Numerical Invariants** — Identifiability conditions, missing-data policy, conditioning/rank handling, deterministic seeding contract.
4. **Surface Exposure Contract** — Feature gate in `statoxide` and zero-copy binding signature in `so-py` (`py-statoxide/`).
5. **Oracle Verification Plan** — Specific reference datasets, oracle packages (NIST StRD / Python / R / Stata), and tolerance budgets per [Verification & Oracles](../architecture/verification-and-oracles.md).

---

## Specification Registry by Tier

> [!NOTE]
> **21 Workspace Crates + Companion R Surface (`0.8.0`):** All **8** Tier-1 `kernel/` crates (including **`so-infer`**), all **9** Tier-2 `domain/` crates, and all **4** Tier-3 `surface/` crates (`statoxide`, `so-py`, `so-r2` with `26/26` tests incl. `--infer-adapter`, and internal `publish = false` Layer-1 benchmark runner `so-bench` with `161` cases) are verified alongside companion **`EthanNOV56/r-statoxide`** (`0.5.0` on R-universe; `0` Tier-A parity gaps across `672` exports in sibling checkout, `1,580` `testthat` tests, `R CMD check` `0/0/0`). Across the ecosystem, verification totals **944** Rust tests (**84.75%** line coverage), **58/58** Python surface tests (**55.40%** line coverage), **784/784** full-suite live Python/R oracles across **32** files, and **1,580** R `testthat` tests.

### Tier 1 — Kernel (`kernel/`, 8 Crates)

| Crate | Specification | Wave / Track | Status |
| :--- | :--- | :---: | :--- |
| `so-core` | [kernel/so-core.md](kernel/so-core.md) | W1 / A1–A2 | **0.8.0** |
| `so-special` | [kernel/so-special.md](kernel/so-special.md) | W1 / V11, V17 | **0.8.0** |
| `so-linalg` | [kernel/so-linalg.md](kernel/so-linalg.md) | W1 / A3–A4 / ADR-004 | **0.8.0** (`LinearSpan 0.1.6`) |
| `so-autodiff` | [kernel/so-autodiff.md](kernel/so-autodiff.md) | W1 / A4 | **0.8.0** |
| `so-optim` | [kernel/so-optim.md](kernel/so-optim.md) | W1 / V13 / #16, #18 | **0.8.0** |
| `so-dist` | [kernel/so-dist.md](kernel/so-dist.md) | W1 / V11, V17 | **0.8.0** |
| `so-formula` | [kernel/so-formula.md](kernel/so-formula.md) | W1 / A1–A3 | **0.8.0** |
| `so-infer` | [kernel/so-infer.md](kernel/so-infer.md) | ADR-003 / A2 | **0.8.0** |

### Tier 2 — Modeling Domains (`domain/`, 9 Crates)

| Crate | Specification | Wave | Status |
| :--- | :--- | :---: | :--- |
| `so-stats` | [domain/so-stats.md](domain/so-stats.md) | W2 / A1 | **0.8.0** |
| `so-reg` | [domain/so-reg.md](domain/so-reg.md) | W2 / A1–A2 | **0.8.0** |
| `so-panel` | [domain/so-panel.md](domain/so-panel.md) | W3 / A1–A3 | **0.8.0** |
| `so-tsa` | [domain/so-tsa.md](domain/so-tsa.md) | W3 / #18b | **0.8.0** |
| `so-learners` | [domain/so-learners.md](domain/so-learners.md) | W4 / ADR-004 | **0.8.0** (`ArborSum 0.3.0`) |
| `so-causal` | [domain/so-causal.md](domain/so-causal.md) | W4 | **0.8.0** |
| `so-survival` | [domain/so-survival.md](domain/so-survival.md) | W5 / A1–A2 | **0.8.0** |
| `so-multivar` | [domain/so-multivar.md](domain/so-multivar.md) | W5 / A1 | **0.8.0** |
| `so-bayes` | [domain/so-bayes.md](domain/so-bayes.md) | W5 / A4 | **0.8.0** |

### Tier 3 — Surfaces (`surface/`, 4 Workspace Crates + Companion R Package)

| Crate / Package | Surface Specification / Contract Reference | Release / Wave | Status |
| :--- | :--- | :---: | :--- |
| `statoxide` | Feature gates &amp; **1,110**-symbol `prelude` defined across `kernel/*.md`, `domain/*.md`, and [Architecture Overview](../architecture/overview.md) | W1–W5 / A1–A4 | **0.8.0** |
| `so-py` | **685** API symbols (**679/679** submodule `.pyi` Symbol Oracles) across **16** zero-copy submodules (incl. **`statoxide.post`**) + `statoxide.bayes_dsl.Model`, frozen rich handles, Arrow PyCapsule (`to_arviz()`) &amp; sklearn callback bridge defined across `kernel/*.md`, `domain/*.md`, and [Architecture Overview](../architecture/overview.md) | W1–W5 / A1–A4 | **0.8.0** |
| `so-r2` | [surface/so-r2.md](surface/so-r2.md) — Tier-3 independent sibling crate (`crates/so-r2`, `#![forbid(unsafe_code)]`, `no_build_rs`, zero C/C++ build deps): pure-Rust R-to-Rust compiler with zero-annotation `Rscript` tracing, Typed Statistical IR, automatic `so-autodiff` (`ReverseGraph` + `ForwardDual`), opt-in `--infer-adapter` bridge, and R-oracle parity tests (**26/26** tests) | ADR-002 / P5A | **0.8.0** |
| `so-bench` | Internal (`publish = false`) pure-Rust Layer-1 benchmark runner (`crates/so-bench/`, **17/17** non-surface suites, **161** registered cases, **11/11** dual-layout matrix suites) specified in [4-Layer Benchmarks](../roadmap/benchmarks.md) | Benchmarks | **Internal (`0.8.0`)** |
| `r-statoxide` | [surface/r-statoxide.md](surface/r-statoxide.md) — Separate companion R package (`EthanNOV56/r-statoxide`, `savvy` + `{nanoarrow}`, zero-copy column-major matrices &amp; NA validation, `so-formula` single truth; `0` Tier-A parity gaps across `672` exports in sibling checkout, `1,580` `testthat` tests, `R CMD check` `0/0/0`) | ADR-002 / ADR-003 | **0.5.0** on R-universe |

---

[Architecture Overview](../architecture/overview.md) &bull; [ADR-001](../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [ADR-002](../decisions/ADR-002-r-surface-and-so-r2-compiler.md) &bull; [Developer Documentation](../README.md)
