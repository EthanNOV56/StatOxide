# Architecture Decision Records (ADRs)

StatOxide maintains an **append-only** log of Architecture Decision Records documenting significant architectural, numerical, dependency, and API choices.

## Conventions

- **Lifecycle statuses:** `Proposed` → `Accepted` → `Superseded` (or `Rejected`).
- **Immutability:** Once accepted, historical ADRs are never deleted or silently rewritten. Superseding an earlier decision requires adding a new numbered ADR that references and supersedes the prior record.
- **Required sections:** Context, Decision, Alternatives Considered & Rejected, Consequences, and Implementation / Wave Impact.

---

## Index

| ID | Title | Status | Target / Wave | Summary |
| :--- | :--- | :---: | :---: | :--- |
| [ADR-001](ADR-001-first-principles-statistical-workspace.md) | First-Principles Statistical Computing Workspace | Accepted (Shipped `0.4.0`) | Wave 0–5 | Clean-slate reboot; 3-tier 18-crate topology (`kernel` → `domain` → `surface`); Rust first-class + zero-copy `abi3-py311` Python facade; `faer` linalg, `libm` special functions, dual-track optim/AD, pure-Rust nuisance learners, and oracle parity gates. |
| [ADR-002](ADR-002-r-surface-and-so-r2-compiler.md) | Native R Surface (`r-statoxide`) &amp; Pure-Rust R-to-Rust Contributor Compiler (`so-r2`) | Accepted &amp; Implemented | `0.4.0` / `0.5.0` | Polars-style dual-repo R package (`EthanNOV56/r-statoxide`, `savvy` + `{nanoarrow}`, `so-formula` single truth, dual-layer S3 + locked `so$` namespace) and Tier-3 `crates/so-r2` pure-Rust R-to-Rust compiler with zero-annotation `Rscript` tracing, Typed Statistical IR, automatic `so-autodiff` gradient lowering, opt-in `--infer-adapter`, and R-oracle parity tests (`26/26` tests); reserves future `so-capi` (`statoxide.h`). |
| [ADR-003](ADR-003-composable-inference.md) | Composable statistical estimates (`so-infer`) | Accepted &amp; Shipped (`0.5.0`–`0.6.0`) | `0.5.0` / `0.6.0` | Shared nominal `Sample`, `UpstreamPullback` multi-stage propagation, `HC0`/`CR0`/`HAC`/`DriscollKraay`, $O(m)$-scratch paired `ResamplingPlan` &amp; `BlockBootstrapPlan`, joint `PosteriorEstimate`, `EvidenceReport` (`schema_version = 1`), and external kernel-only plugin seam. [Design notes](../architecture/autoinference-start.md) &bull; [Delivery plan](../architecture/autoinference-plan.md). |
| [ADR-004](ADR-004-linearspan.md) | LinearSpan as the linear algebra backend | Accepted &amp; Shipped (`0.7.0`) | `0.7.0` | Delegates dense, sparse, banded, and matrix-equation kernels in `so-linalg` to `LinearSpan 0.1.4` and CART, Honest RF, GRF, and native `f64` HistGBDT in `so-learners` to `ArborSum 0.2.1` (`arborsum-core`, `arborsum-forest`, `arborsum-gbdt`). |
| [ADR-005](ADR-005-typed-weights-and-missing-policy.md) | Typed Observation Weights &amp; Missing-Data Policy Contract | Accepted (Wave A1) | Wave A1 | Hardens `so_core::Weights` (`WeightKind`, exact integer `Frequency`, 0-ULP power-of-two equilibration for `Analytic`/`Sampling`, `FitDiagnostics` counts), defines the `Weights × VcovKind` covariance and refusal matrix, enforces strict `±Inf` and finite-input transform domain guards in `so-formula`, and aligns `so-infer` `Rows` lineage across omission and resampling. |
| [ADR-006](ADR-006-post-estimation-and-model-tables.md) | Post-Estimation Inference (`so-infer::post`) &amp; Multi-Model Tables (`so-core::table`) | Accepted (Wave A2) | Wave A2 | Defines exact `so-autodiff` (`Dual`/`HyperDual`) post-estimation (`predictions`, `comparisons`, `slopes`, nonlinear `hypotheses` + TOST, `datagrid`) with `so-formula` `DualDesignEval`, `Conditional` vs `Unconditional` `so-infer::Estimate` coupling, narrow `TabularFit` / `DifferentiablePredictor` / `ComposablePostStage` traits, and multi-model `ModelTable` (`etable`) with 5 escaped renderers (`Console`, `Markdown`, `Latex`, `Html`, `Typst`). |
| [ADR-007](ADR-007-fixest-hdfe-glm-and-multi-estimation.md) | `fixest` / `pyfixest` Parity: HDFE GLM / PPML / NegBin, Varying Slopes, Multi-Estimation Grammar &amp; Randomization Inference | Accepted (Wave A3) | Wave A3 | Specifies concentrated HDFE-IRLS for `FePoissonModel`/PPML, `FeGlmModel`, and `FeNegBinModel` with 2-stage CGZ (`FeAndReLu`) separation detection, $O(N G + \sum_g K_g)$ 2-core XOR peeling, `HdfeResult::demean_active_with_weights`, continuous varying slopes (`HdfeSlopeSpec`) with exact cross-FE DoF, absorbed-FE `HC2`–`HC4` refusal, multi-estimation `sw`/`csw`/`i()`/`sunab`/`FixestMulti`, and $O(B N)$ FWL `ritest`. |
| [ADR-008](ADR-008-bayes-fisher-walnuts-sparse-laplace.md) | `so-bayes` Algorithmic Leap: Fisher-Divergence Adaptation, Pre-Validated Autodiff GEMV, WALNUTS, MCLMC, Sparse Marginal Laplace &amp; Formula PPL | Accepted (Wave A4) | Wave A4 | Introduces `PrevalidatedMat` zero-rescan autodiff GEMV, score-informed `FisherDiag` and $O(dk)$ `LowRank` mass-matrix adaptation, exact $C^\infty$ randomized-halving WALNUTS (`sample_walnuts`), unadjusted isokinetic MCLMC (`sample_mclmc`, $d \ge 2$ with `MclmcDiagnostics` and `max_eevpd` refusal), zero-alloc flat parameter-major `InferenceData` buffers, plus planned TMB sparse marginal Laplace (`A4b`) and `BayesFormulaModel`/SBC (`A4c`). |

---

[Architecture Overview](../architecture/overview.md) &bull; [Developer Documentation](../README.md)
