# ADR-003 — Composable statistical estimates

**Accepted &amp; Implemented (`0.5.0`) · 2026-12-14 · Updated 2026-12-16 through Phase 5 &amp; Companion R Phase 4C Parity**

[First task](../architecture/autoinference-start.md) · [Implementation plan](../architecture/autoinference-plan.md) · [Proposed API](../specifications/kernel/so-infer.md) · [Derivation and reference data](../algorithms/kernel/influence-functions.md)

## Context

Two regressions on the same people yield two coefficient estimates and two standard errors. The uncertainty of their difference also depends on the covariance between them. A pair of summary tables discards the information needed to recover it. A denominator estimated from a subgroup introduces another covariance term.

The existing [regression sandwich](../../../crates/so-reg/src/vcov.rs) has per-row scores and a sensitivity matrix. [DiD](../../../crates/so-panel/src/did.rs) stores unit-level influence functions. [DML](../../../crates/so-causal/src/doubleml.rs) stores orthogonal scores and repetition summaries. These have different signs, scales and sampling units. [so-autodiff](../../../crates/so-autodiff/src/graph.rs) can differentiate a scalar expression given its inputs. Each statistical procedure still has to justify the sampling variation of those inputs.

## Decision

Adopt **Estimate** as the composable result of a supported statistical procedure. A scalar estimate contains a value, a sampling context, a description of the fitted rows and its signed, already scaled contribution per unit. Preserve these through arithmetic. Choose the variance design at `infer()`. Provide `explain()` to inspect the calculation and its assumptions.

Fit eagerly and propagate one contribution vector directly through each arithmetic operation. The caller can write `(b - a) / m` without assembling a joint covariance matrix or differentiating the ratio. Keep the support and denominator checks needed by subsequent inference. Reject unrelated sources. Defer graph compilation until profiling shows that repeated vector operations justify it.

Propose a kernel crate `so-infer`. The arrows below mean “depends on”.

```text
statoxide / so-py / companion R  →  so-stats, so-reg, so-infer
so-stats                         →  so-infer
so-reg                           →  so-infer
so-infer                         →  so-core, so-linalg, so-special
```

These are the relevant edges only. Each domain owns its estimators. Move shared raw one-way cluster aggregation into a kernel primitive and use it from both inference and regression. Keep model-specific degrees of freedom, leverages and corrections in their existing domains. Keep `so-core` free of workspace dependencies. Preserve the independence of `so-stats` and `so-reg` required by [policy](../../../tools/policy.toml).

The simplest current solution is to export per-fit inputs and compute a sandwich in user code. That duplicates normalization, alignment and interval handling across callers. The two immediate consumers are the mean and OLS producers. A small shared kernel adds one package to maintain. The first implementation spends approximately eight bytes per root row per live numeric contribution vector, plus metadata and temporary storage. This is a storage estimate. Measure actual retained and peak memory before optimizing. Exercise the public contract with the [exact and shuffled tests](../architecture/autoinference-start.md) and keep the storage private so a streamed implementation can replace it.

`so-infer` is implemented and verified in `0.5.0` as the eighth kernel crate and twentieth workspace member across Rust (`statoxide::infer`), Python (`statoxide.infer`, 15th submodule), and companion R (`so$infer` + `so$bayes$posterior_estimate`, `1,580` `testthat` tests). This extends [ADR-001](ADR-001-first-principles-statistical-workspace.md) and [ADR-002](ADR-002-r-surface-and-so-r2-compiler.md). `so-r2 --infer-adapter` optionally emits calls to this protocol, while `so-infer` retains zero dependency on the contributor compiler or its internal IR.

## Alternatives considered and rejected

| Choice | Reason |
| --- | --- |
| Carry a value and a variance only | Distinct joint distributions can have identical marginals. Pairwise subtraction would be ambiguous. |
| Require a dense covariance matrix for every pair of fitted parameters | Enforces quadratic storage even for a scalar query. It also fixes the variance design too early. |
| Differentiate the optimizer's iterations | A parameter gradient alone cannot encode the sampling unit, omitted rows or dependence structure. A model-specific linearization can reuse the fitted factorization. |
| Put the protocol in regression or the umbrella crate | This would force a forbidden sibling edge or duplicate inference in the language bindings. |
| Start with a universal model compiler | First establish that the same protocol works for a mean, a regression and a third-party estimator. This gives an optimizer observable semantics to preserve. |

## Consequences

- Existing `fit_*` results continue to serve model summaries and diagnostics. The new path shares their fit kernels. A summary with no unit information cannot be promoted to an estimate by guessing.
- Retaining one contribution vector per selected scalar costs memory. The first release exposes this cost and sets a benchmark baseline. Later producers can stream projected contributions under the same normalization contract.
- Sample identity is local to one analysis. Equal IDs and row counts cannot establish a relationship between independent contexts. Exported summaries cannot be reattached by position.
- A first-order normal interval requires a regular target and a suitable sampling design. Model selection, weak identification, dependence beyond the specified design and posterior simulation require separate methods. The runtime reports what it assumed and which checks failed.

## Implementation / wave impact

Follow the [delivery gates](../architecture/autoinference-plan.md). Phase 1 (committed in development state; unreleased) covers means, OLS, scalar arithmetic, HC0 and CR0 across Rust, Python (`statoxide.infer`), and companion R (`so$infer`). Revisit this decision if an external estimator needs a private field, a model-specific branch in the kernel, or new statistical code in a binding.

---

## Phase 2 Amendment — Multi-Stage Pullback & Generated Columns (2026-12-16, Rust-First Dev Experiment)

Phase 2 extends composable first-order inference from separate single-stage fits to **multi-stage pipelines** where predictions or residuals from a fitted Stage-1 model enter Stage-2 evaluations (residual means, prediction means, and generated-regressor OLS) on overlapping or disjoint subsets of one shared root sample, without introducing a new crate, general DAG executor, or language bindings yet.

### Engineering Decision Record (`AGENTS.md` 7 Questions)

| # | Question | Decision |
| :---: | :--- | :--- |
| 1 | **Concrete difficulty today** | Treating Stage-1 predictions or residuals as fixed inputs in Stage 2 preserves point estimates while producing wrong HC0/CR0 standard errors (missing cross-stage upstream variance and shared-upstream covariances across downstream branches). |
| 2 | **Simplest solution** | Add a minimal, model-agnostic pullback seam in `so-infer` (`StageIdentity`, `UpstreamPullback`, `GeneratedColumn`, `Rows::same_selection`, `Estimate::from_upstream_pullback`, `Estimate::try_add_upstream`) so `so-reg` (`OlsStage`, `DesignColumn`, `OlsModel::estimate_columns`) and `so-stats` (`mean_generated`, `residual_mean_estimate`, `residual_mean_table`) compose without adding any edge between `so-stats` and `so-reg`. |
| 3 | **Caller work eliminated** | Callers fit Stage 1 once, generate columns on arbitrary same-root selections, pass them to downstream means or regressions, and compose ratios/differences with zero hand-derived cross-stage Jacobians, zero stacked asymmetric bread solves, and zero $N \times N$ matrices. |
| 4 | **Immediate consumers** | `so-reg` (Stage-1 OLS producer and Stage-2 generated-regressor OLS consumer), `so-stats` (Stage-2 prediction-mean and residual-mean consumers), and external Rust consumers implementing `UpstreamPullback` (plus upcoming canonical Bernoulli logit average predictions). |
| 5 | **Time, memory & maintenance cost** | Estimate before measurement: each upstream pullback projects a single $p_1$-vector through the retained Stage-1 factorization in $O(\|F\| p_1)$ flops (no refitting, no $N \times N$ matrix); retained `Estimate` memory after dropping stages remains $8N + 8\lceil N/64\rceil$ bytes per live vector (plus denominators). Measured timings, retained memory, workspace, and peak RSS are recorded separately once Phase 2B benchmarks execute. |
| 6 | **CI references, invariants & failures** | Phase 2A exact rational 8-row residual-mean fixture (exact `Degenerate` full-sample, `[18,9,70,41]` subset, frozen-upstream negative control, 1-fit counter); Phase 2B 96-unit/12-cluster 3-branch generated-regressor fixture vs stacked 10×10 reference and 192 independent weighted refits, exact 3-fit counter, and `UnstableDenominator` precedence on `r - r`. |
| 7 | **Evolution without migration** | Keep `OlsStage` factorization storage, `EstimateInner`, and `GeneratedColumn` fields strictly private so future batch projection, streaming, or multi-stage chaining can evolve internals without changing callers. |

### Scope & Explicit Non-Goals (Phase 2 First Slice)

- **In scope:** Shared root sample, fixed row selections, fixed cluster labels and row ordering, full-column-rank unpenalized OLS in Stage 1 and Stage 2, HC0 and raw one-way CR0, provenance deduplication by `StageIdentity` without dropping numerical paths, and conservative lattice merging of CR0 restrictions across shared upstream branches.
- **Explicitly unsupported (must not be inferred or claimed):** Post-selection inference, weak instruments, causal or IV identification claims from generated-regressor fixtures, different time axes, repeated cross-fitting, independent training sets, and automatic guarantee that a scalar leave-one-cluster-out check covers every arbitrary upstream contrast direction without explicit direction-wise verification.

---

## Phase 2C Amendment — Canonical Bernoulli Logit `UpstreamPullback` & Two-Layer CR0 Contract (2026-12-16)

Phase 2C adds a nonlinear Stage-1 producer (`LogitStage` via `LogitModel::fit_stage` and `LogitModel::fit_stage_formula` in `so-reg`) implementing the existing `so_infer::UpstreamPullback` trait with **zero changes** to `so-infer`, `so-stats`, `so-linalg`, `so-special`, or `OlsModel::estimate_columns`.

### Engineering Decision Record (`AGENTS.md` 7 Questions)

| # | Question | Decision |
| :---: | :--- | :--- |
| 1 | **Concrete difficulty today** | Analysts fitting a binary risk or propensity model (`LogitModel`) and computing subsample average predictions, counterfactual contrasts (`p(t=1) - p(t=0)`, `p(t=1) / p(t=0)`), or Stage-2 regressions on predicted probabilities either freeze Stage-1 $\hat\beta$ (badly misstating HC0/CR0 standard errors and collapsing counterfactual 95% CR0 coverage) or must manually assemble asymmetric stacked M-estimation bread matrices across partial-overlap subsets. |
| 2 | **Simplest solution** | Add `LogitStage` and `LogitModel::{fit_stage, fit_stage_formula}` in `so-reg::stage` backed by a dedicated column-equilibrated, unclamped damped QR-Newton solver (`ColPivQrSolver`, `expit`, `softplus`) and weighted QR pullback (`solve_x_xtx_inv_contrast`), reusing the existing `UpstreamPullback` seam, `StageIdentity`, `StageCr0State`, and `so-stats` / Stage-2 `so-reg` consumers verbatim. |
| 3 | **Caller work eliminated** | Callers fit `LogitStage` once, emit observed or counterfactual `GeneratedColumn` predictions via `predict` / `predict_table`, and compose `mean_generated`, `residual_mean_estimate`, `try_sub`, `try_div`, and `OlsModel::estimate_columns` with zero manual Jacobians, stacked LU solves, or root-ID alignment code. |
| 4 | **Immediate consumers** | `so-stats::mean_generated`, `so-stats::residual_mean_estimate` / `residual_mean_table`, `so-reg::OlsModel::estimate_columns`, `so-infer` arithmetic/HC0/CR0/audit engines, and independent external crates implementing `so_infer::UpstreamPullback`. |
| 5 | **Time, memory & maintenance cost** | Stage-1 fitting runs $O(m_F p_1^2 \cdot n_{\text{iter}})$ QR-Newton steps (~6–9 iterations on interior problems) and retains one weighted `ColPivQrSolver` ($m_F \times p_1$) plus $m_F$ Pearson residuals ($8 m_F$ bytes; `StageCr0State` is `None` whenever all clusters stay below the dynamic weighted leverage threshold). Each pullback runs in $O(m_E p_1 + m_F p_1)$ flops with zero refits and zero $N \times N$ matrices; live `Estimate` memory after dropping stages stays $8N + 8\lceil N/64\rceil$ bytes. |
| 6 | **CI references, invariants & failures** | Exact-dyadic 48-unit/8-cluster multi-branch fixture verified against a 10×10 non-symmetric stacked M-estimation LU solve and 96 independent weighted finite-difference refits across all 384 signed components; training-sample score identity; row-permutation and extreme covariate-rescaling invariance; complete, quasi-complete, and rare-exposure separation (`NumericalInstability`), extreme-outlier non-rejection, collinearity (`SingularMatrix`), iteration exhaustion (`ConvergenceFailure`), non-binary/constant response (`InvalidInput`), pullback underflow (`NumericalInstability`), and two-tier seeded Monte Carlo CR0 coverage tests across Phases 2A, 2B, and 2C. |
| 7 | **Evolution without migration** | Keep equilibration scales, weighted QR factors, Pearson residuals, and `LogitPullback` fields private behind `LogitStage` and `GeneratedColumn` so internal Newton or batch-projection optimizations remain ABI-transparent. |

### Two-Layer One-Way CR0 Scope Boundary for Nonlinear Logit

- **Runtime guarantee (first-order Fisher-linearized leave-one-cluster-out estimability):** `LogitStage` applies `StageCr0State` on the weighted equilibrated Fisher factor $\widetilde{X}_{\text{eq}} = W_F^{1/2} \check{X}_F$ using the certified dynamic QR leverage pre-screen and checks direction-wise membership $D^{-1} g \in \mathrm{row}(\widetilde{X}_{\text{eq},-c})$ on every high-leverage candidate cluster, restricting CR0 (`InsufficientObservations` or `NumericalInstability`) while preserving HC0.
- **Explicit non-goal (combinatorial nonlinear cluster-drop separation):** Because deleting a moderate-leverage cluster ($\ell_c^W \ll 1$) can still induce complete binary outcome separation in nonlinear Logit even while $W_{F_{-c}}^{1/2} X_{F_{-c}}$ retains full column rank, first-order M-estimation CR0 does **not** run $G_F$ leave-one-cluster-out jackknife refits (`CR3`) or feasibility LPs at runtime, nor does raw CR0 include small-*G* normal-approximation corrections. Callers requiring cluster-deletion refit diagnostics must use explicit resampling/jackknife procedures.

---

## Phase 2E Amendment — Rust API Freeze, `statoxide::prelude` & Python `statoxide.infer` Surface (2026-12-16)

Phase 2E freezes the Rust multi-stage inference API, re-exports the 9 Phase 2 symbols in `statoxide::prelude` under existing `infer`, `stats`, and `reg` feature gates (zero identifier collisions), adds zero-cost read-only `same_stage` and `predictor_columns` helpers on `OlsStage` and `LogitStage` while keeping all internal solver/factor/pullback state private, and exposes a zero-math PyO3 binding layer in `statoxide.infer` (`OlsStage`, `LogitStage`, `GeneratedColumn`, `mean_generated`, `residual_mean_values`, and `Sample.{fit_ols, fit_ols_xy, fit_logit, fit_logit_xy, residual_mean, ols_columns}`).

- **Zero duplicated math & GIL-free execution:** All fitting, prediction, residual evaluation, generated-regressor OLS, and inference reductions execute in Rust inside `py.detach`, with `OlsStage`, `LogitStage`, `GeneratedColumn`, and `Estimate` retaining zero Python object references so dropping source DataFrames, `Sample`, and stage handles leaves downstream handles fully functional.
- **Boundary safety:** `so-py` validates `same_selection` on `Sample.residual_mean` and `Sample.ols_columns`, enforces selection-first `where` and counterfactual `predict_table` without response columns, rejects `MaskedArray` / `MaskedConstant` / booleans in numeric slots and raw 2D/1D `ndarray` passed directly as `columns`, maintains exact 3-place AST parity with `statoxide/infer.pyi` (including class members and `__text_signature__`), and verifies multi-stage OLS and Bernoulli Logit pipelines live against R (`stats::lm`, `stats::glm`, `sandwich`) and `statsmodels` (`WLS` / `GLM` case-weight finite differences).

### Phase 3A Amendment — Same-Fit Multi-Contrast Reuse & Profile-Gated Tiled Batch Inference

To eliminate redundant matrix/IRLS factorizations when querying multiple coefficients or linear contrasts $c^\top \hat{\beta}$ on the same fitted stage — while preserving `so-infer`'s strict zero-IR, eager-contribution kernel boundary — Phase 3A extends the existing stage handles (`OlsStage` and `LogitStage`) directly inside `so-reg`:

- **Regime B (Interactive / Post-Hoc Composable Extraction, `Estimate`):** `OlsStage::{estimate_coef, estimate_term, estimate_contrast}` and `LogitStage::{estimate_coef, estimate_term, estimate_contrast}` reuse the retained stage factorization, residuals, and `StageCr0State` with zero refitting (`OlsStage::estimate_coef` achieves 0-ULP bit-exact parity with `OlsModel::estimate` across all four factorization branches via `scaled_div_contrib` and exact two-part center FMA accumulation). `so_infer::Estimate::from_stage_contributions_two_part` separates `stage_label` (`LeafInfo.label`) from `estimate_label` (`Estimate.label`) so `Explanation::leaves` deduplicates shared-stage compositions commutatively regardless of operand order. Under CR0, direct `stage.estimate_contrast(&(c1 - c2))` checks leave-one-cluster-out identifiability directly on $c_1 - c_2$ before lowering, whereas post-hoc `est(c1).try_sub(&est(c2))` conservatively propagates `Cr0Restriction` on opaque `Estimate` handles.
- **Regime A (Known-Upfront Multi-Contrast Batch Inference, `Vec<Inference>`):** `OlsStage::{infer_contrasts, infer_coefs}` and `LogitStage::{infer_contrasts, infer_coefs}` execute row-tiled multi-RHS streaming projections (`ColPivQrSolver::solve_x_xtx_inv_contrasts` on QR/Logit, L2-resident BLAS-3 tiles on Cholesky) directly into overflow/subnormal-safe `OnlineScaledHypot` (`dlassq`) HC0 and `Cr0TileAccumulator` (Neumaier + sparse exact 2176-bit superaccumulator fallback) CR0 reducers, sharing `so_infer::finish_inference_from_se` so status, precision-bound, diagnostic, and error semantics match `Estimate::infer` identically with zero $O(N)$ root allocations and zero inactive-row touches. Naive $p \times p$ squared-meat compression ($\Omega = S^\top S$ or $\Gamma^\top \Gamma$) is explicitly rejected due to dynamic-range underflow/overflow (false `Degenerate`) and quadratic-form cancellation. No multi-output `EstimateBatch` or speculative query planner enters `so-infer`.

---

## Phase 4A Amendment — Cross-Domain `ResamplingPlan`, `TimeAxis` & Paired `BootstrapEstimate` Algebra (2026-12-16)

Phase 4A complements first-order analytical influence-function inference with **nonparametric cross-domain paired resampling** inside `so-infer` (retaining `so-infer` strictly in the `kernel` tier with zero `rayon` dependency, while `so-tsa` adds a clean `domain -> kernel` edge onto `so-infer` without violating sibling independence).

### Engineering Decision Record (`AGENTS.md` 7 Questions)

| # | Question | Decision |
| :---: | :--- | :--- |
| 1 | **Concrete difficulty today** | Existing domain bootstraps (`so-stats::bootstrap_ci`, `so-tsa::bootstrap_ts`) discard sample/plan identity and replicate alignment, `so-reg` lacked pairs/cluster-pairs bootstrap refits, analysts could not pair a `so-stats` subgroup mean with a `so-reg` OLS slope or `so-tsa` lag autocorrelation on the same resampled worlds with valid BCa intervals, and legacy BCa clamped infinite $z_0$ and failed to guard the $1 - \hat{a}(z_0 + z_\alpha) \le 0$ transformation pole. |
| 2 | **Simplest solution** | Add `Sample::{with_time_axis, time_axis}` and a `resample` module in `so-infer` (`TimeBlockKind`, `ResamplingScheme`, nominal-identity `ResamplingPlan`, `BootstrapStatus`, `BootstrapCiMethod`, `BootstrapEstimate`, `BootstrapJointEstimate`, `fill_time_block_indices`, `bca_ci_endpoints`, `collect_bootstrap_outcomes`) consumed directly by Rayon-parallel producers in `so-stats`, `so-reg`, and `so-tsa`. |
| 3 | **Caller work eliminated** | Callers construct one `ResamplingPlan`, pass `&plan` to domain producers across crates, and combine results with `try_add` / `try_sub` / `try_mul` / `try_div` / `try_lincomb` / `try_zip_with` (including exact second-order paired BCa) with zero custom joint callbacks, zero duplicated block-index loops, and zero duplicated BCa implementations. |
| 4 | **Immediate consumers** | `so-stats` (`bootstrap_with_plan`, `bootstrap_subgroup_with_plan`, `bootstrap_mean_with_plan`, shared BCa in `bootstrap_ci`), `so-reg` (`OlsModel::bootstrap_with_plan`), `so-tsa` (shared block kernel in `moving_block_bootstrap` / `circular_block_bootstrap` / `stationary_bootstrap` + `bootstrap_ts_with_plan`), and `statoxide::prelude`. |
| 5 | **Time, memory & maintenance cost** | Lazy counter-keyed `SoRng::replicate_stream` replay uses $O(m)$ bytes per Rayon worker (`4m`–`8m` bytes/thread, keeping peak RSS flat at $m = 10{,}000, B = 2{,}000$ vs `152.6 MiB` for a materialized index schedule); `BootstrapEstimate` retains `8(B + U)` bytes. Existing non-bootstrap paths incur zero runtime or memory overhead. |
| 6 | **CI references, invariants & failures** | Efron–Tibshirani `aircondit` ($n=12$) parity vs R `boot` `norm.ci` and SciPy `BCa` ($\le 10^{-12}$); `law` ($n=15$) 0-ULP paired vs direct-joint ratio BCa; cross-domain subgroup + OLS pairing ($\le 10^{-13}$); unbalanced cluster shift equivariance and WLS-multiplicity vs expanded-row OLS parity ($\le 10^{-12}$); `TimeBlock` cross-domain TS pairing; nominal duplicate `seed=42` rejection; `TimeAxis` missing/scrambled/duplicate/gapped rejection; `TimeBlock` BCa `UnsupportedOperation`; cluster $G = 2$ BCa `InsufficientObservations`; $n = 60$ BCa pole crossing and outside-hull $z_0$ `NumericalInstability`; Fieller zero-crossing `UnstableDenominator`; deterministic smallest $b_{\min}$ singular-OLS failure across 1 vs 4 Rayon threads. |
| 7 | **Evolution without migration** | `ResamplingPlan` wraps an opaque `Arc<ResamplingPlanInner>` and `BootstrapEstimate`/`BootstrapJointEstimate` hide replicate/jackknife storage behind accessor methods, enabling future resampling schemes (e.g., wild/stratified/multi-way cluster or panel block plans) without breaking existing callers. |

---

## Phase 4B Amendment — Composable HAC / Driscoll–Kraay, Joint Posterior Pairing & Structured `EvidenceReport` (2026-12-16)

Phase 4B completes the three-paradigm composable inference architecture in `so-infer` (adding zero new crates and reusing existing workspace `serde` with clean `so-bayes -> so-infer` domain-to-kernel wiring):

1. **Composable 1D HAC & Panel Driscoll–Kraay (`InferenceVcov::{Hac, DriscollKraay}`):** Extends `Sample::with_time_axis` with a cached chronological period index (`sorted_root_order`, `has_duplicates`, `is_regular_distinct_grid`, `period_codes`) and adds power-of-two-equilibrated, Neumaier-compensated 1D HAC and panel Driscoll–Kraay reducers (`FixedLags`, `FixedBandwidth`, `AutoNeweyWest1994`, `AutoAndrews1991`) across arbitrary single-stage, two-stage pullback, subgroup (`where` zero-padded along calendar dates), and ratio `Estimate` compositions, while fixing `QuadraticSpectral` truncation and `andrews_ar1_bandwidth` scale invariance in `so-reg`.
2. **Joint Bayesian Posterior Pairing (`PosteriorDrawPlan` & `PosteriorEstimate`):** Attaches nominal `Arc::ptr_eq` run identity (`PosteriorDrawPlan`) to `so_bayes::InferenceData` (`idata.plan()`, `idata.posterior_estimate(name)`) and moves 1D split $\hat{R}$, FFT Bulk/Tail ESS, basic ESS, MCSE, ETI, and Chen–Shao shortest contiguous HDI into `so-infer` as the single source of truth shared directly by `so-bayes::diagnostics` (eliminating duplicated diagnostic loops across crates). Rejects independently run chains even with identical `(C, D, seed)`, rejects exact-zero ratio draws naming `(chain, draw)`, and marks zero-straddling ratios `PosteriorStatus::UnstableDenominator` (withholding intervals and MCSE while preserving raw draws and `median()`).
3. **Structured Machine-Readable `EvidenceReport` (`schema_version = 1`):** Lazily materializes flat, `serde`-serializable audit reports across `Estimate::evidence` / `Explanation::to_evidence_report`, `BootstrapEstimate::evidence`, and `PosteriorEstimate::evidence` with zero hot-path overhead, strictly disjoint `verified_checks` vs `unverified_assumptions`, strictly finite JSON floats, and zero raw unit-ID, timestamp, contribution, replicate, or draw leakage.

---

## Phase 4C &amp; Phase 5 Amendment — Python Surface Parity, External Kernel-Only Plugin Seam &amp; `so-r2 --infer-adapter` (2026-12-16)

1. **Python `statoxide.infer` Phase 4 Exposure (Phase 4C):** Exposed `Sample` time axes, composable `hac` / `driscoll_kraay` inference, `OlsStage` / `LogitStage` batch `infer_contrasts` / `infer_coefs`, `ResamplingPlan` / `BootstrapEstimate` (backed by `OlsModel::bootstrap_formula_with_plan` and centered two-part `so_stats::bootstrap_subgroup_mean_with_plan`), `InferenceData.posterior_estimate` / `PosteriorEstimate`, and `schema_version = 1` `evidence()` JSON dicts in `so-py` with 3-place AST `.pyi` stub parity (**46/46** Python surface tests).
2. **External Kernel-Only Plugin Seam (`Rows::validate_regular_time_axis`, Phase 5A):** Closed the final visibility gap for third-party Rust crates outside `so-dev` by exposing zero-allocation `Rows::validate_regular_time_axis(&self) -> SoResult<u64>` (`i128` step differences up to `u64::MAX`, zero raw timestamp leakage) and deduplicating `ResamplingPlan::new` onto it. Compiler-enforced two-crate harness [`phase5_external_plugin.rs`](../../../crates/statoxide/tests/phase5_external_plugin.rs) compiles standalone `ext_poisson_plugin` via `rustc --crate-type rlib` linked **strictly** against `{so_core, so_linalg, so_special, so_infer}` and composes its `PoissonStage` verbatim with `so-stats` and `so-reg` across `HC0`, `CR0`, `HAC`, `DriscollKraay`, paired BCa bootstrap, Laplace `PosteriorEstimate`, and `EvidenceReport` with **0** domain-crate modifications.
3. **Opt-In `so-r2 --infer-adapter` Bridge (Phase 5A):** Extended `so_r2::CodegenConfig` with opt-in `emit_infer_adapter` (`--infer-adapter`) and `infer_obs_params` (`--infer-obs-param <name>`) with zero new production dependencies on `so-r2`: Path A emits `so_infer::Estimate` wrappers *only* when the R estimator explicitly returns observation-level `contributions` (never fabricating influence functions from scalar summaries); Path B emits paired `ResamplingPlan` bootstrap wrappers with centered LOO/LOCO `jackknife_deltas`; unsupported targets emit loud `SoR2Diagnostic` errors. Verified end-to-end against live R `stats::glm(poisson)` and `sandwich::{vcovHC, NeweyWest}`.
4. **Public Verification Corpus (Phase 5B):** Catalogued all ten mathematical and adversarial boundary guarantees (**V1–V10**) alongside reproducible commands in [docs/verification/](../../verification/README.md).

---

## Paired Time-Series &amp; Panel Calendar-Block Resampling Amendment (`BlockBootstrapPlan`, `v0.6.0`)

To enable cross-domain paired time-series and panel block resampling (`enhanced.sharpe - base.sharpe`, `(enhanced.alpha - base.alpha) / (enhanced.turnover - base.turnover)`, volatility and lag-ACF contrasts) without creating a disconnected parallel plan hierarchy:

1. **Single Nominal Plan Hierarchy (`pub type BlockBootstrapPlan = ResamplingPlan`):** Extends `so-infer` with `BlockBootstrapPlan` alias, `ResamplingScheme::PanelTimeBlock(TimeBlockKind)` (Gonçalves 2011; bootstrap counterpart of `InferenceVcov::DriscollKraay`) reusing `ResamplingPlanInner`'s CSR group buffers with frozen stream tags `0x534F_504C_414E_0006..0008`, ergonomic constructors `ResamplingPlan::{moving_block, circular_block, stationary_block, panel_time_block}`, `n_time_periods()`, `TimeBlockKind::domain_tag()`, `draw_time_block_replicate_indices`, and `BootstrapEstimate::with_ratio_check`.
2. **Unconditional BCa Rejection Under Serial Dependence:** Delete-1 IID jackknife acceleration omits long-run autocovariances in the denominator and bi-spectral cross-lag cumulants in the numerator (e.g., on skewed AR(1), $\mathrm{plim}\sqrt{T}\hat{a}_{\text{delete-1}}/(\sqrt{T}a_{\text{true}}) = (1-\rho^2)^{3/2}/(1-\rho^3) \approx 0.3056$ at $\rho=0.9$), while unstudentized plug-in block jackknife BCa remains only first-order accurate and pole-prone. `BootstrapCiMethod::Bca` is unconditionally rejected with `SoError::UnsupportedOperation` on both `TimeBlock` and `PanelTimeBlock` (retaining `Percentile`, `Basic`, `Normal`, and `NormalBiasCorrected`).
3. **Domain Producers, Plateau Guard &amp; Künsch Blocks-of-Blocks ACF:** Adds multiplicity-backed `so_stats::{bootstrap_sd_with_plan, bootstrap_subgroup_sd_with_plan}`, `so_tsa::bootstrap_sharpe_with_plan` (single-pass multiplicity Sharpe with `had_ratio = true`), and `so_tsa::bootstrap_acf_with_plan` using Künsch (1989) / Politis–Romano (1992b) Blocks-of-Blocks lag-tuple weighting on the shared length-*T* plan multiplicities (eliminating the $O(k/L)$ block-stitch bias of naive concatenated `acf(Y^*)`). Every variance, volatility, Sharpe, and ACF routine enforces an $O(T)$ exact `active_min == active_max` constant-plateau check to prevent 1-ULP binary64 rounding residuals from fabricating giant Sharpe ratios or nonzero SDs.
4. **Zero-Duplication Consolidation:** Deduplicates standalone `so_tsa::{moving,circular,stationary}_bootstrap` onto `draw_time_block_replicate_indices` (bit-identical to 1D `ResamplingPlan::time_block`), streams `spa_test` and `model_confidence_set` in $O(T)$ per-thread scratch instead of materializing $O(B \cdot T)$ index matrices, routes `OlsModel::bootstrap_with_plan` for `TimeBlock` and `PanelTimeBlock` through normalized-multiplicity WLS, and removes hand-rolled bootstrap summary code from `so-py/src/tsa.rs`.

---

## Cross-Domain Composable Inference Amendment (`so-causal` DML, `so-panel` HDFE, `so-survival` Cox PH / Andersen–Gill)

Extends first-order `Estimate` production into three additional domain crates (`so-causal`, `so-panel`, and `so-survival` — each adding a clean `domain -> kernel` edge onto `so-infer` with zero `tools/policy.toml` exceptions and zero `EVIDENCE_SCHEMA_VERSION = 1` schema changes):

1. **Kernel Producer Disclosures & Episode-to-Subject Mapping (`so-infer`):** Adds zero-hot-path-cost `Estimate::with_evidence_disclosures(verified_checks, unverified_assumptions)` on internal `LeafRecord` (empty static `Arc<[]>` when unused; keeps public `LeafInfo` unchanged, validates non-empty fields and epistemic code disjointness including against reserved kernel codes, lattice-merges `Withheld > Warning > Passed` on shared `StageIdentity`, and materializes into `Explanation` and `EvidenceReport`), plus `Rows::map_unit_ids_to_local(&self, unit_ids: &[i64]) -> SoResult<Vec<usize>>` for counting-process episode-to-subject aggregation without exposing raw root unit IDs.
2. **Causal DoubleML (`so-causal`):** Adds `DmlPlr::{estimate, estimate_all}` (`PartiallingOut` and asymmetric-LU `IvType`, $p_d \ge 1$) and `DmlIrm::estimate` (`Ate` and `Atte` including the exact $-\frac{D_i}{\hat{p}}\hat{\theta}_{\text{ATTE}}$ orthogonality term) with signed unit contributions $c_i = -(n \hat{J})^{-1}\psi_i$. Automatically groups cross-fitting folds by `rows.cluster_codes()` when the root `Sample` is clustered (Chiang et al. 2022) and rejects any `DmlConfig::clusters` splitting a root cluster (`InvalidInput`), `n_rep != 1` (`UnsupportedOperation`), unclipped out-of-fold propensity violations (`NumericalInstability`), or singular $\hat{J}$ (`SingularMatrix`).
3. **Panel Multi-Way HDFE (`so-panel`):** Adds `PreparedFeOls::{estimate_outcome, estimate_outcome_all}` and `FeOlsModel::{estimate, estimate_formula}` computing $c_{\mathcal{A}, r}^{(j)} = (\tilde{X}_W (\tilde{X}_W^\top \tilde{X}_W)^{-1} e_j)_r \tilde{e}_{W, r}$ directly from `ColPivQrSolver::solve_x_xtx_inv_contrast` (zero $\kappa^2$ normal-equation squaring, 0-ULP weight-scale invariant, amortized across multiple outcomes for exact cross-outcome SUR contrasts under `HC0`, `CR0`, and `DriscollKraay`). Excludes zero-weight and cascading singleton rows via `Rows::select_local_indices`, hard-rejects rank deficiency (`SingularMatrix`), and enforces an $O(n_{\mathcal{A}} p^2)$ dual leave-one-cluster-out `CR0` guard on both $\tilde{X}_W$ and nested-FE-only $\check{X}_W$ (reusing `so_reg::check_design_cr0_estimability`) to catch Conley–Taber single-treated-cluster TWFE designs with zero false positives.
4. **Survival Cox PH & Andersen–Gill (`so-survival`):** Adds `CoxPhModel::{estimate, estimate_all, estimate_formula}` and `CoxTimeVarying::{estimate, estimate_all}` emitting log-hazard-ratio `Estimate`s with exact $O(np)$ Breslow and Efron Lin–Wei score residuals ($\sum_i w_i R_i^{\text{score}} \equiv 0$) solved via equilibrated Cholesky (`c_i = I(beta_hat)^{-1} U_i`) and power-of-two normalized case weights. Rejects `TieMethod::Exact` and `penalizer > 0.0` (`UnsupportedOperation`), non-convergence (`ConvergenceFailure`), collinearity (`SingularMatrix`), monotone / partial separation (`NumericalInstability`), and within-subject overlapping counting-process intervals (`InvalidInput`), while attaching LOCO `CR0` event-risk restrictions lazily.
5. **Python Surface (`statoxide.infer`):** Exposes thin GIL-free wrappers `Sample.{dml_plr, dml_irm, fe_ols, fe_ols_xy, prepare_fe_ols_xy, cox_ph, cox_ph_formula, cox_time_varying}` and `PreparedFeOls.{estimate_outcome, estimate_outcome_all}` with exact `.pyi` stub and `__text_signature__` parity.

---

## `0.9.0` Amendment — AutoInfer 2.0: Joint Multi-Dimensional Inference, Universal Stage Pullbacks &amp; Full-Stack Convergence (2026-12-30)

To make composable inference universal across all 9+ modeling domains and eliminate API separation between everyday model fits and `so-infer` pipelines, `0.9.0` extends `so-infer` along five orthogonal seams (preserving `so-infer` in Tier 1 `kernel`, `#![forbid(unsafe_code)]`, and `no_build_rs`):

1. **Multi-Dimensional Joint Inference (`EstimateVec`):** Accepts $k$ same-root `Estimate` handles and computes the exact $k \times k$ joint variance-covariance matrix (`vcov`), joint Wald test (`joint_wald`), linear contrast vectors, and simultaneous sup-*t* confidence bands (`simultaneous_ci`) directly from existing unit contribution vectors with zero refitting.
2. **Expanded Variance &amp; Pooling Designs:** Adds Cameron–Gelbach–Miller multi-way clustering (`InferenceVcov::TwoWayCluster`), native `SurveyDesign` Taylor linearization and replicate-weight schemes (supporting `so-survey`), and Rubin's Rules pooling (`RubinPool` with Barnard–Rubin DoF and $D_1/D_2/D_3$ tests for `MICE`), allowing any composed expression `(b - a) / m` to switch seamlessly across all frequentist, survey, resampling, multiple-imputation, and Bayesian designs.
3. **Universal Multi-Stage Pullbacks:** Extends `UpstreamPullback` and `ComposablePostStage` beyond `OlsStage`/`LogitStage`/`FeOlsStage` to general `GlmStage`, `FeGlmStage`, `IvStage`, `AftStage`, `CoxStage`, `NlsStage`, `GmmStage`, and a generic `so-autodiff`-backed `MStage` for arbitrary user-defined M-estimators.
4. **Rich Handle &amp; Builder Convergence:** Allows standard model builders/fits across Rust (`Model::builder().sample(&s)`), Python (frozen Rich Handles with read-only Mapping compatibility), and R (`so_*`) to bind optionally to a `Sample` and emit composable `Estimate` / `Stage` handles without switching to a separate API surface.
5. **Cross-Paradigm Robustness Audit (`compare_inference` &amp; `EvidenceReport` v2):** Compares an expression side-by-side across multiple variance/resampling/posterior designs and emits structured discrepancy diagnostics (clustering inflation ratios, BCa skewness asymmetry, unstable-denominator alerts).
