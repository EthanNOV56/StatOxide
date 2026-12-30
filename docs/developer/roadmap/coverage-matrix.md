# Ecosystem Coverage &amp; Gap Matrix

> **Baseline &amp; Scope:** This matrix reflects **StatOxide `0.8.1`** &amp; companion **`r-statoxide` `0.8.1`** (`21` workspace crates incl. internal `publish = false` Layer-1 benchmark runner `so-bench`, `54` external Cargo dependencies, `0` `rand` crates, `LinearSpan 0.1.6` + `ArborSum 0.3.0`, `1,110` curated Rust `prelude` symbols, `685` AST-verified API symbols / `679/679` submodule `.pyi` Symbol Oracles across `16` native submodules incl. `statoxide.post` + `statoxide.bayes_dsl.Model`, `944+` Rust tests, `61/61` Python surface tests, `784/784` full-suite live cross-ecosystem oracles across `32` files, `4,522` R `testthat` tests, `17/17` unified pure-Rust Layer-1 benchmark suites covering `161` cases in `crates/so-bench/src/suites/*.rs`, and `17` Python benchmark scripts with `0` failures; companion [`r-statoxide`](https://github.com/EthanNOV56/r-statoxide) `0.8.1` with `0` Tier-A parity gaps across `672` exports). **`0.9.0`** targets the unified pure-CPU **"All of Statistics"** completion (Waves A5 + B + C + AutoInfer 2.0 + 8 Orthodox Statistical Pillars + 3 Foundational Kernel Primitives + `so-r2` 2.0 / WASM Playground + 3-surface ergonomics unification), expanding to 23 crates (`so-survey`, `so-spatial`) once Tracks 2–3 land.
>
> **Automated Audit Contract:** `tools/coverage_report.py` parses the **Workspace Crate Coverage &amp; Benchmark Registry** table below (hard-enforcing Gates 1–5: all 21 crates from [tools/policy.toml](../../../tools/policy.toml) are registered, all 17/17 non-surface suites exist in `crates/so-bench/src/suites/*.rs`, 11/11 matrix-taking crates have dual-layout `RowMajor`+`ColMajor` Rust benches and non-empty `RowMajor` Rust test suites, 100.0% `.pyi` Symbol Oracle coverage holds, 0 self-only-without-rival bench symbols exist, rival-paired PyBench symbol coverage stays at or above its non-regressing floor `>= 150`, per-symbol Rust L1 &amp; Python L2 shrinking ratchets in `tools/bench_coverage_ratchet.json` have 0 new/stale gaps, 0 enum-variant gaps exist in `so-py`, and companion `r-statoxide` has 0 genuine Tier-A gaps when present) and tallies the exact ASCII status tags across the deduplicated domain matrices in Section 3. Run locally via `just coverage-audit` (plus `just sync-oracles`, `just cov-rust`, `just cov-py`, and `just cov-check`).

---

## Automated Coverage &amp; Registry Workflows

| Workflow / Script | Purpose | Default Output |
| :--- | :--- | :--- |
| `just sync-oracles` | Runs `uv --directory benches sync --python 3.12` to synchronize the isolated Python 3.12 oracle &amp; mature-rival environment (`benches/pyproject.toml` + `benches/uv.lock`) | `benches/.venv/` (gitignored) |
| `just coverage-audit` | Runs `python3 tools/coverage_report.py --verify --json target/coverage/ecosystem-coverage.json --markdown target/coverage/ecosystem-coverage.md` to verify 21-crate registry completeness, unified Rust Layer-1 suites, Python benches, 100% `.pyi` Symbol Oracles, 0 enum-variant gaps, and status-tag totals | `target/coverage/ecosystem-coverage.{json,md}` |
| `just cov-rust` | Runs `cargo llvm-cov --workspace --exclude so-py --lcov --output-path target/coverage/rust.lcov` for Rust line/branch coverage (requires `cargo-llvm-cov`) | `target/coverage/rust.lcov` |
| `just cov-py` | Runs `pytest` coverage over `py-statoxide` (requires `pytest-cov`) | `target/coverage/` |
| `just bench` / `just bench-quick` / `just bench-macro` | Executes unified Layer-1 Rust (`crates/so-bench`), quick Rust+Python smoke (`just bench-quick`), and Layer-2 Python (`benches/`) benchmarks via `tools/run_benchmarks.py` (see [4-Layer Benchmark &amp; Accuracy-Oracle Specification](benchmarks.md)) | `target/benches/latest.{json,md}` |

---

## Workspace Crate Coverage & Benchmark Registry

Every workspace crate declared in [tools/policy.toml](../../../tools/policy.toml) is tracked below with its architectural tier, unified Layer-1 Rust benchmark suite (`crates/so-bench/src/suites/*.rs`), Layer-2 Python benchmark coverage (`benches/*.py`), and highest-priority next milestone.

| Crate | Tier | Rust Bench Status | Python Bench Status | Top Next Milestone |
| :--- | :---: | :--- | :--- | :--- |
| `so-core` | `kernel` | `crates/so-bench/src/suites/core.rs` | Indirect (all waves) | Unified `Weights` consumption contract, multi-model `ModelTable`, `OnlineStat` trait |
| `so-special` | `kernel` | `crates/so-bench/src/suites/special.rs` | `benches/bench_wave1_kernel.py`, `benches/bench_rivals_thin_modules.py` | QMC low-discrepancy sequences (Sobol/Halton/LHS + `sobol_indices`), niche special functions |
| `so-linalg` | `kernel` | `crates/so-bench/src/suites/linalg.rs` | `benches/bench_wave1_kernel.py`, `benches/bench_dense_products.py`, `benches/bench_rivals_tier_a_causal_learners_bayes.py`, `benches/bench_rivals_v080_primitives.py`, `benches/bench_rivals_thin_modules.py` | Sparse direct Cholesky (AMD/fill-reducing ordering), $O(N)$ 2-core XOR singleton peeling, chunked QR merge |
| `so-autodiff` | `kernel` | `crates/so-bench/src/suites/autodiff.rs` | Indirect (via `so-bayes`) | Hovland (2024) Bloom-filter sparse Hessian detection + graph coloring, `BatchedComputeBackend` trait |
| `so-optim` | `kernel` | `crates/so-bench/src/suites/optim.rs` | `benches/bench_wave1_kernel.py`, `benches/bench_rivals_tier_a_causal_learners_bayes.py`, `benches/bench_rivals_v080_primitives.py`, `benches/bench_rivals_thin_modules.py` | Smooth nonlinear constrained NLP (SQP/SLSQP/Augmented Lagrangian), shared sparse Laplace helper |
| `so-dist` | `kernel` | `crates/so-bench/src/suites/dist.rs` | `benches/bench_rivals_gaps.py`, `benches/bench_rivals_thin_modules.py` | Generic distribution combinators (`Truncated`/`Censored`/`Mixture`), censored MLE, UNU.RAN &amp; QMC |
| `so-formula` | `kernel` | `crates/so-bench/src/suites/formula.rs` | `benches/bench_rivals_gaps.py`, `benches/bench_rivals_thin_modules.py` | `fixest` multi-est (`sw`/`csw`/`i()`/`sunab`), `mgcv` splines (`tp`/`cc`/`te`/`ti`), `brms` `bf()`, linear constraint parser |
| `so-infer` | `kernel` | `crates/so-bench/src/suites/infer.rs` | `benches/bench_rivals_gaps.py`, `benches/bench_rivals_thin_modules.py` | Model-agnostic `marginaleffects` post-estimation engine, `etable`, survey Taylor/replicates &amp; Rubin's Rules pooling |
| `so-stats` | `domain` | `crates/so-bench/src/suites/stats.rs` | `benches/bench_wave2_stats_reg.py`, `benches/bench_rivals_tier_a_reg_stats.py`, `benches/bench_rivals_gaps.py`, `benches/bench_rivals_v080_primitives.py`, `benches/bench_rivals_thin_modules.py` | Full Conformal (`CV+`/`RAPS`/`EnbPI`/`ACI`/`CPS`), RM/Mixed-ANOVA, ICC/Cronbach, MICE, `OnlineStat` |
| `so-reg` | `domain` | `crates/so-bench/src/suites/reg.rs` | `benches/bench_wave2_stats_reg.py`, `benches/bench_rivals_tier_a_reg_stats.py`, `benches/bench_dense_products.py`, `benches/bench_rivals_v080_primitives.py`, `benches/bench_rivals_thin_modules.py` | `mgcv` GAM (`tp`/`te`/REML/`bam`), `glmmTMB`/`MixedModels.jl` analytic trace gradient + structured cov + ZI/disp, `IsotonicRegression` |
| `so-panel` | `domain` | `crates/so-bench/src/suites/panel.rs` | `benches/bench_wave3_panel_tsa.py`, `benches/bench_rivals_tier_a_panel_tsa.py`, `benches/bench_dense_products.py` | HDFE GLM/PPML (`fepois`/`feglm` + separation check), HC2/HC3-with-FE refusal guard, `ritest`/`did2s`/`lpdid` |
| `so-tsa` | `domain` | `crates/so-bench/src/suites/tsa.rs` | `benches/bench_wave3_panel_tsa.py`, `benches/bench_rivals_tier_a_panel_tsa.py`, `benches/bench_dense_products.py`, `benches/bench_rivals_v080_primitives.py` | Batch `ForecastRunner`, intermittent demand (`Croston`/`TSB`/`ADIDA`), hierarchical reconciliation (`MinTrace`/`PERMBU`), `PELT`/`BOCPD` |
| `so-learners` | `domain` | `crates/so-bench/src/suites/learners.rs` | `benches/bench_wave4.py`, `benches/bench_rivals_tier_a_causal_learners_bayes.py` | `ArborSum` Poisson/Tweedie/Gamma/Cox/AFT losses, Fisher categorical splits, native NaN routing, `interaction_constraints`, exact TreeSHAP |
| `so-causal` | `domain` | `crates/so-bench/src/suites/causal.rs` | `benches/bench_wave4.py`, `benches/bench_rivals_tier_a_causal_learners_bayes.py`, `benches/bench_rivals_gaps.py` | `DmlLplr`/`Plpr`/`Qte`/`Cvar`/`Apos`/`DidMulti`, `PropensityProcessor` isotonic calibration, `PC`/`FCI`/`GES`/`DAGMA` &amp; GCM attribution |
| `so-survival` | `domain` | `crates/so-bench/src/suites/survival.rs` | `benches/bench_wave5.py`, `benches/bench_rivals_tier_a_multivar_surv.py`, `benches/bench_rivals_gaps.py` | Survival ML (`RSF`, Survival HistGBDT, warm-started `Coxnet` path), `MixtureCure`, Shared Frailty, Turnbull NPMLE |
| `so-multivar` | `domain` | `crates/so-bench/src/suites/multivar.rs` | `benches/bench_wave5.py`, `benches/bench_rivals_tier_a_multivar_surv.py`, `benches/bench_rivals_gaps.py`, `benches/bench_rivals_v080_primitives.py` | Ordinal SEM (`WLSMV` + polychoric), SEM FIML (`missing = "ml"`), multidimensional IRT (`mirt`), `MinCovDet`/FastMCD |
| `so-bayes` | `domain` | `crates/so-bench/src/suites/bayes.rs` | `benches/bench_wave5.py`, `benches/bench_rivals_tier_a_causal_learners_bayes.py` | `nuts-rs` Fisher low-rank mass matrix + WALNUTS + MCLMC, TMB sparse Laplace, `Bambi`/`brms` DSL + `to_arviz()`, SBC/`posteriordb` |
| `so-survey` | `domain` | `crates/so-bench/src/suites/survey.rs` | `benches/bench_track2_b2_survey.py` | Multi-stage Taylor (`svyrecvar`), BRR/Fay/JK1/JKn/Rao–Wu replicates, Deville–Särndal calibration, `svy_*` estimators &amp; Fay–Herriot SAE |
| `so-spatial` | `domain` | `crates/so-bench/src/suites/spatial.rs` | Planned (Track 3 Py bindings) | CSR `SpatialWeights`, Ord-similar sparse Cholesky log-det, ESDA (Moran/LISA/Geary/Getis–Ord/Join Counts), SLX/SAR/SDM/SEM/SARAR/KP-GM, GWR/MGWR, Kriging &amp; 2D FEM SPDE Matérn |
| `statoxide` | `surface` | N/A (umbrella re-export) | N/A (Rust umbrella) | Re-export Wave A–D features (`post`, `etable`, `survey`, `spatial`, optional GPU feature gates) |
| `so-py` | `surface` | N/A (PyO3 `abi3` cdylib) | `benches/bench_dense_products.py` + `benches/bench_{wave*,rivals_*}.py` | Rich post-fit result handles (`.summary()`/`.predict()`/`.vcov()`/`.confint()`), full formula coverage, `to_polars()`/`to_arviz()`, DLPack bridge |
| `so-r2` | `surface` | Planned (Wave B) | N/A (Rust CLI compiler) | Expand R-to-Rust lowering for `mgcv`/`survey`/`fixest` idioms and `--infer-adapter` coverage |
| `so-bench` | `surface` | Unified Layer-1 runner (`crates/so-bench/src/main.rs`) | Paired with top-level `benches/` (`pyproject.toml` + `uv.lock`) | Expand hardcore rival workloads (`pyfixest`, `xgboost`, `statsforecast`, `nutpie`, `scikit-survival`) and Layer-3/4 suites |

---

## 1. Executive Coverage Scorecard

### 1.1 Workspace Baseline Metrics (`so-dev`)

| Metric | Verified `so-dev` Baseline |
| :--- | :--- |
| **Workspace topology** | **21 crates** acyclic 3-tier DAG: `kernel` (8) &rarr; `domain` (9) &rarr; `surface` (4 independent siblings incl. internal `so-bench`); `54` external Cargo deps (`0` `rand` crates, `LinearSpan 0.1.6` + `ArborSum 0.3.0`) |
| **Probability distributions (`so-dist`)** | **55 distributions** (33 continuous + 14 discrete + 8 multivariate) + **9 `Bijector` transforms** + **14 AD log-density primitives** |
| **Special functions (`so-special`)** | **58 Rust exported functions** / **154 vectorized Python endpoints** (`statoxide.special`) |
| **Python surface (`so-py`)** | **16 native submodules** (incl. `statoxide.post`) + `statoxide.bayes_dsl.Model` (**679** AST-verified submodule `.pyi` symbols, **685** total incl. `__init__.pyi`); frozen rich handles &amp; zero-copy Arrow PyCapsule (`to_arviz()`) &amp; NumPy views |
| **Companion R surface (`r-statoxide`)** | Companion native R package (`0.8.1` on GitHub Releases &amp; R-universe; `0` Tier-A parity gaps across `672` exports, **4,522 `testthat` tests**, `R CMD check 0/0/0` on Linux/macOS/Windows) |
| **R-to-Rust compiler (`so-r2`)** | Pure-Rust 5-stage compiler (`#![forbid(unsafe_code)]`, `no_build_rs`, zero `libR`), automatic `so-autodiff` lowering + `--infer-adapter` (**26/26** tests) |
| **Verification &amp; benchmark baseline** | **100.0%** `.pyi` Symbol Oracles (`679/679`), **17** Python bench scripts (`16` rival-paired covering `189/679` symbols + `1` self-only regression, `0` self-only without rival), **17/17** unified pure-Rust Layer-1 suites (**161** cases, **11/11** dual-layout matrix crates), **84.75%** Rust / **55.40%** Python line coverage in `0.8.0` |

### 1.2 Deduplicated Status Totals (Section 3 Capability Clusters)

Status tags in Section 3 use six deterministic ASCII tokens wrapped in square brackets:
- `Shipped` — Verified implemented in `so-dev` at parity with or ahead of mature ecosystems.
- `Partial` — Implemented core exists in `so-dev`, with specific algorithmic, boundary, or ergonomics deltas listed explicitly (never re-listing shipped symbols as missing).
- `Gap:P0` — Highest-priority net-new capability blocking core user migration or flagship parity.
- `Gap:P1` — High-ROI adjacent statistical pillar or major domain extension.
- `Gap:P2` — Specialist long-tail capability, streaming combinators, or optional isolated GPU acceleration.
- `Anti-Goal` — Explicitly excluded by [AGENTS.md](../../../AGENTS.md) &sect;1–&sect;5 invariants.

| Status Category | Section 3 Capability Clusters | Notes |
| :--- | ---: | :--- |
| **Shipped** | **19** | Covers the core algorithmic backbone across all 17 kernel &amp; domain crates |
| **Partial** | **13** | Shipped baseline with scoped incremental depth, hardening, or ergonomics deltas |
| **Gap:P0** | **10** | Sparse Cholesky, Bloom sparse Hessian, TMB sparse Laplace, `marginaleffects`, `etable`, HDFE GLM/PPML, batch/intermittent/hierarchical TSA, `brms`/`Bambi` DSL, SBC/`posteriordb`, Complex Survey |
| **Gap:P1** | **12** | Chunked QR, Isotonic/CondLogit, Changepoints (`PELT`/`BOCPD`), Probability Calibration, Causal Discovery/GCM, Survival ML (`RSF`/`Coxnet`), Cure/Frailty/Turnbull, Ordinal SEM/FIML, Flow/GPU MCMC, Gaussian Processes, Spatial Econometrics, Multiple Imputation (`MICE`) |
| **Gap:P2** | **9** | Niche special functions, Smooth constrained SQP, Distribution combinators/QMC/UNU.RAN, Robust cov/DP-GMM, ODE AD/`RxInfer`, Kriging/SPDE, Streaming `OnlineStat`, IRT, Optional GPU backend (`so-gpu-*`) |
| **Anti-Goal** | **8** | Permanently excluded per `AGENTS.md` red lines |
| **Total** | **71** | Deduplicated clusters (Section 4 tracks 9 cross-surface ergonomics dimensions separately without double-counting) |

---

## 2. Deduplication Guardrails (Already Shipped — Do Not Re-File)

To prevent duplicate roadmap items, the following capabilities are **already implemented** in `so-dev`; only the exact delta listed in the rightmost column remains open:

| Commonly Assumed Gap | Ground Truth in `so-dev` | Remaining Net-New Delta Only |
| :--- | :--- | :--- |
| Formula transforms (`poly`, `center`, `scale`, `lag`) | `so-formula` ships `poly` (`PolyState`), `center`, `scale`, `L(...)`, `D(...)`, `bs`, `ns`, `C`, `offset`, `I(...)`, and zero-leakage `FormulaEncoding` | `cc()`, `tp()`, `te()`, `ti()`, `fixest` `sw()`/`csw()`/`i()`/`sunab()`, `brms` `bf()`, `hashed()`, linear constraint string parser |
| Advanced Conformal Prediction | `so-stats` ships `split_conformal_regression`, `cqr_intervals`, `jackknife_plus_intervals`, and `adaptive_prediction_sets` (APS) | `CV+`, `J+aB`, `RAPS`, Mondrian group-conditional, covariate-shift weighted, time-series `EnbPI`/`ACI`, `CPS`, `RCPS` |
| Nonparametric &amp; agreement tests | `so-stats` ships `bws_test`, `brunner_munzel`, `chatterjee_xi`, `somers_d`, `cohens_kappa`, `fleiss_kappa`, two-sample mean/proportion &amp; log-rank power | `barnard_exact`, `boschloo_exact`, `mgc_test`, CMH stratified tables, RM/Mixed-ANOVA + sphericity, ICC/Cronbach/Krippendorff, ANOVA/Poisson power |
| `ArborSum` HistGBDT losses &amp; constraints | `so-learners` ships `GbdtLoss::{Squared, LogLoss, Huber, Quantile}` and `monotone_constraints` in native `f64` | `Poisson`, `Tweedie`, `Gamma`, `L1`, `MultiQuantile`, `Cox`, `AFT` losses; Fisher native categorical splits; native NaN routing; `interaction_constraints`; exact TreeSHAP |
| Cox PH exact ties &amp; censored AFT | `so-survival` ships `TieMethod::{Breslow, Efron, Exact}` (log-space Kalbfleisch–Prentice DP), $L_1$ / $L_2$ penalized Cox, and right-/left-/interval-censored 6-family AFT | Warm-started `Coxnet` regularization path, `RandomSurvivalForest`, Survival HistGBDT, `MixtureCure`, Shared Frailty, Aalen additive hazards, Turnbull NPMLE, survival calibration |
| Volatility, MSTL &amp; DCC-GARCH | `so-tsa` ships `MeanSpec::HAR-X`, `mstl_decompose`, `DccGarch`, and realized measures (RV/BV/BNS/RK) | `APARCH`/`FIGARCH`/`MIDAS`/`Copula-GARCH`, VaR/ES backtests, batch `ForecastRunner`, intermittent demand, hierarchical reconciliation |
| GLMM AGQ &amp; penalized GAM | `so-reg` ships `GlmmModel` (Laplace + `n_agq` adaptive Gauss–Hermite quadrature) and `GamModel` (penalized B-splines) | `mgcv` `tp`/`cc`/`te`/`ti` + REML smoothness + `bam(discrete=true)`; `glmmTMB`/`MixedModels.jl` analytic trace gradients + structured cov + `ziformula`/`dispformula` |

---

## 3. Deduplicated Domain-by-Domain Coverage &amp; Gap Matrices

### 3.1 Tier 1 — Kernel (`kernel`, 8 Crates)

| Crate | Capability Cluster | Status | Shipped Symbols / Exact Delta &amp; Target Placement | Ecosystem References | Authoritative Oracle |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `so-core` | Zero-copy columnar views, typed errors &amp; bit-frozen ChaCha8 RNG | [Shipped] | `ColumnView`/`TableView`, `SoError`/`SoResult`, `SoRng` (RFC-8439 ChaCha8, zero `rand` deps), `MissingPolicy` | `Tables.jl`, Arrow | Internal bit-reproducibility tests |
| `so-core` | Full-stack typed `Weights` semantics | [Partial] | **Shipped:** `Weights` (`Uniform`/`Frequency`/`Analytic`/`Sampling`), `SummaryTable`. **Delta:** Wire typed frequency/analytic/sampling DoF &amp; variance semantics across all domain estimators (currently raw `Option<&[f64]>`). | `statsmodels` (`freq_weights`/`var_weights`), R `survey` | R `stats`/`survey`, Stata `[fw]/[aw]/[pw]` |
| `so-special` | Core special functions, extreme noncentral tails, quadrature &amp; FFT | [Shipped] | 58 Rust / 154 Py endpoints: gamma/beta/erf/Bessel/Lambert $W$, Wright $\omega$, ₁F₁/₂F₁, 3-regime `nct`/`nchisq`/`ncf`, TOMS 708/Temme `betainc`, Gauss–Kronrod, Bluestein FFT | `scipy.special`, Boost.Math, Cephes | `mpmath`, `scipy.special`, Boost |
| `so-special` | Niche special functions &amp; spectral window primitives | [Gap:P2] | Add `voigt_profile`, `spherical_jn`, Lomb–Scargle / multitaper spectral estimation, and IIR/FIR filter primitives (`so-special`/`so-tsa`). | `scipy.special`, `scipy.signal` | `scipy.special`, `scipy.signal` |
| `so-linalg` | Dense equilibrated solvers, HDFE, matrix equations &amp; CSC sparse | [Shipped] | `LinearSpan 0.1.6` isolated; explicit-`Par` `ColPivQrSolver`, `SvdSolver`, `CholeskySolver`, `Equilibrated*`, `PrevalidatedMat`, `dot_gradual`/`gemv_gradual_into`, `HdfeSpec` (2-core XOR peeling &amp; varying slopes), `LowRankPlusDiag`/`LowRankWoodbury`, Lyapunov/Sylvester, Kronecker/Khatri–Rao, Givens QR update, 3-phase `SparseCholesky`/`SparseSelInv`, banded SPD | `LinearSpan`, LAPACK, `scipy.linalg` | LAPACK, NIST StRD |
| `so-linalg` | Sparse direct Cholesky / LDLT with fill-reducing ordering | [Gap:P0] | Add AMD / fill-reducing ordering + sparse direct Cholesky over `SparseCsc` (unlocks TMB sparse Laplace, GMRF/SPDE spatial models, and sparse GLMMs). | SuiteSparse CHOLMOD, `TMB`, `Matrix` (R) | SuiteSparse / R `Matrix` |
| `so-linalg` | Chunked streaming QR merge &amp; optional GPU BLAS-3 hook | [Gap:P1] | Add block-level Householder/QR tree merge (for `mgcv::bam` and condition-number-preserving `OnlineStat` regression) plus optional `DenseLinalgBackend` dispatch hook (`so-linalg`). | `mgcv::bam`, `cuSOLVER`, `FixedEffectModels.jl` | LAPACK `geqrf` |
| `so-autodiff` | Forward `Dual`/`HyperDual`, zero-alloc static reverse graph &amp; HVP | [Shipped] | `Dual`/`HyperDual`, `GraphBuilder` &rarr; `CompiledGraph` (DCE/const-fold), `EvalWorkspace`, `eval_value_and_grad`, `eval_hvp`, `eval_hessian`, reverse Cholesky pullback, 11 fused statistical nodes | Stan Math, CppAD, `ForwardDiff.jl` | Central finite differences, Stan Math |
| `so-autodiff` | Hovland (2024) Bloom-filter sparse Hessian detection &amp; graph coloring | [Gap:P0] | Layer ~400-LOC Bloom-filter sparsity detection + compressed coloring over existing `eval_hvp` with zero external deps (unlocks TMB sparse Laplace &amp; sparse triangular flows). | `nutpie`, CppAD, `SparseConnectivityTracer.jl` | Exact dense Hessian |
| `so-autodiff` | Device-resident `BatchedComputeBackend` trait | [Partial] | **Shipped:** Scalar host `ComputeBackend` + `CpuBackend` (not yet wired into `so-bayes`). **Delta:** Add device-resident `[B, d]` `BatchedComputeBackend` (`compile`, `eval_batch_value_and_grad`, `axpy_batch`, `dot_batch`) and wire into `CompiledBayesModel`. | `nuts-rs::Math`, BlackJAX `vmap` | Single-point CPU `CompiledGraph` |
| `so-optim` | 1D solvers, L-BFGS-B, Trust-NCG, LM, IRLS, ElasticNet CD &amp; Mehrotra IPM | [Shipped] | `brent_*`, `nelder_mead`/`powell`, `minimize_lbfgs[_b]`, `minimize_trust_region_ncg`, `levenberg_marquardt`, `solve_irls`, Gram ElasticNet CD, FISTA, Mehrotra IPM `solve_lp`/`solve_qp`/`solve_quantile_lp` | `scipy.optimize`, `glmnet`, `Clarabel` | `scipy.optimize`, R `quantreg` |
| `so-optim` | Smooth nonlinear equality/inequality constrained optimization (SQP/SLSQP) | [Gap:P2] | Add general smooth constrained NLP (SLSQP / SQP / Augmented Lagrangian) supporting constrained SEM, moment constraints, and continuous `DAGMA` (`so-optim`). | `scipy.optimize` (`SLSQP`/`trust-constr`), `NLopt` | `scipy.optimize`, `NLopt` |
| `so-dist` | 55 distributions + 9 `Bijector` transforms + 14 AD log-density primitives | [Shipped] | 33 continuous + 14 discrete + 8 multivariate distributions, 9 unconstrained `Bijector` Jacobians (`Identity`..`LowerCholeskyPosDiag`), 14 `ad_logprob` primitives | `scipy.stats`, `Distributions.jl`, Stan | `scipy.stats`, `Distributions.jl` |
| `so-dist` | Generic distribution combinators, censored MLE &amp; UNU.RAN / QMC sampling | [Gap:P2] | Add `Truncated<D>`, `Censored<D>`, `Mixture<D>`, `LocationScale<D>`, `SufficientStats`, generic censored `fit()`, UNU.RAN (PINV/TDR/Alias), and QMC (scrambled Sobol/Halton/LHS + `sobol_indices`) (`so-dist`/`so-special`). | `Distributions.jl`, `scipy.stats` (`qmc`/`_unuran`/`CensoredData`) | `scipy.stats.qmc`, `Distributions.jl` |
| `so-formula` | Wilkinson–Rogers grammar, multi-part HDFE/IV/`lme4` &amp; `FormulaEncoding` | [Shipped] | `+`/`-`/`*`/`/`/`:`/`^`/`.`, `I(...)`, `poly`/`bs`/`ns`/`C`/`offset`/`center`/`scale`/`L`/`D`, HDFE `\|`, IV `\| (e ~ z)`, `lme4` `(1 + x \| g)`, 4 contrast schemes, zero-leakage `FormulaEncoding` | `formulaic`, `StatsModels.jl`, R `stats` | R `model.matrix`, `formulaic` |
| `so-formula` | `fixest` multi-est grammar, `mgcv`/`brms` extensions &amp; linear constraint parser | [Partial] | **Shipped:** Core multi-part formulas &amp; B/natural splines. **Delta:** `sw()`/`sw0()`/`csw()`/`csw0()`/`i(var, ref=)`/`sunab()`, `cc()`/`tp()`/`te()`/`ti()`, distributional `bf()` (`sigma ~`/`zi ~`), linear constraint parser (`"x1 - x2 = 0"`), `hashed()`. | `fixest`, `pyfixest`, `mgcv`, `brms`, `formulaic` | R `fixest`/`mgcv`/`brms` |
| `so-infer` | Composable 3-paradigm inference, pullbacks, $O(m)$ resampling &amp; `EvidenceReport` | [Shipped] | `Sample`/`Rows`, `Estimate` + `UpstreamPullback`, `HC0`/`CR0`/`HAC`/`DriscollKraay`, $O(m)$ `ResamplingPlan` &amp; `BlockBootstrapPlan`, `PosteriorDrawPlan`/`PosteriorEstimate`, `EvidenceReport` v1 | `DoubleMLFramework`, R `sandwich`, `ArviZ` | R `sandwich`, `DoubleML`, `ArviZ` |
| `so-infer` | Model-agnostic post-estimation grammar (`marginaleffects`-grade with exact AD) | [Gap:P0] | Add cross-model `predictions()`, `comparisons()`, `slopes()`, `hypotheses()`, and `datagrid()` combining exact `so-autodiff` Jacobians with `UpstreamPullback` (`so-infer::post`). | R `marginaleffects`, `pymarginaleffects`, R `emmeans`, Stata `margins` | R `marginaleffects`, `emmeans` |
| `so-infer` | Multi-model side-by-side publication tables (`etable` / `modelsummary`) | [Gap:P0] | Extend single-model `SummaryTable` into `ModelTable` supporting refit-free `VcovKind` switching and Console / Markdown / LaTeX / HTML / Typst rendering (`so-infer`/`so-core`). | R `fixest::etable`, R `modelsummary`, `pyfixest.etable` | R `fixest`/`modelsummary` |

### 3.2 Tier 2 — Modeling Domains (`domain`, 9 Crates)

#### A. `so-stats` (Classical, Nonparametric, Experimentation &amp; Conformal)

| Capability Cluster | Status | Shipped Symbols / Exact Delta &amp; Target Placement | Ecosystem References | Authoritative Oracle |
| :--- | :---: | :--- | :--- | :--- |
| Descriptive stats, robust scale, correlations, parametric/nonparametric/GoF &amp; multiple testing | [Shipped] | `describe`, `qn_scale`/`sn_scale`/`huber_location`, `pearson`/`spearman`/`kendall`/`dCor`/`hsic`/`chatterjee_xi`/`somers_d`, t/z/F/ANOVA/Welch/Tukey/Games–Howell/Dunnett, Shapiro/JB/AD/KS/CvM/BWS/Brunner–Munzel, MWU/Wilcoxon/KW/Friedman/Fisher/McNemar/Cochran $Q$, 9 multiple-testing + `romano_wolf_stepdown` | `scipy.stats`, `statsmodels.stats`, `pingouin` | R `stats`, `scipy.stats`, NIST StRD |
| Online A/B experimentation, FFT KDE, transforms &amp; meta-analysis | [Shipped] | `cuped_ab_test`, `cupac_lin_ab_test`, `ratio_metric_ab_test`, `msprt_normal`/`stream`, `group_sequential_bounds`, two-sample mean/prop/log-rank power, `Kde1d` (FFT)/`KdeNd`, `meta_analysis` (FE/DL/REML/PM), Box–Cox/Yeo–Johnson | `statsmodels.stats`, `scipy.stats` | `statsmodels`, R `metafor` |
| Full Conformal Prediction suite | [Partial] | **Shipped:** `split_conformal_regression`, `cqr_intervals`, `jackknife_plus_intervals`, `adaptive_prediction_sets` (APS). **Delta:** `CV+`, `J+aB`, `RAPS`, Mondrian group-conditional coverage, covariate-shift weighted conformal, time-series `EnbPI`/`ACI`, Conformal Predictive Systems (`CPS`), and `RCPS` wired to `EvidenceReport`. | `MAPIE`, `crepes` | `MAPIE`, `crepes` |
| Applied statistics breadth (RM/Mixed-ANOVA, reliability, exact 2&times;2, circular, extended power) | [Partial] | **Shipped:** One-way/Welch ANOVA, `cohens_kappa`/`fleiss_kappa`, `tost_ind`, basic power. **Delta:** `rm_anova`/`mixed_anova` + Mauchly sphericity (GG/HF), Shrout–Fleiss ICC(1..3k), `cronbach_alpha`/`krippendorff_alpha`, `barnard_exact`/`boschloo_exact`, `StratifiedTable` (CMH/Breslow–Day), `mgc_test`, circular tests (`circ_rayleigh`/`circ_corrcc`), `Oaxaca–Blinder`, mediation, ANOVA/Poisson/TOST power. | `pingouin`, `scipy.stats`, `statsmodels.stats`, R `psych`/`circular` | R `car`/`psych`/`exact2x2`/`circular`, JASP |

#### B. `so-reg` (Regression, GLM/GEE, Discrete Choice, Mixed Models &amp; GAM)

| Capability Cluster | Status | Shipped Symbols / Exact Delta &amp; Target Placement | Ecosystem References | Authoritative Oracle |
| :--- | :---: | :--- | :--- | :--- |
| Linear models, rolling/recursive OLS, full sandwich VCOVs, CR2 &amp; diagnostics | [Shipped] | `OlsModel`/`WlsModel`/`GlsModel`/`GlsarModel`/`RestrictedLsModel`, `RollingOls`/`RecursiveLs`, HC0–HC4/HAC/1–2-way cluster/DK, `compute_cr2_vcov`, `wild_cluster_bootstrap`, BP/White/GQ/DW/BG/RESET/Chow/nested F/LRT/DFBETAS | `statsmodels`, R `sandwich`/`clubSandwich` | R `stats`/`sandwich`/`clubSandwich`, NIST StRD |
| GLM (9 families &times; 9 links), GEE, BetaReg, discrete/count/Tobit/Heckman, robust &amp; QuantReg | [Shipped] | `GlmModel`, `GeeModel` (4 working corr), `BetaRegModel`, `Logit`/`Probit`/`MultinomialLogit`/`OrderedModel`, `NegBin`/`ZeroInflated`/`Hurdle`/`Tobit`/`HeckmanTwoStep`, `RlmModel`/`MmEstimator`/`theil_sen_1d`, `QuantRegModel` (IPM LP), `Ridge`/`ElasticNet`/`PenalizedLogit`/`DebiasedLasso`, `lowess`/`SmoothingSpline`/`KernelReg` | `statsmodels`, R `MASS`/`betareg`/`quantreg`/`geepack` | R `stats`/`MASS`/`quantreg`, `statsmodels` |
| `mgcv`-grade Generalized Additive Models (`GAM` / `bam`) | [Partial] | **Shipped:** `GamModel` (penalized B-splines). **Delta:** Isotropic thin-plate splines (`tp`), cyclic cubic splines (`cc`), tensor products (`te`/`ti`), outer REML/ML smoothness selection, and discretized chunked-QR `bam(discrete = true)` for $N > 10^6$. | R `mgcv`, `statsmodels.GLMGam` | R `mgcv` |
| `MixedModels.jl` / `glmmTMB`-grade Mixed &amp; Distributional Models (LMM/GLMM/GAMLSS) | [Partial] | **Shipped:** `LmmModel` (profiled Cholesky REML/ML), `GlmmModel` (Laplace + `n_agq` AGQ). **Delta:** Bates–Alday–Kokandakar (2026) blocked-Cholesky analytic trace gradients, structured random-effect covariances (`ar1`/`ou`/`cs`/`toep`/`rr`), `ziformula`/`dispformula`, TMB sparse marginal Laplace, matrix-free LMM sandwich SEs, `rePCA`, and profile likelihoods. | `MixedModels.jl`, R `glmmTMB`, R `lme4`, R `gamlss` | `MixedModels.jl`, R `glmmTMB`/`lme4` |
| Statistical monotone &amp; conditional estimators | [Gap:P1] | Add `IsotonicRegression` (PAVA, also powering probability calibration and DoubleML `PropensityProcessor`), `ConditionalLogit`/`ConditionalPoisson`, `TruncatedPoisson`/`TruncatedNegBin`/`GeneralizedPoisson`, and `BayesianRidge`/`ARDRegression` (`so-reg`). | `scikit-learn`, `statsmodels.discrete` | `scikit-learn`, R `survival::clogit` |

#### C. `so-panel` (Panel Econometrics, HDFE, IV, DiD, Synthetic Control &amp; RDD)

| Capability Cluster | Status | Shipped Symbols / Exact Delta &amp; Target Placement | Ecosystem References | Authoritative Oracle |
| :--- | :---: | :--- | :--- | :--- |
| Linear panel, HDFE OLS, Dynamic GMM, IV systems, staggered DiD, SCM/SDID &amp; RDD | [Shipped] | `FeOlsModel`/`PreparedFeOls`, `RandomEffects`/`FirstDifference`/`Between`/`PooledOls`, `DynamicPanelGmm` (AB/BB + Windmeijer), `hausman`/`pesaran_cd`, `IvModel` (2SLS/LIML/Fuller/GMM/CUE/JIVE/UJIVE + KP/CD/J/AR), `Sur`/`ThreeSls`/`FamaMacBeth`, `CallawaySantAnna`/`SunAbraham`/`BorusyakImputation`/`EventStudy`/`HonestDidSensitivity`, `SyntheticControl`/`SyntheticDid`/`AugmentedSynth`, `RddModel` (CCT) + density test | `linearmodels`, R `fixest`/`did`/`rdrobust`/`synthdid` | R `fixest`/`did`/`rdrobust`, `linearmodels`, Stata `reghdfe` |
| Nonlinear HDFE regression (`fepois` / `feglm` / `fenegbin` + separation check) | [Gap:P0] | Add fused weighted IRLS + preconditioned HDFE CG for PPML-HDFE (`FePoissonModel`), HDFE Logit/Probit/NegBin (`FeGlmModel`/`FeNegBinModel`), and Correia–Guimarães–Zylkin separation detection (`so-panel`). | R `fixest` (`fepois`/`feglm`), `pyfixest`, Stata `ppmlhdfe` | R `fixest`, Stata `ppmlhdfe` |
| HDFE boundary hardening &amp; econometric inference extensions | [Partial] | **Shipped:** `FeOlsModel`, `HdfeSpec` singleton pruning &amp; nested DoF. **Delta:** $O(N)$ 2-core XOR singleton peeling, explicit refusal guard rejecting anti-conservative `HC2`/`HC3` under absorbed FEs, continuous-slope `fe[x]` all-zero-group DoF correction, `ritest`, `wyoung`, Gelbach decomposition, `did2s`/`lpdid`, `IVSystemGMM`. | `FixedEffectModels.jl`, `pyfixest`, `linearmodels` | `FixedEffectModels.jl`, `pyfixest` |

#### D. `so-tsa` (Time Series, State Space, Forecasting, Volatility &amp; Changepoints)

| Capability Cluster | Status | Shipped Symbols / Exact Delta &amp; Target Placement | Ecosystem References | Authoritative Oracle |
| :--- | :---: | :--- | :--- | :--- |
| Unit roots/cointegration, decomposition, state space, single-series ARIMA/ETS/Theta, VAR/VECM/LP &amp; Markov Switching | [Shipped] | ACF/PACF/LB/ARCH-LM/ADF/KPSS/PP/DF-GLS/ZA/VR/EG/BDS/PO/FMOLS/DOLS/CCR, STL/MSTL/HP/BK/CF/Hamilton/Welch, Kalman filter/smoother/DK simulation smoother, `UnobservedComponents`/`DynamicFactor`, `ArimaModel`/`AutoArima`/`EtsModel`/`ThetaModel`, `Var`/`Svar`/`Johansen`/`Vecm`/`LocalProjections`/`MarkovSwitching` | `statsmodels.tsa`, `arch`, R `forecast`/`vars`/`urca` | R `forecast`/`urca`/`vars`, `statsmodels` |
| Single-series volatility (GARCH/DCC/RV) &amp; forecast tests + macro/finance extensions | [Partial] | **Shipped:** `GarchModel` (`Arch`/`Garch`/`Gjr`/`Tarch`/`Egarch` &times; `HAR-X` &times; 4 distributions), `DccGarch`, RV/BV/BNS/RK, block/panel bootstraps, streaming `spa_test`/`model_confidence_set`. **Delta:** `APARCH`/`FIGARCH`/`MIDAS`/`Copula-GARCH`, VaR/ES backtests (Kupiec/Christoffersen/Basel), Politis–White optimal block length, `Diebold–Mariano`/`Clark–West`, `ARDL`/`UECM` bounds tests, `DynamicFactorMQ`. | `arch`, R `rugarch`/`rmgarch`, `statsmodels.tsa` | `arch`, R `rugarch`, OxMetrics |
| High-throughput batch multi-series forecasting, intermittent demand &amp; hierarchical reconciliation | [Gap:P0] | Add Arrow/Polars `(unique_id, ds, y)` Rayon/GPU `ForecastRunner` (with rolling CV &amp; conformal intervals), intermittent demand (`CrostonClassic`/`CrostonSBA`/`TSB`/`ADIDA`/`IMAPA`), `AutoCES`/`TBATS`, and hierarchical reconciliation (`BottomUp`/`TopDown`/`MinTrace`/`ERM`/`PERMBU`) (`so-tsa`). | `statsforecast`, `hierarchicalforecast`, R `fable`, `augurs` | R `forecast`/`fable`, `statsforecast`, M4 |
| Offline &amp; online changepoint detection (`PELT` / `KernelCPD` / `BOCPD`) &amp; DTW | [Gap:P1] | Add exact $O(n)$ `PELT`, `Binseg`, `KernelCPD` (L1/L2/Normal/AR/RBF/Rank), online Adams–MacKay `BOCPD`, and DTW / panel anomaly detection (`so-tsa`). | `ruptures`, `augurs`, R `changepoint`/`bcp` | `ruptures`, R `changepoint` |

#### E. `so-learners` (Pure-Rust Trees, GRF &amp; Statistical ML Primitives)

| Capability Cluster | Status | Shipped Symbols / Exact Delta &amp; Target Placement | Ecosystem References | Authoritative Oracle |
| :--- | :---: | :--- | :--- | :--- |
| Pure-Rust CART/RF, Honest RF, GRF (4 families) &amp; linear/spline learners | [Shipped] | `ArborSum 0.3.0` isolated; `DecisionTree*`, `RandomForest*` (Breiman/Honest), `GrfRegression`/`Quantile`/`Causal`/`IvForest` (orthogonal splits + sparse forest weights + IJ/BLB SEs), `Ridge`/`ElasticNet`/`PenalizedLogit`/`SplineGamLearner` | R `grf`, `scikit-learn` | R `grf`, `scikit-learn` |
| `ArborSum` HistGBDT statistical losses, native categorical/NaN splits &amp; exact TreeSHAP | [Partial] | **Shipped:** `HistGbdtRegressor`/`HistGbdtClassifier` (`Squared`, `LogLoss`, `Huber`, `Quantile`, `monotone_constraints`, bit-reproducible native `f64`). **Delta:** `Poisson`/`Tweedie`/`Gamma`/`L1`/`MultiQuantile`/`Cox`/`AFT` losses + Hessian-weighted quantile sketches, Fisher $O(k \log k)$ native categorical splits, native NaN routing, `interaction_constraints`, `linear_tree`, and exact TreeSHAP (`pred_contrib`/`pred_interactions`). | `LightGBM`, `XGBoost`, `CatBoost`, `scikit-learn` | `LightGBM`, `XGBoost`, `shap` |
| Probability calibration &amp; grouped/temporal model selection | [Gap:P1] | Add Platt sigmoid, isotonic, and temperature-scaling probability calibration (`CalibratedClassifierCV`), calibration curves, `StratifiedGroupKFold`/`TimeSeriesSplit`, and permutation importance (`so-learners`/`so-stats`). | `scikit-learn` | `scikit-learn` |

#### F. `so-causal` (Causal Identification, DoubleML, CATE, Policy &amp; Discovery)

| Capability Cluster | Status | Shipped Symbols / Exact Delta &amp; Target Placement | Ecosystem References | Authoritative Oracle |
| :--- | :---: | :--- | :--- | :--- |
| ADMG identification, observational estimators, DoubleML 8 families, EconML CATE/PolicyTree &amp; refuters | [Shipped] | `CausalGraph` (Backdoor/Frontdoor/IV/Shpitser–Pearl ID), Matching/IPW/AIPW/TMLE/SMD/Crump, `DmlPlr`/`Pliv`/`Irm`/`Iivm`/`Did`/`DidCs`/`Ssm`/`Apo` + sensitivity bounds, `LinearDml`/`SparseLinearDml`/`NonParamDml`/`CausalForestDml`/`Dr`/`S`/`T`/`X`/`R` learners, `blp`/`gates`/`uplift_qini_autoc`, `PolicyTree`, E-value, Cinelli–Hazlett &amp; 5 refuters | `DoubleML`, `EconML`, `DoWhy`, `CausalML` | `DoubleML`, `EconML`, `DoWhy` |
| DoubleML/EconML delta estimators, isotonic propensity calibration &amp; CATE scoring | [Partial] | **Shipped:** Core DML/CATE + `so-infer` bridges. **Delta:** `DmlLplr`, `DmlPlpr` (panel CRE/FD), `DmlQte`/`Pq`/`Lpq`/`Cvar`, `DmlApos`, `DmlDidMulti`, cross-fitted isotonic `PropensityProcessor` + `external_predictions`, `OrthoIV`/`DynamicDml`/`RScorer`, uplift KL/ED/Chi/CTS trees &amp; `DRPolicyForest`. | `doubleml-for-py`, `EconML`, `CausalML` | `DoubleML`, `EconML` |
| Causal discovery (structure learning) &amp; `DoWhy.gcm`-style attribution | [Gap:P1] | Add `PC`/`FCI`/`GES`/`DirectLiNGAM`/`DAGMA` (with mandatory varsortability warnings &amp; CPDAG/PAG SHD), `FisherZ`/`Gsq`/`KCI`/`RCIT` CI tests, and `StructuralCausalModel` anomaly, distributional-shift &amp; intrinsic causal Shapley attribution (`so-causal`). | `causal-learn`, `dagma`, `DoWhy` (`gcm`) | `causal-learn`, `dagma`, Sachs/bnlearn |

#### G. `so-survival` (Survival Analysis, Competing Risks &amp; Survival ML)

| Capability Cluster | Status | Shipped Symbols / Exact Delta &amp; Target Placement | Ecosystem References | Authoritative Oracle |
| :--- | :---: | :--- | :--- | :--- |
| Nonparametric survival, Cox PH/TV, 6-family AFT, Royston–Parmar, competing risks &amp; survival metrics | [Shipped] | `KaplanMeier`/`NelsonAalen`/`FlemingHarrington`, stratified weighted Log-Rank ($G^{\rho,\gamma}$)/trend, `CoxPhModel` (Breslow/Efron/Exact DP ties, strata, $L_1$ / $L_2$ elastic-net, Lin–Wei cluster SEs), `CoxTimeVarying`, `cox_zph_test`, right-/left-/interval-censored 6-family `AftModel`, `RoystonParmarModel`, `AalenJohansen`/`FineGrayModel`, Fenwick C-index, `uno_c_index`, `ipcw_brier_score`/`IBS`/`time_dependent_auc` | `lifelines`, R `survival`/`flexsurv`, `scikit-survival` | R `survival`/`flexsurv`, `lifelines`, `scikit-survival` |
| Survival ML (`RSF`, Survival HistGBDT &amp; warm-started `Coxnet` path) | [Gap:P1] | Add log-rank splitting `RandomSurvivalForest`, Cox/IPCW-LS/AFT `SurvivalHistGbdt`, and warm-started `Coxnet` elastic-net regularization paths (`so-survival` + `so-learners`). | `scikit-survival`, R `glmnet`/`randomForestSRC`/`grf` | `scikit-survival`, R `glmnet` |
| Cure models, shared frailty, Aalen additive hazards, Turnbull NPMLE &amp; calibration | [Gap:P1] | Add `MixtureCure`, Shared Frailty (Gamma/LogNormal), Aalen additive hazards, Turnbull arbitrary interval-censored NPMLE, survival calibration (ICI/E50/E90), and joint longitudinal–survival models (P2) (`so-survival`). | `lifelines`, R `survival`/`flexsurv`/`JMbayes2` | `lifelines`, R `survival`/`flexsurv` |

#### H. `so-multivar` (Multivariate Analysis, SEM, Copulas &amp; EVT)

| Capability Cluster | Status | Shipped Symbols / Exact Delta &amp; Target Placement | Ecosystem References | Authoritative Oracle |
| :--- | :---: | :--- | :--- | :--- |
| Dimensionality reduction, continuous `lavaan` SEM, MANOVA/GMM, shrinkage cov, Vine Copulas &amp; EVT | [Shipped] | `Pca`/`Randomized`/`Probabilistic`/`SparsePca`, `FactorAnalysis` (4 rotations), `Cca`/`FastIca`/`PlsRegression`, `SemModel` (`lavaan` syntax, ML/GLS/ULS/DWLS/SB/MI), Hotelling $T^2$/MANOVA/Box-*M*/Mardia/HZ, LDA/QDA/GMM, `ledoit_wolf_cov` (incl. low-rank &amp; pairwise-NaN)/OAS/EWMA/GLasso, 7-family &amp; Vine Copulas, GEV/GPD/Hill/Pickands/MRL | R `lavaan`/`psych`/`VineCopula`/`extRemes`, `scikit-learn` | R `lavaan`/`psych`, `scikit-learn` |
| Ordinal/categorical SEM (`WLSMV` + polychoric) &amp; FIML (`missing = "ml"`) | [Gap:P1] | Add MAR Full-Information Maximum Likelihood (FIML), polychoric/tetrachoric correlations, and `WLSMV` (DWLS estimates + mean-and-variance-adjusted $\chi^2$ and robust SEs) (`so-multivar`). | R `lavaan` (`estimator = "WLSMV"`, `missing = "ml"`) | R `lavaan` |
| Robust covariance (`MinCovDet`/FastMCD), DP-GMM &amp; NMF/KernelPCA | [Gap:P2] | Add high-breakdown `MinCovDet` (FastMCD), variational Dirichlet-Process GMM (`BayesianGaussianMixture`), `NMF`, and `KernelPCA`/`IncrementalPCA` (`so-multivar`). | `scikit-learn`, R `robustbase` | `scikit-learn`, R `robustbase` |

#### I. `so-bayes` (Probabilistic Programming, MCMC/VI/SMC &amp; Diagnostics)

| Capability Cluster | Status | Shipped Symbols / Exact Delta &amp; Target Placement | Ecosystem References | Authoritative Oracle |
| :--- | :---: | :--- | :--- | :--- |
| `ModelBuilder` PPL, dynamic NUTS/HMC/Slice/MH, ADVI/Pathfinder/SMC &amp; ArviZ diagnostics | [Shipped] | `ModelBuilder` &rarr; `CompiledBayesModel`, `sample_nuts` (dynamic multinomial + dual averaging), `sample_hmc`/`slice`/`metropolis`, `fit_advi` (MF/FR), `fit_pathfinder`, dense `fit_laplace`, `sample_smc`, rank $\hat R$/ESS/MCSE/BFMI/HDI/ETI, `psis_loo`/`waic`/`compare_models`/Savage–Dickey BF, `bayes_dsl` | Stan, PyMC 5, ArviZ | Stan, PyMC, ArviZ |
| `nuts-rs` Fisher-divergence low-rank mass matrix + WALNUTS + MCLMC | [Partial] | **Shipped:** Sample-only Welford mass matrices (`Unit`/`Diagonal`/`Dense`) &amp; standard NUTS (`so-linalg` already ships `LowRankPlusDiag`). **Delta:** Fisher-divergence diagonal &amp; low-rank+diagonal mass matrices, reversible step-halving `WALNUTS`, and microcanonical `MCLMC`. | `nuts-rs`, `nutpie`, BlackJAX | `posteriordb`, `nutpie` BH-FDR tests |
| TMB-grade sparse marginal Laplace approximation | [Gap:P0] | Combine `so-autodiff` Bloom-filter sparse Hessian with `so-linalg` sparse Cholesky for implicit-differentiation sparse marginal Laplace over $10^4\text{–}10^5$ latent variables (`so-bayes` + `so-reg`). | TMB (`adcomp`), `glmmTMB` | TMB / `glmmTMB` / `tmbstan` |
| `brms`/`Bambi` formula-driven Bayesian frontend + streaming trace + `to_arviz()` | [Gap:P0] | Wire `so-formula` into `so-bayes` (weakly informative priors, automatic non-centering, `coords`/`dims`), add columnar Arrow-friendly streaming trace storage, and expose zero-copy `to_arviz()` (`so-bayes` + `so-py`). | `Bambi`, R `brms`, `nutpie` | `Bambi`, `brms`, Stan |
| Bayesian calibration &amp; reference validation suite (SBC + `posteriordb` + LOO-PIT) | [Gap:P0] | Add `sbc_check()` (Talts/Modrák ECDF-diff), `nutpie`-style ESS-adjusted BH-FDR ($q = 0.001$) moment tests, a 15–20 model `posteriordb` validation subset, and `loo_pit()` / K-fold CV (`so-bayes::diagnostics`). | `posteriordb`, `nutpie`, `ArviZ`, R `SBC` | `posteriordb` reference draws |
| Sparse triangular flow preconditioning, compound discrete steps, flow VI &amp; GPU ensemble samplers | [Gap:P1] | Add pure-Rust sparse triangular normalizing-flow adaptation, compound NUTS + discrete Gibbs/enumeration steps, low-rank/IAF/BNAF VI, warp-coherent GPU samplers (`ChEES-HMC`/`MEADS`), Elliptical Slice Sampling, and Nested Sampling (`so-bayes`). | `nutpie`, BlackJAX, NumPyro, PyMC 5 | `posteriordb`, NumPyro/BlackJAX |
| ODE/DAE adjoint AD solvers &amp; conjugate factor-graph message passing | [Gap:P2] | Add `ode_rk45`/`ode_bdf` adjoint AD primitives and conjugate factor-graph variational message passing (`RxInfer.jl`-style) (`so-bayes`/`so-autodiff`). | Stan (`ode_*`), `RxInfer.jl` | Stan, `RxInfer.jl` |

### 3.3 Net-New Cross-Cutting Domains

*(Causal discovery/GCM and changepoint detection are accounted for in `so-causal` and `so-tsa` above to avoid double-counting.)*

| Domain | Capability Cluster | Status | Target Placement &amp; Architectural Rationale | Ecosystem References | Authoritative Oracle |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Complex Survey** | `SurveyDesign`, domain mask, Taylor linearization, replicate weights, calibration &amp; SAE | [Gap:P0] | Start in `so-infer::survey` (or promote to `so-survey` domain crate if $> 3{,}000$ LOC): multi-stage `strata`/PSU/`fpc`/`LonelyPsuPolicy`, zero-weight `subset_domain`, Taylor via `Estimate`, BRR/Fay/JK1/JKn/Rao–Wu via `ResamplingPlan`, Raking/GREG, Fay–Herriot SAE, `svy_*` estimators. | R `survey`, `svy`/`svy-sae`, `samplics`, Stata `svy:` | R `survey` (NHANES/API), Stata `svy:` |
| **Gaussian Processes** | Composable kernel DSL, HSGP, Exact GP, quasiseparable 1D GP &amp; sparse VFE/SVGP | [Gap:P1] | Shared kernel primitives in `so-linalg`/`so-autodiff` with `so-reg::gp` and `so-bayes::gp` (`HSGP` $O(NM)$ into `ModelBuilder`, Exact GP, $O(N)$ state-space 1D GP, sparse VFE/DTC/FITC). | `AbstractGPs.jl`, `PyMC` (`HSGP`), `TinyGP`, `GPJax` | `TinyGP`, `AbstractGPs.jl`, `sklearn` GP |
| **Spatial Econometrics** | CSR spatial weights, ESDA, SAR/SEM/SDM/GM-SARAR &amp; GWR/MGWR | [Gap:P1] | Dedicated `so-spatial` domain crate (kernel-only deps, `#![forbid(unsafe_code)]`): kNN/distance/contiguity weights, Moran/LISA/Geary/Getis–Ord, SAR/SEM/SDM/SARAR (sparse LU / Chebyshev log-det + Anselin LM + LeSage–Pace spillovers), `GWR`/`MGWR`. | `PySAL` (`spreg`/`esda`/`mgwr`), R `spdep`/`spatialreg` | R `spdep`/`spatialreg`, `spreg` (Columbus/NAT) |
| **Geostatistics** | Variograms, Ordinary/Universal/Regression Kriging &amp; SPDE/GMRF Matérn fields | [Gap:P2] | Built in `so-spatial` reusing GP kernel algebra and `so-linalg` sparse Cholesky: Matheron/Cressie–Hawkins variograms, Kriging, spatial field simulation, and SPDE Matérn GMRFs. | `PyKrige`, `GSTools`, R `gstat`/`R-INLA` | R `gstat`, `R-INLA`, `GSTools` |
| **Multiple Imputation** | `MICE`/FCS chained imputation + PMM + Rubin's Rules pooling | [Gap:P1] | Built across `so-stats` + `so-infer` reusing `ArborSum` RF/GBDT and Bayesian linear/logit imputers: PMM Type-1/2, zero-leakage `impute_new_data()`, Barnard–Rubin DoF, and $D_1/D_2/D_3$ pooled tests. | R `mice`, `miceforest`, `statsmodels.MICE` | R `mice`, `miceforest` |
| **Streaming Statistics** | $O(1)$-memory `OnlineStat` combinators &amp; chunked QR streaming regression | [Gap:P2] | `so-core` trait (`fit_one` + associative `merge!`) + `so-stats` `Series`/`Group`/`GroupBy` (Welford/Chan, $P^2$/t-digest) + chunked Householder/Givens QR regression preserving $\kappa(X)$ instead of $\kappa(X)^2$. | `OnlineStats.jl` | `OnlineStats.jl` + batch QR ground truth |
| **Psychometrics (IRT)** | Multidimensional Item Response Theory (1PL–4PL, GRM, GPCM) | [Gap:P2] | Placed in `so-multivar`: EM and MHRM estimation, EAP/MAP latent trait scoring, and Differential Item Functioning (DIF) tests. | R `mirt`, `ltm`, `TAM` | R `mirt` |
| **Clinical Trial Designs** | Exact recursive group-sequential designs, sample-size re-estimation &amp; MAMS | [Partial] | **Shipped:** `group_sequential_bounds` (Lan–DeMets), `msprt_*`, `sample_size_log_rank`, RMST. **Delta:** Exact recursive integration group-sequential power/sample-size engine, blinded/unblinded re-estimation, and MAMS (`so-stats`). | R `gsDesign`, `rpact` | R `gsDesign`, `rpact` |
| **Optional GPU Layer** | Isolated opt-in GPU backend (`so-gpu-core`, `so-gpu-cubecl`, `so-gpu-cuda`) | [Gap:P2] | Keeps existing 20 crates 100% CPU-default and `#![forbid(unsafe_code)]`; adds opt-in `so-gpu-core` (`StrictF64` default), `so-gpu-cubecl` (batched MCMC/SMC/TSA/Wild Bootstrap/FIL), and `so-gpu-cuda` (`cudarc` dynamic `dlopen` for `f64` cuBLAS/cuSOLVER/cuSPARSE). | `CubeCL`, `cudarc`, RAPIDS `cuML`, `FixedEffectModels.jl` | CPU `StrictF64` reference solution |

### 3.4 Explicit Anti-Goals (Per [AGENTS.md](../../../AGENTS.md) &sect;1–&sect;5)

| Excluded Capability / Direction | Status | Architectural Policy Rationale | Recommended StatOxide Path |
| :--- | :---: | :--- | :--- |
| Built-in toy DataFrame / SQL query engine | [Anti-Goal] | `AGENTS.md` &sect;3 ("No toy built-in DataFrame"): never duplicate Polars, DuckDB, Pandas, or R data frames | Zero-copy `ColumnView`/`TableView` + Arrow PyCapsule / `{nanoarrow}` |
| C/C++ ML FFI wrappers (LightGBM / XGBoost / GRF C++) | [Anti-Goal] | `AGENTS.md` &sect;4 ("Pure-Rust nuisance learners"): C/C++ ML FFI breaks pure-Rust &amp; `r-statoxide` packaging | 100% pure-Rust `ArborSum` + optional Python `NuisanceLearner` callback bridge |
| System BLAS/LAPACK (`openblas-src`) or `faer` / `nalgebra` / `statrs` | [Anti-Goal] | `AGENTS.md` &sect;4 heavy-dependency isolation and [tools/policy.toml](../../../tools/policy.toml) bans | Single authoritative `LinearSpan` in `so-linalg`; `libm` isolated in `so-special` |
| General deep-learning framework / neural CATE (`DeepIV`/`DragonNet`/`NBEATS`/`TFT`) | [Anti-Goal] | `AGENTS.md` &sect;1 scope boundary: StatOxide is a statistical computing &amp; inference kernel, not a DL framework | Inject external OOF predictions (`external_predictions`) or exchange GPU buffers via DLPack |
| Built-in plotting / visualization engine | [Anti-Goal] | `AGENTS.md` &sect;3 separation of compute and presentation | Emit tidy Arrow/Polars/ArviZ structures consumed by downstream plotting libraries |
| Silent WebGPU / WGSL `f64 -> f32` downcasting | [Anti-Goal] | `AGENTS.md` &sect;5.1 ("No silent corruption"): WGSL lacks hardware `f64`, corrupting ill-conditioned QR/Cholesky and HMC energy | Default `PrecisionPolicy::StrictF64`; opt-in `MixedF32AccumF64` / `F32Explicit` with `EvidenceReport` disclosure |
| OpenCL GPU backend (`ocl` / `opencl3`) | [Anti-Goal] | Deprecated on macOS with fragmented drivers and high maintenance overhead | Focus on `CubeCL` (pure-Rust multi-vendor) + `cudarc` (runtime-loaded NVIDIA `f64`) |
| Non-statistical generic clustering / manifold bloat (`Birch`, `MeanShift`, `UMAP`, `t-SNE`) | [Anti-Goal] | `AGENTS.md` engineering priority (correctness &gt; usefulness &gt; speed &gt; composability); avoid generic `sklearn` cloning | Focus on models with statistical inference semantics (GMM/DP-GMM, spatial Skater, graphical models) |

---

## 4. Cross-Surface Ergonomics &amp; API Parity Matrix

*(Cross-surface mapping of the 9 ergonomics dimensions; tracked separately from Section 3's 71 kernel/domain capability clusters.)*

| Ergonomics Dimension | Rust (`statoxide`) | Python (`so-py` / `py-statoxide`) | R (`r-statoxide`) | `so-r2` Compiler | Surface Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Post-fit result handles &amp; methods** | Strong typed structs (`OlsResult`, `GlmResult`, etc.) | `infer`/`learners`/`bayes`/`causal` expose classes; `reg`/`panel`/`tsa`/`survival`/`multivar` return flat `dict[str, Any]` without `.summary()`/`.predict()`/`.vcov()`/`.confint()` | Strongest surface: `ExternalPtr` + 49 S3 methods (`print`, `summary`, `coef`, dynamic `vcov`, `confint`, `predict`, `tidy`, `glance`) | Generates strongly typed Rust result structs | Partial (Python P0) |
| **Formula entry-point coverage** | Supported via `so-formula` per domain | Only 5 formula entry points (`fit_ols`, `fit_glm`, `fit_fe_ols`, `fit_iv`, `cox_ph_formula`); ~45+ estimators require raw matrices | Top-level `so_*()` functions accept native R formulas + frozen `FormulaEncoding` | Lowers R formulas to `so-formula` | Partial (Python P0) |
| **Model-agnostic post-estimation (`marginaleffects`)** | GLM/Logit fit-time AME/MEM + `so-infer::infer_contrasts` | Fit-time `compute_ame` flag only; no cross-model `predictions`/`comparisons`/`slopes`/`hypotheses`/`datagrid` | S3 `predict` only; no unified `so_predictions`/`so_slopes` grammar | N/A | Gap (P0) |
| **Multi-model publication tables (`etable`)** | Single-model `SummaryTable` only | Single-model dicts / Bayesian `compare_models` only | Single-model `summary`/`tidy` only | N/A | Gap (P0) |
| **Formula Bayesian DSL (`brms`/`Bambi`) &amp; ArviZ** | `ModelBuilder` + 3 presets | `bayes_dsl.py` context manager; no formula frontend or zero-copy `to_arviz()` | 17 `so$bayes` bindings; no `brms` formula frontend | N/A | Gap (P0) |
| **Full-stack `missing=` &amp; `weights=`** | `MissingPolicy` limited to `so-formula` &amp; selected callers; `Weights` unused in domains | Matrix endpoints reject `NaN`/`Inf` without `missing="omit"`; no typed weight semantics | `na_bridge.rs` validates all 4 R `NA` types; shares kernel weight limits | Generates explicit non-finite guards | Partial (P1) |
| **Zero-copy table &amp; device interop** | `ColumnView` / `TableView` | Arrow PyCapsule + NumPy C/F views; missing `.to_polars()` export &amp; future `__dlpack__` / `__arrow_c_device_array__` | `RealSexp`/`MatRef` + `{nanoarrow}` zero-copy | N/A | Partial (P1/P2) |
| **One-call tidy applied-stats summary (`pingouin`-style)** | Separate `HypothesisTest` structs | Individual dicts without bundled effect size + CI + power + `BF10` | Relies on `{broom}` `tidy()` | N/A | Gap (P1) |
| **R-to-Rust contributor compiler** | 5-stage compiler + `--infer-adapter` + 10-estimator 3-way triangulation | N/A (contributor CLI) | Absorbs reviewed pure-Rust modules into domains | `#![forbid(unsafe_code)]`, zero `libR` | Shipped |

---

## 5. Rival Numerical Pitfalls &amp; Accuracy Advantages Inventory

Documented numerical and statistical pitfalls across mature ecosystems—highlighting where StatOxide already wins or where upcoming waves establish decisive accuracy advantages:

| # | Ecosystem / Component | Observed Pitfall | Root Cause | StatOxide Status / Safeguard |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **`statsmodels.ETSModel`** (M4 Monthly/Quarterly) | Catastrophic forecast explosion (`MASE ~ 1e7`) on multiplicative seasonal series | Unbounded multiplicative state-space optimization and unstable initial states | **Won:** `so-tsa::EtsModel` enforces bounded admissible state-space parameterization. |
| 2 | **`statsmodels` OLS/WLS/GLM** (`pinv` &amp; mutable state) | Precision collapse on unscaled polynomials (NIST `Filip`); repeated `.fit()` mutates prior state | Unscaled SVD `pinv` without column equilibration or explicit rank diagnostics | **Won:** Equilibrated `ColPivQrSolver` clears NIST StRD; immutable fit results. |
| 3 | **`statsmodels.QuantReg`** | Slow convergence or stagnation at extreme quantiles ($\tau \in \{0.01, 0.99\}$) | Default IRLS stalls near boundary vertices | **Won:** `so-optim::solve_quantile_lp` (Portnoy–Koenker bounded-dual Mehrotra IPM), **21&times;** faster. |
| 4 | **`statsmodels.MixedLM`** vs. **`MixedModels.jl`** | Spurious non-convergence on singular boundary variances ($\hat\sigma_u^2 \to 0$) | Generic derivative-free REML optimization without boundary-aware Cholesky parameterization | **Won &amp; expanding:** `LmmModel` is **23&times;** faster; Wave B1 adds Bates–Alday–Kokandakar (2026) analytic trace gradients. |
| 5 | **Absorbed-FE `HC2`/`HC3` &amp; continuous-slope DoF** (`FixedEffectModels.jl` finding) | Computing `HC2`/`HC3` on demeaned residuals yields anti-conservative SEs; all-zero continuous-slope FE groups inflate DoF | Demeaned hat matrix $H_{\tilde X} \neq H_{[X, D]}$ | **Wave A3 guard:** Explicitly refuse `HC2`/`HC3` with absorbed FEs, upgrade to $O(N)$ 2-core XOR peeling, fix zero-group DoF. |
| 6 | **Classic Welford NUTS** vs. **`nuts-rs`** | Noisy covariance estimates and funnel stalls (centered Eight Schools) | Sample-only covariance $\mathrm{Cov}(x)$ ($O(d^3)$ dense) + fixed leapfrog step size | **Wave A4 leap:** Reuse `LowRankPlusDiag` for Fisher low-rank mass matrices + reversible step-halving `WALNUTS`. |
| 7 | **`lme4`** vs. **`glmmTMB` / TMB** | Outer optimization stalls on structured covariances (`ar1`/`toep`/`rr`) or zero-inflated GLMMs | Finite-difference outer gradients amplify Laplace noise | **Wave A4/B1 leap:** Bloom-filter sparse Hessian + sparse Cholesky TMB marginal Laplace with exact implicit gradients. |
| 8 | **`scipy.special` / `statrs`** | Extreme $\nu$ noncentral $t/F/\chi^2$ overflow/cancellation; missing log-space tails in `statrs` | Missing asymptotic/Temme/log-space regimes | **Won:** V11/V17 hardened `so-special` (TOMS 708/Temme, 3-regime `NoncentralF`, `log_ndtr`/`ndtri_exp`). |
| 9 | **`scipy.stats.gaussian_kde` &amp; `bootstrap`** | Exact $O(NM)$ KDE bottleneck; materialized `(B, N)` bootstrap arrays OOM at large $N$ | No FFT binning; non-streaming replicate allocation | **Won:** FFT `Kde1d` (**94&times;** faster); $O(m)$-scratch `ResamplingPlan` (**250.7&times;** lower peak RAM). |
| 10 | **`lifelines`** | Slow large-*N* Cox PH and Python B-tree C-index | Dense Pandas/autograd loops | **Won:** Cox PH **21&times;** faster (with Exact DP ties); Fenwick C-index **51&times;** faster. |
| 11 | **`pymarginaleffects` / R `marginaleffects`** | Step-size sensitivity on extreme scales and $2p$ full `predict()` passes per gradient | Central finite differences for $\partial g(\hat\theta)/\partial\theta$ | **Wave A2 leap:** Exact `so-autodiff` Jacobians + `so-infer::UpstreamPullback`. |
| 12 | **`OnlineStats.jl` (`LinRegBuilder`)** | Streaming OLS accumulates normal equations $X^\top X$, squaring condition number to $\kappa(X)^2$ | Running Gram accumulation | **Wave C4 advantage:** `OnlineStat` ergonomics backed by chunked Householder/Givens QR preserving $\kappa(X)$. |
| 13 | **`DoubleML` / `EconML` propensity extremes &amp; leakage** | Extreme propensities $\hat e(X) \to \{0, 1\}$ blow up AIPW/DR scores; global tuning breaks Neyman orthogonality | Naive clipping shifts estimand; out-of-fold leakage biases SEs | **Wave B4 hardening:** Cross-fitted isotonic `PropensityProcessor`, overlap ESS diagnostics, weak-IV AR CIs. |
| 14 | **Complex survey domain &amp; lonely-PSU traps** | Filtering rows before Taylor/replicate SEs biases variance; single-PSU strata divide by zero | Ignoring random domain sample size and $n_h = 1$ strata | **Wave B2 invariant:** `subset_domain(mask)` zeros out-of-domain weights while preserving full PSU topology + explicit `LonelyPsuPolicy`. |
| 15 | **GPU `f32` GBDT &amp; `NOTEARS`/`DAGMA` varsortability** | Unordered `f32` atomic histograms break reproducibility; unscaled variance drives continuous DAG edges | Hardware float atomics; scale-sensitive continuous DAG objective | **Won / Wave C3 guard:** Bit-reproducible `f64` `ArborSum`; mandatory varsortability diagnostics on `DAGMA`. |
| 16 | **Consumer GPU implicit `f32`** | Metal/WGSL lack hardware `f64`; consumer FP64 runs at 1/64 speed—silent downcasting corrupts ill-conditioned solves | Graphics/AI-focused GPU ALUs | **Wave D red line:** Default `PrecisionPolicy::StrictF64`; opt-in `MixedF32AccumF64` requires FP64 residual verification. |

---

## Related Documentation

- [Master Roadmap &amp; GPU Architecture Blueprint (v0.7 &rarr; v1.0+)](README.md)
- [4-Layer Benchmark &amp; Accuracy-Oracle Specification](benchmarks.md)
- [Architecture Overview](../architecture/overview.md)
- [Verification &amp; Oracle Parity Framework](../architecture/verification-and-oracles.md)
- [Policy Configuration (`tools/policy.toml`)](../../../tools/policy.toml)
- [Developer Documentation](../README.md)
