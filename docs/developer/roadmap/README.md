# StatOxide Master Roadmap &amp; GPU Architecture Blueprint (v0.8.1 &rarr; v1.0+)

> **North-Star Vision:** Make StatOxide the most comprehensive (**"All of Statistics"**), numerically trustworthy, fastest (approaching physical hardware limits), and most ergonomic open-source foundation for statistical computing—spanning pure-Rust CPU execution and a future opt-in GPU backend—with a single zero-copy mathematical source of truth shared across Rust (`statoxide`), Python (`so-py`), R ([`r-statoxide`](https://github.com/EthanNOV56/r-statoxide)), and the pure-Rust R-to-Rust compiler (`so-r2`).
>
> **Baseline &amp; Deduplication Notice:** This roadmap is anchored strictly to **StatOxide `0.8.1`** &amp; companion **`r-statoxide` `0.8.1`** (`21` workspace crates incl. internal `so-bench`, `54` external Cargo dependencies, `0` `rand` crates, `LinearSpan 0.1.6` + `ArborSum 0.3.0`, `1,110` curated Rust `prelude` symbols, `685` API / `679/679` submodule `.pyi` Symbol Oracles across `16` native submodules incl. `statoxide.post` + `statoxide.bayes_dsl.Model`, `944+` Rust tests, `61/61` Python surface tests, `784/784` live external oracles across `32` files, `17/17` unified pure-Rust Layer-1 benchmark suites covering `161` cases, `17` Python benchmark scripts with `0` failures, and `4,522/4,522` R `testthat` tests with `0` Tier-A parity gaps). **Wave A1–A4 (`ADR-005`–`ADR-008`) and `0.8.1` Roofline performance optimizations shipped**; **`0.9.0` is locked as the unified pure-CPU "All of Statistics" release** (developed via internal vertical slices and released once mature), **`1.0.0`** freezes SemVer + ships `so-capi` &amp; `R-multiverse`, and **Wave D** opt-in GPU stays `1.1+`.

**Companion Planning Documents:**
- **[Ecosystem Coverage &amp; Gap Matrix](coverage-matrix.md)** — Machine-parseable 21-crate benchmark registry, deduplicated capability matrices, cross-surface ergonomics matrix, and rival numerical pitfalls inventory.
- **[4-Layer Benchmark &amp; Accuracy-Oracle Specification](benchmarks.md)** — Pure-Rust Layer-1 microbenchmarks, cross-ecosystem macro CPU suite, accuracy-vs-speed Pareto validation, and future GPU crossover harness.

---

## 1. Strategic Positioning &amp; Architectural Moats

### 1.1 Established Moats (Ground Truth — Do Not Rebuild)

| Moat Dimension | Verified `so-dev` Baseline (Targeting Next Release) | Structural Advantage Over Mature Ecosystems |
| :--- | :--- | :--- |
| **1. Composable Three-Paradigm Inference (`so-infer`, [ADR-003](../decisions/ADR-003-composable-inference.md))** | `Sample`, `Rows`, `Estimate`, single- and multi-stage `UpstreamPullback` score propagation, $O(m)$-scratch paired `ResamplingPlan` (**250.7&times;** lower peak RAM than materialized SciPy bootstrap), `BlockBootstrapPlan` (`TimeBlock` &amp; Gonçalves `PanelTimeBlock` with explicit BCa rejection under serial dependence), nominal `PosteriorDrawPlan`/`PosteriorEstimate`, and `EvidenceReport` (`schema_version = 1`). | Unifies frequentist sandwich/multi-stage pullbacks, paired nonparametric resampling, and joint Bayesian posterior inference under one influence-function algebra; `DoubleMLFramework` and `marginaleffects` each cover only a subset. |
| **2. Numerical Red Lines &amp; Pure-Rust Core Stack** | `so-special` (58 Rust / 154 vectorized Python endpoints, TOMS 708/Temme tails, 3-regime `NoncentralF`), `so-dist` (55 distributions + 9 `Bijector` Jacobians + 14 AD log-density primitives), `so-linalg` (`LinearSpan 0.1.6` equilibrated `ColPivQrSolver`/SVD/2-core-XOR+varying-slope HDFE/`LowRankPlusDiag`/`LowRankWoodbury`/`PrevalidatedMat`/3-phase `SparseCholesky`/`SparseSelInv`/Givens QR), `so-autodiff` (`Dual`/`HyperDual`/`Dual2`, zero-alloc static reverse `CompiledGraph`, `eval_hvp`, Bloom+Powell–Toint sparse Hessian coloring, `eval_third_dir`, fused statistical nodes), `so-optim` (Mehrotra IPM LP/QP/Quantile LP, Woodbury-ADMM QP, log-barrier QP, L-BFGS-B, Trust-NCG, LM, IRLS, Gram ElasticNet CD). | Outperforms `statsmodels` (QuantReg **21&times;**, MixedLM **23&times;**, STL **5.5&times;**, SARIMAX **3.4&times;**), `lifelines` (Cox PH **21&times;**, Fenwick C-index **51&times;**), `scipy` (FFT KDE **94&times;**), and `econml` (CausalForestDML **7.0&times;**) on `Intel Core Ultra 9 285H` (Linux `x86_64`, portable `--release`, symmetric `4T` budget), while avoiding `statsmodels.ETSModel` divergence (`1e7` MASE) and unscaled `pinv` rank collapse. |
| **3. Nine-Domain Cross-Disciplinary Backbone** | Complete foundational coverage across `so-stats`, `so-reg` (OLS/GLM 9 families &times; 9 links/GEE/BetaReg/discrete/Tobit/Heckman/RLM/QuantReg/LMM/GLMM/penalized/P-spline GAM), `so-panel` (HDFE OLS/GLM/PPML/NegBin + CGZ separation + `FixestMulti` + `ritest`/IV 2SLS–CUE/Dynamic Panel GMM/SUR/3SLS/Fama–MacBeth/staggered DiD CS-SA-BJS + HonestDiD/SCM/SDID/ASCM/CCT RDD), `so-tsa` (SARIMAX/AutoARIMA/ETS/Theta/STL/MSTL/Kalman/DFM/VAR/SVAR/VECM/LP/Markov Switching/GARCH-DCC/RV/SPA/MCS/CSCV), `so-learners` (`ArborSum 0.3.0` CART/RF/GRF 4 families/HistGBDT), `so-causal` (ADMG Shpitser–Pearl ID/DoubleML 8 families/EconML CATE/PolicyTree/Refuters), `so-survival` (KM/Cox PH Breslow-Efron-Exact/CoxTV/AFT 6 families/Royston–Parmar/Fine–Gray/Aalen–Johansen/IPCW metrics), `so-multivar` (PCA/FA/ICA/PLS/`lavaan` SEM/Copula/Vine/EVT), and `so-bayes` (NUTS `FisherDiag`/`LowRank`, WALNUTS, MCLMC, HMC/Slice/MH/ADVI/Pathfinder/dense &amp; TMB sparse marginal Laplace/`BayesFormulaModel`/SBC/LOO-PIT/SMC/PSIS-LOO/WAIC/Stacking). | Single zero-C-FFI dependency tree (`54` external crates, `20/21` crates `#![forbid(unsafe_code)]`) serving Rust, Python (`so-py` Arrow PyCapsule), R (`r-statoxide` `savvy` + `{nanoarrow}`), and `so-r2` from one implementation. |

### 1.2 Four Decisive Gaps Blocking Full Ecosystem Replacement

1. **Python Dict-Return &amp; Last-Mile Post-Estimation Gap (Ergonomics):** While `r-statoxide` exposes `ExternalPtr` handles and 49 S3 methods, `so-py` endpoints in `reg`, `panel`, `tsa`, `survival`, and `multivar` still return flat `dict[str, Any]` payloads without post-fit `.summary()`, `.predict(newdata)`, `.vcov("hc3")`, or `.confint()`. Only 5 Python entry points accept formulas directly, `so_core::Weights` is not yet threaded through domain estimators, matrix entry points lack `MissingPolicy`, and the stack lacks a model-agnostic **`marginaleffects`-grade post-estimation grammar** and **`etable`/`modelsummary` multi-model tables**.
2. **Flagship R / Julia / Forecasting Fortresses (Depth &amp; Breadth):** Applied statisticians remain anchored to R, Julia, or specialized forecasting tools for five high-leverage capabilities not yet completed in StatOxide: **`mgcv`-grade GAMs &amp; `glmmTMB`/`MixedModels.jl`-grade high-dimensional GLMMs**, **`survey`-grade complex sampling designs**, **`fixest`-grade HDFE GLM/PPML &amp; multi-estimation syntax**, **`statsforecast`/`hierarchicalforecast`-grade million-series batch forecasting + intermittent demand + reconciliation**, and adjacent domains (**Spatial/MGWR, Gaussian Processes, MICE, Causal Discovery/GCM, and IRT**).
3. **Algorithmic Frontier Gaps in Bayesian Sampling &amp; Pure-Rust GBDT:** `so-bayes` currently uses classic Stan sample-only Welford mass matrices, trailing `nuts-rs`/`nutpie` **Fisher-divergence low-rank mass matrices + WALNUTS + MCLMC** (typically 2&times;–4&times; ESS/sec), lacks **TMB-grade sparse marginal Laplace** and a **`Bambi`/`brms` formula frontend**, and lacks an automated **SBC / `posteriordb` calibration suite**. In `so-learners`, `ArborSum` HistGBDT (`Squared`, `LogLoss`, `Huber`, `Quantile`, `monotone_constraints`) still needs **Poisson/Tweedie/Gamma/Cox/AFT statistical losses, Fisher $O(k \log k)$ native categorical splits, native NaN routing, `interaction_constraints`, and exact TreeSHAP**.
4. **Opt-In Production GPU Path &amp; Multi-Layer Benchmarks:** `so-autodiff::ComputeBackend` currently operates on single-point host slices (`&[f64]`) and is not wired into `so-bayes`; `so-bayes` lacks warp-coherent ensemble GPU samplers (`ChEES-HMC`/`MEADS`/`MCLMC`). On benchmarking, published `0.6.0` shipped with zero Rust `benches/` targets; `so-dev` establishes the first **9 pure-Rust Layer-1 suites (48 cases)** and automated runners, with full cross-ecosystem CPU and future GPU crossover suites planned in Waves A–D.

---

## 2. Multi-Wave Vertical Evolution Roadmap (v0.8.1 &rarr; v1.0+)

> **Locked `0.9.0` "All of Statistics" Delivery Contract:**
> 1. **Single Mature `0.9.0` Pure-CPU Release:** All pure-CPU statistical pillars (**Wave A5 + Wave B + Wave C + 8 Orthodox "All of Statistics" Pillars + 3 Foundational Kernel Primitives + AutoInfer 2.0 + `so-r2` 2.0 &amp; WASM Playground + 3-Surface Ergonomics Unification**) land via self-contained internal vertical commits on `main` (with concentrated `r-statoxide` 0-gap sync right before release), then cut one unified `0.9.0` release. **`1.0.0`** focuses strictly on SemVer API freeze, `so-capi` (`statoxide.h` C99 + Arrow C Data Interface), and `R-multiverse`; **Wave D GPU** remains isolated for `1.1+`.
> 2. **100% External Oracle &amp; Roofline Benchmark Iron Law:** Every public API MUST ship with an independent external oracle (live Python/R mature packages + reproducible 17-digit version-pinned golden fixtures for heavy Julia/PyTorch/JAX runtimes). Every core algorithm targets physical hardware limits under portable `--release` (`0` `unsafe`, zero-alloc hot loops, `linearspan`/`vml`/`fft`/`with_fma`/`with_simd`, 0-ULP Rayon scaling), showcased via 4T/1T external rival benchmarks (filing clean upstream issues on `LinearSpan`/`ArborSum` whenever a lower-level kernel ceiling surfaces; e.g. `LinearSpan#56` `SparseLu`).
> 3. **Workspace &amp; Ergonomics Convergence:** Expand to 23 workspace crates by adding dedicated `#![forbid(unsafe_code)]` Tier-2 domain crates `so-survey` and `so-spatial` (plus a `publish = false` `so-r2` WASM Playground integrated into `statoxide.ethannov56.dev/playground`). Unify Rust `Model::builder()` / `.weights()` / `.missing()` / `.vcov()` / `.fit()` + `TabularFit`/`Predictable`/`PostEstimable` traits and renovate all Python fit/test returns to frozen `Arc` Rich Handles with read-only Mapping compatibility (`res["coef"]`, `.keys()`, `.to_dict()`).

```mermaid
flowchart LR
    W0["v0.8.1 Shipped (21 Crates, Wave A1-A4 + Roofline Perf)"]
    T1["0.9.0 Track 1: Ergonomics Skeleton + AutoInfer 2.0 + linearspan-vml/fft + Wave A5 (ArborSum 0.3.0 / TreeSHAP / SurvGBDT)"]
    T2["0.9.0 Track 2: Wave B1-B4 (GAM/GLMM, so-survey, Batch TSA/Conformal, DML+) + C2 (GP/HSGP) + C3 (Discovery/GCM)"]
    T3["0.9.0 Track 3: Wave C1 (so-spatial + SparseLu) + C4 (MICE/OnlineStat/RSF/Coxnet/WLSMV/IRT) + 3 Kernel Primitives"]
    T4["0.9.0 Track 4: All-of-Statistics 8 Orthodox Pillars (NLS/NLME, Nonlin GMM/EL, High-Dim/Knockoffs, FDA, HMM/Hawkes, DeLong/NMA/MSM, DoE/SPC, BART/GAMLSS/CoDA/MixedLogit/LCA/OT)"]
    T5["0.9.0 Track 5: so-r2 2.0 + WASM Playground + Legacy Py Rich Handle Renovation + r-statoxide 0-Gap Sync + Dual-Platform Roofline Benchmarks"]
    V10["v1.0.0: SemVer API Freeze + so-capi (statoxide.h) + R-multiverse"]
    WD["v1.1+ Wave D (Opt-In GPU): BatchedComputeBackend, so-gpu-core, so-gpu-cubecl, so-gpu-cuda, DLPack"]

    W0 --> T1 --> T2 --> T3 --> T4 --> T5 --> V10 --> WD
```

---

### Wave A — Ergonomics Leap &amp; Highest-ROI Depth Wins (**A1–A4 Shipped in `0.8.0`**; **A5 Planned for `0.9.0+`**)

**Objective:** Eliminate daily friction across Rust and Python surfaces and close the highest-leverage algorithmic gaps against `fixest`, `marginaleffects`, `nutpie`, `Bambi`, and `LightGBM`.

| Vertical Slice | Rust Kernel / Domain Delta | `so-py` &amp; `r-statoxide` Surface Sync | Independent Oracles &amp; Mandatory Benchmarks |
| :--- | :--- | :--- | :--- |
| **A1. Unified Rich Results, `Weights` &amp; `MissingPolicy` End-to-End** *(Shipped `0.8.0`, [ADR-005](../decisions/ADR-005-typed-weights-and-missing-policy.md))* | 1. Define a unified `so_core::Weights` consumption contract (`Frequency`/`Analytic`/`Sampling` DoF and variance semantics) and an internal `FittedModel` capability trait.<br>2. Thread `Weights` and `MissingPolicy` (`Propagate`/`Omit`/`Raise`) across `so-reg`, `so-panel`, `so-tsa`, `so-survival`, and `so-multivar`.<br>3. Extend `so-formula` entry points across the full regression, panel, and survival estimator catalog (`wls`, `gee`, `logit`, `probit`, `mnlogit`, `ordered`, `negbin`, `zip`/`zinb`, `hurdle`, `tobit`, `rlm`, `quantreg`, `lmm`, `glmm`, `gam`, `betareg`, `aft`, `royston_parmar`, `fine_gray`, `did`, `rdd`). | **`so-py`:** Introduce zero-copy Rust-backed rich result classes (`OlsResult`, `GlmResult`, `FeOlsResult`, `CoxResult`, etc.) across `reg`/`panel`/`tsa`/`survival`/`multivar` with `.summary()`, `.predict(newdata)`, `.vcov(kind)`, `.confint(alpha)`, `.residuals()`, `.tidy()`, `.glance()`, `.to_polars()`, and `.to_pandas()`.<br>**`r-statoxide`:** Thread typed `Weights` and `MissingPolicy` into S3 constructors, `vcov()`, and `predict()`. | **Oracles:** R `stats::lm`/`glm` (`weights`, `na.action = na.omit`), `statsmodels` (`freq_weights`/`var_weights`), Stata `[fw]/[aw]/[pw]`.<br>**Bench:** `so-formula` materialization vs. `formulaic` and R `model.matrix` ($N = 100\text{k}, p = 50$). |
| **A2. Model-Agnostic `marginaleffects` Engine + `etable` Multi-Model Tables** *(Shipped `0.8.0`, [ADR-006](../decisions/ADR-006-post-estimation-and-model-tables.md))* | 1. Add a cross-model post-estimation module on top of `so-infer` (`so_infer::post`): `predictions()`/`avg_predictions()`, `comparisons()`/`avg_comparisons()` (differences, ratios, odds ratios, lift, custom transforms), `slopes()`/`avg_slopes()` (AME, MEM, elasticities `eyex`/`eydx`/`dyex`), `hypotheses()` (string parser for linear/nonlinear constraints such as `"b1 = b2"` or `"b1 / b2 = 1"` plus equivalence tests), and `datagrid()` (`mean_or_mode`, `balanced`, `counterfactual`).<br>2. **Structural moat:** Replace finite-difference Jacobians with exact analytical / `so-autodiff` Jacobians composed with `so_infer::UpstreamPullback`—eliminating step-size fragility while supporting multi-stage uncertainty, sandwich VCOVs, paired bootstrap, and posterior draws.<br>3. Extend `so_core::SummaryTable` to multi-model `ModelTable` (`etable`/`modelsummary`) with refit-free `VcovKind` switching and Console / Markdown / LaTeX / HTML / Typst renderers. | **`so-py`:** `statoxide.post` (`predictions`, `comparisons`, `slopes`, `hypotheses`, `datagrid`, `etable`) accepting every rich result handle and Polars/Arrow tables.<br>**`r-statoxide`:** `so_predictions()`, `so_comparisons()`, `so_slopes()`, `so_hypotheses()`, and `so_etable()`. | **Oracles:** R `marginaleffects`, `pymarginaleffects`, R `fixest::etable`, R `emmeans`.<br>**Bench:** $N = 1\text{M}, p = 20$ Logit/OLS `avg_slopes` &amp; `avg_comparisons` vs. `pymarginaleffects` (target **10&times;–50&times;**). |
| **A3. `fixest` / `pyfixest` Parity Leap (HDFE GLM/PPML + Multi-Est + Hardening)** *(Shipped `0.8.0`, [ADR-007](../decisions/ADR-007-fixest-hdfe-glm-and-multi-estimation.md))* | 1. **`so-panel`:** Add `FeGlmModel`, `FePoissonModel` (PPML-HDFE), and `FeNegBinModel` combining weighted IRLS, preconditioned HDFE CG/LSMR, and Correia–Guimarães–Zylkin separation detection (`separation_check`).<br>2. **`so-linalg::hdfe`:** Upgrade singleton pruning to **`FixedEffectModels.jl`-style $O(N)$ 2-core XOR peeling** (`(count, active_xor)` adjacency-free cascade); fix continuous-slope `fe(id)&x` all-zero-group DoF counting; add an **explicit refusal guard rejecting `HC2`/`HC3` under absorbed FEs** (preventing anti-conservative SEs from missing FE leverage).<br>3. **`so-formula` &amp; `so-panel`:** Add multi-estimation grammar (`sw()`, `sw0()`, `csw()`, `csw0()`), multiple LHS (`y1 + y2 ~ ...`), `i(var, ref=...)` event-study interactions, `sunab(cohort, period)`, and shared-demeaning `split=`/`fsplit=`; add `ritest` randomization inference. | **`so-py`:** Top-level `feols()`, `fepois()`, `feglm()`, and `fenegbin()` returning `FixestMulti` containers with `.etable()` and instant `.vcov()` switching.<br>**`r-statoxide`:** `so_feols()`, `so_fepois()`, and `so_feglm()` matching `fixest` semantics. | **Oracles:** R `fixest` (`feols`/`fepois`/`feglm`/`sunab`), `pyfixest`, Stata `ppmlhdfe`/`reghdfe`, `FixedEffectModels.jl`.<br>**Bench:** Full `pyfixest` scaling grid ($N = 1\text{k}\dots 5\text{M}$) + `FixedEffectModels.jl` 10M random graph &amp; 8M hard AKM banded bipartite graph ($400\text{k} \times 50\text{k}$). |
| **A4. `so-bayes` Algorithmic Leap (`nuts-rs` + TMB Sparse Laplace + `Bambi` DSL + SBC)** *(Shipped `0.8.0`, [ADR-008](../decisions/ADR-008-bayes-fisher-walnuts-sparse-laplace.md))* | 1. **Sampler frontier (`so-bayes::mcmc`):** Add `nuts-rs`-grade **Fisher-divergence diagonal and low-rank+diagonal mass matrices** (reusing `so_linalg::LowRankPlusDiag`, combining draws $x$ and gradients $\nabla \ln p(x)$); implement **WALNUTS** (reversible intra-trajectory step-size halving for funnel geometries) and **MCLMC** (microcanonical Langevin MC).<br>2. **TMB-grade sparse marginal Laplace (`so-autodiff` + `so-linalg` + `so-bayes`):** Add Hovland (2024) Bloom-filter sparse Hessian pattern detection + graph coloring over `eval_hvp`; add sparse direct Cholesky with AMD/fill-reducing ordering in `so-linalg::SparseCsc`; expose automatic marginal Laplace with implicit outer gradients for latent vectors $u \in \mathbb{R}^{10^4\text{–}10^5}$.<br>3. **`Bambi`/`brms` formula frontend:** Wire `so-formula` (including `(1 + x \| g)` and `bs()`) into `so-bayes` with automatic weakly informative priors and non-centered parameterization; move trace storage to streaming columnar Arrow-friendly buffers.<br>4. **Calibration suite (`so-bayes::diagnostics`):** Add `sbc_check()` (Talts/Modrák ECDF-diff rank uniformity), `loo_pit()`, and `nutpie`-style ESS-adjusted BH-FDR ($q = 0.001$) moment tests. | **`so-py`:** `statoxide.bayes.Model("y ~ x + (x \| g)", data, family=...)` with zero-copy `InferenceData.to_arviz()` via `arrow_bridge.rs`.<br>**`r-statoxide`:** `so_brm(y ~ x + (x \| g), data, family = ...)` + `{posterior}`-compatible export. | **Oracles:** 15–20 model `posteriordb` reference subset (centered/non-centered Eight Schools, Radon, ARMA, GARCH, GLM, GP), `nutpie`, TMB/`glmmTMB`, `Bambi`.<br>**Bench:** `so-bayes` Layer-1 leapfrog microbenchmarks (`dim = 4..4567`) + `posteriordb` Bulk/Tail ESS/sec and ESS/grad vs. `nutpie`, `PyMC 5`, and `CmdStan`. |
| **A5. `ArborSum` / `so-learners` Statistical GBDT Completion (Delta)** *(Planned `0.9.0+`)* | *(`HistGbdtRegressor` already ships `Squared`, `LogLoss`, `Huber`, `Quantile`, and `monotone_constraints`.)*<br>1. Add **Poisson, Tweedie, Gamma, L1, MultiQuantile, Cox-PH partial likelihood, and AFT survival** objectives with **Hessian-weighted quantile sketches**.<br>2. Add **Fisher $O(k \log k)$ native categorical splits** (`cat_smooth`/`cat_l2`) and **native NaN missing-value routing**.<br>3. Add **`interaction_constraints`** and `linear_tree` support.<br>4. Add pure-Rust **exact TreeSHAP** (`pred_contrib` and `pred_interactions`). | **`so-py` &amp; `r-statoxide`:** Expose `categorical_features`, `interaction_cst`, `.shap_values(X)`, and full scikit-learn estimator protocol (`BaseEstimator`/`RegressorMixin`/`ClassifierMixin`, `cross_val_predict`). | **Oracles:** `LightGBM`, `XGBoost`, `shap.TreeExplainer` (exact TreeSHAP error $< 10^{-10}$).<br>**Bench:** Higgs / YearPredictionMSD / synthetic $1\text{M} \times 50$ CPU scaling vs. `LightGBM`, `XGBoost`, and `scikit-learn`. |

---

### Wave B / v0.9+ (Planned) — Flagship Statistical Breadth (P0 / P1)

**Objective:** Close the remaining flagship pillars across R, Julia, and forecasting ecosystems and complete DoubleML/EconML parity.

| Vertical Slice | Rust Kernel / Domain Delta | `so-py` &amp; `r-statoxide` Surface Sync | Independent Oracles &amp; Mandatory Benchmarks |
| :--- | :--- | :--- | :--- |
| **B1. `mgcv`-Grade GAM + `glmmTMB`/`MixedModels.jl`-Grade GLMM** | 1. **GAM (`so-reg` + `so-formula`):** Add isotropic thin-plate regression splines `tp()`, cyclic cubic splines `cc()`, anisotropic tensor products `te()`, and pure interactions `ti()` (null-space/range-space split + sum-to-zero identifiability); outer **REML/ML smoothness selection** (avoiding GCV undersmoothing); **`bam(discrete = true)`** discretized binning + chunked QR for streaming $N > 10^6$ fits.<br>2. **LMM/GLMM (`so-reg`):** Implement **Bates–Alday–Kokandakar (2026) blocked-Cholesky analytic trace gradients** for profiled REML/ML; matrix-free LMM sandwich SEs (avoiding dense $n \times n$ $V$); reuse Wave A4 TMB sparse Laplace + adaptive Gauss–Hermite quadrature (`nAGQ`); add **`ziformula`**, **`dispformula`**, **structured random-effect covariances** (`ar1`, `ou`, `cs`, `toep`, `rr`), and `rePCA` boundary-singularity diagnostics. | **`so-py` &amp; `r-statoxide`:** `fit_gam("y ~ s(x1, bs='tp') + te(x2, x3)", discrete=True)` and `fit_glmm("y ~ x + (1 + x \| g)", ziformula="~z", dispformula="~w", cov_struct="ar1")` with explicit singular-boundary reporting. | **Oracles:** R `mgcv` (`gam`/`bam`), `glmmTMB`, `lme4`, Julia `MixedModels.jl` (`sleepstudy`, `InstEval`, `kb07`, `ml1m`, `contra`).<br>**Bench:** `InstEval` (73k), `ml1m` (1M crossed), and $N = 10^6$ `bam` vs. `mgcv` &amp; `MixedModels.jl`. |
| **B2. Complex Survey Design &amp; Official Statistics (`survey`-Grade)** | 1. **Core abstraction (candidate `so-survey` domain crate or initial `so-infer::survey`, see Section 4):** `SurveyDesign` encoding multi-stage `strata`, PSU/SSU `ids`, finite-population correction `fpc`, sampling weights, and explicit `LonelyPsuPolicy` (`Fail`/`Remove`/`Adjust`/`Average`/`Certainty`).<br>2. **Domain subpopulation invariant:** `subset_domain(mask)` zeros out-of-domain weights while preserving full stratum/PSU topology—never dropping rows before variance estimation.<br>3. **Variance, calibration &amp; SAE:** **Taylor linearization** directly over `so_infer::Estimate` score vectors; **replicate weights** (`BRR`, Fay's `BRR`, `JK1`/`JKn`, Rao–Wu–Yue bootstrap) wired into `so_infer::ResamplingPlan`; calibration (`post_stratify`, IPF `rake`, Deville–Särndal `GREG` with weight trimming); **Fay–Herriot EBLUP + Prasad–Rao MSE** small-area estimation.<br>4. End-to-end `svy_mean`, `svy_total`, `svy_ratio`, `svy_quantile`, `svy_glm`, `svy_coxph`, and `svy_km`. | **`so-py`:** `SurveyDesign(df, ids=..., strata=..., weights=..., fpc=...).glm("y ~ x")` (ergonomic bind-once design object).<br>**`r-statoxide`:** `so_svydesign(...)`, `so_svymean()`, and `so_svyglm()` matching R `survey` idioms. | **Oracles:** R `survey` (`apistrat`, `apiclus1`, `apiclus2`, NHANES), Stata `svy:`, `svy-sae`.<br>**Bench:** ACS PUMS ($N = 1\text{M}$, 80–200 replicate weights) vs. R `survey` and `svy`. |
| **B3. Full Conformal Suite (Delta) + Batch Multi-Series Forecasting &amp; Changepoints** | 1. **Conformal delta (`so-stats`):** *(Already ships split, CQR, Jackknife+, APS.)* Add **`CV+`**, **`J+aB`**, **`RAPS`**, **Mondrian group-conditional coverage**, **covariate-shift weighted conformal**, time-series **`EnbPI` &amp; `ACI`**, **Conformal Predictive Systems (`CPS`)**, and `RCPS`, all wired into `so_infer::EvidenceReport`.<br>2. **Batch forecasting (`so-tsa`):** Add Rayon zero-GIL **`ForecastRunner`** over long tables `(unique_id, ds, y)` (API aligned with Wave D GPU batching), rolling CV, and built-in conformal intervals; add **intermittent demand** (`CrostonClassic`, `CrostonSBA`, `TSB`, `ADIDA`, `IMAPA`), **`AutoCES` &amp; `TBATS`**, and **hierarchical reconciliation** (`BottomUp`, `TopDown`, `MinTrace` OLS/WLS/Shrinkage, `ERM`, coherent Bootstrap/`PERMBU`).<br>3. **Changepoint &amp; finance/macro TSA (`so-tsa`):** Add **`PELT`** ($O(n)$ exact), **`Binseg`**, **`KernelCPD`** (L1/L2/Normal/AR/RBF/Rank), and online **`BOCPD`**; add `MIDAS-GARCH`/`APARCH`/`FIGARCH`, VaR/ES regulatory backtests (Kupiec/Christoffersen/Basel), **Politis–White optimal block length** (wired into `BlockBootstrapPlan`), `Diebold–Mariano`/`Clark–West`, **`ARDL`/`UECM` bounds tests**, and `DynamicFactorMQ`. | **`so-py`:** Zero-copy Polars/Arrow `ForecastRunner(models=[...]).fit_predict(df, h=14, conformal=...)`, `so.tsa.pelt()`, `so.tsa.bocpd()`, and `so.stats.ConformalPredictor(...)`.<br>**`r-statoxide`:** `so_forecast_batch()`, `so_reconcile()`, `so_pelt()`, and `so_conformal_*()`. | **Oracles:** `MAPIE`, `crepes`, `statsforecast`, `hierarchicalforecast`, `ruptures`, `arch`, `statsmodels` (`ARDL`, `DynamicFactorMQ`).<br>**Bench:** M4 Daily (4,227 series) / Hourly / Monthly vs. `statsforecast` (zero Numba JIT cold start); $T = 100\text{k}$ PELT/KernelCPD vs. `ruptures`. |
| **B4. DoubleML / EconML Delta Completion (`so-causal` + `so-infer`)** | *(Already ships PLR/PLIV/IRM/IIVM/DID/DIDCS/SSM/APO + Linear/Sparse/NonParam/CausalForestDML + DR/S/T/X/R + PolicyTree.)*<br>1. Add **`DmlLplr`** (logistic partially linear regression with double cross-fitting), **`DmlPlpr`** (panel CRE/Mundlak &amp; FD PLR), **`DmlQte`/`DmlPq`/`DmlLpq`/`DmlCvar`**, **`DmlApos`** (multi-valued contrasts + `so-infer` joint bootstrap), and **`DmlDidMulti`** (staggered multi-period DML-DiD with anticipation/placebo checks).<br>2. Add **`OrthoIV`**, **`DynamicDml`**, and **`RScorer`** (R-loss CATE model selection).<br>3. Add **`PropensityProcessor`**: cross-fitted **isotonic PAVA propensity calibration** + explicit clipping/overlap ESS diagnostics + `external_predictions` injection for external deep/GPU models. | **`so-py` &amp; `r-statoxide`:** Expose all new estimators, `PropensityConfig(clip=..., calibrate="isotonic")`, `.effect_interval()`, and `so-infer` influence-function algebra composition. | **Oracles:** `doubleml-for-py` (`dgp_*`, `401K`), `EconML` (IHDP, ACIC 2016/2018, LaLonde).<br>**Bench:** 401(k), ACIC, and Criteo 1M subset vs. `doubleml` and `econml`. |

---

### Wave C / v0.9.0 (Planned) — Full-Stack Statistical Pillars, AutoInfer 2.0 &amp; "All of Statistics" Completion

**Objective:** Close the remaining specialist domains, elevate `so-infer` to **AutoInfer 2.0**, add the 3 universal kernel primitives unlocking vertical recipes (SMC-ABC, joint longitudinal-survival, PK/PD ODEs, discrete MRFs), and deliver all 8 orthodox "All of Statistics" pillars inside `0.9.0`.

| Vertical Slice | Rust Kernel / Domain Delta | `so-py` &amp; `r-statoxide` Surface Sync | Independent Oracles &amp; Mandatory Benchmarks |
| :--- | :--- | :--- | :--- |
| **C1. Spatial Econometrics &amp; Geostatistics (`so-spatial`)** | 1. **Spatial weights &amp; ESDA:** CSR weights (kNN, distance bands, Queen/Rook contiguity, row standardization); parallel exact/permutation **Moran's $I$, LISA, Bivariate Moran, Geary's $C$, Getis–Ord $G_i/G_i^*$, Join Counts**.<br>2. **Spatial regression &amp; spillovers:** `SLX`, `SAR` (`ML_Lag`), `SEM` (`ML_Error`), `SDM`, `GM_Lag`/`GM_Error_Het`/`GM_Combo` (Kelejian–Prucha SARAR) with sparse LU / Pace–Barry Chebyshev log-determinant $\ln\|I - \rho W\|$ (guarded on $\rho \in (1/\lambda_{\min}, 1/\lambda_{\max})$), Anselin LM specification search, and LeSage–Pace **direct/indirect/total spillover** decomposition.<br>3. **Local regression &amp; geostatistics:** **`GWR` &amp; `MGWR`** (multiscale backfitting + AICc golden-section bandwidths + ENP multiple-testing correction); variograms (Matheron/Cressie–Hawkins) &amp; Ordinary/Universal/Regression **Kriging** (reusing C2 GP kernels); **SPDE/GMRF Matérn fields** (reusing A4 sparse Laplace). | **`so-py` &amp; `r-statoxide`:** Zero-copy Arrow coordinate/adjacency inputs, rich result handles, and spillover tables. | **Oracles:** `PySAL` (`spreg`, `esda`, `mgwr`), R `spdep`/`spatialreg`, `PyKrige`/`GSTools`.<br>**Bench:** US Counties ($N = 3{,}085$) &amp; Census Tracts ($N = 10\text{k}\text{–}70\text{k}$) LISA &amp; MGWR (target **10&times;–50&times;** over CPU `mgwr`). |
| **C2. Composable Gaussian Processes (`so-reg::gp` / `so-bayes::gp`)** | 1. **Algebraic kernel DSL:** `Rbf`, `Matern12`/`32`/`52`, `RationalQuadratic`, `Periodic`, `Linear`, `WhiteNoise`, `ARD`, and `+`/`*`/Warp combinators.<br>2. **Four solver backends:** (a) Exact GP (Cholesky + `so-autodiff` marginal log-likelihood via L-BFGS-B); (b) **HSGP** (Riutort-Mayol 2023 Hilbert-space spectral approximation, $O(NM)$ directly inside `so-bayes::ModelBuilder` for non-Gaussian likelihoods); (c) **Quasiseparable 1D GP** ($O(N)$ state-space kernels); (d) **Sparse inducing-point GP** (`VFE` Titsias ELBO / `DTC` / `FITC`).<br>3. Add **Elliptical Slice Sampling** and **Nested Sampling** in `so-bayes`. | **`so-py` &amp; `r-statoxide`:** Declarative kernel algebra `0.5 * RBF(ard=True) + Matern32() + WhiteNoise()`, `GaussianProcessRegressor`/`Classifier`, and `ModelBuilder` embedding. | **Oracles:** `scikit-learn` GP, `TinyGP`/`GPJax`, `PyMC` `HSGP`, `AbstractGPs.jl`.<br>**Bench:** $N = 500\dots 5{,}000$ Exact GP and $N = 50\text{k}$ HSGP/VFE vs. `sklearn` &amp; `GPJax`. |
| **C3. Causal Discovery &amp; Structural Attribution (`so-causal`)** | 1. **Structure learning:** Constraint-based `PC` (stable/parallel/background knowledge) and `FCI` (PAG with latent confounders); score-based `GES`; functional `DirectLiNGAM` (with non-Gaussianity diagnostic guard); continuous **`DAGMA`** (on `so-autodiff` + `so-optim`, with mandatory **varsortability** scale-sensitivity warning). Conditional independence tests: `FisherZ`, `Gsq`, `KCI`/`RCIT`; metrics: CPDAG/PAG **SHD** and skeleton F1.<br>2. **`DoWhy.gcm`-style attribution:** `StructuralCausalModel` (automatic mechanism assignment), `attribute_anomalies()`, `attribute_distributional_changes()`, `intrinsic_causal_influence()` (causal Shapley decomposition), and interventional/counterfactual sampling. | **`so-py` &amp; `r-statoxide`:** Closed-loop `discover() -> CausalGraph -> identify() -> estimate() -> attribute()` workflow. | **Oracles:** `causal-learn`, `dagma`, `DoWhy.gcm` (Sachs $d = 11, n = 7{,}466$ + ER/SF graphs $d = 10\dots 100$).<br>**Bench:** $d = 50, 100$ DAGMA &amp; PC vs. `causal-learn` / `dagma`. |
| **C4. Multiple Imputation + Streaming QR + Survival ML + IRT + Calibration/QMC** | 1. **MICE &amp; SEM completion (`so-stats`/`so-multivar`):** `MICE`/FCS (PMM Type-1/2, Bayesian linear/logistic, `ArborSum` RF/GBDT imputers, zero-leakage `impute_new_data()`) with **Rubin's Rules pooling** in `so-infer` (Barnard–Rubin DoF + $D_1/D_2/D_3$); `so-multivar` SEM **FIML (`missing = "ml"`)** and ordinal polychoric **`WLSMV`**.<br>2. **Streaming &amp; MapReduce statistics (`so-core`/`so-stats`):** `OnlineStat` trait ($O(1)$ `fit_one` + associative `merge!`) with `Series`/`Group`/`GroupBy` combinators, backed by **chunked QR merging** (avoiding normal-equation $\kappa(X)^2$ degradation).<br>3. **Survival ML &amp; depth (`so-survival` + `so-learners`):** **Random Survival Forests (RSF)** (log-rank splits), **Survival HistGBDT** (Wave A5 Cox/AFT losses), warm-started **`Coxnet`** path, **`MixtureCure`**, **Shared Frailty** (Gamma/LogNormal), **Aalen additive hazards**, **Turnbull interval-censored NPMLE**, and **survival calibration (ICI/E50/E90)**.<br>4. **Psychometrics, applied stats &amp; QMC (`so-multivar`/`so-stats`/`so-dist`):** Multidimensional **IRT** (1PL–4PL, GRM, GPCM, EM/MHRM, EAP/MAP, DIF); `pingouin`-style tidy effect-size + power + `BF10` tables, **RM-ANOVA/Mixed-ANOVA** (Mauchly + GG/HF), **ICC(1..3k)/Cronbach's $\alpha$/Krippendorff's $\alpha$**, **Oaxaca–Blinder**; **`IsotonicRegression`** (PAVA) + Platt/temperature calibration; **scrambled Sobol/Halton/LHS + `sobol_indices`**; circular statistics; Barnard/Boschloo exact 2&times;2 tests; `so-dist` combinators (`Truncated<D>`, `Censored<D>`, `Mixture<D>`). | **`so-py` &amp; `r-statoxide`:** Full zero-copy Arrow/NumPy bindings plus `so.stats.describe_test()` tidy effect-size + `BF10` reporting. | **Oracles:** R `mice`, `lavaan` (FIML/WLSMV), `mirt`, `survival`/`flexsurv`, `scikit-survival`, `pingouin`, `scipy.stats.qmc`, `OnlineStats.jl`.<br>**Bench:** RSF/`Coxnet` vs. `scikit-survival`; MICE vs. `miceforest`/R `mice`; chunked QR vs. `OnlineStats.jl`. |

| **C5. AutoInfer 2.0 &amp; 3 Foundational Kernel Primitives (`so-infer`, `so-autodiff`, `so-bayes`, All Domains)** | 1. **AutoInfer 2.0 (`so-infer` + all domains):** Add `EstimateVec` joint inference (joint $k \times k$ VCOV, joint Wald test, simultaneous sup-t bands), Cameron–Gelbach–Miller `TwoWayCluster`, generic `GlmStage`/`FeGlmStage`/`IvStage`/`AftStage`/`MStage` (`so-autodiff`) multi-stage `UpstreamPullback`, native `SurveyDesign` &amp; `RubinPool` variance/pooling integration, `compare_inference` / `EvidenceReport` v2, and direct Rich Handle / Builder &harr; `Sample` convergence.<br>2. **3 Universal Kernel Primitives:** (a) `so-bayes::sample_smc` simulator/distance callback hook (unlocking SMC-ABC); (b) `so-autodiff` differentiable Gauss–Kronrod quadrature + adjoint `ode_rk45` primitive (unlocking joint longitudinal-survival &amp; PK/PD); (c) `so-bayes` discrete Gibbs / compound NUTS+Gibbs step (unlocking discrete MRFs, latent-state Bayesian models, and BART). | **`so-py` &amp; `r-statoxide`:** Expose `EstimateVec`, `two_way_cluster`, `compare_inference`, `sample=` attachment on model builders, and kernel callbacks across Rust/Python/R. | **Oracles:** R `sandwich` (multi-way cluster), `survey`, `mice` Rubin pooling, `JMbayes2` quadrature, `pyABC` / `EasyABC` SMC-ABC.<br>**Bench:** Zero-alloc `EstimateVec` joint Wald &amp; tiled two-way CR0 scaling (4T &amp; 1T). |
| **C6. "All of Statistics" 8 Orthodox Statistical Pillars (`so-reg`, `so-stats`, `so-tsa`, `so-survival`, `so-multivar`, `so-bayes`, `so-spatial`)** | 1. **Nonlinear Regression (`so-reg`):** `NlsModel` (Gauss–Newton / LM + `so-autodiff` Jacobians + profile CIs) &amp; `NlmeModel`.<br>2. **General Nonlinear GMM &amp; Empirical Likelihood (`so-optim`/`so-reg`/`so-infer`):** Arbitrary moment function $E[g(Z,\theta)]=0$ (1-step/2-step/iterated/CUE + Hansen $J$ + HAC/Cluster) and Owen Empirical Likelihood (`EL`/`GEL`).<br>3. **High-Dimensional &amp; Selective Inference (`so-reg`/`so-stats`):** `GroupLasso`/`SparseGroupLasso`/`FusedLasso`/`SCAD`/`MCP`, Model-X &amp; Fixed-X `Knockoffs`, and post-selection Lasso inference.<br>4. **Functional Data Analysis (`so-reg::fda`):** `FPCA`/PACE (sparse irregular curves), `SoFR`/`FoSR` functional regression, curve registration, and functional depth.<br>5. **General HMM &amp; Point Processes (`so-tsa`/`so-spatial`):** Multivariate discrete/Gaussian/Poisson `HmmModel` (Forward–Backward/Viterbi/Baum–Welch), temporal `Hawkes` / inhomogeneous Poisson processes, and spatial Ripley $K, L, g$.<br>6. **Biostats &amp; Multi-State Survival (`so-stats`/`so-survival`):** DeLong correlated ROC/PRC AUC tests, partial AUC, Youden, NRI/IDI, Network Meta-Analysis (`NMA`) + Meta-Regression + Egger/Begg/Trim-and-Fill, Multi-State Markov/Semi-Markov survival, and PWP/WLW/MCF recurrent events.<br>7. **Industrial Statistics (`so-stats`):** DoE ($2^{k-p}$ factorial, CCD/Box–Behnken RSM, D-/A-/I-optimal Fedorov coordinate-exchange) &amp; SPC (Shewhart/EWMA/CUSUM, $C_p/C_{pk}$, Gage R&amp;R).<br>8. **Modern Multivariate, Discrete Choice &amp; Bayesian Nonparametrics (`so-reg`/`so-stats`/`so-multivar`/`so-bayes`):** `BART`, Energy Distance / MMD 2-sample tests + exact 1D Wasserstein &amp; Sinkhorn OT, `LCA`/`LPA` + `CA`/`MCA` + `MDS`, `NestedLogit`/`MixedLogit`, full `GAMLSS`, and Compositional Data Analysis (`CoDA`: CLR/ILR/ALR + Dirichlet regression). | **`so-py` &amp; `r-statoxide`:** Full frozen Rich Handle (with read-only Mapping compat) + S3/`so$` parity across all 8 pillars. | **Oracles:** R `stats::nls`/`nlme`, `gmm`, `emplik`, `gglasso`/`ncvreg`/`knockoff`, `fda`/`refund`/`fdapace`, `depmixS4`/`spatstat`, `pROC`/`metafor`/`netmeta`/`mstate`, `AlgDesign`/`qcc`, `dbarts`/`mlogit`/`gamlss`/`poLCA`/`compositions`, Python `POT`/`scikit-fda`.<br>**Bench:** Rival-paired 4T/1T Roofline benchmarks across every pillar with mature external rivals. |
| **C7. `so-r2` 2.0 R-Ecosystem Engine &amp; Browser WASM Playground (`so-r2` + `docs-site`)** | 1. **`so-r2 audit <r-pkg>`:** Zero-modification static+trace acceleration &amp; numerical hygiene audit report for R packages.<br>2. **`so-r2 scaffold-rpkg` (`--emit-savvy` + `--emit-pyo3`):** One-command R extension (`savvy`) + Python (`PyO3`) dual emission with 17-digit `testthat`/`pytest` parity &amp; benchmark scripts.<br>3. **Package-Level IR &amp; Modern R Lowering:** Multi-file `R/*.R` + S3 methods (`predict`/`vcov`/`summary`), `nlminb`/`nlm`/`uniroot`/`optimize`/`constrOptim`, `HyperDual` 2nd-order analytical Hessian Newton synthesis, `vapply`/`apply`/`rowSums`/`tapply` (`--parallel` Rayon), `is.na`/`na.omit` &rarr; `MissingPolicy`, `model.matrix`/`lm.fit`/`glm.fit` &rarr; `so-formula`/`so-reg`, and automatic numerical hardening rewrites.<br>4. **Browser WASM Playground:** Pure-Rust `publish = false` `wasm32` build integrated into `statoxide.ethannov56.dev/playground` (zero `wasm-bindgen` pollution in `so-r2`). | **R &amp; Web Ecosystem:** Drop-in Rcpp replacement + instant R-to-Python distribution bridge + live interactive web demo. | **Oracles:** Live `Rscript --vanilla` 3-way triangulation across `stats`, `MASS`, `survival`, `mgcv`, `fixest`, and `survey`.<br>**Bench:** Generated Rust vs. R &amp; Rcpp micro/macro speedups. |

---

### Wave D / v1.1+ — Future GPU Backend: Production Architecture Blueprint

> **Core Engineering Principle:** Statistical computing is not deep learning. Adding a naive "global GPU flag" slows down 80% of small-to-medium classical workflows due to PCIe transfer and kernel launch overhead—or violates `AGENTS.md` &sect;5.1 by silently downgrading to `f32` on consumer GPUs. StatOxide's GPU architecture enforces an **honest crossover law, an explicit numerical precision contract, and zero-pollution crate isolation**.

#### D.1 Honest CPU vs. GPU Crossover Law

| Workload Class | Problem Scale | Winning Backend | Quantitative Root Cause &amp; Routing Threshold |
| :--- | :--- | :---: | :--- |
| Classical tests, small/medium OLS/GLM/IV/Panel/Survival, single-series ARIMA/Kalman | $N < 5 \times 10^4,\; P < 100$ | **CPU (`LinearSpan` + SIMD + Rayon)** | CPU completes in $< 1\text{–}5\text{ ms}$; PCIe Gen4 H2D (~25 GB/s) + launch overhead (~5–20 &mu;s) exceeds compute. **Never regress small-*N* latency.** |
| Standard 4-chain dynamic NUTS (small/medium models) | $C = 4,\; d < 500,\; N < 10^4$ | **CPU (`so-bayes` + Rayon)** | Data-dependent binary trajectory trees cause severe GPU warp divergence; L1-resident `f64` loops win by 5&times;–50&times;. |
| **Massive ensemble MCMC / SMC** (`ChEES-HMC`, `MEADS`, `MCLMC`, `SMC`) | $C \in [256, 4096]$ chains/particles, $N \ge 10^4$ or $d \ge 500$ | **GPU (10&times;–100&times;)** | Fixed-length warp-coherent trajectories with `[C, d]` device-resident state and fused log-likelihood kernels saturate SMs. |
| **Batch multi-series forecasting &amp; volatility** (ETS/ARIMA/GARCH/Kalman) | $S \in [10^4, 10^6]$ independent series | **GPU (20&times;–200&times;)** | Embarrassingly SIMT-parallel across series; per-thread/warp register-resident state amortizes transfer. |
| **Large-scale resampling &amp; permutation** (Wild Cluster / Multiplier / Survey replicates) | $B \ge 10^4$ replicates, $N \ge 5 \times 10^4$ | **GPU (20&times;–500&times;)** | Reduces to one large GEMM $W^\top C$ (`[B, N] x [N, K]`) paired with counter-based `SoRng` ChaCha8 GPU threads. |
| **Large-scale HDFE / GLM-IRLS / Chunked QR / Dense BLAS-3** | $N \ge 5 \times 10^5$ (hard AKM) or $N \cdot P \ge 10^7$ / $d \ge 1000$ | **GPU (3&times;–50&times;)** | One-time upload amortized across many LSMR/IRLS/Cholesky/SVD iterations. |
| **Large-table HistGBDT training &amp; FIL inference** | $N \ge 10^5,\; P \ge 50$ | **GPU (7&times;–25&times;)** | Shared-memory warp-privatized `u8` bin histograms + branchless `FlatTree` inference. |
| **$O(N^2)$ kernel matrices / GP / MGWR / KernelCPD / DAGMA** | $N \ge 2{,}000$ (GP/Kriging/MGWR), $d \ge 100$ (DAGMA) | **GPU (10&times;–200&times;)** | Dense BLAS-3, batched small Cholesky, and tiled KeOps-style reductions. |

#### D.2 Numerical Precision &amp; Determinism Contract

Hardware reality: datacenter GPUs (NVIDIA A100/H100/B200, AMD MI250/MI300) execute full-rate native `f64`, whereas consumer GPUs run FP64 at 1/64 rate and Apple Metal / WebGPU (WGSL) **lack hardware `f64` altogether**. StatOxide enforces three explicit policies (**never silent downcasting**):

1. **`PrecisionPolicy::StrictF64` (Default):** Full native `f64` end-to-end. On devices without hardware `f64` (Metal/WGPU), return typed `SoError::UnsupportedDevicePrecision` immediately.
2. **`PrecisionPolicy::MixedF32AccumF64` (Opt-in, statistically sound compromise):** Run inner iterative sweeps or preconditioners (e.g., GPU FP32 LSMR on 8M-row AKM graphs or large CG preconditioners) in `f32`, while executing outer residual checks, iterative refinement, and final low-dimensional FWL/QR solves strictly in **`f64`**.
3. **`PrecisionPolicy::F32Explicit` (Opt-in, restricted to `f32`-valid statistical tasks):** Allowed only for quantized histogram GBDT, FIL tree inference, and coarse VI/ADVI warm-starts, and explicitly recorded in `EvidenceReport`.
4. **Deterministic GPU RNG &amp; CPU cross-checks:** `so_core::SoRng` (RFC-8439 ChaCha8) is natively a **counter-based parallel RNG**: every GPU thread `(chain_id, step_id)` or `(boot_id, row_id)` computes a pure function `chacha8(seed, stream, counter)` independent of scheduling. Every GPU kernel must pass CI cross-checks against the CPU `StrictF64` reference solution.

#### D.3 Policy-Compliant Crate &amp; Trait Topology

All 20 existing workspace crates remain **100% CPU-default** (`19/20` `#![forbid(unsafe_code)]`, zero mandatory GPU dependencies, `no_build_rs` on all kernel crates and `so-r2`), keeping default CPU builds, `r-statoxide`, and `abi3` Python wheels completely untouched.

```mermaid
flowchart TB
    subgraph Core["Existing 20 Crates (100% CPU Default, Zero Mandatory GPU Deps)"]
        AD["so-autodiff (+ BatchedComputeBackend trait)"]
        LA["so-linalg (LinearSpan CPU + optional DenseLinalgBackend hook)"]
        LR["so-learners (ArborSum CPU + FlatTree/Hist hook)"]
        DM["Domain Crates (so-bayes, so-tsa, so-infer, so-panel, so-reg)"]
        PY["so-py (+ optional dlpack_bridge.rs and ArrowDeviceArray)"]
        RS["r-statoxide (+ optional ArrowDeviceArray)"]
    end

    subgraph GPU["Planned Optional Isolated GPU Layer (Never in Default Features)"]
        GC["so-gpu-core (kernel-adjacent, forbid unsafe_code, no_build_rs, PrecisionPolicy)"]
        CB["so-gpu-cubecl (isolated backend: pure-Rust cube kernels for CUDA/ROCm/Vulkan/Metal)"]
        CU["so-gpu-cuda (isolated backend: cudarc runtime dlopen for f64 cuBLAS/cuSOLVER/cuSPARSE)"]
    end

    AD --> GC
    LA --> GC
    LR --> GC
    DM --> AD
    DM --> LA
    DM --> LR
    CB --> GC
    CU --> GC
    PY -.optional feature.-> CB
    PY -.optional feature.-> CU
    RS -.optional feature.-> CB
```

**Key Architectural Seams:**
1. **`so_autodiff::BatchedComputeBackend` (Host-Residency Rule):** Retain scalar `ComputeBackend` for zero-overhead single-point CPU evaluation; add device-resident `BatchedComputeBackend` with opaque associated types (`DeviceVec` `[B, d]`, `DeviceMat` `[N, P]`, `CompiledTarget`) and `compile`, `eval_batch_value_and_grad`, `axpy_batch`, and `dot_batch` so MCMC leapfrogs, momentum refreshes, and low-rank mass-matrix transforms remain **100% on-device** and transfer only scalar diagnostics during iteration. Initial fused GPU kernels map directly onto existing high-arithmetic-intensity nodes (`LinearNormalLogpdfSum`, `LinearBernoulliLogitLogpmfSum`, `QuadFormInvChol`, `SymCholeskyLogDet`, `SymCholeskyQuadForm`, `LogSumExp`).
2. **Dual Isolated Engines (`so-gpu-cubecl` + `so-gpu-cuda`):**
   - `so-gpu-cubecl`: Pure-Rust `#[cube]` kernels compiled via JIT at runtime to CUDA/ROCm/Vulkan/Metal (`MIT OR Apache-2.0`-compatible, zero `nvcc` build-time dependency) for custom statistical fused kernels (batched MCMC/SMC, batched Kalman/ETS/GARCH, Wild Bootstrap RNG+GEMM, FIL tree inference, tiled kernel matrices).
   - `so-gpu-cuda`: Runtime dynamic loading (`dlopen`) of `libcublas`/`libcusolver`/`libcusparse` via `cudarc` (**zero compile-time CUDA Toolkit requirement**) for datacenter `StrictF64` dense/sparse linear algebra without reimplementing cuSOLVER.
   - **Explicitly rejected:** OpenCL (deprecated on macOS, fragmented driver maintenance) and standalone `wgpu` (no hardware `f64` in WGSL).
3. **Zero-Copy Device Interop (`so-py` &amp; `r-statoxide`):** Follow the audited C-ABI pattern of `crates/so-py/src/arrow_bridge.rs` to add an allowlisted ~60-line `crates/so-py/src/dlpack_bridge.rs` (`__dlpack__` / `__dlpack_device__`) plus `ArrowDeviceArray` (`__arrow_c_device_array__`) for zero-copy VRAM exchange with PyTorch, JAX, CuPy, cuDF, and Polars-GPU.

#### D.4 Tiered GPU Kernel Rollout Priority

- **Tier 1 (Highest ROI, First Wave):**
  1. Batched $10^3\text{–}10^4$-chain MCMC &amp; annealed SMC (`ChEES-HMC`, `MEADS`, `MCLMC`, `SMC` in `so-bayes` via `so-gpu-cubecl`).
  2. Batched $10^4\text{–}10^6$-series forecasting &amp; volatility (`fit_ets_batch`, `fit_arima_batch`, `fit_garch_batch`, `kalman_filter_batch` in `so-tsa` via `so-gpu-cubecl`).
  3. Massive Wild Cluster / Multiplier Bootstrap &amp; permutation ($B \ge 10^4$ fused ChaCha8 RNG + GEMM $W^\top C$ in `so-infer`/`so-stats`).
  4. GPU HistGBDT histograms &amp; branchless `FlatTree` FIL inference (`ArborSum`/`so-learners` under `F32Explicit` / mixed accumulation).
  5. $N \ge 5 \times 10^5$ mixed-precision HDFE LSMR &amp; chunked QR (`MixedF32AccumF64` in `so-panel`/`so-reg`).
- **Tier 2 (High ROI, Second Wave):** Large-scale GLM-IRLS / PCA-SVD / ElasticNet &amp; Coxnet paths (`so-gpu-cuda`), batched `MGWR` local Cholesky &amp; Chebyshev spatial log-determinants (`so-spatial`), $O(N^2)$ `dCor`/`HSIC`/GP/`KernelCPD` Gram kernels, device-resident $K \times R$-fold DML cross-fitting, continuous `DAGMA`, and ACS million-row survey replicate reductions.
- **Tier 3 (Permanently CPU — Never Offload):** Small-*N* classical &amp; exact contingency tests (`fisher`, `barnard`, `shapiro`, `mwu`), short single-series serial Kalman filtering, symbolic formula parsing &amp; ADMG graph identification, exact DP Cox tie recursion, and Fenwick-tree C-index.

---

## 3. Cross-Surface Ergonomics Masterplan

### 3.1 Python (`so-py`) Before vs. After

```python
# === BEFORE (0.6.0): flat dict return, fit-time VCOV lock-in, 5 formula entry points ===
res = so.reg.fit_glm(X, y, family="binomial", vcov_kind="hc3", compute_ame=True, x_new=X_test)
print(res["coef"], res["se"])  # No post-fit vcov switching, no .predict(df), no etable

# === AFTER (Wave A / v0.7+): zero-copy Polars/Arrow, rich handles, AD marginaleffects & etable ===
import polars as pl
import statoxide as so

df = pl.read_parquet("panel.parquet")  # Zero-copy Arrow PyCapsule into Rust

# 1. Multi-estimation + HDFE + refit-free VCOV switching + publication table
models = so.panel.feols(
    "y ~ treat + sw(x1, x2) | firm_id + year",
    data=df,
    weights=so.Weights.analytic("pop_w"),
    missing="omit",
)
print(models.etable(vcov={"cluster": ["firm_id", "year"]}, fmt="markdown"))

# 2. Model-agnostic post-estimation with exact so-autodiff Jacobians + so-infer pullbacks
fit = so.reg.fit_glm("y ~ treat * age + bs(income, 4)", data=df, family="binomial")
fit.summary()
fit.vcov("hc3")
fit.confint(level=0.95)
so.post.avg_slopes(fit, variables="treat", by="region")
so.post.hypotheses(fit, "treat + treat:age = 0")

# 3. Formula-driven Bayesian hierarchical model + zero-copy ArviZ export
idata = so.bayes.Model("y ~ x + (1 + x | group)", data=df, family="student_t").sample(
    sampler="walnuts", mass_matrix="low_rank", chains=4, seed=42
)
az_idata = idata.to_arviz()
```

### 3.2 Rust (`statoxide`) Before vs. After

```rust
// === BEFORE (0.6.0): manual weight/missing prep, no unified post-estimation or ModelTable ===
let fit = FeOlsModel::fit(y.as_ref(), x.as_ref(), &fe_cols, HdfeSpec::default())?;

// === AFTER (Wave A–D): builder ergonomics + Weights/MissingPolicy + AD post-estimation + GPU policy ===
use statoxide::prelude::*;

let fit = FeGlmModel::builder("y ~ treat * x1 | firm + year", &table)?
    .family(GlmFamily::Poisson)
    .weights(Weights::Analytic(&w_col))
    .missing(MissingPolicy::Omit)
    .precision(PrecisionPolicy::StrictF64)
    .fit()?;

let vcov_cr = fit.vcov(VcovKind::Clustered(&[firm_id, year_id]))?;
let ame = avg_slopes(&fit, &table, "treat", &vcov_cr)?;
let table_md = ModelTable::new(&[&fit_ols, &fit]).render_markdown()?;
```

### 3.3 R (`r-statoxide`) Parity Upgrade

```r
# Extending r-statoxide's 49 S3 methods across Wave A-D capabilities:
mods <- so_feols(y ~ treat + sw(x1, x2) | firm + year, data = df, weights = ~pop_w)
so_etable(mods, vcov = ~firm + year)

des <- so_svydesign(df, ids = ~psu, strata = ~stratum, weights = ~wt, fpc = ~fpc, lonely_psu = "adjust")
fit_svy <- so_svyglm(y ~ x1 + x2, design = subset(des, age >= 65), family = "binomial")
so_avg_comparisons(fit_svy, variables = "x1")
```

---

## 4. Architectural Placement &amp; Policy Compliance (`AGENTS.md` Decision Matrix)

Every planned addition is evaluated against [AGENTS.md](../../../AGENTS.md) (7-question decision criteria) and [tools/policy.toml](../../../tools/policy.toml) (monotonic 3-tier DAG, `independent_siblings`, `heavy_deps` isolation, `no_build_rs`, `#![forbid(unsafe_code)]`).

### 4.1 Crate Placement Table

| Planned Capability | Target Home | New Crate? | `tools/policy.toml` Compliance | CI-Runnable Oracle | Cost vs. Reuse Assessment |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Post-Estimation (`marginaleffects`) + `ModelTable`** | `so-infer::post` + `so-core::table` | **No** | `so-infer` sits in `kernel`, accepting domain callbacks/traits without breaking the acyclic DAG. | R `marginaleffects`, `pymarginaleffects`, `fixest::etable` | Very low maintenance; shared automatically by all 9 domains. |
| **HDFE GLM/PPML + `sw`/`csw`/`i()` + XOR Peeling** | `so-panel` + `so-linalg::hdfe` + `so-formula` | **No** | Reuses existing `so-panel` &rarr; `so-linalg`/`so-formula`/`so-reg` edges. | R `fixest`, `pyfixest`, `FixedEffectModels.jl` | Low cost; replaces existing singleton loop cleanly. |
| **Fisher Low-Rank NUTS / WALNUTS / MCLMC / Sparse Laplace / `Bambi` DSL / SBC** | `so-bayes` + `so-autodiff` (Bloom HVP) + `so-linalg` (sparse Cholesky) | **No** | `so-bayes` depends only on `kernel` crates (`so-formula`, `so-autodiff`, `so-linalg`, `so-infer`); preserves `independent_siblings`. | `posteriordb`, `nutpie`, TMB, `Bambi` | Moderate cost, high moat; reuses `LowRankPlusDiag`, `SparseCsc`, and `eval_hvp`. |
| **`ArborSum` Statistical Losses / Categorical / NaN / TreeSHAP** | `so-learners` (+ upstream `ArborSum`) | **No** | `arborsum-*` remains strictly isolated in `so-learners`; survival tree assembly stays sibling-safe. | `LightGBM`, `XGBoost`, `shap`, `scikit-survival` | Moderate cost; simultaneously upgrades `so-causal`, `so-survival`, CQR, and MICE. |
| **`mgcv` GAM + `glmmTMB`/`MixedModels.jl` GLMM** | `so-reg` + `so-formula` | **No** | Sink sparse Laplace core into `so-optim`/`so-autodiff` so `so-reg` never depends on `so-bayes`. | R `mgcv`, `glmmTMB`, `MixedModels.jl` | High algorithmic depth, high ROI; preserves sibling independence. |
| **Complex Survey Design** | `so-infer::survey` initially; promote to `so-survey` (`domain`) if $> 3{,}000$ LOC | **Conditional (Wave B)** | If split out: `tier = "domain"`, kernel-only deps, added to `independent_siblings`, `#![forbid(unsafe_code)]`. | R `survey`, Stata `svy:`, `svy-sae` | Low duplication: 80% of Taylor &amp; replicate machinery reuses `so-infer`. |
| **Conformal Delta + Batch TSA + Reconciliation + Changepoints** | `so-stats` + `so-tsa` | **No** | Self-contained within existing domain crates; zero new external deps. | `MAPIE`, `crepes`, `statsforecast`, `hierarchicalforecast`, `ruptures` | Low-to-moderate cost; Rayon batch engine reuses single-series solvers. |
| **Spatial Econometrics &amp; Geostatistics** | `so-spatial` (`domain`, Wave C) | **Yes (Optional)** | `tier = "domain"`, kernel-only deps, added to `independent_siblings`, `#![forbid(unsafe_code)]`. | `PySAL` (`spreg`/`esda`/`mgwr`), R `spdep`/`spatialreg`, `PyKrige` | Clean domain boundary; avoids bloating `so-panel`. |
| **Gaussian Processes (Exact/HSGP/VFE)** | `so-reg::gp` + `so-bayes::gp` (shared kernel primitives in `so-linalg`/`so-autodiff`) | **No** | Shared low-level kernels prevent `so-reg` &harr; `so-bayes` coupling. | `scikit-learn` GP, `TinyGP`, `PyMC` HSGP, `AbstractGPs.jl` | One kernel algebra serves Exact GP, HSGP, and spatial Kriging. |
| **Causal Discovery &amp; GCM / MICE / OnlineStats / IRT** | `so-causal` / `so-stats` / `so-core`+`so-stats` / `so-multivar` | **No** | Zero new crates; strictly respects [tools/policy.toml](../../../tools/policy.toml). | `causal-learn`, `dagma`, `DoWhy.gcm`, R `mice`, `OnlineStats.jl`, R `mirt` | Low cost; reuses `ArborSum`, `so-autodiff`, Givens QR, and `so-infer`. |
| **Optional GPU Stack (Wave D)** | `so-gpu-core`, `so-gpu-cubecl`, `so-gpu-cuda` | **Yes (3 opt-in crates)** | `so-gpu-core` is `#![forbid(unsafe_code)]`, `no_build_rs`; `cubecl-*` and `cudarc` are isolated via `[architecture.heavy_deps]` and **never enabled by default**; `crates/so-py/src/dlpack_bridge.rs` joins `[unsafe_audit.allowed_files]`. | Same-model CPU `StrictF64` reference + `BlackJAX`/`cuML`/`FixedEffectModels.jl` GPU benches | Zero compile-time or binary cost for CPU users; opt-in acceleration where hardware justifies it. |

### 4.2 Seven-Question Architectural Gate Summary

1. **Concrete user pain today:** Python callers cannot chain `.predict()`/`.vcov()`/`marginaleffects`/`etable`; `fepois`, `mgcv` GAMs, `glmmTMB`, `survey`, and batch `statsforecast` are missing; `so-bayes` lags on funnels; million-row / thousand-chain workloads cannot leverage GPUs.
2. **Simplest solution in current code:** Extend existing crates via shared kernel primitives (`so-infer`, `so-autodiff`, `so-linalg`, `ArborSum`); never introduce thin wrapper crates.
3. **Caller work eliminated:** Eliminates manual matrix assembly, brittle finite-difference marginal-effects scripts, cross-language R/Python hopping, manual LaTeX regression tables, leaky preprocessing folds, and ad-hoc GPU host-device copies.
4. **Shared consumers:** Sparse Laplace serves `so-bayes`, `so-reg` GLMMs, and `so-spatial` GMRFs; `so-infer` serves `marginaleffects`, `SurveyDesign`, MICE Rubin pooling, and DoubleML; `ArborSum` serves `so-causal`, `so-survival`, CQR, and MICE; `BatchedComputeBackend` serves `so-bayes`, `so-tsa`, `so-infer`, and `so-panel`.
5. **Measured vs. estimated cost:** Measured CPU baseline leads rivals by 3&times;–94&times; with 250.7&times; lower bootstrap peak RAM; Waves A–C add zero C/C++ toolchains; Wave D is feature-gated with **zero** default CPU build or binary overhead.
6. **CI-runnable oracles &amp; failure checks:** Every slice ships compact deterministic oracle tests, BH-FDR/SBC checks, and explicit refusal guards (HC2/HC3-with-FE, Lonely PSU, Varsortability warnings, `UnsupportedDevicePrecision` on non-FP64 devices); large-scale simulations and million-row benchmarks run as extended checks.
7. **Caller migration stability:** Rich result handles, post-estimation verbs, `ForecastRunner`, and `PrecisionPolicy`/`DeviceKind` encapsulate internals so CPU (`LinearSpan`/`ArborSum`) and GPU (`CubeCL`/`cudarc`) evolution never forces caller rewrites.

---

## 5. Locked `0.9.0` Execution Sequence (5-Track Zero-Rework Plan)

1. **Track 1 — Ergonomics Skeleton, AutoInfer 2.0 Core &amp; Upstream Quick Wins:**
   - Adopt `linearspan-vml 0.1.6` &amp; `linearspan-fft 0.1.6` in `so-linalg` (plus `tools/policy.toml` isolation) and accelerate hot paths (`so-special`, `so-stats`, `so-survival`, `so-reg`).
   - Establish Rust `Model::builder()` / `Predictable` / `PostEstimable` traits, Python Frozen Rich Handle + read-only Mapping base helpers, and AutoInfer 2.0 core (`EstimateVec`, `TwoWayCluster`, `compare_inference`, generic `GlmStage`/`MStage` pullback).
   - Deliver **Wave A5** (`ArborSum 0.3.0` full objectives/categorical/NaN/constraints + `arborsum-shap 0.3.0` TreeSHAP + downstream `SurvivalCox`/`SurvivalAft` GBDT).
2. **Track 2 — Core Statistical Breadth (Zero Upstream Blockers):**
   - Deliver **B1** (`mgcv` GAM via `linearspan::tpqrt` + `glmmTMB` GLMM), **B2** (`so-survey` Tier-2 crate natively wired into `so-infer`), **B3** (Batch `ForecastRunner`, intermittent demand, hierarchical reconciliation, `PELT`/`BOCPD`, full Conformal), **B4** (`DoubleML+` &amp; Isotonic `PropensityProcessor`), **C2** (Composable GP/HSGP/VFE), and **C3** (Causal Discovery &amp; GCM attribution).
3. **Track 3 — Upstream-Linked Domains &amp; 3 Foundational Kernel Primitives:**
   - Deliver **C1** (`so-spatial` Tier-2 crate using `LinearSpan#56` `SparseLu` + ESDA/MGWR/Kriging/SPDE), **C4** (MICE + `so-infer` Rubin Pooling, `OnlineStat` + `tpqrt` QR, `RSF` via `ArborSum#21` + `Coxnet`/Cure/Frailty/Turnbull, SEM `WLSMV`/FIML, Multidimensional IRT), and the 3 universal kernel primitives (`sample_smc` ABC hook, `so-autodiff` Gauss–Kronrod + `ode_rk45`, discrete Gibbs / compound NUTS+Gibbs).
4. **Track 4 — "All of Statistics" 8 Orthodox Statistical Pillars:**
   - Deliver `NLS`/`NLME`, general `Nonlinear GMM`/`Empirical Likelihood`, `Group`/`Fused`/`SCAD`/`MCP` + `Knockoffs`/Selective Inference, `FDA` (`FPCA`/`SoFR`/`FoSR`), general `HMM` + `Hawkes`/Ripley point processes, `DeLong` ROC/PRC + NMA + Multi-State/Recurrent Survival, `DoE` + `SPC`, and `BART` + `GAMLSS` + `Nested`/`Mixed Logit` + `CoDA` + `LCA`/`CA`/`MDS` + `Energy`/`MMD`/`Wasserstein`.
5. **Track 5 — `so-r2` 2.0, WASM Playground, Legacy Python Renovation, `r-statoxide` Sync &amp; `0.9.0` Release:**
   - Deliver `so-r2` 2.0 (`audit`, `scaffold-rpkg` `--emit-savvy`/`--emit-pyo3`, package-level IR, `HyperDual` Hessian AD) + browser WASM Playground in `docs-site`.
   - Renovate all ~435 legacy Python `dict`-returning endpoints to Frozen Rich Handles with read-only Mapping compatibility.
   - Perform concentrated 0-gap `r-statoxide` binding + `testthat` sync, run full 100%-oracle &amp; dual-platform (Linux + Windows) 4T/1T Roofline benchmarks, and publish unified **`0.9.0`** (followed by SemVer freeze, `so-capi`, and `R-multiverse` in **`1.0.0`**).

---

## Related Documentation

- [Ecosystem Coverage &amp; Gap Matrix](coverage-matrix.md)
- [4-Layer Benchmark &amp; Accuracy-Oracle Specification](benchmarks.md)
- [Architecture Overview](../architecture/overview.md)
- [Verification &amp; Oracle Parity Framework](../architecture/verification-and-oracles.md)
- [ADR Index](../decisions/README.md) &bull; [ADR-003: Composable Inference](../decisions/ADR-003-composable-inference.md) &bull; [ADR-004: LinearSpan &amp; ArborSum](../decisions/ADR-004-linearspan.md)
- [Developer Documentation](../README.md)
