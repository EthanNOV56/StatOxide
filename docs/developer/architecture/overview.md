# StatOxide Architecture Overview

StatOxide (`0.8.0`) is a pure-Rust statistical computing library (`statoxide`), paired with an ultra-thin zero-copy **Python `abi3-py311`** facade (`so-py`, with its Rust extension crate in `crates/so-py/` and Python packaging in `py-statoxide/`), a pure-Rust **R-to-Rust contributor compiler** (`so-r2` in `crates/so-r2/`), an internal pure-Rust Layer-1 benchmark runner (`so-bench` in `crates/so-bench/`), and a Polars-style companion native **R package repository** ([`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide), built on `savvy` + `{nanoarrow}`).

This document defines the three-tier **21-crate** workspace topology (8 kernel crates including `so-infer`, 9 domain crates, and 4 workspace surface crates incl. internal `publish = false` `so-bench`, plus the external companion `r-statoxide` repository), the zero-copy columnar data and cross-language interop model, the single-engine numerical and automatic differentiation architecture, and the unified API &amp; surface synchronization contract.

---

## 1. Three-Tier Statistical Computing Architecture

StatOxide enforces a strict acyclic **three-tier** hierarchy:

```text
Kernel (kernel)  ──▶  Modeling Domains (domain)  ──▶  Surfaces (surface)
   8 crates                   9 crates                  4 workspace crates + companion r-statoxide
```

- **Kernel (`kernel`, 8 crates):** Reusable mathematical, numerical, probabilistic, optimization, autodiff, formula, composable three-paradigm inference (`so-infer`), and zero-copy view primitives. Kernel crates never depend on modeling domains or language surfaces.
- **Modeling Domains (`domain`, 9 crates):** Cohesive statistical, econometric, time-series, survival, multivariate, nuisance-learning, causal-inference, and Bayesian PPL domains. Domain crates depend on `kernel` and only explicitly whitelisted peer `domain` edges declared in [tools/policy.toml](../../../tools/policy.toml).
- **Surfaces (`surface`, 4 workspace crates + companion R repo):**
  - `statoxide` — Pure-Rust umbrella crate with granular Cargo features (**1,110** curated `prelude` symbols).
  - `so-py` (`crates/so-py/` + `py-statoxide/`) — Thin zero-copy PyO3 `abi3-py311` Python facade (**685** API symbols / **679/679** submodule `.pyi` Symbol Oracles across **16** native submodules incl. **`statoxide.post`** + `statoxide.bayes_dsl`).
  - `so-r2` (`crates/so-r2/`) — Pure-Rust `#![forbid(unsafe_code)]`, `no_build_rs`, zero-C-dep R-to-Rust contributor compiler with automatic `so-autodiff` gradient lowering and opt-in `--infer-adapter` bridge (`26/26` tests).
  - `so-bench` (`crates/so-bench/`, internal `publish = false`) — Pure-Rust `#![forbid(unsafe_code)]`, `no_build_rs` unified Layer-1 benchmark runner covering all **17/17** kernel &amp; domain crates (**161** registered cases, **11/11** dual-layout matrix suites).
  - [`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide) — External companion R package repository (`savvy` + `{nanoarrow}`, `0.5.0` on R-universe, `0` Tier-A parity gaps across `672` exports in sibling checkout, `1,580` `testthat` tests, `R CMD check` `0/0/0`; `R-multiverse` and future `so-capi` remain planned).
  - Workspace surfaces are **independent sibling surfaces** (`independent_siblings = ["statoxide", "so-py", "so-r2", "so-bench"]`) binding directly to `kernel` (and `domain`) crates rather than routing through one another, and language facades contain zero statistical math of their own.

---

## 2. 21-Crate Dependency DAG (+ Companion `r-statoxide`)

The diagram below shows the **21-crate** workspace architecture (`20` public crates + internal `so-bench`) across all three tiers alongside the external companion R repository `EthanNOV56/r-statoxide`.

```mermaid
flowchart TD
    subgraph K["Tier 1: Kernel (kernel)"]
        core["so-core: Views, Errors, RNG, Traits"]
        special["so-special: Audited libm Special Functions"]
        linalg["so-linalg: LinearSpan dense and sparse solvers"]
        autodiff["so-autodiff: Static Graph AD + HVP"]
        optim["so-optim: L-BFGS-B, TR, IRLS, CD, IPM LP/QP"]
        dist["so-dist: Distributions & Bijector Supports"]
        formula["so-formula: R/Wilkinson Formula & Design Matrix"]
        infer["so-infer: Composable 3-Paradigm Inference"]

        core --> special
        core --> linalg
        core --> autodiff
        linalg --> optim
        autodiff --> optim
        special --> dist
        linalg --> dist
        core --> formula
        linalg --> formula
        core --> infer
        special --> infer
        linalg --> infer
    end

    subgraph D["Tier 2: Modeling Domains (domain)"]
        stats["so-stats: Tests, A/B, CUPED, mSPRT, Conformal"]
        reg["so-reg: OLS/GLM/GEE/Discrete/QuantReg/Mixed/GAM"]
        panel["so-panel: HDFE, IV/GMM, Staggered DiD, SDID, RDD"]
        tsa["so-tsa: ARIMA, Kalman, VAR/SVAR, GARCH/DCC"]
        survival["so-survival: KM, Cox PH, AFT, Fine-Gray"]
        multivar["so-multivar: PCA, EFA/CFA, SEM, GMM, Copulas, EVT"]
        learners["so-learners: Pure-Rust RF, GRF, Histogram GBDT"]
        causal["so-causal: SCM/DAG, TMLE, DoubleML, CATE, Policy"]
        bayes["so-bayes: Pure-Rust PPL, NUTS/SMC, ADVI, ArviZ"]

        dist --> stats
        linalg --> stats
        infer --> stats

        formula --> reg
        optim --> reg
        dist --> reg
        infer --> reg

        formula --> panel
        optim --> panel
        reg --> panel

        linalg --> tsa
        optim --> tsa
        dist --> tsa
        stats --> tsa
        infer --> tsa

        formula --> survival
        optim --> survival
        dist --> survival

        linalg --> multivar
        optim --> multivar
        dist --> multivar

        linalg --> learners
        optim --> learners
        core --> learners

        learners --> causal
        reg --> causal
        stats --> causal
        optim --> causal

        autodiff --> bayes
        dist --> bayes
        optim --> bayes
        stats --> bayes
        infer --> bayes
    end

    subgraph S["Tier 3: Surfaces (surface — independent siblings + companion R repo)"]
        rust_facade["statoxide: Pure-Rust Umbrella Crate"]
        py_facade["so-py: Thin PyO3 abi3-py311 + Arrow/NumPy Facade"]
        r2_compiler["so-r2: Pure-Rust R-to-Rust Compiler + AD Lowering"]
        r_facade["r-statoxide (Companion Repo): savvy + nanoarrow R Package"]

        infer --> rust_facade
        stats --> rust_facade
        reg --> rust_facade
        panel --> rust_facade
        tsa --> rust_facade
        survival --> rust_facade
        multivar --> rust_facade
        learners --> rust_facade
        causal --> rust_facade
        bayes --> rust_facade

        infer --> py_facade
        stats --> py_facade
        reg --> py_facade
        panel --> py_facade
        tsa --> py_facade
        survival --> py_facade
        multivar --> py_facade
        learners --> py_facade
        causal --> py_facade
        bayes --> py_facade

        core --> r2_compiler
        r2_compiler -. "Absorb Reviewed .rs + R Oracle Tests" .-> D

        infer --> r_facade
        stats --> r_facade
        reg --> r_facade
        panel --> r_facade
        tsa --> r_facade
        survival --> r_facade
        multivar --> r_facade
        learners --> r_facade
        causal --> r_facade
        bayes --> r_facade
    end
```

> **Sibling &amp; Isolation Guarantees (enforced by [tools/policy.toml](../../../tools/policy.toml)):** `statoxide`, `so-py`, `so-r2`, and `so-bench` are enforced as `independent_siblings`—none may depend on another—and `so-stats` and `so-reg` are likewise `independent_siblings`. `so-core` and `so-special` have zero workspace dependencies, and all 8 kernel crates plus `so-r2` and `so-bench` forbid `build.rs`. `#![forbid(unsafe_code)]` is enforced on 20 of 21 workspace crates (sole allowlisted FFI file: `crates/so-py/src/arrow_bridge.rs`). Heavy dependencies are strictly isolated: `libm` → `so-special`, `linearspan*` (`0.1.6`) → `so-linalg`, `arborsum-{core,forest,gbdt}` (`0.3.0`) → `so-learners`, and `pyo3`/`numpy` → `so-py`.

### Crate Responsibility Matrix (21 Workspace Crates + Companion R Repo)

| Tier | Crate / Repo | Primary Responsibilities | Wave / Status |
| :--- | :--- | :--- | :---: |
| `kernel` | `so-core` | `SoError`/`SoResult`, zero-copy `ColumnView`/`TableView` &amp; `Weights`, `MissingPolicy`, pure-Rust zero-`rand` RFC-8439 ChaCha8 `SoRng`, unified inference/covariance/summary contracts | W1 / P4A |
| `kernel` | `so-special` | Audited pure-Rust `libm`-backed special functions (gamma/beta/polygamma/erf/Bessel/Lambert $W$/Wright $\omega$/zeta/non-central tail CDFs & inverses, Gauss–Kronrod quadrature, Bluestein FFT); zero `statrs` | W1 |
| `kernel` | `so-linalg` | LinearSpan dense and sparse solvers (pivoted QR, SVD, Cholesky, LU, symmetric eigen, Lyapunov/Sylvester, Woodbury, CSC sparse CG/Cholesky, banded SPD, CG-accelerated weighted HDFE) | W1 |
| `kernel` | `so-autodiff` | Pure-Rust forward-mode `Dual`/`HyperDual` and static compiled reverse-mode `CompiledGraph` with fused likelihood nodes, Cholesky pullback, exact Forward-over-Reverse HVP, zero-alloc `EvalWorkspace`, and `ComputeBackend` trait | W1 |
| `kernel` | `so-optim` | Brent/Golden 1D solvers, Strong Wolfe/Armijo line search, Nelder–Mead/Powell, BFGS/L-BFGS/L-BFGS-B, Steihaug–Toint Trust-Region Newton-CG, QR Levenberg–Marquardt, QR-IRLS, Strong-Rules ElasticNet CD, FISTA, Mehrotra Interior-Point LP/Quantile LP/QP | W1 |
| `kernel` | `so-dist` | 55 probability distributions (33 continuous, 14 discrete, 8 multivariate/matrix-variate) with tail-preserving log-PDF/PMF, CDF/SF/PPF/ISF, moments, entropy, exact samplers, 9 unconstrained `Bijector` transforms, and `so-autodiff` log-density lowering | W1 |
| `kernel` | `so-formula` | R/Wilkinson formula AST, categorical contrasts (`Treatment`/`Sum`/`Helmert`/`Poly`), clamped B-splines & QR-projected natural cubic splines, HDFE blocks (`\| fe1 + fe2`), IV blocks (`\| (endo ~ inst)`), `lme4` mixed-effects random terms, and zero-leakage stateful `FormulaEncoding` | W1 |
| `kernel` | `so-infer` | Composable 3-paradigm inference kernel (`Sample`, `Rows`, `Rows::validate_regular_time_axis`, `Estimate`, `UpstreamPullback`/`GeneratedColumn`, `HC0`/`CR0`/`HAC`/`DriscollKraay`, $O(m)$-scratch paired `ResamplingPlan`/`BootstrapEstimate`, nominal `PosteriorDrawPlan`/`PosteriorEstimate`, single-source MCMC diagnostics, `EvidenceReport` `schema_version = 1`) | ADR-003 (`0.5.0`) |
| `domain` | `so-stats` | Descriptive & robust stats (`R1`–`R9`, $S_n$/$Q_n$, Huber), Box–Cox/Yeo–Johnson, entropy, correlation (Pearson/Spearman/Kendall/Somers' $D$/Chatterjee $\xi$/dCor/HSIC), parametric/normality/GoF/ANOVA & Tukey/Games–Howell/Dunnett, nonparametric/contingency/proportion/TOST tests, Cohen/Fleiss $\kappa$, meta-analysis, multiple testing (9 methods + Romano–Wolf), FFT-KDE, deterministic resampling, A/B experimentation (CUPED/Lin CUPAC/ratio/mSPRT/Lan–DeMets), Conformal Prediction | W2 |
| `domain` | `so-reg` | OLS/WLS/GLS/GLSAR/RLS/Rolling/Recursive LS, GLM (9 families, AME/MEM), GEE (QIC) & Beta Regression, Discrete/Count/Tobit/Heckman, Robust M/MM, QuantReg (interior-point LP), `lme4`-profiled MixedLM & AGQ GLMM, Ridge/ElasticNet/Debiased Lasso, LOWESS/KernelReg/Reinsch Splines/P-Spline GAM, unified HC0–HC4/HAC/Driscoll–Kraay/CGM multi-way Cluster/CR2/Wild Cluster Bootstrap SEs | W2 |
| `domain` | `so-panel` | Multi-way weighted HDFE Panel OLS/WLS (`fixest`-style formulas & nested-FE cluster DOF), Panel RE/FD/Between/Pooled, Hausman & Pesaran CD, Dynamic Panel GMM (Arellano–Bond/Blundell–Bond + Windmeijer SEs), IV (2SLS/LIML/Fuller/GMM/CUE/JIVE/UJIVE + CD/KP/AR/GMM $C$-statistics), Fama–MacBeth, SUR/3SLS, Staggered DiD (Callaway–Sant'Anna, Sun–Abraham, Borusyak–Jaravel–Spiess + HonestDiD), Synthetic Control/SDID/ASCM, Sharp/Fuzzy CCT RDD & CJM density test, Event Study | W3 |
| `domain` | `so-tsa` | ACF/PACF/CCF, Yule–Walker/Burg, BDS, Unit Root & Cointegration (ADF/KPSS/PP/DF-GLS/ZA/VR/EG/PO + DOLS/FMOLS/CCR), STL/MSTL/HP/BK/CF/Hamilton & Welch PSD, Durbin–Koopman Kalman Filter/Smoother/Simulation Smoother, UCM/DFM, ARIMA/SARIMAX/Auto-ARIMA/ETS/Theta, VAR/SVAR/VECM/Johansen/Local Projections, Markov Switching, ARCH/GARCH/EGARCH/GJR/TARCH/APARCH/FIGARCH/EWMA/DCC-GARCH (QML SEs), Realized Vol/Jump tests, Block/Stationary Bootstraps, SPA & MCS | W3 |
| `domain` | `so-learners` | Pure-Rust zero-FFI nuisance learners: weighted SVD Ridge, ElasticNet CV, Penalized Logit, Spline GAM, CART, Honest RF, GRF Regression/Quantile/Causal/IV Forests (BLB SEs), 256-bin Histogram GBDT + object-safe `Predictor`/`ProbPredictor`/`RegressorFactory`/`ClassifierFactory` traits | W4 |
| `domain` | `so-causal` | SCM/DAG (`CausalGraph` ADMG, $m$-separation, backdoor/frontdoor/IV/complete Shpitser–Pearl `ID` + Hedge certificates, 5 refuters, E-value, Cinelli–Hazlett & DML sensitivity bounds), Matching/IPW/AIPW/TMLE, DoubleML (PLR/PLIV/IRM/IIVM/DiD/DiD-CS/SSM/APO + Multiplier Bootstrap), Heterogeneous CATE (`LinearDml`, `SparseLinearDml`, `NonParamDml`, `CausalForestDml`, `DrLearner`, `RLearner`, S/T/X-Learners), `PolicyTree`, BLP/GATES/Qini/AUTOC | W4 |
| `domain` | `so-survival` | Kaplan–Meier (Greenwood/log-log CI, Brookmeyer–Crowley median, RMST), Nelson–Aalen, Fleming–Harrington, weighted/stratified Log-Rank & Trend test, Cox PH (Breslow/Efron/Exact ties, strata, time-varying Andersen–Gill, penalized Cox, Lin–Wei SEs, Schoenfeld/martingale residuals, `cox_zph_test`), Parametric AFT (6 families) & Royston–Parmar splines, Aalen–Johansen CIF & Fine–Gray competing risks, Fenwick Harrell/Uno $C$-index, IPCW Brier/IBS & time-dependent AUC | W5 |
| `domain` | `so-multivar` | PCA/RandomizedPCA/PPCA/SparsePCA, FastICA, NIPALS PLS, EFA (ML/PAF/MinRes + rotations), regularized CCA, `lavaan`-syntax Structural Equation Modeling (RAM analytic gradients, Satorra–Bentler robust SEs, MIs), Hotelling $T^2$/MANOVA/Box's $M$/Mardia/HZ, LDA/QDA, parallel GMM-EM, Ledoit–Wolf/OAS/Graphical Lasso, Elliptical/Archimedean/Vine Copulas, Extreme Value Theory (GEV/GPD/return levels/MRL/Hill/Pickands) | W5 |
| `domain` | `so-bayes` | Pure-Rust first-class PPL DSL (`ModelBuilder` &rarr; 3-tape `CompiledBayesModel`), Bijectors, Rayon-parallel dynamic multinomial NUTS/HMC/Slice/MH/SMC, Mean-Field & Full-Rank ADVI, multi-path Pathfinder, exact-HVP Laplace, rank-normalized $\hat{R}$, Bulk/Tail ESS, MCSE, HDI/ETI, BFMI, PSIS-LOO, WAIC, Stacking, Bayes Factors & Posterior Predictive Checks (PPC) | W5 |
| `surface` | `statoxide` | Pure-Rust umbrella crate re-exporting all 17 kernel/domain crates &amp; **1,110** curated `prelude` symbols | W1–W5 / A1–A4 (`0.8.0`) |
| `surface` | `so-py` | Independent ultra-thin PyO3 `abi3-py311` facade (`crates/so-py/` + `py-statoxide/`) exposing **685** API symbols (**679/679** submodule Symbol Oracles) across **16** native submodules (incl. `statoxide.post`) + `statoxide.bayes_dsl.Model` | W1–W5 / A1–A4 (`0.8.0`) |
| `surface` | `so-r2` | Independent pure-Rust R-to-Rust compiler (`crates/so-r2/`, `#![forbid(unsafe_code)]`, `no_build_rs`, zero C deps): sandboxed `Rscript` tracing, Typed Statistical IR, automatic `so-autodiff` (`ReverseGraph` + `ForwardDual`) lowering, opt-in `--infer-adapter` bridge, panic-free Rust codegen &amp; R-oracle parity tests (**26/26** tests) | ADR-002 / P5A (`0.8.0`) |
| `surface` | `so-bench` | Internal (`publish = false`) pure-Rust Layer-1 benchmark runner (`crates/so-bench/`, `#![forbid(unsafe_code)]`, `no_build_rs`) covering all **17/17** non-surface crates (**161** registered cases, **11/11** dual-layout matrix suites) | Benchmarks (`0.8.0`) |
| `surface` *(external)* | [`r-statoxide`](https://github.com/EthanNOV56/r-statoxide) | Companion native R package (`savvy` + `{nanoarrow}`): zero-copy column-major R matrix borrowing (`so_linalg::MatRef`), explicit R `NA` sentinel validation, `so-formula` single truth (`0` Tier-A parity gaps across `672` exports in sibling checkout, `1,580` `testthat` tests, `R CMD check` `0/0/0`) | ADR-002 / ADR-003 (`0.5.0` on R-universe) |

Dependency boundaries and forbidden crates are checked automatically by [tools/check_policy.py](../../../tools/check_policy.py) against [tools/policy.toml](../../../tools/policy.toml), while license and advisory rules are gated by [deny.toml](../../../deny.toml).

---

## 3. Data & Zero-Copy Memory Model

### Why There Is No Built-In DataFrame
StatOxide deliberately **does not** ship a toy DataFrame implementation. Both Rust and Python ecosystems already have mature tabular engines (Polars, Arrow, NumPy, Pandas). Duplicating tabular ETL creates maintenance drag and forces expensive data copies at library boundaries.

### Rust Zero-Copy Views (`so-core`)
All statistical estimators consume borrowed columnar or matrix views:
- **`ColumnView<'a>`**: Typed zero-copy borrowed column enum with four variants: `F64(&'a [f64])`, `I64(&'a [i64])`, `Bool(&'a [bool])`, and `Categorical { codes: &'a [i32], levels: &'a [String] }` (paired with serializable owned counterpart `OwnedColumn`).
- **`TableView<'a>`**: Insertion-order-preserving (`IndexMap`) named collection of equal-length `ColumnView<'a>` entries consumed directly by `so-formula` and tabular estimators (paired with owned `Table`).
- **Matrix views (`so-linalg`)**: Contiguous column-major or strided row-major `f64` slices wrapped directly as `so_linalg::MatRef<'a, f64>` without copying whenever memory layout permits.
- **Missingness policy (`MissingPolicy`)**: Missing values (`NaN`, non-finite inputs, or negative categorical sentinel codes) are handled explicitly via `MissingPolicy::{Propagate, Omit, Raise}`—or model-native missing observation masks in Kalman state-space filtering—never silently coerced.

### Python Zero-Copy Interop (`so-py` / `py-statoxide/`)
`so-py` targets **`abi3-py311`** for broad wheel compatibility across Python 3.11+ without per-minor-version rebuilds:
1. **NumPy Buffer Protocol**: Contiguous 1D/2D `float64`/`int64`/`bool` NumPy arrays are borrowed zero-copy into Rust views; non-contiguous slices or non-`f64` numeric dtypes perform a single explicit conversion at the boundary.
2. **Arrow PyCapsule Interface (`__arrow_c_array__` / `__arrow_c_stream__`)**: Any Arrow-compatible Python table or series—**Polars, PyArrow, or Arrow-backed Pandas**—transfers column buffers and null bitmaps directly across the C Data Interface with zero copies and **zero Python-side PyArrow runtime dependency**.
3. **GIL Release &amp; Rayon Parallelism**: Immediately after borrowing immutable pointers/slices from Python buffers, `so-py` releases the Python GIL so Rust numerical kernels and Rayon worker pools run with full multi-core concurrency.

### R Zero-Copy Interop (`EthanNOV56/r-statoxide`)
The companion R package uses **`savvy`** + pure-C **`{nanoarrow}`** (see [r-statoxide Specification](../specifications/surface/r-statoxide.md)):
1. **Native Column-Major Matrix Parity**: R numeric vectors (`REALSXP`) borrow directly as `&[f64]` and column-major R matrices map directly into `so_linalg::mat_ref_col_major` (`so_linalg::MatRef<'_, f64>`) with zero copy and zero transpose.
2. **`{nanoarrow}` C Data Interface**: `data.frame`, `tibble`, `data.table`, and `{nanoarrow}` arrays/streams ingest into `so_core::TableView` with zero dependency on C++ `{arrow}`, isolating `unsafe` strictly to a single audited `arrow_bridge.rs`.
3. **Explicit R `NA` Sentinel Hygiene**: R sentinels (`NA_real_`, `NA_integer_` = `i32::MIN`, `NA_logical_` = `i32::MIN`, `NA_character_`) are explicitly checked and mapped into `so_core::MissingPolicy` before any numerical kernel runs.

---

## 4. Numerical, Optimization & Automatic Differentiation Architecture

### 4.1 Single Authoritative Linear Algebra (`so-linalg`)
- The [LinearSpan adapter](../decisions/ADR-004-linearspan.md) delegates dense, sparse and banded operations to LinearSpan. StatOxide owns statistical diagnostics, grouped reductions and HDFE.
- Borrows row-major and column-major buffers and avoids fragile system BLAS/LAPACK (`openblas-src`/`mkl`) binary dependencies across Linux, macOS, and Windows.
- Standardizes numerically stable factorizations across every domain: column-pivoted QR and SVD for rank-revealing regression, Cholesky/LDLT with fallback diagnostics for symmetric positive-definite matrices, sparse direct/iterative solvers for HDFE and mixed models, and specialized sandwich/cluster matrix contractions.

### 4.2 Audited Pure-Rust Special Functions (`so-special`)
- Pure-Rust implementations backed by `libm` following Cephes/Boost-grade asymptotic expansions, continued fractions, and rational approximations.
- Designed explicitly for statistical tail accuracy (log-space CDF/SF evaluations, extreme-quantile inversions, non-central $t$/$\chi^2$/$F$ distributions, digamma/trigamma/polygamma derivatives for MLE/GLM/Bayes).
- Zero dependency on `statrs`.

### 4.3 Dual-Track Optimization & Automatic Differentiation (`so-optim` + `so-autodiff`)
Different statistical families have fundamentally different computational profiles; StatOxide uses two complementary tracks rather than forcing one suboptimal abstraction onto every model:

| Track | Crates | Target Domains | Mechanism |
| :--- | :--- | :--- | :--- |
| **Track A: Hand-Derived Analytic Optimization** | `so-optim` + `so-linalg` | `so-reg`, `so-panel`, `so-tsa`, `so-survival`, `so-multivar` | Closed-form analytic scores, Fisher information, and Hessians paired with L-BFGS-B, Trust-Region, IRLS, Active-Set Coordinate Descent, and Mehrotra Interior-Point LP/QP. Maximum speed and exact curvature control. |
| **Track B: Compiled Static-Graph AD** | `so-autodiff` + `so-optim` | `so-bayes` (NUTS/HMC/ADVI/Pathfinder/Laplace) & user-defined likelihoods | Pure-Rust static computation graph compiled once before sampling/optimization; supports forward mode, reverse mode, and Hessian-vector products (HVP) executing over pre-allocated zero-allocation hot buffers across Rayon parallel chains. Exposes a clean execution backend trait to enable future SIMD/GPU backends without changing the PPL DSL. |

### 4.4 Dual-Mode Nuisance Learners (`so-learners` + `so-py`)
- **Pure-Rust First-Class Learners (`so-learners`)**: Cross-validated penalized regression, splines/basis expansions, CART, Honest Random Forests, Generalized Random Forests (Causal/Quantile/IV Forests), and Histogram GBDT written in 100% pure Rust (zero C++ FFI).
- **Extensible Learner Traits (`RegressorFactory` / `ClassifierFactory`):** `so-causal` interacts with nuisance estimators strictly through object-safe `Send + Sync` trait boundaries (`Predictor`, `ProbPredictor`, `RegressorFactory`, `ClassifierFactory`), allowing pure-Rust speed by default while enabling `so-py` to wrap user-provided Python estimators (e.g., scikit-learn compatible fit/predict callables) via a thin GIL-aware callback adapter when desired.

---

## 5. Unified API Paradigm & Surface Synchronization

### Unified Estimator Lifecycle (Rust & Python)
Classical, econometric, panel, time-series, survival, and multivariate estimators share a consistent, predictable lifecycle across both Rust (`statoxide`) and Python (`so-py`):

1. **Immutable Model Specification (`ModelSpec`)**: Configured via builder methods or options structs; supports **dual entry**:
   - **Formula entry**: R/Wilkinson formula string + `TableView` (Rust) or Polars/Pandas/PyArrow table (Python).
   - **Array/Matrix entry**: Direct design matrix $X$, response $y$, optional weights/offsets/clusters/fixed-effects.
2. **Estimation (`.fit(...)`)**: Consumes immutable data views and returns a typed `SoResult<FittedResult>` (never mutating caller buffers).
3. **Uniform Result & Inference Interface**:
   - `.summary()` — Structured summary table (text/markdown/JSON/structured fields) with coefficients, standard errors, test statistics, $p$-values, confidence intervals, and fit criteria.
   - `.predict(...)` — Point predictions, linear predictors, and confidence/prediction intervals on new data.
   - `.conf_int(alpha)` — Exact or asymptotic confidence intervals.
   - `.vcov(VcovKind)` — Post-estimation variance-covariance re-computation without refitting (classical, HC0–HC4, Newey-West/Parzen/Quadratic Spectral HAC, Driscoll-Kraay, one-way & multi-way cluster-robust, Bell-McCaffrey CR2, Wild Cluster Bootstrap).
   - `.diagnostics()` — Model-specific residuals, influence metrics, conditioning/rank flags, and goodness-of-fit tests.

### Natural Domain DSLs
Where linear tabular specs are unnatural, StatOxide provides first-class domain DSLs rather than contorting models into formula strings:
- **Causal Graph & Identification DSL (`so-causal`)**: Declarative DAG construction, `d`-separation queries, automatic backdoor/frontdoor/IV/`do`-calculus identification, and refutation pipelines.
- **Probabilistic Programming DSL (`so-bayes`)**: Declarative random-variable graph compiled onto `so-autodiff` with automatic support bijectors, prior/posterior predictive sampling, and ArviZ-grade trace diagnostics.

### Surface Synchronization Contract
StatOxide enforces strict multi-surface parity across Rust, Python, and R (**54** external Cargo packages total in `0.8.0`, **0** `rand` ecosystem crates):
1. Every kernel and domain crate ships with a first-class Rust API, rustdoc, unit tests, and offline integration/oracle tests (**944** Rust tests: **942** unit/integ + **2** doctests, `84.75%` Rust line coverage).
2. `statoxide` exposes all **17** kernel and domain crates behind granular Cargo feature flags alongside **1,110** curated `prelude` symbols (`0.8.0`).
3. `so-py` exposes **685** API symbols (**679/679** submodule `.pyi` Symbol Oracles, `0/16` `.pyi` drift, `0` Tier-A parity gaps) across **16** native submodules (including **`statoxide.post`**) plus `statoxide.bayes_dsl.Model` over zero-copy NumPy/Arrow inputs, verified by AST-checked `.pyi` stubs (`py.typed`), **58/58** surface tests, **784/784** full-suite live oracle tests across **32** files, and **17** `--release` Python benchmark scripts (`0.8.0`).
4. `so-r2` (`crates/so-r2/`) translates unmodified R estimators into panic-free StatOxide Rust with automatic `so-autodiff` lowering, opt-in `--infer-adapter` `so-infer` wrappers, and standalone R-oracle parity tests (**26/26** tests incl. **10** mature-R 3-way triangulations).
5. [`r-statoxide`](https://github.com/EthanNOV56/r-statoxide) exposes native R S3/`{broom}` generics and the `so$` namespace over zero-copy column-major matrices, `so-formula`, and `{nanoarrow}` (`0.5.0` on R-universe; `0` Tier-A parity gaps across `672` exports in sibling checkout, `1,580` `testthat` tests, `R CMD check` `0/0/0`).
6. Zero statistical algorithms are implemented exclusively in `so-py` or `r-statoxide`.

---

## Related Documentation

- [ADR-001: First-Principles Statistical Workspace](../decisions/ADR-001-first-principles-statistical-workspace.md)
- [ADR-002: Native R Surface (`r-statoxide`) &amp; Pure-Rust R-to-Rust Compiler (`so-r2`)](../decisions/ADR-002-r-surface-and-so-r2-compiler.md)
- [ADR-003: Composable Statistical Estimates (`so-infer`)](../decisions/ADR-003-composable-inference.md)
- [ADR-004: LinearSpan as the Linear Algebra Backend](../decisions/ADR-004-linearspan.md)
- [ADR-005: Typed Observation Weights &amp; Missing-Data Policy Contract](../decisions/ADR-005-typed-weights-and-missing-policy.md)
- [ADR-006: Post-Estimation Inference &amp; Multi-Model Tables](../decisions/ADR-006-post-estimation-and-model-tables.md)
- [ADR-007: `fixest` / `pyfixest` Parity: HDFE GLM / PPML / NegBin &amp; Multi-Estimation](../decisions/ADR-007-fixest-hdfe-glm-and-multi-estimation.md)
- [ADR-008: `so-bayes` Algorithmic Leap](../decisions/ADR-008-bayes-fisher-walnuts-sparse-laplace.md)
- [Verification & Oracle Parity Framework](verification-and-oracles.md)
- [Crate Specifications](../specifications/README.md) &bull; [so-r2 Spec](../specifications/surface/so-r2.md) &bull; [r-statoxide Spec](../specifications/surface/r-statoxide.md)
- [Algorithm Design Notes](../algorithms/README.md)
- [Developer Documentation](../README.md)
