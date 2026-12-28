# ADR-001: First-Principles Statistical Computing Workspace

> [!NOTE]
> **Implementation Complete (`0.4.0`):** Per our append-only ADR policy ([ADR Index](README.md)), the original Wave 0 decision text and roadmap below are preserved intact for historical context. All **18 crates** across Waves 0–5 are now implemented and shipped in **`0.4.0`**, verified by **900/900** tests (including **597** live external oracle tests with 0 xfail and **277** Rust tests).

- **Status:** Accepted (Implemented in `0.4.0`)
- **Date:** 2026-12-12
- **Release Target:** `0.3.0-alpha.1` (Wave 0) → `0.3.0` (Wave 5) *(shipped as `0.4.0`)*
- **License:** `MIT OR Apache-2.0` (see [LICENSE-MIT](../../../LICENSE-MIT) and [LICENSE-APACHE](../../../LICENSE-APACHE))

---

## Context

StatOxide `v0.2` (preserved for historical reference on git tag `archive/v0.2-final`) proved the demand for Rust-accelerated statistics with Python bindings, but reached fundamental architectural ceilings that blocked evolution into a comprehensive, production-grade statistical computing ecosystem:

1. **Duplicated Data Containers & Copy Overhead:** `v0.2` shipped a built-in `Series`/`DataFrame` abstraction that duplicated mature tabular engines (Polars, PyArrow, Pandas) while requiring repeated memory copies across the Rust–Python boundary.
2. **Fragmented Numerical Foundations:** Mixing `ndarray`, `faer`, `ndarray-stats`, and `statrs` introduced `ndarray↔faer` copy loops, inconsistent rank/conditioning handling, and limited extreme-tail numerical accuracy in special functions and distributions.
3. **Python-First Coupling & Monolithic Modeling:** `so-models` collapsed unrelated statistical domains into a single crate, while public ergonomics prioritized ad-hoc Python dictionary outputs rather than a first-class Rust API paired with a clean typed Python facade.
4. **Missing Modern Statistical Computing Capabilities:** Modern applied research and production analytics require cohesive support far beyond basic OLS/GLM/ARIMA—specifically high-dimensional fixed effects and quasi-experiments (Staggered DiD, SDID, RDD), state-space and multivariate volatility (Kalman, VAR/SVAR/VECM, GARCH/MIDAS/DCC), survival and competing risks, multivariate SEM/copulas/EVT, pure-Rust nuisance learners and causal forests (GRF, Histogram GBDT), structural causal inference and Double/Debiased ML, and a native Bayesian Probabilistic Programming Language backed by compiled automatic differentiation.

Rather than carrying permanent legacy shims over mismatched foundations, StatOxide executes a **clean-slate first-principles reboot** starting at `0.3.0-alpha.1` with a permanent zero-legacy policy.

---

## Decision

StatOxide adopts the following foundational architectural decisions:

### 1. Three-Tier 18-Crate Acyclic Topology (`kernel` → `domain` → `surface`)
Organize the workspace into 18 orthogonal crates separated into three strict tiers (detailed in [Architecture Overview](../architecture/overview.md)):
- **Kernel (`kernel`, 7 crates):** `so-core`, `so-special`, `so-linalg`, `so-autodiff`, `so-optim`, `so-dist`, `so-formula`.
- **Modeling Domains (`domain`, 9 crates):** `so-stats`, `so-reg`, `so-panel`, `so-tsa`, `so-survival`, `so-multivar`, `so-learners`, `so-causal`, `so-bayes`.
- **Surfaces (`surface`, 2 crates):** `statoxide` (pure-Rust first-class umbrella crate with granular Cargo features) and `so-py` (`crates/so-py/` + `py-statoxide/`, ultra-thin PyO3 `abi3-py311` facade). Both are independent sibling surfaces binding directly to `kernel` and `domain` crates rather than depending on each other.

Tier boundaries and forbidden dependencies are mechanically enforced by [tools/policy.toml](../../../tools/policy.toml), [tools/check_policy.py](../../../tools/check_policy.py), and [deny.toml](../../../deny.toml).

### 2. Rust First-Class + Ultra-Thin Zero-Copy Python Facade (No Toy DataFrame)
- **`statoxide`** is a first-class pure-Rust statistical library ecosystem with granular Cargo features so Rust applications compile only the domains they use.
- **`so-py` (`crates/so-py/` + `py-statoxide/`)** targets Python **`abi3-py311`** and contains zero statistical computation—only zero-copy input borrowing, GIL release around Rust execution, and typed result exposure.
- Data interchange operates on borrowed views (`ColumnView`/`TableView` in `so-core`), **zero-copy NumPy buffers**, and the **Arrow PyCapsule Protocol (`__arrow_c_array__` / `__arrow_c_stream__`)** for direct interop with NumPy, Polars, Pandas, and PyArrow. StatOxide ships no built-in DataFrame.

### 3. Unified First-Principles API Paradigm
- Across both Rust and Python, classical/econometric/panel/TSA/survival/multivariate estimators share one consistent contract: immutable `ModelSpec` builder + **Formula / Array dual entry** + typed `FittedResult` exposing `.summary()`, `.predict()`, `.conf_int()`, `.vcov(kind)` (classical, HC0–HC3, HAC, cluster), and `.diagnostics()`.
- Non-tabular modeling paradigms use natural first-class DSLs: declarative Causal DAG / SCM identification (`so-causal`) and a pure-Rust Bayesian PPL DSL (`so-bayes`).
- No compatibility quirks inherited from legacy upstream APIs.

### 4. Single-Engine Pure-Rust Numerical Stack
- **Linear Algebra (`so-linalg`):** Native `faer` dense and sparse linear algebra as the sole authoritative linalg core—zero `ndarray↔faer` copy loops and zero system BLAS/LAPACK dependencies.
- **Special Functions (`so-special`):** Audited pure-Rust `libm`-backed Cephes/Boost-grade implementations—zero `statrs`.
- **Dual-Track Optimization & AD (`so-optim` + `so-autodiff`):**
  - Hand-derived analytic gradients/Hessians + pure-Rust optimization suite (L-BFGS-B, Trust-Region, IRLS, Coordinate Descent, Mehrotra Interior-Point LP/QP) for classical, econometric, panel, TSA, GARCH, Kalman, and survival estimators.
  - Pure-Rust compiled static computation graph + forward/reverse AD + Hessian-vector products (HVP) with zero-allocation hot evaluation buffers, Rayon parallel MCMC/VI chains, and an extensible execution backend trait for future GPU acceleration.
- **Dual-Mode Nuisance Learners (`so-learners`):** Pure-Rust zero-FFI Penalized Linear/CV, Splines/GAM, CART, Honest RF, GRF Causal/Quantile/IV Forests, and Histogram GBDT behind a `NuisanceLearner` trait, optionally bridged to user-supplied Python estimators via a callback adapter in `so-py`.

### 5. Mature-Ecosystem Oracle Verification & Vertical Wave Delivery
- Every domain crate must pass numerical parity verification against authoritative external statistical ecosystems (NIST StRD, Python `scipy`/`statsmodels`/`linearmodels`/`arch`/`lifelines`/`dowhy`/`econml`/`doubleml`/`pymc`/`arviz`, R `stats`/`MASS`/`sandwich`/`lmtest`/`fixest`/`survival`/`nlme`/`mgcv`/`rugarch`/`did`/`grf`/`rdrobust`/`lavaan`, and Stata golden vectors) as specified in [Verification & Oracles](../architecture/verification-and-oracles.md).
- Execution proceeds in **vertical closed-loop waves (W0 → W5)**: every wave delivers Rust first-class API + `statoxide` feature exposure + `so-py` zero-copy binding + oracle parity + Rust/Python benchmarks.

---

## Alternatives Considered & Rejected

| Alternative | Why Rejected |
| :--- | :--- |
| **Incremental refactor of `v0.2` in place** | Carrying the toy DataFrame, `ndarray`/`statrs` dependencies, and monolithic `so-models` types would impose permanent compatibility tax and leak flawed abstractions into every new domain. Archiving `v0.2` on `archive/v0.2-final` and rebooting at `0.3.0-alpha.1` gives a clean baseline. |
| **Python-only backend (PyO3-first, no first-class Rust API)** | Leaves Rust users without a composable, idiomatic statistical library and encourages ad-hoc dict/string interfaces inside Rust crates. Designing Rust first yields cleaner types, zero-cost generics, and a simpler thin Python facade. |
| **System BLAS/LAPACK (`openblas-src`, MKL) or hybrid `ndarray↔faer`** | System BLAS introduces brittle cross-platform linking, binary wheel bloat, and thread oversubscription with Rayon; hybrid `ndarray↔faer` creates wasteful memory copies. Native `faer` delivers pure-Rust SIMD dense and sparse performance under one memory model. |
| **Reusing `statrs` for special functions and distributions** | Lacks consistent extreme-tail precision, non-central inverse/tail primitives, analytical parameter derivatives, and tight support/bijector integration needed by `so-reg`, `so-stats`, and `so-bayes`. Audited `libm`-backed pure-Rust `so-special` eliminates opaque accuracy gaps. |
| **Dynamic tape-only AD or external C++ frameworks (PyTorch/JAX/Stan FFI)** | Rebuilding dynamic tapes allocates per MCMC leapfrog step and hurts CPU throughput; external C++ runtimes break pure-Rust portability and packaging simplicity. A static compiled graph with pre-allocated hot buffers maximizes CPU/Rayon throughput while retaining a clean backend trait for future GPU execution. |
| **C++ FFI wrappers (LightGBM/XGBoost/GRF C++) for nuisance learners** | Introduces C++ toolchain fragility, ABI issues, and cross-compilation friction across pure-Rust users. Pure-Rust `so-learners` stays 100% portable while the `NuisanceLearner` trait still lets Python users plug in external estimators when needed. |
| **Shipping a built-in StatOxide DataFrame** | Reinvents Polars/Arrow poorly and adds copy overhead. Arrow PyCapsule (`__arrow_c_array__`/`__arrow_c_stream__`) + NumPy buffers deliver zero-copy interoperability with every major Python tabular library directly. |

---

## Consequences

### Positive
- **True zero-copy interoperability** across Rust slices/tables and Python NumPy, Polars, Pandas, and PyArrow without a custom DataFrame or PyArrow runtime dependency.
- **Deterministic, portable pure-Rust builds** with zero C/Fortran BLAS or C++ ML FFI dependencies across platforms.
- **Fast incremental compilation and minimal binary footprints** via 18 orthogonal crates and granular Cargo features in `statoxide`.
- **High scientific credibility** grounded in NIST StRD, Python, R, and Stata oracle verification and standardized numerical tolerance budgets.
- **Unified user ergonomics** spanning classical econometrics, time series, survival, multivariate, causal ML, and Bayesian PPL.

### Trade-offs & Mitigations
- **Upfront mathematical engineering investment:** Implementing audited special functions (`so-special`), Mehrotra interior-point LP/QP (`so-optim`), pure-Rust GRF/GBDT (`so-learners`), and compiled static-graph AD (`so-autodiff`) requires deep numerical rigor.
  - *Mitigation:* Mandatory caller-first [Crate Specifications](../specifications/README.md) and [Algorithm Design Notes](../algorithms/README.md) precede implementation in each wave, paired with strict external oracle parity gates.
- **Disciplined cross-crate coordination:** Maintaining 18 crates demands strict dependency hygiene to prevent layering drift or duplicated math.
  - *Mitigation:* Mechanical policy enforcement via [tools/policy.toml](../../../tools/policy.toml), [tools/check_policy.py](../../../tools/check_policy.py), [deny.toml](../../../deny.toml), and a workspace lint ratchet.

---

## Wave Roadmap (W0 → W5)

Each wave delivers a complete **vertical closed loop** (Rust API + `statoxide` facade + `so-py` zero-copy binding + external oracle parity + Criterion & end-to-end Python benchmarks):

| Wave | Target Version | Crates & Scope Delivered | Primary Oracle Suites | Status |
| :---: | :---: | :--- | :--- | :---: |
| **Wave 0** | `0.3.0-alpha.1` | Clean-slate reboot, v0.2 archive (`archive/v0.2-final`), 3-tier workspace layout, lint ratchet, `deny.toml`, `tools/policy.toml` + `check_policy.py`, `Makefile`, living docs & ADR-001, minimal compiling `so-core` / `statoxide` / `so-py` (`abi3-py311`) skeleton | Policy, lint, supply-chain & build/smoke gates | **Active** |
| **Wave 1** | `0.3.0-alpha.2` | `so-core`, `so-special`, `so-linalg`, `so-optim` (L-BFGS-B/TR/IRLS/CD/IPM LP), `so-dist`, `so-formula`, `so-stats`, `so-reg` (OLS/WLS/GLS/GLM/GEE/Discrete/Robust/QuantReg/MixedLM/GLMM/Penalized+Debiased Lasso/Nonparam+GAM + unified HC/HAC/Cluster SEs), zero-copy NumPy/Arrow PyCapsule `so-py` | NIST StRD, `scipy.stats`/`scipy.special`, `statsmodels`, R `stats`/`MASS`/`sandwich`/`lmtest`/`quantreg`/`nlme`/`mgcv`, Stata | Planned |
| **Wave 2** | `0.3.0-alpha.3` | `so-optim` (IPM QP extensions), `so-panel` (HDFE, FE/RE/FD, 2SLS/LIML/GMM/CUE, Fama-MacBeth, SUR, Staggered DiD [CS/SA/BJS], Synthetic Control/SDID, Sharp/Fuzzy RDD, Event Study), `so-tsa` (ARIMA/SARIMAX/Auto-ARIMA, Kalman State-Space, ETS/UCM/DFM/Markov-Switching, VAR/SVAR/VECM/Johansen/Local Projections, STL/MSTL/HP, Unit Root, GARCH family/MIDAS/DCC, Realized Vol, MCS) | `linearmodels`, `statsmodels.tsa`, `arch`, R `fixest`/`did`/`rdrobust`/`rugarch`, Stata | Planned |
| **Wave 3** | `0.3.0-alpha.4` | `so-survival` (KM, Nelson-Aalen, Log-Rank, Cox PH, AFT, Fine-Gray), `so-multivar` (PCA/PPCA/SparsePCA, EFA/CFA, CCA, SEM, GMM, MANOVA, Copulas, EVT), `so-learners` (pure-Rust CV Penalized, Splines, CART, Honest RF, GRF Causal/Quantile/IV Forests, Histogram GBDT + `NuisanceLearner` trait) | `lifelines`, R `survival`/`lavaan`/`grf`/`glmnet`, Stata | Planned |
| **Wave 4** | `0.3.0-beta.1` | `so-causal` (SCM/DAG `do`-calculus ID/refuters/E-value/Cinelli-Hazlett, Matching/IPW/AIPW/TMLE, DoubleML PLR/PLIV/IRM/IIVM/DiD/SSM, EconML DML/DR/OrthoForest/Meta-learners, PolicyTree, BLP/GATES) + optional Python `NuisanceLearner` callback adapter in `so-py` | `dowhy`, `doubleml`, `econml`, R `grf` | Planned |
| **Wave 5** | `0.3.0` | `so-autodiff` (compiled static graph, forward/reverse AD + HVP, zero-alloc hot buffers, backend trait), `so-bayes` (pure-Rust PPL DSL, Bijectors, Rayon-parallel NUTS/HMC/Slice/MH/SMC, ADVI, Pathfinder, Laplace, rank $\hat{R}$, Bulk/Tail ESS, PSIS-LOO, WAIC, PPC), full cross-ecosystem benchmark suite & `0.3.0` release stabilization | `pymc`, `arviz`, SBC & conjugate posteriors | Planned |

---

[ADR Index](README.md) &bull; [Architecture Overview](../architecture/overview.md) &bull; [Verification & Oracles](../architecture/verification-and-oracles.md)
