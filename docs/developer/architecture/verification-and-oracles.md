# Verification & Oracle Parity Framework

Statistical computing libraries earn trust only through **independent mathematical verification**. Passing self-written unit tests is necessary but insufficient: an estimator with a subtle degrees-of-freedom bug, wrong finite-sample cluster correction, or biased tail quantile can easily pass self-consistent tests while silently misleading users.

StatOxide treats **mature statistical ecosystems** as authoritative numerical oracles across every modeling domain.

---

## 1. Four Verification Pillars

Every vertical wave (**Waves 1–5**) must clear four independent verification gates before merge:

1. **Authoritative Ecosystem Oracle Parity:** Numerical comparison against golden reference vectors from NIST StRD, Python statistical libraries, R CRAN packages, and Stata.
2. **Mathematical & Property-Based Invariants:** Equivariance, identities (e.g., Frisch-Waugh-Lovell, score zero at MLE, gradient/HVP consistency), positive-semidefiniteness, monotonicity, and adversarial conditioning/missing-data stress tests.
3. **Reproducible Performance Benchmarks:** Rust `criterion` micro/kernel benchmarks plus end-to-end Python wall-clock speedup benchmarks (including data ingestion and result marshaling).
4. **Automated Architecture, Lint & Supply-Chain Gates:** Strict Clippy ratchet, [tools/policy.toml](../../../tools/policy.toml) + [tools/check_policy.py](../../../tools/check_policy.py) tier/hygiene enforcement, and [deny.toml](../../../deny.toml) license/advisory audits.

---

## 2. Authoritative Oracle Matrix

| Crate | Authoritative Reference Oracles | Key Verification Focus |
| :--- | :--- | :--- |
| `so-special` | `scipy.special`, Boost.Math reference tables, R `stats` | Extreme tail accuracy, ULP/relative error, underflow/overflow scaling, inverse CDF round-trips, polygamma derivatives |
| `so-linalg` | LAPACK/SciPy reference results, exact Hilbert/ill-conditioned test matrices | Pivoted QR rank determination, SVD singular values, Cholesky/LDLT inertia, sparse solver residuals |
| `so-optim` | `scipy.optimize`, analytic KKT conditions, Netlib/LP-QP reference instances | First/second-order optimality, active-set box constraints, Mehrotra IPM duality gap & primal/dual feasibility |
| `so-dist` | `scipy.stats`, R `stats` | Log-PDF/PMF, CDF/SF/ICDF across extreme tails, moments, entropy, KS/chi-square goodness-of-fit on samplers |
| `so-stats` | NIST StRD (Univariate & ANOVA), `scipy.stats`, R `stats` | Moments on ill-conditioned shifts (e.g., `Michelso`, `NumAcc1–4`), exact/asymptotic test stats & $p$-values, CUPED/mSPRT, BH/BY/Romano-Wolf, conformal coverage |
| `so-reg` | NIST StRD (Linear/Nonlinear Reg: `Norris`, `Pontius`, `Filip`, `Longley`, `Wampler`), `statsmodels`, R `stats`/`MASS`/`sandwich`/`lmtest`/`quantreg`/`nlme`/`lme4`/`mgcv`/`glmnet`, Stata | Point estimates, log-likelihood/deviance/AIC/BIC, HC0–HC3/HAC/Driscoll-Kraay/multi-way cluster SEs (including small-sample DoF corrections), QuantReg LP, MixedLM REML/ML, GAM GCV/REML, Lasso paths |
| `so-panel` | `linearmodels`, R `fixest`/`did`/`rdrobust`/`synthdid`, Stata (`reghdfe`, `ivreg2`, `csdid`, `rdrobust`) | Multi-way HDFE absorption & DoF adjustment, 2SLS/LIML/Fuller/GMM/CUE/JIVE/UJIVE/Hansen $J$/GMM $C$-statistics, Staggered DiD group-time ATTs & event-study aggregation, SDID weights, RDD MSE-optimal bandwidths & bias-corrected CIs |
| `so-tsa` | `statsmodels.tsa`, `arch`, R `forecast`/`rugarch`/`urca`/`vars`/`dlm` | Exact Kalman log-likelihood & smoothed states, ARIMA/SARIMAX roots & forecasts, VAR/SVAR IRFs & FEVD, Johansen trace/max-eigen, STL/HP, ADF/KPSS/PP critical values, GARCH/EGARCH/GJR/APARCH/FIGARCH/DCC conditional variance & QML SEs |
| `so-survival` | `lifelines`, R `survival`/`cmprsk`, Stata (`stcox`, `streg`, `stcrreg`) | KM survival & Greenwood/log-log CIs, weighted Log-Rank, Cox PH Breslow/Efron partial likelihood, strata & time-varying covariates, Schoenfeld residuals, AFT parameterizations, Fine-Gray subdistribution hazards |
| `so-multivar` | `scipy`, R `lavaan`/`MASS`/`psych`/`VineCopula`/`ismev` | PCA/PPCA/SparsePCA loadings & variance explained, EFA/CFA/SEM ML fit indices (CFI/TLI/RMSEA/SRMR), GMM EM log-likelihoods, MANOVA Pillai/Wilks/Hotelling/Roy, Copula Kendall $\tau$ / tail dependence, GEV/GPD return levels |
| `so-learners` | R `grf`/`glmnet`, reference synthetic DGPs | Honest splitting invariance, out-of-bag variance & CI coverage of GRF Causal/Quantile/IV Forests, CV regularization paths, Histogram GBDT split equivalence & loss monotonicity |
| `so-causal` | `dowhy`, `doubleml`, `econml`, R `grf`/`sensemakr` | `d`-separation & `do`-calculus identification graph equivalence, E-value & Cinelli-Hazlett $R^2$ bounds, AIPW/TMLE influence-function SEs, DoubleML cross-fitted Neyman-orthogonal scores (PLR/PLIV/IRM/IIVM/DiD), CATE/BLP/GATES recovery |
| `so-autodiff` | Finite differences (central/complex-step), analytic Jacobians/Hessians | Forward-mode tangents, reverse-mode adjoints, HVP accuracy to near machine precision, zero heap allocation during compiled graph evaluation |
| `so-bayes` | `pymc`, `arviz`, conjugate analytic posteriors, Simulation-Based Calibration (SBC) | Conjugate posterior exact moments, MCMC convergence ($\hat{R} < 1.01$, Bulk/Tail ESS, zero divergences on standard geometries), ADVI/Pathfinder ELBO & posterior recovery, ArviZ parity on rank $\hat{R}$, ESS, PSIS-LOO ($\hat{k}$), and WAIC |

---

## 3. Golden Reference Vector Workflow

To guarantee fast, deterministic, offline Rust CI while maintaining continuous parity with external statistical ecosystems:

1. **Offline Golden Fixtures:** Compact, version-pinned golden reference vectors (inputs + oracle package version + expected estimates, SEs, log-likelihoods, and diagnostics) are stored as structured test fixtures alongside crate integration tests so `just test-rust` (`cargo test --workspace --exclude so-py`) runs completely offline without requiring R, Stata, or heavy Python packages.
2. **Reproducible Oracle Generation Scripts:** Every golden fixture is paired with a deterministic generator script documenting exact dataset seeds, oracle library versions, and degrees-of-freedom conventions (e.g., HC1 vs. HC3, Breslow vs. Efron, ML vs. REML).
3. **Live Cross-Ecosystem Parity Suite:** End-to-end Python parity harnesses (`py-statoxide/tests/oracles/`) and R `testthat` parity suites (`r-statoxide/tests/testthat/`) execute StatOxide side-by-side against live Python and R oracles on shared datasets to verify both numerical fidelity and zero-copy boundary correctness.
4. **`so-r2` 3-Way Mature-R Triangulation:** For the R-to-Rust contributor compiler (`crates/so-r2/`), unmodified R estimators are traced via live `Rscript --vanilla`, compiled to Rust (with automatic `so-autodiff` `ReverseGraph` / `ForwardDual` gradients for `optim(..., gr = NULL)`), compiled under `rustc --edition 2024 --test -D warnings`, and numerically triangulated simultaneously against live mature R (`stats`, `MASS`, `survival`) and native StatOxide domain crates (`so-reg`, `so-survival`, `so-multivar`, `so-tsa`).

---

## 4. Numerical Tolerance Standards

Tolerances are chosen from numerical analysis principles based on problem conditioning, convexity, and stochasticity—never loosened arbitrarily to hide discrepancies:

| Problem Class | Primary Metric | Target Tolerance | Notes |
| :--- | :--- | :--- | :--- |
| **Special functions (`so-special`)** | Relative error (interior) / tail log-error | $\le 10^{-13}$ (interior), $\le 10^{-11}$ (extreme tails) | Evaluated against extended-precision / `scipy.special` / Boost references |
| **Dense linalg & exact AD (`so-linalg`, `so-autodiff`)** | Relative residual / derivative error | $\le 10^{-12} \cdot \kappa(A)$ (linalg), $\le 10^{-12}$ (AD vs. analytic) | HVP verified against central finite differences ($\le 10^{-7}$) and analytic Hessians ($\le 10^{-12}$) |
| **Well-conditioned OLS, WLS, GLS, HDFE, 2SLS** | Relative parameter & SE error | $\le 10^{-10}$ (well-conditioned), NIST certified digits on ill-conditioned sets | Includes exact NIST StRD certified digit benchmarks (`Longley`, `Filip`, `Wampler`) |
| **Convex MLE (GLM, Logit/Probit, Cox PH, Ridge/Lasso, QuantReg LP)** | Relative parameter, log-lik & SE error | $\le 10^{-7}$ to $10^{-9}$ (params/log-lik), $\le 10^{-6}$ (SEs) | Must match identical link, tie-handling, penalty scaling, and small-sample DoF conventions |
| **Non-convex MLE / State-Space (ARIMA, GARCH, MixedLM/GLMM, SEM, Copulas, EVT)** | Relative log-likelihood & parameter error | $\le 10^{-6}$ (log-lik), $\le 10^{-4}$ to $10^{-5}$ (params/SEs) | Accounts for local curvature flatness and optimizer stopping criteria |
| **Cross-fitted ML / Resampling / Forests (`so-learners`, `so-causal`, `so-stats` bootstrap)** | Fixed-fold deterministic parity or asymptotic coverage | Exact on fixed nuisance predictions ($\le 10^{-8}$); empirical 95% CI coverage within $[0.93, 0.97]$ across Monte Carlo replications | Separates orthogonal-score algebra (exact) from tree/split stochasticity (distributional) |
| **Bayesian MCMC / VI (`so-bayes`)** | MCSE-normalized posterior error & diagnostic parity | $\|\hat{\mu} - \mu_{\text{ref}}\| \le 3 \cdot \text{MCSE}$, rank $\hat{R} < 1.01$, Bulk/Tail ESS $\ge 400$, ArviZ diagnostic parity $\le 10^{-6}$ on identical draws | Paired with conjugate analytic checks and Simulation-Based Calibration (SBC) |

Any intentional convention difference from an external oracle (for example, default finite-sample cluster DoF adjustment or ARIMA constant parameterization) must be explicitly documented in the crate's specification under [docs/developer/specifications/](../specifications/README.md).

---

## 5. Property-Based & Adversarial Invariant Suite

Beyond oracle comparisons, every crate must verify structural invariants across randomized inputs:

- **Algebraic identities:** Frisch-Waugh-Lovell (FWL) exactness for OLS/HDFE; score vector near zero at converged MLE; equivalence of WLS and transformed OLS; log-likelihood additivity on independent samples.
- **Equivariance & invariance:** Location/scale equivariance of regression coefficients, quantiles, and residuals; row-permutation invariance of i.i.d. estimators; column-scaling stability.
- **Valid statistical objects:** Positive semidefiniteness of all covariance matrices (including multi-way clustered/HAC with explicit eigenvalue diagnostics where applicable); monotonicity and $[0, 1]$ bounds of CDFs, survival curves, and ROC/conformal intervals; valid probability simplex sums.
- **Adversarial & failure-mode tests:** Rank-deficient / perfectly collinear design matrices, quasi-complete separation in Logit/Cox, $n < p$ regimes, constant columns, single-cluster inputs, extreme scales ($10^{-12}$ and $10^{12}$), `NaN`/`Inf` rejection, and graceful non-convergence errors (`SoError`) with zero panics.

---

## 6. Benchmarking & Performance Gates

Performance is measured at two levels in every wave:

1. **Rust Kernel & Domain Microbenchmarks (`criterion`):**
   - Tracks latency, throughput, scaling across $(n, p, K)$, multi-core Rayon speedup, and heap allocations.
   - Enforces zero-allocation hot evaluation loops in `so-autodiff` and iterative solver kernels.
2. **End-to-End Python Wall-Clock Benchmarks:**
   - Benchmarks full Python user workflows—starting from NumPy arrays or Polars/Pandas/PyArrow DataFrames and ending with fitted results and standard errors—against `scipy`, `statsmodels`, `linearmodels`, `arch`, `lifelines`, `doubleml`, `econml`, and `pymc`.
   - Verifies that zero-copy NumPy/Arrow PyCapsule ingestion eliminates boundary overhead rather than masking slow marshaling.

---

## 7. Automated Policy, Lint &amp; Supply-Chain Gates

Every commit and pull request must pass automated repository-wide checks (orchestrated via [justfile](../../../justfile)):

- **Architecture &amp; Hygiene Gate:** `just policy` (`python3 tools/check_policy.py`) validates the declarative rules in [tools/policy.toml](../../../tools/policy.toml) (strict 3-tier dependency DAG, forbidden dependencies such as `statrs` / system BLAS / C++ ML FFI, and OSS-clean repository hygiene).
- **Strict Lint Ratchet:** `just fmt` and `just lint` (`cargo clippy --workspace --lib --no-deps -- -D warnings` + `ruff check`) enforce zero warnings, no panics/unwraps in library code, and documented `unsafe` boundaries.
- **Rustdoc &amp; Static Docs Site Gates:** `just doc-check` (`RUSTDOCFLAGS="-D warnings" cargo doc --workspace --exclude so-py --no-deps`) and `just docs-site` (`python3 tools/build_docs_site.py --verify`) enforce zero broken intra-doc links, zero broken HTML links/assets, and zero OSS leaks.
- **Supply-Chain &amp; License Gate:** `just deny` (`cargo deny check advisories bans sources licenses`) validates [deny.toml](../../../deny.toml) for `MIT OR Apache-2.0`-compatible licenses, security advisories, and banned crates (**54** external Cargo packages in `0.8.0`, down from `137` in `0.6.0`; `LinearSpan 0.1.6` + `ArborSum 0.3.0`; **0** `rand` crates).
- **Test, Oracle &amp; Line-Coverage Gates:** `just test-rust` (`cargo test --workspace --exclude so-py`), `just test-py`, `just oracle` (`pytest -m oracle` via `benches/` isolated Python `3.12.12` `uv` env), `just coverage-audit`, and `just cov-rust && just cov-py && just cov-check` run offline golden vectors, V1–V18 adversarial boundary suites, live cross-ecosystem oracle parity checks, and non-regressing line-coverage floors (`84.75%` Rust / `55.40%` Python).

---

## 8. Verified Cross-Ecosystem Inventory (`0.8.0` Workspace + `r-statoxide`)

Across the **21-crate** `StatOxide` `0.8.0` workspace and the companion **`EthanNOV56/r-statoxide`** R repository (`0.5.0` on R-universe; `0` Tier-A parity gaps across `672` exports in sibling checkout), verification spans **944 Rust tests** (**942** unit/integ + **2** doctests, `84.75%` Rust line coverage), **58/58 Python unit/Arrow/surface tests** (`55.40%` Python line coverage), **784/784 full-suite live Python/R ecosystem oracles** across **32** oracle files (`benches/` Python `3.12.12` `uv` env), and **1,580 R `testthat` tests** (`R CMD check` `0/0/0`), catalogued in the **[Public Verification Corpus (V1–V18)](../../verification/README.md)**:

| Verification Layer | Suite Count &amp; Scope | Verified Count | Location |
| :--- | :--- | :---: | :--- |
| **Live External Oracle Suites (Python &amp; R)** | **32** cross-ecosystem suites (`520` test functions) running side-by-side against `SciPy`, `statsmodels`, `linearmodels`, `pyfixest`, `arch`, `scikit-learn`, `LightGBM`, `XGBoost`, `DoWhy`, `DoubleML`, `EconML`, `lifelines`, `PyMC`, `nutpie`, `ArviZ`, `Clarabel`, `mpmath`, live `R` (`stats`, `MASS`, `sandwich`, `lmtest`, `survival`), and NIST StRD | **784/784** (`0` failed, `0` skipped, `0` xfailed) | `py-statoxide/tests/oracles/test_*.py` |
| **Rust Unit, Offline Ecosystem, V1–V18 &amp; `so-r2` Tests** | Core unit tests + **16** offline `ecosystem_*.rs` suites (incl. NIST StRD) + **11/11** `RowMajor` matrix crates + Wave A1–A4, composable-inference, block-bootstrap, cross-domain, numerical-hardening, external-plugin &amp; GH `#16`–`#18` suites + **26** `so-r2` compiler &amp; live-R triangulation tests | **944** (**942** unit/integ + **2** doctests; `4` extended `#[ignore]`; **84.75%** line cov) | `crates/*/src/**`, `crates/*/tests/*.rs` |
| **Python Surface, Arrow &amp; Policy Tests** | Zero-copy Arrow PyCapsule interop (Polars, PyArrow, Pandas, `to_arviz()`), AST-verified `.pyi` stub parity across all **16** native submodules (incl. **`statoxide.post`**) + `statoxide.bayes_dsl` (**685** API symbols, **679/679** submodule Symbol Oracles, `0/16` drift), frozen rich handles, and workspace policy guard checks | **58/58** (**55.40%** Python line cov) | `py-statoxide/tests/{test_surface.py, test_arrow_interop.py, test_policy_guard.py}` |
| **Companion R Package (`r-statoxide`) Verification** | Memory/`NA` sentinel hygiene, `{nanoarrow}` zero-copy interop, `so-formula` parity, S3/`{broom}` contracts, `so$infer`, and live R parity tests (`0` Tier-A parity gaps across `672` exports in sibling checkout), plus clean `R CMD check` (`0` errors / `0` warnings / `0` notes) | **1,580** (`R CMD check` `0/0/0`) | `https://github.com/EthanNOV56/r-statoxide` (`tests/testthat/`) |
| **`--release` Benchmark Suites** | Unified pure-Rust Layer-1 suites (`crates/so-bench/src/suites/*.rs`, **161** cases, **11/11** dual-layout) plus **17** Python benchmark scripts (**16** rival-paired covering **189/679** symbols + `1` self-only regression) under symmetric `1T`/`4T` budgets | **17 Rust suites (161 cases) + 17 Python scripts + V1–V18** | `crates/so-bench/`, `benches/bench_*.py`, [Reproducibility Manifest](../../verification/reproducibility-manifest.md) |

---

## Related Documentation

- [Public Verification Corpus (V1–V18)](../../verification/README.md)
- [Architecture Overview](overview.md)
- [ADR-001: First-Principles Statistical Workspace](../decisions/ADR-001-first-principles-statistical-workspace.md)
- [ADR-002: Native R Surface (`r-statoxide`) &amp; Pure-Rust R-to-Rust Compiler (`so-r2`)](../decisions/ADR-002-r-surface-and-so-r2-compiler.md)
- [Crate Specifications](../specifications/README.md) &bull; [so-r2 Spec](../specifications/surface/so-r2.md) &bull; [r-statoxide Spec](../specifications/surface/r-statoxide.md)
- [Algorithm Design Notes](../algorithms/README.md)
- [Developer Documentation](../README.md)
