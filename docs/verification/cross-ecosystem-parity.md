# Cross-Ecosystem Parity Verification

StatOxide validates its numerical kernels and modeling domains against independent reference implementations across Python, R, and NIST StRD—both offline in Rust CI and live in cross-ecosystem Python and R suites.

---

## 1. Authoritative Reference Ecosystems

| StatOxide Layer / Crate | Independent Reference Oracles | Offline Rust Suite | Live Python Oracle Suite |
| :--- | :--- | :--- | :--- |
| **`so-special`** | `scipy.special`, Boost.Math reference tables, R `stats` | [`ecosystem_special.rs`](../../crates/so-special/tests/ecosystem_special.rs) | `test_wave1_kernel_oracles.py`, `test_ecosystem_wave1_kernel.py`, `test_ecosystem_wave1_extended.py` |
| **`so-linalg`** | LAPACK / `scipy.linalg`, Hilbert &amp; ill-conditioned systems | [`ecosystem_linalg.rs`](../../crates/so-linalg/tests/ecosystem_linalg.rs) | `test_wave1_kernel_oracles.py`, `test_ecosystem_wave1_kernel.py`, `test_ecosystem_wave1_extended.py` |
| **`so-autodiff`** | 4-point central finite differences, `HyperDual`, exact analytic Jacobians/Hessians | [`ecosystem_autodiff.rs`](../../crates/so-autodiff/tests/ecosystem_autodiff.rs) | Tested directly via Rust &amp; `so-bayes` / `so-r2` AD suites |
| **`so-optim`** | `scipy.optimize`, analytic KKT conditions, Netlib LP/QP references | [`ecosystem_optim.rs`](../../crates/so-optim/tests/ecosystem_optim.rs) | `test_wave1_kernel_oracles.py`, `test_ecosystem_wave1_kernel.py`, `test_ecosystem_wave1_extended.py` |
| **`so-dist`** | `scipy.stats`, R `stats` | [`ecosystem_dist.rs`](../../crates/so-dist/tests/ecosystem_dist.rs) | `test_wave1_kernel_oracles.py`, `test_ecosystem_wave1_kernel.py`, `test_ecosystem_wave1_extended.py` |
| **`so-formula`** | R `stats::model.matrix`, `splines::bs` / `splines::ns`, `patsy` | [`ecosystem_formula.rs`](../../crates/so-formula/tests/ecosystem_formula.rs) | `test_wave1_kernel_oracles.py`, `test_ecosystem_wave1_kernel.py`, `test_ecosystem_wave1_extended.py` |
| **`so-infer`** | R `stats::lm`, `stats::glm`, `sandwich` (`vcovHC`, `vcovCL`, `NeweyWest`, `vcovHAC`), `lmtest::coeftest`, `boot`, `statsmodels` (`OLS`/`WLS`/`GLM`), `scipy.stats.bootstrap`, `arviz` | [`autoinference_consumer.rs`](../../crates/statoxide/tests/autoinference_consumer.rs) + `phase2..5_*.rs` | [`test_autoinference_oracles.py`](../../py-statoxide/tests/oracles/test_autoinference_oracles.py) |
| **`so-stats`** | **NIST StRD** (Univariate &amp; ANOVA: `Michelso`, `NumAcc1–4`, `SiRstv`), `scipy.stats`, `statsmodels`, R `stats` / `boot` | [`ecosystem_stats_nist.rs`](../../crates/so-stats/tests/ecosystem_stats_nist.rs) | `test_wave2_stats_reg_oracles.py`, `test_ecosystem_wave2_stats_reg.py`, `test_ecosystem_wave2_extended.py` |
| **`so-reg`** | **NIST StRD** (`Norris`, `Pontius`, `Filip`, `Longley`, `Wampler`), `statsmodels`, R `stats` / `MASS` / `sandwich` / `lme4` / `quantreg` / `glmnet` / `mgcv` | [`ecosystem_reg_nist.rs`](../../crates/so-reg/tests/ecosystem_reg_nist.rs) | `test_wave2_stats_reg_oracles.py`, `test_ecosystem_wave2_stats_reg.py`, `test_ecosystem_wave2_extended.py` |
| **`so-panel`** | `linearmodels`, R `fixest` / `did` / `rdrobust` / `synthdid` | [`ecosystem_panel.rs`](../../crates/so-panel/tests/ecosystem_panel.rs) | `test_wave3_panel_tsa_oracles.py`, `test_ecosystem_wave3_panel_tsa.py`, `test_ecosystem_wave3_to_5_extended.py` |
| **`so-tsa`** | `statsmodels.tsa`, `arch`, `scipy.signal`, R `stats` / `forecast` / `vars` / `rugarch` | [`ecosystem_tsa.rs`](../../crates/so-tsa/tests/ecosystem_tsa.rs) | `test_wave3_panel_tsa_oracles.py`, `test_ecosystem_wave3_panel_tsa.py`, `test_ecosystem_wave3_to_5_extended.py` |
| **`so-learners`** | `scikit-learn`, `lightgbm`, R `grf` / `glmnet` | [`ecosystem_learners.rs`](../../crates/so-learners/tests/ecosystem_learners.rs) | `test_wave4_causal_oracles.py`, `test_ecosystem_wave4_learners_causal.py`, `test_ecosystem_wave3_to_5_extended.py` |
| **`so-causal`** | `dowhy`, `doubleml`, `econml`, R `grf` / `sensemakr` / `policytree` | [`ecosystem_causal.rs`](../../crates/so-causal/tests/ecosystem_causal.rs) | `test_wave4_causal_oracles.py`, `test_ecosystem_wave4_learners_causal.py`, `test_ecosystem_wave3_to_5_extended.py` |
| **`so-survival`** | `lifelines`, R `survival` / `flexsurv` / `cmprsk` | [`ecosystem_survival.rs`](../../crates/so-survival/tests/ecosystem_survival.rs) | `test_wave5_bayes_survival_multivar_oracles.py`, `test_ecosystem_wave5_surv_mv_bayes.py`, `test_ecosystem_wave3_to_5_extended.py` |
| **`so-multivar`** | `scipy`, `scikit-learn`, R `lavaan` / `MASS` / `VineCopula` | [`ecosystem_multivar.rs`](../../crates/so-multivar/tests/ecosystem_multivar.rs) | `test_wave5_bayes_survival_multivar_oracles.py`, `test_ecosystem_wave5_surv_mv_bayes.py`, `test_ecosystem_wave3_to_5_extended.py` |
| **`so-bayes`** | `pymc`, `arviz`, exact conjugate posteriors | [`ecosystem_bayes.rs`](../../crates/so-bayes/tests/ecosystem_bayes.rs) | `test_wave5_bayes_survival_multivar_oracles.py`, `test_ecosystem_wave5_surv_mv_bayes.py`, `test_ecosystem_wave3_to_5_extended.py` |

---

## 2. NIST StRD Certified-Digit Benchmarks (Offline Rust CI)

StatOxide embeds classic ill-conditioned NIST Statistical Reference Datasets directly in offline Rust integration tests (`just test-rust`, requiring no network or external runtime):

- **Univariate &amp; ANOVA (`crates/so-stats/tests/ecosystem_stats_nist.rs`):** Shifts and extreme-offset variance tests (`NumAcc1`–`NumAcc4`, `Michelso`, `SiRstv`) verify two-pass / compensated moments and F-statistics without catastrophic cancellation.
- **Linear &amp; Polynomial Regression (`crates/so-reg/tests/ecosystem_reg_nist.rs`):** `Norris`, `Pontius`, `Longley`, `Wampler1`–`Wampler4`, and degree-10 `Filip` verify rank-revealing column-pivoted QR (`ColPivQrSolver`) with power-of-two column equilibration against NIST certified coefficients, standard errors, and residual sums of squares.

---

## 3. `so-r2` 10-Estimator Mature-R 3-Way Triangulation (V10)

In [`crates/so-r2/tests/ecosystem_triangulation.rs`](../../crates/so-r2/tests/ecosystem_triangulation.rs) and [`crates/so-r2/tests/dogfood_e2e.rs`](../../crates/so-r2/tests/dogfood_e2e.rs), **26 Rust tests** verify the pure-Rust R-to-Rust compiler (`so-r2`) via live 3-way triangulation comparing:
1. **Live R Ground Truth** (`Rscript --vanilla` invoking `stats`, `MASS`, `survival`, `sandwich`),
2. **`so-r2` Compiled Rust** (compiled with `rustc --edition 2024 --test -D warnings`, `#![forbid(unsafe_code)]`, zero `unwrap()`/`expect()`/`panic!`, with automatic `so-autodiff` `ReverseGraph` or `ForwardDual` gradients for unannotated `optim(..., gr = NULL)`), and
3. **Native StatOxide Domain Crates** (`so-reg`, `so-survival`, `so-multivar`, `so-tsa`, `so-infer`) on identical inputs.

| # | Estimator | Live R Ground Truth | `so-r2` Lowering / AD Mode | Native StatOxide Crate | Max Diff (`so-r2` vs. R) |
| :-: | :--- | :--- | :--- | :--- | ---: |
| 1 | OLS + MacKinnon–White HC3 SEs | `stats::lm` + exact HC3 | QR / matrix contractions | `so-reg::OlsModel` | `< 1e-11` |
| 2 | Weighted Least Squares (WLS) | `stats::lm(..., weights = w)` | Weighted QR | `so-reg::WlsModel` | `< 1e-11` |
| 3 | Poisson GLM (IRLS) | `stats::glm(poisson)` | Iterative IRLS | `so-reg::GlmModel` | `< 1e-10` |
| 4 | Binomial Logistic GLM (IRLS &amp; MLE) | `stats::glm(binomial)` | IRLS (`softplus`) &amp; **`ReverseGraph` AD** | `so-reg::GlmModel` | `< 1e-12` |
| 5 | Huber Robust M-Estimator | `MASS::rlm(psi.huber)` | IRLS &amp; piecewise **`ForwardDual` AD** | `so-reg::RlmModel` | `< 1e-11` (IRLS) / `< 1e-8` (AD) |
| 6 | Cox PH Partial Log-Likelihood (Breslow) | `survival::coxph(ties = "breslow")` | Unannotated `optim` &rarr; **`ReverseGraph` AD** | `so-survival::CoxPhModel` | `< 1e-12` |
| 7 | Weibull AFT Survival MLE | `survival::survreg(dist = "weibull")` | Unannotated `optim` &rarr; **`ReverseGraph` AD** | `so-survival::AftModel` | `< 1e-10` |
| 8 | PCA via Thin SVD (centered &amp; scaled) | `stats::prcomp(..., scale. = TRUE)` | `SvdSolver::factor_thin` | `so-multivar::Pca` | `< 1e-11` |
| 9 | Linear Discriminant Analysis (LDA) | `MASS::lda` | `logsumexp` + covariance | `so-multivar::LdaModel` | `< 1e-11` |
| 10a | GARCH(1,1)-Normal QML | Live R analytical-gradient QML | Recurrent-loop `optim` &rarr; **`ReverseGraph` AD** | `so-tsa::GarchModel` | `< 1e-7` |
| 10b | AR(2) Yule–Walker &amp; AR(1) Exact MLE | `stats::ar.yw` &amp; `stats::arima(..., method = "ML")` | Levinson–Durbin &amp; **`ReverseGraph` AD** | `so-tsa::{yule_walker, ArimaModel}` | `< 1e-11` (YW) / `< 1e-6` (AR(1)) |
| 11 | Poisson QMLE `--infer-adapter` | `stats::glm(poisson)` + `sandwich::{vcovHC, NeweyWest}` | Unannotated `optim` &rarr; **`ReverseGraph` AD** + `Estimate` &amp; `ResamplingPlan` adapters | `so-infer` (`HC0`, `HAC`, paired BCa, `EvidenceReport`) | `< 1e-5` (live R) |

---

## 4. Three-Way Rust &harr; Python &harr; R Surface Parity

Because `statoxide` (Rust), `so-py` (Python `abi3-py311`), and companion [`r-statoxide`](https://github.com/EthanNOV56/r-statoxide) (`savvy` + `{nanoarrow}`) bind directly to the same pure-Rust `kernel` and `domain` crates with zero duplicated statistical math:

- **Single Formula Truth (`so-formula`):** Wilkinson–Rogers contrasts (`Treatment`, `Sum`, `Helmert`, orthogonal `Poly`), clamped B-splines, natural cubic splines, and `fixest`-style HDFE blocks produce identical design matrices across Rust `TableView`, Python Arrow PyCapsule tables (Polars, PyArrow, Pandas), and R `data.frame` / `{nanoarrow}` inputs.
- **Bit-Frozen Deterministic RNG (`so-core::SoRng`):** Replacing external `rand` / `rand_chacha` with a self-owned pure-Rust RFC-8439 ChaCha8 generator guarantees identical draws across platforms, languages, and Rayon thread counts (`1` vs `4` threads) for identical seeds.
- **Zero-Copy Boundary Audits:** Python Arrow PyCapsule ingestion (`py-statoxide/tests/test_arrow_interop.py`), 3-place AST `.pyi` stub parity (`py-statoxide/tests/test_surface.py`), and R `NA_integer_` / `NA_logical_` / `NA_real_` sentinel hygiene (`r-statoxide/tests/testthat/`) ensure language wrappers never silently coerce or distort numerical inputs.

---

[Back to Verification Corpus](README.md) &bull; [Composable Inference &amp; Resampling](composable-inference-and-resampling.md) &bull; [Adversarial Numerical Boundaries (V1–V18)](adversarial-numerical-boundaries.md)
