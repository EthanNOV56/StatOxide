# Composable Inference, Multi-Stage Pullbacks &amp; Resampling Verification

StatOxide's `so-infer` kernel unifies three distinct inference paradigms—**first-order asymptotic influence-function propagation**, **cross-domain paired nonparametric resampling**, and **joint Bayesian posterior pairing**—under a shared nominal identity model and a single machine-readable `EvidenceReport` schema (`schema_version = 1`). This document summarizes the mathematical reference checks and CI suites verifying every layer.

---

## 1. Multi-Stage Reverse-Mode Pullbacks (`OlsStage`, `LogitStage`, External `PoissonStage`)

When predictions or residuals from a fitted Stage-1 model enter a Stage-2 mean, counterfactual contrast, or generated-regressor OLS regression, treating Stage-1 parameters $\hat\beta$ as fixed drops the upstream score Jacobian and badly corrupts HC0, CR0, and HAC standard errors.

StatOxide propagates Stage-1 uncertainty through the model-agnostic `so_infer::UpstreamPullback` trait and `GeneratedColumn` handle without forming $N \times N$ matrices or refitting Stage 1:

### 1.1 Exact Training-Sample Score Identities
- **Intercept OLS Residual Mean (`phase2_multistage.rs`):** On the 8-row exact-rational fixture, `residual_mean_estimate` on the full Stage-1 fitting sample cancels to exact `InferenceStatus::Degenerate` (`0.0` value and `0.0` SE, verified with no arbitrary zero threshold), while on the subset `[18, 9, 70, 41]` the exact rational HC0 and CR0 variances match closed-form algebra and reject frozen-upstream negative controls.
- **Canonical Bernoulli Logit &amp; External Poisson QMLE Score Identities (`phase2c_logit_and_coverage.rs`, `phase5_external_plugin.rs`):** For canonical intercept models, `mean_generated(mu_train)` satisfies $\bar{\hat\mu}_F = \bar y_F$ and exact per-unit contribution cancellation $c_i^{\text{direct}} + c_i^{\text{pullback}} = (y_i - \bar y_F)/m_F$, verified to `< 1e-13` (measured `3.47e-18` max component difference on the 60-unit external Poisson QMLE fixture).

### 1.2 Independent Stacked-LU &amp; Case-Weight Finite-Difference Oracles
Every multi-stage target is independently verified against **both** an asymmetric stacked M-estimation LU solve and $2N$ central case-weight finite-difference refits:

| Fixture &amp; Stage-1 Producer | Targets Verified | Max Diff vs. Stacked LU | Max Diff vs. Weighted FD Refits | Naive Frozen-Stage-1 SE Error | CI Test |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **96-unit / 12-cluster OLS Stage-1 + 3 Stage-2 branches** (`OlsStage`) | Prediction mean, residual mean, generated-regressor OLS slope + ratio (`480` unit components, `192` weighted refits) | `< 1e-13` | `< 1e-9` | Substantially misstated HC0/CR0 | [`phase2_multistage.rs`](../../crates/statoxide/tests/phase2_multistage.rs) |
| **48-unit / 8-cluster Bernoulli Logit Stage-1** (`LogitStage`) | Observed &amp; counterfactual RD/RR (`p(t=1) - p(t=0)`, `p(t=1)/p(t=0)`), Stage-2 OLS (`384` components, `96` weighted refits) | `< 1e-12` | `< 1e-9` | Under-states counterfactual SEs | [`phase2c_logit_and_coverage.rs`](../../crates/statoxide/tests/phase2c_logit_and_coverage.rs) |
| **60-unit / 12-cluster External Kernel-Only Poisson QMLE** (`ext_poisson_plugin` compiled via `rustc --crate-type rlib` linked ONLY against `{so_core, so_linalg, so_special, so_infer}`) | Counterfactual IRD (`1.163875`), Counterfactual IRR (`1.669351`), Stage-2 OLS $\hat\alpha_1$ (`0.687752`) across HC0, CR0, HAC, Driscoll–Kraay (`120` weighted refits) | `< 1e-12` | `< 1e-9` | **3.31×** under-stated (IRD), **5.48×** under-stated (IRR), **2.05×** over-stated (Stage-2 OLS) | [`phase5_external_plugin.rs`](../../crates/statoxide/tests/phase5_external_plugin.rs) |

### 1.3 Seeded Monte Carlo CR0 Coverage (`phase2c_logit_and_coverage.rs`)
- Two-tier seeded Monte Carlo coverage tests (`R = 250` default CI + `R = 2000` extended) verify empirical 95% CR0 confidence-interval coverage across cluster counts $G \in \{12, 30, 60\}$ for multi-stage OLS and Bernoulli Logit counterfactual pipelines, while explicitly demonstrating coverage collapse under frozen Stage-1 parameters.

---

## 2. Cross-Domain Paired `ResamplingPlan` &amp; BCa Bootstrap

Nonparametric resampling in `so-infer` binds every cross-domain bootstrap statistic to a nominal `Arc::ptr_eq`-identified `ResamplingPlan` (`IidUnits`, CSR `OneWayCluster`, or regular-axis `TimeBlock`), replaying deterministic counter-keyed `SoRng::replicate_stream` worlds with $O(m)$ scratch memory per Rayon worker thread:

- **External Ecosystem Parity (`phase4a_paired_bootstrap.rs`):**
  - Efron–Tibshirani `aircondit` ($n = 12$) matches R `boot` and SciPy `bootstrap(..., method='BCa')` to $\le 10^{-12}$.
  - Efron–Tibshirani `law` ($n = 15$) paired ratio `mean(GPA) / mean(LSAT)` matches direct joint ratio bootstrap at **0-ULP** bit equality across replicates, SE, and BCa endpoints.
- **Cross-Domain Pairing:**
  - `so_stats::bootstrap_subgroup_mean_with_plan` + `so_reg::OlsModel::bootstrap_with_plan` pair cleanly across the same nominal plan (`<= 1e-13` parity against joint reference).
  - Unbalanced `OneWayCluster` bootstrap uses exact variable-$M^{*(b)}$ frequency-multiplicity equilibrated WLS QR (matching expanded-row OLS to $\le 10^{-12}$ and preserving exact location-shift equivariance $\mathrm{SE}(y + 100) = \mathrm{SE}(y)$).
  - `TimeBlock` (`MovingBlock`, `CircularBlock`, `Stationary`) and Gonçalves (2011) `PanelTimeBlock` (CSR calendar multiplicities with exact row-permutation invariance) pair `so-stats`, `so-tsa`, and `so-reg` statistics through `BlockBootstrapPlan` across validated regular `TimeAxis` grids, compute stitch-bias-free Künsch Blocks-of-Blocks `bootstrap_acf_with_plan` and Sterbenz-anchored `bootstrap_sharpe_with_plan`/`bootstrap_sd_with_plan`, and explicitly reject unsupported BCa on dependent block schemes (`SoError::UnsupportedOperation`, [`slice6b_block_bootstrap.rs`](../../crates/statoxide/tests/slice6b_block_bootstrap.rs)).
- **Deterministic Failure Reduction:** Replicate failures (e.g., a singular resampled OLS design matrix) reduce deterministically to the smallest failing replicate index $b_{\min}$ across 1 vs. 4 Rayon threads.

---

## 2.5 Cross-Domain Composable Inference Bridges (`slice6c_cross_domain_infer.rs`)

Beyond `so-stats` and `so-reg`, `so-infer` bridges directly into causal, panel, and survival estimators without duplicating variance machinery:

- **DoubleML (`DmlPlr`, `DmlIrm` in `so-causal`):** Produces `so-infer::Estimate` handles with cluster-aware cross-fitting folds (preventing cross-fold cluster leakage), exact ATTE $p$-orthogonality score terms, and explicit rejection of non-overlapping or invalid fold structures.
- **Multi-Way HDFE Panel OLS (`PreparedFeOls` in `so-panel`):** Exposes `so-infer::Estimate` handles matching explicit LSDV and Driscoll–Kraay identities to machine precision while enforcing TWFE $X \mapsto X + F\Gamma$ invariance and Conley–Taber boundary guards.
- **Cox Proportional Hazards &amp; Time-Varying Models (`CoxPhModel`, `CoxTimeVarying` in `so-survival`):** Emits exact Breslow (1-pass prefix-sum with cluster-leverage guard) and Efron Lin–Wei score residuals matching R `survival::coxph(..., robust = TRUE)` to `<= 1e-16`, while rejecting monotone likelihood separation loudly.
- **Zero-Allocation Slice HAC (`hac_mean_test` in `so-infer`):** Shares the exact `hac_kernel_weight` engine (`Bartlett`/`Parzen`/`QuadraticSpectral`) with `Estimate::infer`, matching R `sandwich::NeweyWest` and `Estimate::infer` at **`1.438 µs`** ($n = 252, L = 5$, zero heap allocations).

---

## 3. Composable HAC &amp; Panel Driscoll–Kraay (`phase4b_hac_posterior_evidence.rs`)

Attaching a `TimeAxis` to a root `Sample` (`Sample::with_time_axis`) enables serial-correlation and spatial-temporal variance estimation across arbitrary single-stage, multi-stage pullback, subgroup (`where`), and ratio compositions without refitting:

- **Single-Stage Oracle Parity (Fixture H1):** Fixed-lag Bartlett (`NeweyWest`), Parzen, and Quadratic Spectral HAC match `statsmodels` and R `sandwich` (`vcovHAC` / `NeweyWest(..., prewhite = FALSE, adjust = FALSE)`) to `< 1e-13`.
- **Binary64 Dynamic-Range Scale Invariance (Fixture H2):** Power-of-two equilibration in both `so-infer` HAC reducers and `so-reg::andrews_ar1_bandwidth` preserves exact scale invariance across $[10^{-200}, 10^{200}]$ without underflow or overflow.
- **Asymmetric Two-Stage HAC &amp; Row-Permutation Invariance (Fixture H3):** Pulling back a Stage-1 model into a Stage-2 ratio matches a $2 \times 2$ asymmetric stacked HAC formula to `< 1e-14` and exhibits **0-ULP** invariance to arbitrary input row permutations once chronologically indexed by `TimeAxis`.
- **Subgroup Calendar Zero-Padding (Fixture H4):** Filtering to a sparse `where` subgroup pads inactive calendar dates with exact `0.0` scores before lag accumulation (preserving exact calendar lag separation), whereas row-compaction fabricates spurious adjacency and corrupts SEs by `> 10%`.
- **Panel Driscoll–Kraay (Fixture H5):** Cross-sectional period aggregation with lag `0` matches one-way `Cr0` clustered by time period to machine precision, while rejecting duplicate `(unit, time)` pairs or non-regular grids loudly.

---

## 4. Joint Bayesian Posterior Pairing &amp; `EvidenceReport` (`phase4b_hac_posterior_evidence.rs`)

- **Nominal `PosteriorDrawPlan`:** Every `so_bayes::InferenceData` carries a private `Arc`-identified `PosteriorDrawPlan`. Calling `idata.posterior_estimate("theta")` binds derived parameters (`a - b`, `a / b`, scalar transforms) to the exact `(n_chains, n_draws)` simulation run while rejecting independently simulated runs even with identical `(C, D, seed)`.
- **Single-Source-of-Truth Diagnostics:** Split rank-normalized $\hat R$, FFT Bulk/Tail ESS, MCSE, ETI, and Chen–Shao shortest contiguous HDI live once in `so-infer` and are shared directly by `so-bayes::diagnostics`, matching ArviZ on identical draw tensors.
- **Epistemic Split in `EvidenceReport` (`schema_version = 1`):** `Estimate::evidence`, `BootstrapEstimate::evidence`, and `PosteriorEstimate::evidence` emit lossless `serde_json` reports with strictly disjoint `verified_checks` (runtime numerical/identifiability checks actually executed) and `unverified_assumptions` (sampling, regularity, or identification conditions the runtime cannot test), strictly finite JSON numbers, and zero raw unit-ID, timestamp, contribution, replicate, or draw leakage.

---

[Back to Verification Corpus](README.md) &bull; [Cross-Ecosystem Parity](cross-ecosystem-parity.md) &bull; [Adversarial Numerical Boundaries (V1–V18)](adversarial-numerical-boundaries.md)
