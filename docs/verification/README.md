# StatOxide Public Verification Corpus

Statistical libraries earn trust through independent numerical verification, explicit failure contracts, and reproducible counterexamples—not marketing claims. This corpus catalogues the automated verification suites, numerical tolerance standards, and eighteen canonical adversarial boundary proofs (**V1–V18**) enforced continuously in StatOxide's test suite.

Every claim in this directory corresponds to an executable test target in this repository (`StatOxide`) or the companion R repository ([`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide)), under a deterministic 4-thread execution budget (`CARGO_BUILD_JOBS=4`, `RAYON_NUM_THREADS=4`).

---

## Corpus Contents

| Document | Focus |
| :--- | :--- |
| [Cross-Ecosystem Parity](cross-ecosystem-parity.md) | Live and offline parity against NIST StRD, SciPy, statsmodels, linearmodels, arch, scikit-learn, LightGBM, DoubleML, EconML, DoWhy, lifelines, PyMC/ArviZ, live R (`stats`, `MASS`, `sandwich`, `lmtest`, `survival`), and `so-r2` 3-way triangulation |
| [Composable Inference &amp; Resampling](composable-inference-and-resampling.md) | Multi-stage pullbacks (`OlsStage`, `LogitStage`, kernel-only external `PoissonStage`), Monte Carlo CR0 coverage, 0-ULP paired `ResamplingPlan` &amp; `BlockBootstrapPlan` (`PanelTimeBlock`, BoB-ACF), cross-domain DML / HDFE Conley–Taber / Cox PH Efron &amp; Breslow Lin–Wei, asymmetric 2-stage HAC &amp; `DriscollKraay`, joint `PosteriorEstimate`, and `EvidenceReport` (`schema_version = 1`) |
| [Adversarial Numerical Boundaries (V1–V18)](adversarial-numerical-boundaries.md) | Detailed mathematical hazards, verified counterexamples with pinned seeds and numbers, and StatOxide's explicit contracts and CI test targets |
| [Reproducibility Manifest](reproducibility-manifest.md) | Exact `just`, `cargo test`, `pytest`, and `Rscript` commands, thread/memory budgets, and verified `--release` latency and peak-RAM measurements |

---

## Verification scope (`0.8.0` Release Baseline)

The [reproducibility manifest](reproducibility-manifest.md) records the `0.8.0` verification commands, hardware/environment provenance, and historical `LinearSpan` migration comparisons.

| Verification Layer | Verified `0.8.0` Scope | Entry Point |
| :--- | :--- | :--- |
| **Rust Unit, Offline Ecosystem &amp; Integration Tests** | **944** passing tests (**942** unit/integ + **2** doctests; `4` extended `#[ignore]`; **84.75%** Rust line coverage across `174` files) across **20** non-`so-py` Rust crates: **16** offline `ecosystem_*.rs` suites (incl. NIST StRD), **11/11** matrix-taking crates with explicit `RowMajor` tests, Wave A1–A4 (`ADR-005`–`ADR-008`), composable inference / block-bootstrap / cross-domain / numerical-hardening / external-plugin / GH `#16`–`#18` suites, and **26** `so-r2` compiler + live-R triangulation tests | `just test-rust` |
| **Python Surface, Arrow PyCapsule &amp; Policy Tests** | **58/58** passing tests (**55.40%** Python line coverage) covering zero-copy Polars/PyArrow/Pandas Arrow PyCapsule interop (incl. `to_arviz()`), frozen rich handles, 3-place AST `.pyi` stub parity across all **16** native submodules (incl. **`statoxide.post`**) + `statoxide.bayes_dsl` (**685** API symbols, **679/679** submodule `.pyi` Symbol Oracles &amp; `0` Tier-A parity gaps), `statoxide.infer`, and workspace policy invariants | `just test-py` |
| **Live Cross-Ecosystem Oracle Suites** | **784/784** passing live external oracle tests across **32** oracle files (`520` test functions; `0` failed, `0` skipped, `0` xfailed) running side-by-side against SciPy, statsmodels, linearmodels, pyfixest, arch, scikit-learn, LightGBM, XGBoost, DoWhy, DoubleML, EconML, lifelines, PyMC, nutpie, ArviZ, Clarabel, `mpmath`, live R, and NIST StRD via the isolated Python `3.12.12` `benches/` `uv` env (`just sync-oracles`) | `just oracle` |
| **Unified Pure-Rust Layer-1 Benchmark Suite (`so-bench`)** | **161** registered cases across all **17/17** non-surface crates (`11/11` dual-layout `RowMajor` + `ColMajor` matrix suites), paired with **17** Python benchmark scripts (`16` rival-paired covering **189/679** symbols), verified under `CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4` | `just bench` |
| **Companion Native R Package (`r-statoxide`)** | **1,580** passing `testthat` assertions (`0.5.0` on R-universe; `0` Tier-A parity gaps across `672` exports in sibling checkout) + clean `R CMD check` (`0` errors / `0` warnings / `0` notes) | `Rscript -e "testthat::test_local()"` |
| **Static Policy, Supply Chain, Line-Coverage &amp; Rustdoc Gates** | `rustfmt`, strict `clippy -D warnings`, `ruff`, `cargo-deny` (`LinearSpan 0.1.6` + `ArborSum 0.3.0`, **54** external Cargo packages, **0** `rand` crates), `tools/check_policy.py` (`5/5` checks across **21** crates), `tools/coverage_report.py --verify` (`PASS` Gates 1–5), `tools/check_line_coverage.py --check` (`PASS` Gate 6: `84.75%` Rust / `55.40%` Python), `RUSTDOCFLAGS="-D warnings"`, and zero-Node HTML site link/hygiene verification | `just check`, `just coverage-audit`, `just cov-check`, `just doc-check`, `just docs-site` |

---

## Tolerance Tiers

Tolerances follow problem conditioning and estimation class rather than ad-hoc loosening:

| Problem Class | Target Tolerance | Reference Method |
| :--- | :--- | :--- |
| **Algebraic identities &amp; exact invariance** | Bit-exact (`0 ULP`) to $\le 10^{-14}$ | Exact rational arithmetic, row-permutation `to_bits()`, power-of-two scaling, score identities |
| **Special functions &amp; linear algebra / AD** | $\le 10^{-12}$ to $\le 10^{-13}$ (interior), $\le 10^{-11}$ (extreme tails) | Extended precision, `scipy.special`, LAPACK/SciPy, `HyperDual`, central FD |
| **Well-conditioned OLS, WLS, HDFE, 2SLS, HAC** | $\le 10^{-10}$ to $\le 10^{-13}$ (NIST certified digits on ill-conditioned sets) | NIST StRD, `statsmodels`, `linearmodels`, R `stats` / `sandwich` / `fixest` |
| **Convex MLE (GLM, Logit, Cox PH, QuantReg LP)** | $\le 10^{-7}$ to $\le 10^{-10}$ (params/log-lik), $\le 10^{-6}$ (SEs) | R `stats::glm`, `survival::coxph`, `statsmodels`, stacked LU / weighted FD |
| **Non-convex MLE / State-space (ARIMA, GARCH, SEM)** | $\le 10^{-6}$ (log-lik), $\le 10^{-4}$ to $\le 10^{-5}$ (params/SEs) | `statsmodels.tsa`, `arch`, `lavaan`, live R `stats::arima` |
| **Stochastic resampling &amp; Bayesian MCMC** | Exact on matched plans/draws; $\|\hat\mu - \mu\| \le 3\cdot\mathrm{MCSE}$, $\hat R < 1.01$ | Conjugate posteriors, ArviZ on identical draws, R `boot`, SciPy `bootstrap` |

---

## Canonical Benchmark &amp; Boundary Matrix (V1–V18)

| ID | Benchmark &amp; Crates | Mathematical / Numerical Hazard | Verified StatOxide Contract | Primary CI Target |
| :-: | :--- | :--- | :--- | :--- |
| **V1** | **Multi-Stage Pullback &amp; Score Identity** (`so-infer`, `so-reg`, `so-stats`) | Freezing Stage-1 $\hat\beta$ under-states counterfactual SEs by **2×–5.5×** and collapses CR0 coverage | Exact weighted-QR `UpstreamPullback` (`OlsStage`, `LogitStage`, external `PoissonStage`); score identity `< 1e-13`; matches stacked LU (`< 1e-12`) &amp; weighted FD (`< 1e-9`) | [`phase2_multistage.rs`](../../crates/statoxide/tests/phase2_multistage.rs), [`phase2c_logit_and_coverage.rs`](../../crates/statoxide/tests/phase2c_logit_and_coverage.rs), [`phase5_external_plugin.rs`](../../crates/statoxide/tests/phase5_external_plugin.rs) |
| **V2** | **Multi-Contrast Streaming vs. Squared Meat** (`so-reg`, `so-infer`) | Forming $\Omega = S^\top S$ squares dynamic range (underflowing $10^{-170}$ to false `Degenerate` / overflowing $10^{170}$) | Row-tiled multi-RHS projection into `OnlineScaledHypot` (`dlassq`) HC0 &amp; 2176-bit sparse superaccumulator CR0; bit-exact / `< 1e-14` parity with `Estimate::infer` | [`phase3a_multi_query.rs`](../../crates/statoxide/tests/phase3a_multi_query.rs) |
| **V3** | **HDFE Shared Preconditions &amp; Gram Inflation** (`so-linalg`, `so-panel`) | Demeaning $X$ once before per-outcome `NaN` / singleton filtering inflates $\tilde X_{S_m}^\top \tilde X_{S_m}$ by $\Delta_m \succeq 0$ | `PreparedFeOls` shares demeaned state strictly under identical `(rows, weights, FE levels, singleton mask)`; 0-ULP power-of-two weight scaling across $[10^{-200}, 10^{200}]$ | [`phase3b_hdfe_and_rolling.rs`](../../crates/statoxide/tests/phase3b_hdfe_and_rolling.rs), [`hdfe.rs`](../../crates/so-linalg/src/hdfe.rs), [`panel.rs`](../../crates/so-panel/src/panel.rs) |
| **V4** | **Anchored Two-Stack Rolling QR &amp; Causal RLS** (`so-reg`) | Sliding $X^\top X$ permanently loses post-`1e300`-spike digits; global scaling leaks future shocks into $t < T$ | Hybrid `DirectLeanQr` + Anchored `TwoStackQr` (`< 1e-12` post-`1e300` recovery); strictly $\mathcal{F}_t$-causal Givens-QR `RecursiveLs` (**0-ULP `to_bits()` prefix invariance**) | [`phase3b_hdfe_and_rolling.rs`](../../crates/statoxide/tests/phase3b_hdfe_and_rolling.rs), [`tests.rs`](../../crates/so-reg/src/tests.rs) |
| **V5** | **BCa Acceleration Bound &amp; Pole Crossing** (`so-core`, `so-infer`, `so-stats`) | Under heavy skew ($n = 60$), $1 - \hat a(\hat z_0 + z_\alpha) \le 0$ crosses the BCa pole, collapsing or inverting CIs | Bit-frozen pure-Rust RFC-8439 ChaCha8 `SoRng`; mid-rank $p_0$ rejecting $p_0 \in \{0, 1\}$ and pole guard $1 - \hat a(\hat z_0 + z) \le 0 \to$ `SoError::NumericalInstability` | [`rng.rs`](../../crates/so-core/src/rng.rs), [`resampling.rs`](../../crates/so-stats/src/resampling.rs), [`phase4a_paired_bootstrap.rs`](../../crates/statoxide/tests/phase4a_paired_bootstrap.rs) |
| **V6** | **$O(m)$-Scratch Paired `ResamplingPlan` &amp; `jackknife_deltas`** (`so-infer`, `so-stats`, `so-reg`, `so-tsa`) | Materializing $B \times m$ indices costs `156.4 MiB`; storing LOO values `est + delta` swallows $O(m^{-1})$ shifts at `1e13` | Nominal `Arc::ptr_eq` `ResamplingPlan` (`624 KiB` $\Delta\mathrm{VmHWM}$); 0-ULP `law` ratio BCa; variable $M^{*(b)}$ WLS multiplicity; centered `jackknife_deltas` (`1e13` &amp; `2^{1022}` safe) | [`phase4a_paired_bootstrap.rs`](../../crates/statoxide/tests/phase4a_paired_bootstrap.rs) |
| **V7** | **Asymmetric 2-Stage HAC, Zero-Padding &amp; QS Bochner PSD** (`so-infer`, `so-reg`) | Compacting a `where` subgroup fabricates false lag adjacency; truncating QS breaks PSD; QS `(sin x/x - cos x)/x^2` cancels near 0 | Bilinear scalarization matching stacked HAC (`< 1e-14`); calendar zero-padding; full `1..=T-1` QS + 4-term Horner Taylor; `statsmodels` &amp; R `sandwich` parity `< 1e-13` | [`phase4b_hac_posterior_evidence.rs`](../../crates/statoxide/tests/phase4b_hac_posterior_evidence.rs) |
| **V8** | **Joint Posterior Pairing, Stuck-Chain ESS &amp; Cauchy Ratios** (`so-infer`, `so-bayes`) | Pairing separate `seed=42` runs scrambles correlation; FFT 1-ULP residual inflates stuck-chain ESS (`8.51` vs `1.0`); zero-straddling ratios have undefined moments | Nominal `Arc::ptr_eq` `PosteriorDrawPlan`; constant half-chain short-circuit (`ess_bulk == 1.0`, `mcse_mean == sd`); exact-zero draw `Err`; `PosteriorStatus::UnstableDenominator` | [`phase4b_hac_posterior_evidence.rs`](../../crates/statoxide/tests/phase4b_hac_posterior_evidence.rs) |
| **V9** | **Structured `EvidenceReport` Epistemic Split** (`so-infer`) | Conflating runtime checks with untestable causal/sampling assumptions or leaking raw unit IDs / draws into audit logs | Frozen `schema_version = 1` JSON schema with strictly disjoint `verified_checks` vs `unverified_assumptions`, finite floats, and zero raw-data leakage | [`phase4b_hac_posterior_evidence.rs`](../../crates/statoxide/tests/phase4b_hac_posterior_evidence.rs), [`phase5_external_plugin.rs`](../../crates/statoxide/tests/phase5_external_plugin.rs) |
| **V10** | **`so-r2` 3-Way Mature-R Triangulation &amp; `--infer-adapter`** (`so-r2`, `so-py`, `r-statoxide`) | Hand-porting R estimators introduces indexing/parameterization bugs and FD gradient noise across language surfaces | Automatic `so-autodiff` `ReverseGraph`/`ForwardDual` gradient synthesis, 10-estimator mature-R 3-way triangulation, live-R Poisson QMLE `--infer-adapter` + `sandwich` dogfood | [`ecosystem_triangulation.rs`](../../crates/so-r2/tests/ecosystem_triangulation.rs), [`dogfood_e2e.rs`](../../crates/so-r2/tests/dogfood_e2e.rs) |
| **V11** | **Tail-Accurate Regularized Beta &amp; Student-*t* Asymptotics** (`so-special`, `so-dist`) | Lentz CF stalls or loses 6+ digits in large-*a* / small-*b* `betainc` &amp; `StudentT` tails up to $\nu = 10^{200}$ | Even-contracted Jacobi CF (TOMS 708), 5th-order Temme asymptotic, rising-Pochhammer complement, and symmetric `ln_1p` prefactor matching SciPy/Boost across $\nu \le 10^{200}$ | [`beta.rs`](../../crates/so-special/src/beta.rs), [`tests.rs`](../../crates/so-dist/src/tests.rs) |
| **V12** | **Equilibrated Moments, Correlations &amp; Covariance Shrinkage** (`so-stats`, `so-multivar`) | Unscaled sums of squares underflow/overflow at `1e±100`, fabricating $r = 1.0$, zeroed off-diagonals, or `NaN` shrinkage | Exact power-of-two equilibration, Sterbenz-anchored centering, cancellation-free anisotropy, and constant-plateau guards across `so-stats` &amp; `ledoit_wolf_cov` / `oas_cov` | [`descriptive.rs`](../../crates/so-stats/src/descriptive.rs), [`correlation.rs`](../../crates/so-stats/src/correlation.rs), [`tests.rs`](../../crates/so-multivar/src/tests.rs) |
| **V13** | **Continuous Ridge Rank Truncation &amp; Gram-Matrix Regularization** (`so-reg`, `so-optim`) | Keeping roundoff singular values explodes `RidgeModel` at $\lambda = 0$ (`1e14`); repeated $n \times p$ CV passes waste memory | Continuous SVD rank truncation across $\lambda \ge 0$ + $O(p^2)$ equilibrated `GramSufficientStats` ElasticNet/Ridge &amp; non-negative Ridge (`0.1198 ms` 5×20 CV at $p = 10$) | [`tests.rs`](../../crates/so-reg/src/tests.rs), [`issues_6_to_8_downstream.rs`](../../crates/statoxide/tests/issues_6_to_8_downstream.rs) |
| **V14** | **Explicit-Parallelism Linear Algebra &amp; Nested-Rayon Guard** (`so-linalg`) | Implicit inner parallelism deadlocks/oversubscribes inside outer Rayon loops or degrades `2000×38` SVD to `530 ms` | 0.6.0 benchmark of `faer::linalg` `_with_par` solvers with FLOP-threshold + outer-Rayon guard (`SvdSolver(2000×38)` `530.6 ms -> 1.09–1.52 ms`, `~127×` speedup) | [`decomp.rs`](../../crates/so-linalg/src/decomp.rs) |
| **V15** | **Paired Block &amp; Panel Bootstrap, BoB-ACF &amp; Streaming MCS/SPA** (`so-infer`, `so-stats`, `so-tsa`, `so-reg`) | Concatenating time blocks biases lag $\ell$ ACF via stitch pairs; BCa under serial dependence is invalid; materialized SPA/MCS buffers blow RAM | `BlockBootstrapPlan` (`TimeBlock` &amp; Gonçalves `PanelTimeBlock`), unconditional BCa rejection, Künsch BoB-ACF, Sterbenz-anchored Sharpe/SD, streaming $O(T)$ SPA/MCS (`152.6 MiB` avoided) | [`slice6b_block_bootstrap.rs`](../../crates/statoxide/tests/slice6b_block_bootstrap.rs) |
| **V16** | **Cross-Domain Composable Inference (DML, HDFE &amp; Cox PH)** (`so-infer`, `so-causal`, `so-panel`, `so-survival`) | Dropping cluster-aware folds, ignoring TWFE $F\Gamma$ contamination, or using wrong Efron/Breslow Cox scores breaks SEs | Cross-domain `Estimate` bridges for `DmlPlr`/`DmlIrm` (ATTE $p$-orthogonality), `PreparedFeOls` (Conley–Taber guard), and `CoxPhModel`/`CoxTimeVarying` (Efron+Breslow Lin–Wei `<= 1e-16` vs R) | [`slice6c_cross_domain_infer.rs`](../../crates/statoxide/tests/slice6c_cross_domain_infer.rs) |
| **V17** | **Workspace-Wide Legacy Numerical Boundary Sweep** (`so-special` .. `so-bayes`) | 31 boundary defects across 12 crates: `NoncentralF` 14s stall, Frank copula cancellation, zero-weight WLS/GLM/CR2, Tobit/NB2, SEM, `PiecewiseExponential` shift, IV/ADVI scales | 3-regime `NoncentralF` saddlepoint (`14s -> 0.0 ms`), 80-digit Frank copula parity, exact zero-weight exclusion, equilibrated IV/SEM/survival/learners/TSA/Bayes hardening | [`legacy_p0_a_hardening.rs`](../../crates/statoxide/tests/legacy_p0_a_hardening.rs), [`legacy_p0_b_hardening.rs`](../../crates/statoxide/tests/legacy_p0_b_hardening.rs) |
| **V18** | **Hot-Loop Primitives, Low-Rank/NaN Shrinkage &amp; Hannan–Rissanen ARMA** (`so-stats`, `so-infer`, `so-multivar`, `so-tsa`) | High-frequency loops pay $O(n \log n)$ / $O(N^2)$ overhead or lose PSD on pairwise-NaN / tiny-half-life EWMA / unstable ARMA roots | Zero-alloc `quantile_sorted` (`25.88 ns`), `pearson_corr` (`0.864 µs`), `hac_mean_test` (`1.438 µs`), low-rank LW (`12.27 ms`, ~6.5 MB), pairwise-NaN PSD floor, EWMA $D_{\text{rel}}$, Schur–Cohn &amp; HR-ARMA (`36.58 µs`) | [`issues_6_to_8_downstream.rs`](../../crates/statoxide/tests/issues_6_to_8_downstream.rs) |

---

## Quick Reproduction

```bash
# 1. Static architecture, lint, supply-chain, rustdoc, and docs-site checks
just check
just doc-check
just docs-site

# 2. Full Rust verification suite (944 tests across 20 crates in 0.8.0, incl. V1–V18 & so-r2)
just test-rust

# 3. Build so-py and run Python surface + live cross-ecosystem oracle suites
just build
just test-py
just oracle
just coverage-audit
just cov-rust && just cov-py && just cov-check
```

See [Reproducibility Manifest](reproducibility-manifest.md) for single-benchmark commands (`cargo test -p statoxide --test ...`) and environment budgets, and [Verification &amp; Oracle Parity Framework](../developer/architecture/verification-and-oracles.md) for the full developer verification policy.
