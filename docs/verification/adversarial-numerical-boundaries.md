# Adversarial Numerical Boundaries &amp; Failure Contracts (V1–V18)

Standard happy-path unit tests rarely catch catastrophic cancellation, dynamic-range squaring, BCa pole crossing, false lag adjacency, or silent assumption drift. This document details eighteen concrete mathematical and numerical hazards (**V1–V18**), verified counterexamples, and the exact runtime contract and CI test target enforcing each boundary in StatOxide.

---

## V1 — Multi-Stage Nonlinear Pullback &amp; Frozen-Stage-1 SE Collapse

- **Crates:** `so-infer`, `so-reg`, `so-stats`, `statoxide`
- **Mathematical hazard:** In two-stage pipelines—such as fitting a Stage-1 OLS, Bernoulli Logit, or Poisson QMLE model $\hat\beta$ and evaluating subsample averages, counterfactual risk/incidence differences $\mathbb{E}[\hat\mu(1, Z) - \hat\mu(0, Z)]$, counterfactual ratios $\mathbb{E}[\hat\mu(1, Z)] / \mathbb{E}[\hat\mu(0, Z)]$, or Stage-2 generated-regressor OLS—treating $\hat\beta$ as known omits the Stage-1 score pullback $H_{21} H_{11}^{-1} s_{1,i}$.
- **Verified counterexample:** On the deterministic 60-unit, 12-cluster Poisson QMLE fixture (`phase5_external_plugin.rs`):
  - Counterfactual IRD (`1.163874716717185`): exact `HC0` SE is `0.131940`, whereas freezing Stage-1 $\hat\beta$ reports `0.039841` (**3.31× too small**).
  - Counterfactual IRR (`1.669351316019390`): exact `HC0` SE is `0.096588`, whereas freezing Stage-1 $\hat\beta$ reports `0.017638` (**5.48× too small**).
  - Stage-2 generated-regressor OLS slope (`0.687752223296916`): exact `HC0` SE is `0.032757`, whereas freezing Stage-1 $\hat\beta$ reports `0.067196` (**2.05× too large**).
- **StatOxide contract:** Weighted-QR `UpstreamPullback` matches asymmetric stacked M-estimation LU to `< 1e-12` and central case-weight FD refits to `< 1e-9`, satisfies the exact training-sample score identity (`max |c_total - c_mean_y| < 1e-13`), and rejects non-finite, singular, or separated Stage-1 fits with typed `SoError`.
- **CI targets:** [`crates/statoxide/tests/phase2_multistage.rs`](../../crates/statoxide/tests/phase2_multistage.rs), [`crates/statoxide/tests/phase2c_logit_and_coverage.rs`](../../crates/statoxide/tests/phase2c_logit_and_coverage.rs), [`crates/statoxide/tests/phase5_external_plugin.rs`](../../crates/statoxide/tests/phase5_external_plugin.rs).

---

## V2 — Multi-Contrast Streaming vs. Squared-Meat Underflow/Overflow

- **Crates:** `so-reg`, `so-infer`, `so-linalg`
- **Mathematical hazard:** Compressing $K$ contrast variance queries through a $p \times p$ squared meat matrix $\Omega = S^\top S$ squares floating-point exponents: scores of magnitude $10^{-170}$ underflow to `0.0` (falsely triggering `InferenceStatus::Degenerate`), scores of magnitude $10^{170}$ overflow to `Inf`, and nearly canceling contrasts lose up to half their mantissa bits.
- **Verified counterexample:** Scaling responses or contrasts to `1e-170` or `1e170`, or contrasting sub-ULP shifted offsets, breaks naive $c^\top \hat V c$ quadratic forms while remaining well within normal binary64 range for Euclidean norms $\|c\|_2$.
- **StatOxide contract:** `OlsStage::{infer_contrasts, infer_coefs}` and `LogitStage::{infer_contrasts, infer_coefs}` stream row-tiled multi-RHS projections (`solve_x_xtx_inv_contrasts`) directly into `OnlineScaledHypot` (`dlassq`) HC0 and `Cr0TileAccumulator` (Neumaier + exact 2176-bit sparse superaccumulator fallback) CR0 reducers, sharing `finish_inference_from_se` for bit-exact / `< 1e-14` parity with `Estimate::infer` across extreme exponents and zero-contrast degeneracies.
- **CI target:** [`crates/statoxide/tests/phase3a_multi_query.rs`](../../crates/statoxide/tests/phase3a_multi_query.rs) (`f1`–`f6` &amp; `cholesky_cr0_exact_resum_matches_tiled_fma_addends_and_caller_prefix`).

---

## V3 — HDFE Shared Demeaning Preconditions &amp; Gram Inflation

- **Crates:** `so-linalg`, `so-panel`
- **Mathematical hazard:** When fitting multiple outcomes $Y_1, \dots, Y_M$ against common fixed effects and covariates $X$, demeaning $X$ once on the full sample before dropping outcome-specific `NaN` rows or cascading singletons yields a positive-semidefinite Gram inflation $\Delta_m = \tilde X_{S_m}^\top \tilde X_{S_m} - \tilde X_{S_m}^{\text{exact}\,\top} \tilde X_{S_m}^{\text{exact}} \succeq 0$ and wrong absorbed degrees of freedom. Additionally, unnormalized extreme observation weights ($10^{-200}$, $10^{200}$, or subnormal `1e-315`) can silently underflow reciprocals or distort CG stopping tolerances.
- **Verified counterexample:** On the canonical 11-row two-way panel (`phase3b_hdfe_and_rolling.rs`), introducing a single `NaN` in outcome $Y_2$ at row 7 cascades into 4 dropped singletons (`n_obs: 11 -> 6`, `absorbed_dof -> 3`). Reusing full-sample demeaned $X$ silently attenuates the slope and biases clustered SEs.
- **StatOxide contract:** `PreparedFeOls` (`FeOlsModel::prepare`) shares demeaned graph/workspace state strictly under identical `(rows, weights, FE levels, singleton mask)`, rejecting any outcome `NaN` with `SoError::NonFiniteInput { index }`, while `FeOlsModel::fit_multi(..., MissingPolicy::Omit)` reconciles the joint active mask before singleton pruning. Power-of-two internal weight scaling preserves 0-ULP scale equivariance across $[10^{-200}, 10^{200}]$, and subnormal weights like `1e-315` fail loudly with `SoError::NumericalInstability`.
- **CI targets:** [`crates/statoxide/tests/phase3b_hdfe_and_rolling.rs`](../../crates/statoxide/tests/phase3b_hdfe_and_rolling.rs), [`crates/so-linalg/src/hdfe.rs`](../../crates/so-linalg/src/hdfe.rs), [`crates/so-panel/src/panel.rs`](../../crates/so-panel/src/panel.rs).

---

## V4 — Anchored Two-Stack Rolling QR &amp; Causal Recursive LS

- **Crates:** `so-reg`
- **Mathematical hazard:**
  1. Sliding-window OLS via downdated normal equations $X_t^\top X_t - x_{t-W} x_{t-W}^\top$ suffers permanent catastrophic loss of all mantissa digits after a transient `1e300` outlier exits the window.
  2. Column-scaling `OlsModel` or `RecursiveLs` globally over the full sample $1 \dots T$ leaks future shocks at $t = T$ backward into historical estimates for $t < T$ (violating $\mathcal{F}_t$-causality), and naive Sherman–Morrison inverse-Gram updates lose positive definiteness on ill-conditioned spikes (`1e9`).
- **StatOxide contract:**
  - `OlsModel::fit` uses exact power-of-two column-equilibrated pivoted QR (`Bug R1`), recovering exact slopes on `1e16`-scaled regressors.
  - `RollingOls` uses a calibrated hybrid `DirectLeanQr` / subtraction-free Anchored `TwoStackQr` (`O(T p^3)` amortized, `W*(p) = max(20, 2p)`), recovering `< 1e-12` accuracy immediately after a `1e300` spike exits the window while achieving **6.4×–112.3×** speedups at $W = 250 \dots 5000$.
  - `RecursiveLs` uses strictly $\mathcal{F}_t$-causal $O(p^2)$/step column-equilibrated Givens-QR, achieving **0-ULP `to_bits()` causal prefix invariance** when terminal `1e300` shocks are appended to the series.
- **CI targets:** [`crates/statoxide/tests/phase3b_hdfe_and_rolling.rs`](../../crates/statoxide/tests/phase3b_hdfe_and_rolling.rs), [`crates/so-reg/src/tests.rs`](../../crates/so-reg/src/tests.rs).

---

## V5 — BCa Acceleration Bound &amp; Monotone Pole Crossing

- **Crates:** `so-core`, `so-infer`, `so-stats`
- **Mathematical hazard:** The bias-corrected and accelerated (BCa) quantile transformation is
  $$\alpha_j = \Phi\!\left(\hat z_0 + \frac{\hat z_0 + z_{\alpha_j^0}}{1 - \hat a(\hat z_0 + z_{\alpha_j^0})}\right).$$
  For $n = 60$ observations with one heavy outlier, the jackknife acceleration approaches the algebraic bound $\hat a \to \frac{n - 2}{6\sqrt{n(n-1)}} < \frac{1}{6}$ while $\hat z_0$ becomes large and positive. Even when $\hat z_0$ is finite ($0 < p_0 < 1$), the denominator $1 - \hat a(\hat z_0 + z_{0.975})$ can cross zero and turn negative—causing the BCa map to jump discontinuously across the pole and silently invert or collapse confidence intervals in implementations that omit the denominator sign guard or clamp $p_0 \in \{0, 1\}$ to $0.5/B$.
- **StatOxide contract:**
  - All bootstrap draws come from bit-frozen, zero-external-dep pure-Rust RFC-8439 ChaCha8 `SoRng` (`replicate_stream` 1-vs-4 thread bit-exactness, pinned SHA-256 4 KiB vector).
  - `so_infer::bca_ci_endpoints` (shared with `so_stats::resampling`) computes exact mid-rank $p_0$, explicitly returns `Err(SoError::NumericalInstability)` whenever $p_0 \le 0$ or $p_0 \ge 1$ (zero silent clamping), and explicitly returns `Err(SoError::NumericalInstability)` whenever $1 - \hat a(\hat z_0 + z) \le 0$.
- **CI targets:** [`crates/so-core/src/rng.rs`](../../crates/so-core/src/rng.rs), [`crates/so-stats/src/resampling.rs`](../../crates/so-stats/src/resampling.rs) (`bca_rejects_n60_pole_crossing_with_finite_z0`, `bca_rejects_outside_hull_estimate_and_zero_jackknife_variance`), [`crates/statoxide/tests/phase4a_paired_bootstrap.rs`](../../crates/statoxide/tests/phase4a_paired_bootstrap.rs).

---

## V6 — $O(m)$-Scratch Paired `ResamplingPlan` &amp; Large-Offset `jackknife_deltas`

- **Crates:** `so-infer`, `so-stats`, `so-reg`, `so-tsa`
- **Mathematical hazards:**
  1. Materializing a $B \times m$ `usize` index matrix at $m = 10{,}000, B = 2{,}000$ consumes `156.4 MiB` of RAM before computing a single statistic.
  2. Storing raw leave-one-out jackknife values $\hat\theta_{(-u)} = \hat\theta + \delta_u$ for data with a large constant location offset (`1e13 + Exp(1)`) swallows $O(m^{-1})$ jackknife perturbations below `0.5 * ULP(1e13) ≈ 9.77e-4`, collapsing $\hat a$ to `0` or `NaN`.
  3. Resampling unbalanced clusters by truncating/padding to fixed sample size $m$ violates location-shift equivariance ($\mathrm{SE}(y + c) \ne \mathrm{SE}(y)$).
- **StatOxide contract:**
  - Nominal `Arc::ptr_eq` `ResamplingPlan` replays counter-keyed `SoRng::replicate_stream` worlds with $O(m)$ per-thread scratch (`624 KiB` measured $\Delta\mathrm{VmHWM}$ at $m = 10{,}000, B = 2{,}000$ — **250.7× lower peak RAM** than materialized schedules).
  - Producers store centered `jackknife_deltas` $\delta_u = \hat\theta_{(-u)} - \hat\theta$ computed via compensated two-part sums (`1e13` and near-`f64::MAX` `2^{1022}` safe).
  - Unbalanced `OneWayCluster` OLS uses variable-$M^{*(b)}$ frequency-multiplicity WLS QR (`SE(y + 100) == SE(y)`).
  - Duplicate plans with identical `seed = 42` are rejected on pairing (`SoError::InvalidInput`) because identity is nominal, not coincidental.
- **CI target:** [`crates/statoxide/tests/phase4a_paired_bootstrap.rs`](../../crates/statoxide/tests/phase4a_paired_bootstrap.rs) (`f1`–`f8`).

---

## V7 — Asymmetric Cross-Equation HAC, Subgroup Zero-Padding &amp; `QuadraticSpectral` PSD/Taylor

- **Crates:** `so-infer`, `so-reg`
- **Mathematical hazards:**
  1. Compacting a `where` subgroup before applying a HAC kernel closes calendar gaps and fabricates false lag-1 adjacency (corrupting SEs by `> 10%`).
  2. Truncating the `QuadraticSpectral` kernel at lag $\ell = L$ violates Bochner positive-semidefiniteness (allowing negative variance estimates).
  3. Evaluating the `QuadraticSpectral` kernel $w(z) = \frac{3}{z^2}\left(\frac{\sin z}{z} - \cos z\right)$ directly near $z = 0$ suffers catastrophic cancellation (`w > 1` at `bw = 1e6`, `w = 0` at `bw = 1e10`).
- **StatOxide contract:**
  - `InferenceVcov::Hac` evaluates bilinear scalarized influence scores over full calendar grids with exact `0.0` zero-padding on excluded subgroup dates, matching $2 \times 2$ asymmetric stacked HAC to `< 1e-14` with 0-ULP row-permutation invariance.
  - Both `so-infer` and `so-reg` share `so_infer::hac_kernel_weight`, summing `QuadraticSpectral` over all `1..=T-1` lags and switching to a 4-term Horner Taylor series for $z \le 0.05$ (`< 0.15 ULP` error) with subnormal/overflow bandwidth guards and power-of-two scale-invariant `andrews_ar1_bandwidth`.
- **CI target:** [`crates/statoxide/tests/phase4b_hac_posterior_evidence.rs`](../../crates/statoxide/tests/phase4b_hac_posterior_evidence.rs) (`h1`–`h5`).

---

## V8 — Joint Posterior Pairing, Stuck-Chain FFT ESS &amp; Cauchy Ratio Guard

- **Crates:** `so-infer`, `so-bayes`
- **Mathematical hazards:**
  1. Pairing posterior draws from two independent MCMC runs (even with identical `seed = 42`) scrambles joint posterior dependence.
  2. For a constant stuck chain of non-power-of-two length $D$, computing FFT autocovariance can leave a 1-ULP rounding residual `(n * v) / n != v` that inflates Bulk ESS from `1.0` to `~8.51`.
  3. Taking the ratio $a / b$ of two posterior parameters whose denominator straddles zero induces Cauchy-like heavy tails with undefined mean and variance.
- **StatOxide contract:**
  - `PosteriorDrawPlan` enforces nominal `Arc::ptr_eq` run identity across `PosteriorEstimate` arithmetic.
  - Constant half-chains short-circuit explicitly in `so-infer`'s shared diagnostic engine (`ess_bulk == 1.0`, `mcse_mean == sd`), with power-of-two equilibration across $[10^{-200}, 10^{200}]$.
  - Exact-zero denominator draws return `Err(SoError::InvalidInput)` naming `(chain, draw)`; zero-straddling denominators return `PosteriorStatus::UnstableDenominator`, withholding mean/SD/MCSE/intervals while keeping `draws()` and `median()` accessible.
- **CI target:** [`crates/statoxide/tests/phase4b_hac_posterior_evidence.rs`](../../crates/statoxide/tests/phase4b_hac_posterior_evidence.rs) (`p1_*`).

---

## V9 — Structured `EvidenceReport` Epistemic Split &amp; Zero-Leak Audit

- **Crates:** `so-infer`, `statoxide`
- **Mathematical / audit hazard:** Mixing runtime-verified numerical properties (full rank, centering residual, non-zero denominator, convergence) with untestable statistical assumptions (i.i.d. sampling, no unmeasured confounding, correct model specification) misleads downstream automation, while dumping raw unit IDs, timestamps, or individual contributions into diagnostic JSON risks privacy and payload blow-up.
- **StatOxide contract:** `EvidenceReport` (`EVIDENCE_SCHEMA_VERSION = 1`) serializes via `serde_json` across all three paradigms (`FirstOrderAsymptotic`, `ResamplingBootstrap`, `BayesianPosterior`) with strictly disjoint `verified_checks` and `unverified_assumptions` arrays, finite JSON floats only, and zero raw unit IDs, timestamps, contributions, replicates, or posterior draws.
- **CI targets:** [`crates/statoxide/tests/phase4b_hac_posterior_evidence.rs`](../../crates/statoxide/tests/phase4b_hac_posterior_evidence.rs) (`e1_*`), [`crates/statoxide/tests/phase5_external_plugin.rs`](../../crates/statoxide/tests/phase5_external_plugin.rs).

---

## V10 — `so-r2` Automatic AD Lowering, `--infer-adapter` &amp; Kernel-Only Plugin Decoupling

- **Crates:** `so-r2`, `so-infer`, `statoxide`
- **Mathematical / systems hazard:** Hand-porting R scripts introduces 1-based indexing errors, distribution parameterization mismatches, and noisy finite-difference gradients for `optim(..., gr = NULL)`. Meanwhile, emitting "black-box" influence functions by finite-differencing arbitrary estimators fabricates invalid scaling and covariance assumptions.
- **StatOxide contract:**
  - `so-r2` automatically audits and lowers unannotated R `optim(..., gr = NULL)` objectives onto exact `so-autodiff` `ReverseGraph` or `ForwardDual` gradients, verified across 10 mature-R 3-way triangulations (`< 1e-6` to `< 1e-12`).
  - Opt-in `--infer-adapter` (`CodegenConfig::emit_infer_adapter`) emits Path A first-order `Estimate` adapters **only** when the R estimator returns explicit observation-level `contributions`, emits Path B paired `ResamplingPlan` bootstrap adapters (with centered LOO/LOCO `jackknife_deltas`) for row-indexable estimators, and fails loudly with `SoR2Diagnostic` if neither applies.
  - The two-crate external plugin harness (`phase5_external_plugin.rs`) proves via `rustc --crate-type rlib` linked strictly to `{so_core, so_linalg, so_special, so_infer}` that external crates plug into `so-stats` and `so-reg` with zero edits to any domain crate.
- **CI targets:** [`crates/so-r2/tests/ecosystem_triangulation.rs`](../../crates/so-r2/tests/ecosystem_triangulation.rs), [`crates/so-r2/tests/dogfood_e2e.rs`](../../crates/so-r2/tests/dogfood_e2e.rs), [`crates/statoxide/tests/phase5_external_plugin.rs`](../../crates/statoxide/tests/phase5_external_plugin.rs).

---

## V11 — Tail-Accurate Regularized Beta and Student-t Asymptotics

- **Crates:** `so-special`, `so-dist`
- **Mathematical hazard:** Standard Lentz continued fractions for the regularized incomplete beta function $I_x(a, b)$ converge slowly or lose 6–15 digits when $a$ is large and $b$ is small (or near the transition $x \approx a/(a+b)$), directly corrupting `StudentT` CDF/SF/PPF, `FisherF`, `BetaPrime`, and noncentral $t, F$ tails for large degrees of freedom ($\nu \in [10^4, 10^{200}]$).
- **Verified counterexample:** Evaluating `StudentT(df = 1e12..1e200)` survival probabilities and quantiles via uncontracted Lentz CF loses 6+ digits of relative precision or fails to approach the standard normal limit cleanly.
- **StatOxide contract:** `so-special::beta` dispatches across an even-contracted Jacobi continued fraction (TOMS 708), a 5th-order Temme asymptotic expansion, a rising-Pochhammer complement for small-$p$ tails, and a symmetric `ln_1p` prefactor, matching extended-precision/SciPy/Boost references across `StudentT`, `FisherF`, `BetaPrime`, `NoncentralT`, and `NoncentralF` up to $\nu = 10^{200}$.
- **CI targets:** [`crates/so-special/src/beta.rs`](../../crates/so-special/src/beta.rs) (`betainc_large_a_even_contracted_cf_and_nct_ncf_tail_regressions`), [`crates/so-dist/src/tests.rs`](../../crates/so-dist/src/tests.rs) (`student_t_fisher_f_and_beta_prime_extreme_tail_regressions`).

---

## V12 — Equilibrated Moments, Correlations and Covariance Shrinkage

- **Crates:** `so-stats`, `so-multivar`
- **Mathematical hazard:** Computing sample variances, skewness, kurtosis, Pearson correlations, or Ledoit–Wolf / OAS shrinkage covariances directly on unscaled $f64$ inputs squares exponents: inputs at `1e-100` underflow squared sums to `0.0` (fabricating constant variances, `NaN`, or zeroed off-diagonal shrinkage covariances), inputs at `1e100` overflow to `Inf`, and large location offsets (`1e13 + noise`) destroy low-order variation.
- **Verified counterexample:** Scaling a correlated panel by `1e-100` or `1e100` breaks unscaled `pearson_r`, `corr_matrix`, `skewness`, `kurtosis`, `ledoit_wolf_cov`, and `oas_cov` (either fabricating `r = 1.0`, returning `NaN`, or zeroing off-diagonals).
- **StatOxide contract:** Exact power-of-two (`frexp`/`ldexp`) equilibration, Sterbenz-anchored centering, cancellation-free anisotropy accumulation, and scale-relative constant-plateau guards enforce exact scale and shift invariance across $[10^{-100}, 10^{100}]$ (and overflow-safe `quantile`/`describe`/`mad` across the full finite binary64 range).
- **CI targets:** [`crates/so-stats/src/descriptive.rs`](../../crates/so-stats/src/descriptive.rs) (`moments_are_scale_and_shift_invariant_across_ieee754_range`), [`crates/so-stats/src/correlation.rs`](../../crates/so-stats/src/correlation.rs) (`pearson_r_and_corr_matrix_are_scale_and_shift_invariant_across_ieee754_range`), [`crates/so-multivar/src/tests.rs`](../../crates/so-multivar/src/tests.rs) (`ledoit_wolf_and_oas_cov_are_scale_equivariant_across_1e_minus_100_to_1e_plus_100`).

---

## V13 — Continuous Ridge Rank Truncation and Gram-Matrix Regularization

- **Crates:** `so-reg`, `so-optim`
- **Mathematical hazards:**
  1. In SVD-based Ridge regression $\hat\beta(\lambda) = V \operatorname{diag}\!\left(\frac{\sigma_j}{\sigma_j^2 + \lambda}\right) U^\top y$, retaining numerical-zero singular values ($\sigma_j \approx 10^{-16}\sigma_{\max}$) causes $\sigma_j / (\sigma_j^2 + \lambda)$ to explode to $\sim 10^{14}$ as $\lambda \to 0^+$ on rank-deficient designs.
  2. Running cross-validated ElasticNet or Ridge grids from raw $n \times p$ matrices when $n \gg p$ repeatedly scans $O(np)$ observations per `(fold, lambda)` instead of operating on $O(p^2)$ sufficient statistics.
- **StatOxide contract:**
  - `RidgeModel` applies continuous SVD rank truncation across all $\lambda \ge 0$ alongside accurate two-part centering, eliminating the $\lambda = 0$ collinearity blow-up while preserving smooth convergence as $\lambda \to 0^+$.
  - `GramSufficientStats` validates symmetry/finiteness, applies exact power-of-two diagonal equilibration (handling asymmetric $X$ / $y$ scales across `1e±100`), projects only benign roundoff eigenvalues, and powers $O(p^2)$ `solve_elastic_net_gram_path`, `RidgeModel::fit_gram`, and `RidgeModel::fit_non_negative` (**`0.1198 ms`** for 5-fold × 20-$\lambda$ Gram CV at $p = 10$).
- **CI targets:** [`crates/so-reg/src/tests.rs`](../../crates/so-reg/src/tests.rs) (`ridge_rank_deficient_truncates_roundoff_singular_values_at_zero_and_tiny_lambda`), [`crates/statoxide/tests/issues_6_to_8_downstream.rs`](../../crates/statoxide/tests/issues_6_to_8_downstream.rs) (`gram_sufficient_stats_*`, `gram_elastic_net_*`, `audit_f2_*`, `audit_f3_*`).

---

## V14 — Explicit-Parallelism Linear Algebra and Nested-Rayon Guard

- **Crates:** `so-linalg`
- **Mathematical / systems hazard:** Using implicit global multithreading inside dense decompositions can oversubscribe or stall when called inside outer Rayon worker pools (such as parallel bootstrap replicates, cross-validation folds, or MCMC chains), while unconditional single-threaded dispatch leaves large matrices (`2000×38` SVD) severely under-accelerated (`530.6 ms` under an unoptimized path).
- **StatOxide contract:** `SvdSolver`, `SymEigSolver`, `ColPivQrSolver`, `CholeskySolver`, `LuSolver`, `gram_xtx`, and `gram_xtwx` use LinearSpan with a per-call `Par` policy. Automatic dispatch applies a work threshold and an outer-Rayon nesting check (`rayon::current_thread_index().is_some()` forces `Par::Seq`). In the historical 0.6.0 faer benchmark, median `--release` runtime for `SvdSolver(2000×38)` dropped from `530.6 ms` to **`1.09–1.52 ms`** (`~127×` speedup) with bit-consistent parity between sequential and outer-Rayon execution.
- **CI target:** [`crates/so-linalg/src/decomp.rs`](../../crates/so-linalg/src/decomp.rs) (`explicit_par_and_auto_dispatch_parity_across_all_solvers`, `outer_rayon_par_iter_forces_inner_seq_and_matches_sequential`, `bench_issue5_svd_and_evd_parallelism_workloads`).

---

## V15 — Paired Block and Panel Bootstrap, BoB-ACF and Streaming MCS/SPA

- **Crates:** `so-infer`, `so-stats`, `so-tsa`, `so-reg`
- **Mathematical hazards:**
  1. Computing lag-$\ell$ autocorrelation on concatenated time blocks introduces artificial stitch pairs at every block boundary, systematically biasing bootstrap ACF distributions.
  2. Applying i.i.d. BCa acceleration to serially dependent block schemes produces invalid coverage.
  3. Materializing full $B \times T$ index matrices in Hansen's SPA and Model Confidence Set (MCS) consumes `> 150 MiB` at $T = 10{,}000, B = 2{,}000$.
- **StatOxide contract:**
  - `BlockBootstrapPlan` unifies regular-axis `TimeBlock` and Gonçalves (2011) `PanelTimeBlock` (CSR calendar multiplicities with exact row-permutation invariance), shares counter-keyed `SoRng::replicate_stream` worlds across `so-stats`, `so-tsa`, and `so-reg`, and unconditionally rejects `BootstrapCiMethod::Bca` on dependent block schemes (`SoError::UnsupportedOperation`).
  - `bootstrap_acf_with_plan` implements Künsch's Blocks-of-Blocks (BoB) exact paired-lag estimator (eliminating stitch bias), while `bootstrap_sharpe_with_plan` / `bootstrap_sd_with_plan` use replicate-local Sterbenz anchoring (safe under extreme offsets and risk-free rates) and constant-plateau guards.
  - `spa_test` and `model_confidence_set` stream over $O(T)$ per-thread scratch memory (**`152.6 MiB`** avoided at $T = 10{,}000, B = 2{,}000$).
- **CI target:** [`crates/statoxide/tests/slice6b_block_bootstrap.rs`](../../crates/statoxide/tests/slice6b_block_bootstrap.rs).

---

## V16 — Cross-Domain Composable Inference for DML, HDFE and Cox PH

- **Crates:** `so-infer`, `so-causal`, `so-panel`, `so-survival`, `so-py`
- **Mathematical hazards:**
  1. Naive DoubleML cross-fitting splits clustered units across train/test folds (leaking cluster correlation into nuisance estimates), and ATTE in `DmlIrm` fails Neyman orthogonality unless the treatment-probability derivative term is included.
  2. Two-way fixed-effects (`FeOls`) inference with few treated clusters is invalid when the estimator is not invariant to factor-aligned shifts $X \mapsto X + F\Gamma$ or omits Conley–Taber diagnostics.
  3. Computing Cox PH robust Lin–Wei score residuals with a naive $O(n^2)$ loop or incorrect Efron tie weighting diverges from R `survival::coxph(..., robust = TRUE)` and fails to flag monotone likelihood separation.
- **StatOxide contract:**
  - `DmlPlr` and `DmlIrm` expose `so-infer` `Estimate` bridges with cluster-aware fold assignment, verified ATTE $p$-orthogonality, and explicit rejection of invalid fold/overlap regimes.
  - `PreparedFeOls` exposes `so-infer` `Estimate` parity against LSDV and Driscoll–Kraay identities, enforcing $X \mapsto X + F\Gamma$ TWFE invariance and Conley–Taber boundary guards.
  - `CoxPhModel` and `CoxTimeVarying` compute exact Breslow (1-pass prefix-sum with cluster-leverage guard) and Efron Lin–Wei score residuals matching R `survival::coxph` to **`<= 1e-16`**, while rejecting monotone separation loudly.
- **CI target:** [`crates/statoxide/tests/slice6c_cross_domain_infer.rs`](../../crates/statoxide/tests/slice6c_cross_domain_infer.rs).

---

## V17 — Workspace-Wide Legacy Numerical Boundary Sweep

- **Crates:** `so-special`, `so-dist`, `so-formula`, `so-stats`, `so-reg`, `so-multivar`, `so-survival`, `so-learners`, `so-tsa`, `so-panel`, `so-causal`, `so-bayes`
- **Mathematical hazards:** Systematic adversarial auditing across all 12 pre-existing crates uncovered 31 boundary failure modes, including:
  - `NoncentralF` series stalling for `14 s` at large noncentrality parameters;
  - Frank copula density/CDF cancellation at extreme $\theta$;
  - Zero-weight observations leaking into WLS / GLM / CR2 effective degrees of freedom;
  - Underdispersed NB2 / ZINB / Hurdle silent boundary corruption and Tobit micro-censoring scale distortion;
  - SEM heterogeneous indicator-scale distortion and `PiecewiseExponential` shift-sign overflow;
  - Un-equilibrated IV projections (`KP rk`, `Hansen J`, `C`-statistic, `Anderson-Rubin`), `AdviMode::FullRank` multi-scale Cholesky instability, and extreme small-scale drift across `so-learners`, `so-tsa`, `so-causal`, `so-panel`, and `so-bayes`.
- **StatOxide contract:** Every boundary is resolved with exact algebraic reformulation or power-of-two equilibration: 3-regime `NoncentralF` saddlepoint (**`14 s -> 0.0 ms`**), 80-digit-verified Frank copula, exact zero-weight row exclusion, scale-equivariant Tobit / SEM / IV / survival / learners / TSA / Bayes solvers, and explicit `SoError` rejection on underdispersed or non-identifiable boundaries.
- **CI targets:** [`crates/statoxide/tests/legacy_p0_a_hardening.rs`](../../crates/statoxide/tests/legacy_p0_a_hardening.rs) (18 boundaries + audit regressions), [`crates/statoxide/tests/legacy_p0_b_hardening.rs`](../../crates/statoxide/tests/legacy_p0_b_hardening.rs) (13 boundaries + audit regressions).

---

## V18 — Hot-Loop Primitives, Low-Rank or NaN Shrinkage and Hannan-Rissanen ARMA

- **Crates:** `so-stats`, `so-infer`, `so-multivar`, `so-tsa`
- **Mathematical / performance hazards:**
  1. High-frequency slice loops that sort copies on every quantile query, materialize `Sample` objects for simple mean HAC tests, or allocate $N \times N$ covariance matrices when $T \ll N$ waste orders of magnitude in latency and RAM.
  2. Pairwise-complete covariance matrices with missing (`NaN`) entries can be indefinite (negative eigenvalues), tiny-half-life EWMA weights suffer $1 - (1 - \alpha)$ cancellation and historical-outlier leakage, and fast Hannan–Rissanen ARMA estimates can yield non-stationary/non-invertible roots unless verified by exact Schur–Cohn stability checks.
- **StatOxide contract:**
  - Zero-allocation slice primitives: `quantile_sorted` (**`25.88 ns`** at $n = 2520$, $O(1)$ boundary guards matching R1–R9), `pearson_corr` (**`0.864 µs`** at $n = 1000$, $n = 2$ &amp; scale-invariant), `spearman_corr`, and `hac_mean_test` (**`1.438 µs`** at $n = 252, L = 5$, matching R `sandwich::NeweyWest` and `so-infer::Estimate::infer`, subnormal/offset-guarded).
  - Dual-Gram `ledoit_wolf_cov_low_rank` (**`12.27 ms`**, ~6.5 MB peak at $T = 250, N = 3000$, zero $N \times N$ allocation), `ledoit_wolf_cov_pairwise_nan` (exact linear-shrinkage PSD floor), and `ewma_cov` (cancellation-free $D_{\text{rel}}$, skipping zero-weight historical outliers).
  - Exact Schur–Cohn `is_ar_stationary` and `hannan_rissanen_arma` (**`36.58 µs`** at $n = 252, p = 2, q = 1$, enforcing stationarity/invertibility and huge-offset invariance).
- **CI target:** [`crates/statoxide/tests/issues_6_to_8_downstream.rs`](../../crates/statoxide/tests/issues_6_to_8_downstream.rs).

---

[Back to Verification Corpus](README.md) &bull; [Composable Inference &amp; Resampling](composable-inference-and-resampling.md) &bull; [Reproducibility Manifest](reproducibility-manifest.md)
