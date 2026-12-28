# Crate Specification: `so-stats`

**Tier:** `domain` (Rank 1) &bull; **Wave:** Wave 2 &bull; **Status:** Shipped (`0.4.0`)

`so-stats` is StatOxide's pure-Rust statistical testing, exploratory inference, nonparametric density estimation, deterministic resampling, online A/B experimentation, and distribution-free conformal prediction crate. It builds cleanly over StatOxide's Tier 1 kernel crates (`so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`) with zero direct `libm` or `linearspan` dependencies and `#![forbid(unsafe_code)]`.

---

## 1. Scope & Non-Goals

### In Scope

1. **Descriptive & Robust Statistics (`descriptive`):**
   - Compensated two-pass moments (`mean`, `weighted_mean`, `variance`, `std_dev`, `weighted_variance`), SciPy-compatible `skewness` ($g_1 / G_1$) and `kurtosis` (Pearson / Fisher, biased / unbiased $G_2$).
   - All 9 Hyndman & Fan (1996) quantile definitions (`QuantileMethod::R1`–`R9`, default `R7`), `quantile`, `quantiles`, `median`, `iqr`, normal-consistent `mad`, `trimmed_mean`, `winsorize`, Huber M-estimator `huber_location`, $O(n \log n)$ Rousseeuw–Croux `sn_scale` and `qn_scale`, 5-rule `rank_data` (`TieMethod`), `ecdf`, and single-pass `describe` (`DescribeSummary`).
2. **Correlation & Dependence (`correlation`):**
   - `pearson_r` (exact Student-*t* p-value + Fisher-*z* 95% CI), `spearman_r` (average-tie ranks + Student-*t*), Knight's $O(n \log n)$ `kendall_tau` (`TauA`, `TauB`, `TauC` with exact Mahonian DP for untied $n \le 33$ and exact tie-corrected asymptotic variance), Székely–Rizzo `distance_correlation` and unbiased U-centered `distance_correlation_u`, RBF-kernel `hsic` (with median bandwidth heuristic), `ColPivQrSolver`-residualized `partial_correlation`, and SIMD-backed `cov_matrix` / `corr_matrix`.
3. **Parametric, Normality, GoF & ANOVA Tests (`parametric`):**
   - `t_test_1samp`, `t_test_ind` (Student & Welch–Satterthwaite), `t_test_rel`, `z_test_1samp`, `z_test_2samp`, `f_test_var`.
   - Variance homogeneity: `levene_test` (`Mean`, `Median` [Brown–Forsythe], `Trimmed`), `bartlett_test`, `fligner_killeen_test`.
   - Normality & goodness-of-fit: Royston AS R94 `shapiro_wilk` ($3 \le n \le 5000$), `jarque_bera`, `dagostino_pearson` ($K^2$), Stephens `anderson_darling_normal`, exact/asymptotic `ks_1samp` and `ks_2samp`, `cramer_von_mises_1samp` and `cramer_von_mises_2samp`.
   - ANOVA & post-hoc: `anova_oneway`, `welch_anova`, `studentized_range_sf`, `tukey_hsd` (Tukey–Kramer), `games_howell`.
4. **Nonparametric, Contingency & Exact Tests (`nonparametric`):**
   - Exact-DP + tie-corrected asymptotic `mann_whitney_u` and `wilcoxon_signed_rank` (`Wilcox` / `Pratt`), `kruskal_wallis`, `friedman_test`, `brunner_munzel`, `mood_median_test`, `sign_test`, `runs_test`.
   - `chi2_gof`, `chi2_contingency` (Pearson $\chi^2$ + Yates correction + log-likelihood ratio $G$-test + expected counts + Cramér's $V$), `fisher_exact_2x2`, `mcnemar_test`, `cochran_q`, and $O(\log n)$ `binomial_test` with exact Clopper–Pearson CI.
5. **Multiple Testing (`multiple_testing`):**
   - `adjust_pvalues` across 9 methods (`Bonferroni`, `Sidak`, `Holm`, `HolmSidak`, `Hochberg`, `Hommel` via Wright 1992, `BenjaminiHochberg`, `BenjaminiYekutieli`, `StoreyQValue { lambda }`).
   - `romano_wolf_stepdown` $O(B S + S \log S)$ bootstrap/permutation FWER stepdown p-values.
6. **Kernel Density Estimation (`kde`):**
   - `Kde1d` with 6 kernels (`Gaussian`, `Epanechnikov`, `Triangular`, `Biweight`, `Cosine`, `Uniform`), 4 bandwidth rules (`Scott`, `Silverman`, `SheatherJones` solved via `so_optim::brent_root`, `Fixed`), exact evaluation, and $O(N + M \log M)$ FFT-binned `evaluate_grid_fft` via `so_special::fft`.
   - `KdeNd` multivariate Gaussian KDE backed by `CholeskySolver` on $H = f^2 \hat{\Sigma}$.
7. **Deterministic Resampling (`resampling`):**
   - Rayon-parallel, thread-schedule-invariant `bootstrap_ci` (`Percentile`, `Basic`, `Bca`, `Studentized`), `jackknife`, `permutation_test` (`TwoSample`, `Paired`, `Correlation`), and paired `ResamplingPlan` producers (`bootstrap_with_plan`, `bootstrap_subgroup_with_plan`, `bootstrap_mean_with_plan`, `bootstrap_subgroup_mean_with_plan`, `bootstrap_sd_with_plan`, `bootstrap_subgroup_sd_with_plan`) across `IidUnits`, `OneWayCluster`, `TimeBlock`, and `PanelTimeBlock` with exact `active_min == active_max` constant-plateau preservation.
8. **Online Experimentation & Sequential Testing (`experiments`):**
   - Exact `NoncentralT` `power_two_sample_mean` / `sample_size_two_sample_mean`, `power_two_proportions` / `sample_size_two_proportions`, Schoenfeld `sample_size_log_rank`.
   - `cuped_ab_test` (Deng et al. 2013) and `cupac_lin_ab_test` (Lin 2013 interacted OLS with HC2 SEs).
   - `ratio_metric_ab_test` (clustered Delta-method user-level ratio variance).
   - Johari et al. (2017/2022) `msprt_normal` and `msprt_stream` always-valid inference, plus exact Brownian-motion Gauss–Legendre `group_sequential_bounds` (Lan–DeMets `OBrienFleming` and `Pocock`).
9. **Distribution-Free Conformal Prediction (`conformal`):**
   - `split_conformal_regression`, `cqr_intervals` (Romano et al. 2019), `jackknife_plus_intervals` (Barber et al. 2021), and `adaptive_prediction_sets` (deterministic and randomized APS, Romano et al. 2020).

### Explicit Non-Goals

- No parametric regression models (OLS/WLS/GLM/MixedLM/GAM belong in `so-reg`, an independent sibling crate).
- No time-series/panel econometrics (`so-tsa`, `so-panel`), survival regression (`so-survival`), or causal DML (`so-causal`).
- No direct `libm`, `linearspan`, `pyo3`, or `unsafe` code (`#![forbid(unsafe_code)]`).

### Dependency Boundary

Enforced mechanically by [tools/policy.toml](../../../../tools/policy.toml):

- **Tier:** `domain` (rank 1).
- **Independent Sibling:** Must never depend on `so-reg` (nor may `so-reg` depend on `so-stats`).
- **Workspace dependencies:** `so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`.
- **External dependencies:** `rayon`, `serde`.

---

## 2. Public Rust API Contract

All public types and entry points are re-exported cleanly at the crate root `so_stats`:

| Module | Key Types & Entry Points |
| :--- | :--- |
| `descriptive` | `QuantileMethod`, `TieMethod`, `DescribeSummary`, `mean`, `weighted_mean`, `variance`, `std_dev`, `weighted_variance`, `skewness`, `kurtosis`, `quantile`, `quantile_sorted`, `quantiles`, `median`, `iqr`, `mad`, `trimmed_mean`, `winsorize`, `huber_location`, `sn_scale`, `qn_scale`, `rank_data`, `ecdf`, `describe` |
| `correlation` | `KendallVariant`, `pearson_corr`, `pearson_r`, `spearman_corr`, `spearman_r`, `kendall_tau`, `distance_correlation`, `distance_correlation_u`, `hsic`, `partial_correlation`, `cov_matrix`, `corr_matrix` |
| `parametric` | `LeveneCenter`, `PostHocComparison`, `t_test_1samp`, `t_test_ind`, `t_test_rel`, `z_test_1samp`, `z_test_2samp`, `f_test_var`, `levene_test`, `bartlett_test`, `fligner_killeen_test`, `shapiro_wilk`, `jarque_bera`, `dagostino_pearson`, `anderson_darling_normal`, `ks_1samp`, `ks_2samp`, `cramer_von_mises_1samp`, `cramer_von_mises_2samp`, `anova_oneway`, `welch_anova`, `studentized_range_sf`, `tukey_hsd`, `games_howell` |
| `nonparametric` | `WilcoxonZeroMethod`, `ContingencyResult`, `mann_whitney_u`, `wilcoxon_signed_rank`, `kruskal_wallis`, `friedman_test`, `brunner_munzel`, `mood_median_test`, `sign_test`, `runs_test`, `chi2_gof`, `chi2_contingency`, `fisher_exact_2x2`, `mcnemar_test`, `cochran_q`, `binomial_test` |
| `multiple_testing` | `MultipleTestingMethod`, `MultipleTestingResult`, `adjust_pvalues`, `romano_wolf_stepdown` |
| `kde` | `KernelKind`, `BandwidthRule`, `Kde1d`, `KdeNd` |
| `resampling` | `BootstrapMethod`, `BootstrapResult`, `JackknifeResult`, `PermutationKind`, `bootstrap_ci`, `bootstrap_with_plan`, `bootstrap_subgroup_with_plan`, `bootstrap_mean_with_plan`, `bootstrap_subgroup_mean_with_plan`, `bootstrap_sd_with_plan`, `bootstrap_subgroup_sd_with_plan`, `jackknife`, `permutation_test` |
| `experiments` | `LogRankSampleSize`, `CupedResult`, `RatioMetricResult`, `MsprtResult`, `AlphaSpending`, `GroupSequentialBound`, `power_two_sample_mean`, `sample_size_two_sample_mean`, `power_two_proportions`, `sample_size_two_proportions`, `sample_size_log_rank`, `cuped_ab_test`, `cupac_lin_ab_test`, `ratio_metric_ab_test`, `msprt_normal`, `msprt_stream`, `group_sequential_bounds` |
| `conformal` | `ConformalIntervals`, `ApsResult`, `split_conformal_regression`, `cqr_intervals`, `jackknife_plus_intervals`, `adaptive_prediction_sets` |

### Unified Inference & Error Taxonomy (`so_core::SoError`)

- Every hypothesis test returns `SoResult<so_core::HypothesisTest>` with consistent `statistic`, `p_value`, `df`, `alternative`, `estimate`, `null_value`, and finite two-sided `conf_int: Option<ConfInt>`.
- For correlation tests (`pearson_r`, `spearman_r`, `kendall_tau`, `partial_correlation`), `statistic` and `estimate` both carry the correlation coefficient in `[-1, 1]` (matching SciPy).
- **Error mapping:**
  - `SoError::NonFiniteInput` on any `NaN`/`Inf` data or parameter.
  - `SoError::NumericalInstability` on non-finite callback outputs or BCa degeneracies (outside-hull $p_0 \in \{0, 1\}$, zero jackknife influence variance, or crossed transformation pole $1 - \hat{a}(z_0 + z_\alpha) \le 0$).
  - `SoError::InsufficientObservations` when $n$ or group counts fall below mathematical minimums.
  - `SoError::DimensionMismatch` when paired slices, covariate rows, or matrices disagree in shape.
  - `SoError::InvalidInput` for zero-variance degenerate tests, out-of-range probabilities/alphas, invalid table counts, or $n > 5000$ in `shapiro_wilk`.
  - `SoError::SingularMatrix` for non-SPD covariance matrices in `KdeNd`.
  - `SoError::ConvergenceFailure` when IRLS or sample-size bracketing fails to converge.
  - `SoError::UnsupportedOperation` when requesting 1D-only `BandwidthRule::SheatherJones` in `KdeNd`.

---

## 3. Mathematical & Numerical Invariants

1. **Zero Silent Corruption:** Every entry point validates finiteness, domains, and minimum sample sizes up front; zero-variance degeneracies return typed errors rather than silent `NaN`.
2. **Cancellation-Free & Scale-Equilibrated Formulations:**
   - Two-pass Neumaier-compensated means and sums of squares (`mean_and_sse`, `variance`, `std_dev`, `skewness`, `kurtosis`, `pearson_corr`, `pearson_r`, `corr_matrix`) apply exact constant-plateau (`min == max`) guards, exact power-of-two equilibration (`2^-512` pre-scaling near `f64::MAX` + Sterbenz shift anchoring), and an exact equal-variance / single-`sqrt` correlation ratio (`cxy / vx` when `vx == vy`, `cxy / (vx * vy).sqrt()` when normal finite, `vx.sqrt() * vy.sqrt()` near overflow/underflow) to resist $10^{13} + \varepsilon$ catastrophic cancellation, preserve scale invariance across `1e-300..1e+300`, and return bit-exact `±1.0` (with exact `p_value == 0.0` and `conf_int == None`) on collinear inputs. `spearman_corr` and `spearman_r` use a dedicated exact-mean ($\mu = (n + 1)/2$) rank kernel with exact quarter-integer accumulation ($n \le 131{,}072$, compensated `NeumaierSum` above) and cancellation-free Cauchy–Schwarz identities $1 - D_- / (2 S_{xx})$ and $-1 + D_+ / (2 S_{xx})$ near $\pm 1$, guaranteeing bit-exact `±1.0` on all strictly monotone transforms (with or without ties) while preserving `< 1.0` accuracy on single-swap near-monotone series up to $n = 480{,}000$. `pearson_corr` and `spearman_corr` accept $n \ge 2$ without hypothesis-test/CI overhead (`pearson_corr` allocates zero heap memory). `quantile_sorted` evaluates Hyndman–Fan R1–R9 in $O(1)$ time with zero allocations, validating endpoints and the accessed bracket for finiteness and monotonicity while guarding opposite-sign interpolation against `hi - lo` overflow and `0.0 * Inf` `NaN`. Overflowing spread statistics (`variance`, `std_dev`, `iqr`, `mad`, `describe`) return explicit `SoError::NumericalInstability`.
   - `shapiro_wilk` computes $1 - W = \frac{1}{2}\|\hat{z} - a\|_2^2(1 + \sqrt{W})$ to preserve accuracy in $\ln(1 - W)$ near $W = 1$.
   - `anderson_darling_normal` accumulates `log_ndtr` + `log_norm_sf` without `log(1 - Phi)`.
   - `ks_2samp` uses a strictly convex rejection-probability lattice recursion with zero subtraction.
   - `studentized_range_sf` integrates the strictly positive factored range tail $\bar{\Phi}(z + w)\sum a^j b^{k-2-j}$ centered at $z = -w/2$.
   - `ratio_metric_ab_test` uses the non-negative linearized score variance $\sum (N_i - \hat{R}D_i)^2 / (n(n-1)\bar{D}^2)$.
3. **Bit-Reproducible Parallelism & Sound BCa Guards:** `bootstrap_ci` and `permutation_test` derive independent child streams via `SoRng::seed(seed).split_stream(b as u64)`, guaranteeing identical outputs across all thread counts. BCa uses tie-unbiased mid-rank $p_0$, scale-normalized leave-one-out jackknife acceleration $\hat{a}$, and rejects outside-hull $p_0$, zero influence variance, and crossed poles $1 - \hat{a}(z_0 + z_\alpha) \le 0$ loudly with `SoError::NumericalInstability`.
4. **Finite-Sample Exact Guarantees:** Conformal calibration uses exact $\lceil (n + 1)(1 - \alpha) \rceil$ (returning unbounded intervals if $> n$), and `msprt_normal` / `msprt_stream` satisfy exact anytime-valid martingale duality (`0.0` lies outside `conf_seq` iff `rejected`).

Detailed derivations and complexity analyses live in [Stats, Resampling, Experiments & Conformal Algorithm Note](../../algorithms/domain/stats-and-experiments.md).

---

## 4. Surface Exposure Contract

- **Rust Umbrella (`statoxide`):** Re-exported as `statoxide::stats` behind the `stats` Cargo feature (included in `domain` and default `full`), with core descriptive, testing, KDE, resampling, experimentation, and conformal symbols in `statoxide::prelude`.
- **Python Facade (`so-py`):** Shipped as `statoxide.stats` (`so.stats`), exposing zero-copy NumPy-backed functions releasing the GIL around Rust compute (including Box–Cox/Yeo–Johnson, entropy, inter-rater $\kappa$, meta-analysis, multi-distribution Anderson–Darling, $k$-sample AD, Lilliefors, Epps–Singleton, BWS, Dunnett, TOST, CUPED/CUPAC, mSPRT, Lan–DeMets, and Conformal Prediction) with zero statistical algorithms duplicated in Python.

---

## 5. Oracle Verification Plan

Verification tolerances follow [Verification & Oracles](../../architecture/verification-and-oracles.md):

| Module | Authoritative Reference Oracles | Target Tolerance |
| :--- | :--- | :--- |
| `descriptive` | NumPy `quantile(method=...)`, R `quantile(type=1..9)`, SciPy `skew`/`kurtosis`/`rankdata`/`trim_mean`, R `robustbase::Sn`/`Qn`, `MASS::huber` | $\le 10^{-12}$ (moments/quantiles), $\le 10^{-6}$ ($S_n, Q_n$, Huber) |
| `correlation` | SciPy `pearsonr`/`spearmanr`/`kendalltau`, R `energy::dcor`/`bcdcor`, `pingouin.partial_corr` | $\le 10^{-11}$ (coefficients), $\le 10^{-8}$ (p-values) |
| `parametric` | SciPy `ttest_*`/`levene`/`bartlett`/`fligner`/`shapiro`/`jarque_bera`/`normaltest`/`kstest`/`ks_2samp`/`cramervonmises`/`f_oneway`/`tukey_hsd`, R `shapiro.test`/`oneway.test`/`ptukey`, `nortest::ad.test` | $\le 10^{-10}$ (statistics), $\le 10^{-5}$ (AS R94 / AD / Studentized range p-values) |
| `nonparametric` | SciPy `mannwhitneyu`/`wilcoxon`/`kruskal`/`friedmanchisquare`/`brunnermunzel`/`median_test`/`chisquare`/`chi2_contingency`/`fisher_exact`/`binomtest`, `statsmodels` `mcnemar`/`cochrans_q` | $\le 10^{-11}$ (exact DP / hypergeometric / binomial), $\le 10^{-8}$ (asymptotic) |
| `multiple_testing` | R `p.adjust` (`bonferroni`/`holm`/`hochberg`/`hommel`/`BH`/`BY`), `statsmodels.multipletests`, R `qvalue`, R `wildrwolf` | $\le 10^{-12}$ |
| `kde` | SciPy `gaussian_kde`, R `stats::bw.SJ(method="ste")` / `density` | $\le 10^{-12}$ (exact & $d$-D parity), $\le 10^{-3}$ (FFT binned vs exact) |
| `resampling` | Analytical jackknife variance bias removal, SciPy `bootstrap(method="BCa")`, thread-count bit invariance | Bit-exact across threads; MC parity within SE |
| `experiments` | R `power.t.test`/`power.prop.test`, `gsDesign::gsDesign(sfu=sfLDOF/sfLDPocock)`, Johari et al. (2017) mSPRT duality, Deng et al. (2013) CUPED, Lin (2013) OLS+HC2 | $\le 10^{-10}$ (exact power / mSPRT / CUPED / Lin), $\le 10^{-4}$ (Lan–DeMets boundaries) |
| `conformal` | Exact order-statistic identities, Romano et al. (2019/2020) CQR/APS & Barber et al. (2021) Jackknife+ coverage theorems | Exact finite-sample coverage bounds |

---

[Algorithm Note](../../algorithms/domain/stats-and-experiments.md) &bull; [so-core Spec](../kernel/so-core.md) &bull; [so-special Spec](../kernel/so-special.md) &bull; [so-dist Spec](../kernel/so-dist.md) &bull; [Specifications Index](../README.md)
