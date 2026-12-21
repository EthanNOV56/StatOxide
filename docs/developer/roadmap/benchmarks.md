# 4-Layer Benchmark &amp; Accuracy-Oracle Specification

> **Scope &amp; Baseline:** This specification defines StatOxide's unified performance benchmarking and accuracy-oracle verification architecture across the **20-crate** Rust/Python/`so-r2` workspace and companion [`r-statoxide`](https://github.com/EthanNOV56/r-statoxide) package. It adheres strictly to [AGENTS.md](../../../AGENTS.md) &sect;5 (numerical and statistical red lines), &sect;7 (`CARGO_BUILD_JOBS=4`, `RAYON_NUM_THREADS=4`, strictly serialized Cargo builds), and &sect;10 verification gates.
>
> **Release Status:** StatOxide **`0.7.0`** (`LinearSpan 0.1.4` + `ArborSum 0.2.1`, `52` external Cargo deps) ships **9 pure-Rust zero-dependency Layer-1 benchmark suites (48 cases)**, the reusable Python benchmark harness (`py-statoxide/benches/harness.py`), the unified benchmark orchestrator (`tools/run_benchmarks.py`), the ecosystem coverage &amp; registry auditor (`tools/coverage_report.py`), and `justfile` / CI automation (expanding the 6 Python benchmark scripts from `0.6.0`).

---

## 1. Unified Benchmark &amp; Coverage Commands

Run all commands sequentially (never run concurrent Cargo builds against the same `target/` directory):

```bash
# Ecosystem coverage & 20-crate benchmark registry audit
just coverage-audit    # python3 tools/coverage_report.py --verify --json target/coverage/ecosystem-coverage.json --markdown target/coverage/ecosystem-coverage.md
just cov-rust          # cargo llvm-cov --workspace --exclude so-py --lcov --output-path target/coverage/rust.lcov
just cov-py            # pytest coverage on py-statoxide -> target/coverage/

# Layer-1 Rust & Layer-2 Python benchmarks
just bench             # python3 tools/run_benchmarks.py --layer rust --threads 4
just bench-quick       # python3 tools/run_benchmarks.py --layer all --quick --threads 4
just bench-macro       # python3 tools/run_benchmarks.py --layer py --threads 4

# Direct orchestrator options (filtering & regression checking against a baseline)
python3 tools/run_benchmarks.py --layer rust --quick --threads 4 --filter linalg --out target/benches/latest.json --markdown target/benches/latest.md
python3 tools/run_benchmarks.py --layer all --quick --threads 4 --compare target/benches/baseline.json --max-regression-pct 25.0
```

| Tool / Helper | Role | Key CLI Flags / Exports |
| :--- | :--- | :--- |
| `tools/coverage_report.py` | Stdlib-only Python 3.11+ auditor scanning [tools/policy.toml](../../../tools/policy.toml), `crates/*/benches/*.rs` (targets, parsed cases, and layout/concurrency hints), `py-statoxide/benches/*.py`, AST-level `.pyi` symbol coverage across `py-statoxide/statoxide/*.pyi` and `py-statoxide/tests/oracles/`, [coverage-matrix.md](coverage-matrix.md), and the mechanical Rust/Python/R surface parity ratchet (`tools/rust_surface_parity.py`) | `--verify`, `--json <path>`, `--markdown <path>`, `--r-repo <path>`, `--no-r-repo`, `--quiet` |
| `tools/run_benchmarks.py` | Stdlib-only Python 3.11+ unified runner orchestrating Layer-1 Rust (`BENCH_JSON:{...}` stdout stream) and Layer-2 Python scripts with pinned thread counts, rival detection, and regression guards | `--layer {rust,py,all}`, `--quick`, `--threads <N>`, `--filter <substr>`, `--out <path>`, `--markdown <path>`, `--compare <baseline.json>`, `--max-regression-pct <pct>` |
| `py-statoxide/benches/harness.py` | Reusable Python benchmark helper providing thread-pinning env setup, warmup + `time.perf_counter_ns` median/IQR/min timing, Linux `/proc/self/status` `VmHWM` (`resource.getrusage` fallback) peak RSS, `BenchRecord` JSON/Markdown serialization, and optional `detect_rivals()` | `BenchRecord`, `detect_rivals()`, thread-pinning &amp; RSS helpers |

---

## 2. Existing Benchmark Audit &amp; Consolidation Policy

### 2.1 Existing Python Benchmark Scripts (`py-statoxide/benches/`, 42 Workloads across 6 Scripts)

| Script | Workloads | Covered Scope &amp; Scale | Current External Rivals |
| :--- | :---: | :--- | :--- |
| `py-statoxide/benches/bench_dense_products.py` | 12 | Internal accuracy &amp; latency regression guard (`--save-reference`/`--compare-reference`): `ols`, `logit`, `reml`, `iv`, `match`, `filter1`, `smooth1`, `filter4`, `smooth4`, `var`, `rpca`, and `cox`, reporting max abs error and median &mu;s | Self-reference regression only |
| `py-statoxide/benches/bench_wave1_kernel.py` | 5 | Special functions ($N = 100\text{k}$), 2-way HDFE ($N = 50\text{k}, 2000 \times 50$), pentadiagonal HP filter ($100\text{k}$), IPM QuantReg ($N \in \{500, 5\text{k}, 20\text{k}\}, p = 10$), ElasticNet CD ($5\text{k} \times 50$) | `scipy.special`, `pyhdfe`, `statsmodels` (`hpfilter`, `QuantReg`), `sklearn.ElasticNet` |
| `py-statoxide/benches/bench_wave2_stats_reg.py` | 7 | `kendall_tau` ($100\text{k}$), `mann_whitney_u` ($50\text{k}$ vs $50\text{k}$), FFT `kde1d_eval` ($100\text{k}, M = 512$), `fit_ols`+HC3/2-way cluster ($50\text{k} \times 20$), `fit_glm` Logit ($50\text{k} \times 15$), `fit_lmm` REML ($10\text{k}$, 200 groups), `lowess` ($5\text{k}$) | `scipy.stats`, `statsmodels` (`OLS`, `GLM`, `MixedLM`, `lowess`) |
| `py-statoxide/benches/bench_wave3_panel_tsa.py` | 6 | `fit_fe_ols` 2-way FE + 2-way cluster ($50\text{k} \times 10$), `fit_iv` 2SLS+cluster ($50\text{k}$), `fit_garch` GARCH(1,1)-$t$ ($T = 5\text{k}$), `fit_arima` ARMA(2,1) ($T = 2\text{k}$), `fit_var` VAR(4)+OIRF ($5\text{k}, K = 5$), `stl_decompose` ($10\text{k}, m = 12$) | `linearmodels`, `arch`, `statsmodels` (`SARIMAX`, `VAR`, `STL`) |
| `py-statoxide/benches/bench_wave4.py` | 6 | `fit_hist_gbdt_regressor` ($20\text{k} \times 20$, 100 trees), `fit_random_forest_regressor` ($5\text{k} \times 15$), `fit_dml_plr` (Ridge &amp; HistGBDT, $5\text{k} \times 20$), `fit_dml_irm`, `fit_linear_dml`, `fit_causal_forest_dml` ($2\text{k} \times 10$) | `sklearn`, `lightgbm`, `doubleml`, `econml` |
| `py-statoxide/benches/bench_wave5.py` | 6 | `fit_cox_ph` ($20\text{k} \times 10$), `kaplan_meier` ($100\text{k}$), `concordance_index` ($50\text{k}$), `ledoit_wolf_cov` &amp; `fit_gmm` ($10\text{k} \times 30$), Bayesian NUTS (4&times;1000+1000: LinReg/LogReg, Eight Schools), `psis_loo` &amp; `ess_bulk` | `lifelines`, `sklearn`, `pymc`, `arviz` |

### 2.2 Remaining Coverage Gaps &amp; Replace-Don't-Append Consolidation

1. **Remaining Layer-1 Rust crates to add in Wave A:** `so-dev` lands pure-Rust Layer-1 suites for **9 flagship crates (48 cases)** (`so-special`, `so-linalg`, `so-autodiff`, `so-infer`, `so-reg`, `so-panel`, `so-tsa`, `so-survival`, `so-bayes`); the remaining 7 compute crates (`so-optim`, `so-dist`, `so-formula`, `so-stats`, `so-learners`, `so-causal`, `so-multivar`) plus `so-core` and `so-r2` are scheduled next.
2. **Remaining unbenchmarked domain subsystems:** Additional staggered DiD estimators (`SunAbraham`/`BorusyakImputation`), SCM/SDID/ASCM, Dynamic Panel GMM, SUR/3SLS; GEE, discrete choice (MNLogit/Ordered/ZIP/ZINB/Hurdle/Tobit/Heckman), GLMM, GAM, RLM/MM, Debiased Lasso, CR2/Wild Cluster Bootstrap; `AutoArima`, `EtsModel`, `ThetaModel`, `mstl_decompose`, `UnobservedComponents`, `DynamicFactor`, `MarkovSwitching`, `DccGarch`, `Vecm`, `LocalProjections`, streaming SPA/MCS; `RoystonParmarModel`, `AalenJohansen`, `CoxTimeVarying`, IPCW metrics; `SemModel`, `VineCopula`, EVT, `FastIca`, `PlsRegression`, `graphical_lasso`; `GrfCausalForest`/`Quantile`/`Iv`, `Tmle`, `DrLearner`/`XLearner`/`RLearner`, `PolicyTree`; `sample_smc` and high-dimensional NUTS ($D \ge 100\text{–}1000$).
3. **Missing cross-ecosystem macro rivals:** R (`fixest`, `survival`, `lme4`, `glmmTMB`, `mgcv`, `grf`, `lavaan`, `did`, `rdrobust`, `survey`, `forecast`), Julia (`FixedEffectModels.jl`, `MixedModels.jl`, `OnlineStats.jl`, `Turing.jl`, `RxInfer.jl`), Stan / `nutpie` / `nuts-rs` / `NumPyro` / `BlackJAX`, `pyfixest` (Rust core), `statsforecast` / `augurs`, `XGBoost` / `CatBoost` / `scikit-survival` / `MAPIE` / `spreg` / `mgwr`.
4. **Consolidation policy (Replace, Don't Append):** Keep `py-statoxide/benches/bench_dense_products.py` as a fast internal accuracy+latency guard; migrate the 30 workloads from `bench_wave1`–`bench_wave5` onto `py-statoxide/benches/harness.py` and modular domain suites managed by `tools/run_benchmarks.py`, retiring the older ad-hoc scripts once migrated.

---

## 3. Unified 4-Layer Benchmark Architecture

```mermaid
flowchart TD
    L1["Layer 1: Pure-Rust Micro & Kernel Benches (crates/*/benches/ + just bench + 0-alloc guards)"]
    L2["Layer 2: Cross-Ecosystem Macro CPU Suite (Python + R + Julia + Stan/nutpie, Fair Pinning & VmHWM)"]
    L3["Layer 3: Accuracy-vs-Speed Pareto & Adversarial Oracle (NIST StRD, posteriordb, SBC, BH-FDR, V1-V18+)"]
    L4["Layer 4: Future GPU vs CPU Crossover Harness (N/B/C/S Grid, E2E vs Device-Resident, StrictF64 Audit)"]

    L1 --> L2 --> L3 --> L4
```

---

### Layer 1: Pure-Rust Zero-Dependency Micro &amp; Kernel Benchmarks (`crates/*/benches/` + `just bench`)

#### 3.1 Zero-Dependency Design &amp; Shared CLI / `BENCH_JSON` Contract
- **Zero new Cargo dependencies:** To keep StatOxide's external dependency count at **52**, Layer-1 benchmark binaries use self-contained `[[bench]] harness = false` targets built strictly on `std::time::Instant`, `std::hint::black_box`, and deterministic seeded generators (`SoRng` where `so-core` is already a dependency, or a deterministic PRNG in `zero_workspace_deps` crates such as `so-special`).
- **Strict lint &amp; safety hygiene:** Every benchmark binary enforces `#![forbid(unsafe_code)]`, zero `.unwrap()`/`.expect()`/`panic!()` (returning `std::process::ExitCode`), and explicit `reason = "..."` on `clippy::print_stdout`/`clippy::print_stderr` allows.
- **Shared CLI contract (consumed by `tools/run_benchmarks.py` and `just bench-quick`):**
  - `--bench` — ignored cleanly (passed automatically by `cargo bench`).
  - `--quick` — runs compact smoke workloads and fewer iterations so all binaries finish in a few seconds.
  - `--filter <substr>` — executes only cases whose `name` contains `<substr>`.
  - `--json` — emits one `BENCH_JSON:{...}` line per case containing:
    `{"crate":"<crate>","bench":"<bench>","name":"<case>","iters":N,"median_us":F,"iqr_us":F,"min_us":F,"max_abs_err":F_or_null,"threads":T}`
- **Thread sweeps &amp; zero-allocation verification:** Benchmarks respect `RAYON_NUM_THREADS` (default `4` via `justfile`) and validate a finite/known accuracy invariant (`max_abs_err`) on every workload. Hot loops in `so-autodiff`, `so-optim`, `so-bayes`, and `so-infer` are additionally paired with counting-allocator 0-heap-allocation regression checks.

#### 3.2 Crate-by-Crate Layer-1 Hot-Path Matrix (9 Active Suites / 48 Cases + Planned Wave A)

| Crate | Target File | Status | Core Hot-Path Workloads | Key Metrics &amp; Guards |
| :--- | :--- | :---: | :--- | :--- |
| `so-special` | `crates/so-special/benches/special_kernels.rs` | Active (`so-dev`, 6 cases) | `norm_ppf_erf_roundtrip`, `gammainc_and_inv`, `betainc_and_inv`, `bessel_j_k_wronskian`, `fft_rfft_autocov`, `quad_adaptive_and_gh` | &mu;s/call, `max_abs_err` round-trip/Wronskian checks |
| `so-linalg` | `crates/so-linalg/benches/linalg_kernels.rs` | Active (`so-dev`, 6 cases) | `gram_xtx_dense`, `col_piv_qr_ls`, `cholesky_factor_solve`, `svd_thin_factor`, `hdfe_two_way_demean`, `sparse_spd_cg_and_banded` | &mu;s/solve, residual `max_abs_err`, pinned threads |
| `so-autodiff` | `crates/so-autodiff/benches/autodiff_graph.rs` | Active (`so-dev`, 5 cases) | `graph_logistic_val_grad`, `graph_normal_val_grad`, `graph_logistic_hvp`, `graph_cholesky_logdet_quad`, `forward_hyperdual_hessian` | &mu;s/eval, analytic/FD `max_abs_err`, `EvalWorkspace` reuse |
| `so-infer` | `crates/so-infer/benches/infer_kernels.rs` | Active (`so-dev`, 5 cases) | `estimate_compose_hc0_cr0`, `estimate_hac_newey_west`, `estimate_driscoll_kraay`, `resampling_cluster_bca`, `posterior_rhat_ess` | &mu;s/op, SE/CI/diagnostic accuracy checks, $O(m)$ scratch |
| `so-reg` | `crates/so-reg/benches/reg_hot.rs` | Active (`so-dev`, 6 cases) | `ols_fit_hc3`, `glm_binomial_logit_irls`, `glm_poisson_log_irls`, `lmm_reml_random_intercept`, `ridge_and_elastic_net`, `quantreg_ipm_median` | &mu;s/fit, recovery &amp; optimality `max_abs_err` |
| `so-panel` | `crates/so-panel/benches/panel_hot.rs` | Active (`so-dev`, 5 cases) | `fe_ols_two_way_hdfe`, `fe_ols_prepared_multi_outcome`, `iv_2sls_clustered`, `did_callaway_santanna`, `rdd_sharp_cct` | &mu;s/fit, FWL / DGP recovery `max_abs_err` |
| `so-tsa` | `crates/so-tsa/benches/tsa_hot.rs` | Active (`so-dev`, 5 cases) | `kalman_filter_smoother`, `arima_101_mle`, `garch_11_mle`, `var_p4_oirf`, `stl_decompose_seasonal` | &mu;s/fit, log-lik / reconstruction `max_abs_err` |
| `so-survival` | `crates/so-survival/benches/survival_hot.rs` | Active (`so-dev`, 5 cases) | `kaplan_meier_rmst`, `cox_ph_efron`, `aft_weibull_mle`, `concordance_index_nlogn`, `fine_gray_competing_risks` | &mu;s/fit, concordance / partial-lik accuracy checks |
| `so-bayes` | `crates/so-bayes/benches/bayes_hot.rs` | Active (`so-dev`, 5 cases) | `nuts_linear_regression`, `nuts_eight_schools_ncp`, `advi_meanfield_logistic`, `pathfinder_multipath_logistic`, `laplace_exact_hessian` | &mu;s/run, posterior / ELBO / Hessian checks |
| `so-optim` | `crates/so-optim/benches/optim_solvers.rs` | Planned (Wave A) | `minimize_lbfgs_b`, `minimize_trust_region_ncg`, `solve_quantile_lp`, Gram ElasticNet CV path | ms/solve, iter/s, 0-alloc inner loop |
| `so-dist` | `crates/so-dist/benches/dist_kernels.rs` | Planned (Wave A) | Representative distribution `log_pdf`/`cdf`/`sample` + 9 `Bijector` forward/inverse Jacobians | ns/eval, 0 alloc |
| `so-formula` | `crates/so-formula/benches/formula_materialize.rs` | Planned (Wave A) | Wilkinson–Rogers + `C()` + `bs()` + HDFE parse, `FormulaEncoding::fit` &amp; `transform` ($N = 100\text{k}$) | ms/fit, ms/transform, peak bytes |
| `so-stats` | `crates/so-stats/benches/stats_kernels.rs` | Planned (Wave A) | `kendall_tau`, `mann_whitney_u`, FFT `Kde1d`, `dCor`, `romano_wolf_stepdown`, `cqr_intervals` | ms/call, thread scaling |
| `so-learners` | `crates/so-learners/benches/learners_hot.rs` | Planned (Wave A) | `ArborSum` `HistGbdtRegressor` ($100\text{k} \times 50$), `GrfCausalForest` honest splits &amp; sparse leaf weights | ms/tree, thread scaling |
| `so-causal` | `crates/so-causal/benches/causal_hot.rs` | Planned (Wave A) | `DmlPlr`/`DmlIrm` cross-fitting, `CausalForestDml`, `PolicyTree`, ADMG `ID` | ms/fit, orthogonal score check |
| `so-multivar` | `crates/so-multivar/benches/multivar_hot.rs` | Planned (Wave A) | `SemModel` ML/DWLS, `VineCopula`, `ledoit_wolf_cov` (full &amp; low-rank), `RandomizedPca`, `GevFit`/`GpdFit` | ms/fit, objective check |

---

### Layer 2: Cross-Ecosystem Macro CPU Suite (Python + R + Julia + Stan/`nutpie`)

#### 3.3 Fair Pinning Protocol
Every Layer-2 comparison run through `tools/run_benchmarks.py` and `py-statoxide/benches/harness.py` enforces four fairness invariants:

1. **Identical thread budget &amp; process isolation:** Pin `N_THREADS` (`1`, `4`, or physical cores) simultaneously across `RAYON_NUM_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMBA_NUM_THREADS`, `JULIA_NUM_THREADS`, and `STAN_NUM_THREADS`. Run each rival in an isolated subprocess to avoid cross-library allocator or BLAS pool interference.
2. **Cold start vs. warm steady state:** Separate `cold_start_ms` (including Numba JIT, Julia first-call compilation, Stan C++ compilation, or PyTensor graph compilation) from `warm_median_ms` (1–2 warmup passes followed by $R \ge 5$ timed runs reporting **median, IQR [P25, P75], and min**).
3. **Peak memory accounting:** Measure Linux `/proc/self/status` **`VmHWM`** (with `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss` fallback), plus R `gc()` and Julia `@allocated` totals where applicable.
4. **Matched statistical conventions ([AGENTS.md](../../../AGENTS.md) &sect;5):** Match convergence tolerances (e.g., `gtol = 1e-8`, `demean_tol = 1e-8`), small-sample DoF corrections, tie-handling rules (Efron vs. Breslow), `MissingPolicy`, and random seeds. Record timeouts, OOMs, and divergences explicitly as `TIMEOUT`, `OOM`, or `DIVERGED`—never skip silently.

#### 3.4 Seven Authoritative Cross-Ecosystem Macro Workload Suites

1. **Econometrics &amp; HDFE (`pyfixest`, R `fixest`, `FixedEffectModels.jl`, `linearmodels`, `statsmodels`):**
   - `hdfe_random_scale`: $N \in \{100\text{k}, 1\text{M}, 5\text{M}, 10\text{M}\}$, 2–10 covariates, 1-way ($100\text{k}$ levels) and 2-way ($100\text{k} \times 100$) FE with 1-way/2-way cluster and Driscoll–Kraay SEs.
   - `hdfe_akm_hard`: $N \in \{500\text{k}, 2\text{M}, 8\text{M}\}$ banded high-spectral-radius bipartite graphs ($400\text{k} \times 50\text{k}$) + 3-way FE (`indiv + year + firm`), stressing alternating projections/CG and 2-core XOR peeling.
   - `hdfe_multi_and_glm`: multi-estimation `sw`/`csw` 6-model tables, `fepois`/`feglm` (with separation detection), and Wild Cluster Bootstrap ($B = 2{,}000$).
   - `iv_did_rdd`: 2SLS/LIML+HDFE ($500\text{k}$), staggered DiD (`CallawaySantAnna`/`SunAbraham` vs. R `did`/`fixest::sunab`, $100\text{k} \times 20$), `SyntheticDid`, and CCT RDD ($50\text{k}$ vs. R `rdrobust`).
2. **Mixed Models &amp; GAM (`MixedModels.jl`, R `lme4`, R `glmmTMB`, R `mgcv`, `statsmodels`):**
   - `lmm_5group`: `MixedModelsDatasets` canonical progression (`Dyestuff`, `sleepstudy`, `Pastes`, `InstEval` 73k 3-way crossed, `kb07` 8D random slopes, `ml1m` 1M crossed, and binomial GLMM `contra` Laplace vs. `nAGQ = 7`).
   - `gam_bigdata`: $N \in \{10\text{k}, 100\text{k}, 1\text{M}, 5\text{M}\}$, 5–10 smooths + tensor interaction `te(x1, x2)` comparing REML smoothness selection and peak RSS against `mgcv::bam(discrete = TRUE)`.
3. **Time Series, Batch Forecasting &amp; Volatility (`statsforecast`, `augurs`, R `forecast`, `statsmodels`, `arch`):**
   - `m4_m5_batch`: M4 Daily (4,227 series), Hourly (414), Quarterly (24k), Monthly (48k), and M5 ($10\text{k}\text{–}100\text{k}$ series) across `AutoETS`, `AutoARIMA`, `Theta`, and `MSTL`, tracking cold+warm runtime, MASE/sMAPE, and flagging `statsmodels.ETSModel` divergence.
   - `arch_vol_and_mcs`: single- and 1,000-asset `GARCH(1,1)-t`/`EGARCH`/`GJR-GARCH` ($T = 5\text{k}\text{–}20\text{k}$), RV/BNS jump tests, and streaming $O(T)$ `SPA`/`MCS` ($T = 5\text{k}, M \in \{50, 200, 500\}, B = 5\text{k}$) vs. `arch` peak RSS.
4. **Survival Analysis (R `survival`, `lifelines`, `scikit-survival`):**
   - `surv_cox_scale`: `flchain`/`rossi`/`whas500` + synthetic $N \in \{20\text{k}, 100\text{k}, 500\text{k}\}, p \in \{10, 50, 200\}$ across Cox PH (Breslow/Efron/high ties), `CoxTimeVarying`, AFT, Royston–Parmar, and Fine–Gray.
   - `surv_metrics_scale`: $N \in \{50\text{k}, 200\text{k}, 500\text{k}\}$ Fenwick C-index, Uno C-index, IPCW Brier/IBS, and time-dependent AUC.
5. **Causal Inference &amp; Tabular Learners (`DoubleML`, `EconML`, R `grf`, `LightGBM`, `XGBoost`, `CatBoost`, `scikit-learn`):**
   - `causal_dml_grf`: DoubleML DGPs &amp; 401(k) (PLR/IRM/DiDMulti/APOS), EconML IHDP/ACIC/$50\text{k}$ synthetic, R `grf` Wager–Athey / ATW simulations ($N \in \{2\text{k}, 10\text{k}, 50\text{k}\}, 2{,}000$ trees, tracking runtime + CATE RMSE + 95% coverage), and Criteo 1M subset.
   - `gbdt_stat_losses`: Higgs ($1\text{M}$ / $11\text{M} \times 28$), Epsilon ($400\text{k} \times 2000$), Airline, and YearPredictionMSD across MSE, Quantile, Poisson, Tweedie, Huber, and Cox losses.
6. **Bayesian &amp; PPL (`CmdStan`, `PyMC 5`, `nutpie`/`nuts-rs`, `NumPyro`, `BlackJAX`, `ArviZ`):**
   - 15–20 model `posteriordb` reference suite (`eight_schools_centered`, `eight_schools_noncentered`, `radon`, `earnings-logearn_interaction`, `kidscore_momhs`, `nes2000`, `arK`, `garch11`, `gp_pois_regr`, `low_dim_gauss_mix`, HMM, and high-dimensional logistic regression $D \in \{100, 500, 1000\}$).
   - **Five required metrics:** (1) Bulk ESS/sec &amp; Tail ESS/sec; (2) hardware-independent ESS/grad; (3) `compile_time_s` + `warmup_time_s` + `sample_time_s` split; (4) single leapfrog &amp; `logp+grad` latency (&mu;s); (5) approximate inference (`ADVI`, `Pathfinder`, dense vs. TMB sparse `Laplace`, `SMC` $\ln Z$).
7. **Classical Stats, Multivariate, Spatial, Survey &amp; Conformal (`scipy` ASV mirror, R `lavaan`, `spreg`/`mgwr`, R `survey`/`svy`, `MAPIE`/`crepes`, `pymarginaleffects`):**
   - `scipy_asv_mirror`: $N = 10^6$ distribution PDF/CDF peak memory, FFT KDE, `Kendalltau`/`BrunnerMunzel`, QMC Sobol, and $O(m)$ `ResamplingPlan` vs. `scipy.stats.bootstrap` ($N = 50\text{k}, B = 5{,}000$) peak RAM.
   - `sem_copula_evt`: CFA/SEM ($N \in \{500, 10\text{k}\}$, 10–30 indicators vs. `lavaan`), `VineCopula` ($d = 10, N = 10\text{k}$), and `GevFit`/`GpdFit` ($100\text{k}$).
   - `spatial_survey_conformal` (activated with Waves B–C): US Counties ($3{,}085$) &amp; Census Tracts ($10\text{k}\text{–}70\text{k}$) SAR/MGWR; NHANES / ACS PUMS ($100\text{k}\text{–}3\text{M}$, 80–200 BRR/JKn replicates); UCI/M4 conformal coverage &amp; interval width.

---

### Layer 3: Accuracy-vs-Speed Pareto Frontier &amp; Adversarial Oracle Suite

StatOxide never trades numerical soundness for headline speed. Every Layer-2 timing entry binds domain-appropriate accuracy metrics alongside an expanded adversarial boundary suite:

#### 3.5 Mandatory Companion Accuracy Fields

| Domain | Required Accuracy Metrics | Authoritative Reference Oracle |
| :--- | :--- | :--- |
| Linear / GLM / HDFE / IV / Mixed | `max_abs_err` ($\hat\beta, \text{SE}$), `rel_err`, **NIST StRD LRE** (certified decimal digits) | NIST StRD, R `fixest`/`lme4`/`sandwich`, `mpmath` |
| Special functions &amp; distributions | `max_ulp_err` / `rel_err` (including $p = 10^{-15}$ extreme tails &amp; log space) | `mpmath` (50 decimal digits), Boost, SciPy |
| Time series &amp; forecasting | **MASE / sMAPE / RMSSE**, log-likelihood diff, zero-divergence rate | M4 benchmarks, R `forecast`, `arch` |
| Survival / Causal / Learners | C-index / IBS error, ATE bias, **empirical 95% CI coverage**, $\sqrt{\text{PEHE}}$ | Analytic DGPs, R `survival`/`grf`/`DoubleML` |
| Bayesian / PPL | **Bulk/Tail ESS, split rank-$\hat R$**, `posteriordb` **1-Wasserstein distance**, **SBC ECDF-diff**, **`nutpie`-style ESS-adjusted BH-FDR ($q = 0.001$) moment tests** | `posteriordb` golden draws, analytic conjugates, SBC |
| Conformal prediction | Marginal/group empirical coverage ($\ge 1 - \alpha$), mean width, Winkler/Pinball score | Finite-sample theoretical bound $1 - \alpha$ |

#### 3.6 Adversarial Pitfall Extension Suite (Extending V1–V18)

In addition to the 18 verified adversarial numerical boundary proofs in [Public Verification Corpus (V1–V18)](../../verification/README.md), Layer 3 tracks 10 cross-ecosystem pitfall sentinels:
1. Ill-conditioned polynomials (NIST `Filip`, `Wampler`, `Longley`) verifying LRE $\ge 11\text{–}14$ digits.
2. `statsmodels.ETSModel` M4 Monthly/Quarterly divergence cases verifying finite bounded StatOxide ETS.
3. Extreme quantiles ($\tau \in \{0.01, 0.99\}$) verifying Mehrotra IPM optimality vs. IRLS stalling.
4. Singular boundary random-effect variance ($\hat\sigma_u^2 \to 0$) verifying clean convergence without false failure.
5. HDFE singletons, nested FEs, continuous-slope zero-group DoF, and explicit `HC2`/`HC3`-with-absorbed-FE refusal.
6. Extreme propensities ($\hat e(X) \in [10^{-5}, 1 - 10^{-5}]$) and weak IVs (Crump overlap, isotonic calibration, Anderson–Rubin CIs).
7. Survey subpopulation domain mask vs. row-filtering trap and `LonelyPsuPolicy` single-PSU strata guard.
8. Continuous causal discovery (`DAGMA`) raw vs. standardized varsortability sensitivity diagnostic.
9. Centered Eight Schools funnel geometry tracking divergences, Tail ESS, and 1-Wasserstein for WALNUTS / Fisher low-rank mass matrices.
10. Zero silent `NaN`/`Inf` dropping and seeded cross-thread determinism (`1` vs. `4` vs. `max` threads).

Pareto summaries emit `pareto_frontier.json` and Markdown/SVG scatter tables plotting normalized latency (or `1 / ESS/s`) against `log10(rel_err)` / 1-Wasserstein / MASE.

---

### Layer 4: Future GPU vs. CPU Crossover Harness (Wave D)

GPU benchmarks are forbidden from reporting cherry-picked kernel-only speedups. Every Layer-4 benchmark characterizes the full **CPU-to-GPU crossover curve** and **numerical precision delta** across four scaling axes:

| Scaling Axis | Sweep Grid | Representative Workloads | Expected Crossover Region |
| :--- | :--- | :--- | :--- |
| **Rows / Problem size $N$** | $\{10^3, 10^4, 5 \times 10^4, 10^5, 5 \times 10^5, 10^6, 5 \times 10^6, 10^7\}$ | Dense `gram_xtx`/QR/SVD/GLM-IRLS, AKM HDFE LSMR, HistGBDT, GP, MGWR | Dense BLAS-3: $N \cdot P \ge 10^7$; HDFE: $N \ge 10^6$; GBDT: $N \ge 10^5$; GP: $N \ge 2{,}000$ |
| **Resampling replicates $B$** | $\{10^3, 5 \times 10^3, 10^4, 5 \times 10^4, 10^5\}$ | Wild Cluster / Multiplier Bootstrap ($W^\top C$ GEMM), permutation, ACS survey replicates | $B \ge 5 \times 10^3$ with $N \ge 5 \times 10^4$ |
| **Parallel MCMC chains / particles $C$** | $\{4, 32, 128, 512, 2048, 4096\}$ | Batched `ChEES-HMC`, `MEADS`, `MCLMC`, annealed `SMC` (vs. dynamic NUTS warp divergence) | $C \ge 128\text{–}256$ |
| **Batch series count $S$** | $\{10^2, 10^3, 10^4, 10^5, 10^6\}$ | `fit_ets_batch`, `fit_arima_batch`, `kalman_filter_batch`, `fit_garch_batch` | $S \ge 10^3$ |

**Five Mandatory GPU Metrics:**
1. `t_e2e_host_copy_ms` — full end-to-end host H2D upload + kernel + D2H copy (NumPy/Pandas caller reality).
2. `t_e2e_zerocopy_ms` — zero-copy device-resident path via `__dlpack__` or `__arrow_c_device_array__` (PyTorch/JAX/CuPy/cuDF/Polars-GPU reality).
3. `t_device_kernel_ms` — pure on-device compute time isolating PCIe transfer from kernel efficiency.
4. `peak_vram_mb` &amp; `peak_host_rss_mb` — device VRAM and host RSS peaks.
5. **Precision Policy Delta:** Side-by-side comparison of `StrictF64` (default, failing cleanly with `UnsupportedDevicePrecision` on non-FP64 devices), `MixedF32AccumF64`, and `F32Explicit` reporting `max_abs_delta_coef`, `max_abs_delta_se`, and Hamiltonian energy drift $\max|\Delta H|$ relative to CPU `StrictF64`.

**GPU Rivals:** `FixedEffectModels.jl` (`:CUDA`/`:Metal`), `NumPyro` &amp; `BlackJAX` (JAX GPU `vmap`), `XGBoost` (`device="cuda"`), `LightGBM` (`cuda`), `RAPIDS cuML` (batched ARIMA/HoltWinters, FIL, PCA), and `CuPy` across consumer (RTX / Apple Metal) and datacenter FP64 (A100/H100) tiers.

---

## 4. Phased Rollout, CI Stratification &amp; Unified Result Schema

### 4.1 Rollout Phases

| Phase | Core Deliverables | Status &amp; Consolidation |
| :--- | :--- | :--- |
| **Phase 0 (Tooling &amp; CI Foundation)** | `tools/coverage_report.py`, `tools/run_benchmarks.py`, `py-statoxide/benches/harness.py`, `justfile` (`coverage-audit`, `cov-rust`, `cov-py`, `bench-quick`, `bench-macro`), CI registry check in `.github/workflows/ci.yml`, and weekly/manual `.github/workflows/bench-and-coverage.yml` | **Active in `so-dev`** |
| **Phase 1 (Layer-1 Pure-Rust Suites)** | Initial **9** pure-Rust zero-dep `crates/*/benches/*.rs` suites (**48 cases** across `so-special`, `so-linalg`, `so-autodiff`, `so-infer`, `so-reg`, `so-panel`, `so-tsa`, `so-survival`, `so-bayes`), followed by the remaining 7 compute crates + counting-allocator 0-alloc guards | **9 suites (48 cases) active in `so-dev`**; remaining 7 crates in Wave A |
| **Phase 2 (Layer-2 Cross-Ecosystem CPU)** | Modular domain benchmarks built on `py-statoxide/benches/harness.py` comparing against R `fixest`/`lme4`/`survival`/`grf`/`lavaan`, Julia `FixedEffectModels.jl`/`MixedModels.jl`, `nutpie`/CmdStan, `statsforecast`/`augurs`, and `XGBoost`/`LightGBM` | Planned (Wave A–B); retires legacy `bench_wave1`–`5.py` once migrated |
| **Phase 3 (Layer-3 Pareto &amp; Calibration)** | `so-bayes::diagnostics::sbc`, `nutpie`-style BH-FDR ($q = 0.001$) moment checks, 15–20 model `posteriordb` suite, 10 extended adversarial sentinels, and automated Pareto summaries under `docs/verification/` | Planned (Wave A4) |
| **Phase 4 (Layer-4 GPU Crossover)** | Activated alongside `so-autodiff::BatchedComputeBackend`, `so-gpu-core`, `so-gpu-cubecl`, and `so-gpu-cuda` | Planned (Wave D, strictly feature-gated) |

### 4.2 Routine CI vs. Extended Release Suite

| Dimension | Routine CI (Every PR) | Extended / Weekly Release Suite (`.github/workflows/bench-and-coverage.yml` &amp; Bare-Metal) |
| :--- | :--- | :--- |
| **Time budget** | **&lt; 3 minutes** (`CARGO_BUILD_JOBS=4`, `RAYON_NUM_THREADS=4`) | 30–120 minutes on pinned CPU / GPU hosts |
| **Checks executed** | 1. `just coverage-audit` (`tools/coverage_report.py --verify`);<br>2. `just bench-quick` (`tools/run_benchmarks.py --layer all --quick --threads 4`);<br>3. `bench_dense_products.py` accuracy+latency guard;<br>4. Deterministic compact SBC / BH-FDR &amp; V1–V18 boundary regression tests | 1. Full Layer-1 thread scaling (`1`/`4`/`max` threads) + `just cov-rust` (`rust.lcov`) &amp; `just cov-py`;<br>2. Full Layer-2 cross-ecosystem suite (Python + R + Julia + Stan/`nutpie` + M4 + AKM 8M + `ml1m` + Higgs);<br>3. Full Layer-3 `posteriordb` &amp; Pareto frontier artifacts;<br>4. Layer-4 GPU vs. CPU crossover matrices |
| **Data &amp; network** | **Zero external downloads** (self-contained deterministic synthetic DGPs) | Cached outside repo (`SO_BENCH_DATA_DIR`) with SHA-256 verification |
| **Regression gate** | Fails on missing registry crate, broken bench file, accuracy-guard violation, or latency regression exceeding `--max-regression-pct` (default `25.0%`) | Publishes reproducible JSON + Markdown reports with CPU/GPU model, OS, compiler/BLAS/rival versions, git SHA, and exact replay commands |

### 4.3 Unified Result JSON Schema (`target/benches/latest.json`)

`tools/run_benchmarks.py` and `py-statoxide/benches/harness.py` emit a unified JSON envelope so Layer-1 Rust (`BENCH_JSON`), Layer-2 Python/cross-ecosystem (`BenchRecord`), and future Layer-3/4 records share one comparison and archival format:

```json
{
  "schema_version": 1,
  "timestamp_utc": "2026-06-01T12:00:00+00:00",
  "git_sha": "abcdef0123456789",
  "git_dirty": false,
  "platform": "Linux-x86_64",
  "machine": "x86_64",
  "python_version": "3.14.0",
  "cpu_count": 16,
  "threads": 4,
  "layer": "all",
  "quick": true,
  "filter": null,
  "available_rivals": {
    "python": {
      "scipy": { "available": true, "version": "1.18.1" },
      "statsmodels": { "available": true, "version": "0.15.0" }
    },
    "cli": {
      "Rscript": { "available": true, "version": "Rscript (R) version 4.5.2" },
      "julia": { "available": false, "version": null },
      "nvidia-smi": { "available": false, "version": null }
    }
  },
  "summary": {
    "total": 60,
    "ok": 60,
    "skipped": 0,
    "failed": 0,
    "duration_s": 10.048
  },
  "results": [
    {
      "layer": "rust",
      "domain": "so-linalg",
      "workload": "linalg_kernels/col_piv_qr_ls",
      "library": "statoxide",
      "n_threads": 4,
      "median_us": 412.5,
      "iqr_us": 14.2,
      "min_us": 398.1,
      "peak_rss_kib": null,
      "max_abs_err": 1.8e-14,
      "rel_err": null,
      "status": "ok",
      "notes": "iters=7"
    }
  ]
}
```

---

## 5. Quantitative Competitive Target Scorecard (KPIs)

All speed targets below are evaluated under **identical thread budgets, identical stopping tolerances, and non-negotiable numerical accuracy floors**:

| Flagship Domain | Primary Rivals | CPU Speed / Throughput Target | Memory / Allocation Target | Hard Accuracy / Statistical Floor |
| :--- | :--- | :--- | :--- | :--- |
| **Kernel (`so-special`/`linalg`/`autodiff`/`optim`/`infer`)** | `scipy`, Stan Math / PyTorch AD, `scipy.stats.bootstrap` | Special fns $\ge 1.5\times\text{–}3\times$ vs. `scipy.special`; fused AD graphs $\ge 2\times$ vs. dynamic tapes; IPM QuantReg $\ge 20\times$ vs. `statsmodels` | **0 heap allocs** in hot loops; `ResamplingPlan` peak RAM **$\ge 100\times$** lower than `scipy.stats.bootstrap` | Special fns $\le 10^{-13}$ rel err; NIST StRD LRE $\ge 11$ digits; cross-thread determinism |
| **Econometrics &amp; HDFE (`so-panel`/`so-reg`)** | `pyfixest` (Rust core), R `fixest`, `FixedEffectModels.jl`, `linearmodels` | $\ge 1.5\times\text{–}3\times$ vs. `pyfixest`; parity or lead vs. R `fixest` &amp; `FixedEffectModels.jl` (10M random $\le 0.5\text{s}$, 8M AKM 4-core $\le 15\text{s}$); $\ge 10\times\text{–}50\times$ vs. `linearmodels` | Peak RSS $\le 1.0\times$ `FixedEffectModels.jl` | $\hat\beta, \text{SE}$ within $\le 10^{-10}$ of R `fixest`/`reghdfe`; explicit `HC2`/`HC3`-with-FE refusal |
| **Mixed Models &amp; GAM (`so-reg`)** | `MixedModels.jl`, R `lme4`, `glmmTMB`, `mgcv`, `statsmodels` | $\ge 20\times$ vs. `statsmodels.MixedLM`; within $1.2\times$ of `MixedModels.jl` after analytic trace gradients ($\ge 3\times\text{–}10\times$ vs. `lme4`); parity with `mgcv::bam` | `ml1m` (1M crossed) peak RSS $\le 500\text{ MiB}$ | Log-lik &amp; fixed effects within $\le 10^{-8}$ of `lme4`/`MixedModels.jl`; clean singular boundary handling |
| **Time Series &amp; Forecasting (`so-tsa`)** | `statsforecast`, `augurs`, `statsmodels`, `arch` | $\ge 1.5\times\text{–}3\times$ total (cold+warm) vs. `statsforecast` (zero Numba JIT); parity/lead vs. `augurs`; $\ge 3\times\text{–}10\times$ vs. `statsmodels`; $\ge 5\times$ vs. `arch` SPA/MCS | M4 48k batch RAM $\le 0.5\times$ Python stacks; strict $O(T)$ SPA/MCS | **0** `ETSModel`-style divergences; M4 MASE at or below R `forecast`; GARCH log-lik $\le 10^{-7}$ vs. `arch` |
| **Survival (`so-survival`)** | R `survival`, `lifelines`, `scikit-survival` | $\ge 20\times$ (Cox PH) and $\ge 50\times$ (C-index) vs. `lifelines`; parity/lead vs. R `survival` &amp; `scikit-survival` ($\ge 1.2\times\text{–}3\times$) | Zero redundant $O(N)$ risk-set copies | $\le 10^{-10}$ vs. R `survival` (Efron/Breslow/Fine–Gray/C-index) |
| **Causal &amp; Learners (`so-causal`/`so-learners`)** | `DoubleML`, `EconML`, R `grf`, `LightGBM`, `XGBoost` | $\ge 5\times\text{–}15\times$ vs. `EconML`/`DoubleML`; $1.0\times\text{–}1.5\times$ vs. R `grf`; `ArborSum` `f64` HistGBDT at $0.7\times\text{–}1.2\times$ `LightGBM` CPU with bit reproducibility | Zero cross-fold DataFrame copies ($\ge 40\%$ lower peak RSS) | Empirical 95% CI coverage in $[93\%, 97\%]$; zero fold leakage; `f64` precision |
| **Bayesian &amp; PPL (`so-bayes`)** | `nutpie`/`nuts-rs`, `CmdStan`, `PyMC 5`, `NumPyro`, `BlackJAX` | Post-Wave A4: Bulk/Tail ESS/s $\ge 3\times\text{–}10\times$ vs. `PyMC 5`, $\ge 1.5\times\text{–}3\times$ vs. `CmdStan`, $0.8\times\text{–}1.2\times$ vs. `nutpie`; zero C++/PyTensor compile latency | Streaming columnar traces ($\ge 50\%$ RAM reduction on long high-$d$ chains) | `posteriordb` 1-Wasserstein parity; SBC passes; BH-FDR ($q = 0.001$) zero false positives; split $\hat R < 1.01$ |
| **Stats / Multivar / Spatial / Survey / Conformal** | `scipy`, R `lavaan`, `spreg`/`mgwr`, R `survey`/`svy`, `MAPIE` | $\ge 5\times\text{–}50\times$ vs. `scipy` KDE/nonparam; parity/lead vs. `lavaan`; $\ge 10\times\text{–}50\times$ vs. `PySAL` `mgwr`; parity with `svy` ($\ge 5\times$ vs. R `survey`) | Zero-copy Arrow ingestion | $\le 10^{-9}$ vs. R `lavaan`/`survey`/`spdep`; conformal coverage strictly $\ge 1 - \alpha$ |
| **Optional GPU (Wave D, Layer 4)** | `FixedEffectModels.jl` GPU, `BlackJAX`/`NumPyro` GPU, `XGBoost` CUDA, `cuML` | Past crossover only: `ChEES-HMC`/`MCLMC` ($C \ge 256$) **$10\times\text{–}100\times$**; batch TSA ($S \ge 10^4$) **$20\times\text{–}200\times$**; Wild Bootstrap GEMM ($B \ge 10^4$) **$20\times\text{–}500\times$**; large HDFE/GP/GBDT **$5\times\text{–}50\times$** | Device-resident iteration; VRAM $\le 1.2\times$ `cuML`/`JAX` | `StrictF64` within $\le 10^{-11}$ of CPU; zero silent `f32` downcasting |

---

## 6. Tier A / Tier B / Tier C Coverage Governance &amp; Non-Homologous Oracle Policy

Benchmarking every builder or getter bloats CI and obscures real regressions, while skipping layout or single-thread checks lets fast-path optimizations silently regress C-order inputs or `1T` latency. StatOxide partitions its public surface into three verification tiers (aligned with [AGENTS.md](../../../AGENTS.md) &sect;5):

| Tier | Covered API Surface | Required Verification &amp; Benchmark Gate |
| :--- | :--- | :--- |
| **Tier A** | Core mathematical estimators, safe algorithmic fast-paths (e.g., Gram coordinate descent, Cholesky-IRLS, minimax rational approximations, analytic score recursions, single-QR projections, batched triangular solves), SIMD/vectorized slice paths, and multi-layout matrix entry points | **Independent Mature-Rival Oracle + `1T`/`4T` &amp; Layout Bench Gate.** Multi-layout matrix paths must verify and benchmark **both** `RowMajor` (C-order) and `ColMajor` (F-order) inputs, and parallel paths must benchmark **both** `1T` and `4T` (`RAYON_NUM_THREADS=1` and `4`) to catch single-thread regressions and thread-scaling cliffs. Every Tier-A estimator or fast-path slice ships its independent oracle and benchmark in the same change. |
| **Tier B** | Cross-feature combinations (`weights × offset × missing × cluster × non_negative × penalty_factors`), convergence/early-stopping boundaries, scale/shift/permutation equivariance, and `1T == 4T` determinism | **Property, Combinatorial &amp; Adversarial Oracle.** Verified through deterministic property and boundary tests; no separate micro-benchmark required. |
| **Tier C** | Builders, configuration structs, getters, display/formatting helpers, and re-exports | **Standard Unit Tests only.** Do **not** add low-signal micro-benchmarks for Tier-C APIs. |

### 6.1 Internal Regression Benches vs. Mandatory Mature-Rival Pairing

StatOxide strictly separates internal regression harnesses from external rival validation:

- **Internal Regression Benches (Layer-1 Rust `crates/*/benches/*.rs` + `py-statoxide/benches/bench_dense_products.py`):** Catch self-regressions, `RowMajor` vs. `ColMajor` layout cliffs, heap-allocation regressions, and `1T`/`4T` thread-scaling drops. Because they compare StatOxide only against itself, they cannot establish external speed competitiveness or independent statistical accuracy.
- **Mandatory Mature-Rival Paired Benchmarks &amp; Oracles (Layer-2 `py-statoxide/benches/bench_wave*.py` / `bench_rival*.py` + `py-statoxide/tests/oracles/`):** A Tier-A estimator or fast-path is **not** considered performance-validated or accuracy-validated until it is paired head-to-head against a mature external rival (`SciPy`, `statsmodels`, `linearmodels`, `pyfixest`/`fixest`, `arch`, `statsforecast`, `lifelines`, `scikit-learn`, `LightGBM`/`XGBoost`, `DoubleML`, `EconML`, `PyMC`/`ArviZ`/`Stan`/`nutpie`, or R `stats`/`MASS`/`survival`/`sandwich`/`lavaan`/`grf`), reporting **both** speedup **and** `Max Abs Err` on identical inputs, convergence tolerances, and pinned thread budgets.
- **Portable-First Performance (Zero Host-Specific Hacking):** All benchmarks and release optimizations must target default portable release builds without `-C target-cpu=native`, hardcoded ISA flags (`+avx2`/`+avx512f`/`+fma`), host-specific cache/core/NUMA tuning, asymmetric CPU affinity pinning, benchmark-shape special-casing, or relaxed tolerances. Any future architecture-specific acceleration must use safe runtime feature dispatch paired with a verified portable fallback.

### 6.2 Non-Homologous Oracle Policy &amp; Standard Adversarial Vectors

Differential oracle tests **must never use a homologous or shared-pruning reference**. A test reference implementation must not share any non-trivial pruning condition, threshold guard, reparameterization, cancellation check, active-set heuristic, or fast-path helper with the optimized code under test. Fast paths are always validated against an independent, unpruned direct/textbook implementation or a mature external oracle (R, SciPy, statsmodels, `mpmath`, NIST StRD).

Tier-A and Tier-B verification suites draw from a shared adversarial numerical vector checklist:
- Extreme magnitudes (`1e-140`, `1e-8`, `1e8`, `1e140`) and IEEE-754 subnormals (`< 1e-290`);
- Large constant shifts (`+1e7`) and $2^{40}$ accumulation/cancellation drift;
- Constant, all-zero, perfectly collinear, rank-deficient, and underdetermined ($p > n$) inputs;
- Complete and quasi-complete separation, single-cluster/single-group/singleton-FE boundaries, and zero weights;
- `NaN` and `±Inf` inputs verifying canonical typed `SoError` reporting without silent dropping or panics.

### 6.3 Symbol-Level Self-Audit &amp; Rust/Python/R Surface Parity Gate (`just coverage-audit`)

`just coverage-audit` (`python3 tools/coverage_report.py --verify --json target/coverage/ecosystem-coverage.json --markdown target/coverage/ecosystem-coverage.md`) enforces 20-crate registry integrity, valid status tags, declared benchmark file existence, and a permanent **Rust/Python/R cross-surface parity shrinking ratchet** (`tools/rust_surface_parity.py`), while emitting an AST-based **Tier-A Self-Audit Summary** (`symbol_audit` and `rust_surface_parity` in JSON plus dedicated tables in Markdown):

- **Submodule `.pyi` Oracle Coverage:** Parses all non-private `.pyi` stubs (`py-statoxide/statoxide/*.pyi`, excluding `__init__.pyi` and `_core.pyi`), cross-references exported public symbols against `py-statoxide/tests/oracles/*.py`, and prints the exact sorted list of uncovered Oracle symbols grouped by module (distinguishing callable entrypoints from return-type handle classes) so gaps remain visible.
- **Separated Rival-Paired vs. Self-Only Benchmark Coverage:** Audits `py-statoxide/benches/*.py` via AST rival-import detection, reporting **Rival-Paired Benchmark Coverage** (`bench_wave*.py` / `bench_rival*.py` running head-to-head against external ecosystems) separately from **Self-Only Regression Coverage** (`bench_dense_products.py`) and flagging symbols that have self-regression tests without rival pairing.
- **Rust Layer-1 Targets, Cases &amp; Layout/Concurrency Hints:** Parses Layer-1 Rust benchmark targets and individual case names from `crates/*/benches/*.rs`, lists every non-surface crate that still lacks a Rust benchmark suite, and scans for explicit `RowMajor` (C-order) + `ColMajor` (F-order) coverage, `RAYON_NUM_THREADS` configurability, and in-process multi-thread sweeps so dual-layout and `1T`/`4T` bench gaps are surfaced automatically on every audit run.
- **Permanent Shrinking Ratchet (`--verify` hard gates via `tools/rust_surface_parity.py`):**
  1. **Umbrella completeness:** Hard-fails if any non-surface crate in [tools/policy.toml](../../../tools/policy.toml) is missing from `crates/statoxide/src/lib.rs`.
  2. **`so-py` &harr; `.pyi` stub sync:** Hard-fails on any symbol or submodule drift between `crates/so-py/src/*.rs` and `py-statoxide/statoxide/*.pyi`.
  3. **Python Tier-A surface parity ratchet:** Hard-fails on any newly added Rust Tier-A API (top-level item or tracked struct method) missing from `so-py` that is not explicitly documented in `TRACKED_PYTHON_TIER_A_GAPS`, **and** hard-fails on stale entries once bound so the tracked baseline strictly shrinks over time.
  4. **Zero-direct-test Rust-only Tier-A ratchet:** Hard-fails on any newly introduced zero-direct-test Rust-only Tier-A API outside `TRACKED_ZERO_TEST_RUST_APIS`, **and** hard-fails on stale entries once tested so the baseline strictly shrinks to `0`.
- **Informational Cross-Surface &amp; Dual-Layout Telemetry (non-blocking):** Records `statoxide::prelude` omissions, per-crate Layer-1 Rust Tier-A benchmark gaps, dual-layout Rust bench &amp; non-empty `RowMajor` Rust test coverage across matrix-taking crates, and optional read-only companion `r-statoxide` parity. When `../r-statoxide/DESCRIPTION` is present (or supplied via `--r-repo <path>`), strictly relative paths are scanned and embedded; in single-repo CI checkouts (or with `--no-r-repo`), `r_surface` records `{"available": false}` cleanly without failing `--verify`.

---

## Related Documentation

- [Master Roadmap &amp; GPU Architecture Blueprint (v0.7 &rarr; v1.0+)](README.md)
- [Ecosystem Coverage &amp; Gap Matrix](coverage-matrix.md)
- [Verification &amp; Oracle Parity Framework](../architecture/verification-and-oracles.md)
- [Public Verification Corpus (V1–V18)](../../verification/README.md) &bull; [Reproducibility Manifest](../../verification/reproducibility-manifest.md)
- [Task Runner (`justfile`)](../../../justfile)
- [Developer Documentation](../README.md)
