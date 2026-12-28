# StatOxide `0.8.0` Benchmark Report

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/bench/v080-headline-dark.svg">
    <img src="../assets/bench/v080-headline-light.svg" width="900" alt="StatOxide 0.8.0 Cross-Ecosystem Speedup (4T Portable Release)">
  </picture>
</p>

Every timing, speedup ratio, and numerical accuracy delta in this report comes from a single fresh, quiet-host benchmark run of **StatOxide `0.8.0`** (git commit `c81aac8`, `LinearSpan 0.1.6` + `ArborSum 0.3.0`) built with strictly portable `--release` settings (`lto = "thin"`, `strip = "symbols"`, **zero** `-C target-cpu=native` or host-specific flags) under symmetric thread budgets (`1T` and `4T` pinned identically across StatOxide and every external rival).

For methodology, 4-layer architecture, and CI bench-ratchet rules, see the [4-Layer Benchmark &amp; Accuracy-Oracle Specification](developer/roadmap/benchmarks.md) and the [Public Verification Corpus (V1–V18)](verification/README.md).

---

## 1. Hardware, Toolchain &amp; Rival Environment Provenance

| Property | Measured Value |
| :--- | :--- |
| **StatOxide Version / Commit** | `0.8.0` (`c81aac8`, `LinearSpan 0.1.6` + `ArborSum 0.3.0`) |
| **Build Profile** | Portable `--release` (`lto = "thin"`, `strip = "symbols"`, `CARGO_BUILD_JOBS=4`, **zero** `-C target-cpu=native` or host ISA flags) |
| **CPU &amp; Topology** | `Intel(R) Core(TM) Ultra 9 285H`, 16-core hybrid P/E/LP-E (`x86_64`, 1 thread/core, 1 socket) |
| **Runtime SIMD / ISA** | Runtime `AVX2 + FMA` dispatch (`avx2`, `fma`, `avx_vnni`, `bmi2`, `adx`) |
| **Memory** | `30 GiB` total (`18 GiB` available prior to run) |
| **OS / Kernel** | `Linux 7.0.0-56-generic x86_64` |
| **Host Load Pre-Check** | Quiet host: `load average: 0.38, 0.27, 0.54` (no competing builds or heavy background jobs) |
| **Rust Toolchain** | `rustc 1.100.0 (0ef1bc386 2026-11-09)` |
| **Python Oracle Env** | Python `3.12.12` (`benches/.venv`, locked via `benches/uv.lock`) |
| **Symmetric Thread Pinning** | `RAYON_NUM_THREADS=T OMP_NUM_THREADS=T OPENBLAS_NUM_THREADS=T MKL_NUM_THREADS=T NUMEXPR_NUM_THREADS=T` (`T ∈ {1, 4}`) |

### Pinned External Rival Versions (`benches/.venv`)

| Package | Version | Package | Version | Package | Version |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `numpy` | `2.4.6` | `pyfixest` | `0.70.1` | `arch` | `9.0.0` |
| `scipy` | `1.15.3` | `lifelines` | `0.30.3` | `pymc` | `6.3.2` |
| `statsmodels` | `0.15.0` | `econml` | `0.17.1` | `nutpie` | `0.16.11` |
| `scikit-learn` | `1.9.1` | `doubleml` | `0.11.5` | `arviz` | `1.3.0` |
| `linearmodels` | `7.1` | `lightgbm` | `4.7.0` | `polars` / `pandas` | `2.2.0` / `2.3.3` |
| | | `xgboost` | `3.4.1` | | |

---

## 2. Headline Cross-Ecosystem Scorecard (`4T` &amp; `1T`)

Eight cross-domain external-rival benchmarks — one per major ecosystem rival — matching the headline SVG chart above (`4T` and `1T` symmetric budgets):

| Domain | Benchmark Workload | External Rival | StatOxide `4T` (ms) | Rival `4T` (ms) | Speedup `4T` | Speedup `1T` | Max Abs Err |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `so-stats` | 1D FFT-Binned KDE ($N=100\text{k}, M=512$) | `scipy.stats.gaussian_kde` | `2.610` | `205.880` | **78.9×** | **79.1×** | `1.34e-05` |
| `so-bayes` | Eight Schools NC NUTS (4×2k, total wall) | `pymc.sample` (`nuts_sampler="pymc"`) | `15.938` | `895.670` | **56.2×** | **27.9×** | `2.08e-01` (MCSE) |
| `so-survival` | Exact Tied Harrell C-Index ($N=50\text{k}$, Fenwick) | `lifelines.concordance_index` | `4.211` | `195.060` | **46.3×** | **47.6×** | `0.00e+00` |
| `so-reg` | Profiled REML LMM ($N=10\text{k}$, 200 grps) | `statsmodels.MixedLM` | `13.644` | `196.346` | **14.4×** | **15.1×** | `7.08e-10` |
| `so-panel` | Multi-Est 2-Way HDFE OLS (18 models, $120\times 12$) | `pyfixest.feols` (multi) | `5.036` | `69.606` | **13.8×** | **18.3×** | `3.33e-16` |
| `so-causal` | `CausalForestDML` + GBDT ($N=2\text{k}, p=10, 100\text{t}$) | `econml.CausalForestDML` (LGBM) | `99.224` | `852.100` | **8.6×** | **3.0×** | `2.22e-02` ($\|\Delta\text{RMSE}\|$) |
| `so-multivar` | Exact Ledoit–Wolf Shrinkage ($N=10\text{k}, p=30$) | `sklearn.LedoitWolf` | `0.289` | `1.845` | **6.4×** | **1.5×** | `6.66e-16` |
| `so-bayes` | LogReg NUTS $D=20$ ($N=1\text{k}$, 4×1k, sampling) | `nutpie.sample` (Rust NUTS) | `140.836` | `297.065` | **2.1×** (13.8× E2E) | **1.6×** (4.6× E2E) | `3.00e-03` |

> [!NOTE]
> On Eight Schools NUTS (`4×(1000+1000)`), sampling-only speedup vs. `pymc.sample` is **28.0×** at `4T` (`15.85 ms` vs. `443.64 ms`) and **24.4×** at `1T` (`48.02 ms` vs. `1,171.28 ms`). On `LogReg NUTS D=20` vs. Rust `nutpie`, StatOxide delivers `36,325` vs. `16,088` median BulkESS/s at `4T` (and compiles in `1.3 ms` vs. `1,658 ms`). See [Section 4](#4-honest-caveats-where-rivals-tie-or-lead) for `D=100` sampling-only parity where `nutpie` leads.

---

## 3. Domain-by-Domain Measured Results (`4T` &amp; `1T`)

### 3.1 Wave A2 — Exact-AD Post-Estimation (`statoxide.post`, `bench_wave_a2.py`)

| Workload | External Rival | SO `4T` (ms) | Rival `4T` (ms) | Speedup `4T` | SO `1T` (ms) | Rival `1T` (ms) | Speedup `1T` | Max Abs Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `post.predictions` (Logit, $N=10\text{k}$) | `statsmodels.get_prediction` | `1.250` | `2.883` | **2.31×** | `1.226` | `2.864` | **2.34×** | `3.89e-16` |
| `post.avg_predictions` (Logit, $N=15\text{k}$) | `statsmodels.get_prediction` + delta mean | `0.559` | `3.360` | **6.01×** | `0.545` | `3.364` | **6.18×** | `2.87e-16` |
| `post.comparisons` (Logit $0\to 1$, $N=4\text{k}$) | `statsmodels.get_prediction` counterfactual | `1.444` | `5.015` | **3.47×** | `1.429` | `5.020` | **3.51×** | `3.33e-16` |
| `post.avg_comparisons` (Logit $0\to 1$, $N=15\text{k}$) | `statsmodels.get_prediction` g-comp + delta SE | `1.883` | `6.954` | **3.69×** | `1.820` | `7.002` | **3.85×** | `5.60e-16` |
| `post.slopes` (Logit $dy/dx$, $N=8\text{k}$, full SE) | `statsmodels.Logit.get_margeff(at='all')` (no SE) | `1.584` | `0.295` | `0.19×` | `1.589` | `0.289` | `0.18×` | `1.11e-16` |
| `post.avg_slopes` (Logit $dy/dx$, $N=15\text{k}$) | `statsmodels.Logit.get_margeff(at='overall')` | `1.001` | `2.794` | **2.79×** | `0.950` | `2.583` | **2.72×** | `6.25e-16` |
| `post.hypotheses` (2-constraint Wald + TOST) | `statsmodels.t_test/wald_test` + `scipy.stats` | `0.005` | `0.670` | **145.31×** | `0.004` | `0.635` | **143.84×** | `2.83e-13` |
| `post.datagrid` (`mean_or_mode`, $N=20\text{k}$) | `pandas` mean/mode + `MultiIndex.from_product` | `0.401` | `0.804` | **2.00×** | `0.381` | `0.754` | **1.98×** | `1.52e-18` |

### 3.2 Wave A3 — `fixest`-Parity HDFE GLM/PPML/NegBin, Multi-Estimation &amp; `ritest` (`bench_wave_a3.py`)

| Workload | External Rival | SO `4T` (ms) | Rival `4T` (ms) | Speedup `4T` | SO `1T` (ms) | Rival `1T` (ms) | Speedup `1T` | Max Abs Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `formula.parse_multi` (18 specs × 100) | `pyfixest.DefaultFormulaParser` | `2.269` | `14.661` | **6.46×** | `2.240` | `14.572` | **6.51×** | `0.00e+00` |
| `panel.fit_fe_poisson` ($200\times 15$) | `pyfixest.fepois` | `12.041` | `8.891` | `0.74×` | `11.729` | `10.361` | `0.88×` | `2.22e-16` |
| `panel.fit_fe_poisson_formula` ($200\times 15$) | `pyfixest.fepois` | `14.361` | `8.891` | `0.62×` | `12.522` | `10.361` | `0.83×` | `2.22e-16` |
| `panel.fit_fe_glm` (Logit $40\times 15$) | `statsmodels.GLM(Binomial)` | `2.135` | `10.843` | **5.08×** | `2.038` | `6.118` | **3.00×** | `2.05e-15` |
| `panel.fit_fe_glm_formula` (Logit $40\times 15$) | `statsmodels.GLM(Binomial)` | `2.492` | `10.843` | **4.35×** | `2.366` | `6.118` | **2.59×** | `2.05e-15` |
| `panel.fit_fe_negbin` ($30\times 12$) | `statsmodels.NegativeBinomial` | `5.078` | `11.372` | **2.24×** | `4.866` | `10.265` | **2.11×** | `1.15e-05` |
| `panel.fit_fe_negbin_formula` ($30\times 12$) | `statsmodels.NegativeBinomial` | `5.493` | `11.372` | **2.07×** | `5.202` | `10.265` | **1.97×** | `1.15e-05` |
| `panel.fit_feols_multi` (18 models, $120\times 12$) | `pyfixest.feols` (multi) | `5.036` | `69.606` | **13.82×** | `3.772` | `69.139` | **18.33×** | `3.33e-16` |
| `panel.fit_fepois_multi` (2 models, $120\times 12$) | `pyfixest.fepois` (multi) | `12.443` | `15.432` | **1.24×** | `10.721` | `14.567` | **1.36×** | `2.78e-16` |
| `panel.fit_feglm_multi` (Logit 2 models) | `statsmodels.GLM` (loop) | `2.193` | `4.956` | **2.26×** | `2.067` | `4.633` | **2.24×** | `2.39e-15` |
| `panel.fit_fenegbin_multi` (NB2 2 models) | `statsmodels.NegativeBinomial` (loop) | `7.609` | `16.958` | **2.23×** | `7.263` | `16.345` | **2.25×** | `1.34e-05` |
| `panel.ritest_feols` ($B=499, 80\times 12$) | `pyfixest.Feols.ritest` | `4.225` | `33.324` | **7.89×** | `13.597` | `27.372` | **2.01×** | `1.33e-15` |
| `panel.ritest_ols` ($B=499, N=960$) | `scipy.stats.permutation_test` | `1.617` | `26.680` | **16.50×** | `5.149` | `26.573` | **5.16×** | `0.00e+00` |

### 3.3 Wave A4 &amp; Wave 5 — Bayesian NUTS, TMB Sparse Laplace &amp; Diagnostics (`bench_wave_a4.py`, `bench_wave5.py`, `bench_rivals_hardcore_scale.py`)

| Workload | External Rival | SO `4T` (ms) | Rival `4T` (ms) | Speedup `4T` | SO `1T` (ms) | Rival `1T` (ms) | Speedup `1T` | Max Abs Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `linalg.sparse_spd_trace_ainv_b` ($n=600$) | `scipy.sparse.linalg.splu` | `0.084` | `3.251` | **38.88×** | `0.086` | `3.028` | **35.34×** | `5.68e-14` |
| `bayes.fit/eval_marginal_laplace` (AR1 $d_u=250$) | `scipy.optimize.BFGS` + `splu` | `9.724` | `37.527` | **3.86×** | `9.704` | `36.946` | **3.81×** | `6.82e-13` |
| `bayes.BayesFormulaModel` (Poisson, $N=400$) | `statsmodels.GLM` (Poisson) | `1.142` | `1.815` | **1.59×** | `1.125` | `1.818` | **1.62×** | `1.35e-04` |
| `bayes.ess_adjusted_bh_test` ($d=8, S=2000$) | `arviz.rhat/ess` + `scipy` BH-FDR | `1.261` | `7.374` | **5.85×** | `1.299` | `7.709` | **5.94×** | `0.00e+00` |
| `bayes.sbc_from_ranks/draws` ($S=400, L=63$) | `scipy.stats.kstest` + `chisquare` | `226.660` | `0.262` | `0.001×` | `226.866` | `0.269` | `0.001×` | `0.00e+00` |
| `bayes.loo_pit*` (4 variants, $N=120, S=1000$) | `arviz.loo_pit` (1 variant) | `81.896` | `17.154` | `0.21×` | `95.912` | `18.032` | `0.19×` | `1.82e-06` |
| NUTS LinReg ($N=500, p=5$, 4×2k) [wall] | `pymc.sample` (`pymc`) | `32.833` | `838.793` | **25.55×** | `101.160` | `1103.782` | **10.91×** | `2.06e-03` |
| NUTS LinReg ($N=500, p=5$, 4×2k) [sampling] | `pymc.sample` (`pymc`) | `32.713` | `321.937` | **9.84×** | `100.999` | `770.738` | **7.63×** | `2.06e-03` |
| NUTS LogReg ($N=500, p=5$, 4×2k) [wall] | `pymc.sample` (`pymc`) | `81.174` | `758.952` | **9.35×** | `308.392` | `1505.903` | **4.88×** | `1.40e-03` |
| NUTS LogReg ($N=500, p=5$, 4×2k) [sampling] | `pymc.sample` (`pymc`) | `81.099` | `475.585` | **5.86×** | `308.258` | `1325.182` | **4.30×** | `1.40e-03` |
| NUTS Eight Schools (NC, 4×2k) [wall] | `pymc.sample` (`pymc`) | `15.938` | `895.670` | **56.20×** | `48.121` | `1341.644` | **27.88×** | `2.08e-01` |
| NUTS Eight Schools (NC, 4×2k) [sampling] | `pymc.sample` (`pymc`) | `15.848` | `443.643` | **27.99×** | `48.023` | `1171.276` | **24.39×** | `2.08e-01` |
| `nuts_logreg_d20` ($N=1\text{k}, D=20$, 4×1k) [samp] | `nutpie.sample` (Rust NUTS) | `140.836` | `297.065` | **2.11×** | `556.775` | `893.166` | **1.60×** | `3.00e-03` |
| `nuts_logreg_d20` ($N=1\text{k}, D=20$, 4×1k) [E2E] | `nutpie` compile+sample | `142.1` | `1955.0` | **13.76×** | `558.2` | `2566.2` | **4.60×** | `3.00e-03` |
| `nuts_logreg_d20` ($N=1\text{k}, D=20$, 4×1k) [samp] | `pymc.sample` (`pymc`) | `140.836` | `588.332` | **4.18×** | `556.775` | `1609.250` | **2.89×** | `4.09e-03` |
| `nuts_logreg_d100` ($N=1\text{k}, D=100$, 4×1k) [samp] | `nutpie.sample` (Rust NUTS) | `569.725` | `416.984` | `0.73×` | `2080.619` | `1503.288` | `0.72×` | `4.55e-02` |
| `nuts_logreg_d100` ($N=1\text{k}, D=100$, 4×1k) [E2E] | `nutpie` compile+sample | `573.4` | `917.0` | **1.60×** | `2084.2` | `1998.3` | `0.96×` | `4.55e-02` |
| `bayes.psis_loo` ($4\times 2000\times 500$) | `arviz.loo` | `40.363` | `207.424` | **5.14×** | `141.628` | `202.785` | **1.43×** | `3.96e-05` |
| `bayes.ess_bulk` ($4\times 2000\times 500$ params) | `arviz.ess(method='bulk')` | `47.082` | `231.484` | **4.92×** | `47.347` | `227.714` | **4.81×** | `6.92e-03` (rel) |

### 3.4 Core Statistics &amp; Regression (`so-stats`, `so-reg`, `bench_wave2_stats_reg.py`)

| Workload | External Rival | SO `4T` (ms) | Rival `4T` (ms) | Speedup `4T` | SO `1T` (ms) | Rival `1T` (ms) | Speedup `1T` | Max Abs Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stats.kendall_tau` ($N=100\text{k}$) | `scipy.stats.kendalltau` | `8.083` | `10.539` | **1.30×** | `8.182` | `10.761` | **1.32×** | `0.00e+00` |
| `stats.mann_whitney_u` ($50\text{k}+50\text{k}$) | `scipy.stats.mannwhitneyu` | `2.039` | `4.107` | **2.01×** | `2.069` | `4.180` | **2.02×** | `4.14e-25` |
| `stats.kde1d_eval` FFT ($N=100\text{k}, M=512$) | `scipy.stats.gaussian_kde` | `2.610` | `205.880` | **78.87×** | `2.628` | `207.962` | **79.13×** | `1.34e-05` |
| `reg.fit_ols` + HC3 ($N=50\text{k}, p=20$) | `statsmodels.OLS` (HC3) | `11.462` | `33.173` | **2.89×** | `13.057` | `37.912` | **2.90×** | `1.89e-15` |
| `reg.fit_ols` + 2-way cluster ($N=50\text{k}, p=20$) | `statsmodels.OLS` (2-way CL) | `24.023` | `45.706` | **1.90×** | `26.077` | `54.848` | **2.10×** | `1.89e-15` |
| `reg.fit_glm` Binomial Logit ($N=50\text{k}, p=15$) | `statsmodels.GLM` (Binomial) | `12.543` | `49.773` | **3.97×** | `26.114` | `57.864` | **2.22×** | `3.89e-16` |
| `reg.fit_lmm` REML ($N=10\text{k}$, 200 grps, RI) | `statsmodels.MixedLM` (REML) | `13.644` | `196.346` | **14.39×** | `13.394` | `202.015` | **15.08×** | `7.08e-10` |
| `reg.lowess` ($N=5\text{k}$, exact $\delta=0$) | `statsmodels.lowess` | `57.851` | `158.186` | **2.73×** | `59.056` | `160.418` | **2.72×** | `3.18e-14` |

### 3.5 Panel Econometrics &amp; Time Series (`so-panel`, `so-tsa`, `bench_wave3_panel_tsa.py`)

| Workload | External Rival | SO `4T` (ms) | Rival `4T` (ms) | Speedup `4T` | SO `1T` (ms) | Rival `1T` (ms) | Speedup `1T` | Max Abs Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `panel.fit_fe_ols` 2-way FE + 2-way CL ($N=50\text{k}, p=10$) | `linearmodels.PanelOLS` | `29.516` | `120.037` | **4.07×** | `30.367` | `122.219` | **4.02×** | `4.22e-15` |
| `panel.fit_iv` 2SLS + cluster ($N=50\text{k}, p=10, \ell=4$) | `linearmodels.IV2SLS` | `8.432` | `91.404` | **10.84×** | `11.534` | `98.434` | **8.53×** | `2.44e-15` |
| `tsa.fit_garch` GARCH(1,1)-*t* ($T=5\text{k}$) | `arch.arch_model` | `1.312` | `14.352` | **10.94×** | `1.316` | `14.395` | **10.94×** | `6.46e-05` |
| `tsa.fit_arima` ARMA(2,1) Kalman MLE ($T=2\text{k}$) | `statsmodels.SARIMAX` | `6.575` | `31.699` | **4.82×** | `6.876` | `31.415` | **4.57×** | `1.48e-07` |
| `tsa.fit_var` VAR(4) + 12-step OIRF ($T=5\text{k}, K=5$) | `statsmodels.VAR` | `1.178` | `4.537` | **3.85×** | `1.166` | `4.245` | **3.64×** | `8.33e-16` |
| `tsa.stl_decompose` ($T=10\text{k}$, period=12) | `statsmodels.STL` | `5.794` | `31.813` | **5.49×** | `5.736` | `33.460` | **5.83×** | `4.26e-14` |

### 3.6 ML Learners &amp; Causal Inference (`so-learners`, `so-causal`, `bench_wave4.py`)

| Workload | External Rival | SO `4T` (ms) | Rival `4T` (ms) | Speedup `4T` | SO `1T` (ms) | Rival `1T` (ms) | Speedup `1T` | Accuracy Delta |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `learners.fit_hist_gbdt_reg` ($20\text{k}, p=20, 100\text{t}$) | `sklearn.HistGBDT` | `78.999` | `118.858` | **1.50×** | `148.254` | `196.400` | **1.32×** | `7.48e-05` ($\|\Delta\text{RMSE}\|$) |
| `learners.fit_hist_gbdt_reg` ($20\text{k}, p=20, 100\text{t}$) | `lightgbm.LGBMRegressor` | `78.999` | `143.905` | **1.82×** | `148.254` | `201.714` | **1.36×** | `1.50e-02` ($\|\Delta\text{RMSE}\|$) |
| `learners.fit_rf_reg` Breiman ($5\text{k}, p=15, 100\text{t}$) | `sklearn.RandomForest` | `103.485` | `192.705` | **1.86×** | `378.131` | `644.068` | **1.70×** | `6.57e-03` ($\|\Delta\text{RMSE}\|$) |
| `learners.fit_rf_reg` Honest ($5\text{k}, p=15, 100\text{t}$) | `sklearn.RandomForest` | `43.895` | `192.705` | **4.39×** | `150.074` | `644.068` | **4.29×** | `9.80e-02` (50% split) |
| `causal.fit_dml_plr` Ridge ($5\text{k}, p=20$, 5-fold) | `doubleml.PLR` (Ridge) | `0.746` | `9.313` | **12.48×** | `1.987` | `8.317` | **4.18×** | `1.87e-03` |
| `causal.fit_dml_plr` GBDT ($5\text{k}, p=20$, 5-fold) | `doubleml.PLR` (LGBM) | `170.949` | `954.748` | **5.58×** | `556.939` | `990.648` | **1.78×** | `8.99e-03` |
| `causal.fit_dml_irm` ($5\text{k}, p=15$, 5-fold) | `doubleml.IRM` (Ridge/Logit) | `2.877` | `21.100` | **7.33×** | `7.745` | `20.887` | **2.70×** | `5.57e-03` |
| `causal.fit_linear_dml` ($5\text{k}, p=15$, 5-fold) | `econml.LinearDML` | `1.869` | `12.778` | **6.84×** | `2.960` | `12.755` | **4.31×** | `2.16e-03` |
| `causal.fit_cf_dml` Ridge ($2\text{k}, p=10, 100\text{t}$) | `econml.CF-DML` (Ridge) | `28.191` | `129.403` | **4.59×** | `86.817` | `319.887` | **3.68×** | `7.45e-03` ($\|\Delta\text{CATE}\|$) |
| `causal.fit_cf_dml` GBDT ($2\text{k}, p=10, 100\text{t}$) | `econml.CF-DML` (LGBM) | `99.224` | `852.100` | **8.59×** | `264.665` | `782.823` | **2.96×** | `2.22e-02` ($\|\Delta\text{CATE}\|$) |

### 3.7 Survival &amp; Multivariate Analysis (`so-survival`, `so-multivar`, `bench_wave5.py`)

| Workload | External Rival | SO `4T` (ms) | Rival `4T` (ms) | Speedup `4T` | SO `1T` (ms) | Rival `1T` (ms) | Speedup `1T` | Max Abs Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `survival.fit_cox_ph` Efron ($N=20\text{k}, p=10$) | `lifelines.CoxPHFitter` | `14.755` | `464.906` | **31.51×** | `14.563` | `461.709` | **31.70×** | `6.78e-07` |
| `survival.kaplan_meier` ($N=100\text{k}$) | `lifelines.KaplanMeierFitter` | `2.035` | `5.310` | **2.61×** | `2.002` | `5.011` | **2.50×** | `8.55e-15` |
| `survival.concordance_index` ($N=50\text{k}$, Fenwick) | `lifelines.concordance_index` | `4.211` | `195.060` | **46.32×** | `4.068` | `193.716` | **47.62×** | `0.00e+00` |
| `multivar.ledoit_wolf_cov` ($N=10\text{k}, p=30$) | `sklearn.LedoitWolf` | `0.289` | `1.845` | **6.39×** | `1.202` | `1.764` | **1.47×** | `6.66e-16` |
| `multivar.fit_gmm` full $K=3$ ($N=10\text{k}, p=30$) | `sklearn.GaussianMixture` | `5.415` | `17.059` | **3.15×** | `12.941` | `20.274` | **1.57×** | `5.82e-11` |

---

## 4. Honest Caveats: Where Rivals Tie or Lead

Benchmarks are only useful when they report regressions and rival advantages as transparently as wins. Across the `0.8.0` external-rival runs above, rivals currently lead or tie in five cases:

1. **`bayes.sbc_from_ranks/draws` ($S=400, L=63$) vs. `scipy.stats.kstest + chisquare` (`226.7 ms` vs. `0.26 ms`, `0.001×`):**
   StatOxide's `sbc_from_ranks`/`sbc_from_draws` runs exact simulation-based calibration rank-uniformity envelope bands alongside KS and $\chi^2$ diagnostics, whereas the SciPy baseline evaluates only analytical KS and $\chi^2$ p-values.
2. **`post.slopes` (Logit $dy/dx$, $N=8\text{k}$) vs. `statsmodels.Logit.get_margeff(at='all')` (`1.58 ms` vs. `0.30 ms`, `0.19×`):**
   `statoxide.post.slopes` computes exact-AD delta-method standard errors and confidence intervals for **every** observation (`8,000` rows), whereas `statsmodels.get_margeff(at='all')` returns point slopes only without per-row SEs. On `post.avg_slopes` (where both compute full standard errors), StatOxide leads **2.79×** (`4T`) and **2.72×** (`1T`).
3. **`bayes.loo_pit*` (4 variants, $N=120, S=1000$) vs. `arviz.loo_pit` (`81.9 ms` vs. `17.2 ms`, `0.21×`):**
   The Wave A4 benchmark times all four `loo_pit` variants (raw, ECDF-envelope, K-S, randomized tie-breaking) with full PSIS re-weighting in one loop against a single `arviz.loo_pit` call.
4. **`panel.fit_fe_poisson` / `fit_fe_poisson_formula` ($200\times 15$) vs. `pyfixest.fepois` (`12.04 ms` / `14.36 ms` vs. `8.89 ms`, `0.74×` / `0.62×` at `4T`; `0.88×` / `0.83×` at `1T`, `err = 2.22e-16`):**
   StatOxide runs full 2-stage Correia–Guimarães–Zylkin (CGZ) separation detection (`O(N)` 2-core XOR peeling + separation check) and conservative concentrated IRLS safeguards on every single-model fit. On multi-model `fit_fepois_multi`, StatOxide leads **1.24×** (`4T`) / **1.36×** (`1T`), and on 18-model `fit_feols_multi` leads **13.8×** (`4T`) / **18.3×** (`1T`).
5. **`nuts_logreg_d100` ($N=1\text{k}, D=100$, 4×(500+500), sampling-only) vs. `nutpie.sample` (`569.7 ms` vs. `417.0 ms`, `0.73×` at `4T`; `0.72×` at `1T`; `BulkESS/s = 5,773` vs. `6,129`):**
   At $D=100$, `nutpie`'s specialized LLVM/Numba-compiled log-density kernel edges out StatOxide's interpreter-free `CompiledGraph` on pure sampling time. End-to-end including compilation, StatOxide still leads at `4T` (`573 ms` vs. `917 ms`, **1.60×**) because `so-autodiff` compiles in `3.7 ms` vs. `500 ms` for PyTensor/Numba; at $D=20$, StatOxide leads even on sampling-only (**2.11×** at `4T`, **1.60×** at `1T`).

---

## 5. Layer-1 Pure-Rust `so-bench` Summary (`161` Cases, `17/17` Suites, `11/11` Dual-Layout)

The pure-Rust Layer-1 benchmark runner (`crates/so-bench/`, `#![forbid(unsafe_code)]`, `publish = false`) covers all **17/17** kernel and domain crates (**161** registered cases) and verifies both `ColMajor` and `RowMajor` matrix entry points across all **11/11** multi-layout crates.

### 5.1 Suite-by-Suite Summary (`4T` Portable `--release`)

| Suite | Tier | Mode | Cases | Dual-Layout (`Col`+`Row`) | Fastest Case Median (`4T`) | Slowest Case Median (`4T`) |
| :--- | :---: | :---: | ---: | :---: | ---: | ---: |
| `so-core` | kernel | `quick` | 7 | — | `52.91 µs` (`table_view_column_scan`) | `13,388.94 µs` (`model_table_render_all_formats`) |
| `so-special` | kernel | `quick` | 7 | — | `3.43 µs` (`quad_adaptive_and_gh`) | `800.03 µs` (`betainc_and_inv`) |
| `so-linalg` | kernel | `quick` | 16 | Yes | `15.62 µs` (`shrink_off_diagonal_in_place`) | `578.55 µs` (`sym_eig_factor`) |
| `so-autodiff` | kernel | `quick` | 6 | — | `0.95 µs` (`graph_cholesky_logdet_quad`) | `36.87 µs` (`sparse_hessian_star_color_and_third_dir`) |
| `so-optim` | kernel | `quick` | 10 | Yes | `45.90 µs` (`log_barrier_qp_row_major`) | `650.66 µs` (`woodbury_admm_qp_col_major`) |
| `so-dist` | kernel | `quick` | 5 | — | `122.79 µs` (`mvn_lkj_log_pdf_d20`) | `3,818.59 µs` (`gamma_beta_gev_log_pdf_50k`) |
| `so-formula` | kernel | `quick` | 6 | — | `534.73 µs` (`formula_omit_listwise_aux_n20k`) | `2,721.88 µs` (`formula_encoding_fit_n20k`) |
| `so-infer` | kernel | `quick` | 15 | Yes | `2.92 µs` (`estimate_driscoll_kraay`) | `346.42 µs` (`resampling_cluster_bca`) |
| `so-stats` | domain | `quick` | 9 | Yes | `31.98 µs` (`quantile_sorted_and_pearson`) | `2,475.41 µs` (`weighted_stats_cov_dual_layout`) |
| `so-reg` | domain | `quick` | 12 | Yes | `85.49 µs` (`ols_fit_col_major`) | `1,841.19 µs` (`lmm_reml_random_intercept`) |
| `so-panel` | domain | `quick` | 19 | Yes | `101.39 µs` (`rdd_sharp_cct`) | `9,351.55 µs` (`fe_negbin_col_major`) |
| `so-tsa` | domain | `quick` | 9 | Yes | `121.02 µs` (`var_p4_col_major`) | `1,066.95 µs` (`kalman_filter_smoother`) |
| `so-learners` | domain | `quick` | 5 | Yes | `587.08 µs` (`ridge_learner_col_major`) | `7,634.82 µs` (`hist_gbdt_reg_n10k_p20`) |
| `so-causal` | domain | `quick` | 6 | Yes | `294.50 µs` (`dml_plr_ridge_5fold_row_major`) | `8,995.33 µs` (`dml_plr_gbdt_5fold_n2k`) |
| `so-survival` | domain | `quick` | 9 | Yes | `258.14 µs` (`kaplan_meier_rmst`) | `1,539.60 µs` (`aft_weibull_mle`) |
| `so-multivar` | domain | `quick` | 8 | Yes | `112.08 µs` (`ledoit_wolf_cov_row_major`) | `12,957.56 µs` (`gmm_full_k3_n5k_p20`) |
| `so-bayes` | domain | `full` | 12 | — | `346.70 µs` (`laplace_exact_hessian`) | `151,773.37 µs` (`nuts_logreg_fisher_diag`) |
| **Total** | **17/17** | | **161** | **11/11** | | |

> [!NOTE]
> The 16 suites `so-core` through `so-multivar` were timed in `--quick` mode (`149` cases), and `so-bayes` (`12` cases) was timed in `full` mode (`walnuts_neals_funnel` passes full `4×300` mode at `11.28 ms`, `|v_mean| = 0.979`, whereas its shortened `2×150` `--quick` draws exhibit high Neal's-funnel Monte Carlo variance that trips its `|v_mean| <= 1.5` sanity guard).

### 5.2 Representative Dual-Layout Parity (`ColMajor` vs. `RowMajor`, `4T` &amp; `1T`)

| Crate | Workload Pair | `ColMajor` `4T` (µs) | `RowMajor` `4T` (µs) | `Row/Col` (`4T`) | `ColMajor` `1T` (µs) | `RowMajor` `1T` (µs) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `so-linalg` | `col_piv_qr_ls` | `69.6` | `77.6` | `1.12×` | `69.0` | `77.8` |
| `so-optim` | `woodbury_admm_qp` | `650.7` | `642.1` | `0.99×` | `653.6` | `655.5` |
| `so-infer` | `posterior_matrix_diag` | `118.2` | `119.6` | `1.01×` | `116.2` | `118.2` |
| `so-reg` | `wls_weighted` | `150.3` | `158.5` | `1.05×` | `148.0` | `157.5` |
| `so-panel` | `fe_poisson` | `6,033.3` | `6,032.4` | `1.00×` | `6,032.9` | `6,009.8` |
| `so-tsa` | `var_p4` | `121.0` | `121.2` | `1.00×` | `121.8` | `120.4` |
| `so-learners` | `ridge_learner` | `587.1` | `588.9` | `1.00×` | `591.8` | `588.1` |
| `so-survival` | `cox_ph` | `834.4` | `825.4` | `0.99×` | `836.8` | `830.3` |
| `so-multivar` | `ledoit_wolf_cov` | `308.6` | `112.1` | `0.36×` | `293.7` | `92.7` |

---

## 6. Exact Reproduce Commands

```bash
# 1. Build portable --release Python extension & sync locked Python 3.12 rival env
CARGO_BUILD_JOBS=4 just build
just sync-oracles

# 2. Verify statoxide 0.8.0 inside benches/.venv
uv run --project benches --no-sync python -c "import statoxide; print(statoxide.__version__)"

# 3. Run flagship Python rival suites at symmetric 4T (swap 4 -> 1 for 1T)
for script in bench_wave2_stats_reg.py bench_wave3_panel_tsa.py bench_wave4.py bench_wave5.py; do
  RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
    uv run --project benches --no-sync python "benches/${script}"
done

for script in bench_wave_a2.py bench_wave_a3.py bench_wave_a4.py; do
  RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
    uv run --project benches --no-sync python "benches/${script}" --threads 4
done

# 4. Run compiled Rust nutpie NUTS comparison (D=20 & D=100, 4T)
RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
  uv run --project benches --no-sync python benches/bench_rivals_hardcore_scale.py --threads 4 --filter nuts_logreg

# 5. Run pure-Rust Layer-1 so-bench (17/17 suites, 161 cases)
CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4 cargo run --release -p so-bench -- --threads 4

# 6. Regenerate light & dark headline SVG charts
python3 tools/gen_bench_svg.py
```
