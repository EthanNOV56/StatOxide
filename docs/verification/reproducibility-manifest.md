# Reproducibility Manifest &amp; Measured Performance

Every verification test and benchmark cited in the StatOxide Verification Corpus can be reproduced locally under a deterministic 4-thread budget.

---

## 1. Environment &amp; Resource Budget

StatOxide pins default build and runtime concurrency in [`justfile`](../../justfile) and `.cargo/config.toml` so verification runs cleanly on standard developer workstations without RAM spikes:

```bash
export CARGO_BUILD_JOBS=4
export RAYON_NUM_THREADS=4
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
```

- **Rust toolchain:** Stable Rust (edition 2024).
- **Task runner:** [`just`](https://github.com/casey/just) (`cargo install just`). All recipes also expand directly to standard `cargo`, `uv`, and `python3` commands.
- **Python (optional for `so-py` and live oracles):** Python 3.11+ with [`uv`](https://docs.astral.sh/uv/) (`just sync`).
- **R (optional for `so-r2` live-R tests and `r-statoxide`):** `Rscript` on `PATH` with `stats`, `MASS`, `survival`, and `sandwich` (for `so-r2` live-R triangulation and dogfood tests).

---

## 2. Exact Verification Commands

### Full Workspace Gates (Run Sequentially)

```bash
# 1. Static checks: rustfmt, clippy (-D warnings) + ruff, cargo-deny, 3-tier policy + OSS hygiene, cargo check
just check

# 2. Rustdoc zero-warning / zero-broken-link check
just doc-check

# 3. Static docs site build + automated HTML link & OSS hygiene verification (target/docs-site/)
just docs-site

# 4. Full Rust unit & integration test suite (527 tests across 19 crates, excl. so-py cdylib)
just test-rust

# 5. Build so-py extension and run Python surface / Arrow PyCapsule / stub tests (51 tests)
just build-dev
just test-py

# 6. Run live cross-ecosystem Python/R oracle parity suites (607 checks; requires --extra oracles)
just oracle
```

### Targeted Verification Commands for V1–V18

| Benchmark ID | Targeted Command |
| :-: | :--- |
| **V1** | `cargo test -p statoxide --test phase2_multistage --test phase2c_logit_and_coverage --test phase5_external_plugin` |
| **V2** | `cargo test -p statoxide --test phase3a_multi_query` |
| **V3** | `cargo test -p so-linalg --lib hdfe && cargo test -p so-panel && cargo test -p statoxide --test phase3b_hdfe_and_rolling` |
| **V4** | `cargo test -p so-reg && cargo test -p statoxide --test phase3b_hdfe_and_rolling` |
| **V5** | `cargo test -p so-core --lib rng && cargo test -p so-stats --lib resampling && cargo test -p statoxide --test phase4a_paired_bootstrap` |
| **V6** | `cargo test -p statoxide --test phase4a_paired_bootstrap` |
| **V7** | `cargo test -p statoxide --test phase4b_hac_posterior_evidence h` |
| **V8** | `cargo test -p statoxide --test phase4b_hac_posterior_evidence p1` |
| **V9** | `cargo test -p statoxide --test phase4b_hac_posterior_evidence e1` |
| **V10** | `cargo test -p so-r2 && cargo test -p statoxide --test phase5_external_plugin` |
| **V11** | `cargo test -p so-special --lib betainc_large_a && cargo test -p so-dist --lib student_t_fisher_f` |
| **V12** | `cargo test -p so-stats --lib scale_and_shift_invariant && cargo test -p so-multivar --lib ledoit_wolf_and_oas_cov_are_scale_equivariant` |
| **V13** | `cargo test -p so-reg --lib ridge_rank_deficient && cargo test -p statoxide --test issues_6_to_8_downstream gram_` |
| **V14** | `cargo test -p so-linalg --lib explicit_par && cargo test -p so-linalg --lib outer_rayon` |
| **V15** | `cargo test -p statoxide --test slice6b_block_bootstrap` |
| **V16** | `cargo test -p statoxide --test slice6c_cross_domain_infer` |
| **V17** | `cargo test -p statoxide --test legacy_p0_a_hardening --test legacy_p0_b_hardening` |
| **V18** | `cargo test -p statoxide --test issues_6_to_8_downstream` |

### Companion Native R Package (`r-statoxide`)

```bash
# Inside a checkout of https://github.com/EthanNOV56/r-statoxide
Rscript -e "testthat::test_local()"
R CMD build . && R CMD check --no-manual statoxide_*.tar.gz
```

---

## 3. Measured `--release` Performance &amp; Peak-Memory Summaries

### 3.1 Kernel, Composable Inference &amp; Hot-Loop Measurements (`--release`, 4-Thread Budget)

| Workload | Baseline / Naive Alternative | StatOxide Implementation | Measured Result |
| :--- | :--- | :--- | :--- |
| **Multi-outcome 2-way HDFE Panel OLS** (`PreparedFeOls` / `fit_multi`) | Re-demeaning $X$ and rebuilding FE graph per outcome | Shared `PreparedFeOls` graph &amp; demeaned $X$ under verified preconditions | **5.1×–6.0×** faster across multiple outcomes; **0-ULP** weight-scale equivariance |
| **Rolling OLS** ($T = 100\text{k}, p = 8, W = 250 \dots 5000$) | Direct per-window QR refit (`O(T W p^2)`) | Hybrid `DirectLeanQr` + Anchored `TwoStackQr` (`O(T p^3)` amortized) | **6.4×–112.3×** speedup; `< 1e-12` post-`1e300` spike recovery |
| **Paired Cross-Domain Bootstrap** ($m = 10{,}000, B = 2{,}000$) | Materialized $B \times m$ `usize` schedule (`156.4 MiB`) | Lazy counter-keyed `SoRng::replicate_stream` $O(m)$ scratch in `ResamplingPlan` | **`624 KiB`** $\Delta\mathrm{VmHWM}$ (**250.7× lower peak RAM**) |
| **Streaming SPA &amp; Model Confidence Set** ($T = 10{,}000, B = 2{,}000$) | Materialized $B \times T$ index matrix (`152.6 MiB`) | Streaming $O(T)$ per-thread scratch via `BlockBootstrapPlan` | **`152.6 MiB`** avoided; bit-deterministic 1 vs. 4 threads |
| **External Kernel-Only Plugin** (`ext_poisson_plugin` + `consumer_suite`) | Modifying domain crates to wire a new estimator | Standalone `rustc --crate-type rlib` linked only to `{so_core, so_linalg, so_special, so_infer}` | **`~1.3 s`** end-to-end compile + run; **0** domain crates modified |
| **Thin SVD** (`SvdSolver`, $2000 \times 38$) | Unoptimized / nested-thread dispatch (`530.6 ms`) | Direct `faer::linalg` explicit-`Par` with FLOP &amp; outer-Rayon guard | **`1.09–1.52 ms`** (`~127×` speedup) |
| **Large-Noncentrality `NoncentralF` CDF** | Direct Poisson-weighted incomplete beta series (`~14 s`) | 3-regime saddlepoint / normal-approximation dispatch | **`14 s -> 0.0 ms`** |
| **Sorted Quantile** (`quantile_sorted`, $n = 2520$) | Cloning and re-sorting slice (`O(n log n)`) | Zero-allocation $O(1)$ boundary-checked slice indexing (R1–R9) | **`25.88 ns`** (1T, 0 allocs) |
| **Direct Pearson Correlation** (`pearson_corr`, $n = 1000$) | Constructing `corr_matrix` or multi-pass allocations | Zero-allocation equilibrated single-pass slice kernel | **`0.864 µs`** (1T, 0 allocs) |
| **Direct Slice HAC Mean Test** (`hac_mean_test`, $n = 252, L = 5$) | Building full `Sample` + OLS + HAC pipeline | Zero-allocation shared `hac_kernel_weight` slice test | **`1.438 µs`** (1T, 0 allocs) |
| **Gram-Matrix ElasticNet CV** (5-fold × 20-$\lambda$, $p = 10$) | Refitting from raw $n \times p$ design matrix per fold | $O(p^2)$ equilibrated `GramSufficientStats` coordinate descent | **`0.1198 ms`** (1T) |
| **Low-Rank Ledoit–Wolf Shrinkage** ($T = 250, N = 3000$) | Materializing $N \times N$ sample covariance (`~72 MB+`) | Dual-Gram `ledoit_wolf_cov_low_rank` (zero $N \times N$ matrix alloc) | **`12.27 ms`**, **~6.5 MB** peak RAM |
| **Hannan–Rissanen ARMA** ($n = 252, p = 2, q = 1$) | Full state-space Kalman MLE iteration | Two-stage least-squares + Schur–Cohn stability check | **`36.58 µs`** (1T) |

### 3.2 End-to-End Python `--release` Benchmarks (4-Thread Budget)

Reproducible after `just build` (`maturin develop --release`) via `uv --directory py-statoxide run --no-sync python benches/bench_wave*.py` under `RAYON_NUM_THREADS=4`, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`:

| Domain | Benchmark Workload | Live Reference Oracle | Measured Speedup | Script |
| :--- | :--- | :--- | ---: | :--- |
| `so-stats` | 1D FFT-Binned KDE ($N=100\text{k}, M=512$) | `scipy.stats.gaussian_kde` | **94×** | `bench_wave2_stats_reg.py` |
| `so-bayes` | Non-Centered Eight Schools NUTS (4 chains × 1k+1k) | `pymc.sample` (PyTensor C) | **65×** wall / **35×** sampling | `bench_wave5.py` |
| `so-survival` | Exact Tied Harrell C-Index ($N=50\text{k}$, Fenwick Tree) | `lifelines.concordance_index` | **51×** | `bench_wave5.py` |
| `so-reg` | Profiled REML Linear Mixed Model ($N=10\text{k}$, 200 groups) | `statsmodels.MixedLM` | **23×** | `bench_wave2_stats_reg.py` |
| `so-reg` | Quantile Regression Interior-Point LP | `statsmodels.QuantReg` | **21×** | `bench_wave2_stats_reg.py` |
| `so-survival` | Cox PH Efron Partial Likelihood ($N=20\text{k}, p=10$) | `lifelines.CoxPHFitter` | **21×** | `bench_wave5.py` |
| `so-bayes` | Bayesian Linear Regression NUTS ($N=500, p=5$, 4 chains) | `pymc.sample` (PyTensor C) | **20×** wall | `bench_wave5.py` |
| `so-causal` | `CausalForestDML` with GBDT Nuisance ($N=2\text{k}, p=10, 100\text{t}$) | `econml.CausalForestDML` (LGBM) | **7.0×** | `bench_wave4.py` |
| `so-learners` | Honest Random Forest Regressor ($N=5\text{k}, p=15, 100\text{t}$) | `sklearn.RandomForestRegressor` | **5.7×** | `bench_wave4.py` |
| `so-tsa` | Cleveland STL Decomposition ($T=10\text{k}$, period=12) | `statsmodels.STL` | **5.5×** | `bench_wave3_panel_tsa.py` |
| `so-reg` | Exact LOWESS Smoothing ($N=5\text{k}$, `delta=0`) | `statsmodels.lowess` | **4.7×** | `bench_wave2_stats_reg.py` |
| `so-tsa` | ARMA(2,1) Exact State-Space Kalman MLE ($T=2\text{k}$) | `statsmodels.SARIMAX` | **3.4×** | `bench_wave3_panel_tsa.py` |
| `so-panel` | 2-Way HDFE Panel OLS + 2-Way Cluster SEs ($N=50\text{k}, p=10$) | `linearmodels.PanelOLS` | **3.3×** | `bench_wave3_panel_tsa.py` |
| `so-causal` | DoubleML PLR with GBDT Nuisance ($N=5\text{k}, p=20$, 5-fold) | `doubleml.DoubleMLPLR` (LGBM) | **2.8×** | `bench_wave4.py` |

---

[Back to Verification Corpus](README.md) &bull; [Cross-Ecosystem Parity](cross-ecosystem-parity.md) &bull; [Adversarial Numerical Boundaries (V1–V18)](adversarial-numerical-boundaries.md)
