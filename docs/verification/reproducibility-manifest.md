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

# 4. Rust unit and integration tests across 20 crates, excluding the so-py cdylib
just test-rust

# 5. Build `--release` so-py and run Python surface, Arrow PyCapsule and stub tests
just build
just test-py

# 6. Sync the isolated Python 3.12 oracle/rival environment and run live Python/R oracles + audits
just sync-oracles
just oracle
just coverage-audit
just cov-rust && just cov-py && just cov-check
```

The development comparison used SciPy 1.18.1, statsmodels 0.15.0,
scikit-learn 1.9.1, mpmath 1.3.0 and linearmodels 7.1. It uses centered
high-precision integration for truncated-normal kurtosis and a diffuse
variance of one million times the sample variance for the Nile local-level
model. Tree classifier comparisons align the choice of split on tied gains.
The R-learner reference uses a relative residual cutoff and mean-one weights
so the ridge penalty has the same scale in both fits.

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

### Development tree · LinearSpan migration

These local measurements compare the 0.6.0 tree at `40e28d8` (faer 0.23,
ArborSum 0.1.0) with `93e325b` (LinearSpan 0.1.1 and ArborSum 0.1.2). Both binaries
used Rust 1.100.0, thin LTO, default features and four Rayon threads on a
Core Ultra 9 285H under Linux x86-64, pinned with `taskset -c 0-3`.
Each process warmed each operation once, then timed 15 batches using
`Instant` and `black_box`. Times in µs are medians of five process
medians, alternating which build ran first. Median peak RSS for the
whole process was 13,316 KiB before and 12,740 KiB after (`/usr/bin/time -f %M`).

| Operation | Calls per batch | 0.6.0 (µs) | Development (µs) |
| --- | ---: | ---: | ---: |
| Thin SVD, 2,000 × 38 | 4 | 1,372.54 | 1,254.59 |
| Symmetric eigendecomposition, 100 × 100 | 6 | 625.46 | 437.63 |
| Pivoted QR and least squares, one response | 5 | 645.86 | 352.62 |
| Gram matrix | 10 | 107.61 | 104.36 |
| Cholesky and log determinant | 20 | 27.21 | 16.23 |
| Pentadiagonal SPD solve | 5 | 199.48 | 104.96 |
| Histogram GBDT prediction | 10 | 204.16 | 186.50 |
| Histogram GBDT fit | 1 | 12,245.94 | 12,201.93 |
| LU and signed log determinant | 100 | 29.15 | 30.63 |
| LU factorization alone | 100 | 28.95 | 30.07 |
| Signed log determinant on a reused LU | 2,000 | 0.207 | 0.582 |
| Random-intercept REML | 5 | 503.55 | 434.73 |

Generate the design column by column with xorshift64 (seed 42, XOR shifts
left 13, right 7, left 17), mapping each output to `2 * (s / u64::MAX) - 1`
in binary64. Add 0.1 times the next 2,000 draws to column zero to obtain the
response. Use the next 10,000 draws for a square matrix A and factor
`(A + Aᵀ) / 2 + 25I`. The banded system has order 10,000, lower diagonals
4, −1 and 0.2 and an all-ones right-hand side. Use 20 trees of maximum depth
4, seed 17, and other `GbdtConfig` defaults. For REML, use intercepts only,
`SoRng::seed(707)`, 15 groups of eight observations and `5 + 2b + e`,
drawing one standard normal b per group followed by eight independent e.

The LU log determinant uses exact accumulation of the diagonal logarithms.
Its additional cost is most visible for a reused factor
([LinearSpan #5](https://github.com/EthanNOV56/LinearSpan/issues/5)).
GBDT fitting and REML varied between runs.

**HP filter sensitivity.** For the pentadiagonal HP matrix
`I + λ D₂ᵀD₂`, use `y[i] = 10 + sin(i / 8)` with zero-based indices.
The same setup with three process medians and 15 batches gave the following
results. The added pivot checks in LinearSpan are expensive on short series.
At λ = 14,400 the adapter also uses the same factor to correct the residual
once. For 250 points, the standalone LinearSpan factorization took 62.24 µs
and a solve took 0.64 µs
([reproduction and timings](https://github.com/EthanNOV56/LinearSpan/issues/6#issuecomment-7860926905)).
The constant-series regression checks that this path preserves a zero cycle.

| Samples | λ | Calls per batch | 0.6.0 (µs) | Development (µs) |
| ---: | ---: | ---: | ---: | ---: |
| 250 | 1,600 | 500 | 4.98 | 53.72 |
| 250 | 14,400 | 500 | 4.98 | 67.16 |
| 10,000 | 1,600 | 20 | 260.63 | 157.09 |
| 10,000 | 14,400 | 20 | 260.34 | 381.60 |

### Dense products in model code

Both builds use LinearSpan 0.1.1. The baseline at `93e325b` still had
local product loops in six domain crates. The second build uses
`so-linalg` for these products and includes the model-specific changes
in [ADR-004](../developer/decisions/ADR-004-linearspan.md).

Use the [dense product benchmark](../../benches/bench_dense_products.py)
from the second tree with each release extension built by `just build`.
Select the matching package with `PYTHONPATH`. From the repository root
save the reference once on the baseline, then time each build against it.

```bash
export RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
bench=benches/bench_dense_products.py
ref="$(mktemp -d)/dense.npz"
taskset -c 0-3 python "$bench" --extended --save-reference "$ref"
taskset -c 0-3 /usr/bin/time -f '%M' python "$bench" --extended --compare-reference "$ref"
```

Linux x86-64, Core Ultra 9 285H, Rust 1.100.0 with thin LTO, CPython
3.12 and NumPy 2.5.5. The script uses seed 709. Each process performs
one warm-up per workload and measures nine batches with the call counts
in the script. Times include the Python boundary. The table reports the
median of 15 process medians per build, alternating which ran first.
Peak process RSS including the interpreter and reference data had medians
of 53,100 KiB and 54,688 KiB, respectively.

| Workload | Baseline (µs) | Updated (µs) | Time change | Max absolute difference |
| --- | ---: | ---: | ---: | ---: |
| OLS with HC3, 2,000 × 8 | 185.20 | 173.38 | -6.4% | 1.73e-17 |
| Binomial logit, 2,000 × 8 | 917.38 | 897.27 | -2.2% | 1.73e-16 |
| Random-intercept REML, 100 groups of 20 | 5454.28 | 3520.76 | -35.4% | 2.22e-16 |
| Clustered 2SLS, 2,000 rows | 3381.35 | 3224.82 | -4.6% | 1.11e-16 |
| Nearest-neighbor matching, 300 rows | 641.75 | 641.53 | 0.0% | 0 |
| Kalman filter, 1 state | 547.90 | 202.55 | -63.0% | 0 |
| Kalman smoother, 1 state | 819.41 | 514.49 | -37.2% | 0 |
| Kalman filter, 2 states | 589.29 | 236.03 | -59.9% | 5.55e-17 |
| Kalman smoother, 2 states | 1043.41 | 854.53 | -18.1% | 1.11e-16 |
| Kalman filter, 3 states | 667.71 | 238.95 | -64.2% | 2.22e-16 |
| Kalman smoother, 3 states | 1012.36 | 817.36 | -19.3% | 2.50e-16 |
| Kalman filter, 4 states | 973.13 | 259.73 | -73.3% | 1.67e-16 |
| Kalman smoother, 4 states | 1637.45 | 937.93 | -42.7% | 1.67e-16 |
| Kalman filter, 5 states | 917.36 | 277.43 | -69.8% | 1.11e-16 |
| Kalman smoother, 5 states | 1602.27 | 1010.80 | -36.9% | 1.67e-16 |
| Kalman filter, 8 states | 1558.20 | 337.89 | -78.3% | 1.39e-16 |
| Kalman smoother, 8 states | 3197.69 | 1252.30 | -60.8% | 1.67e-16 |
| VAR(4), 1,500 × 5 | 521.34 | 424.58 | -18.6% | 0 |
| Randomized PCA, 1,000 × 32 | 2667.83 | 1440.71 | -46.0% | 1.37e-14 |
| Efron Cox model, 2,000 × 7 | 1354.13 | 1319.67 | -2.5% | 0 |

The last column compares selected outputs, including coefficients, state
means and absolute PCA loadings to account for sign ambiguity. The Kalman
models have 400 complete observations, a fixed transition of $0.7 I$ and
stationary initialization. They reach a bitwise fixed point. Their timings
do not establish speedups for time-varying or incomplete series. These are
local measurements. The independent oracle tests check statistical accuracy.

### 3.0 StatOxide `0.8.0` Wave A2 (`statoxide.post`) Pareto Speedups

**Hardware &amp; Environment Provenance:** `Intel Core Ultra 9 285H` (16-core hybrid P/E/LP-E, runtime AVX2+FMA dispatch), `30 GiB RAM`, `Linux 7.0.0 x86_64`, `rustc 1.100.0 (0ef1bc386 2026-11-09)`, Python `3.12.12` (`benches/` `uv` oracle env), portable `--release` (`lto = "thin"`, zero `-C target-cpu=native`), symmetric `1T` and `4T` thread budgets (`CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4`), measured on a quiet host via `benches/bench_wave_a2.py` and `crates/so-bench` (`--suite infer`).

- **Python `statoxide.post` vs. pre-optimization / external rivals (`1T` &amp; `4T`):** `datagrid` (`17.5×` internal -> **`1.96×`** vs `pandas`), `avg_predictions` (`11.4×` internal -> **`5.90×`** vs `statsmodels`), `avg_slopes` (`7.4×` internal -> **`2.72×`** vs `statsmodels`), `avg_comparisons` (`4.2×` internal -> **`3.63×`** vs `statsmodels`), `predictions` (`3.7×` internal -> **`2.27×`** vs `statsmodels`), `hypotheses` (**`136×`** vs rival).
- **Pure-Rust `so-bench` (`so-infer::post`):** `post_avg_slopes` **`3.17×`**, `post_avg_predictions` **`2.07×`**, `post_avg_comparisons` **`1.71×`**.

The figures below describe earlier workloads and releases.

### 3.1 Kernel, Composable Inference &amp; Hot-Loop Measurements (Portable `--release`, 4-Thread Budget)

**Hardware &amp; Environment Provenance:** Measured on `Intel Core Ultra 9 285H` (16-core hybrid P/E/LP-E, runtime AVX2+FMA dispatch), `30 GiB RAM`, `Linux x86_64`, portable `--release` (`lto = "thin"`, zero `-C target-cpu=native`), symmetric `1T`/`4T` thread budgets (`RAYON_NUM_THREADS=4`), on a quiet host.

| Workload | Baseline / Naive Alternative | StatOxide Implementation | Measured Result |
| :--- | :--- | :--- | :--- |
| **Multi-outcome 2-way HDFE Panel OLS** (`PreparedFeOls` / `fit_multi`) | Re-demeaning $X$ and rebuilding FE graph per outcome | Shared `PreparedFeOls` graph &amp; demeaned $X$ under verified preconditions | **5.1×–6.0×** faster across multiple outcomes; **0-ULP** weight-scale equivariance |
| **Rolling OLS** ($T = 100\text{k}, p = 8, W = 250 \dots 5000$) | Direct per-window QR refit (`O(T W p^2)`) | Hybrid `DirectLeanQr` + Anchored `TwoStackQr` (`O(T p^3)` amortized) | **6.4×–112.3×** speedup; `< 1e-12` post-`1e300` spike recovery |
| **Paired Cross-Domain Bootstrap** ($m = 10{,}000, B = 2{,}000$) | Materialized $B \times m$ `usize` schedule (`156.4 MiB`) | Lazy counter-keyed `SoRng::replicate_stream` $O(m)$ scratch in `ResamplingPlan` | **`624 KiB`** $\Delta\mathrm{VmHWM}$ (**250.7× lower peak RAM**) |
| **Streaming SPA &amp; Model Confidence Set** ($T = 10{,}000, B = 2{,}000$) | Materialized $B \times T$ index matrix (`152.6 MiB`) | Streaming $O(T)$ per-thread scratch via `BlockBootstrapPlan` | **`152.6 MiB`** avoided; bit-deterministic 1 vs. 4 threads |
| **External Kernel-Only Plugin** (`ext_poisson_plugin` + `consumer_suite`) | Modifying domain crates to wire a new estimator | Standalone `rustc --crate-type rlib` linked only to `{so_core, so_linalg, so_special, so_infer}` | **`~1.3 s`** end-to-end compile + run; **0** domain crates modified |
| **Thin SVD** (`SvdSolver`, $2000 \times 38$) | Unoptimized / nested-thread dispatch (`530.6 ms`) | 0.6.0 `faer::linalg` explicit-`Par` with FLOP &amp; outer-Rayon guard | **`1.09–1.52 ms`** (`~127×` speedup) |
| **Large-Noncentrality `NoncentralF` CDF** | Direct Poisson-weighted incomplete beta series (`~14 s`) | 3-regime saddlepoint / normal-approximation dispatch | **`14 s -> 0.0 ms`** |
| **Sorted Quantile** (`quantile_sorted`, $n = 2520$) | Cloning and re-sorting slice (`O(n log n)`) | Zero-allocation $O(1)$ boundary-checked slice indexing (R1–R9) | **`25.88 ns`** (1T, 0 allocs) |
| **Direct Pearson Correlation** (`pearson_corr`, $n = 1000$) | Constructing `corr_matrix` or multi-pass allocations | Zero-allocation equilibrated single-pass slice kernel | **`0.864 µs`** (1T, 0 allocs) |
| **Direct Slice HAC Mean Test** (`hac_mean_test`, $n = 252, L = 5$) | Building full `Sample` + OLS + HAC pipeline | Zero-allocation shared `hac_kernel_weight` slice test | **`1.438 µs`** (1T, 0 allocs) |
| **Gram-Matrix ElasticNet CV** (5-fold × 20-$\lambda$, $p = 10$) | Refitting from raw $n \times p$ design matrix per fold | $O(p^2)$ equilibrated `GramSufficientStats` coordinate descent | **`0.1198 ms`** (1T) |
| **Low-Rank Ledoit–Wolf Shrinkage** ($T = 250, N = 3000$) | Materializing $N \times N$ sample covariance (`~72 MB+`) | Dual-Gram `ledoit_wolf_cov_low_rank` (zero $N \times N$ matrix alloc) | **`12.27 ms`**, **~6.5 MB** peak RAM |
| **Hannan–Rissanen ARMA** ($n = 252, p = 2, q = 1$) | Full state-space Kalman MLE iteration | Two-stage least-squares + Schur–Cohn stability check | **`36.58 µs`** (1T) |

### 3.2 End-to-End Python Portable `--release` Benchmarks (4-Thread Budget)

**Hardware &amp; Environment Provenance:** `Intel Core Ultra 9 285H` (16-core hybrid P/E/LP-E, runtime AVX2+FMA dispatch), `30 GiB RAM`, `Linux x86_64`, `rustc 1.100.0 (0ef1bc386 2026-11-09)`, Python `3.12.12` (`benches/` `uv` oracle env), portable `--release` (`lto = "thin"`, zero `-C target-cpu=native`), quiet-host load, symmetric 4-thread budget (`RAYON_NUM_THREADS=4`, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`). Reproducible after `just build` (`maturin develop --release`) and `just sync-oracles` via `uv run --project benches --no-sync python benches/bench_wave*.py`:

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
