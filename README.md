<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/statoxide-dark.svg">
    <img src="assets/brand/statoxide.svg" width="420" alt="StatOxide">
  </picture>
</h1>

<p align="center">
  <strong>So we know more. So we know sooner.</strong><br>
  Pure-Rust statistical computing with composable inference, zero-copy Python &amp; R surfaces, and an R-to-Rust compiler.
</p>

<p align="center">
  <em>MIT OR Apache-2.0 &bull; v0.8.0 (<code>LinearSpan 0.1.6</code> + <code>ArborSum 0.3.0</code>) &bull; 21 Workspace Crates &bull; 944 Rust Tests &bull; 679/679 Python Symbol Oracles &bull; 784/784 Live External Oracles &bull; 0 R Tier-A Gaps</em>
</p>

<p align="center">
  <a href="#install">Install</a> &bull;
  <a href="#quickstart">Quickstart</a> &bull;
  <a href="#benchmarks">Benchmarks</a> &bull;
  <a href="#capabilities">Capabilities</a> &bull;
  <a href="https://statoxide.ethannov56.dev">Docs</a> &bull;
  <a href="docs/verification/README.md">Verification Corpus</a>
</p>

---

## Install

**Python** (`abi3-py311`, zero mandatory runtime dependencies):

```bash
pip install statoxide
# or: uv add statoxide
```

**Rust** (pure-Rust umbrella crate, or granular features such as `features = ["reg", "causal", "bayes"]` with `default-features = false`):

```bash
cargo add statoxide
```

**R** (prebuilt binaries via R-universe; source fallback builds with Cargo when `LIBSTATOXIDE_BUILD=true`):

```r
install.packages(
  "statoxide",
  repos = c("https://ethannov56.r-universe.dev", "https://cloud.r-project.org")
)
```

**`so-r2` CLI** (pure-Rust R-to-Rust contributor compiler, zero C dependencies, never links `libR`):

```bash
cargo install so-r2
```

---

## Quickstart

### Python (`statoxide` + Arrow PyCapsule + `statoxide.post` + `bayes_dsl`)

```python
import numpy as np
import polars as pl
import statoxide as so
from statoxide.bayes_dsl import Model

rng = np.random.default_rng(42)
n = 300
x1, x2 = rng.normal(size=n), rng.normal(size=n)
firm, year = np.repeat(np.arange(30), 10), np.tile(np.arange(10), 30)
d = 0.6 * x1 - 0.4 * x2 + rng.normal(size=n)
y = 1.5 + 2.0 * d + 0.5 * firm + 0.2 * year + 1.1 * x1 + rng.normal(scale=0.5, size=n)

# 1. Zero-copy Polars Arrow PyCapsule Formula OLS (HC3) & 2-Way HDFE Panel OLS
df = pl.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2, "firm": firm, "year": year})
ols = so.reg.fit_ols_formula("y ~ d + x1 + x2", df, vcov_kind="hc3")
fe = so.panel.fit_fe_ols_formula("y ~ d + x1 | firm + year", df, vcov="clustered", clusters="firm")
print(ols.summary())

# 2. Exact-AD marginal effects (statoxide.post) & publication tables (etable)
ame = so.post.avg_slopes(ols, df, "d")
print(f"AME(d) = {ame.estimates[0]:.3f} (SE = {ame.std_errors[0]:.3f})")
print(so.etable([ols, fe], names=["OLS (HC3)", "TWFE (Cluster)"]))

# 3. Pure-Rust DoubleML PLR (also accepts any scikit-learn estimator)
X = np.column_stack([x1, x2])
dml = so.causal.fit_dml_plr(y, d, X, ml_l="gbdt", ml_m="gbdt", n_folds=5, seed=42)
print(f"DML ATE = {dml['coef'][0]:.3f} (SE = {dml['se'][0]:.3f})")

# 4. Compiled Bayesian PPL (FisherDiag NUTS + PSIS-LOO)
y_obs = rng.normal(loc=3.0, scale=1.2, size=80)
with Model() as m:
    mu = m.normal("mu", 0.0, 10.0)
    sigma = m.half_normal("sigma", 5.0)
    m.observe_normal("y", mu, sigma, y_obs)
    idata = m.sample_nuts(n_draws=500, n_warmup=500, n_chains=4, seed=42)

print(idata.summary())
print("PSIS-LOO ELPD:", round(idata.psis_loo()["elpd_loo"], 2))
```

### Rust (`statoxide::prelude::*`)

```rust
use statoxide::prelude::*;

fn main() -> SoResult<()> {
    let mut rng = SoRng::seed(42);
    let n = 120usize;
    let x1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let d: Vec<f64> = (0..n).map(|i| 0.7 * x1[i] - 0.5 * x2[i] + rng.standard_normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.5 + 2.0 * d[i] + 1.2 * x1[i] - 0.8 * x2[i] + 0.4 * rng.standard_normal())
        .collect();

    // 1. Formula OLS on zero-copy TableView
    let table = Table::from_columns([
        ("y", OwnedColumn::F64(y.clone())),
        ("d", OwnedColumn::F64(d.clone())),
        ("x1", OwnedColumn::F64(x1.clone())),
        ("x2", OwnedColumn::F64(x2.clone())),
    ])?;
    let ols = OlsModel::fit_formula("y ~ d + x1 + x2", &table.as_view(), MissingPolicy::Raise)?;
    println!("{}", ols.summary().to_markdown());

    // 2. Causal DAG Identification + DoubleML Partially Linear Regression
    let graph = CausalGraph::from_dot("digraph { X -> D; X -> Y; D -> Y; }")?;
    let _id = graph.identify_causal_effect("D", "Y")?;
    let x_mat = Mat::from_fn(n, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });
    let learner = RidgeLearner { lambda: Some(0.05), ..RidgeLearner::default() };
    let dml = DmlPlr::fit_single(
        &y, &d, x_mat.as_ref(), &learner, &learner, PlrScore::PartiallingOut,
        &DmlConfig { n_folds: 5, seed: 42, ..DmlConfig::default() },
    )?;
    println!("DML ATE = {:.4} (SE = {:.4})", dml.estimate(), dml.se());

    // 3. Pure-Rust Bayesian PPL + Rayon-Parallel NUTS + PSIS-LOO
    let mut mb = ModelBuilder::new();
    let mu = mb.normal("mu", 0.0, 10.0)?;
    mb.observe_normal("y", mu, 1.5, &y)?;
    let model = mb.compile()?;
    let idata = sample_nuts(
        &model,
        &NutsConfig { n_chains: 4, n_warmup: 500, n_draws: 500, seed: 7, ..NutsConfig::default() },
    )?;
    let summary = summarize(&idata, 0.94)?;
    let loo = psis_loo(
        idata.log_likelihood.as_ref().ok_or_else(|| SoError::InvalidInput("missing ll".into()))?,
    )?;
    if let Some(mu_row) = summary.get("mu") {
        println!("Posterior mu = {:.3} (R-hat = {:.3}), elpd_loo = {:.2}", mu_row.mean, mu_row.r_hat, loo.elpd_loo);
    }
    Ok(())
}
```

### R ([`r-statoxide`](https://github.com/EthanNOV56/r-statoxide))

```r
library(statoxide)

set.seed(42)
n <- 300L
x1 <- rnorm(n); x2 <- rnorm(n)
firm <- rep(seq_len(30L), each = 10L); year <- rep(seq_len(10L), times = 30L)
d <- 0.6 * x1 - 0.4 * x2 + rnorm(n)
y <- 1.5 + 2.0 * d + 0.5 * firm + 0.2 * year + 1.1 * x1 + rnorm(n, sd = 0.5)
df <- data.frame(y = y, d = d, x1 = x1, x2 = x2, firm = firm, year = year)

# 1. Single-truth so-formula OLS (HC3) & 2-way HDFE panel OLS with base S3 generics
ols <- so_ols(y ~ d + x1 + x2, data = df, vcov = "HC3")
fe  <- so_feols(y ~ d + x1 | firm + year, data = df, vcov = "Cluster", cluster = "firm")
summary(ols); coef(fe); confint(fe)

# 2. Pure-Rust DoubleML PLR + zero-copy column-major `so$` namespace
X <- cbind(x1, x2)
dml <- so_dml_plr(y, d, X, ml_l = "gbdt", ml_m = "gbdt", n_folds = 5L, seed = 42L)
qr  <- so$linalg$col_piv_qr_ls(cbind(1, X), y)

# 3. Native Rust Bayesian PPL (`so_bayes_model`) + Rayon-parallel NUTS + PSIS-LOO
m <- so_bayes_model()$
  normal("mu", 0, 10)$
  half_normal("sigma", 5)$
  observe_normal("y", "mu", "sigma", rnorm(80L, mean = 3.0, sd = 1.2))
idata <- so_sample_nuts(m, n_chains = 4L, n_warmup = 500L, n_draws = 500L, compute_log_lik = TRUE, seed = 42L)
summary(idata); so_psis_loo(idata)
```

### `so-r2` CLI (Pure-Rust R-to-Rust Compiler)

```bash
# 1. Capture runtime types, shapes & 17-digit golden outputs via sandboxed Rscript
so-r2 trace estimator.R --example example.R -o trace.json

# 2. Compile offline into panic-free StatOxide Rust + exact so-autodiff gradients + so-infer adapters
so-r2 translate estimator.R --trace trace.json -o estimator.rs --test-out estimator_oracle_test.rs --ad-mode auto --require-ad --infer-adapter

# 3. End-to-end hygiene & R-oracle parity check (or `so-r2 absorb` into a workspace crate)
so-r2 verify estimator.R --example example.R --require-ad --infer-adapter
```

---

## What's New in 0.8.0

StatOxide `0.8.0` ships **Waves A1–A4** ([ADR-005](docs/developer/decisions/ADR-005-typed-weights-and-missing-policy.md)–[ADR-008](docs/developer/decisions/ADR-008-bayes-fisher-walnuts-sparse-laplace.md)) and upgrades to [LinearSpan](https://github.com/EthanNOV56/LinearSpan) `0.1.6` + [ArborSum](https://github.com/EthanNOV56/ArborSum) `0.3.0` (`54` external Cargo deps across `21` workspace crates, `0` `rand` crates). See [CHANGELOG.md](CHANGELOG.md) for full notes.

- **Wave A1 — Typed Weights, Missing Policy &amp; Frozen Rich Handles ([ADR-005](docs/developer/decisions/ADR-005-typed-weights-and-missing-policy.md)):** Typed `Weights` (`Frequency` / `Analytic` / `Sampling`) with 0-ULP equilibration, strict `MissingPolicy` and `±Inf` guards across `so-formula` and `so-infer`, and frozen `Arc`-backed PyO3 result handles (`LinearResult`, `GlmResult`, `FeOlsResult`, `IvResult`, `SummaryTable`).
- **Wave A2 — Exact-AD Post-Estimation (`so-infer::post`, `statoxide.post`) &amp; `etable` ([ADR-006](docs/developer/decisions/ADR-006-post-estimation-and-model-tables.md)):** Model-agnostic exact-AD `predictions`, `comparisons`, `slopes`, nonlinear `hypotheses` + TOST, `datagrid`, and multi-model `ModelTable`/`etable` (Console, Markdown, LaTeX, HTML, Typst) with refit-free `VcovKind` switching (`statoxide.post` is the 16th native Python submodule; `2×–17.5×` Pareto-optimized).
- **Wave A3 — `fixest`-Parity HDFE GLM/PPML/NegBin, Multi-Estimation &amp; `ritest` ([ADR-007](docs/developer/decisions/ADR-007-fixest-hdfe-glm-and-multi-estimation.md)):** Concentrated HDFE-IRLS `FeGlmModel`, `FePoissonModel` (PPML), and `FeNegBinModel` with 2-stage CGZ separation, $O(N)$ 2-core XOR peeling, varying slopes (`fe[z]`/`fe[[z]]`), `i()`/`sunab()`, `FixestMulti` (`sw`/`csw`/`split`/`fsplit`), and $O(BN)$ FWL `ritest`.
- **Wave A4 — `so-bayes` Algorithmic Leap ([ADR-008](docs/developer/decisions/ADR-008-bayes-fisher-walnuts-sparse-laplace.md)):** Score-informed `FisherDiag` (new default) and $O(dk)$ `LowRank` mass matrices, `sample_walnuts`, `sample_mclmc`, TMB sparse marginal Laplace (`SymbolicSparseCholesky` + `SparseSelInv` + Bloom/Powell–Toint coloring), `BayesFormulaModel`, calibration (`sbc_check`, `loo_pit`, `ess_adjusted_bh_test`), and zero-copy Arrow `to_arviz()`.
- **Core Optimization, Surface Parity &amp; Benchmarks:** Added `solve_woodbury_admm_qp`, `solve_log_barrier_qp`, `cscv_overfitting_test`, `LowRankWoodbury`, `r2_oos`, and unified pure-Rust `so-bench` (**161** Layer-1 cases across **17/17** suites); closed **100%** Python Tier-A parity (**679/679** `.pyi` Symbol Oracles, **685** total API symbols, `0` gaps) and **1,110** `statoxide::prelude` symbols.
- **Companion R Status &amp; Roadmap:** [`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide) `0.5.0` is live on R-universe (`1,580` `testthat` tests); the `0.8.0` companion development tree sits at `0` Tier-A parity gaps across `672` exports (`4,501` `testthat` tests, `R CMD check` `0/0/0`). Planned for `0.9.0+`: Wave A5 public tree/SHAP APIs, Waves B–C (`mgcv` GAM, `glmmTMB`, Survey, Batch TSA, Spatial/GP/Discovery/MICE), Wave D opt-in GPU (`so-gpu-*`), `so-capi`, and `R-multiverse`.

---

## Why StatOxide?

Statistical computing is often split across slow scripting loops, fragile C/Fortran BLAS bindings, and incompatible ecosystems across SciPy, statsmodels, linearmodels, arch, lifelines, DoWhy/DoubleML/EconML, PyMC, and R. **StatOxide** unifies them on one pure-Rust stack:

1. **Rust First-Class + Zero-Copy Python &amp; R + `so-r2` Compiler:** Pure-Rust `statoxide` with granular Cargo features; thin `abi3-py311` `so-py` with zero duplicated math, Arrow PyCapsule (`Polars`/`PyArrow`/`Pandas`) ingestion, GIL release, and scikit-learn `NuisanceLearner` callbacks; native [`r-statoxide`](https://github.com/EthanNOV56/r-statoxide) (`savvy` + `{nanoarrow}`) with column-major `MatRef` borrowing; and pure-Rust [`so-r2`](crates/so-r2/README.md) compiling unmodified R estimators into panic-free StatOxide Rust with exact `so-autodiff` gradients.
2. **Composable Three-Paradigm Inference (`so-infer`):** Unifies first-order influence-function propagation (`HC0`, `CR0`, `HAC`, `DriscollKraay`, multi-stage `UpstreamPullback`), $O(m)$-scratch paired nonparametric/block/panel bootstrap (`ResamplingPlan`, `BlockBootstrapPlan`, pole-guarded BCa), and joint Bayesian posterior pairing (`PosteriorEstimate`) behind one structured `EvidenceReport` (`schema_version = 1`), extensible by external kernel-only Rust crates.
3. **Single-Engine Pure-Rust Numerical Stack (`#![forbid(unsafe_code)]` on 20/21 crates):** `LinearSpan 0.1.6` dense/sparse/banded linalg (zero system BLAS/LAPACK), `libm`-isolated `so-special` (zero `statrs`), bit-frozen ChaCha8 `SoRng` (zero `rand` crates), standalone [`so-autodiff`](crates/so-autodiff/README.md), analytic `so-optim` solvers, and pure-Rust `ArborSum 0.3.0` trees/forests/GBDT (zero C/C++ ML FFI).
4. **Reproducible Verification Corpus &amp; Live Ecosystem Oracles:** Verified in `0.8.0` across **944** Rust tests (**942** unit/integ + **2** doctests, `4` extended `#[ignore]`), **58/58** Python surface tests, **784/784** live Python/R ecosystem oracles across **32** suites, **679/679** `.pyi` Symbol Oracles across **16** submodules, and **161** Layer-1 `so-bench` cases — documented in the **[Verification Corpus (V1–V18)](docs/verification/README.md)**.

---

## Benchmarks

Headline verified portable `--release` speedups (**Hardware &amp; Environment Provenance:** `Intel Core Ultra 9 285H` 16-core hybrid P/E/LP-E, runtime AVX2+FMA dispatch, `30 GiB RAM`, `Linux 7.0.0 x86_64`, `rustc 1.100.0 (0ef1bc386 2026-11-09)`, Python `3.12.12` `benches/` `uv` oracle env, portable `--release` with `lto = "thin"` and zero `-C target-cpu=native`, quiet-host load, symmetric `4T` budget `RAYON_NUM_THREADS=4`, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`; reproducible via `benches/bench_wave*.py`, `benches/bench_rivals_*.py`, and `crates/so-bench/`):

| Domain | Benchmark Workload | Live Reference / Baseline | Verified Result |
| :--- | :--- | :--- | ---: |
| `so-linalg` | Thin SVD (`SvdSolver`, $2000 \times 38$) | Unoptimized / nested-thread dispatch (`530.6 ms`) | **~127×** speedup (`1.09–1.52 ms`) |
| `so-reg` | Rolling OLS ($T=100\text{k}, p=8, W=250\dots 5000$) | Direct per-window QR refit | **6.4×–112.3×** speedup |
| `so-infer` | Paired Cross-Domain Bootstrap ($m=10\text{k}, B=2\text{k}$) | Materialized $B \times m$ schedule (`156.4 MiB`) | **250.7×** lower peak RAM (`624 KiB`) |
| `so-stats` | 1D FFT-Binned KDE ($N=100\text{k}, M=512$) | `scipy.stats.gaussian_kde` | **94×** speedup |
| `so-bayes` | Non-Centered Eight Schools NUTS (4 chains × 1k+1k) | `pymc.sample` (PyTensor C) | **65×** wall / **35×** sampling |
| `so-survival` | Exact Tied Harrell C-Index ($N=50\text{k}$, Fenwick Tree) | `lifelines.concordance_index` | **51×** speedup |
| `so-reg` | Profiled REML Linear Mixed Model ($N=10\text{k}$, 200 groups) | `statsmodels.MixedLM` | **23×** speedup |
| `so-reg` | Quantile Regression Interior-Point LP | `statsmodels.QuantReg` | **21×** speedup |
| `so-survival` | Cox PH Efron Partial Likelihood ($N=20\text{k}, p=10$) | `lifelines.CoxPHFitter` | **21×** speedup |
| `so-bayes` | Bayesian Linear Regression NUTS ($N=500, p=5$, 4 chains) | `pymc.sample` (PyTensor C) | **20×** wall |
| `so-causal` | `CausalForestDML` with GBDT Nuisance ($N=2\text{k}, p=10, 100\text{t}$) | `econml.CausalForestDML` (LGBM) | **7.0×** speedup |
| `so-infer` | Exact-AD `statoxide.post` (`avg_predictions` / `avg_slopes`) | `statsmodels` marginal effects (`bench_wave_a2.py`) | **5.9×** / **2.7×** speedup |
| `so-panel` | Multi-Outcome 2-Way HDFE Panel OLS (`PreparedFeOls`) | Re-demeaning $X$ per outcome | **5.1×–6.0×** speedup |
| `so-learners` | Honest Random Forest Regressor ($N=5\text{k}, p=15, 100\text{t}$) | `sklearn.RandomForestRegressor` | **5.7×** speedup |
| `so-tsa` | Cleveland STL Decomposition ($T=10\text{k}$, period=12) | `statsmodels.STL` | **5.5×** speedup |
| `so-tsa` | ARMA(2,1) Exact State-Space Kalman MLE ($T=2\text{k}$) | `statsmodels.SARIMAX` | **3.4×** speedup |
| `so-bayes` | Logistic Regression NUTS (`nuts_logreg_d100`, `FisherDiag`) | `nutpie` end-to-end (Rust/Numba) | **1.59×** E2E speedup |

See the **[Public Verification Corpus](docs/verification/README.md)** for full verification details:

- **[Cross-Ecosystem Parity](docs/verification/cross-ecosystem-parity.md):** NIST StRD, SciPy, statsmodels, linearmodels, arch, scikit-learn, LightGBM, DoWhy, DoubleML, EconML, lifelines, PyMC, ArviZ, live R (`stats`, `MASS`, `sandwich`, `lmtest`, `survival`), and 10-estimator `so-r2` 3-way triangulation.
- **[Composable Inference &amp; Resampling](docs/verification/composable-inference-and-resampling.md):** Multi-stage `OlsStage`/`LogitStage`/external `PoissonStage` pullbacks (`< 1e-12` vs. stacked LU), cross-domain DML / HDFE Conley–Taber / Cox PH Efron &amp; Breslow Lin–Wei (`<= 1e-16` vs R), 0-ULP paired `ResamplingPlan` &amp; `BlockBootstrapPlan`, joint `PosteriorEstimate`, and `EvidenceReport` (`schema_version = 1`).
- **[Adversarial Numerical Boundaries (V1–V18)](docs/verification/adversarial-numerical-boundaries.md):** Frozen-Stage-1 SE collapse, squared-meat underflow/overflow, `1e300`-spike rolling QR &amp; $\mathcal{F}_t$-causal RLS, BCa pole guards, subgroup HAC &amp; Bochner PSD, TOMS 708/Temme `betainc` up to $\nu = 10^{200}$, equilibrated moments/shrinkage, continuous Ridge &amp; $O(p^2)$ Gram CV, explicit-`Par` `so-linalg`, and hot-loop primitives.
- **[Reproducibility Manifest](docs/verification/reproducibility-manifest.md):** Exact `just` / `cargo test` / `pytest` / `Rscript` reproduction commands and verified `--release` benchmark tables.

---

## Capabilities

StatOxide enforces an acyclic **3-tier** architecture across **21 workspace crates** (20 public crates + internal `publish = false` Layer-1 runner `so-bench`) via [`tools/policy.toml`](tools/policy.toml) + [`tools/check_policy.py`](tools/check_policy.py) (`#![forbid(unsafe_code)]` on 20/21 crates; 1 audited PyO3 Arrow C-ABI file in `so-py`), paired with companion **[`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide)**:

```text
Kernel (kernel)  ──▶  Modeling Domains (domain)  ──▶  Surfaces (surface)
   8 crates                   9 crates                  4 workspace crates (statoxide, so-py, so-r2, so-bench)
                                                      + companion R repo (EthanNOV56/r-statoxide)
```

See [Architecture Overview](docs/developer/architecture/overview.md) and ADRs [001](docs/developer/decisions/ADR-001-first-principles-statistical-workspace.md), [002](docs/developer/decisions/ADR-002-r-surface-and-so-r2-compiler.md), [003](docs/developer/decisions/ADR-003-composable-inference.md), [004](docs/developer/decisions/ADR-004-linearspan.md), [005](docs/developer/decisions/ADR-005-typed-weights-and-missing-policy.md), [006](docs/developer/decisions/ADR-006-post-estimation-and-model-tables.md), [007](docs/developer/decisions/ADR-007-fixest-hdfe-glm-and-multi-estimation.md), and [008](docs/developer/decisions/ADR-008-bayes-fisher-walnuts-sparse-laplace.md).

### Tier 1 — Kernel (`kernel`, 8 Crates)

| Crate | Scope | Wave / Track | Status |
| :--- | :--- | :---: | :--- |
| `so-core` | Typed `SoError`/`SoResult`, `MissingPolicy`, typed `Weights` (`WeightKind` + 0-ULP equilibration), pure-Rust zero-dependency bit-frozen RFC-8439 ChaCha8 `SoRng`, zero-copy `ColumnView`/`TableView`, unified inference contracts (`ConfInt`, `HypothesisTest`, `VcovKind`, `FitDiagnostics`, `SummaryTable`, `TabularFit`, `ModelTable`/`etable`) | W1 / A1–A2 | **0.8.0** |
| `so-special` | Pure-Rust `libm`-isolated special functions (gamma/beta/polygamma, TOMS 708/Temme incomplete beta &amp; inverses, `erf`/`erfcx`/normal tails/Wichura AS 241/`ndtri_exp`/Owen's $T$, Bessel, Lambert $W$ &amp; Wright $\omega$, $E_1$/$\operatorname{Ei}$/$\zeta$/Hurwitz $\zeta$/Spence, `xlogy`/`xlog1py`/`log1mexp`/`boxcox`, 3-regime saddlepoint noncentral $\chi^2/t/F$, $_1F_1$/$_2F_1$, Gauss–Kronrod quadrature, Bluestein FFT) | W1 / V11, V17 | **0.8.0** |
| `so-linalg` | Dense &amp; sparse core (`LinearSpan 0.1.6` isolated): explicit-`Par` `ColPivQrSolver`/`SvdSolver`/`CholeskySolver`/`SymEigSolver`/`LuSolver`, `PrevalidatedMat`, `dot_gradual`/`gemv_gradual_into`, `LowRankWoodbury`, `LowRankPlusDiag::with_diag`, 3-phase `SymbolicSparseCholesky`/`SparseCholesky`/`SparseSelInv`, banded SPD, $O(N)$ 2-core XOR peeling &amp; varying-slope HDFE (`HdfeSlopeSpec`), Ogita–Rump–Oishi group summation | W1 / A3–A4 | **0.8.0** |
| [`so-autodiff`](crates/so-autodiff/README.md) | Standalone pure-Rust AD: forward `Dual` &amp; unified `HyperDual`/`Dual2`, static compiled reverse `CompiledGraph` with zero-alloc `EvalWorkspace` &amp; `PrevalidatedMat` fused GLM GEMV, reverse Cholesky pullback, exact $O(\|G\|)$ HVP, Bloom + Powell–Toint sparse Hessian star coloring, zero-alloc `eval_third_dir`, `ComputeBackend` trait | W1 / A4 | **0.8.0** |
| `so-optim` | Brent/Golden 1D solvers, Strong Wolfe/Armijo line search, Nelder–Mead/Powell, BFGS/L-BFGS/L-BFGS-B, Steihaug–Toint Trust-Region Newton-CG, QR-augmented Levenberg–Marquardt, QR-IRLS, Strong-Rules &amp; $O(p^2)$ equilibrated Gram ElasticNet CD, FISTA, Mehrotra IPM LP/Quantile LP/Convex QP, over-relaxed Woodbury-ADMM composite QP (`solve_woodbury_admm_qp`) &amp; dyadic log-barrier QP (`solve_log_barrier_qp`) | W1 / V13 / #16, #18 | **0.8.0** |
| `so-dist` | 55 distributions — 33 continuous, 14 discrete &amp; 8 multivariate/matrix (Hansen Skew-$t$, GED, survival, continuous-limit GEV/GPD, CMP, Wishart/InverseWishart, LKJ Cholesky), exact samplers, 9 unconstrained `Bijector` Jacobians &amp; `so-autodiff` log-density lowering | W1 / V11, V17 | **0.8.0** |
| `so-formula` | Zero-dependency Wilkinson–Rogers + `fixest` HDFE/IV/`fe[z]`/`i()`/`sunab()`/`parse_multi` (`sw`/`csw` + multi-LHS) + `lme4` random-effects formula compiler, R-matching contrasts, clamped B-splines &amp; QR-projected natural cubic splines, `DualDesignEval` exact differentiation, zero-leakage stateful `FormulaEncoding` | W1 / A1–A3 | **0.8.0** |
| [`so-infer`](crates/so-infer/README.md) | Composable 3-paradigm inference kernel (`Sample`, `Rows`, `Estimate`, `UpstreamPullback`, `GeneratedColumn`, `HC0`/`CR0`/`HAC`/`DriscollKraay`, $O(m)$-scratch `ResamplingPlan` &amp; `BlockBootstrapPlan`, `PosteriorDrawPlan`/`PosteriorEstimate`, `EvidenceReport` `schema_version = 1`) + exact-AD `so_infer::post` (`datagrid`, `predictions`, `comparisons`, `slopes`, `hypotheses` + TOST) | ADR-003 / A2 | **0.8.0** |

### Tier 2 — Modeling Domains (`domain`, 9 Crates)

| Crate | Scope | Mature Ecosystem Equivalents | Wave / Track | Status |
| :--- | :--- | :--- | :---: | :--- |
| `so-stats` | Equilibrated descriptive/robust stats (`R1`–`R9`, `quantile_sorted`, `r2_oos`, $S_n$/$Q_n$, Huber), Box–Cox &amp; Yeo–Johnson, entropy, correlation, parametric/normality/GoF/ANOVA &amp; Tukey/Games–Howell/Dunnett, nonparametric/contingency/proportion/TOST tests, Cohen &amp; Fleiss $\kappa$, meta-analysis, 9 multiple-testing + Romano–Wolf, FFT-KDE, pole-guarded BCa &amp; paired `ResamplingPlan`/`BlockBootstrapPlan` producers, A/B experimentation, Conformal Prediction | `SciPy.stats`, `statsmodels`, R `stats`/`boot`, NIST StRD | W2 / A1 | **0.8.0** |
| `so-reg` | Equilibrated `ColPivQR` OLS/WLS/GLS/GLSAR/RLS, Hybrid `RollingOls`, causal Givens-QR `RecursiveLs`, unified HC0–HC4/HAC (finite-sample `n/df_resid` + full-lag Bochner PSD QS)/CGM multi-way cluster/CR2/Wild Cluster Bootstrap, typed `Weights`, `TabularFit`/`SingleIndexPredictor`, `OlsStage`/`LogitStage`, GLM (9 families, exact-AD AME/MEM), GEE, Beta Regression, Discrete/Count/Tobit/Heckman, RLM/MM, IPM QuantReg, `lme4` MixedLM &amp; GLMM, Ridge/ElasticNet/`fit_elastic_net_path`/Debiased Lasso, LOWESS/KernelReg/Reinsch Splines/P-Spline GAM | `statsmodels`, `sandwich`, `lme4`, `glmnet`, R `MASS`/`mgcv`, NIST StRD | W2 / A1–A2 | **0.8.0** |
| `so-panel` | Multi-way weighted HDFE Panel OLS/WLS (`FeOlsModel`, `PreparedFeOls`, `fit_multi`), HDFE GLM/PPML/NegBin (`FeGlmModel`/`FePoissonModel`/`FeNegBinModel` + 2-stage CGZ separation), varying slopes, `FixestMulti` (`sw`/`csw`/`split`/`fsplit` + `etable`), $O(BN)$ FWL `ritest`, RE/FD/Between/Pooled, Hausman &amp; Pesaran CD, Dynamic Panel GMM, equilibrated IV, SUR/3SLS, Fama–MacBeth, Staggered DiD (CS/SA/`sunab`/BJS + HonestDiD), SCM/SDID/ASCM, Sharp/Fuzzy CCT RDD &amp; CJM density test | `linearmodels`, `fixest`/`pyfixest`, R `did`/`rdrobust`/`plm` | W3 / A1–A3 | **0.8.0** |
| `so-tsa` | FFT ACF/CCF, PACF, Yule–Walker/Burg, Schur–Cohn `is_ar_stationary`, `hannan_rissanen_arma`, BDS, ADF/KPSS/PP/DF-GLS/ZA/VR/EG/PO &amp; DOLS/FMOLS/CCR + Andrews HAC, STL/MSTL, $O(n)$ HP/BK/CF/Hamilton &amp; Welch PSD, Durbin–Koopman Kalman filter/smoother/simulation smoother (`NaN`-native), UC/DFM, ARIMA/SARIMAX/Auto-ARIMA/ETS/Theta, VAR/SVAR/Johansen VECM/Local Projections, Markov Switching, GARCH family/DCC-GARCH/RV/BV/BNS/RK, Block/Stationary/Panel Bootstraps, streaming $O(T)$ SPA/MCS, `cscv_overfitting_test` | `statsmodels.tsa`, `arch`, `scipy.signal`, R `forecast`/`vars`/`rugarch` | W3 / #18b | **0.8.0** |
| `so-learners` | 100% pure-Rust zero-FFI `Predictor`/`ProbPredictor`/`RegressorFactory`/`ClassifierFactory` traits &amp; `LearnerSpec`; weighted SVD Ridge, ElasticNet CV, Penalized Logit, Spline GAM; `ArborSum 0.3.0`-backed CART, Breiman &amp; Honest RF, GRF (`GrfRegressionForest`, `GrfQuantileForest`, `GrfCausalForest`, `GrfIvForest` + BLB SEs), and 256-bin Histogram GBDT | `LightGBM`, R `grf`, `scikit-learn`, `glmnet` | W4 / ADR-004 | **0.8.0** |
| `so-causal` | `CausalGraph` ADMG, DOT parser, Bayes-Ball $m$-separation, complete Shpitser–Pearl `ID` + Hedge certificates, 5 Rayon-parallel refuters, E-Value, Cinelli–Hazlett &amp; DML sensitivity bounds; Matching/IPW/AIPW/TMLE &amp; Crump overlap; DoubleML (PLR/PLIV/IRM/IIVM/DiD/DiD-CS/SSM/APO + cluster-fold `so-infer` bridges &amp; Multiplier Bootstrap); EconML CATE (`LinearDml`, `SparseLinearDml`, `NonParamDml`, `CausalForestDml`, `DrLearner`, `RLearner`, S/T/X-Learners); BLP/GATES/Qini/AUTOC &amp; exact depth-2 `PolicyTree` | `DoWhy`, `DoubleML`, `EconML`, R `grf`/`sensemakr`/`policytree` | W4 / P6C | **0.8.0** |
| `so-survival` | Log-space Kaplan–Meier, Nelson–Aalen, Fleming–Harrington, stratified $K$-sample weighted Log-Rank &amp; Trend test; Cox PH (Breslow, Efron, Exact DP ties, strata, penalized, Lin–Wei cluster SEs + `so-infer` &amp; `SingleIndexPredictor` bridges, `cox_zph_test`) &amp; Andersen–Gill `CoxTimeVarying`; right/left/interval-censored AFT (6 families) &amp; Royston–Parmar splines; Aalen–Johansen CIF &amp; Fine–Gray competing risks; Fenwick Harrell C-index, Uno C-index, IPCW Brier/IBS &amp; time-dependent AUC | `lifelines`, R `survival`/`flexsurv`/`cmprsk` | W5 / A1–A2 | **0.8.0** |
| `so-multivar` | Exact SVD PCA (`PcaConfig`), Randomized PCA, PPCA, Sparse PCA, FastICA, NIPALS PLS1/PLS2, ML/MinRes EFA, regularized CCA; `lavaan`-syntax SEM with RAM analytic gradients/Jacobians, Satorra–Bentler robust SEs &amp; Modification Indices; Hotelling $T^2$, MANOVA, Box's $M$, Mardia &amp; Henze–Zirkler, LDA/QDA, parallel GMM-EM, equilibrated `ledoit_wolf_cov`/`oas_cov`, dual-Gram `ledoit_wolf_cov_low_rank`, `ledoit_wolf_cov_pairwise_nan`, `ewma_cov` &amp; Graphical Lasso; Elliptical/Archimedean/Vine Copulas; EVT (GEV/GPD/return levels/MRL/Hill/Pickands) | `lavaan`, `scikit-learn`, `scipy`, R `MASS`/`VineCopula` | W5 / A1 | **0.8.0** |
| `so-bayes` | Pure-Rust PPL (`ModelBuilder` &rarr; 3-tape `CompiledBayesModel` + `BayesFormulaModel` 6 families/NCP); dynamic multinomial NUTS (`FisherDiag` default + `LowRank` mass matrices), `sample_walnuts`, `sample_mclmc`, HMC, Slice, adaptive MH &amp; SMC ($\ln Z$); ADVI, Pathfinder, dense &amp; TMB sparse marginal Laplace (`eval_marginal_laplace`/`fit_marginal_laplace`); `InferenceData::posterior_estimate`, ArviZ-grade diagnostics (PSIS-LOO/WAIC/Stacking/BF/PPC) + `sbc_check`/`loo_pit`/`ess_adjusted_bh_test` | `PyMC`, `nutpie`, `ArviZ`, TMB, Stan | W5 / A4 | **0.8.0** |

### Tier 3 — Surfaces (`surface`, 4 Workspace Crates + Companion R Repository)

| Crate / Surface | Scope | Wave / Track | Status |
| :--- | :--- | :---: | :--- |
| [`statoxide`](crates/statoxide/README.md) | Pure-Rust umbrella crate with granular Cargo features (`full`, `kernel`, `domain`, and per-crate flags) exposing all 17 kernel &amp; domain crates (**1,110** curated `prelude` symbols) | W1–W5 / A1–A4 | **0.8.0** |
| [`so-py`](py-statoxide/README.md) (`crates/so-py/`, `py-statoxide/`) | Independent thin PyO3 `abi3-py311` facade exposing **16** native submodules (incl. **`statoxide.post`**) + `statoxide.bayes_dsl.Model` (**679/679** `.pyi` Symbol Oracles, **685** API symbols, `0` Tier-A parity gaps), frozen rich handles, borrowed NumPy &amp; Arrow PyCapsule (`to_arviz()`), Python `NuisanceLearner` callback bridge, and AST-verified `.pyi` stubs (`py.typed`) | W1–W5 / A1–A4 | **0.8.0** |
| [`so-r2`](crates/so-r2/README.md) (`crates/so-r2/`) | Independent `#![forbid(unsafe_code)]`, zero-C-dep (`no_build_rs`) pure-Rust R-to-Rust compiler (`cargo install so-r2`): sandboxed `Rscript` tracing, Typed Statistical IR, automatic `so-autodiff` gradient synthesis (`ReverseGraph` + `ForwardDual`), opt-in `--infer-adapter` / `--infer-obs-param` bridge, panic-free Rust codegen &amp; R-oracle parity tests (**26/26** tests) | ADR-002 / P5A | **0.8.0** |
| `so-bench` (`crates/so-bench/`, internal `publish = false`) | Unified `#![forbid(unsafe_code)]` pure-Rust Layer-1 benchmark binary covering all **17/17** kernel &amp; domain crates (**161** registered cases, **11/11** dual-layout `RowMajor`/`ColMajor` matrix suites in `crates/so-bench/src/suites/*.rs`), paired with top-level **17** Python rival suites &amp; locked Python `3.12.12` `uv` oracle environment (`benches/`) | Benchmarks / CI | **Internal (`0.8.0`)** |
| [`r-statoxide`](https://github.com/EthanNOV56/r-statoxide) | Companion native R package (`savvy` + `{nanoarrow}`, zero-copy column-major matrices &amp; explicit `NA` validation, `so-formula` single truth; **0** Tier-A parity gaps across `672` exports in companion `0.8.0` tree with `4,501` `testthat` tests; `0.5.0` published on R-universe with `1,580` tests; `R CMD check` `0/0/0`) | ADR-002 / ADR-003 | **0.5.0** on R-universe |

---

## Build &amp; Verify Workspace

### Prerequisites

- **Rust** stable toolchain (edition 2024)
- **[`just`](https://github.com/casey/just)** (`cargo install just`) — cross-platform task runner (Linux, macOS, Windows)
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (for `so-py` builds, policy verification, static docs site generation, and Python/oracle test suites)
- **R** (`Rscript`, optional — used by `so-r2` live-R triangulation/tracing tests and live R oracle checks)

### Local Build &amp; Verification Gates

```bash
git clone https://github.com/EthanNOV56/StatOxide.git
cd StatOxide

# Sync Python dev environment (maturin, pytest, ruff) and isolated Python 3.12 oracle/rival env (`benches/`)
just sync
just sync-oracles

# Run all static checks (fmt, clippy + ruff, cargo-deny, 3-tier architecture policy, cargo check)
just check
just doc-check
just docs-site

# Run Rust workspace tests, build `--release` `so-py`, and run Python + live oracle tests
just test-rust
just build
just test-py
just oracle
```

All recipes in [justfile](justfile) default to `CARGO_BUILD_JOBS=4` and `RAYON_NUM_THREADS=4`. Run `just --list` for the full recipe list (`just policy`, `just deny`, `just doc-check`, `just docs-site`, `just test-crate <name>`, `just bench`) and see [AGENTS.md](AGENTS.md) for engineering invariants and resource budgets.

---

## Documentation

- **[Documentation Site](https://statoxide.ethannov56.dev)** &bull; **[Documentation Hub](docs/README.md)** — Central entry point for users and contributors
- **[Public Verification Corpus (V1–V18)](docs/verification/README.md)** — Cross-ecosystem parity, composable inference &amp; resampling proofs, adversarial numerical boundaries, and reproducibility manifest
- **[User Guide](docs/user-guide/README.md)** — Practical Rust, Python, R (`r-statoxide`), and `so-r2` recipes across the kernel (including `so-infer`) and all 9 modeling domains, Cargo features, API conventions, and Arrow PyCapsule / NumPy / `{nanoarrow}` zero-copy interop
- **[Standalone `so-autodiff` Guide](crates/so-autodiff/README.md)** — Pure-Rust `Dual`/`HyperDual`, static compiled `CompiledGraph`, reverse Cholesky pullback, and Forward-over-Reverse HVP
- **[Developer Documentation](docs/developer/README.md)**
  - [Architecture Overview](docs/developer/architecture/overview.md) — 3-tier 21-crate DAG + companion `r-statoxide` repo, columnar memory model, numerical &amp; AD architecture
  - [Verification &amp; Oracle Parity Framework](docs/developer/architecture/verification-and-oracles.md) — Authoritative oracles, 3-way `so-r2` R triangulation, tolerances, benchmarks, and policy gates
  - [ADR Index](docs/developer/decisions/README.md) &bull; [ADR-001](docs/developer/decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [ADR-002](docs/developer/decisions/ADR-002-r-surface-and-so-r2-compiler.md) &bull; [ADR-003](docs/developer/decisions/ADR-003-composable-inference.md) &bull; [ADR-004](docs/developer/decisions/ADR-004-linearspan.md) &bull; [ADR-005](docs/developer/decisions/ADR-005-typed-weights-and-missing-policy.md) &bull; [ADR-006](docs/developer/decisions/ADR-006-post-estimation-and-model-tables.md) &bull; [ADR-007](docs/developer/decisions/ADR-007-fixest-hdfe-glm-and-multi-estimation.md) &bull; [ADR-008](docs/developer/decisions/ADR-008-bayes-fisher-walnuts-sparse-laplace.md)
  - [Crate Specifications](docs/developer/specifications/README.md) — Caller-first API contracts for all kernel &amp; domain crates (including [so-infer](docs/developer/specifications/kernel/so-infer.md)) plus [so-r2](docs/developer/specifications/surface/so-r2.md) and [r-statoxide](docs/developer/specifications/surface/r-statoxide.md) surface specs
  - [Algorithm Design Notes](docs/developer/algorithms/README.md) — Mathematical derivations &amp; numerical stability analyses across all kernel and domain topic notes
- **[Changelog](CHANGELOG.md)** — Release notes through `0.8.0`
- **[Engineering Guidelines](AGENTS.md)** — Repository red lines, lint ratchet, and verification commands

---

## License

StatOxide is dual-licensed under **MIT OR Apache-2.0**. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE) for details.
