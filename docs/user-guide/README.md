# StatOxide User Guide

Welcome to the **StatOxide User Guide** (published **`0.6.0`** on crates.io &amp; PyPI; development branch targeting the next release; [`https://statoxide.ethannov56.dev`](https://statoxide.ethannov56.dev)). StatOxide serves Rust, Python, and R practitioners plus statistical algorithm contributors from a single pure-Rust numerical stack:

- **Rust practitioners** consuming the pure-Rust `statoxide` umbrella crate directly (**875** curated `prelude` symbols across all 17 kernel &amp; domain crates, including composable `so-infer`).
- **Python practitioners** consuming the thin `abi3-py311` facade (`import statoxide as so`; **15** native submodules including **`so.infer`** + `statoxide.bayes_dsl.Model`, **561** exported public symbols) with borrowed dense NumPy buffers, Arrow PyCapsule ingestion (Polars, PyArrow, Pandas), GIL-free multithreaded Rust execution, and optional scikit-learn nuisance estimator callbacks.
- **R practitioners** consuming the companion native R package **[`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide)** (`savvy` + `{nanoarrow}`; **15/15** locked domains including **`so$infer`**, **135** exports, **168** `so$` bindings, **49** user S3 methods, **1,580** `testthat` tests, `R CMD check` `0/0/0`) with zero-copy column-major R matrix borrowing, explicit R `NA` validation, single-truth `so-formula`, base S3/`{broom}` methods, and the locked `so$` namespace.
- **Statistical contributors** running **`so-r2`** (`cargo install so-r2`) to trace unmodified R reference estimators, synthesize exact `so-autodiff` analytical gradients (`ReverseGraph` + `ForwardDual`), optionally emit `--infer-adapter` wrappers, and generate panic-free StatOxide Rust modules with standalone R-oracle parity tests.

---

## 1. Installation & Feature Selection

### Rust (`statoxide`)

Install directly from crates.io:

```bash
cargo add statoxide
```

Or select granular Cargo features in your `Cargo.toml` so your application compiles only the crates it needs (`so-core` is always included):

```toml
# Default: enables `full` (all 8 kernel crates + all 9 domain crates)
statoxide = "0.6.0"

# Granular domains only:
statoxide = { version = "0.6.0", default-features = false, features = ["reg", "panel", "causal"] }

# Or track the main repository directly:
statoxide = { git = "https://github.com/EthanNOV56/StatOxide.git" }
```

Available Cargo features in `crates/statoxide/Cargo.toml`:

| Feature Group | Feature Flags | Re-exported Modules |
| :--- | :--- | :--- |
| **Umbrella** | `full` *(default)*, `kernel`, `domain` | All kernel &amp; domain crates + curated `statoxide::prelude::*` symbols |
| **Kernel** | `special`, `linalg`, `autodiff`, `optim`, `dist`, `formula`, `infer` | `statoxide::{core, special, linalg, autodiff, optim, dist, formula, infer}` |
| **Domains** | `stats`, `reg`, `panel`, `tsa`, `learners`, `causal`, `survival`, `multivar`, `bayes` | `statoxide::{stats, reg, panel, tsa, learners, causal, survival, multivar, bayes}` |

### Python (`statoxide`)

`statoxide` ships as a single `abi3-py311` wheel compatible with Python 3.11+ with **zero mandatory Python runtime dependencies**:

```bash
pip install statoxide
# or with uv:
uv add statoxide
```

To build from source for development or local oracle verification:

```bash
git clone https://github.com/EthanNOV56/StatOxide.git
cd StatOxide

# Sync Python dev environment (`uv` + `maturin`) and build `--release` extension
just sync
just build
```

Optional extras in `py-statoxide/pyproject.toml` (for DataFrame interop and live oracle verification):
- `--extra oracles` (`numpy`, `scipy`, `statsmodels`, `linearmodels`, `arch`, `lifelines`, `pandas`, `polars`, `pyarrow`, `scikit-learn`)
- `--extra causal-oracles` (`doubleml`, `econml`, `dowhy`)
- `--extra bayes-oracles` (`pymc`, `arviz`)

All **15** native submodules are re-exported on `import statoxide as so`:
`special`, `dist`, `linalg`, `formula`, `optim`, `infer`, `stats`, `reg`, `panel`, `tsa`, `learners`, `causal`, `survival`, `multivar`, `bayes` — plus the ergonomic Bayesian context manager `so.bayes_dsl.Model` (`from statoxide.bayes_dsl import Model`).

### R ([`r-statoxide`](https://github.com/EthanNOV56/r-statoxide))

Install prebuilt binaries from StatOxide's R-universe channel (no local Rust toolchain required; set `Sys.setenv(LIBSTATOXIDE_BUILD = "true")` for an explicit Cargo source build):

```r
install.packages(
  "statoxide",
  repos = c("https://ethannov56.r-universe.dev", "https://cloud.r-project.org")
)
```

`r-statoxide` exposes all **15** domains via both idiomatic top-level `so_*()` functions (**135** exports returning typed S3 objects with **49** user S3 methods including `summary`, `coef`, `vcov`, `confint`, `predict`, `residuals`, `fitted`, `logLik`, `nobs`, `Ops`, `so_tidy`, `so_glance`) and the locked 15-module `so$<module>$<fn>()` namespace (**168** domain bindings across `so$special` through `so$bayes`).

### `so-r2` Contributor Compiler

Install the pure-Rust R-to-Rust compiler CLI (`#![forbid(unsafe_code)]`, zero C/C++ dependencies, never links `libR`):

```bash
cargo install so-r2
```

---

## 2. Zero-Copy Data Interoperability

StatOxide deliberately avoids shipping a toy DataFrame.

### LinearSpan migration

The development branch after `0.6.0` uses [LinearSpan](https://github.com/EthanNOV56/LinearSpan) `0.1.4` for dense, sparse, and banded linear algebra (replacing `faer` from `0.4.0`–`0.6.0`). Continue importing
matrix and solver types through `so_linalg`, `statoxide::linalg`, or `statoxide::prelude`. The matrix
types are re-exports, so code that calls their methods directly uses the
LinearSpan API. The Rust changes below also affect generated code. Regenerate
Rust with the matching version of `so-r2`.

| Operation | Development API |
| --- | --- |
| Borrow a matrix | `mat_ref_row_major(data, m, n)?` or `mat_ref_col_major(data, m, n)?` |
| Copy a borrowed matrix | `view.to_owned_mat()` |
| Get a column vector’s length | `col.len()` |
| Multiply matrices or form a Gram matrix | `mat_mul(a, b)?`, `mat_mul_t(a, b)?` for $AB^\top$, or `gram_xtx(a)?` |
| Reuse a product buffer | `let mut ws = ProductWorkspace::default();` then `ws.mul_into(beta, out.as_mut(), alpha, a, b)?` or `ws.weighted_into(&mut out, x, weights)?` |
| Update a vector in place | `mat_vec_update(beta, &mut out, alpha, a, x)?` computes $\beta\,out + \alpha A x$ |
| Multiply by a transposed view | `mat_mul(a.transpose(), b)?` or `mat_vec_mul(a.transpose(), x)?` |
| Compute probabilistic PCA covariance or structural VAR impulse responses | `ppca.covariance()?` or `svar.irf(steps)?` |
| Compute products or matrix norms | `outer_product(a, b)?`, `kronecker(a, b)?` or `frobenius_norm(a)?` |
| Solve or inspect a factor | `chol.inverse()?`, `qr.hat_diag()?`, `svd.rank(None)?`, `svd.pinv(None)?` |
| Reconstruct a PSD matrix | `eig.nearest_psd(floor)?` or `eig.sqrt_psd()?` |
| Convert CSC to dense | `sparse.to_dense()?` |
| Sum observations by integer group code | Allocate `let mut scratch = vec![so_linalg::NeumaierSum::new(); out.len()];` once, then call `so_linalg::group_sum_slice_coded_into(values, codes, &mut out, &mut scratch)?` |
| Solve a scaled regression | `ColPivQrSolver::factor_equilibrated(x)?.solve_ls(y)?` returns coefficients in the original units |
| Select parallelism | `Par::Seq`, `Par::Auto` or `Par::Threads(n)` with Rayon enabled |
| Use `MultivariateDist` | `dist.sample(&mut rng)?` and `dist.cov()?`. A successful `None` means the covariance is unavailable. |

The `sample_mat` methods on `Wishart`, `InverseWishart`, `MatrixNormal` and `LkjCorr` also
return `SoResult`. Use `?` to propagate a failed matrix operation.

For example, use a borrowed row-major design to fit a line and check the
sum of its leverages against its rank.

```rust
use so_linalg::{ColPivQrSolver, col_ref_from_slice, mat_ref_row_major};

fn main() -> so_core::SoResult<()> {
    let x = mat_ref_row_major(&[1., 0., 1., 1., 1., 2.], 3, 2)?;
    let qr = ColPivQrSolver::factor(x, None)?;
    let beta = qr.solve_ls(col_ref_from_slice(&[1., 3., 5.]))?;
    assert!((beta[1] - 2.0).abs() < 1e-12);
    assert!((qr.hat_diag()?.iter().sum::<f64>() - qr.rank() as f64).abs() < 1e-12);
    Ok(())
}
```

### Rust (`ColumnView` / `TableView` / `Mat`)
Construct lightweight zero-copy views (`ColumnView`, `TableView`) over slices or owned columnar `Table` structs, or pass dense LinearSpan-backed `Mat` / `MatRef` matrices directly:

```rust
use statoxide::prelude::*;

let table = Table::from_columns([
    ("y", OwnedColumn::F64(vec![1.2, 2.5, 3.8, 5.1, 6.4])),
    ("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0])),
    ("grp", OwnedColumn::from_strings(&["a", "b", "a", "b", "a"])),
])?;
let dm = Formula::parse("y ~ x + grp")?.materialize(&table.as_view(), MissingPolicy::Raise)?;
```

### Python (NumPy + Arrow PyCapsule: Polars, PyArrow, Pandas)
Every formula-aware entry point (`so.formula.materialize_formula`, `so.formula.fit_formula`, `so.reg.fit_ols_formula`, `so.reg.fit_glm_formula`, `so.panel.fit_fe_ols_formula`, `so.panel.fit_iv_formula`, `so.survival.fit_cox_ph_formula`) and `so.ingest_table_summary` accepts any of the following **without converting through Pandas**:

- **Polars** `DataFrame` / `LazyFrame` (via `__arrow_c_stream__`)
- **PyArrow** `Table` / `RecordBatch` (including multi-chunk arrays, slices, and `string_view`)
- **Pandas** `DataFrame` (including `Categorical` and nullable Arrow/NumPy columns)
- **`dict[str, array]`** mapping column names to 1D NumPy arrays or Python lists

```python
import polars as pl
import pyarrow as pa
import statoxide as so

pl_df = pl.DataFrame({"y": [2.1, 4.0, 5.9, 8.2], "x": [1.0, 2.0, 3.0, 4.0], "g": ["a", "b", "a", "b"]})
pa_tbl = pa.table(pl_df.to_dict(as_series=False))

# Identical zero-copy Arrow PyCapsule ingestion
fit_pl = so.reg.fit_ols_formula("y ~ x + g", pl_df, vcov_kind="hc3")
fit_pa = so.reg.fit_ols_formula("y ~ x + g", pa_tbl, vcov_kind="hc3")
```

---

## 3. API Conventions

> [!IMPORTANT]
> **Two key conventions to keep in mind across StatOxide modules:**
>
> 1. **Positional Argument Order (`(x, y)` vs. `(y, x)` / `(y, d, x)`):**
>    - **`reg`, `learners`, `multivar`, `bayes` presets** follow ML / design-matrix-first order **`(x, y)`** (e.g., `so.reg.fit_ols(X, y)`, `so.reg.fit_glm(X, y, ...)`, `so.learners.fit_hist_gbdt_regressor(X, y, ...)`, `so.multivar.fit_pls(X, Y, ...)`, `so.bayes.bayesian_linear_regression(X, y, ...)`).
>    - **`panel`, `causal`, and `tsa` cointegration** follow econometric outcome-first order **`(y, x)`** or **`(y, d, x)`** (e.g., `so.panel.fit_fe_ols(y, X, fe_groups=...)`, `so.panel.fit_iv(y, x_endog, z_excl, x_exog=...)`, `so.causal.fit_dml_plr(y, d, X, ...)`, `so.tsa.engle_granger_test(y, x)`, `so.tsa.phillips_ouliaris_test(y, x)`, `so.tsa.fit_dols(y, x)`).
> 2. **Survival Concordance & AUC Score Sign Convention:**
>    - **`so.survival.concordance_index(time, event, predicted_scores)`** (and `concordance_index_details`) follows the **`lifelines` survival-score convention**: **higher `predicted_scores` indicate longer predicted survival** (e.g., predicted median survival time or `-eta` from a Cox PH linear predictor `eta = X @ coef`).
>    - **`so.survival.uno_c_index(...)`** and **`so.survival.time_dependent_auc(...)`** follow the **hazard/risk-score convention**: **higher values indicate higher risk / earlier events** (e.g., `+eta = X @ coef` from Cox PH).

---

## 4. Kernel Recipes (`special`, `dist`, `linalg`, `formula`, `optim`, `infer`)

All six exposed numerical kernel submodules are directly accessible across Rust (`statoxide::{special, dist, linalg, formula, optim, infer}`), Python (`so.{special, dist, linalg, formula, optim, infer}`), and R (`so${special, dist, linalg, formula, optim, infer}`).

### 4.1 Special Functions, Quadrature & Bluestein FFT (`special`)

```python
import math
import numpy as np
import statoxide as so

# Scalar or vectorized zero-copy special functions (tail-accurate down to 1e-300)
z = np.array([-40.0, -5.0, 0.0, 2.5])
log_p = so.special.log_ndtr(z)                        # log Phi(z) without underflow
z_back = so.special.ndtri_exp(log_p)                  # exact inverse of log_ndtr
w = so.special.wright_omega(np.array([-2.0, 0.0, 3.0]))
bc = so.special.boxcox(np.array([1.0, 2.0, 5.0]), 0.5)

# Quadrature rules & adaptive Gauss-Kronrod G7-K15
nodes, weights = so.special.gauss_legendre_nodes_weights(16)
integral, err = so.special.quad_adaptive(lambda t: math.exp(-t * t), 0.0, 1.0, tol=1e-12)

# Arbitrary-length Bluestein FFT (works for prime lengths too) & O(n log n) autocovariance
signal = np.sin(np.linspace(0.0, 4.0 * np.pi, 101))
spectrum = so.special.rfft(signal)
acov = so.special.autocovariance_fft(signal)
```

### 4.2 Probability Distributions & Unconstrained Bijectors (`dist`)

`so.dist` exposes **55** distributions (33 continuous, 14 discrete, 8 multivariate/matrix-variate) with tail-preserving CDF/SF/PPF/ISF, deterministic samplers, and **9** unconstrained `Bijector` transforms with exact log-determinant Jacobians:

```python
import numpy as np
import statoxide as so

# Evaluate any continuous, discrete, or multivariate distribution
st = so.dist.eval_continuous("hansen_skew_t", {"nu": 6.0, "lambda": -0.25}, x=[-2.0, 0.0, 2.0], probs=[0.05, 0.95])
nb = so.dist.eval_discrete("negbin", {"r": 3.0, "p": 0.4}, k=[0, 2, 5], probs=[0.5, 0.9])
mvn = so.dist.eval_multivariate("mvn", {"mean": [0.0, 1.0], "cov": [[1.0, 0.3], [0.3, 2.0]]}, x=[0.2, 0.8])

# Deterministic exact sampling
draws_gamma = so.dist.sample_continuous("gamma", {"shape": 2.5, "rate": 1.2}, n_samples=1000, seed=42)
draws_dir = so.dist.sample_multivariate("dirichlet", {"alpha": [1.0, 2.0, 3.0]}, n_samples=500, seed=42)

# Unconstrained Bijectors (identity, exp, lower_bound, upper_bound, interval, simplex, ordered, cholesky_corr, lower_cholesky_pos_diag)
bij = so.dist.bijector_forward("simplex", np.array([0.4, -0.2]))
probs, log_det_jac = bij["constrained"], bij["log_det_jacobian"]
z_recovered = so.dist.bijector_inverse("simplex", probs)
```

### 4.3 Dense/Sparse Linear Algebra & Multi-Way HDFE (`linalg`)

```python
import numpy as np
import statoxide as so

A = np.array([[4.0, 1.0], [1.0, 3.0]])
b = np.array([1.0, 2.0])
x_chol = so.linalg.cholesky_solve(A, b)

# Rank-revealing column-pivoted QR least squares & thin SVD
X_des = np.column_stack([np.ones(50), np.linspace(0.0, 1.0, 50)])
y_vec = 1.5 + 2.0 * X_des[:, 1]
qr_res = so.linalg.col_piv_qr_ls(X_des, y_vec)        # coef, rank, hat_diag, resid
svd_res = so.linalg.svd(X_des)                        # u, s, vt

# Discrete Lyapunov equation X = F X F' + Q (state-space stationary covariance)
F = np.array([[0.7, 0.1], [0.0, 0.5]])
Q = np.eye(2)
P_inf = so.linalg.solve_discrete_lyapunov(F, Q)

# Exact AMD-ordered sparse CSC Cholesky (3x3 tridiagonal SPD matrix)
col_ptr = np.array([0, 2, 5, 7], dtype=np.int64)
row_idx = np.array([0, 1, 0, 1, 2, 1, 2], dtype=np.int64)
values = np.array([4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0])
x_sp = so.linalg.sparse_csc_solve_spd_cholesky(3, 3, col_ptr, row_idx, values, np.array([1.0, 2.0, 3.0]))

# Multi-way weighted HDFE demeaning with singleton pruning & CG acceleration
firm = np.repeat(np.arange(10), 5)
year = np.tile(np.arange(5), 10)
hdfe = so.linalg.hdfe_demean(X_des[:, 1:], [firm, year], drop_singletons=True)
```

### 4.4 Stateful Formulas, Splines & Contrasts (`formula`)

```python
import numpy as np
import polars as pl
import statoxide as so

train_df = pl.DataFrame({
    "y": [1.1, 2.4, 3.8, 5.0, 6.3, 7.5],
    "x": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    "region": ["north", "south", "east", "north", "south", "east"],
})
test_df = pl.DataFrame({"x": [0.15, 0.75], "region": ["south", "north"]})

# Zero-leakage stateful FormulaEncoding: freezes knots, means/SDs, and contrast levels
enc = so.formula.FormulaEncoding.fit("y ~ scale(x) + ns(x, 3) + C(region, Sum)", train_df)
test_dm = enc.transform(test_df)

# Standalone stateful splines & R-matching contrast matrices
ns = so.formula.NaturalSplineBasis.fit(np.linspace(0.0, 10.0, 100), df=4)
basis_new = ns.eval(np.array([1.5, 5.0, 8.5]))
contr = so.formula.contrast_matrix("helmert", n_levels=4)
```

### 4.5 Continuous, Proximal & Interior-Point Optimization (`optim`)

```python
import numpy as np
import statoxide as so

# 1D Brent root finding
root = so.optim.brent_root(lambda x: x**3 - 2.0 * x - 5.0, 2.0, 3.0)

# Box-constrained L-BFGS-B
res_box = so.optim.minimize_lbfgs_b(
    lambda x: (x[0] - 2.0) ** 2 + (x[1] + 1.0) ** 2,
    x0=np.array([0.0, 0.0]),
    lower=np.array([0.0, -0.5]),
    upper=np.array([1.5, 5.0]),
)

# Exact second-order Trust-Region Newton-CG (objective + gradient + Hessian-vector product)
res_tr = so.optim.minimize_trust_region_ncg(
    func=lambda x: 0.5 * (3.0 * x[0] ** 2 + 2.0 * x[1] ** 2) - x[0] - 2.0 * x[1],
    grad=lambda x: np.array([3.0 * x[0] - 1.0, 2.0 * x[1] - 2.0]),
    hvp=lambda x, v: np.array([3.0 * v[0], 2.0 * v[1]]),
    x0=np.array([5.0, -5.0]),
)

# QR-augmented Levenberg-Marquardt nonlinear least squares
t_grid = np.linspace(0.0, 3.0, 30)
y_decay = 2.5 * np.exp(-0.8 * t_grid)
res_lm = so.optim.minimize_levenberg_marquardt(
    residuals=lambda p: p[0] * np.exp(-p[1] * t_grid) - y_decay,
    x0=np.array([1.0, 0.2]),
)

# Mehrotra Interior-Point LP & Convex QP (simplex projection / portfolio / synthetic control)
lp = so.optim.solve_lp(c=np.array([-1.0, -2.0, 0.0]), a=np.array([[1.0, 1.0, 1.0]]), b=np.array([4.0]))
qp = so.optim.solve_qp(
    h=np.diag([2.0, 4.0]),
    c=np.array([-2.0, -6.0]),
    a_eq=np.array([[1.0, 1.0]]),
    b_eq=np.array([1.0]),
    g_ineq=-np.eye(2),
    h_ineq=np.zeros(2),
)

# Tibshirani Strong-Rules ElasticNet coordinate-descent regularization path
rng = np.random.default_rng(42)
X_en = rng.normal(size=(100, 10))
y_en = 2.0 * X_en[:, 0] - 1.5 * X_en[:, 1] + rng.normal(scale=0.5, size=100)
lam_max = so.optim.compute_lambda_max(X_en, y_en, alpha=0.5)
path = so.optim.solve_elastic_net_path(X_en, y_en, lambdas=np.geomspace(lam_max, lam_max * 0.01, 20), alpha=0.5)
```

### 4.6 Composable Three-Paradigm Inference (`infer`)

`so-infer` unifies **first-order influence-function propagation** (single-stage, multi-stage `UpstreamPullback` for `OlsStage`/`LogitStage`/external plugins, streaming `infer_contrasts`/`infer_coefs`, and `HC0`/`CR0`/`HAC`/`DriscollKraay` without refitting), **$O(m)$-scratch paired nonparametric resampling** (`ResamplingPlan`, pole-guarded BCa with centered `jackknife_deltas`), and **joint Bayesian posterior pairing** (`PosteriorDrawPlan`, `PosteriorEstimate`) behind one machine-readable `EvidenceReport` (`schema_version = 1`).

**Rust (`statoxide::infer`):**
```rust
use statoxide::prelude::*;

let sample = Sample::new(&unit_ids, Some(&cluster_ids))?.with_time_axis(&timestamps)?;
let rows = sample.rows();
let a = OlsModel::estimate_formula(&rows, &table.as_view(), "y7 ~ t", "t")?;
let b = OlsModel::estimate_formula(&rows, &table.as_view(), "y30 ~ t", "t")?;
let ctrl_rows = rows.filter(&is_control)?;
let m = mean_estimate(&ctrl_rows, &late_control)?;

let lift = b.try_sub(&a)?.try_div(&m)?;
let hc0 = lift.infer(&InferenceRequest::new(InferenceVcov::Hc0))?;
let cr0 = lift.infer(&InferenceRequest::new(InferenceVcov::Cr0))?;
let hac = lift.infer(&InferenceRequest::new(InferenceVcov::Hac(HacSpec::newey_west(3))))?;
let report = lift.evidence(&InferenceRequest::new(InferenceVcov::Cr0))?;

// Paired O(m)-scratch cross-domain bootstrap sharing one nominal ResamplingPlan
let plan = ResamplingPlan::new(&rows, ResamplingScheme::IidUnits, 1000, 42)?;
let b_slope = OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y30, &plan)?.component(1)?;
let b_mean = bootstrap_mean_with_plan(&plan, &y30)?;
let b_ci = b_slope.try_div(&b_mean)?.ci(BootstrapCiMethod::Bca, 0.95)?;
```

**Python (`statoxide.infer`):**
```python
import statoxide as so

# df may be a Polars DataFrame, PyArrow Table, Pandas DataFrame, or dict[str, array]
s = so.infer.sample(df, unit="id", cluster="site", time="day")
a = s.ols("y7 ~ t", term="t")
b = s.ols("y30 ~ t", term="t")
m = s.mean("late", where="control")

lift = (b - a) / m
hc0 = lift.infer(vcov="hc0")                                # raw HC0 normal inference (no refit)
cr0 = lift.infer(vcov="cr0")                                # uncorrected one-way CR0 (no refit)
hac = lift.infer(vcov="hac", kernel="bartlett", lags=3)     # Bartlett HAC on calendar time axis
ev = lift.evidence(vcov="cr0")                              # schema_version == 1 audit dict

# Multi-stage Logit counterfactuals + paired ResamplingPlan BCa + joint PosteriorEstimate
stage = s.fit_logit("converted ~ t + x")
rd = stage.predict_table(s, data=df_t1).mean() - stage.predict_table(s, data=df_t0).mean()
plan = s.resampling_plan("iid", n_replicates=1000, seed=42)
boot_ratio = plan.ols("y30 ~ t", term="t") / plan.mean("late", where="control")
ci = boot_ratio.ci(method="bca", conf_level=0.95)
```

**R (`so$infer` &amp; `so_infer_*()`):**
```r
library(statoxide)

s <- so$infer$sample(df, unit = "id", cluster = "site")
a <- so$infer$ols(s, y7 ~ t, term = "t")
b <- so$infer$ols(s, y30 ~ t, term = "t")
m <- so$infer$mean(s, "late", where = "control")

lift <- (b - a) / m
hc0 <- so$infer$infer(lift, vcov = "hc0")
cr0 <- so$infer$infer(lift, vcov = "cr0")
audit <- so$infer$explain(lift, vcov = "cr0")
```

> [!IMPORTANT]
> **Scope, Statistical Assumptions &amp; Limitations (`so-infer`):**
> 1. **Explicit variance design:** `Estimate::infer` always requires an explicit `vcov` (`"hc0"`, `"cr0"`, `"hac"`, or `"driscoll_kraay"`). First-order intervals are pointwise two-sided asymptotic normal with zero unannounced finite-sample adjustments; every `EvidenceReport` separates runtime-verified checks (`verified_checks`) from untestable sampling/identification assumptions (`unverified_assumptions`).
> 2. **Nominal identity across all three paradigms:** `Sample`, `ResamplingPlan`, and `PosteriorDrawPlan` enforce private `Arc::ptr_eq` identity so independently created objects—even with identical `seed = 42`—cannot be accidentally paired.
> 3. **Missingness &amp; strict boundary checks:** `so-infer` enforces `MissingPolicy::Raise` on selected rows of referenced columns, explicitly rejects `MaskedArray` / ragged lists / boolean-as-numeric coercions, guards `QuadraticSpectral` Bochner PSD and small-argument cancellation, and pads filtered `where` subgroups along calendar time axes before HAC lag accumulation.
> 4. **Typed non-regular outcomes &amp; numerical diagnostics:** Exact cancellation returns `status = "degenerate"`; zero-straddling random denominators return `status = "unstable_denominator"` (across first-order, bootstrap, and Bayesian ratios); BCa pole crossings ($1 - \hat a(\hat z_0 + z) \le 0$) and outside-hull $p_0 \in \{0, 1\}$ fail loudly with `NumericalInstability`.
> 5. **Indexing &amp; memory model:** Array `ols_xy(..., term_index)` is **0-based** in Rust/Python and **1-based** in R. Extracted handles own purely Rust state and survive dropping source tables and `Sample` handles; `ResamplingPlan` uses $O(m)$ per-thread scratch memory (`624 KiB` $\Delta\mathrm{VmHWM}$ at $m=10\text{k}, B=2\text{k}$).

See [ADR-003](../developer/decisions/ADR-003-composable-inference.md), [so-infer Specification](../developer/specifications/kernel/so-infer.md), [Composable Inference Verification](../verification/composable-inference-and-resampling.md), and [Influence Functions Derivation](../developer/algorithms/kernel/influence-functions.md).

---

## 5. Domain Recipes (Rust & Python)

### 5.1 Core Statistics, Meta-Analysis, A/B Experimentation & Conformal Prediction (`stats`)

**Rust:**
```rust
use statoxide::prelude::*;

let x = [1.2, 1.5, 1.8, 2.1, 2.4, 2.7];
let y = [2.0, 2.4, 2.8, 3.1, 3.5, 3.9];
let tt = t_test_ind(&x, &y, false, Alternative::TwoSided)?;
let adj = adjust_pvalues(&[0.001, 0.02, 0.04, 0.5], 0.05, MultipleTestingMethod::BenjaminiHochberg)?;
let ci = split_conformal_regression(&[1.0, 2.0, 3.0, 4.0], &[1.1, 1.9, 3.2, 3.8], &[2.5, 4.5], 0.1)?;
```

**Python:**
```python
import numpy as np
import statoxide as so

rng = np.random.default_rng(42)
x_ctrl, x_trt = rng.normal(size=500), rng.normal(size=500)
y_ctrl = 2.0 * x_ctrl + rng.normal(scale=0.5, size=500)
y_trt = 0.25 + 2.0 * x_trt + rng.normal(scale=0.5, size=500)

desc = so.stats.describe(y_trt)
mw = so.stats.mann_whitney_u(y_ctrl, y_trt)
cuped = so.stats.cuped_ab_test(y_ctrl, x_ctrl, y_trt, x_trt, alpha=0.05)
density = so.stats.kde1d_eval(y_trt, bw="sheather_jones", method="fft", n_grid=256)

# Box-Cox MLE transform, Random-Effects Meta-Analysis (REML), and Dunnett Many-to-One Test
bc = so.stats.boxcox_transform(np.exp(rng.normal(size=200)), alpha=0.05)
meta = so.stats.meta_analysis(
    effects=[0.30, 0.45, 0.22, 0.51],
    variances=[0.04, 0.05, 0.03, 0.06],
    method="reml",
)
dunnett = so.stats.dunnett_test(
    samples=[rng.normal(0.4, 1.0, 40), rng.normal(0.8, 1.0, 40)],
    control=rng.normal(0.0, 1.0, 40),
)
```

---

### 5.2 Regression, GLMs, Beta Regression, Mixed Effects, Quantile & Penalized Models (`reg`)

**Rust:**
```rust
use statoxide::prelude::*;

let ols = OlsModel::fit_formula("y ~ x1 + x2", &table.as_view(), MissingPolicy::Raise)?;
let ols_hc3 = ols.with_vcov(x_mat.as_ref(), &VcovRequest::new(VcovKind::HC3, ols.df_resid))?;
let glm = GlmModel::fit(x_mat.as_ref(), &y_counts, &GlmConfig::new(GlmFamily::Poisson), None)?;
let ame = glm.average_marginal_effects(x_mat.as_ref())?;
let qr = QuantRegModel::fit(x_mat.as_ref(), &y, 0.5, &QuantRegConfig::default(), None)?;
let lmm = LmmModel::fit(x_mat.as_ref(), &y, z_mat.as_ref(), &groups, &LmmConfig::default(), None)?;
```

**Python:**
```python
ols = so.reg.fit_ols_formula("y ~ x1 + x2", df, vcov_kind="hc3")
glm = so.reg.fit_glm(X, y_bin, family="binomial", link="logit", compute_ame=True)
qr = so.reg.fit_quantreg(X, y, tau=0.5)
lmm = so.reg.fit_lmm(X, y, np.ones((len(y), 1)), groups, reml=True)
wcb = so.reg.wild_cluster_bootstrap(X, y, clusters=groups, coef_idx=1, n_boot=999, seed=42)

# Nested F-test ANOVA, OLS influence diagnostics (DFBETAS / COVRATIO / Cook's D)
anova = so.reg.anova_lm_nested([X[:, :2], X], y)
infl = so.reg.ols_influence_diagnostics(X, y)

# Beta Regression for (0, 1) proportions, Two-Part Hurdle Counts & P-Spline GAM
beta_fit = so.reg.fit_beta_reg(X, y_prop, link="logit")
hurdle = so.reg.fit_hurdle(X, y_counts, kind="poisson")
gam = so.reg.fit_gam(X[:, 1:], y, family="gaussian", n_basis=10)
```

---

### 5.3 Panel Econometrics, IV, Staggered DiD, SDID & RDD (`panel`)

**Rust:**
```rust
use statoxide::prelude::*;

let fe_cfg = FeOlsConfig {
    vcov: PanelVcovSpec::OneWayCluster { clusters: entity.clone(), small_sample_correction: true },
    ..FeOlsConfig::default()
};
let fe = FeOlsModel::fit(&y, x_mat.as_ref(), &[&entity, &time], &fe_cfg)?;

let iv_cfg = IvConfig { estimator: IvEstimator::TwoSls, fe_groups: Some(vec![entity, time]), ..IvConfig::default() };
let iv = IvModel::fit(&y, None, x_endog.as_ref(), z_inst.as_ref(), &iv_cfg)?;

let rdd = RddModel::fit(&y_rdd, &running_var, None, 0.0, &RddConfig::default())?;
```

**Python:**
```python
# Fixest-style multi-way HDFE with nested-FE cluster DOF
fe = so.panel.fit_fe_ols_formula("y ~ x | firm + year", panel_df, vcov="clustered", clusters="firm")

# Instrumental Variables (2SLS / LIML / Fuller / GMM / CUE / JIVE / UJIVE) + GMM Orthogonality C-Statistic
iv_jive = so.panel.fit_iv(y, x_endog, z_inst, fe_groups=[firm, year], estimator="jive")
c_stat = so.panel.iv_c_statistic(y, x_endog, z_inst, suspect_indices=[1], vcov="hc1")

# Staggered DiD (Callaway-Sant'Anna DR + Uniform Bands) & Synthetic DiD
cs_did = so.panel.fit_callaway_santanna(
    y_did, unit_id, time_id, first_treat, control_group="never_treated", method="doubly_robust", seed=42
)
sdid = so.panel.fit_synthetic_did(y_panel, treated_units=[0, 1], treat_time=10, se_method="placebo", seed=42)

# Sharp / Fuzzy CCT Robust Bias-Corrected RDD + CJM Manipulation Density Test
rdd = so.panel.fit_rdd(y_rdd, running_var, cutoff=0.0)
dens = so.panel.rdd_density_test(running_var, cutoff=0.0)
```

---

### 5.4 Time Series, Cointegration, State-Space Kalman, VAR/VECM & GARCH (`tsa`)

**Rust:**
```rust
use statoxide::prelude::*;

let adf = adf_test(&series, AdfTrend::Const, LagSelection::Aic(None))?;
let hp = hp_filter(&series, 1600.0)?;
let arima = ArimaModel::fit(&series, ArimaOrder::new(1, 0, 1), SeasonalOrder::none(), None, &ArimaConfig::default())?;
let fc = arima.forecast(12, None, 0.05)?;
let var_fit = VarModel::fit(y_var.as_ref(), 2, VarTrend::Const)?;
let garch = GarchModel::fit(&returns, &GarchConfig::default())?;
```

**Python:**
```python
adf = so.tsa.adf_test(series, trend="c", lag_rule="aic")
bds = so.tsa.bds_test(resid, max_dim=3)
stl = so.tsa.stl_decompose(series, period=12, robust=True)

# Cointegration Testing (Phillips-Ouliaris) & Dynamic OLS (DOLS) Long-Run Estimation
po = so.tsa.phillips_ouliaris_test(y_coint, x_coint, trend="c", test_type="zt")
dols = so.tsa.fit_dols(y_coint, x_coint, trend="c", lags=1, leads=1)

# ARIMA, Innovation State-Space ETS, Durbin-Koopman Simulation Smoother, VAR & Multivariate DCC-GARCH
arima = so.tsa.fit_arima(series, order=(1, 1, 1), forecast_steps=12)
ets = so.tsa.fit_ets(series, error="additive", trend="additive", seasonal="additive", period=12, forecast_steps=12)
sim_states = so.tsa.simulation_smoother(y_ss, Z, T_mat, R_mat, Q_mat, H_mat, init="diffuse", n_draws=50, seed=42)
var = so.tsa.fit_var(y_var, lags=2, irf_steps=12, fevd_steps=12, granger_pairs=[([1], [0])])
garch = so.tsa.fit_garch(returns, vol="gjr", p=1, o=1, q=1, dist="student_t", forecast_steps=5)
dcc = so.tsa.fit_dcc_garch(returns_2d, vol="garch", p=1, q=1, dist="student_t")
```

---

### 5.5 Pure-Rust ML, Spline GAM, Honest RF, GRF Forests & Histogram GBDT (`learners`)

**Rust:**
```rust
use statoxide::prelude::*;

let gbdt = HistGbdtRegressor::fit(x_tr.as_ref(), &y_tr, None, &GbdtConfig { n_estimators: 100, seed: 42, ..GbdtConfig::default() })?;
let preds = gbdt.predict(x_te.as_ref())?;

let cf = GrfCausalForest::fit(x_cf.as_ref(), &y_cf, &w_cf, &GrfConfig { n_trees: 200, seed: 42, ..GrfConfig::default() })?;
let cate = cf.predict_with_se(x_q.as_ref(), 0.05)?;
```

**Python:**
```python
gbdt = so.learners.fit_hist_gbdt_regressor(X_tr, y_tr, n_estimators=100, monotone_cst=[1, 0, -1], seed=42)
rf = so.learners.fit_random_forest_regressor(X_tr, y_tr, n_trees=200, honesty=True, seed=42)
gam_learner = so.learners.fit_spline_gam_regressor(X_tr, y_tr, basis_kind="bspline", n_basis=6)
gam_preds = gam_learner.predict(X_te)

# Generalized Random Forest Causal Forest with Bootstrap-of-Little-Bags (BLB) CIs
cf = so.learners.fit_grf_causal_forest(X_tr, y_tr, w_tr, n_trees=200, seed=42)
cate_inf = cf.predict(X_te, alpha=0.05)  # predictions, std_errors, ci_lower, ci_upper
```

---

### 5.6 Causal Inference: SCM/DAG, DoubleML, Sensitivity, EconML & PolicyTree (`causal`)

**Rust:**
```rust
use statoxide::prelude::*;

// Complete Shpitser-Pearl ID (including Napkin & Bow-arc Hedge detection)
let graph = CausalGraph::from_dot("digraph { Z -> D; Z -> Y; D -> Y; }")?;
let ident = graph.identify_causal_effect("D", "Y")?;

// DoubleML PLR with pure-Rust nuisance learners
let learner = RidgeLearner { lambda: Some(0.05), ..RidgeLearner::default() };
let plr = DmlPlr::fit_single(
    &y, &d, x.as_ref(), &learner, &learner, PlrScore::PartiallingOut,
    &DmlConfig { n_folds: 5, n_rep: 2, seed: 42, ..DmlConfig::default() },
)?;
```

**Python (Pure-Rust Nuisance OR scikit-learn Callback Bridge):**
```python
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

# 1. Structural Causal Graph Identification (DoWhy-style + Shpitser-Pearl ID)
g = so.causal.CausalGraph.from_edges([("W", "Z"), ("Z", "D"), ("D", "Y")], bidirected=[("W", "D"), ("W", "Y")])
ident = g.identify("D", "Y")  # identified=True, method="general_id" (Napkin graph!)

# 2. DoubleML PLR (pure-Rust GBDT or sklearn callback) + Chernozhukov et al. DML Sensitivity Bounds
plr_rust = so.causal.fit_dml_plr(y, d, X, ml_l="gbdt", ml_m="gbdt", n_folds=5, seed=42)
plr_sk = so.causal.fit_dml_plr(y, d, X, ml_l=Ridge(alpha=1.0), ml_m=GradientBoostingRegressor(), n_folds=5, seed=42)
sens = so.causal.dml_sensitivity_bounds(plr_rust, cf_y=0.03, cf_d=0.03, rho=1.0)

# 3. Multi-Valued Treatment Average Potential Outcomes (DoubleML APO)
apo_1 = so.causal.fit_dml_apo(y, d_multi, X, treatment_level=1, ml_g="gbdt", ml_m="gbdt", n_folds=5, seed=42)

# 4. Heterogeneous CATE (CausalForestDML) & Globally Optimal Depth-2 Doubly-Robust PolicyTree
cf_dml = so.causal.fit_causal_forest_dml(y, d, X, ml_y="gbdt", ml_t="gbdt", n_trees=100, seed=42)
cate = cf_dml.effect_inference(X_new, alpha=0.05)
dr = so.causal.fit_dr_learner(y, d_bin, X, ml_y="gbdt", ml_m="gbdt", seed=42)
policy = so.causal.fit_policy_tree(X, dr.dr_scores, depth=2, min_leaf_size=10)
actions = policy.predict(X_new)
```

---

### 5.7 Survival Analysis, Cox PH, AFT, Royston–Parmar & Competing Risks (`survival`)

**Rust:**
```rust
use statoxide::prelude::*;

let km = KaplanMeier::fit(&durations, &events, None, 0.05)?;
let rmst = km.rmst(10.0)?;
let cox = CoxPhModel::fit(x.as_ref(), &durations, &events, &CoxConfig::default().with_tie_method(SurvTieMethod::Efron))?;
```

**Python:**
```python
km = so.survival.kaplan_meier(time, event, ci_method="loglog", rmst_tau=10.0)
lr = so.survival.logrank_test(time, event, groups, weight="logrank")
lr_trend = so.survival.logrank_trend_test(time, event, ordered_groups)

cox = so.survival.fit_cox_ph(time, event, X, ties="efron", robust=True)
zph = so.survival.cox_zph_test(time, event, X, transform="km")
aft = so.survival.fit_aft(time, event, X, family="weibull")
rp = so.survival.fit_royston_parmar(time, event, X, df=3, scale="hazard")
fg = so.survival.fit_fine_gray(time, event_code, X, event_of_interest=1)  # competing risks

# Note survival score sign convention (Section 3):
# concordance_index expects higher = longer survival (-eta); uno_c_index expects higher = higher hazard (+eta)
eta = X @ cox["coef"]
c_harrell = so.survival.concordance_index(time, event, -eta)
c_uno = so.survival.uno_c_index(time_tr, event_tr, time_te, event_te, X_te @ cox["coef"])
```

---

### 5.8 Multivariate Analysis, PLS, FastICA, MANOVA, Lavaan SEM, Vine Copulas & EVT (`multivar`)

**Rust:**
```rust
use statoxide::prelude::*;

let pca = Pca::fit(x.as_ref(), 3, false)?;
let spec = SemModelSpec::parse("f1 =~ x1 + x2 + x3\nf2 =~ x4 + x5 + x6")?;
let sem = SemModel::fit(&spec, data.as_ref(), &["x1", "x2", "x3", "x4", "x5", "x6"], &SemConfig::default())?;
let gev = GevFit::fit(&block_maxima, EvtMethod::Mle)?;
let rl50 = gev.return_level(50.0, 0.05)?;
```

**Python:**
```python
pca = so.multivar.fit_pca(X, n_components=3)
pls = so.multivar.fit_pls(X, Y, n_components=2, scale=True)
ica = so.multivar.fit_fast_ica(X, n_components=3, algorithm="parallel", fun="logcosh", seed=42)
mv_test = so.multivar.manova(X, groups)  # Pillai, Wilks, Hotelling-Lawley, Roy

sem = so.multivar.fit_sem("f1 =~ x1 + x2 + x3\nf2 =~ x4 + x5 + x6", data=data, var_names=["x1","x2","x3","x4","x5","x6"], se="robust")
lw = so.multivar.ledoit_wolf_cov(X)
vine = so.multivar.fit_vine_copula(so.multivar.pseudo_observations(X), structure="r_vine", criterion="aic")
gev = so.multivar.fit_gev(block_maxima, method="mle", return_periods=[10.0, 50.0, 100.0])
```

---

### 5.9 Bayesian Probabilistic Programming (PPL), NUTS, VI, Presets & Model Comparison (`bayes` / `bayes_dsl`)

**Rust:**
```rust
use statoxide::prelude::*;

let mut mb = ModelBuilder::new();
let mu = mb.normal("mu", 0.0, 10.0)?;
let sigma = mb.half_normal("sigma", 5.0)?;
mb.observe_normal("y", mu, sigma, &y)?;
let model = mb.compile()?;

let idata = sample_nuts(&model, &NutsConfig { n_chains: 4, n_warmup: 1000, n_draws: 1000, seed: 42, ..NutsConfig::default() })?;
let summary = summarize(&idata, 0.94)?;
let loo = psis_loo(idata.log_likelihood.as_ref().ok_or_else(|| SoError::InvalidInput("missing ll".into()))?)?;
```

**Python (`statoxide.bayes_dsl.Model` & High-Level Presets):**
```python
import statoxide as so
from statoxide.bayes_dsl import Model  # also accessible as so.bayes_dsl.Model

# 1. Custom compiled Bayesian PPL model via `with Model() as m:`
with Model() as m:
    alpha = m.normal("alpha", 0.0, 5.0)
    beta = m.normal_vec("beta", X.shape[1], 0.0, 2.5)
    sigma = m.half_normal("sigma", 2.0)
    m.observe_linear_normal("y", X, beta, sigma, y, intercept=alpha)

    # Full NUTS (Rayon-parallel chains, zero-alloc reverse AD)
    idata = m.sample_nuts(n_draws=1000, n_warmup=1000, n_chains=4, target_accept=0.85, seed=42)

    # Fast approximate inference & SMC marginal likelihood
    advi = m.fit_advi(mode="full_rank", n_iter=3000, seed=42)
    pf = m.fit_pathfinder(n_paths=4, n_draws=1000, seed=42)
    smc = m.sample_smc(n_particles=1000, n_chains=2, seed=42)

summary = idata.summary(hdi_prob=0.94)  # r_hat, ess_bulk, ess_tail, mcse_mean, hdi_low/high
loo = idata.psis_loo()                  # elpd_loo, p_loo, looic, pareto_k
waic = idata.waic()

# 2. High-level presets: Bayesian Linear Regression & Non-Centered Eight Schools
blr = so.bayes.bayesian_linear_regression(X, y, n_draws=500, n_warmup=500, n_chains=4, seed=42)
eight_schools = so.bayes.hierarchical_normal_model(
    y=[28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
    sigma=[15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
    centered=False,
)
idata_schools = eight_schools.sample_nuts(n_draws=1000, n_warmup=1000, n_chains=4, target_accept=0.9, seed=42)

# 3. Bayesian Model Comparison (Exact Simplex Stacking / Pseudo-BMA+)
cmp = so.bayes.compare_models({"full": idata, "alt": idata_alt}, method="stacking")
```

---

## 6. R (`r-statoxide`) & `so-r2` Quickstarts

### 6.1 Native R Workflows (`r-statoxide`)

Because the Rust matrix view accepts R’s column-major memory layout, dense numeric matrices and `data.frame` / `tibble` / `data.table` / `{nanoarrow}` inputs pass directly into Rust without copying or transposing, while `so-formula` guarantees identical design matrices across Rust, Python, and R:

```r
library(statoxide)

set.seed(42)
n <- 250L
x1 <- rnorm(n); x2 <- rnorm(n)
firm <- rep(seq_len(25L), each = 10L)
year <- rep(seq_len(10L), times = 25L)
d <- 0.5 * x1 - 0.3 * x2 + rnorm(n)
y <- 1.0 + 2.0 * d + 0.4 * firm + 0.2 * year + x1 + rnorm(n, sd = 0.5)
df <- data.frame(y = y, d = d, x1 = x1, x2 = x2, firm = firm, year = year)

# Formula OLS (HC3) & 2-way HDFE Panel OLS with base S3 generics
ols <- so_ols(y ~ d + x1 + x2, data = df, vcov = "HC3")
fe  <- so_feols(y ~ d + x1 | firm + year, data = df, vcov = "Cluster", cluster = "firm")
summary(ols); coef(fe); confint(fe)

# Zero-copy column-major matrix escape hatch + 15-module `so$` namespace
X <- cbind(x1, x2)
dml <- so_dml_plr(y, d, X, ml_l = "gbdt", ml_m = "gbdt", n_folds = 5L, seed = 42L)
pca <- so$multivar$pca(X, n_components = 2L)

# Native Rust Bayesian PPL (`so_bayes_model`) + Rayon-parallel NUTS + PSIS-LOO
m <- so_bayes_model()$
  normal("mu", 0, 10)$
  half_normal("sigma", 5)$
  observe_normal("y", "mu", "sigma", rnorm(80L, mean = 3.0, sd = 1.2))
idata <- so_sample_nuts(m, n_chains = 4L, n_warmup = 500L, n_draws = 500L, compute_log_lik = TRUE, seed = 42L)
summary(idata); so_psis_loo(idata)
```

See the [r-statoxide Surface Specification](../developer/specifications/surface/r-statoxide.md) and [`EthanNOV56/r-statoxide`](https://github.com/EthanNOV56/r-statoxide) for `{nanoarrow}` stream ingestion, explicit `NA` sentinel mapping (`missing = "omit" | "raise" | "propagate"`), and complete 15-domain documentation.

### 6.2 Translating R Estimators with `so-r2`

`so-r2` converts unmodified numerical R scripts paired with a runnable example into panic-free StatOxide Rust (`SoResult<T>`, zero `unwrap()` / `unsafe`), automatically lowering unannotated `optim(..., gr = NULL)` calls into analytical `so-autodiff` (`ReverseGraph` or `ForwardDual`) gradients, optionally emitting composable `so-infer` `Estimate` / `ResamplingPlan` adapters (`--infer-adapter`), and generating standalone offline R-oracle parity tests:

```bash
# 1. Capture runtime types, dimensions & 17-digit golden outputs via sandboxed Rscript
so-r2 trace estimator.R --example example.R -o trace.json

# 2. Translate completely offline from trace.json (auto AD + optional so-infer adapters)
so-r2 translate estimator.R --trace trace.json \
  -o estimator.rs --test-out estimator_oracle_test.rs \
  --ad-mode auto --require-ad --infer-adapter --rustfmt

# 3. Contributor absorb workflow or end-to-end hygiene verification
so-r2 absorb estimator.R --example example.R --target-crate so-reg --module my_estimator --infer-adapter
so-r2 verify estimator.R --example example.R --ad-mode auto --require-ad --infer-adapter
```

See the [so-r2 Compiler Specification](../developer/specifications/surface/so-r2.md) for the complete R &rarr; StatOxide primitive lowering table, `--override name=type` and `--infer-obs-param <name>` flags, and diagnostics (`E001`–`E006`, `W001`–`W002`).

---

## 7. Determinism, Thread Budgets & Error Handling

- **Deterministic reproducibility:** Every stochastic routine (bootstrap, permutation, RF/GRF/GBDT, DoubleML cross-fitting, refuters, GMM-EM, NUTS/HMC/Slice/MH/SMC/ADVI/Pathfinder) takes an explicit `seed: u64` (Rust `SoRng` / Python `seed=...` / R `seed = 42L`) and produces deterministic outputs independent of Rayon thread count.
- **Thread budgeting:** Set `RAYON_NUM_THREADS=4` (or `options(statoxide.threads = 4L)` in R) to cap parallel worker threads on shared or memory-constrained hosts.
- **Typed errors (no silent corruption):** Rust functions return `SoResult<T>` (`SoError` variants for invalid inputs, non-finite values, singular matrices, non-convergence, or non-identifiable models); Python raises `statoxide.StatOxideError` and R raises descriptive `savvy` errors with the full Rust diagnostic message.

---

## Related Reading

- [Project Overview, Capability Matrix &amp; Benchmarks](../../README.md)
- [Documentation Hub](../README.md)
- [Public Verification Corpus (V1–V18)](../verification/README.md)
- [Architecture Overview](../developer/architecture/overview.md)
- [ADR-002: Native R Surface & `so-r2` Compiler](../developer/decisions/ADR-002-r-surface-and-so-r2-compiler.md)
- [ADR-003: Composable First-Order Inference (`so-infer`)](../developer/decisions/ADR-003-composable-inference.md)
- [Crate Specifications](../developer/specifications/README.md)
- [Algorithm Design Notes](../developer/algorithms/README.md)
