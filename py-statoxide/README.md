<p align="center">
  <img src="https://raw.githubusercontent.com/EthanNOV56/StatOxide/main/assets/brand/statoxide.svg" alt="StatOxide" width="420" />
</p>

<p align="center">
  <strong>Pure-Rust statistical computing, exposed through a zero-copy Python <code>abi3</code> surface.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/statoxide/"><img src="https://img.shields.io/pypi/v/statoxide.svg" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/statoxide/"><img src="https://img.shields.io/pypi/pyversions/statoxide.svg" alt="Python versions" /></a>
  <a href="https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg" alt="License: MIT OR Apache-2.0" /></a>
</p>

---

**StatOxide** (`statoxide`) brings a unified, oracle-verified pure-Rust statistical computing stack to Python via a thin, typed `cp311-abi3` PyO3 extension:

- **Zero mandatory runtime dependencies** — ships self-contained native `abi3` wheels for Python 3.11–3.14 on Linux (`x86_64`, `aarch64`), macOS (`x86_64`, `aarch64`), and Windows (`x64`).
- **Zero-copy data interchange** — borrows NumPy buffers directly and ingests **Polars**, **PyArrow**, and **Pandas** tables through the **Arrow PyCapsule** (`__arrow_c_array__` / `__arrow_c_stream__`) protocol.
- **GIL-released parallel Rust kernels** — heavy numerical routines release Python's GIL and parallelize deterministically via Rayon with bit-frozen pure-Rust ChaCha8 `SoRng` reproducibility.
- **Full `.pyi` type stubs (`py.typed`)** across **16** native submodules (including `statoxide.infer` and `statoxide.post`) plus `statoxide.bayes_dsl` (**685** API symbols, **679/679** submodule Symbol Oracles, frozen rich handles, and zero-copy `to_arviz()`).

## Installation

```bash
pip install statoxide
```

Or with [`uv`](https://docs.astral.sh/uv/):

```bash
uv add statoxide
```

## Submodules

| Submodule | Scope |
| :--- | :--- |
| `statoxide.special` | 81 pure-Rust special functions, tail-accurate inverses, quadrature, and FFT |
| `statoxide.dist` | 55 continuous, discrete, and multivariate probability distributions + 9 unconstrained bijectors |
| `statoxide.linalg` | Column-pivoted QR, SVD, Cholesky, eigensolvers, Lyapunov/Sylvester, HDFE projection |
| `statoxide.formula` | Wilkinson-Rogers, `fixest` HDFE/IV &amp; `lme4` formula compiler, contrasts, B-spline &amp; natural spline bases |
| `statoxide.optim` | LP, quantile LP, convex QP, ElasticNet coordinate descent, and numerical optimizers |
| `statoxide.infer` | Composable multi-stage pullbacks (`OlsStage`/`LogitStage`/`FeOlsStage`), `HC0`/`CR0`/`HAC`/`DriscollKraay`, paired `ResamplingPlan` BCa, `PosteriorEstimate`, and `EvidenceReport` JSON dicts |
| `statoxide.post` | Model-agnostic exact-AD post-estimation (`datagrid`, `predictions`, `avg_predictions`, `comparisons`, `avg_comparisons`, `slopes`, `avg_slopes`, nonlinear `hypotheses` + TOST) &amp; multi-model `etable` |
| `statoxide.stats` | Descriptive stats, hypothesis &amp; GoF tests, multiple testing, FFT KDE, resampling, A/B, conformal |
| `statoxide.reg` | OLS/WLS/GLS, Rolling/Recursive LS, HC0–HC4/HAC/CR2/wild bootstrap, GLM/GEE, discrete choice, QuantReg, LMM/GLMM, GAM, frozen rich handles |
| `statoxide.panel` | HDFE FE/GLM/PPML/NegBin (CGZ separation), `FixestMulti`, `ritest`, RE/Dynamic GMM, 2SLS/LIML/GMM/CUE IV, SUR/3SLS, staggered DiD, SDID, RDD |
| `statoxide.tsa` | Kalman state-space, ARIMA/SARIMAX/ETS, VAR/SVAR/VECM, Markov-Switching, GARCH/DCC, block bootstrap, CSCV |
| `statoxide.learners` | Pure-Rust `ArborSum 0.3.0` CART, Honest RF, Generalized Random Forests (Causal/Quantile/IV), Histogram GBDT |
| `statoxide.causal` | ADMG/SCM Shpitser-Pearl ID, DoWhy refuters, sensitivity, IPW/AIPW/TMLE, DoubleML, CATE, PolicyTree |
| `statoxide.survival` | Kaplan-Meier, Nelson-Aalen, weighted log-rank, Cox PH &amp; time-varying, AFT, Royston-Parmar, Fine-Gray |
| `statoxide.multivar` | PCA/PPCA/SparsePCA, EFA, CCA, lavaan-style SEM, MANOVA, LDA/QDA, GMM, glasso, copulas, GEV/GPD |
| `statoxide.bayes` | Native Rust PPL (`ModelBuilder`, `BayesFormulaModel`, `CompiledModel`), NUTS (`FisherDiag`/`LowRank`), WALNUTS, MCLMC, HMC/Slice/MH, ADVI, Pathfinder, dense &amp; TMB sparse marginal Laplace, SMC, SBC/LOO-PIT, ArviZ diagnostics &amp; zero-copy `to_arviz()` |
| `statoxide.bayes_dsl` | Ergonomic Python `with Model() as m:` context manager directly over `statoxide.bayes` |

## Quickstart

### 1. Formula Regression, Exact-AD Marginal Effects &amp; `etable` (Zero-Copy Arrow)

```python
import polars as pl
import statoxide as so

df = pl.DataFrame({
    "y": [3.1, 4.9, 7.2, 8.8, 11.1, 13.0],
    "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    "g": ["a", "b", "a", "b", "a", "b"],
})

fit = so.reg.fit_ols_formula("y ~ x + g", df, vcov_kind="hc3")
print(fit.coefficients)
print(fit.summary())

ame = so.post.avg_slopes(fit, df, "x")
print(f"AME(x) = {ame.estimates[0]:.3f} (SE = {ame.std_errors[0]:.3f})")
print(so.etable([fit], names=["OLS (HC3)"]))
```

### 2. Composable Multi-Stage Inference, HAC/Driscoll-Kraay, Paired BCa &amp; `EvidenceReport` (`statoxide.infer`)

```python
import numpy as np
import polars as pl
import statoxide as so

rng = np.random.default_rng(42)
n = 120
df = pl.DataFrame({
    "id": np.arange(1, n + 1, dtype=np.int64),
    "cluster": np.repeat(np.arange(20, dtype=np.int64), 6),
    "time": np.arange(n, dtype=np.int64),
    "t": (np.arange(n) % 2).astype(float),
    "x": rng.normal(size=n),
})
p_true = 1.0 / (1.0 + np.exp(-(0.2 + 0.8 * df["t"].to_numpy() - 0.5 * df["x"].to_numpy())))
df = df.with_columns(
    pl.Series("y_bin", (rng.uniform(size=n) < p_true).astype(float)),
    pl.Series("y_cont", 1.5 + 1.2 * df["t"].to_numpy() + 0.6 * df["x"].to_numpy() + rng.normal(scale=0.5, size=n)),
)

# Attach nominal Sample with unit IDs, clusters, and regular time axis
s = so.infer.sample(df, unit="id", cluster="cluster", time="time")

# Stage-1 Bernoulli Logit -> counterfactual risk difference & risk ratio (no frozen-Stage-1 bias!)
stage = s.fit_logit("y_bin ~ t + x")
df_t1 = df.with_columns(pl.lit(1.0).alias("t"))
df_t0 = df.with_columns(pl.lit(0.0).alias("t"))
rd = stage.predict_table(s, data=df_t1).mean() - stage.predict_table(s, data=df_t0).mean()

# Switch HC0 / CR0 / Bartlett HAC without refitting + inspect structured EvidenceReport JSON dict
print(rd.infer("cr0").std_error)
print(rd.infer("hac", kernel="bartlett", lags=3).std_error)
ev = rd.evidence("hac", kernel="bartlett", lags=3)
assert ev["schema_version"] == 1

# Paired O(m)-scratch ResamplingPlan BCa bootstrap across OLS slope and sample mean
plan = s.resampling_plan("iid", n_replicates=500, seed=42)
ratio = plan.ols("y_cont ~ t + x", term="t") / plan.mean("y_cont")
print(ratio.ci(method="bca", conf_level=0.95).as_tuple())
```

### 3. High-Dimensional Fixed Effects &amp; Causal DoubleML

```python
import numpy as np
import statoxide as so

rng = np.random.default_rng(42)
n = 300
X = rng.normal(size=(n, 5))
D = 0.6 * X[:, 0] + rng.normal(size=n)
Y = 2.0 * D + 1.5 * X[:, 0] - 0.8 * X[:, 1] + rng.normal(scale=0.5, size=n)

# Pure-Rust cross-fitted DoubleML (also accepts any scikit-learn estimator!)
dml = so.causal.fit_dml_plr(Y, D, X, ml_l="gbdt", ml_m="gbdt", n_folds=5, seed=42)
print(f"ATE = {dml['coef'][0]:.3f} (SE = {dml['se'][0]:.3f})")
```

### 4. Bayesian Modeling with Native Rust NUTS, Joint `PosteriorEstimate` &amp; PSIS-LOO

```python
import numpy as np
import statoxide as so

rng = np.random.default_rng(42)
y = rng.normal(loc=3.0, scale=1.0, size=60)

with so.bayes_dsl.Model() as m:
    mu = m.normal("mu", 0.0, 10.0)
    sigma = m.half_normal("sigma", 5.0)
    m.observe_normal("y", mu, sigma, y)
    idata = m.sample_nuts(n_draws=500, n_warmup=500, n_chains=4, seed=42)

# Joint posterior pairing on the exact MCMC run + structured EvidenceReport
snr = idata.posterior_estimate("mu") / idata.posterior_estimate("sigma")
print("SNR median:", round(snr.median, 3), "R-hat:", round(snr.r_hat(), 3))
print("PSIS-LOO ELPD:", round(idata.psis_loo()["elpd_loo"], 2))
```

## Links &amp; Documentation

- **Documentation Site:** <https://statoxide.ethannov56.dev>
- **Verification Corpus (V1–V18):** <https://github.com/EthanNOV56/StatOxide/tree/main/docs/verification>
- **GitHub Repository:** <https://github.com/EthanNOV56/StatOxide>
- **User &amp; Developer Guides:** <https://github.com/EthanNOV56/StatOxide/tree/main/docs>
- **Changelog:** <https://github.com/EthanNOV56/StatOxide/blob/main/CHANGELOG.md>
- **Rust Crate (`crates.io`):** <https://crates.io/crates/statoxide>
- **Rust API Docs (`docs.rs`):** <https://docs.rs/statoxide>
- **Issue Tracker:** <https://github.com/EthanNOV56/StatOxide/issues>

## License

Dual-licensed under either:

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE))
- MIT License ([LICENSE-MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT))

at your option.
