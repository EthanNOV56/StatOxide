# statoxide

[![Crates.io](https://img.shields.io/crates/v/statoxide.svg)](https://crates.io/crates/statoxide)
[![docs.rs](https://docs.rs/statoxide/badge.svg)](https://docs.rs/statoxide)
[![License](https://img.shields.io/crates/l/statoxide.svg)](https://github.com/EthanNOV56/StatOxide#license)

**StatOxide** is a pure-Rust statistical computing library covering foundational numerical kernels, composable multi-paradigm inference, classical and modern econometrics, time series, pure-Rust nuisance learners, causal inference, survival analysis, multivariate modeling, and Bayesian probabilistic programming.

`statoxide` is the `#![forbid(unsafe_code)]` pure-Rust umbrella crate re-exporting all **17** `kernel` and `domain` workspace crates (`8` kernel + `9` domain) behind granular Cargo feature flags together with a curated `statoxide::prelude` (**1,110** symbols).

## Quickstart

Add `statoxide` to your `Cargo.toml`:

```toml
[dependencies]
statoxide = "0.8.0"
```

Or compile only the crates you need (`so-core` is always enabled):

```toml
[dependencies]
statoxide = { version = "0.8.0", default-features = false, features = ["reg", "stats"] }
```

### 1. Formula OLS on Zero-Copy `TableView`

```rust
use statoxide::prelude::*;

fn main() -> SoResult<()> {
    let table = Table::from_columns([
        ("y", OwnedColumn::F64(vec![3.1, 4.9, 7.2, 8.8, 11.1, 13.0])),
        ("x", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
    ])?;

    let fit = OlsModel::fit_formula("y ~ x", &table.as_view(), MissingPolicy::Raise)?;
    println!("{}", fit.summary().to_markdown());
    Ok(())
}
```

### 2. Composable Multi-Stage Inference, HAC, Paired Bootstrap &amp; `EvidenceReport` (`infer`)

```rust
use statoxide::prelude::*;

fn main() -> SoResult<()> {
    let n = 24usize;
    let ids: Vec<i64> = (1..=n as i64).collect();
    let clusters: Vec<i64> = (0..n).map(|i| (i / 4) as i64).collect();
    let times: Vec<i64> = (0..n as i64).collect();

    let x_vec: Vec<f64> = (0..n).map(|i| ((i % 7) as f64 - 3.0) * 0.5).collect();
    let t_vec: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
    let y_vec: Vec<f64> = (0..n)
        .map(|i| 1.2 + 0.8 * t_vec[i] + 0.5 * x_vec[i] + 0.1 * ((i % 5) as f64 - 2.0))
        .collect();

    let sample = Sample::new(&ids, Some(&clusters))?.with_time_axis(&times)?;
    let rows = sample.rows();

    // Stage 1: fit OLS once and evaluate observed & counterfactual predictions
    let x_mat = Mat::from_fn(n, 3, |i, j| match j { 0 => 1.0, 1 => t_vec[i], _ => x_vec[i] });
    let x_t1 = Mat::from_fn(n, 3, |i, j| match j { 0 => 1.0, 1 => 1.0, _ => x_vec[i] });
    let x_t0 = Mat::from_fn(n, 3, |i, j| match j { 0 => 1.0, 1 => 0.0, _ => x_vec[i] });

    let stage = OlsModel::fit_stage(&rows, x_mat.as_ref(), &y_vec, "ols_s1")?;
    let mu1 = mean_generated(&stage.predict(&rows, x_t1.as_ref())?)?;
    let mu0 = mean_generated(&stage.predict(&rows, x_t0.as_ref())?)?;
    let diff = mu1.try_sub(&mu0)?;

    // Switch variance designs without refitting (HC0, CR0, Bartlett HAC) + audit report
    let _hc0 = diff.infer(&InferenceRequest::new(InferenceVcov::Hc0))?;
    let _cr0 = diff.infer(&InferenceRequest::new(InferenceVcov::Cr0))?;
    let hac_req = InferenceRequest::new(InferenceVcov::Hac(HacSpec::newey_west(2)));
    let report = diff.evidence(&hac_req)?;
    assert_eq!(report.schema_version, EVIDENCE_SCHEMA_VERSION);

    // Paired O(m)-scratch cross-domain bootstrap sharing one nominal ResamplingPlan
    let plan = ResamplingPlan::new(&rows, ResamplingScheme::IidUnits, 400, 42)?;
    let b_slope = OlsModel::bootstrap_with_plan(x_mat.as_ref(), &y_vec, &plan)?.component(1)?;
    let b_mean = bootstrap_mean_with_plan(&plan, &y_vec)?;
    let b_ratio = b_slope.try_div(&b_mean)?;
    let _ci = b_ratio.ci(BootstrapCiMethod::Bca, 0.95)?;
    Ok(())
}
```

## Feature Flags

| Feature | Default | Crate / Scope | Capabilities |
| :--- | :---: | :--- | :--- |
| `full` | Yes | `kernel` + `domain` | Enables all 17 kernel and domain crates |
| `kernel` | via `full` | 8 kernel crates | `so-core` (always on), `special`, `linalg`, `autodiff`, `optim`, `dist`, `formula`, `infer` |
| `domain` | via `full` | 9 domain crates | `stats`, `reg`, `panel`, `tsa`, `learners`, `causal`, `survival`, `multivar`, `bayes` |
| `special` | via `kernel` | [`so-special`](https://docs.rs/so-special) | Pure-Rust special functions, tail-accurate inverses, quadrature, FFT |
| `linalg` | via `kernel` | [`so-linalg`](https://docs.rs/so-linalg) | Dense/sparse/banded linear algebra (`LinearSpan 0.1.6`), 3-phase `SparseCholesky`/`SparseSelInv`, `PrevalidatedMat`, Lyapunov/Sylvester, 2-core XOR peeling &amp; varying-slope HDFE |
| `autodiff` | via `kernel` | [`so-autodiff`](https://docs.rs/so-autodiff) | Forward `Dual`/`HyperDual` (`Dual2`), static compiled reverse `CompiledGraph`, Bloom/Powell–Toint sparse Hessian coloring, `eval_third_dir`, Cholesky pullback, exact HVP |
| `optim` | via `kernel` | [`so-optim`](https://docs.rs/so-optim) | 1D root/min, L-BFGS-B, Newton-CG, LM, IRLS, ElasticNet CD, FISTA, IPM LP/QP, Woodbury-ADMM QP, log-barrier QP |
| `dist` | via `kernel` | [`so-dist`](https://docs.rs/so-dist) | 55 continuous, discrete, and multivariate distributions, bijectors, AD log-densities |
| `formula` | via `kernel` | [`so-formula`](https://docs.rs/so-formula) | Wilkinson-Rogers, `fixest` HDFE/IV/`i()`/`sunab()`/`parse_multi` &amp; `lme4` formula compiler, contrasts, spline bases, `DualDesignEval` |
| `infer` | via `kernel` | [`so-infer`](https://docs.rs/so-infer) | Composable multi-stage pullbacks, exact-AD `so_infer::post` (`predictions`/`comparisons`/`slopes`/`hypotheses`/`datagrid`), HC0/CR0/HAC/Driscoll–Kraay, paired `ResamplingPlan` BCa, `PosteriorEstimate`, `EvidenceReport` |
| `stats` | via `domain` | [`so-stats`](https://docs.rs/so-stats) | Descriptive stats, hypothesis tests, multiple testing, FFT KDE, resampling, A/B, conformal |
| `reg` | via `domain` | [`so-reg`](https://docs.rs/so-reg) | OLS/WLS/GLS, Rolling/Recursive LS, HC0–HC4/HAC/CR2, GLM/GEE, discrete choice, QuantReg, LMM/GLMM, GAM |
| `panel` | via `domain` | [`so-panel`](https://docs.rs/so-panel) | HDFE FE/GLM/PPML/NegBin (2-stage CGZ separation), `FixestMulti`, `ritest`, RE/Dynamic GMM, IV, SUR/3SLS, staggered DiD, SDID, RDD |
| `tsa` | via `domain` | [`so-tsa`](https://docs.rs/so-tsa) | Kalman state-space, ARIMA/SARIMAX/ETS, VAR/SVAR/VECM, Markov-Switching, GARCH/DCC, block bootstrap, CSCV |
| `learners` | via `domain` | [`so-learners`](https://docs.rs/so-learners) | Pure-Rust `ArborSum 0.3.0`-backed CART, Honest RF, GRF (Causal/Quantile/IV), 256-bin Histogram GBDT |
| `causal` | via `domain` | [`so-causal`](https://docs.rs/so-causal) | SCM/ADMG Shpitser-Pearl ID, DoWhy refuters, IPW/AIPW/TMLE, DoubleML, CATE, PolicyTree |
| `survival` | via `domain` | [`so-survival`](https://docs.rs/so-survival) | Kaplan-Meier, Nelson-Aalen, Cox PH &amp; time-varying, AFT, Royston-Parmar, Fine-Gray |
| `multivar` | via `domain` | [`so-multivar`](https://docs.rs/so-multivar) | PCA/PPCA/SparsePCA, EFA, CCA, lavaan-style SEM, MANOVA, GMM, glasso, copulas, EVT |
| `bayes` | via `domain` | [`so-bayes`](https://docs.rs/so-bayes) | PPL (`ModelBuilder`, `BayesFormulaModel`), NUTS (`FisherDiag`/`LowRank`), WALNUTS, MCLMC, HMC/Slice/MH, ADVI, Pathfinder, dense &amp; TMB sparse marginal Laplace, SMC, ArviZ diagnostics, SBC/LOO-PIT |

## Documentation &amp; Links

- **Documentation Site:** <https://statoxide.ethannov56.dev>
- **API Documentation:** <https://docs.rs/statoxide>
- **Verification Corpus (V1–V18):** <https://github.com/EthanNOV56/StatOxide/tree/main/docs/verification>
- **Repository &amp; User Guides:** <https://github.com/EthanNOV56/StatOxide>
- **Changelog:** <https://github.com/EthanNOV56/StatOxide/blob/main/CHANGELOG.md>
- **Python Bindings (`pip install statoxide`):** <https://pypi.org/project/statoxide/>
- **Companion Native R Package (`r-statoxide`):** <https://github.com/EthanNOV56/r-statoxide>

## License

Dual-licensed under either:

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE))
- MIT License ([LICENSE-MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT))

at your option.
