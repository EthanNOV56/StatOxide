# so-reg

[![Crates.io](https://img.shields.io/crates/v/so-reg.svg)](https://crates.io/crates/so-reg)
[![docs.rs](https://docs.rs/so-reg/badge.svg)](https://docs.rs/so-reg)

Pure-Rust regression, GLM/GEE, discrete choice, robust/quantile, mixed-effects, penalized/debiased, and nonparametric/GAM modeling for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **Linear & robust inference:** OLS, WLS, GLS, GLSAR, restricted/rolling/recursive LS, HC0-HC4, Newey-West/Andrews HAC, clustered, Bell-McCaffrey CR2, and wild cluster bootstrap inference.
- **Generalized & discrete choice models:** GLM (Gaussian, Binomial, Poisson, Gamma, Inverse-Gaussian, Negative Binomial, Tweedie) with average marginal effects, GEE, Logit, Probit, Multinomial Logit, Ordered Logit/Probit, Tobit, Heckman two-step, ZIP/ZINB, Hurdle, and Beta regression.
- **Robust, quantile & mixed models:** M-estimation (RLM), MM-estimation, Theil-Sen, interior-point Quantile Regression, Linear Mixed Models (LMM REML/ML), and Laplace/GHQ GLMM.
- **Penalized & nonparametric:** Ridge CV, ElasticNet/Lasso CV, Debiased Lasso, LOWESS, smoothing splines, kernel regression, and P-spline GAM.

## Usage

```toml
[dependencies]
so-reg = "0.7.0"
```

## Documentation

- API docs: <https://docs.rs/so-reg>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
