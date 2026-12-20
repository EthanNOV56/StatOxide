# so-dist

[![Crates.io](https://img.shields.io/crates/v/so-dist.svg)](https://crates.io/crates/so-dist)
[![docs.rs](https://docs.rs/so-dist/badge.svg)](https://docs.rs/so-dist)

Pure-Rust continuous, discrete, and multivariate probability distributions, unconstrained bijectors, and differentiable autodiff log-density primitives for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **26+ continuous distributions:** Normal, Student-t, Noncentral t/chi-squared/F, Gamma, Inverse-Gamma, Beta, Weibull, Log-Logistic, Inverse-Gaussian, Skew-Normal, Hansen Skew-t, GED, GEV, GPD, von Mises, Laplace, Logistic, Log-Normal, Cauchy, Pareto, Gumbel, Rayleigh, and more.
- **12+ discrete distributions:** Bernoulli, Binomial, Beta-Binomial, Poisson, Negative Binomial, ZIP, ZINB, Geometric, Hypergeometric, Skellam, Zipf, Conway-Maxwell-Poisson.
- **Multivariate distributions & bijectors:** Multivariate Normal, Multivariate t, Dirichlet, Wishart, LKJ-Cholesky, plus positive/bounded/simplex/ordered/correlation bijectors with exact log-Jacobian determinants and `so-autodiff` graph log-densities.

## Usage

```toml
[dependencies]
so-dist = "0.7.0"
```

## Documentation

- API docs: <https://docs.rs/so-dist>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
