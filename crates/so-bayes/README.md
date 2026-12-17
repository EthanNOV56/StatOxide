# so-bayes

[![Crates.io](https://img.shields.io/crates/v/so-bayes.svg)](https://crates.io/crates/so-bayes)
[![docs.rs](https://docs.rs/so-bayes/badge.svg)](https://docs.rs/so-bayes)

Pure-Rust probabilistic programming language (PPL), Hamiltonian & Sequential Monte Carlo, variational inference, and ArviZ-grade diagnostics for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **Compiled static AD PPL (`ModelBuilder`, `CompiledBayesModel`):** automatic unconstrained bijectors with exact log-Jacobians, scalar/vector/simplex/ordered/LKJ-Cholesky priors, fused linear-model likelihoods, and zero-allocation reverse-mode gradient evaluation.
- **MCMC samplers:** dynamic multinomial NUTS (windowed dual-averaging & diagonal/dense mass-matrix adaptation), static HMC, coordinate-wise Slice Sampling, and Adaptive Random-Walk Metropolis-Hastings.
- **Variational, Laplace & SMC inference:** Mean-Field & Full-Rank ADVI, multi-path Pathfinder with PSIS resampling, MAP + Laplace approximation, and adaptive-tempering Sequential Monte Carlo (SMC) with marginal likelihood estimation.
- **ArviZ-grade diagnostics:** rank-normalized split R-hat, FFT Bulk & Tail ESS, MCSE, HDI/ETI, Energy BFMI, PSIS-LOO, WAIC, Bayesian stacking/Pseudo-BMA model comparison, Bayes factors, Savage-Dickey density ratio, and prior/posterior predictive checks.

## Usage

```toml
[dependencies]
so-bayes = "0.6.0"
```

## Documentation

- API docs: <https://docs.rs/so-bayes>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
