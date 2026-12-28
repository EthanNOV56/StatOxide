# so-bayes

[![Crates.io](https://img.shields.io/crates/v/so-bayes.svg)](https://crates.io/crates/so-bayes)
[![docs.rs](https://docs.rs/so-bayes/badge.svg)](https://docs.rs/so-bayes)

Pure-Rust probabilistic programming language (PPL), Hamiltonian & Sequential Monte Carlo, variational inference, and ArviZ-grade diagnostics for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **Compiled static AD PPL (`ModelBuilder`, `CompiledBayesModel`, `BayesFormulaModel`):** automatic unconstrained bijectors with exact log-Jacobians, formula-driven hierarchical PPL (`BayesFormulaModel`, 6 families, auto-scaled priors, NCP + posterior predictive), scalar/vector/simplex/ordered/LKJ-Cholesky priors, `PrevalidatedMat` fused linear-model likelihoods, and zero-allocation reverse-mode gradient evaluation.
- **MCMC samplers:** dynamic multinomial NUTS with score-informed `FisherDiag` (default) and $O(dk)$ `LowRank` mass-matrix adaptation, randomized-halving `sample_walnuts`, unadjusted isokinetic `sample_mclmc` (`MclmcDiagnostics`), static HMC, coordinate-wise Slice Sampling, and Adaptive Random-Walk Metropolis-Hastings.
- **Variational, Sparse Laplace &amp; SMC inference:** Mean-Field &amp; Full-Rank ADVI, multi-path Pathfinder with PSIS resampling, dense MAP + Laplace &amp; TMB-grade sparse marginal Laplace (`eval_marginal_laplace`/`fit_marginal_laplace`), and adaptive-tempering Sequential Monte Carlo (SMC) with marginal likelihood estimation.
- **ArviZ-grade diagnostics &amp; calibration:** rank-normalized split R-hat, FFT Bulk &amp; Tail ESS, MCSE, HDI/ETI, Energy BFMI, PSIS-LOO, WAIC, Bayesian stacking/Pseudo-BMA model comparison, Bayes factors, Savage-Dickey density ratio, prior/posterior predictive checks, `sbc_check`, `loo_pit`, and `ess_adjusted_bh_test`.

## Usage

```toml
[dependencies]
so-bayes = "0.8.0"
```

## Documentation

- API docs: <https://docs.rs/so-bayes>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
