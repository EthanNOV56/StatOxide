# so-learners

[![Crates.io](https://img.shields.io/crates/v/so-learners.svg)](https://crates.io/crates/so-learners)
[![docs.rs](https://docs.rs/so-learners/badge.svg)](https://docs.rs/so-learners)

100% pure-Rust nuisance learners, CART decision trees, Honest Random Forests, Generalized Random Forests (GRF), and Histogram GBDT for [StatOxide](https://github.com/EthanNOV56/StatOxide) — with zero C/C++ FFI dependencies.

## Capabilities

- **Linear & spline learners:** Ridge, ElasticNet/Lasso, penalized logistic regression, and spline GAM regressors/classifiers.
- **Trees & ensembles:** CART regression/classification trees and Breiman & Honest Random Forests backed by [`arborsum-core`](https://crates.io/crates/arborsum-core) and [`arborsum-forest`](https://crates.io/crates/arborsum-forest) (`0.2.1`) with deterministic per-tree seeds (`SoRng`).
- **Histogram GBDT:** histogram gradient boosted trees for regression (`Squared`, `Huber`, `Quantile`) and binary classification (`HistGbdtRegressor`, `HistGbdtClassifier`), backed by the pure-Rust [`arborsum-gbdt`](https://crates.io/crates/arborsum-gbdt) (`0.2.1`) native `f64` engine with monotone constraints and holdout early stopping.
- **Generalized Random Forests (GRF):** Athey-Tibshirani-Wager honest Regression, Quantile, Causal, and Instrumental-Variable forests (`GrfCausalForest`, `GrfQuantileForest`, `GrfIvForest`) delegating exact custom-split forest growth to `arborsum-forest` with bootstrap-of-little-bags variance estimation.

## Usage

```toml
[dependencies]
so-learners = "0.7.0"
```

## Documentation

- API docs: <https://docs.rs/so-learners>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
