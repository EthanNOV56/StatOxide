# so-causal

[![Crates.io](https://img.shields.io/crates/v/so-causal.svg)](https://crates.io/crates/so-causal)
[![docs.rs](https://docs.rs/so-causal/badge.svg)](https://docs.rs/so-causal)

Pure-Rust causal inference for [StatOxide](https://github.com/EthanNOV56/StatOxide): graphical SCM identification, refutation & sensitivity analysis, observational estimators, DoubleML, heterogeneous treatment effects (CATE), and optimal policy learning.

## Capabilities

- **Graphical identification (`CausalGraph`):** ADMG Bayes-Ball d-separation, Markov blanket, Backdoor, Frontdoor, graphical IV discovery, and the complete Shpitser-Pearl (2006) recursive `ID` algorithm.
- **Refutation & sensitivity:** E-values, Cinelli-Hazlett omitted-variable sensitivity, Chernozhukov-Cinelli-Newey-Sharma-Syrgkanis DML sensitivity bounds, and DoWhy-style placebo/random-common-cause/subset/bootstrap/dummy refuters.
- **Observational & DoubleML:** covariate balance SMD, Crump overlap, Abadie-Imbens matching, IPW, AIPW, TMLE, and cross-fitted DoubleML (`DmlPlr`, `DmlPliv`, `DmlIrm`, `DmlIivm`, `DmlDid`, `DmlDidCs`, `DmlSsm`, `DmlApo`) with multiplier bootstrap.
- **CATE & policy learning:** `LinearDml`, `SparseLinearDml`, `NonParamDml`, `CausalForestDml`, `DrLearner`, S/T/X/R-Learners, BLP/GATES/Qini-AUTOC heterogeneity tests, and exact depth-bounded `PolicyTree`.

## Usage

```toml
[dependencies]
so-causal = "0.7.0"
```

## Documentation

- API docs: <https://docs.rs/so-causal>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
