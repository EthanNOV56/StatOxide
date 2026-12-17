# so-survival

[![Crates.io](https://img.shields.io/crates/v/so-survival.svg)](https://crates.io/crates/so-survival)
[![docs.rs](https://docs.rs/so-survival/badge.svg)](https://docs.rs/so-survival)

Pure-Rust survival and reliability analysis for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **Non-parametric & K-sample tests:** Kaplan-Meier (Greenwood/log-log CIs, median survival, RMST), Nelson-Aalen, Fleming-Harrington, stratified weighted log-rank tests (`G(rho, gamma)` family), and Tarone trend test.
- **Semi-parametric Cox models:** Cox PH (`CoxPhModel`, Breslow/Efron ties, stratification, ElasticNet penalization, robust/clustered Lin-Wei variance, formula support), Andersen-Gill counting-process time-varying Cox (`CoxTimeVarying`), and Grambsch-Therneau `cox.zph` test.
- **Parametric & flexible survival:** Accelerated Failure Time (`AftModel` for Weibull, Log-Normal, Log-Logistic, Exponential, Gamma, Piecewise Exponential with right/left/interval censoring) and Royston-Parmar natural cubic spline models.
- **Competing risks & evaluation:** Aalen-Johansen CIF, Fine-Gray proportional subdistribution hazards, O(n log n) Harrell C-index, Uno IPCW C-index, IPCW Brier & Integrated Brier Score, and time-dependent ROC-AUC.

## Usage

```toml
[dependencies]
so-survival = "0.6.0"
```

## Documentation

- API docs: <https://docs.rs/so-survival>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
