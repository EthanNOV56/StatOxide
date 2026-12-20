# so-panel

[![Crates.io](https://img.shields.io/crates/v/so-panel.svg)](https://crates.io/crates/so-panel)
[![docs.rs](https://docs.rs/so-panel/badge.svg)](https://docs.rs/so-panel)

Pure-Rust panel econometrics, instrumental variables, equation systems, and quasi-experimental causal inference for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **Panel models:** multi-way HDFE fixed-effects OLS (`FeOlsModel`), Random Effects (Swamy-Arora/Walhus/Amemiya), Pooled/Between/First-Difference OLS, Arellano-Bond & Blundell-Bond Dynamic Panel GMM, Hausman & Pesaran CD tests, multi-way clustered & Driscoll-Kraay SEs.
- **Instrumental variables & systems:** 2SLS, LIML, Fuller, two-step/iterated GMM, CUE, Anderson-Rubin/Kleibergen-Paap/Sargan-Hansen/C-statistic diagnostics, SUR, 3SLS, and Fama-MacBeth.
- **Quasi-experimental designs:** staggered Difference-in-Differences (Callaway & Sant'Anna, Sun & Abraham, Borusyak-Jaravel-Spiess imputation), Event Study & HonestDiD sensitivity, Synthetic Control, Augmented Synthetic Control, Synthetic DiD (SDID), and sharp/fuzzy RDD with Cattaneo-Jansson-Ma density tests.

## Usage

```toml
[dependencies]
so-panel = "0.7.0"
```

## Documentation

- API docs: <https://docs.rs/so-panel>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
