# so-panel

[![Crates.io](https://img.shields.io/crates/v/so-panel.svg)](https://crates.io/crates/so-panel)
[![docs.rs](https://docs.rs/so-panel/badge.svg)](https://docs.rs/so-panel)

Pure-Rust panel econometrics, instrumental variables, equation systems, and quasi-experimental causal inference for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **Panel models &amp; `fixest` parity:** multi-way HDFE fixed-effects OLS (`FeOlsModel`), HDFE GLM/PPML/NegBin (`FeGlmModel`, `FePoissonModel`, `FeNegBinModel` with 2-stage CGZ separation detection), varying slopes, `FixestMulti` (`sw`/`csw`/multi-LHS/`split`/`fsplit` + `etable`), $O(BN)$ FWL randomization inference (`ritest_feols`/`ritest_ols`), Random Effects (Swamy-Arora/Walhus/Amemiya), Pooled/Between/First-Difference OLS, Arellano-Bond &amp; Blundell-Bond Dynamic Panel GMM, Hausman &amp; Pesaran CD tests, multi-way clustered &amp; Driscoll-Kraay SEs (with explicit refusal for absorbed-FE `HC2`–`HC4`).
- **Instrumental variables & systems:** 2SLS, LIML, Fuller, two-step/iterated GMM, CUE, Anderson-Rubin/Kleibergen-Paap/Sargan-Hansen/C-statistic diagnostics, SUR, 3SLS, and Fama-MacBeth.
- **Quasi-experimental designs:** staggered Difference-in-Differences (Callaway & Sant'Anna, Sun & Abraham incl. `sunab()`, Borusyak-Jaravel-Spiess imputation), Event Study & HonestDiD sensitivity, Synthetic Control, Augmented Synthetic Control, Synthetic DiD (SDID), and sharp/fuzzy RDD with Cattaneo-Jansson-Ma density tests.

## Usage

```toml
[dependencies]
so-panel = "0.8.0"
```

## Documentation

- API docs: <https://docs.rs/so-panel>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
