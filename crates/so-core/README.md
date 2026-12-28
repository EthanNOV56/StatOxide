# so-core

[![Crates.io](https://img.shields.io/crates/v/so-core.svg)](https://crates.io/crates/so-core)
[![docs.rs](https://docs.rs/so-core/badge.svg)](https://docs.rs/so-core)

Root kernel crate for the [StatOxide](https://github.com/EthanNOV56/StatOxide) statistical computing ecosystem (zero workspace dependencies, no `build.rs`, `#![forbid(unsafe_code)]`).

## Capabilities

- **Typed errors (`SoError`, `SoResult`):** explicit diagnostics for non-finite inputs, rank deficiency, dimension mismatches, and convergence failures.
- **Validation & policies (`MissingPolicy`):** strict NaN/Inf and domain validation helpers.
- **Deterministic RNG (`SoRng`):** zero-dependency pure-Rust ChaCha8 reproducible streams with order-independent stream splitting, counter-keyed replicate streams, 64-bit Lemire indexing, and stratified K-fold/bootstrap samplers.
- **Zero-copy tabular views (`ColumnView`, `TableView`, `Table`, `Weights`):** columnar views and typed `Weights` (`WeightKind::{Frequency, Analytic, Sampling}`) with 0-ULP power-of-two equilibration without forcing a monolithic DataFrame dependency.
- **Unified inference &amp; multi-model table contracts (`HypothesisTest`, `ConfInt`, `VcovKind`, `SummaryTable`, `TabularFit`, `ModelTable`, `etable`, `FitDiagnostics`):** consistent reporting, 5 escaped multi-model renderers (`Console`, `Markdown`, `Latex`, `Html`, `Typst`), and Serde serialization across all domain crates.

## Usage

```toml
[dependencies]
so-core = "0.8.0"
```

Most users should depend on the umbrella crate [`statoxide`](https://crates.io/crates/statoxide).

## Documentation

- API docs: <https://docs.rs/so-core>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
