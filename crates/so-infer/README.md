# so-infer

[![Crates.io](https://img.shields.io/crates/v/so-infer.svg)](https://crates.io/crates/so-infer)
[![docs.rs](https://docs.rs/so-infer/badge.svg)](https://docs.rs/so-infer)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/EthanNOV56/StatOxide#license)

Composable three-paradigm statistical inference kernel (`#![forbid(unsafe_code)]`) for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Installation

```toml
[dependencies]
so-infer = "0.8.0"
```

## Capabilities

- **Model-agnostic AD post-estimation (`so_infer::post`, [ADR-006](https://github.com/EthanNOV56/StatOxide/blob/main/docs/developer/decisions/ADR-006-post-estimation-and-model-tables.md)):** Exact `Dual`/`HyperDual` `datagrid`, `predictions`/`avg_predictions`, `comparisons`/`avg_comparisons`, `slopes`/`avg_slopes`, nonlinear `hypotheses` + Schuirmann TOST, $O(Np)$ `SingleIndexPredictor` fast paths, and `ComposablePostStage` (`Conditional`/`Unconditional`) pullbacks + resampling/posterior adapters.
- **Root sample identity &amp; time axis (`Sample`, `Rows`):** Unique integer unit keys, optional one-way cluster coding, optional regular integer `TimeAxis` (`Sample::with_time_axis`, zero-allocation `Rows::validate_regular_time_axis`), explicit selection/reordering (`Sample::select`), and composable masking (`Rows::filter`) with nominal allocation identity.
- **First-order multi-stage protocol (`Estimate`, `StageIdentity`, `UpstreamPullback`, `GeneratedColumn`, `LeafInfo`):** Validated signed unit contributions with $O(1)$ immutable cloning, eager scalar arithmetic (`+`, `-`, `*`, `/` and reverse constants), two-part scalar center tracking, deduplicated random-denominator stability gating (`UnstableDenominator`), exact cancellation detection (`Degenerate`), reverse-mode multi-stage pullbacks, and row-tiled streaming batch contrasts (`HC0`, `CR0`, `HAC`, and panel `DriscollKraay` with Bartlett / Parzen / full-lag Bochner-PSD Quadratic Spectral kernels and Newey–West 1994 / Andrews 1991 automatic bandwidth selectors).
- **Cross-domain paired resampling (`ResamplingPlan`, `BootstrapEstimate`, `BootstrapJointEstimate`):** Nominal-identity $O(m)$-scratch counter-keyed ChaCha8 resampling (`IidUnits`, `OneWayCluster`, `MovingBlock`, `CircularBlock`, `Stationary`) with paired arithmetic, jackknife acceleration, and pole-guarded BCa / Percentile / Basic / Normal / NormalBC intervals.
- **Joint Bayesian posterior pairing (`PosteriorDrawPlan`, `PosteriorEstimate`):** Nominal 2D `(n_chains, n_draws)` chain-preserving posterior algebra with Vehtari et al. (2021) split rank-normalized $\hat{R}$, Bulk-/Tail-ESS, MCSE, ETI/HPD intervals, stuck-chain safety, and Cauchy zero-straddling denominator protection.
- **Unified structured `EvidenceReport` (`EVIDENCE_SCHEMA_VERSION = 1`):** Compact `serde`-serializable audit artifact separating mechanically verified checks (`verified_checks`) from untestable scientific/sampling assumptions (`unverified_assumptions`) without leaking raw unit IDs or draw arrays.

## Documentation &amp; Links

- **Documentation Site:** <https://statoxide.ethannov56.dev>
- **API Documentation:** <https://docs.rs/so-infer>
- **ADR-003:** [Composable Inference Architecture](https://github.com/EthanNOV56/StatOxide/blob/main/docs/developer/decisions/ADR-003-composable-inference.md)
- **Workspace Repository:** <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
