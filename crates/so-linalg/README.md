# so-linalg

[![Crates.io](https://img.shields.io/crates/v/so-linalg.svg)](https://crates.io/crates/so-linalg)
[![docs.rs](https://docs.rs/so-linalg/badge.svg)](https://docs.rs/so-linalg)

Authoritative pure-Rust dense, sparse, banded, matrix-equation, and high-dimensional fixed-effects (HDFE) linear algebra kernel for [StatOxide](https://github.com/EthanNOV56/StatOxide), isolating LinearSpan behind a single workspace boundary.

The development branch uses [LinearSpan](https://github.com/EthanNOV56/LinearSpan) `0.1.4`, providing equilibrated QR, LU, and Cholesky solvers, real and generalized symmetric spectra, checked dense/triangular/packed operations, matrix-free SPD conjugate gradient, and exact-replay grouped reductions behind one dependency boundary. The published `0.6.0` release on crates.io uses `faer`.

## Capabilities

- **Dense factorizations:** column-pivoted QR least squares (`ColPivQrSolver`), SVD & pseudoinverse (`SvdSolver`), Cholesky (`CholeskySolver`), LU (`LuSolver`), symmetric eigendecomposition (`SymEigSolver`).
- **Sparse & banded solvers:** `SparseCsc`, banded SPD Cholesky solver (`solve_banded_spd`).
- **Matrix equations:** discrete Lyapunov & Sylvester solvers for state-space and VAR models.
- **HDFE projection:** alternating projections / CG multi-way fixed-effects demeaning (`HdfeSpec`) with exact absorbed degrees of freedom for one or two dimensions and a pairwise estimate for higher dimensions.

## Usage

```toml
[dependencies]
so-linalg = "0.6.0"
```

## Documentation

- API docs: <https://docs.rs/so-linalg>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
