# so-linalg

[![Crates.io](https://img.shields.io/crates/v/so-linalg.svg)](https://crates.io/crates/so-linalg)
[![docs.rs](https://docs.rs/so-linalg/badge.svg)](https://docs.rs/so-linalg)

Authoritative pure-Rust dense, sparse, banded, matrix-equation, and high-dimensional fixed-effects (HDFE) linear algebra kernel for [StatOxide](https://github.com/EthanNOV56/StatOxide), isolating [`faer`](https://crates.io/crates/faer) behind a single workspace boundary.

## Capabilities

- **Dense factorizations:** column-pivoted QR least squares (`ColPivQrSolver`), SVD & pseudoinverse (`SvdSolver`), Cholesky (`CholeskySolver`), LU (`LuSolver`), symmetric eigendecomposition (`SymEigSolver`).
- **Sparse & banded solvers:** `SparseCsc`, banded SPD Cholesky solver (`solve_banded_spd`).
- **Matrix equations:** discrete Lyapunov & Sylvester solvers for state-space and VAR models.
- **HDFE projection:** alternating projections / CG multi-way fixed-effects demeaning (`HdfeSpec`) with exact connected-component degree-of-freedom accounting.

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
