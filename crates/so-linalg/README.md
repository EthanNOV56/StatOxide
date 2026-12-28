# so-linalg

[![Crates.io](https://img.shields.io/crates/v/so-linalg.svg)](https://crates.io/crates/so-linalg)
[![docs.rs](https://docs.rs/so-linalg/badge.svg)](https://docs.rs/so-linalg)

Authoritative pure-Rust dense, sparse, banded, matrix-equation, and high-dimensional fixed-effects (HDFE) linear algebra kernel for [StatOxide](https://github.com/EthanNOV56/StatOxide), isolating LinearSpan behind a single workspace boundary.

`so-linalg` uses [LinearSpan](https://github.com/EthanNOV56/LinearSpan) `0.1.6`, providing equilibrated QR, LU, and Cholesky solvers, real and generalized symmetric spectra, `PrevalidatedMat` / gradual-underflow GEMV (`dot_gradual`, `gemv_gradual_into`), `LowRankWoodbury` &amp; `LowRankPlusDiag::with_diag`, 3-phase `SymbolicSparseCholesky`/`SparseCholesky`/`SparseSelInv`, checked dense/triangular/packed operations, matrix-free SPD conjugate gradient, and exact-replay grouped reductions behind one dependency boundary (replacing `faer` from `0.4.0`–`0.6.0`).

## Capabilities

- **Dense factorizations:** column-pivoted QR least squares (`ColPivQrSolver`), SVD &amp; pseudoinverse (`SvdSolver`), Cholesky (`CholeskySolver`), LU (`LuSolver`), symmetric eigendecomposition (`SymEigSolver`, `participation_ratio`, `nearest_psd_with_rel_floor_in_place`).
- **Sparse &amp; banded solvers:** `SparseCsc`, 3-phase `SymbolicSparseCholesky` / `SparseCholesky` / `SparseSelInv` + `sparse_spd_trace_ainv_b`, banded SPD Cholesky solver (`solve_banded_spd`).
- **Matrix equations &amp; structured updates:** discrete Lyapunov &amp; Sylvester solvers, `LowRankWoodbury`, `LowRankPlusDiag::with_diag`, `PrevalidatedMat`, and `shrink_off_diagonal_in_place`.
- **HDFE projection:** $O(N)$ 2-core XOR peeling, weighted active demeaning, continuous varying slopes (`HdfeSlopeSpec`), and alternating projections / CG multi-way fixed-effects demeaning (`HdfeSpec`) with exact absorbed degrees of freedom.

## Usage

```toml
[dependencies]
so-linalg = "0.8.0"
```

## Documentation

- API docs: <https://docs.rs/so-linalg>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
