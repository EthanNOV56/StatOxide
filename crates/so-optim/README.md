# so-optim

[![Crates.io](https://img.shields.io/crates/v/so-optim.svg)](https://crates.io/crates/so-optim)
[![docs.rs](https://docs.rs/so-optim/badge.svg)](https://docs.rs/so-optim)

Pure-Rust numerical optimization kernel for [StatOxide](https://github.com/EthanNOV56/StatOxide).

## Capabilities

- **1D root-finding & minimization:** Brent's method, Golden-section/Brent 1D minimization.
- **Derivative-free & smooth unconstrained/boxed solvers:** Nelder-Mead, Powell, Strong-Wolfe BFGS, L-BFGS, L-BFGS-B, Trust-Region Newton-CG, Levenberg-Marquardt nonlinear least squares.
- **Statistical & regularized solvers:** QR-stabilized IRLS, cyclic ElasticNet coordinate descent (`solve_elastic_net_cd`), accelerated proximal gradient (FISTA).
- **Conic / constrained programming:** Mehrotra predictor-corrector interior-point LP (`solve_lp`), quantile regression LP (`solve_quantile_lp`), and convex QP (`solve_qp`).

## Usage

```toml
[dependencies]
so-optim = "0.6.0"
```

## Documentation

- API docs: <https://docs.rs/so-optim>
- Repository: <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
