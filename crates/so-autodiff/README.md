# so-autodiff

[![Crates.io](https://img.shields.io/crates/v/so-autodiff.svg)](https://crates.io/crates/so-autodiff)
[![docs.rs](https://docs.rs/so-autodiff/badge.svg)](https://docs.rs/so-autodiff)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/EthanNOV56/StatOxide#license)

**Standalone pure-Rust scientific automatic differentiation** from the [StatOxide](https://github.com/EthanNOV56/StatOxide) numerical kernel.

- **`#![forbid(unsafe_code)]`, zero `build.rs`, zero C++/LLVM/libtorch/tensor-runtime bloat:** Compiles cleanly as a lightweight pure-Rust crate with deterministic IEEE-754 `f64` semantics.
- **Forward-mode `Dual` &amp; unified second-order `HyperDual` (`Dual2`):** Exact first-order tangents (`forward_grad`) and exact mixed second partial derivatives / dense Hessians (`forward_hessian`, `forward_value_grad_hessian`) over elementary and tail-stable statistical primitives (`lgamma`, `digamma`, `erf`, `erfc`, `norm_cdf`, `log_ndtr`, `log_norm_sf`, `softplus`, `expit`, `logit`, Laplace-CF `log_ndtr_deriv3` — accurate and finite deep into extreme tails such as $x = -1000$).
- **Static compiled reverse-mode `CompiledGraph` + zero-allocation `EvalWorkspace`:** Build a computation DAG once with `GraphBuilder`, apply constant folding and dead-code elimination, and evaluate values and reverse-mode gradients repeatedly inside pre-allocated `EvalWorkspace` buffers with **zero heap allocation** per NUTS/WALNUTS/MCLMC leapfrog or L-BFGS iteration (plus mutable `data_slot` inputs and `PrevalidatedMat` fused GLM GEMV).
- **Fused statistical &amp; linear-algebra primitives:** Fused $N$-observation log-density nodes (`normal_logpdf_sum`, `linear_normal_logpdf_sum`, `linear_bernoulli_logit_logpmf_sum`), stable `logsumexp`, `dot`, `linear_combination`, fixed-Cholesky quadratic form (`quad_form_inv_chol`), and exact reverse-mode **packed lower-triangular Cholesky pullback** (`sym_cholesky_logdet`, `cholesky_logdet_and_quad`, Murray 2016) for covariance-parameterized multivariate likelihoods.
- **Exact $O(|G|)$ Forward-over-Reverse HVP, Sparse Hessian Coloring &amp; Third-Order Directional Derivatives:** Supports Trust-Region Newton-CG, dense/sparse Laplace approximations (Bloom-filter sparsity detection + Powell–Toint symmetric star coloring + zero-alloc `eval_third_dir`), and second-order diagnostics without finite-difference step tuning.
- **Extensible `ComputeBackend` trait:** Executes natively via zero-overhead `CpuBackend` while isolating graph representation from future SIMD/accelerator execution engines.

---

## Installation

```toml
[dependencies]
so-autodiff = "0.8.0"
```

---

## Quickstart

### 1. Forward-Mode `Dual` &amp; Second-Order `HyperDual`

```rust
use so_autodiff::{Dual, HyperDual, forward_grad, forward_value_grad_hessian};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = [1.5, -0.75];

    // Exact value and gradient via Dual numbers
    let (val, grad) = forward_grad(
        |p: &[Dual]| (p[0].square() + p[1].exp()).ln() + p[0].log_ndtr(),
        &x,
    )?;

    // Exact value, gradient, and 2x2 Hessian via HyperDual numbers
    let (val2, grad2, hess) = forward_value_grad_hessian(
        |p: &[HyperDual]| (p[0].square() + p[1].exp()).ln() + p[0].log_ndtr(),
        &x,
    )?;

    assert!((val - val2).abs() < 1e-14);
    assert!((grad[0] - grad2[0]).abs() < 1e-13);
    assert!(hess[(0, 0)].is_finite() && hess[(0, 1)].is_finite());
    Ok(())
}
```

### 2. Static Compiled Reverse-Mode `CompiledGraph`, Zero-Alloc `EvalWorkspace` &amp; Exact HVP

```rust
use so_autodiff::GraphBuilder;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Build a Bayesian normal log-posterior once (reparameterized via log_sigma)
    let obs = [1.8, 2.1, 2.4, 1.9, 2.3, 2.0];
    let mut gb = GraphBuilder::new();
    let mu = gb.param("mu");
    let log_sigma = gb.param("log_sigma");
    let sigma = gb.exp(log_sigma);

    // Fused N-observation normal log-likelihood + Gaussian prior kernel
    let ll = gb.normal_logpdf_sum(mu, sigma, &obs)?;
    let mu_sq = gb.square(mu);
    let neg_half = gb.constant(-0.5);
    let prior = gb.mul(neg_half, mu_sq);
    let log_post = gb.add(ll, prior);

    // Compile with constant folding + dead-code elimination
    let graph = gb.compile(log_post)?;
    let mut ws = graph.new_workspace();

    // Hot loop: zero heap allocations per evaluation
    let theta = [2.0, -1.2];
    let (val, grad_ref) = graph.eval_value_and_grad(&theta, &mut ws)?;
    let grad = grad_ref.to_vec();
    let (_v, _g, hvp) = graph.eval_hvp(&theta, &[1.0, 0.5], &mut ws)?;

    println!("log_post = {val:.6}, grad = {grad:?}, H*v = {hvp:?}");
    Ok(())
}
```

---

## Capability Summary

| Layer | Key Types / Entry Points | Typical Use Cases |
| :--- | :--- | :--- |
| **Forward AD** | `Dual`, `HyperDual`, `forward_grad`, `forward_hessian`, `forward_value_grad_hessian` | Low-dimensional custom MLEs, piecewise-smooth objectives (e.g., Huber loss), exact Hessian oracle checks |
| **Compiled Reverse AD** | `GraphBuilder`, `Var`, `CompiledGraph`, `EvalWorkspace` | Medium-to-high-dimensional gradients in HMC/NUTS, ADVI, Pathfinder, L-BFGS-B, and `so-r2`-lowered R estimators |
| **Matrix &amp; Fused Kernels** | `sym_cholesky_logdet`, `cholesky_logdet_and_quad`, `quad_form_inv_chol`, `normal_logpdf_sum`, `linear_normal_logpdf_sum`, `linear_bernoulli_logit_logpmf_sum` | Multivariate normal / LKJ / hierarchical models and large-*N* GLM / Bayesian likelihoods without per-observation graph blow-up |
| **Second-Order HVP** | `CompiledGraph::eval_hvp`, `CompiledGraph::eval_hessian` | Trust-Region Newton-CG, Laplace covariance inversion, Fisher information checks |
| **Execution Backend** | `ComputeBackend`, `CpuBackend` | Zero-overhead CPU tape evaluation with clean backend isolation |

---

## Documentation &amp; Links

- **API Documentation:** <https://docs.rs/so-autodiff>
- **Documentation Site:** <https://statoxide.ethannov56.dev>
- **Algorithm Design Note:** [Autodiff Graph Derivation](https://github.com/EthanNOV56/StatOxide/blob/main/docs/developer/algorithms/kernel/autodiff-graph.md)
- **Crate Specification:** [so-autodiff Specification](https://github.com/EthanNOV56/StatOxide/blob/main/docs/developer/specifications/kernel/so-autodiff.md)
- **Workspace Repository:** <https://github.com/EthanNOV56/StatOxide>

## License

Dual-licensed under [Apache-2.0](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-APACHE) OR [MIT](https://github.com/EthanNOV56/StatOxide/blob/main/LICENSE-MIT).
