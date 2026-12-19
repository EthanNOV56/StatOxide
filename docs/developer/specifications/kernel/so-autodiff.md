# Crate Specification: `so-autodiff`

**Tier:** `kernel` (Rank 0) &bull; **Wave:** Wave 1 &bull; **Status:** Shipped (`0.4.0`)

`so-autodiff` is StatOxide's pure-Rust automatic differentiation kernel. It delivers forward-mode exact first- and second-order differentiation (`Dual` and `HyperDual`) alongside a static compiled reverse-mode tape (`GraphBuilder` &rarr; `CompiledGraph`) with zero-allocation hot evaluation, fused statistical and Cholesky primitives, and exact Forward-over-Reverse Hessian-Vector Products (HVPs).

---

## 1. Scope & Non-Goals

### In Scope

1. **Forward-Mode Exact Differentiation (`dual`):**
   - `Dual` ($a + b\varepsilon$, $\varepsilon^2 = 0$) and `HyperDual` ($v + d_1\varepsilon_1 + d_2\varepsilon_2 + d_{12}\varepsilon_1\varepsilon_2$, $\varepsilon_1^2 = \varepsilon_2^2 = 0$, $\varepsilon_1\varepsilon_2 \ne 0$) with complete arithmetic operator overloading (`+`, `-`, `*`, `/`, unary `-`, assign ops, `f64` interop, `Sum`/`Product`).
   - Full elementary and statistical special-function differentiation: `abs`, `recip`, `square`, `sqrt`, `powf`, `powi`, `pow`, `exp`, `exp_m1`, `ln`, `ln_1p`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `asin`, `acos`, `atan`, `softplus`, `expit`, `logit`, `lgamma`, `digamma`, `erf`, `erfc`, `norm_cdf`, `log_ndtr`, `log_norm_sf`.
   - Convenience drivers `forward_grad`, `forward_hessian`, and `forward_value_grad_hessian`.
2. **Compiled Static Reverse-Mode Graph (`graph`):**
   - `Var` lightweight `Copy` handle and `GraphBuilder` for declaring differentiable parameters (`param`, `params`), foldable constants (`constant`), and mutable observed scalars (`data_slot`).
   - Full scalar arithmetic, transcendental, and statistical operations (`add`, `sub`, `mul`, `div`, `neg`, `square`, `sqrt`, `exp`, `ln`, `ln_1p`, `pow_const`, `pow`, `sin`, `cos`, `tanh`, `abs`, `softplus`, `expit`, `logit`, `lgamma`, `log_ndtr`, `log_norm_sf`).
   - Fused vector, linear-algebra, and statistical reduction primitives:
     - `sum`, `logsumexp`, `dot`, `linear_combination`.
     - `quad_form_inv_chol`: fixed-covariance Mahalanobis quadratic form $\|L^{-1} d\|_2^2$ with analytic triangular-solve adjoint $2 \Sigma^{-1} d$.
     - `sym_cholesky_logdet`, `sym_cholesky_quad_form`, `cholesky_logdet_and_quad`: exact unblocked reverse-mode Cholesky pullback differentiating $\ln |A|$ and $d^\top A^{-1} d$ through packed lower-triangular symmetric positive definite matrices $A = L L^\top$.
     - `normal_logpdf_sum`: $O(1)$ per-step fused $N$-observation Normal log-likelihood via Welford sufficient statistics $(\bar{y}, S_{yy})$.
     - `linear_normal_logpdf_sum` and `linear_bernoulli_logit_logpmf_sum`: fused $N$-observation regression log-likelihoods stored in cache-friendly row-major layout as single tape nodes.
   - `GraphBuilder::compile` performing DAG integrity validation, constant folding, power strength reduction (`Pow(a, Const(p)) -> PowConst(a, p)`), dead-code elimination, and flat arena packing into an immutable `Send + Sync` `CompiledGraph`.
   - `EvalWorkspace` pre-allocated once per thread/chain for zero-allocation `eval_value`, `eval_value_and_grad`, and `eval_hvp`, plus `eval_hessian` via $p$ HVP sweeps.
3. **Extensible Compute Backend Seam (`backend`):**
   - `ComputeBackend` trait (`name`, `eval_value`, `eval_value_and_grad`, `eval_hvp`) and zero-overhead `CpuBackend` implementation reserving a clean boundary for future accelerator backends without introducing extra dependencies.

### Explicit Non-Goals

- No dynamic Wengert tracing tape with per-step heap allocation (all MCMC/optimizer loops execute against a compiled static graph and pre-allocated workspace).
- No general-purpose tensor autodiff engine or deep-learning operator zoo (StatOxide focuses on scalar/vector/covariance statistical models and PPL log-posteriors).
- No optimization routines (`so-optim`), probability distributions (`so-dist`), or MCMC samplers (`so-bayes`).
- No direct `linearspan` or `libm` dependencies (all special functions flow through `so-special`, all matrix types through `so-linalg`).
- No `unsafe` code anywhere in the crate (`#![forbid(unsafe_code)]`).

### Dependency Boundary

Enforced mechanically by [tools/policy.toml](../../../../tools/policy.toml):

- Allowed workspace dependencies: `so-core`, `so-special`, `so-linalg`.
- Allowed external dependencies: none.
- No `build.rs`.

---

## 2. Public Rust API Contract

### Crate-Root Re-Exports (`so_autodiff`)

- `dual`: `Dual`, `HyperDual`, `forward_grad`, `forward_hessian`, `forward_value_grad_hessian`.
- `graph`: `Var`, `GraphBuilder`, `CompiledGraph`, `EvalWorkspace`, `lower_tri_len`, `lower_tri_index`.
- `backend`: `ComputeBackend`, `CpuBackend`.

### Packed Lower-Triangular Matrix Convention

For a $d \times d$ symmetric matrix $A$, `sym_cholesky_logdet`, `sym_cholesky_quad_form`, and `cholesky_logdet_and_quad` expect $d (d + 1) / 2$ variables (`lower_tri_len(d)`) in row-major lower-triangular order:

$$(0, 0),\ (1, 0),\ (1, 1),\ (2, 0),\ (2, 1),\ (2, 2),\ \dots,\ (d-1, d-1),$$

with entry $(i, j)$ ($0 \le j \le i < d$) located at `lower_tri_index(i, j) = i * (i + 1) / 2 + j`. Because each off-diagonal variable $a_{ij}$ ($i > j$) defines both $A_{ij}$ and $A_{ji}$, reverse-mode adjoints return $\partial f / \partial a_{ii}$ on the diagonal and $\partial f / \partial A_{ij} + \partial f / \partial A_{ji}$ below the diagonal (for example, $(A^{-1})_{ii}$ and $2(A^{-1})_{ij}$ for $\ln |A|$).

### Error Taxonomy (`so_core::SoError`)

| Condition | Returned `SoError` Variant |
| :--- | :--- |
| Out-of-bounds/cyclic `Var` in `compile`, empty Cholesky matrix, invalid `data_slot` index/name, `EvalWorkspace` created for a different `CompiledGraph`, Bernoulli target $y_i \notin [0, 1]$ | `SoError::InvalidInput` |
| Mismatched parameter/tangent vector length, non-square Cholesky factor, mismatched `dot`/`linear_combination`/`quad_form_inv_chol`/regression slice lengths | `SoError::DimensionMismatch` |
| Any `NaN`, `+inf`, or `-inf` in `params`, `tangent`, `weights`, `data`, `x`, `y`, `chol_lower`, or `data_slot` values | `SoError::NonFiniteInput` |
| Non-positive pivot during `sym_cholesky_logdet` / `sym_cholesky_quad_form` or non-positive diagonal in `quad_form_inv_chol` | `SoError::SingularMatrix` |
| Domain violations during evaluation (`sqrt` of negative, `ln` of $\le 0$, `ln_1p` of $\le -1$, `logit` outside $(0, 1)$, division by zero, Normal $\sigma \le 0$) or non-finite forward/gradient/HVP output | `SoError::NumericalInstability` |

---

## 3. Mathematical & Numerical Invariants

1. **Zero-Allocation Hot Sweeps:** `CompiledGraph::eval_value`, `eval_value_and_grad`, and `eval_hvp` perform zero heap allocations when called repeatedly with an `EvalWorkspace` created by `CompiledGraph::new_workspace()`. Workspace compatibility is verified in $O(1)$ via a unique monotonic `graph_id`.
2. **Thread-Safe Graph Sharing:** `CompiledGraph` and `CpuBackend` are `Send + Sync`. Multiple parallel NUTS/HMC chains share a single `&CompiledGraph` while owning independent `EvalWorkspace` instances.
3. **Stable Parameter & Data-Slot Indices Under DCE:** Dead-code elimination and constant folding prune unreachable nodes and constant subtrees while preserving registered parameter indices (`0..n_params()`) and data-slot indices (`0..n_data_slots()`). Unreachable parameters receive exact `0.0` gradients and HVP entries.
4. **Tail-Stable Special-Function Derivatives:**
   - $\frac{d}{dx} \ln \Phi(x) = \phi(x) / \Phi(x)$ evaluates $\sqrt{2/\pi} / \operatorname{erfcx}(-x / \sqrt{2})$ for $x < 0$, cancelling $e^{-x^2/2}$ analytically and preventing $0/0$ across extreme left tails ($x = -40, -1000, -10^6$).
   - $\frac{d^2}{dx^2} \ln \Phi(x) = -r(x)(x + r(x))$ transitions to its convergent-precision asymptotic expansion for $x \le -100$ to avoid catastrophic cancellation in $x + r(x)$.
   - $\frac{d}{dx} \operatorname{expit}(x)$ evaluates $\operatorname{expit}(x) \operatorname{expit}(-x)$ and $\frac{d}{dx} \tanh(x)$ evaluates $1 / \cosh^2(x)$ for $|x| > 1$, preventing cancellation in saturated tails.
5. **Cancellation-Free Fused Likelihoods:**
   - `normal_logpdf_sum` computes $(\bar{y}, S_{yy})$ via Welford's one-pass algorithm, yielding exact $O(1)$ evaluation, gradient, and HVP per leapfrog step.
   - `linear_normal_logpdf_sum` evaluates residuals $r_i = x_i^\top \beta - y_i$ directly over contiguous row-major data rather than forming normal equations $X^\top X$.
6. **Exact Forward-over-Reverse HVP:** `eval_hvp` runs the compiled forward and reverse passes over `Dual` numbers, yielding exact $\bigl(f(x), \nabla f(x), \nabla^2 f(x)\, v\bigr)$ in $O(|G|)$ time for every scalar, vector, Cholesky, and fused likelihood operation. Detailed derivations live in [Autodiff Graph Algorithm Note](../../algorithms/kernel/autodiff-graph.md).

---

## 4. Surface Exposure Contract

- **Kernel & Domain Consumers:** `so-optim`, `so-dist` (`ad_logprob`), and `so-bayes` consume `GraphBuilder` / `CompiledGraph` / `EvalWorkspace` / `Dual` for compiled log-posterior graphs, NUTS/HMC, ADVI, Pathfinder, and exact-HVP Laplace approximations.
- **Rust Umbrella (`statoxide`) & Python Facade (`so-py`):** Re-exported in Rust as `statoxide::autodiff` behind the `autodiff` Cargo feature (included in `kernel` and default `full`), with `CompiledGraph`, `Dual`, `EvalWorkspace`, `GraphBuilder`, `HyperDual`, and `Var` in `statoxide::prelude`. In Python, `so-autodiff` powers compiled probabilistic graphs via `statoxide.bayes` (`ModelBuilder`, `CompiledModel`) and `statoxide.bayes_dsl.Model` (`so.bayes_dsl`).

---

## 5. Oracle Verification Plan

Verification tolerances follow [Verification & Oracles](../../architecture/verification-and-oracles.md) ($\le 10^{-10}$ against high-order finite differences, $\le 10^{-12}$ between forward-mode and reverse-mode exact derivatives):

| Routine | Reference Oracle / Identity | Target Tolerance |
| :--- | :--- | :--- |
| `Dual` / `HyperDual` elementary & special ops | 4-point central finite differences ($O(h^4)$) + analytical identities | $\le 10^{-10}$ (FD), $\le 10^{-13}$ (`Dual` vs `HyperDual`) |
| `log_ndtr` extreme left tail ($x \in \{-40, -150, -1000\}$) | Analytic inverse Mills ratio & asymptotic expansion for $f, f', f''$ | $\le 10^{-11}$ (val/grad), $\le 10^{-10}$ (2nd deriv) |
| All `CompiledGraph` scalar & fused vector ops | `Dual` forward-mode & 4-point central FD; `HyperDual` exact Hessian | $\le 10^{-12}$ (`Dual`), $\le 10^{-10}$ (FD & Hessian) |
| `sym_cholesky_logdet` & `cholesky_logdet_and_quad` | `so_linalg::CholeskySolver::{log_det, inverse}` + explicit 3x3 `HyperDual` Cholesky | $\le 10^{-12}$ (value/grad), $\le 10^{-10}$ (Hessian) |
| `eval_hvp` & `eval_hessian` (Rosenbrock, logistic, hierarchical normal) | Exact `HyperDual` Hessian & $H v$ product | $\le 10^{-10}$ |
| DCE, constant folding, `data_slot`, zero-allocation workspace | Exact node count reduction, exact `0.0` unused grad, invariant `buffer_capacities()` across 200 calls | Exact |

---

[Architecture Overview](../../architecture/overview.md) &bull; [ADR-001](../../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [Autodiff Graph Algorithm Note](../../algorithms/kernel/autodiff-graph.md) &bull; [Crate Specifications](../README.md)
