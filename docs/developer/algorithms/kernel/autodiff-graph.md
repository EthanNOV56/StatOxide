# Algorithm Design Note: Dual/Hyper-Dual Arithmetic, Static Compiled Reverse-Mode AD, Cholesky Pullback & Forward-over-Reverse HVP

**Crates:** `so-autodiff` &bull; **Specification:** [so-autodiff.md](../../specifications/kernel/so-autodiff.md)

This design note documents the mathematical derivations, numerical stability safeguards, memory layout, and complexity profile of `so-autodiff`:

1. Forward-mode `Dual` and `HyperDual` algebras and tail-stable special-function derivatives.
2. Static compiled reverse-mode DAG architecture with constant folding, dead-code elimination, flat arenas, and zero-allocation workspaces.
3. Fused $N$-observation likelihood primitives (Welford sufficient-statistic Normal & direct row-major regression).
4. Exact unblocked reverse-mode Cholesky pullback for $\ln |A|$ and $d^\top A^{-1} d$.
5. Exact Forward-over-Reverse Hessian-Vector Products (HVPs) via `Dual` tape execution.

---

## 1. Problem Statement & Notation

Given a smooth scalar statistical objective $f: \mathbb{R}^p \to \mathbb{R}$ (such as a Bayesian log-posterior $\ln p(\theta \mid y)$ or negative log-likelihood), downstream optimizers (`so-optim`) and samplers (`so-bayes`) require repeated evaluation of:

- Value and gradient $\bigl(f(\theta), \nabla f(\theta)\bigr)$ thousands to millions of times along HMC/NUTS leapfrog trajectories or L-BFGS line searches.
- Directional second derivatives (Hessian-Vector Products) $H(\theta) v = \nabla^2 f(\theta) v$ for Newton-CG, trust-region solvers, and Riemannian/preconditioned sampling.
- Full exact Hessians $\nabla^2 f(\theta) \in \mathbb{R}^{p \times p}$ for Laplace approximations, Pathfinder covariance estimates, and observed Fisher information standard errors.

---

## 2. Mathematical Derivation & Stability Analysis

### 2.1 Dual & Hyper-Dual Algebras

A first-order dual number $x = x_0 + \dot{x}\varepsilon$ lies in $\mathbb{R}[\varepsilon]/(\varepsilon^2)$. Any smooth univariate map satisfies $f(x_0 + \dot{x}\varepsilon) = f(x_0) + f'(x_0)\dot{x}\varepsilon$ identically.

A second-order hyper-dual number (Fike & Alonso 2011) lies in $\mathbb{R}[\varepsilon_1, \varepsilon_2]/(\varepsilon_1^2, \varepsilon_2^2)$:

$$x = x_0 + d_1\varepsilon_1 + d_2\varepsilon_2 + d_{12}\varepsilon_1\varepsilon_2, \qquad \varepsilon_1^2 = \varepsilon_2^2 = 0,\quad \varepsilon_1\varepsilon_2 = \varepsilon_2\varepsilon_1 \ne 0.$$

Writing $\Delta = d_1\varepsilon_1 + d_2\varepsilon_2 + d_{12}\varepsilon_1\varepsilon_2$, we have $\Delta^2 = 2 d_1 d_2 \varepsilon_1\varepsilon_2$ and $\Delta^k = 0$ for all $k \ge 3$. Therefore, the Taylor expansion of any twice-differentiable univariate function terminates **exactly** at degree 2:

$$f(x_0 + \Delta) = f(x_0) + f'(x_0) d_1 \varepsilon_1 + f'(x_0) d_2 \varepsilon_2 + \bigl(f'(x_0) d_{12} + f''(x_0) d_1 d_2\bigr)\varepsilon_1\varepsilon_2.$$

Seeding $x_i$ with $\varepsilon_1$ and $x_j$ with $\varepsilon_2$ evaluates $\frac{\partial^2 f}{\partial x_i \partial x_j}$ to full machine precision with zero step-size tuning and zero subtractive cancellation. For division $q = a / b$, solving $q b = a$ sequentially by component avoids squaring or cubing $b_0$:

$$q_0 = \frac{a_0}{b_0}, \qquad q_1 = \frac{a_1 - q_0 b_1}{b_0}, \qquad q_2 = \frac{a_2 - q_0 b_2}{b_0}, \qquad q_{12} = \frac{a_{12} - q_1 b_2 - q_2 b_1 - q_0 b_{12}}{b_0}.$$

### 2.2 Extreme-Tail Stability for Statistical Primitives

Naively differentiating statistical functions produces catastrophic cancellation or $0/0$ in tails reached during MCMC warm-up or MLE line searches:

1. **Inverse Mills Ratio $\frac{d}{dx}\ln \Phi(x) = \phi(x) / \Phi(x)$:**
   For $x < -38$, both $\phi(x)$ and $\Phi(x)$ underflow IEEE-754 `f64` subnormals to `0.0`, producing `0.0 / 0.0 = NaN`. Using $\Phi(x) = \frac{1}{2} e^{-x^2/2} \operatorname{erfcx}(-x / \sqrt{2})$, the Gaussian factor $e^{-x^2/2}$ cancels analytically:
   $$r(x) = \frac{\phi(x)}{\Phi(x)} = \frac{\sqrt{2 / \pi}}{\operatorname{erfcx}(-x / \sqrt{2})} \qquad (x < 0).$$
   Because `so_special::erfcx` evaluates Laplace's continued fraction for large positive arguments, $r(x)$ remains finite and accurate to 14–15 digits even at $x = -10^6$. For $x \ge 0$, $\Phi(x) \in [0.5, 1]$ never underflows, so $\phi(x) / \Phi(x)$ is evaluated directly.

2. **Second Derivative of $\ln \Phi(x)$:**
   Differentiating $r(x)$ using $\phi'(x) = -x \phi(x)$ gives $r'(x) = -r(x)(x + r(x))$. As $x = -t \to -\infty$, $r(-t) = t + t^{-1} - 2 t^{-3} + \dots$, causing severe cancellation in $x + r(x) = r(-t) - t \approx t^{-1}$. For $x \le -100$, `so-autodiff` switches to the asymptotic series
   $$r'(-t) = -\left(1 - \frac{1}{t^2} + \frac{6}{t^4} - \frac{50}{t^6} + \frac{518}{t^8} - \frac{6354}{t^{10}}\right),$$
   whose truncation error at $t = 100$ is $\approx 6 \times 10^{-17} < \varepsilon_{\text{mach}}$.

3. **Saturated Sigmoid & Hyperbolic Tangent Derivatives:**
   - For `expit(x)`, writing $p'(x) = \operatorname{expit}(x)\operatorname{expit}(-x)$ and $p''(x) = p q (q - p)$ with $q = \operatorname{expit}(-x)$ avoids rounding $1 - p$ to `0.0` when $x > 37$.
   - For `tanh(x)`, computing $\operatorname{sech}^2(x) = 1 / \cosh^2(x)$ when $|x| > 1$ retains full precision out to $|x| \approx 350$ instead of saturating $1 - \tanh^2(x)$ to `0.0` at $|x| \approx 20$.

4. **Log-Sum-Exp Adjoint:**
   Because $y = \operatorname{logsumexp}(x) \ge \max_i x_i$, the reverse-mode adjoint weights satisfy $\operatorname{softmax}_i(x) = \exp(x_i - y) \in [0, 1]$ with zero overflow and zero auxiliary scratch storage. In `Dual` arithmetic, $(x_i - y).\exp()$ automatically carries the exact softmax Jacobian $\operatorname{softmax}_i(\dot{x}_i - \sum_j \operatorname{softmax}_j \dot{x}_j)$.

### 2.3 Static Compiled Graph vs. Dynamic Wengert Tape

Dynamic tape AD allocates and records a fresh node list on every evaluation, incurring allocation pressure, pointer chasing, and interpreter overhead inside every leapfrog step. StatOxide's `GraphBuilder` builds the statistical model DAG **once**, compiles it via a three-pass pipeline:

1. **Reachability & Topological Validation:** Iterative DFS from `output` confirms every edge satisfies `in_id < node_id` (acyclic, in-bounds).
2. **Constant Folding & Strength Reduction:** Pure-constant expressions fold to single `Const` nodes; `Pow(a, Const(p))` lowers to `PowConst(a, p)` (eliminating `ln(a)` calls and dead exponent nodes).
3. **Second-Pass DCE & Flat Arena Packing:** Unreachable subgraphs and newly dead constant inputs are discarded; remaining operations are packed into a dense `Vec<CompiledOp>` of fixed-size `Copy` nodes indexing flat `var_pool: Vec<usize>` and `f64_pool: Vec<f64>` arenas.

Every subsequent call to `eval_value_and_grad` performs two linear cache-friendly sweeps over pre-allocated arrays in `EvalWorkspace` with **zero heap allocations**.

### 2.4 Fused $N$-Observation Likelihood Primitives

Constructing scalar AD nodes per observation for $N = 100{,}000$ data points produces $\sim 5 N$ tape nodes (~24 MB of values + adjoints), thrashing L2/L3 cache on every NUTS leapfrog step. Fused primitives collapse the entire dataset into **one tape node**:

- **`normal_logpdf_sum` ($O(1)$ per step):** At build time, Welford's one-pass algorithm computes $(\bar{y}, S_{yy} = \sum_{i=1}^N (y_i - \bar{y})^2)$ without $\sum y_i^2 - N\bar{y}^2$ cancellation. Then
  $$\ell(\mu, \sigma) = -N\left(\frac{1}{2}\ln(2\pi) + \ln\sigma\right) - \frac{S_{yy} + N(\mu - \bar{y})^2}{2\sigma^2},$$
  $$\frac{\partial \ell}{\partial \mu} = -\frac{N(\mu - \bar{y})}{\sigma^2}, \qquad \frac{\partial \ell}{\partial \sigma} = \frac{-N + Q / \sigma^2}{\sigma}, \qquad Q = S_{yy} + N(\mu - \bar{y})^2.$$
- **`linear_normal_logpdf_sum` ($O(N p)$ streaming, zero normal-equation squaring):** Stores $X$ contiguously in row-major order and evaluates $r_i = x_i^\top \beta - y_i$ directly, preserving condition number $\kappa(X)$ instead of squaring it to $\kappa(X)^2$ via $X^\top X$:
  $$\frac{\partial \ell}{\partial \beta} = -\frac{1}{\sigma^2} X^\top (X\beta - y), \qquad \frac{\partial \ell}{\partial \sigma} = \frac{-N + \|X\beta - y\|_2^2 / \sigma^2}{\sigma}.$$
- **`linear_bernoulli_logit_logpmf_sum`:** Evaluates $\sum_{i=1}^N (y_i \eta_i - \operatorname{softplus}(\eta_i))$ with gradient $\sum_{i=1}^N (y_i - \operatorname{expit}(\eta_i)) x_i$ and exact Fisher-weighted HVP $-\sum_{i=1}^N p_i(1 - p_i)(x_i^\top \dot{\beta}) x_i$.

### 2.5 Exact Reverse-Mode Cholesky Differentiation

Given a symmetric positive definite $d \times d$ matrix $A$ packed in row-major lower-triangular form $a_{ij}$ ($0 \le j \le i < d$), the forward unblocked Cholesky factorization computes $L$ ($A = L L^\top$):

$$L_{ij} = \frac{1}{L_{jj}} \left(a_{ij} - \sum_{k=0}^{j-1} L_{ik} L_{jk}\right) \quad (j < i), \qquad L_{ii} = \sqrt{a_{ii} - \sum_{k=0}^{i-1} L_{ik}^2}.$$

Reversing these exact statements in strict reverse topological order ($i = d-1 \dots 0$, diagonal before $j = i-1 \dots 0$; Murray 2016) maps any output sensitivity $\bar{L}$ back to $\bar{a}$:

1. **Diagonal ($L_{ii}$):** Let $s = \bar{L}_{ii} / (2 L_{ii})$. Update $\bar{a}_{ii} \mathrel{+}= s$ and $\bar{L}_{ik} \mathrel{+}= -2 s L_{ik}$ for $k < i$.
2. **Off-diagonal ($L_{ij}$, $j = i-1 \dots 0$):** Let $t = \bar{L}_{ij} / L_{jj}$. Update $\bar{a}_{ij} \mathrel{+}= t$, $\bar{L}_{jj} \mathrel{+}= -t L_{ij}$, and for $k < j$: $\bar{L}_{ik} \mathrel{+}= -t L_{jk}$, $\bar{L}_{jk} \mathrel{+}= -t L_{ik}$.

Because the forward sweep reads only the lower triangle $a_{ij}$ ($i \ge j$), the reverse sweep automatically accumulates the exact symmetry factor of 2 on strictly lower-triangular entries:

- For **`sym_cholesky_logdet`** ($\Phi(L) = 2 \sum_i \ln L_{ii}$): seed $\bar{L}_{ii} = 2 \bar{y} / L_{ii}$ and $\bar{L}_{ij} = 0$ ($i > j$). The pullback yields $\bar{a}_{ii} = \bar{y}(A^{-1})_{ii}$ and $\bar{a}_{ij} = 2\bar{y}(A^{-1})_{ij}$ ($i > j$).
- For **`sym_cholesky_quad_form`** ($q = \|z\|_2^2$ with $L z = d$): solve $L^\top \bar{u} = 2 \bar{q} z$. Then $\bar{d} = \bar{u} = 2\bar{q} A^{-1} d$, and differentiating $L z = d$ gives $\bar{L}_{ij} = -\bar{u}_i z_j$ ($i \ge j$), whose Cholesky pullback yields the exact matrix derivative $-(A^{-1} d)(A^{-1} d)^\top$ (with factor 2 on strictly lower-triangular entries).

### 2.6 Exact Forward-over-Reverse Hessian-Vector Products (HVPs)

For a tangent direction $v \in \mathbb{R}^p$, consider the directional curve $\theta(t) = \theta + t v$. The gradient along this curve is $g(t) = \nabla f(\theta + t v)$, whose derivative at $t = 0$ is the exact HVP:

$$\left.\frac{d}{dt}\nabla f(\theta + t v)\right|_{t=0} = \nabla^2 f(\theta)\, v.$$

Because reverse-mode AD computes $g(\theta)$ via a fixed sequence of differentiable arithmetic, special-function, triangular-solve, and Cholesky-pullback operations, simply executing **both the forward pass and the reverse pass in [`Dual`] arithmetic** with parameter seeds $\text{Dual}(\theta_k, v_k)$ propagates `(val, directional_deriv)` forward and `(grad_k, (H v)_k)` backward in a single $O(|G|)$ sweep with zero heap allocation. The full $p \times p$ Hessian is obtained by running $p$ basis-vector HVPs ($v = e_0, \dots, e_{p-1}$) and symmetrizing $\frac{1}{2}(H + H^\top)$.

---

## 3. Complexity & Memory Profile

Let $|G|$ denote the number of live compiled nodes, $p$ the number of parameters, $N$ the observation count of a fused likelihood node, and $d$ the dimension of a Cholesky node:

| Operation | Time Complexity | Workspace Memory | Hot-Call Heap Allocations |
| :--- | :--- | :--- | :--- |
| `forward_grad` (`Dual`) | $O(p \cdot T_f)$ | $O(p)$ | 1 output `Vec` |
| `forward_hessian` (`HyperDual`) | $O(\frac{1}{2} p^2 \cdot T_f)$ | $O(p + p^2)$ | 1 output `Mat` |
| `CompiledGraph::eval_value` | $O(\lvert G \rvert)$ (+ fused kernels) | $O(\lvert G \rvert + d^2)$ | **Zero** |
| `CompiledGraph::eval_value_and_grad` | $O(\lvert G \rvert)$ (+ fused kernels) | $O(\lvert G \rvert + p + d^2)$ | **Zero** |
| `CompiledGraph::eval_hvp` | $O(\lvert G \rvert)$ (~2–3x reverse pass) | $O(\lvert G \rvert + p + d^2)$ | **Zero** |
| `CompiledGraph::eval_hessian` | $O(p \cdot \lvert G \rvert)$ | $O(\lvert G \rvert + p^2 + d^2)$ | Output `(grad, hess)` |
| `normal_logpdf_sum` (per step) | $O(1)$ | $O(1)$ | **Zero** |
| `linear_normal_logpdf_sum` (per step) | $O(N p)$ | $O(1)$ | **Zero** |
| `sym_cholesky_logdet` / `quad_form` | $O(\frac{1}{3} d^3)$ | $O(d^2)$ scratch | **Zero** |

---

## 4. Edge Cases & Degeneracies

| Edge Case | Handling Strategy |
| :--- | :--- |
| Non-finite input parameters, tangent, or `data_slot` | Rejected up front with `SoError::NonFiniteInput` before executing the tape. |
| `EvalWorkspace` passed to a different `CompiledGraph` | Unique `AtomicU64` `graph_id` mismatch immediately returns `SoError::InvalidInput` without out-of-bounds access. |
| Unused parameters eliminated by DCE | Parameter indices remain immutable; unused parameters always receive exact `0.0` gradient and HVP entries. |
| Constant expressions with domain errors (e.g., `ln(-1.0)`) | Constant folding only folds finite results, preserving runtime `SoError::NumericalInstability` reporting. |
| `Pow(a, Const(p))` with negative base `a` and integer `p` | Strength-reduced to `PowConst(a, p)` at compile time so `ln(a)` is never evaluated. |
| Extreme left tail `log_ndtr(-1000.0)` | Inverse Mills ratio via `erfcx` and asymptotic 2nd derivative yield finite, machine-accurate value, gradient, and HVP. |
| Non-SPD matrix in `sym_cholesky_*` | Non-positive Cholesky pivot immediately aborts with `SoError::SingularMatrix`. |
| Zero adjoint during HVP reverse pass | Skips a node only when **both** `adj.val == 0.0 && adj.deriv == 0.0`, avoiding dropped second-order terms where `adj.val == 0` but `adj.deriv != 0`. |

---

[Crate Specification: `so-autodiff`](../../specifications/kernel/so-autodiff.md) &bull; [Architecture Overview](../../architecture/overview.md) &bull; [Algorithm Design Notes](../README.md)
