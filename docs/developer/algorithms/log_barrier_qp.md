# Strictly Convex Quadratic-Plus-Log-Barrier Solver (`solve_log_barrier_qp`)

This design note specifies the mathematical formulation, 0-ULP dyadic equilibration, two-phase Spinu damped Newton + Roncalli CCD algorithm, degeneracy guards, and verification gates for `so_optim::solve_log_barrier_qp` (`crates/so-optim/src/log_barrier_qp.rs`).

---

## 1. Problem Statement & Notation

Given a symmetric positive semidefinite matrix $Q \in \mathbb{R}^{n \times n}$ ($n \ge 1$) and strictly positive barrier weights $b \in \mathbb{R}^n_{>0}$ (with arbitrary positive total $B_{\text{sum}} = \sum_{i=1}^n b_i > 0$):

$$\min_{y \in \mathbb{R}^n_{>0}} \; f(y) = \frac{1}{2} y^\top Q y - \sum_{i=1}^n b_i \ln y_i.$$

At the unique global minimizer $y^* \in \mathbb{R}^n_{>0}$, first-order KKT optimality gives:

$$\nabla f(y^*) = Q y^* - b \oslash y^* = 0 \iff y_i^* (Q y^*)_i = b_i \;\; \forall i = 1, \dots, n, \qquad (y^*)^\top Q y^* = \sum_{i=1}^n b_i = B_{\text{sum}}.$$

The simplex-normalized vector $w^* = y^* / \sum_{j=1}^n y_j^* \in \Delta_{n-1}^\circ$ satisfies the normalized quadratic share identity:

$$c_i^* := \frac{w_i^* (Q w^*)_i}{(w^*)^\top Q w^*} = \frac{y_i^* (Q y^*)_i}{(y^*)^\top Q y^*} = \frac{b_i}{\sum_{j=1}^n b_j}.$$

**Existence & Uniqueness Theorem (Spinu 2013, Thm. 2.1):** For symmetric $Q \succeq 0$ and $b \in \mathbb{R}^n_{>0}$, $\nabla^2 f(y) = Q + \operatorname{diag}(b_i / y_i^2) \succ 0$ everywhere on $\mathbb{R}^n_{>0}$, and $f$ attains a unique global minimizer $y^* \in \mathbb{R}^n_{>0}$ if and only if $\ker(Q) \cap \mathbb{R}^n_{\ge 0} = \{0\}$ (strict copositivity on the non-negative orthant).

---

## 2. Mathematical Derivation & Stability Analysis

### 2.1 Validation & 0-ULP Even-Exponent Dyadic Equilibration
Before solving, the solver validates finiteness, $b_i > 0$, $Q_{ii} > 0$, and scale-invariant symmetry $|Q_{ij} - Q_{ji}| \le 10^{-10} \sqrt{Q_{ii}} \sqrt{Q_{jj}}$ (computed via square roots first to avoid $Q_{ii} Q_{jj}$ overflow on extreme magnitudes).

To guarantee immunity to extreme scales (`2^±400`) without introducing rounding error:
1. Let $m = \lfloor \operatorname{exp}_2(\max_i b_i) / 2 \rfloor$ and $\hat{b}_i = 2^{-2m} b_i$, so $\max_i \hat{b}_i \in [1, 4)$ and $\sqrt{2^{2m}} = 2^m$ is an exact integer power of two.
2. For each coordinate $i$, let $\kappa_i = \lfloor \operatorname{exp}_2(Q_{ii}) / 2 \rfloor$, $D = \operatorname{diag}(2^{-\kappa_1}, \dots, 2^{-\kappa_n})$, and $\hat{Q}_{ij} = 2^{-(\kappa_i + \kappa_j)} \operatorname{midpoint}(Q_{ij}, Q_{ji})$. Every diagonal $\hat{Q}_{ii} \in [1, 4)$ has 0-ULP mantissa preservation.
3. Any $2 \times 2$ Cauchy–Schwarz violation $|\hat{Q}_{ij}| > \sqrt{\hat{Q}_{ii}\hat{Q}_{jj}}(1 + 10^{-11})$ immediately rejects $Q$ as indefinite (`SoError::SingularMatrix`).
4. Spectral classification attempts `CholeskySolver` on $\hat{Q}$; on failure, `SymEigSolver` distinguishes indefinite matrices ($\lambda_{\min}(\hat{Q}) < -10^{-10}\lambda_{\max}(\hat{Q})$ $\Rightarrow$ `SoError::SingularMatrix`) from singular PSD matrices (clipping benign negative roundoff via `nearest_psd(0.0)` and enabling the positive-orthant nullspace recession guard).

### 2.2 Scale-Optimal Initialization & Dual-Metric KKT Stopping
Setting $u_i = \sqrt{\hat{b}_i / \hat{Q}_{ii}}$ and $\hat{y}_i^{(0)} = u_i \sqrt{\hat{B}_{\text{sum}} / (u^\top \hat{Q} u)}$ satisfies the exact KKT system in `0` iterations for every diagonal $Q$. If $u^\top \hat{Q} u \le 10^{-30} \hat{B}_{\text{sum}}$, $Q$ vanishes on the positive orthant and immediately returns `SoError::SingularMatrix`.

Convergence tracks `max_kkt_error = max(r_raw, r_share, r_rel)`, where $r_{\text{rel}}$ subtracts the physical IEEE-754 row dot-product rounding floor $16 n \varepsilon_{\text{mach}} \hat{y}_i \sum_j |\hat{Q}_{ij}| \hat{y}_j$ before normalizing by $\hat{b}_i$ (preserving full componentwise accuracy on tiny-$\hat{b}_i$ coordinates while avoiding false non-convergence under off-diagonal sign cancellation):
$$r_{\text{raw}}(\hat{y}) = \max_{i=1}^n \frac{|\hat{y}_i (\hat{Q}\hat{y})_i - \hat{b}_i|}{\hat{B}_{\text{sum}}}, \qquad r_{\text{share}}(\hat{y}) = \max_{i=1}^n \left|\frac{\hat{y}_i (\hat{Q}\hat{y})_i}{\hat{y}^\top \hat{Q}\hat{y}} - \frac{\hat{b}_i}{\hat{B}_{\text{sum}}}\right|, \qquad r_{\text{rel}}(\hat{y}) = \max_{i=1}^n \frac{\max\bigl(0,\; |\hat{y}_i (\hat{Q}\hat{y})_i - \hat{b}_i| - 16 n \varepsilon_{\text{mach}} \hat{y}_i \sum_j |\hat{Q}_{ij}| \hat{y}_j\bigr)}{\hat{b}_i}.$$

### 2.3 Phase 1 — Spinu (2013) Self-Concordant Damped Newton
Each Newton iteration forms $g = \hat{Q}\hat{y} - \hat{b} \oslash \hat{y}$ and $H = \hat{Q} + \operatorname{diag}(\hat{b}_i / \hat{y}_i^2)$ in pre-allocated storage, solves $H \Delta\hat{y} = -g$ via `CholeskySolver` + in-place triangular solves, computes the strict positivity limit $\alpha_{\max} = \min\bigl(1,\; 0.99 \min_{\Delta\hat{y}_i < 0} (-\hat{y}_i / \Delta\hat{y}_i)\bigr)$ and barrier step norm $\delta_\infty = \max_i |\Delta\hat{y}_i / \hat{y}_i|$, starts at $\alpha_0 = 1$ if $\delta_\infty \le 0.25$ else $\min(\alpha_{\max}, 1 / (1 + \delta_\infty))$, and backtracks with an Armijo sufficient-decrease test.

### 2.4 Phase 2 — Roncalli (2013) Cancellation-Free CCD Fallback
If Phase 1 does not converge within `max_newton_iter` (or if `max_newton_iter == 0`), Phase 2 executes cyclical coordinate descent sweeps maintaining $\hat{q}_y = \hat{Q}\hat{y}$ via column `axpy` updates (recomputed from scratch every `10` sweeps and before termination). For coordinate $i$, letting $s_i = \hat{q}_{y,i} - \hat{Q}_{ii}\hat{y}_i$ and $d_i = \operatorname{hypot}(s_i,\, 2\sqrt{\hat{Q}_{ii}\hat{b}_i})$, the positive root of $\hat{Q}_{ii} y^2 + s_i y - \hat{b}_i = 0$ is evaluated without catastrophic cancellation:
$$\hat{y}_i^{\text{new}} = \begin{cases} \dfrac{2 \hat{b}_i}{s_i + d_i} & \text{if } s_i \ge 0, \\[8pt] \dfrac{-s_i + d_i}{2 \hat{Q}_{ii}} & \text{if } s_i < 0. \end{cases}$$
When `max_newton_iter > 0`, a single damped Newton acceleration step is attempted every `50` sweeps.

### 2.5 Exact Overflow-Safe Unscaling
- $y_i^* = 2^{m - \kappa_i} \hat{y}_i^*$ (0-ULP exact).
- $w^*$ shifts $y^*$ by $e_{\max} = \max_j \operatorname{exp}_2(y_j^*)$ prior to `neumaier_sum`, eliminating overflow even when $y_j^* \sim 2^{900}$.
- `contributions` are computed directly from equilibrated $(\hat{y}^*, \hat{Q}\hat{y}^*)$, guaranteeing full accuracy even when $Q$ mixes $2^{-400}$ and $2^{+400}$ scales in the same matrix.
- `objective` combines $2^{2m} \cdot \frac{1}{2} (\hat{y}^*)^\top \hat{q}_y$ and $\sum_i b_i (\ln \hat{y}_i^* + (m - \kappa_i)\ln 2)$ via `neumaier_sum`.

---

## 3. Complexity & Memory Profile

- **Phase 1 (Newton):** Typically `4–8` Cholesky-Newton steps ($O(n^3)$ per step) with quadratic tail convergence.
- **Phase 2 (CCD):** $O(n^2)$ per sweep via contiguous column `axpy`.
- **Memory & Allocations:** $O(n^2)$ pre-allocated working storage (`q_hat`, `h_mat`, and `6` length-$n$ scratch vectors) with `0` heap allocations inside either solver loop.

---

## 4. Edge Cases & Degeneracies

- **Positive-orthant nullspace ray ($\ker(Q) \cap \mathbb{R}^n_{\ge 0} \neq \{0\}$):** Example $Q = \begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$. Symmetric $b$ fails immediately at initialization ($u^\top \hat{Q} u = 0$); asymmetric $b$ triggers the nullspace recession guard ($\|\hat{y}\|_\infty > 10^{10}$ and $\hat{y}^\top \hat{q}_y \le 10^{-11}\hat{B}_{\text{sum}}\|\hat{y}\|_\infty^2$), returning `Err(SoError::SingularMatrix)`.
- **Positive-null-free singular PSD ($Q = \mathbf{1}\mathbf{1}^\top$):** Satisfies $\ker(Q) \cap \mathbb{R}^n_{\ge 0} = \{0\}$ and converges to the exact analytic minimizer $w_i^* = b_i / B_{\text{sum}}$.
- **Extreme scales ($2^{\pm 400}$):** Handled without overflow/underflow in `Q`, `b`, `weights`, and `contributions`; returns `SoError::NumericalInstability` only if the true mathematical unscaled $y^*$ or objective itself exceeds `f64` range.

---

## 5. Engineering Decision Record (`AGENTS.md`)

1. **Concrete problem solved:** Generic box-constrained quasi-Newton solvers clip artificially near zero on extreme-scale or high-correlation log-barrier QPs and lack a guaranteed $O(n^2)$-sweep CCD fallback.
2. **Simplest baseline using existing code:** Log-space unconstrained trust-region Newton-CG (`z = ln y`), which overflows `exp(z)` on `2^±400` inputs and relies on iterative CG instead of exact Cholesky + cancellation-free CCD.
3. **Caller code eliminated:** Removes manual dyadic equilibration, barrier positivity line search, Hessian assembly, CCD root stabilization, and overflow-safe simplex normalization.
4. **Immediate consumers:** Analytic-center, matrix-scaling, and quadratic share-allocation problems across `so-optim`, `statoxide::optim`, and `so-py`.
5. **Measured/asymptotic cost:** `4–8` $O(n^3)$ Newton steps with $O(n^2)$ CCD fallback, $O(n^2)$ pre-allocated memory, `0` hot-loop heap allocations, `0` new external dependencies.
6. **CI oracles & invariants:** Independent `scipy` log-space `trust-ncg` oracle + `mpmath` 50-digit `2^±400` analytical oracle ($\le 10^{-10}$), homogeneous $(\alpha, \beta)$ and coordinate permutation invariances, layout parity (`RowMajor` == `ColMajor`), and positive-nullspace `SingularMatrix` trap tests.
7. **Future evolution:** `LogBarrierQpConfig` and `LogBarrierQpResult` allow structured or sparse $Q$ overloads without modifying existing callers.

---

## 6. Literature & Oracle References

- Spinu, F. (2013). *Convex Log-Barrier Quadratic Optimization and Self-Concordant Damped Newton* (SSRN 2297383; Theorem 2.1 uniqueness criterion).
- Griveau-Billion, T., Richard, J.-C., & Roncalli, T. (2013). *Fast Cyclical Coordinate Descent for High-Dimensional Quadratic Log-Barrier Optimization* (arXiv:1311.4057; closed-form quadratic coordinate update).
- Independent CI oracles: `scipy.optimize.minimize(..., method="trust-ncg")` in unconstrained log-coordinates $z = \ln y$ and `mpmath` (`mp.dps = 50`) in `py-statoxide/tests/oracles/test_optim_qp_oracles.py`.

---

[Algorithm Design Notes](README.md) &bull; [Kernel Optimization Solvers](kernel/optimization-solvers.md)
