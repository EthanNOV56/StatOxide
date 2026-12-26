# Over-Relaxed Woodbury-ADMM Composite Convex QP (`solve_woodbury_admm_qp`)

This design note specifies the mathematical formulation, equilibration, KKT solver crossover, infeasibility certification, and verification gates for `so_optim::solve_woodbury_admm_qp` (`crates/so-optim/src/admm_qp.rs`).

---

## 1. Problem Statement & Notation

For $x \in \mathbb{R}^N$ ($N \ge 1$), low-rank curvature factor $B \in \mathbb{R}^{K \times N}$ ($K \ge 0$), scalar $\gamma \ge 0$, diagonal curvature $d_Q \in \mathbb{R}^N_{\ge 0}$, linear cost $c \in \mathbb{R}^N$, coordinate-wise $L_1$ penalty weights $\lambda_i = \tau_1 p_i \ge 0$, $L_1$ center $x_0 \in \mathbb{R}^N$, box bounds $l_b \le u_b \in [-\infty, +\infty]^N$, and linear band constraints $A \in \mathbb{R}^{M \times N}$ ($M \ge 0$) with $l_A \le u_A \in [-\infty, +\infty]^M$:

$$\min_{x \in \mathbb{R}^N} \; J(x) = \frac{1}{2} x^\top \bigl(\operatorname{diag}(d_Q) + \gamma B^\top B\bigr) x + c^\top x + \sum_{i=1}^N \lambda_i |x_i - x_{0,i}|$$
$$\text{subject to} \quad l_{b,i} \le x_i \le u_{b,i} \;\;(i = 1, \dots, N), \qquad l_{A,r} \le (A x)_r \le u_{A,r} \;\;(r = 1, \dots, M).$$

- **Linear-term sign convention:** `c` enters as a minimization cost $+c^\top x$, consistent with `so_optim::solve_qp` and `so_optim::solve_lp`. To maximize $\mu^\top x - \frac{1}{2} x^\top Q x$, pass `c = -mu`.
- **Supported matrix layouts:** Both `low_rank_b` and `a_mat` accept zero-copy `RowMajor` (C-order) and `ColMajor` (F-order) `MatRef<'_, f64>` views.

---

## 2. Mathematical Derivation & Stability Analysis

### 2.1 Presolve & Exact Separable Fast-Path
1. **Row Filtering:** Vacuous rows of $A$ ($l_{A,r} = -\infty, u_{A,r} = +\infty$) and zero rows of $B$ (or all of $B$ when $\gamma = 0$) are removed before scaling. Zero rows of $A$ ($\|a_r\|_2 = 0$) immediately certify `OptimStatus::PrimalInfeasible` if $0 \notin [l_{A,r}, u_{A,r}]$, and are otherwise dropped.
2. **Single-Row Interval Farkas Precheck:** For each surviving row $a_r$, exact interval bounds $[s_r^{\min}, s_r^{\max}]$ on $a_r^\top x$ over $x \in [l_b, u_b]$ are computed (guarding $0 \cdot (\pm\infty) = 0$). If $s_r^{\max} < l_{A,r} - \varepsilon_r$ or $s_r^{\min} > u_{A,r} + \varepsilon_r$, the solver returns `OptimStatus::PrimalInfeasible` in `0` iterations.
3. **Exact $O(N)$ Separable Fast-Path:** When $K_{\text{eff}} = 0$ and $M_{\text{eff}} = 0$, coordinates decouple and solve in closed form:
   - $d_{Q,i} > 0$: $x_i^* = \operatorname{clip}\bigl(x_{0,i} + \mathcal{S}_{\lambda_i / d_{Q,i}}((-c_i / d_{Q,i}) - x_{0,i}),\, l_{b,i},\, u_{b,i}\bigr)$.
   - $d_{Q,i} = 0$: if $c_i + \lambda_i < 0$ and $u_{b,i} = +\infty$ (or $c_i - \lambda_i > 0$ and $l_{b,i} = -\infty$), immediately return `OptimStatus::DualInfeasible`; otherwise clamp to the optimal endpoint or $x_{0,i}$.

### 2.2 0-ULP Dyadic Ruiz Equilibration
To preserve low-rank-plus-diagonal structure, coordinate separability of the box+$L_1$ block, and exact bitwise equality on tight equality rows ($l_{A,r} = u_{A,r}$), all scaling factors are exact integer powers of two:
$$x = E \tilde{x} \;\; (E = \operatorname{diag}(2^{\sigma_i})), \qquad \tilde{A} = D_A A_{\text{eff}} E \;\; (D_A = \operatorname{diag}(2^{-\alpha_r})), \qquad \tilde{J}(\tilde{x}) = 2^{2\beta} J(E \tilde{x}).$$
Constraint row norms are pre-normalized before 5 alternating Ruiz passes over $(\beta, \sigma, \alpha)$ clamped to $[-150, 150]$. Because $\theta = 2^{2\beta}$ is an even power of two, $\sqrt{\theta} = 2^\beta$ is exact in IEEE-754 binary64, so $\tilde{B}_{k,i} = 2^{\beta + \sigma_i} B_{k,i}$ introduces zero mantissa rounding.

### 2.3 Fused 2-Block Consensus Splitting & KKT Crossover
Rather than splitting box bounds and $L_1$ penalties into separate consensus copies, both are fused into a single exact 1D proximal block:
$$\tilde{g}_1(\tilde{z}_1) = \mathbb{I}_{[\tilde{l}_b, \tilde{u}_b]}(\tilde{z}_1) + \sum_{i=1}^N \tilde{\lambda}_i |\tilde{z}_{1,i} - \tilde{x}_{0,i}|, \qquad \tilde{g}_2(\tilde{z}_2) = \mathbb{I}_{[\tilde{l}_A, \tilde{u}_A]}(\tilde{z}_2),$$
with consensus constraints $\tilde{x} - \tilde{z}_1 = 0$ (penalty $\rho_1 > 0$) and $\tilde{A}\tilde{x} - \tilde{z}_2 = 0$ (row penalties $\rho_{2,r} = 256 \rho_1$ for equality rows and $4 \rho_1$ for inequality rows). Because $\frac{\rho_1}{2}(z - v)^2 + \tilde{\lambda}_i |z - \tilde{x}_{0,i}|$ is strictly convex on $\mathbb{R}$, its box-constrained minimizer is identically:
$$\operatorname{prox}_{\tilde{g}_{1,i}/\rho_1}(v_i) = \operatorname{clip}\!\Bigl(\tilde{x}_{0,i} + \mathcal{S}_{\tilde{\lambda}_i / \rho_1}(v_i - \tilde{x}_{0,i}),\; \tilde{l}_{b,i},\; \tilde{u}_{b,i}\Bigr).$$

The primal $x$-update solves the strictly positive definite system $H_\rho \tilde{x}^{k+1} = r^{k+1}$ where
$$H_\rho = \operatorname{diag}(d_0) + V^\top V, \qquad d_{0,i} = \tilde{d}_{Q,i} + \rho_1 \ge \rho_1 > 0, \qquad V = \begin{bmatrix} \sqrt{\gamma}\tilde{B} \\ \operatorname{diag}(\sqrt{\rho_{2,r}})\tilde{A} \end{bmatrix} \in \mathbb{R}^{P \times N}, \quad P = K_{\text{eff}} + M_{\text{eff}}.$$
- **$P = 0$:** Direct diagonal reciprocal scaling ($N$ FLOPs/iter).
- **$1 \le P \le N / 2$:** `so_linalg::LowRankWoodbury::factor_low_rank_plus_diag` with pre-allocated `Workspace` ($4 N P + 2 P^2$ FLOPs/iter). Choosing $\rho_{2,r} = 256 \rho_1$ for normalized equality rows ($\|\tilde{a}_r\|_2^2 \le 2$) keeps capacitance ratios within the BLAS-3 Cholesky fast path, automatically falling back to stabilized Compact-WY QR inside `linearspan` if $\kappa(D_0) > 1024$.
- **$P > N / 2$:** Dense $H_\rho$ via `so_linalg::syrk_plus_diag_into` + `CholeskySolver` ($2 N^2$ FLOPs/iter via in-place triangular solves).

### 2.4 Over-Relaxation, Unscaled KKT Stopping, Adaptive-$\rho$ Freeze & Infeasibility Certificates
With over-relaxation $\omega \in [1.0, 1.95]$ (default `1.6`), unscaled KKT residuals $r_{\text{prim}}$, $r_{\text{dual}} = \|Q x + c + y_1 + A_{\text{eff}}^\top y_2\|_\infty$, and polished candidate violation $v_{\max}$ on $\hat{x} = \operatorname{clip}(z_1, l_b, u_b)$ are evaluated in original physical units every `5` iterations (and at `iter = 0` for warm starts, including subdifferential complementarity verification).

Adaptive $\rho$ balancing checks normalized scaled primal/dual residual ratios every `25` iterations, refactorizing only when $\tau \notin [0.2, 5.0]$, and freezes permanently after `max_iter / 2` iterations or `6` updates so the metric $R \succ 0$ stays strictly stationary and guarantees global Douglas–Rachford Fejér convergence.

Starting at `iter = 25`, Banjac–Goulart–Stellato–Boyd (2019) primal Farkas certificates ($\delta y = y^{k+1} - y^k$) and $L_1$-aware primal recession certificates ($\delta x = x^{k+1} - x^k$ with slope $c^\top \delta x + \sum_i \lambda_i |\delta x_i| < 0$) require `3` consecutive positive checks to eliminate transient false positives.

---

## 3. Complexity & Memory Profile

| Regime | Factorization Cost (per $\rho$-epoch, $\le 7$) | Per-Iteration Cost | Working Memory | Hot-Loop Heap Allocations |
| :--- | :--- | :--- | :--- | :---: |
| $P = 0$ | $O(N)$ | $O(N)$ | $O(N)$ | `0` |
| $1 \le P \le N/2$ (Woodbury) | $O(N P^2 + P^3)$ | $O(N P + P^2)$ | $O(N P)$ | `0` |
| $P > N/2$ (Dense Cholesky) | $O(N^2 P + N^3)$ | $O(N^2)$ | $O(N^2)$ | `0` |

All iteration vectors, KKT workspaces, and residual scratch arrays are allocated once before the ADMM loop.

---

## 4. Edge Cases & Degeneracies

- **$d_Q \equiv 0$, $K = 0$, $M = 0$, rank-deficient or duplicate rows in $A$ and $B$:** Because $d_{0,i} = \tilde{d}_{Q,i} + \rho_1 \ge \rho_1 > 0$, $H_\rho$ is unconditionally strictly positive definite in every regime.
- **Coercive $L_1$ with $Q = 0$:** Including $+\sum_i \lambda_i |\delta x_i|$ in the recession slope prevents false `DualInfeasible` classification on bounded problems such as $\min_{x \in \mathbb{R}} -0.5 x + |x|$.
- **Warm-start contract:** `AdmmWarmStart` stores physical unscaled $(x, z_1, z_2, y_1, y_2)$, is updated on `Converged` and `MaxIterations`, and is left unmodified on `PrimalInfeasible` or `DualInfeasible`.
- **Invalid inputs:** Empty $N=0$, negative $d_Q/\gamma/\lambda$, invalid intervals ($l > u$, $l = +\infty$, $u = -\infty$), mismatched dimensions, and `NaN`/`±Inf` inputs return canonical `SoError::{InvalidInput, DimensionMismatch, NonFiniteInput}` variants.

---

## 5. Engineering Decision Record (`AGENTS.md`)

1. **Concrete problem solved:** Dense IPM (`so_optim::solve_qp`) requires $O(N^3)$ dense factorizations per step, expands separable $L_1$ terms to $3N$ variables, and cannot warm-start sequential re-optimizations.
2. **Simplest baseline using existing code:** Epigraph expansion into `solve_qp` ($27 N^3$ per step, cold-started on every solve).
3. **Caller code eliminated:** Removes manual $3N$ epigraph splitting, Woodbury KKT plumbing, Ruiz equilibration, and residual-balancing loops.
4. **Immediate consumers:** Structured low-rank constrained convex QP workloads across `so-optim`, `statoxide::optim`, and `so-py`.
5. **Measured/asymptotic cost:** $O(N P + P^2)$ per ADMM step with `0` hot-loop heap allocations and `0` new external dependencies.
6. **CI oracles & invariants:** Independent epigraph-split `clarabel` and `so_optim::solve_qp` parity ($\le 10^{-6}$), constraint-row and objective-scale invariances, coordinate permutation invariance, layout parity (`RowMajor` == `ColMajor`), warm-start speedup, and Farkas/$L_1$-recession negative tests.
7. **Future evolution:** Physical unscaled `AdmmWarmStart` and `AdmmQpConfig` decouple callers from internal accelerations or sparse constraint backends.

---

## 6. Literature & Oracle References

- Boyd, S., Parikh, N., Chu, E., Peleato, B., & Eckstein, J. (2011). *Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers*. Foundations and Trends in Machine Learning.
- Stellato, B., Banjac, G., Goulart, P., Bemporad, A., & Boyd, S. (2020). *OSQP: An Operator Splitting Solver for Quadratic Programs*. Mathematical Programming Computation.
- Banjac, G., Goulart, P., Stellato, B., & Boyd, S. (2019). *Infeasibility Detection in the Alternating Direction Method of Multipliers for Convex Optimization*. Journal of Optimization Theory and Applications.
- Independent CI oracles: `clarabel` epigraph-split conic QP (`py-statoxide/tests/oracles/test_optim_qp_oracles.py`) and `so_optim::solve_qp` Mehrotra IPM (`crates/so-optim/src/admm_qp.rs`).

---

[Algorithm Design Notes](README.md) &bull; [Kernel Optimization Solvers](kernel/optimization-solvers.md)
