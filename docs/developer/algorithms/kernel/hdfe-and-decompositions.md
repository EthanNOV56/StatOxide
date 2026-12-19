# Algorithm Design Note: Rank-Revealing Decompositions, Matrix Equations, Banded Cholesky & CG-Accelerated HDFE

**Crates:** `so-linalg` &bull; **Specification:** [so-linalg.md](../../specifications/kernel/so-linalg.md)

LinearSpan supplies the dense, sparse and banded kernels in the development tree. StatOxide selects the solver, translates errors and implements the HDFE projection. The derivations below specify the expected results.

1. Rank-revealing column-pivoted QR (`ColPivQrSolver`) and condition-preserving inverse/leverage formulas.
2. Quadratic Smith doubling for discrete Lyapunov and norm-balanced discrete Sylvester equations.
3. Exact $O(n b^2)$ banded symmetric positive definite (SPD) Cholesky factorization.
4. Multi-way High-Dimensional Fixed-Effects (HDFE) absorption via iterative singleton pruning, Union–Find connected-component degrees of freedom, and Conjugate-Gradient-accelerated symmetric alternating projections.

---

## 1. Problem Statement & Notation

- **Least squares:** Given $X \in \mathbb{R}^{m \times p}$ (possibly rank-deficient with rank $r \le \min(m, p)$ or severely ill-conditioned) and $y \in \mathbb{R}^{m}$, compute $\hat{\beta} \in \arg\min_\beta \|X \beta - y\|_2$, the covariance backbone $(X^\top X)^+$, and the leverage diagonal $h_{ii} = (X (X^\top X)^+ X^\top)_{ii}$.
- **Discrete Lyapunov & Sylvester equations:** Given $A \in \mathbb{R}^{m \times m}$, $B \in \mathbb{R}^{n \times n}$, and $Q \in \mathbb{R}^{m \times m}$ (or $C \in \mathbb{R}^{m \times n}$), solve
  $$X = A X A^\top + Q \qquad \text{and} \qquad X - A X B = C.$$
- **Banded SPD systems:** Given symmetric positive definite $A \in \mathbb{R}^{n \times n}$ with $A_{ij} = 0$ for $|i - j| > b$ and right-hand side $y \in \mathbb{R}^{n}$, solve $A x = y$.
- **Multi-way weighted HDFE projection:** Given $G \ge 1$ categorical indicator matrices $D_0, \dots, D_{G-1}$ with $K_0, \dots, K_{G-1}$ levels over $n$ observations and diagonal positive weights $W = \operatorname{diag}(w_1, \dots, w_n)$, prune singletons, determine $\operatorname{rank}([D_0, \dots, D_{G-1}])$, and project any column $y \in \mathbb{R}^n$ onto $\bigcap_{g=0}^{G-1} \operatorname{col}(D_g)^{\perp_W}$:
  $$e^* = \arg\min_{y - e \in \sum_g \operatorname{col}(D_g)} \|e\|_W^2, \qquad \langle u, v \rangle_W = u^\top W v.$$

---

## 2. Mathematical Derivation & Stability Analysis

### 2.1 Column-Pivoted QR vs. Normal Equations

Forming the normal equations $X^\top X \beta = X^\top y$ squares the 2-norm condition number:
$$\kappa_2(X^\top X) = \kappa_2(X)^2.$$
In IEEE-754 `f64` ($\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$), any design matrix with $\kappa_2(X) \gtrsim 10^8$ (such as uncentered NIST StRD benchmarks like `Longley` or `Filip`, or Hilbert $H_8$ with $\kappa_2 \approx 1.5 \times 10^{10}$) loses all significant digits in Cholesky on $X^\top X$, often failing positive definiteness entirely.

Column-pivoted Householder QR factors $X \Pi = Q R$ directly on $X$ with orthogonal $Q \in \mathbb{R}^{m \times m}$ ($\kappa_2(Q) = 1$), column permutation matrix $\Pi$ (`fwd[j]` gives the original column placed at pivoted position $j$), and upper trapezoidal $R$. LinearSpan can accept an unpivoted factor for well-separated full-rank columns. In that case the permutation is the identity and the diagonal need not be sorted.
$$R = \begin{bmatrix} R_{11} & R_{12} \\ 0 & R_{22} \end{bmatrix}, \qquad R_{11} \in \mathbb{R}^{r \times r}.$$

- **Rank determination:** The numerical rank $r$ is the largest leading block for which $|R_{ii}| > \tau_{\text{rel}} \cdot \max_j |R_{jj}|$, with default $\tau_{\text{rel}} = \max(m, p) \cdot \varepsilon_{\text{mach}}$. The relative cutoff is invariant to uniform rescaling in exact arithmetic. Independent column scaling can change rank selection.
- **Basic pivoted LS solve:** Apply $Q^\top$ implicitly via block Householder reflections to obtain $c = Q^\top y$, solve the strictly nonsingular triangular system $R_{11} z_1 = c_{1:r}$, set $z_2 = 0$, and unpivot $\hat{\beta}_{\text{fwd}[j]} = (z_1)_j$ for $j < r$ (and $0$ for $j \ge r$). Backward error is bounded by $O(\varepsilon_{\text{mach}} \|X\|_F)$, achieving $O(\kappa_2(X) \varepsilon_{\text{mach}})$ forward accuracy rather than $O(\kappa_2(X)^2 \varepsilon_{\text{mach}})$.
- **Condition-preserving $(X^\top X)^+$:** Solve $R_{11} W = I_r$ via upper-triangular back-substitution, form $W W^\top = R_{11}^{-1} R_{11}^{-\top}$, and unpivot symmetrically:
  $$(X^\top X)^- = \Pi \begin{bmatrix} R_{11}^{-1} R_{11}^{-\top} & 0 \\ 0 & 0 \end{bmatrix} \Pi^\top.$$
  This never forms $X^\top X$ and preserves positive semidefiniteness by construction.
- **Leverage diagonal.** Applying the reflectors to the first $r$ coordinate vectors costs $O(m r^2)$ time and $O(m r)$ space. The row sums $h_{ii}=\sum_{j=0}^{r-1} Q_{ij}^2$ then cost $O(m r)$ time. The full hat matrix is never needed.

- **Spectral scaling.** LinearSpan uses powers of two to bring extreme inputs into a working range before the spectral solve. An unrepresentable eigenvalue or singular value produces `SoError::NumericalInstability`. The regression tests compare singular values and reconstructions across normal and subnormal scales.

### 2.2 Smith Quadratic Doubling for Discrete Lyapunov & Sylvester Equations

When $\rho(A) < 1$, the unique solution to $X = A X A^\top + Q$ has the convergent Neumann series
$$X = \sum_{j=0}^{\infty} A^j Q (A^\top)^j.$$
Smith's doubling iteration groups partial sums of length $2^k$:
$$A_0 = A, \quad X_0 = Q, \qquad X_{k+1} = X_k + A_k X_k A_k^\top, \quad A_{k+1} = A_k^2.$$
By induction, $X_k = \sum_{j=0}^{2^k - 1} A^j Q (A^\top)^j$ and $\|X - X_k\| = O(\rho(A)^{2^{k+1}})$. Even for near-unit-root dynamics with $\rho(A) = 0.9999$, $0.9999^{2^{20}} \approx 10^{-46}$, reaching machine precision in $\approx 20$ matrix multiplications with pre-allocated workspace buffers.

For the discrete Sylvester equation $X - A X B = C$, the analogous doubling recurrence is
$$X_{k+1} = X_k + A_k X_k B_k, \qquad A_{k+1} = A_k^2, \qquad B_{k+1} = B_k^2.$$
A subtle overflow hazard arises when $\rho(A) \rho(B) < 1$ yet one factor has spectral radius $> 1$ (e.g., $\|A\| = 4$, $\|B\| = 0.1$). The product $A_k X_k B_k$ is invariant under $(A_k, B_k) \mapsto (s A_k, s^{-1} B_k)$. LinearSpan uses power-of-two balancing to limit growth. If doubling fails and $m n \le 512$, a direct LU solve of $(I_{mn} - B^\top \otimes A) \operatorname{vec}(X) = \operatorname{vec}(C)$ can recover a unique solution.

### 2.3 Exact $O(n b^2)$ Banded SPD Cholesky

If symmetric positive definite $A$ has lower half-bandwidth $b$ ($A_{ij} = 0$ for $i - j > b$), its Cholesky factor $L$ ($A = L L^\top$) preserves the exact same lower half-bandwidth $b$ with **zero fill-in outside the band**. Storing only the active lower diagonals $l[k][j] = L_{j+k, j}$ for $0 \le k \le b$ and $0 \le j < n - k$, column $j$ satisfies:
$$L_{j, j} = \sqrt{A_{j, j} - \sum_{d=1}^{\min(b, j)} L_{j, j-d}^2}, \qquad L_{j+k, j} = \frac{1}{L_{j, j}} \left( A_{j+k, j} - \sum_{d=1}^{\min(b-k, j)} L_{j+k, j-d} L_{j, j-d} \right).$$
Forward ($L y = b$) and backward ($L^\top x = y$) substitutions each scan at most $b$ active subdiagonals per row. For the Hodrick–Prescott filter $A = I + \lambda D_2^\top D_2$, $b = 2$ (pentadiagonal), giving a linear-time $O(n)$ solve.

A small Schur pivot can make the error in the trend visible in the much smaller
cycle. For example, with $n=5$, $\lambda=14400$ and a constant input of 10,
every row sums to one. The exact cycle is zero. The unrefined LinearSpan 0.1.1
solve gives a final cycle of about $-3.23\times10^{-11}$ in this case
([LinearSpan #6](https://github.com/EthanNOV56/LinearSpan/issues/6)).

For any positive half-bandwidth, scan the diagonal after solving. If
$L_{ii}\le\sqrt{A_{ii}}/32$ for any $i$, the corresponding Schur pivot retains
at most $2^{-10}$ of the original diagonal. This heuristic flags possible loss
of ten or more bits during elimination. It does not bound the condition number.

For flagged systems, compute $r=b-Ax$ with LinearSpan’s `two_prod` and `two_sum`
to retain product and addition residuals. Recompute a row with exact product
accumulation if a product of nonzero operands has magnitude below $10^{-270}$
or the compensated sum is non-finite. Reuse the original factor to solve
$LL^\top\delta=r$ once and return $x+\delta$. This adds $O(nb)$ work and
two length-$n$ buffers. Other systems require only the original solve and an
$O(n)$ scan. The scan is separate from LinearSpan’s checks of suspected
non-positive pivots, which can dominate factorization time on short series.

### 2.4 Multi-Way Weighted HDFE: Singleton Pruning, Absorbed DOF & CG Acceleration

#### Iterative Singleton Pruning (Correia 2015)

An observation belonging to a fixed-effect group of size 1 is perfectly absorbed by its dummy parameter and contributes zero residual variation, while artificially inflating $n$ and distorting cluster-robust variance estimators. Dropping a singleton in dimension $g_1$ can reduce a group in dimension $g_2$ from size 2 to size 1, triggering cascading singletons. `HdfeSpec::prepare` compacts raw group labels and iterates group-count sweeps until a full pass drops zero observations.

#### Absorbed Degrees of Freedom (Abowd–Creecy–Kramarz 2002; Correia 2015)

Over the retained active sample with $K_g$ non-empty levels per dimension:

- **$G = 1$:** $\operatorname{rank}(D_0) = K_0$ (exact).
- **$G = 2$:** Form the bipartite graph with $K_0 + K_1$ vertices and one edge $(g_0(i), K_0 + g_1(i))$ per active observation. By the Abowd–Creecy–Kramarz (2002) mobility-group theorem, the nullspace of $[D_0, D_1]$ is spanned by the indicator differences on each connected component, so $\operatorname{rank}([D_0, D_1]) = K_0 + K_1 - C(0, 1)$ is **exact**, computed in $O(n \alpha(K_0 + K_1))$ via iterative path-halving Union–Find.
- **$G \ge 3$:** Following `reghdfe` and `fixest`, redundant constraints for each additional dimension $g \ge 2$ are bounded below by $\max_{0 \le h < g} C(h, g)$, yielding
  $$\text{absorbed\_dof} = \sum_{g=0}^{G-1} K_g - \sum_{g=1}^{G-1} \max_{0 \le h < g} C(h, g).$$
  This is exact for all crossed, balanced, disconnected-block, and nested multi-way panels (where nesting manifests as $C(h, g) = K_g$), and constitutes a sharp upper bound in the presence of rare irreducible 3-way hypergraph cycles.

#### Conjugate Gradient on the Symmetric Alternating Projection Operator

For each dimension $g$, let $P_g$ be the $W$-orthogonal group-mean projection and $M_g = I - P_g$ the demeaning projection. In the weighted inner product $\langle u, v \rangle_W = u^\top W v$, each $M_g$ is self-adjoint ($M_g^* = M_g$) and idempotent ($M_g^2 = M_g$). Plain asymmetric alternating projections $M_{G-1} \cdots M_0$ is **not** $W$-self-adjoint and converges linearly at rate $\cos^2 \theta_F$ (Friedrichs angle), which can require thousands of sweeps on tightly connected employer–employee graphs.

Instead, define the **symmetric** alternating projection operator (Halperin; Gaure 2013; Berge 2018):
$$T = M_0 M_1 \cdots M_{G-2} M_{G-1} M_{G-2} \cdots M_1 M_0 = S^* S, \qquad S = M_{G-1} \cdots M_0.$$
Because $T = S^* S$ is $W$-self-adjoint with spectrum in $[0, 1]$ and $\ker(I - T) = \mathcal{N} = \bigcap_g \operatorname{col}(D_g)^{\perp_W}$, the complementary operator $A = I - T$ is $W$-self-adjoint, positive semidefinite, and **strictly positive definite on $\mathcal{N}^\perp = \sum_g \operatorname{col}(D_g)$**. Writing $e^* = y - x$ with $x \in \mathcal{N}^\perp$, the optimality condition $(I - T) e^* = 0$ is equivalent to the symmetric positive definite linear system on $\mathcal{N}^\perp$:
$$(I - T) x = (I - T) y.$$
Initializing $e_0 = M_0 y$ (already in $\operatorname{col}(D_0)^{\perp_W}$) and running $W$-inner-product Conjugate Gradient updates $e_{k+1} = e_k - \alpha_k p_k$ directly, reducing the effective condition number from $\kappa$ to $\sqrt{\kappa}$ (superlinear / square-root acceleration: typically 5–30 iterations instead of thousands).

To prevent finite-precision drift in the CG residual recurrence $r_{k+1} = r_k - \alpha_k q_k$ on near-disconnected graphs, `HdfeResult` checks the **true orthogonality residual**
$$\max_{0 \le g < G} \|P_g e_k\|_W = \max_{0 \le g < G} \sqrt{\sum_{c=0}^{K_g - 1} \left(\frac{S_{g, c}}{W_{g, c}}\right) S_{g, c}}, \qquad S_{g, c} = \sum_{i : g(i) = c} w_i e_{k, i}$$
(evaluating `(s * inv_w) * s` rather than `(s * s) * inv_w` to avoid squaring group weight sums) against the **pure relative** stopping threshold $\tau = \max(\text{tol} \cdot \|y\|_W,\; \text{f64::MIN\_POSITIVE})$ whenever $\|r_{k+1}\|_W \le 0.1 \cdot \tau$ (or every 25 iterations). Using a pure relative threshold together with a scale-invariant curvature check ($p^\top q \le 10^{-30} \|p\|_W^2$), power-of-two internal weight normalization when $\max_i w_i \notin [2^{-20}, 2^{20}]$ (after raw group weight sum and reciprocal validation), and automatic input rescaling whenever $\max_i |y_i| \notin [10^{-100}, 10^{100}]$ or $\|y\|_W^2 \notin [10^{-200}, 10^{200}]$ preserves exact scale equivariance $M_{\mathcal{F}}(\alpha y) = \alpha M_{\mathcal{F}}(y)$ and proportional weight-scale invariance $M_{\mathcal{F}, c W} = M_{\mathcal{F}, W}$. If the true group-mean residual still exceeds $\tau$, CG automatically restarts cleanly from $r = (I - T) e_k$.

Active compact group indices are stored as `Vec<Vec<u32>>` (with checked conversion rejecting `n_active > u32::MAX`), halving group-index memory traffic in the Gauss–Seidel inner loops. `HdfeResult::demean_slices` reuses a single `CgScratch` buffer across column batches without cloning `HdfeResult`, and `HdfeResult::absorbed_dof_for_dims` evaluates subset absorbed DOF directly on compact `u32` group slices.

---

Before HDFE computes a squared norm, it checks the largest input magnitude. This avoids overflowing or underflowing a checked dot product before rescaling. The regression test exercises $10^{-250}$ and $10^{250}$ against dummy-variable projection.

## 3. Complexity & Memory Profile

| Routine | Time Complexity | Working Space | Hot-Loop Heap Allocation |
| :--- | :--- | :--- | :--- |
| `ColPivQrSolver::factor` | $O(m p \min(m, p))$ | $O(m p)$ | LinearSpan workspace |
| `ColPivQrSolver::hat_diag` | $O(m r^2)$ | $O(m r)$ | LinearSpan workspace |
| `SvdSolver::factor_thin` | $O(m n \min(m, n))$ | $O((m + n) \min(m, n))$ | LinearSpan workspace |
| `CholeskySolver::factor` | $O(\frac{1}{3} n^3)$ | $O(n^2)$ | LinearSpan workspace |
| `solve_discrete_lyapunov` | $O(n^3 \log \frac{1}{\varepsilon})$ | $O(n^2)$ | **Zero** inside doubling loop |
| `solve_discrete_sylvester` | $O((m^3 + n^3 + m^2 n + m n^2) \log \frac{1}{\varepsilon})$ | $O(m^2 + n^2 + m n)$ | **Zero** inside doubling loop |
| `SparseCsc::solve_spd_cg` | $O(k \cdot \text{nnz})$ | $O(n)$ | **Zero** inside CG loop |
| `SparseCsc::solve_spd_cholesky` | $O(\text{nnz}(L) \cdot \text{front})$ (AMD-ordered) | $O(\text{nnz}(L))$ | Symbolic + numeric once |
| `solve_banded_spd` | $O(n b^2)$ | $O(n b)$ | Two extra vectors only for refinement |
| `HdfeResult::demean_columns` | $O(n)$ (1-way); $O(k G n)$ (multi-way CG) | $O(n + \max_g K_g)$ | **Zero** inside CG loop |

These are complexity estimates for the main paths. The small Sylvester fallback needs $O((mn)^2)$ space. Dense factorization and product entry points apply the StatOxide thread budget after LinearSpan’s size and outer-worker checks.

---

## 4. Edge Cases & Degeneracies

| Edge Case | Handling Strategy |
| :--- | :--- |
| All-zero matrix in `ColPivQrSolver` / `SvdSolver` | Returns `rank == 0`, zero LS solution, zero `xtx_pinv` / `pinv`, zero `hat_diag` without division by zero. |
| Underdetermined ($m < p$) or collinear design in `ColPivQrSolver` | Slices strictly to the nonsingular $r \times r$ block $R_{11}$, zeroes aliased columns, avoids NaN/Inf. |
| Non-SPD or indefinite matrix in Cholesky / banded Cholesky / sparse CG | Detects non-positive pivot or curvature $p^\top A p \le 0$ and immediately returns `SoError::SingularMatrix`. |
| Asymmetric or extreme-scale symmetric input | `SymEigSolver` factors the symmetric part in scaled working units and rejects overflowing eigenvalues. |
| Schur-unstable matrix ($\rho(A) \ge 1$) in Lyapunov | Doubling detects divergence / non-finiteness or iteration limit and returns `SoError::ConvergenceFailure`. |
| Non-contractive Sylvester ($\rho(A)\rho(B) \ge 1$, invertible $I - B^\top \otimes A$) | Automatically falls back to exact Kronecker LU for $m n \le 512$. |
| Zero weights & cascading singletons in HDFE | Zero-weight rows are masked before singleton pruning; pruning iterates to fixed point; returns `SoError::InsufficientObservations` if `n_active == 0`. |
| Subnormal or overflowing group weight sums in HDFE | `HdfeSpec::prepare` verifies every active group weight sum $W_{g,c}$ and reciprocal $1 / W_{g,c}$ is finite and strictly positive, returning `SoError::NumericalInstability` instead of silent `Inf`/`NaN`. |
| Active observation count $> 2^{32} - 1$ in HDFE | `HdfeSpec::prepare` performs checked `u32::try_from(n_active)` conversion for compact `u32` group indices and returns `SoError::InvalidInput` on overflow. |
| Extreme input scaling ($\alpha \in [10^{-150}, 10^{150}]$) in HDFE | Pure relative CG tolerance $\max(\text{tol} \cdot \|y\|_W, \text{f64::MIN\_POSITIVE})$, scale-invariant curvature check, and automatic rescaling outside $[10^{-100}, 10^{100}]$ preserve exact $M_{\mathcal{F}}(\alpha y) = \alpha M_{\mathcal{F}}(y)$ equivariance. |
| Constant or collinear-with-FE column in HDFE | Exact convergence in 1 CG step; zero-norm columns short-circuit in 0 iterations. |
| CG curvature loss near machine precision in HDFE | Checks true `max_group_mean_norm`, takes one guaranteed-descent symmetric projection step, and restarts CG cleanly. |

---

## 5. Literature & Oracle References

1. **Golub, G. H., & Van Loan, C. F. (2013).** *Matrix Computations* (4th ed.). Johns Hopkins University Press. (Column-pivoted Householder QR, SVD, banded Cholesky, Sherman–Morrison–Woodbury.)
2. **Higham, N. J. (2002).** *Accuracy and Stability of Numerical Algorithms* (2nd ed.). SIAM. (Conditioning of normal equations vs. QR, nearest PSD spectral projection.)
3. **Roy, O., & Vetterli, M. (2007).** The effective rank: A measure of effective dimensionality. *EUSIPCO 2007*, 606–610.
4. **Smith, R. A. (1968).** Matrix equation $X A + B X = C$. *SIAM Journal on Applied Mathematics*, 16(1), 198–201. (Quadratic doubling for discrete Lyapunov/Sylvester equations.)
5. **Abowd, J. M., Creecy, R. H., & Kramarz, F. (2002).** Computing person and firm effects using linked longitudinal employer-employee data. *LEHD Technical Paper TP-2002-06*, U.S. Census Bureau. (Bipartite connected-component DOF theorem.)
6. **Gaure, S. (2013).** OLS with multiple high dimensional category variables (`lfe`). *Computational Statistics & Data Analysis*, 66, 8–18.
7. **Correia, S. (2015).** Singletons, cluster-robust standard errors and fixed effects: A bad mix. Technical Note (`reghdfe`).
8. **Berge, L. (2018).** Efficient estimation of maximum likelihood models with multiple fixed-effects: the R package `FENmlm` / `fixest`. *CREA Discussion Paper*.
9. **Oracle suites:** LAPACK / `scipy.linalg`, NIST StRD (`Longley`, `Filip`), R `fixest`, and Stata `reghdfe` per [Verification & Oracles](../../architecture/verification-and-oracles.md).

---

[so-linalg Specification](../../specifications/kernel/so-linalg.md) &bull; [Algorithm Design Notes](../README.md) &bull; [Architecture Overview](../../architecture/overview.md)
