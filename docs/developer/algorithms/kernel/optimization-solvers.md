# Algorithm Design Note: Optimization Solvers (Wolfe, L-BFGS-B, Trust-Region CG, QR-IRLS, Strong-Rules CD & Mehrotra IPM)

**Crates:** `so-optim` &bull; **Specification:** [so-optim.md](../../specifications/kernel/so-optim.md)

This design note documents the mathematical derivations, stability guarantees, complexity profiles, and degeneracy handling of the core optimization algorithms implemented in `so-optim`:

1. Scale-adaptive finite differences and Richardson Hessian extrapolation.
2. Strong Wolfe line search with safeguarded cubic Hermite zoom and non-finite step contraction.
3. Dense BFGS, cyclic two-loop L-BFGS, and Byrd–Lu–Nocedal–Zhu L-BFGS-B (compact Hessian representation, exact Generalized Cauchy Point, and Woodbury active-set subspace minimization).
4. Steihaug–Toint Trust-Region Newton-CG and QR-augmented Levenberg–Marquardt.
5. Condition-preserving QR-IRLS with step-halving and ridge augmentation.
6. ElasticNet Coordinate Descent with Tibshirani sequential strong rules, Duchi simplex projection, and FISTA with adaptive restart.
7. Mehrotra predictor-corrector primal-dual interior-point methods for LP, Portnoy–Koenker Quantile Regression LP, and SPD Schur-complement Convex QP.

---

## 1. Problem Statement & Notation

`so-optim` solves five canonical optimization problem classes:

- **Smooth unconstrained & box-constrained minimization:**
  $$\min_{x \in \mathbb{R}^n} f(x) \qquad \text{and} \qquad \min_{l \le x \le u} f(x),$$
  covering classical MLE, GARCH, state-space/ARIMA, survival partial likelihoods, SEM, copulas, and Bayesian MAP/Pathfinder.
- **Nonlinear least squares & GLM IRLS:**
  $$\min_{x \in \mathbb{R}^p} \frac{1}{2} \|r(x)\|_2^2 \qquad \text{and} \qquad \min_{\beta \in \mathbb{R}^p} D(X \beta + o) + \beta^\top \Lambda \beta.$$
- **Composite non-smooth convex minimization & penalized regression:**
  $$\min_{x \in \mathbb{R}^p} f(x) + g(x), \qquad \min_{\beta_0, \beta} \frac{1}{2 W} \sum_{i=1}^n w_i (y_i - \beta_0 - x_i^\top \beta)^2 + \lambda \alpha \sum_{j=1}^p \gamma_j |\beta_j| + \frac{1}{2}\lambda(1-\alpha)\sum_{j=1}^p \gamma_j \beta_j^2.$$
- **Linear & Quantile Regression programming:**
  $$\min_{x \ge 0} c^\top x \quad \text{s.t.} \quad A x = b, \qquad \min_{\beta \in \mathbb{R}^p} \sum_{i=1}^n \rho_\tau(y_i - x_i^\top \beta).$$
- **Convex Quadratic Programming (e.g., Synthetic Control / SDID):**
  $$\min_{x \in \mathbb{R}^n} \frac{1}{2} x^\top H x + c^\top x \quad \text{s.t.} \quad A x = b,\; G x \le h \qquad (H \succeq 0).$$

---

## 2. Mathematical Derivation & Stability Analysis

### 2.1 Strong Wolfe Line Search with Cubic Hermite Zoom

Along a descent direction $d$ ($\phi'(0) = \nabla f(x)^\top d < 0$), `strong_wolfe_line_search` seeks $\alpha > 0$ satisfying both Armijo sufficient decrease and strong curvature:
$$\phi(\alpha) \le \phi(0) + c_1 \alpha \phi'(0), \qquad |\phi'(\alpha)| \le c_2 |\phi'(0)|, \qquad 0 < c_1 < c_2 < 1.$$
Strong Wolfe guarantees the curvature condition $s_k^\top y_k = \alpha_k (\phi'(\alpha_k) - \phi'(0)) \ge (1 - c_2) \alpha_k |\phi'(0)| > 0$, preserving strict positive definiteness of BFGS and L-BFGS Hessian approximations even on non-convex objectives.

During the zoom phase on bracket $[\alpha_{\text{lo}}, \alpha_{\text{hi}}]$, the minimizer of the unique cubic Hermite interpolant matching $(\phi, \phi')$ at both endpoints is
$$d_1 = \phi'_{\text{lo}} + \phi'_{\text{hi}} - 3 \frac{\phi_{\text{lo}} - \phi_{\text{hi}}}{\alpha_{\text{lo}} - \alpha_{\text{hi}}}, \qquad d_2 = \operatorname{sign}(\alpha_{\text{hi}} - \alpha_{\text{lo}}) \sqrt{\max(0, d_1^2 - \phi'_{\text{lo}} \phi'_{\text{hi}})},$$
$$\alpha_j = \alpha_{\text{hi}} - (\alpha_{\text{hi}} - \alpha_{\text{lo}}) \frac{\phi'_{\text{hi}} + d_2 - d_1}{\phi'_{\text{hi}} - \phi'_{\text{lo}} + 2 d_2}.$$
To prevent stagnation near bracket boundaries, $\alpha_j$ is safeguarded to lie within the inner $80\%$ of $[\min(\alpha_{\text{lo}}, \alpha_{\text{hi}}), \max(\alpha_{\text{lo}}, \alpha_{\text{hi}})]$, falling back to bisection otherwise. Any out-of-domain error or non-finite value from `obj.value_and_grad` contracts the upper bracket midpoint rather than aborting.

Near smooth **non-zero** minima ($f(x^*) \neq 0$, such as log-likelihoods in MLE), the function decrease $\Delta f = O(\|g\|^2)$ drops below the IEEE-754 ULP floor $\epsilon_f = 16 \varepsilon_{\text{mach}} \max(|f_0|, 1)$ once $\|g\| \lesssim \sqrt{\varepsilon_{\text{mach}}} \approx 10^{-8}$, whereas $\phi'(\alpha)$ retains full double precision down to $10^{-15}$. Adding $\epsilon_f$ to the Armijo inequality ($\phi(\alpha) \le \phi(0) + c_1 \alpha \phi'(0) + \epsilon_f$) and resolving flat-band ties via the sign of $\phi'(\alpha)$ (following Hager & Zhang 2005) allows BFGS/L-BFGS to converge smoothly through the ULP floor to $\|\nabla f\|_\infty < 10^{-12}$ without rejecting asymmetric overshoots away from the optimum.

### 2.2 Dense BFGS, Cyclic Two-Loop L-BFGS & Byrd–Lu–Nocedal–Zhu L-BFGS-B

- **Dense BFGS (`minimize_bfgs`):** Scales $H_0 \leftarrow \frac{s_0^\top y_0}{y_0^\top y_0} I$ on the first accepted step and applies the symmetric $O(n^2)$ rank-2 update
  $$H_{k+1} = H_k + \rho \left( (1 + \rho y^\top H_k y) s s^\top - (H_k y) s^\top - s (H_k y)^\top \right), \qquad \rho = (s^\top y)^{-1},$$
  strictly guarded by $s^\top y > 10^{-12} \|s\|_2 \|y\|_2$.
- **L-BFGS (`minimize_lbfgs`):** Applies Nocedal & Wright's two-loop recursion over pre-allocated cyclic slices (`s_hist`, `y_hist`, `rho_hist`, `alpha_buf`) of depth $m$, performing zero heap allocations per iteration.
- **L-BFGS-B (`minimize_lbfgs_b`):** Uses Byrd–Nocedal–Schnabel's (1994) compact representation of the direct Hessian approximation $B_k$:
  $$B_k = \theta I - W M W^\top, \qquad W = \begin{bmatrix} Y_k & \theta S_k \end{bmatrix} \in \mathbb{R}^{n \times 2k}, \qquad M^{-1} = \begin{bmatrix} -D_k & L_k^\top \\ L_k & \theta S_k^\top S_k \end{bmatrix},$$
  where $\theta = (y_{\text{last}}^\top y_{\text{last}}) / (s_{\text{last}}^\top y_{\text{last}})$, $D_k = \operatorname{diag}(s_i^\top y_i)$, and $(L_k)_{ij} = s_i^\top y_j$ for $i > j$.
  1. **Generalized Cauchy Point (GCP):** Sorts positive finite bound breakpoints $t_i$ along $x(t) = P_{[l, u]}(x - t g)$, updating the exact quadratic slope $f'$ and curvature $f''$ in $O(k^2)$ per breakpoint via $W^\top d$ and $W^\top z$ to locate the exact first local minimizer $x_c$ on the piecewise-linear projected gradient path.
  2. **Exact Woodbury Active-Set Subspace Solve:** Fixing coordinates active at $x_c$, the free-variable Hessian is $B_{\mathcal{F}\mathcal{F}} = \theta I_{\mathcal{F}} - W_{\mathcal{F}} M W_{\mathcal{F}}^\top$. By Sherman–Morrison–Woodbury:
     $$B_{\mathcal{F}\mathcal{F}}^{-1} = \theta^{-1} I_{\mathcal{F}} + \theta^{-2} W_{\mathcal{F}} \left( M^{-1} - \theta^{-1} W_{\mathcal{F}}^\top W_{\mathcal{F}} \right)^{-1} W_{\mathcal{F}}^\top.$$
     Solving the $2k \times 2k$ system ($2k \le 20$ for $m = 10$) yields the exact subspace Newton step $\delta_{\mathcal{F}} = -B_{\mathcal{F}\mathcal{F}}^{-1} r_{\mathcal{F}}$ in $O(k^2 |\mathcal{F}| + k^3)$ without inner CG iterations, followed by exact feasible box backtracking and Strong Wolfe / projected Armijo line search.

If the compact or reduced system is singular, L-BFGS-B discards the
unusable secant history and retries that step once with the projected
gradient model. Other failures propagate to the caller, including invalid
inputs and non-finite products.

### 2.3 Steihaug–Toint Trust-Region Newton-CG & QR-Augmented Levenberg–Marquardt

- **Steihaug–Toint Truncated CG (`minimize_trust_region_ncg`):** Minimizes $m_k(p) = g_k^\top p + \frac{1}{2} p^\top H_k p$ over $\|p\|_2 \le \Delta_k$ with Eisenstat–Walker tolerance $\varepsilon_k = \min(0.5, \sqrt{\|g_k\|_2}) \|g_k\|_2$. Whenever negative curvature ($d^\top H_k d \le 0$) or boundary crossing ($\|z + \alpha d\|_2 \ge \Delta_k$) occurs, the step follows $d$ to the exact positive root $\tau$ of $\|z + \tau d\|_2^2 = \Delta_k^2$ via cancellation-free quadratic branches:
  $$\tau = \begin{cases} (-b + \sqrt{b^2 - a c}) / a & b \le 0, \\ -c / (b + \sqrt{b^2 - a c}) & b > 0, \end{cases} \qquad a = d^\top d,\; b = z^\top d,\; c = z^\top z - \Delta_k^2.$$
  This guarantees strict model decrease and smooth saddle-point escape even when $H_k$ is indefinite.
- **Levenberg–Marquardt (`minimize_levenberg_marquardt`):** Solves $(J^\top J + \lambda I) p = -J^\top r$ without squaring $\kappa_2(J)$ by factoring the $(m + p) \times p$ augmented matrix $\begin{bmatrix} J \\ \sqrt{\lambda} I \end{bmatrix}$ with `ColPivQrSolver` (see [HDFE & Decompositions Note](hdfe-and-decompositions.md)). Using the exact identity $\text{pred} = \frac{1}{2}(\lambda \|p\|_2^2 - g^\top p)$, Nielsen's update scales $\lambda \leftarrow \lambda \max(\frac{1}{3}, 1 - (2 \rho - 1)^3)$ on accepted steps and $\lambda \leftarrow \nu \lambda, \nu \leftarrow 2 \nu$ on rejected steps.

### 2.4 Condition-Preserving QR-IRLS with Step-Halving

Each IRLS step minimizes the weighted quadratic score approximation (with optional ridge penalty $\Lambda$):
$$\min_{\beta} \left\| \begin{bmatrix} W^{1/2} X \\ \Lambda^{1/2} \end{bmatrix} \beta - \begin{bmatrix} W^{1/2} (z - o) \\ 0 \end{bmatrix} \right\|_2^2$$
using `ColPivQrSolver`, keeping condition number $\kappa_2(W^{1/2} X)$ instead of $\kappa_2(X^\top W X) = \kappa_2(W^{1/2} X)^2$ and extracting $(X^\top W X + \Lambda)^+$ directly from $R_{11}^{-1} R_{11}^{-\top}$. If the full candidate step $\Delta \beta$ increases penalized deviance or pushes $\eta = X \beta + o$ outside `model.is_valid_eta`, step-halving ($\beta + 2^{-k} \Delta \beta$) restores monotone deviance decrease. Requiring **both** relative deviance change and relative coefficient step $\le \text{tol}$ ensures quadratic convergence to full score accuracy $\|X^\top (y - \mu)\|_\infty < 10^{-11}$.

### 2.5 Strong-Rules Coordinate Descent, Duchi Simplex Projection & Restarted FISTA

- **ElasticNet CD (`solve_elastic_net_cd` / `solve_elastic_net_path`):** With normalized weights $\tilde{w}_i = w_i / \sum w_k$ and precomputed $a_j = \sum_i \tilde{w}_i X_{ij}^2$, coordinate $j$ updates in closed form via soft-thresholding:
  $$\beta_j^{\text{new}} = \frac{S\!\left(\sum_i \tilde{w}_i X_{ij} r_i + a_j \beta_j,\; \lambda \alpha \gamma_j\right)}{a_j + \lambda (1 - \alpha) \gamma_j},$$
  updating the residual $r \leftarrow r - \Delta_j X_{:, j}$ in $O(n)$. Along warm-start paths $\lambda_{\text{prev}} \ge \lambda$, Tibshirani's (2012) sequential strong rule screens out inactive coordinates satisfying $|\sum_i \tilde{w}_i X_{ij} r_i(\lambda_{\text{prev}})| < \gamma_j \alpha (2 \lambda - \lambda_{\text{prev}})$. Before terminating, residuals are recomputed from scratch to eliminate floating-point drift and exact subgradient KKT conditions are checked across **all** $p$ features; any violators enter the active set, guaranteeing global optimality.
- **Duchi Simplex Projection (`project_simplex`):** Sorts $v$ descending to $u_0 \ge \dots \ge u_{p-1}$, identifies $\rho = \max\{ j : u_j - \frac{1}{j+1}(\sum_{k=0}^j u_k - r) > 0 \}$, sets $\theta = \frac{1}{\rho + 1}(\sum_{k=0}^\rho u_k - r)$, and returns $\max(v_i - \theta, 0)$ in $O(p \log p)$.
- **FISTA (`minimize_fista`):** Combines Beck–Teboulle Nesterov acceleration ($O(1/k^2)$ rate) with adaptive Lipschitz backtracking and O'Donoghue–Candès gradient restart (resetting $t \leftarrow 1, y \leftarrow x_{k+1}$ whenever $\langle y_k - x_{k+1}, x_{k+1} - x_k \rangle > 0$), eliminating oscillatory ripples near boundary-active solutions.

### 2.6 Mehrotra Predictor-Corrector IPM for LP, Quantile Regression & Convex QP

- **Standard-Form LP (`solve_lp`):** Eliminating $\Delta s = r_d - A^\top \Delta y$ and $\Delta x = D (A^\top \Delta y - r_d) + S^{-1} r_c$ ($D = \operatorname{diag}(x_i / s_i)$) yields the symmetric $m \times m$ normal equations
  $$(A D A^\top) \Delta y = r_p + A D r_d - A S^{-1} r_c.$$
  The matrix $A D A^\top$ is factored **once** per iteration via diagonal-relative regularized `CholeskySolver` (with 2-step iterative refinement) and reused for both the affine-scaling predictor ($r_c^{\text{aff}} = -x \circ s$) and Mehrotra's second-order corrector ($r_c^{\text{corr}} = -x \circ s - \Delta x^{\text{aff}} \circ \Delta s^{\text{aff}} + \sigma \mu e$, $\sigma = (\mu_{\text{aff}} / \mu)^3$).
- **Portnoy–Koenker Frisch–Newton Quantile Regression (`solve_quantile_lp`):** Directly splitting $\beta = \beta^+ - \beta^-$ in primal QR creates an unbounded zero-cost ray $(\beta^+ + t, \beta^- + t)$ that causes cancellation along the central path, while solving the $(p + n) \times 2 n$ bounded-dual LP densely costs $O(n^3)$. Instead, `solve_quantile_lp` implements the dedicated Portnoy–Koenker (1997) Frisch–Newton Mehrotra IPM on:
  $$\min_{d, s \ge 0} -y^\top d \quad \text{s.t.} \quad X^\top d = (1 - \tau) X^\top \mathbf{1}_n,\; d + s = \mathbf{1}_n,$$
  with dual slacks $z, w \ge 0$ satisfying $X \beta + w - z = y$. Eliminating $(\Delta d, \Delta s, \Delta z, \Delta w)$ analytically via the strictly positive diagonal weights $q_i = (z_i / d_i + w_i / s_i)^{-1} = d_i s_i / (z_i s_i + w_i d_i)$ collapses both the affine predictor and Mehrotra corrector linear systems to a single **$p \times p$ SPD Cholesky** solve on $X^\top Q X$ (via `so_linalg::gram_xtwx`) in $O(n p^2 + p^3)$ time with zero $n \times n$ matrix allocations. Back-substituting $\Delta z_i$ and $\Delta w_i$ after canceling $d_i$ and $s_i$ algebraically eliminates all divisions by tiny boundary variables, dividing strictly by $\text{den}_i = z_i s_i + w_i d_i$.
- **Convex QP (`solve_qp`):** Eliminating slacks $\Delta s = -r_G - G \Delta x$ and duals $\Delta z = S^{-1}(r_c - Z \Delta s)$ ($W = \operatorname{diag}(z_i / s_i)$) gives the $(n + p) \times (n + p)$ saddle-point system:
  $$\begin{bmatrix} H + G^\top W G & A^\top \\ A & 0 \end{bmatrix} \begin{bmatrix} \Delta x \\ \Delta y \end{bmatrix} = \begin{bmatrix} -r_L - G^\top (S^{-1} r_c + W r_G) \\ -r_A \end{bmatrix}.$$
  Near active constraints ($w_i \sim 10^{12}$), unscaled indefinite LU can falsely reject $O(1)$ equality pivots. `so-optim` instead factors $H_{\text{aug}} = H + G^\top W G$ and the SPD Schur complement $S = A H_{\text{aug}}^{-1} A^\top$ separately via diagonal-relative regularized `CholeskySolver` (reused for predictor + corrector, plus 2-step iterative refinement against the unregularized KKT operator), and uses a **single coupled step length** $\alpha = \min(1, \eta \alpha_s, \eta \alpha_z)$ so primal and dual QP residuals contract uniformly by $(1 - \alpha)$.

---

## 3. Complexity & Memory Profile

| Routine | Per-Iteration Time | Working Memory | Hot-Loop Allocation |
| :--- | :--- | :--- | :--- |
| `brent_root` / `brent_min` | $O(1)$ + 1 eval | $O(1)$ | **Zero** |
| `nelder_mead` | $O(n^2)$ + 1–2 evals | $O(n^2)$ | **Zero** inside loop |
| `minimize_bfgs` | $O(n^2)$ | $O(n^2)$ | **Zero** inside loop |
| `minimize_lbfgs` | $O(m n)$ | $O(m n)$ | **Zero** inside loop |
| `minimize_lbfgs_b` | $O(k^2 n + k^3)$ ($k \le m$) | $O(m n + m^2)$ | Compact $2k \times 2k$ factor |
| `minimize_trust_region_ncg` | $O(k_{\text{cg}} \cdot \text{HVP})$ | $O(n)$ (or $O(n^2)$ dense $H$) | Cached $H$ once per outer step |
| `minimize_levenberg_marquardt` | $O((m + p) p^2)$ | $O((m + p) p)$ | Pre-allocated augmented QR matrix |
| `solve_irls` | $O((n + p) p^2)$ | $O((n + p) p)$ | Pre-allocated weighted QR buffer |
| `solve_elastic_net_cd` | $O(n \lvert \mathcal{A} \rvert)$ active sweep | $O(n + p)$ | **Zero** inside active sweep |
| `minimize_fista` | $O(n)$ + prox | $O(n)$ | **Zero** inside loop |
| `solve_lp` | $O(m^2 n + m^3)$ | $O(m^2 + n)$ | Reused factor for pred + corr |
| `solve_quantile_lp` | $O(n p^2 + p^3)$ | $O(n + p^2)$ | Zero $n \times n$ matrices; reused $p \times p$ Cholesky |
| `solve_qp` | $O(n^2 m + n^3 + n^2 p + p^3)$ | $O(n^2 + n p + p^2)$ | Reused Schur factor for pred + corr |

---

## 4. Edge Cases & Degeneracies

| Edge Case | Handling Strategy |
| :--- | :--- |
| Non-finite / domain-violating trial steps ($\log(\le 0)$, $\exp$ overflow) | Line search contracts upper bracket; trust-region treats $\rho = -\infty$ and shrinks $\Delta$; IRLS triggers step-halving; Nelder–Mead maps to $+\infty$ and contracts. |
| Negative curvature / saddle points in non-convex MLE | Steihaug–Toint CG follows negative-curvature direction to trust-region boundary; BFGS/L-BFGS enforce $s^\top y > 10^{-12}\|s\|\|y\|$ and reset if $g^\top d \ge 0$. |
| 1D Nelder–Mead ($n = 1$) | Uses classic parameters $(1, 2, 0.5, 0.5)$ because Gao–Han shrink $\delta = 1 - 1/n$ vanishes at $n = 1$. |
| Collinear or rank-deficient designs in IRLS / LM | `ColPivQrSolver` drops aliased columns cleanly to `0.0` while minimizing the weighted residual without NaN/Inf. |
| Rank-deficient PSD Hessian $H$ in QP (e.g., Synthetic Control with $J > T_0$) | Diagonal-relative regularization makes $H_{\text{aug}}$ SPD; 2-step iterative refinement restores $10^{-13}$ Newton direction accuracy. |
| Unbounded ray in primal Quantile Regression LP | Eliminated structurally by solving the compactly bounded Portnoy–Koenker dual LP ($z, w \in [0, 1]^n$). |
| Floating-point residual drift in coordinate descent | Full residual recomputation $r = y - \beta_0 - X \beta$ before every global KKT check. |

---

## 5. Literature & Oracle References

1. Nocedal, J. & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer. (Algorithms 3.5–3.6 Strong Wolfe, 4.1 Trust Region, 7.2 Steihaug–Toint CG, 7.4–7.5 L-BFGS, 14.3 Mehrotra IPM.)
2. Byrd, R. H., Nocedal, J., & Schnabel, R. B. (1994). Representations of quasi-Newton matrices and their use in limited memory methods. *Mathematical Programming*, 63(1), 129–156.
3. Byrd, R. H., Lu, P., Nocedal, J., & Zhu, C. (1995). A limited memory algorithm for bound constrained optimization. *SIAM J. Sci. Comput.*, 16(5), 1190–1208.
4. Brent, R. P. (1973). *Algorithms for Minimization without Derivatives*. Prentice-Hall.
5. Gao, F. & Han, L. (2012). Implementing the Nelder–Mead simplex algorithm with adaptive parameters. *Computational Optimization and Applications*, 51(1), 259–277.
6. Madsen, K., Nielsen, H. B., & Tingleff, O. (2004). *Methods for Non-Linear Least Squares Problems* (2nd ed.). Technical University of Denmark.
7. Friedman, J., Hastie, T., & Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate descent. *Journal of Statistical Software*, 33(1), 1–22.
8. Tibshirani, R. et al. (2012). Strong rules for discarding predictors in lasso-type problems. *JRSS-B*, 74(2), 245–266.
9. Beck, A. & Teboulle, M. (2009). A fast iterative shrinkage-thresholding algorithm for linear inverse problems. *SIAM J. Imaging Sciences*, 2(1), 183–202; O'Donoghue, B. & Candès, E. (2015). Adaptive restart for accelerated gradient schemes. *Foundations of Computational Mathematics*, 15(3), 715–732.
10. Duchi, J. et al. (2008). Efficient projections onto the $\ell_1$-ball for learning in high dimensions. *ICML 2008*.
11. Mehrotra, S. (1992). On the implementation of a primal-dual interior point method. *SIAM J. Optimization*, 2(4), 575–601.
12. Portnoy, S. & Koenker, R. (1997). The Gaussian hare and the Laplacian tortoise: computability of squared-error versus absolute-error estimators. *Statistical Science*, 12(4), 279–300.

---

[Architecture Overview](../../architecture/overview.md) &bull; [so-optim Specification](../../specifications/kernel/so-optim.md) &bull; [Verification & Oracles](../../architecture/verification-and-oracles.md) &bull; [Algorithm Design Notes](../README.md)
