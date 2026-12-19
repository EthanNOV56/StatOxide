# Crate Specification: `so-optim`

**Tier:** `kernel` (Rank 0) &bull; **Wave:** Wave 1 &bull; **Status:** Shipped (`0.4.0`)

`so-optim` is the unified numerical optimization kernel for StatOxide. It provides pure-Rust continuous, box-constrained, nonlinear least-squares, iteratively reweighted least-squares (IRLS), proximal/coordinate-descent, and primal-dual interior-point (LP/QP) solvers powering all higher-tier statistical estimation crates (`so-reg`, `so-panel`, `so-tsa`, `so-survival`, `so-multivar`, `so-causal`, `so-bayes`).

---

## 1. Scope & Non-Goals

### In Scope

1. **Unified Objective Contracts, Box Bounds & Finite-Difference Wrappers (`traits`):**
   - `ScalarObjective`, `DiffObjective`, and `TwiceDiffObjective` (with optional matrix-free `hvp` override via `has_custom_hvp`).
   - `Bounds`: per-coordinate box constraints $[l_i, u_i]$ with exact projection (`project`) and Byrd–Lu–Nocedal–Zhu projected gradient infinity norm (`projected_grad_norm`).
   - `OptimStatus`, `OptimConfig`, and `OptimResult` (with full lossless `serde` round-tripping including `inv_hessian: Option<Mat<f64>>`).
   - `FiniteDiffObjective`: scale-adaptive central-difference gradient ($h_i = \varepsilon^{1/3}\max(1, |x_i|)$) and central / two-level Richardson-extrapolated Hessian ($h_i = \varepsilon^{1/4}\max(1, |x_i|)$ or $\varepsilon^{1/5}\max(1, |x_i|)$).
2. **1D Root Finding & Unimodal Minimization (`root1d`):**
   - `brent_root` / `brent_root_try`: Brent–Dekker bracketed root finder (inverse quadratic interpolation + secant + guaranteed bisection).
   - `brent_min` / `brent_min_try`: Brent parabolic interpolation + golden-section 1D minimizer (profiled REML, Box–Cox, bandwidth selection).
   - `golden_section_min` / `golden_section_min_try`: single-evaluation-per-step golden-section search.
3. **Line Search (`line_search`):**
   - `strong_wolfe_line_search`: Nocedal & Wright Algorithms 3.5 & 3.6 with safeguarded cubic Hermite zoom and automatic step contraction on domain errors / non-finite values.
   - `armijo_backtracking`: standard and box-projected Armijo sufficient-decrease backtracking.
4. **Derivative-Free Optimization (`simplex`):**
   - `nelder_mead`: Gao–Han (2012) dimension-adaptive Nelder–Mead simplex with shrink step and simultaneous diameter + function-spread convergence.
   - `powell`: Powell's conjugate direction-set method backed by downhill bracketing + `brent_min` and linear-independence direction replacement safeguard.
5. **Quasi-Newton & Box-Constrained Optimization (`lbfgs`):**
   - `minimize_bfgs`: dense symmetric BFGS with curvature safeguard $s^\top y > 10^{-12} \|s\|_2 \|y\|_2$, initial Hessian scaling, and returned `inv_hessian` for asymptotic covariance approximation.
   - `minimize_lbfgs`: two-loop recursion with configurable memory `m` (default `10`), Strong Wolfe line search, and zero-allocation cyclic history buffers.
   - `minimize_lbfgs_b`: Byrd–Lu–Nocedal–Zhu (1995) L-BFGS-B using compact Hessian representation $B_k = \theta I - W M W^\top$, exact piecewise-linear Generalized Cauchy Point, exact Sherman–Morrison–Woodbury active-set subspace minimization, and feasible Strong Wolfe / projected Armijo line search.
6. **Second-Order Trust-Region & Nonlinear Least Squares (`newton`):**
   - `minimize_trust_region_ncg`: Steihaug–Toint truncated CG inside $\|p\|_2 \le \Delta$ with cancellation-free boundary root finding, negative-curvature escape, and adaptive trust-region radius update.
   - `LeastSquaresObjective` & `minimize_levenberg_marquardt`: Madsen–Nielsen–Tingleff smooth damping update with QR-augmented solves (`ColPivQrSolver` on $[J; \sqrt{\lambda} I]$) and Gauss–Newton covariance $(J^\top J)^+$.
7. **Generic QR-Based Step-Halving IRLS (`irls`):**
   - `IrlsModel` trait (`working_weights_and_response`, `deviance`, `is_valid_eta`) and `solve_irls` solving weighted design $\sqrt{W} X$ via `ColPivQrSolver` (never $X^\top W X$), with step-halving, optional exposure offset, prior weights, and $L_2$ ridge penalty.
8. **Non-Smooth Convex Optimization (`proximal`):**
   - `CoordinateDescentConfig`, `compute_lambda_max`, `solve_elastic_net_cd`, and `solve_elastic_net_path`: weighted $L_1 + L_2$ coordinate descent with Tibshirani (2012) sequential strong rules, active-set cycling, optional `non_negative` bounds, penalty factors, and exact global subgradient KKT verification.
   - `project_simplex` / `project_simplex_in_place`: exact Duchi (2008) $O(p \log p)$ simplex projection.
   - `minimize_fista`: Beck–Teboulle (2009) FISTA with adaptive Lipschitz backtracking and O'Donoghue–Candès (2015) adaptive gradient restart.
9. **Primal-Dual Interior-Point Conic Solvers (`ipm`):**
   - `solve_lp`: Mehrotra predictor-corrector primal-dual IPM for standard-form LP ($\min c^\top x$ s.t. $A x = b, x \ge 0$) with diagonal-relative regularized Cholesky on $A D A^\top$ and iterative refinement.
   - `solve_quantile_lp`: linear quantile regression via the Portnoy–Koenker bounded-dual LP formulation.
   - `solve_qp`: Mehrotra predictor-corrector primal-dual IPM for convex QP ($\min \frac{1}{2} x^\top H x + c^\top x$ s.t. $A x = b, G x \le h$) supporting unconstrained, equality-only, inequality-only, and mixed constraints via pure-SPD Schur-complement KKT factorization + iterative refinement.

### Explicit Non-Goals

- No model-specific statistical inference (p-values, sandwich covariances, GLM families/links, quantile standard errors, or synthetic-control placebo inference belong in `so-reg`, `so-panel`, and `so-causal`).
- No direct `linearspan` dependency: all matrix types and dense decompositions come exclusively from [so-linalg.md](so-linalg.md).
- No reverse-mode automatic differentiation graph (implemented cleanly in sibling kernel crate `so-autodiff`, which plugs directly into `TwiceDiffObjective::hvp` and `so-bayes`).
- No `unsafe` code (`#![forbid(unsafe_code)]`) and zero panics/unwraps in library code.

### Dependency Boundary

Enforced mechanically by [tools/policy.toml](../../../../tools/policy.toml):

- Allowed workspace dependencies: `so-core` and `so-linalg`.
- Allowed external production dependencies: `serde`.
- Forbidden dependencies: `linearspan`, `libm`, `pyo3`, `numpy`, `statrs`, `nalgebra`, system BLAS/LAPACK.

---

## 2. Public Rust API Contract

### Crate-Root Re-Exports (`so_optim`)

- `traits`: `ScalarObjective`, `DiffObjective`, `TwiceDiffObjective`, `Bounds`, `OptimStatus`, `OptimConfig`, `OptimResult`, `FiniteDiffObjective`.
- `root1d`: `brent_root`, `brent_root_try`, `brent_min`, `brent_min_try`, `golden_section_min`, `golden_section_min_try`.
- `line_search`: `LineSearchPoint`, `LineSearchResult`, `WolfeConfig`, `ArmijoConfig`, `strong_wolfe_line_search`, `armijo_backtracking`.
- `simplex`: `NelderMeadConfig`, `PowellConfig`, `nelder_mead`, `powell`.
- `lbfgs`: `LbfgsConfig`, `minimize_bfgs`, `minimize_lbfgs`, `minimize_lbfgs_b`.
- `newton`: `TrustRegionConfig`, `LeastSquaresObjective`, `LevenbergMarquardtConfig`, `minimize_trust_region_ncg`, `minimize_levenberg_marquardt`.
- `irls`: `IrlsModel`, `IrlsConfig`, `IrlsResult`, `solve_irls`.
- `proximal`: `CoordinateDescentConfig`, `ElasticNetResult`, `ElasticNetPathResult`, `GramSufficientStats`, `ValidatedGram`, `FistaConfig`, `compute_lambda_max`, `center_gram_sufficient_stats`, `solve_elastic_net_cd`, `solve_elastic_net_path`, `solve_elastic_net_gram_cd`, `solve_elastic_net_gram_path`, `project_simplex`, `project_simplex_in_place`, `minimize_fista`.
- `ipm`: `IpmConfig`, `LpResult`, `QuantileLpResult`, `QpResult`, `solve_lp`, `solve_quantile_lp`, `solve_qp`.

### Error Taxonomy (`so_core::SoError`)

| Condition | Returned `SoError` Variant |
| :--- | :--- |
| Empty `x0`/matrices, invalid bracket ($a \ge b$), unbracketed root, negative tolerances/weights/penalties, invalid Wolfe/Armijo/trust-region/IPM bounds, `max_iter == 0`, `tau` outside `(0, 1)`, invalid initial `eta` | `SoError::InvalidInput` |
| Mismatched gradient, Hessian, Jacobian, bounds, offset, weight, constraint, or RHS dimensions | `SoError::DimensionMismatch` |
| Any `NaN` or infinite value in `x0`, bounds, matrices, responses, weights, offsets, or tolerances | `SoError::NonFiniteInput` |
| Non-finite objective/gradient/residual at starting point, negative IRLS working weight, non-finite finite-difference derivative | `SoError::NumericalInstability` |
| Irrecoverably singular KKT or normal-equation system in IPM | `SoError::SingularMatrix` |
| 1D bracket or line-search failure to converge within iteration budget | `SoError::ConvergenceFailure` |

Note: Multi-dimensional iterative optimizers (`nelder_mead`, `powell`, `minimize_bfgs`, `minimize_lbfgs`, `minimize_lbfgs_b`, `minimize_trust_region_ncg`, `minimize_levenberg_marquardt`, `solve_irls`, `minimize_fista`, `solve_lp`, `solve_qp`) return terminal iterate diagnostics in their structured result (`converged: false`, `status: MaxIterations | LineSearchFailed | Stagnated`) rather than discarding partial progress on non-convergence.

---

## 3. Mathematical & Numerical Invariants

1. **No Silent Corruption:** Every solver validates finite inputs and shapes up front. Non-finite trial steps during line search, trust-region evaluation, Nelder–Mead reflection, or IRLS step-halving trigger safe contraction/rejection rather than propagating `NaN`.
2. **Condition-Preserving Factorizations:**
   - `solve_irls` and `minimize_levenberg_marquardt` solve weighted/damped least-squares systems via `ColPivQrSolver` on $\sqrt{W} X$ and $[J; \sqrt{\lambda} I]$, avoiding normal-equation condition-number squaring.
   - `solve_qp` solves saddle-point Newton systems via pure-SPD Schur-complement Cholesky factorization ($H_{\text{aug}}$ and $A H_{\text{aug}}^{-1} A^\top$) with diagonal-relative Tikhonov regularization and iterative refinement, remaining immune to extreme $10^{12}$ active-set scaling disparities.
3. **Exact First-Order / KKT Verification:**
   - `minimize_lbfgs_b` certifies exact box KKT optimality via $\|P_{[l, u]}(x - \nabla f(x)) - x\|_\infty \le \text{grad\_tol}$.
   - `solve_elastic_net_cd`, `solve_elastic_net_path`, `solve_elastic_net_gram_cd`, and `solve_elastic_net_gram_path` periodically recompute residuals/gradients from scratch (eliminating rank-1 update drift) and check exact subgradient KKT conditions across all $p$ features before declaring convergence. `GramSufficientStats::validate_psd` hard-rejects asymmetric Gram matrices (`InvalidInput`), negative diagonals, Cauchy–Schwarz violations, and indefinite matrices with $\lambda_{\min} < -10^{-8}\lambda_{\max}$ (`NumericalInstability`), while projecting benign subtraction jitter in $[-10^{-8}\lambda_{\max}, 0)$ onto the PSD cone once per regularization path.
   - `solve_lp` and `solve_qp` require simultaneous satisfaction of relative primal feasibility, relative dual stationarity, relative duality gap, and mean complementarity $\mu$.
4. **Zero-Allocation Hot Loops:** `minimize_lbfgs` cyclic two-loop buffers, `nelder_mead` simplex workspaces, `strong_wolfe_line_search` trial buffers, and `solve_irls` QR workspaces are pre-allocated outside their iteration loops.
5. **Deterministic Execution:** Every routine in `so-optim` is 100% deterministic for fixed inputs and configuration.

Detailed mathematical derivations and stability proofs are documented in [Optimization Solvers Algorithm Note](../../algorithms/kernel/optimization-solvers.md).

---

## 4. Surface Exposure Contract

- **Rust Umbrella (`statoxide`):** Re-exported as `statoxide::optim` behind the `optim` Cargo feature (included in `kernel` and default `full`), with core traits, configs, and Gram-matrix ElasticNet entry points (`ScalarObjective`, `DiffObjective`, `TwiceDiffObjective`, `Bounds`, `OptimConfig`, `OptimResult`, `OptimStatus`, `LbfgsConfig`, `CoordinateDescentConfig`, `GramSufficientStats`, `ValidatedGram`, `center_gram_sufficient_stats`, `solve_elastic_net_gram_cd`, `solve_elastic_net_gram_path`, `IpmConfig`) in `statoxide::prelude`.
- **Python Facade (`so-py`):** Shipped as `statoxide.optim` (`so.optim`), exposing 1D root/minimization (`brent_root`, `brent_min`, `golden_section_min`), unconstrained/box/second-order/NLS solvers (`nelder_mead`, `powell`, `minimize_bfgs`, `minimize_lbfgs`, `minimize_lbfgs_b`, `minimize_trust_region_ncg`, `minimize_levenberg_marquardt`), non-smooth solvers (`project_simplex`, `compute_lambda_max`, `solve_elastic_net_cd`, `solve_elastic_net_path`, `minimize_fista`), and Mehrotra IPM solvers (`solve_lp`, `solve_quantile_lp`, `solve_qp`).

---

## 5. Oracle Verification Plan

Verification tolerances follow [Verification & Oracles](../../architecture/verification-and-oracles.md):

| Solver Family | Benchmark / Reference Oracle | Target Tolerance |
| :--- | :--- | :--- |
| `brent_root`, `brent_min`, `golden_section_min` | Analytic transcendental & polynomial roots/minima (`scipy.optimize.brentq`, `minimize_scalar`) | $\le 10^{-13}$ (roots & zero-minimum problems) |
| `nelder_mead`, `powell` | 2D Rosenbrock, Beale (`scipy.optimize.minimize`) | $\le 10^{-10}$ on parameter recovery |
| `minimize_bfgs`, `minimize_lbfgs`, `minimize_trust_region_ncg` | 2D & 10D Rosenbrock, Beale, double-well saddle escape, Logistic MLE (`scipy.optimize`) | $\le 10^{-10}$ on parameters and $\|\nabla f\|_\infty$ |
| `minimize_lbfgs_b` | Box-constrained quadratic & constrained Rosenbrock with active lower/upper faces (`scipy.optimize.minimize(method='L-BFGS-B')`) | $\le 10^{-10}$ KKT projected gradient & parameters |
| `minimize_levenberg_marquardt` | Exponential decay nonlinear least squares (`scipy.optimize.least_squares(method='lm')`) | $\le 10^{-10}$ parameter recovery |
| `solve_irls` | Logistic & exposure-offset Poisson GLMs (R `stats::glm.fit`, `statsmodels.GLM`) | $\le 10^{-11}$ exact score $\|X^\top (y - \mu)\|_\infty$ |
| `solve_elastic_net_cd`, `solve_elastic_net_path` | Correlated ElasticNet single-$\lambda$ & warm-start path (R `glmnet`) | $\le 10^{-10}$ exact subgradient KKT violation |
| `minimize_fista`, `project_simplex` | Boundary-active simplex-constrained quadratic | $\le 10^{-9}$ parameter & simplex sum $\le 10^{-13}$ |
| `solve_lp`, `solve_quantile_lp`, `solve_qp` | Textbook LP, Quantile Regression (`quantreg::rq`, `statsmodels.QuantReg`), Synthetic Control simplex QP (`CVXPY`/`Clarabel`) | $\le 10^{-10}$ primal, dual & complementarity KKT residuals |

---

[Architecture Overview](../../architecture/overview.md) &bull; [ADR-001](../../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [Optimization Solvers Algorithm Note](../../algorithms/kernel/optimization-solvers.md) &bull; [Crate Specifications](../README.md)
