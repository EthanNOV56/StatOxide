# Algorithm Design Notes

Algorithm design notes capture standalone mathematical derivations, numerical stability analyses, algorithmic complexity bounds, and degeneracy handling for non-trivial statistical and numerical routines across StatOxide. They sit alongside [Crate Specifications](../specifications/README.md): specifications define *what* the public API promises; algorithm notes document *how* the math stays accurate, fast, and numerically stable.

---

## Standard Algorithm Note Structure

Every design note follows five core sections:

1. **Problem Statement & Notation** — Formal statistical model, objective function, constraints, and dimension notation.
2. **Mathematical Derivation & Stability Analysis** — Closed-form / iterative derivations, analytic gradients/Hessians, scaling/log-space tricks, pivoting/regularization strategies, and finite-precision error bounds.
3. **Complexity & Memory Profile** — Asymptotic time/space bounds, allocation behavior (including zero-allocation inner loops), and Rayon parallelization granularity.
4. **Edge Cases & Degeneracies** — Rank deficiency, complete/quasi-complete separation, boundary variances, extreme tails, non-convergence diagnostics, and deterministic tie-breaking.
5. **Literature & Oracle References** — Primary papers/textbooks and authoritative reference implementations verified under [Verification & Oracles](../architecture/verification-and-oracles.md).

---

## Algorithm Design Note Registry

> [!NOTE]
> **19 Algorithm Design Notes (`0.4.0`–`0.8.0`):** All **7 Tier 1 Kernel (`kernel/`)** design notes (plus 2 standalone optimization primitive notes) and all **9 Tier 2 Modeling Domain (`domain/`)** design notes (plus 1 standalone CSCV note) are authored, implemented, and verified against **784/784** full-suite live external oracle tests across **32** suites and **V1–V18** adversarial boundaries.

### Tier 1 — Kernel (`kernel/`, 7 Notes + 2 Standalone Primitives)

| Topic | Crate | Design Note | Wave / Track | Status |
| :--- | :--- | :--- | :---: | :--- |
| Special Functions, Tail Asymptotics, Inverses, Quadrature &amp; Bluestein FFT | `so-special` | [kernel/special-functions.md](kernel/special-functions.md) | W1 | **Shipped (`0.4.0`)** |
| Rank-Revealing Decompositions, Matrix Equations, Banded/Sparse Cholesky &amp; CG-Accelerated HDFE | `so-linalg` | [kernel/hdfe-and-decompositions.md](kernel/hdfe-and-decompositions.md) | W1 / A3–A4 / ADR-004 | **Shipped (`0.8.0`, `LinearSpan 0.1.6`)** |
| Dual/Hyper-Dual Arithmetic, Static Compiled Reverse-Mode AD, Cholesky Pullback &amp; Forward-over-Reverse HVP | `so-autodiff` | [kernel/autodiff-graph.md](kernel/autodiff-graph.md) | W1 / A4 | **Shipped (`0.4.0`–`0.8.0`)** |
| Optimization Solvers: Strong Wolfe, L-BFGS-B, Trust-Region Newton-CG, QR-IRLS, Strong-Rules CD, FISTA &amp; Mehrotra IPM LP/QP | `so-optim` | [kernel/optimization-solvers.md](kernel/optimization-solvers.md) | W1 | **Shipped (`0.4.0`)** |
| Over-Relaxed Woodbury-ADMM Composite Convex QP (`solve_woodbury_admm_qp`) | `so-optim` | [woodbury_admm_qp.md](woodbury_admm_qp.md) | GH `#16` | **Shipped (`0.8.0`)** |
| Strictly Convex Quadratic-Plus-Log-Barrier Solver (`solve_log_barrier_qp`) | `so-optim` | [log_barrier_qp.md](log_barrier_qp.md) | GH `#18a` | **Shipped (`0.8.0`)** |
| Wilkinson–Rogers Formula Algebra, Orthogonal Contrasts &amp; QR-Projected Natural Cubic Splines | `so-formula` | [kernel/formula-and-splines.md](kernel/formula-and-splines.md) | W1 / A2–A3 | **Shipped (`0.4.0`–`0.8.0`)** |
| Tail-Accurate Distributions, Exact Samplers, Matrix-Variate Priors &amp; Unconstrained Bijector Jacobians | `so-dist` | [kernel/distributions-and-bijectors.md](kernel/distributions-and-bijectors.md) | W1 | **Shipped (`0.4.0`)** |
| First-Order Influence Functions, Multi-Stage Pullbacks, Composable HAC &amp; Paired Resampling | `so-infer` | [kernel/influence-functions.md](kernel/influence-functions.md) | ADR-003 / A2 | **Shipped (`0.5.0`–`0.8.0`)** |

### Tier 2 — Modeling Domains (`domain/`, 9 Notes + 1 Standalone Primitive)

| Topic | Crate | Design Note | Wave | Status |
| :--- | :--- | :--- | :---: | :--- |
| Statistical Tests, FFT-KDE, Deterministic Resampling, Online A/B Experimentation & Conformal Prediction | `so-stats` | [domain/stats-and-experiments.md](domain/stats-and-experiments.md) | W2 | **Shipped (`0.4.0`)** |
| Regression, Unified Sandwich/Cluster/CR2 & Wild Bootstrap Inference, Mixed-Effects, Debiased Lasso & Smoothing Splines/GAM | `so-reg` | [domain/regression-and-inference.md](domain/regression-and-inference.md) | W2 | **Shipped (`0.4.0`)** |
| Panel HDFE/RE/Dynamic GMM, IV (2SLS/LIML/GMM/CUE/JIVE/UJIVE), SUR/3SLS/Fama–MacBeth, Staggered DiD (CS/SA/BJS)/HonestDiD, SCM/SDID/ASCM & CCT RDD/CJM Density | `so-panel` | [domain/panel-and-quasi-experiments.md](domain/panel-and-quasi-experiments.md) | W3 | **Shipped (`0.4.0`)** |
| Unit-Root/Cointegration Tests, STL/HP/Spectral, Durbin–Koopman State-Space, SARIMAX/ETS, VAR/SVAR/Johansen VECM/LP, Markov Switching, GARCH/DCC/RV & SPA/MCS | `so-tsa` | [domain/tsa-statespace-and-garch.md](domain/tsa-statespace-and-garch.md) | W3 | **Shipped (`0.4.0`)** |
| Combinatorially Symmetric Cross-Validation (`cscv_overfitting_test`) | `so-tsa` | [cscv.md](cscv.md) | GH `#18b` | **Shipped (`0.8.0`)** |
| Generalized Random Forests, Honest Forests & 256-Bin Histogram GBDT | `so-learners` | [domain/grf-and-hist-gbdt.md](domain/grf-and-hist-gbdt.md) | W4 / ADR-004 | **Shipped (`0.8.0`, `ArborSum 0.3.0`)** |
| Causal Identification (`do`-Calculus / Shpitser–Pearl ID), Sensitivity Analysis, DoubleML, EconML & Optimal Policy Trees | `so-causal` | [domain/causal-identification-dml-econml.md](domain/causal-identification-dml-econml.md) | W4 | **Shipped (`0.4.0`)** |
| Survival Analysis: Non-Parametric Estimators, Cox PH (Efron/Breslow/Exact), Parametric AFT, Royston–Parmar Splines & Competing Risks | `so-survival` | [domain/survival-cox-aft-competing-risks.md](domain/survival-cox-aft-competing-risks.md) | W5 | **Shipped (`0.4.0`)** |
| Multivariate Analysis (PCA/EFA/CCA/MANOVA/GMM/GLasso), Lavaan SEM, Elliptical/Archimedean/Vine Copulas & Extreme Value Theory | `so-multivar` | [domain/multivariate-sem-copulas-evt.md](domain/multivariate-sem-copulas-evt.md) | W5 | **Shipped (`0.4.0`)** |
| Bayesian PPL, Non-Recursive Dynamic Multinomial NUTS, ADVI/Pathfinder, Adaptive-Tempering SMC & ArviZ-Grade PSIS-LOO | `so-bayes` | [domain/bayesian-ppl-nuts-vi-psis.md](domain/bayesian-ppl-nuts-vi-psis.md) | W5 | **Shipped (`0.4.0`)** |

---

[Architecture Overview](../architecture/overview.md) &bull; [Crate Specifications](../specifications/README.md) &bull; [Developer Documentation](../README.md)
