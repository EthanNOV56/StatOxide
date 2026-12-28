# Crate Specification: `so-linalg`

**Tier:** `kernel` (Rank 0) &bull; **Wave:** Wave 1 &bull; **Status:** Shipped (`0.4.0`–`0.8.0`); backed by `LinearSpan 0.1.6`.

StatOxide routes all linear algebra through `so-linalg`. Since `0.7.0`
(upgraded to `LinearSpan 0.1.6` in `0.8.0`), `so-linalg` uses `LinearSpan`
for matrix storage, arithmetic, factorizations, matrix equations, sparse and
banded solves (replacing `faer` from `0.4.0`–`0.6.0`).
The same checked views serve regression and covariance calculations. Spline
fits use the banded trace to compute effective degrees of freedom without
forming a dense inverse.

`so-linalg` maps failures to `SoError` and owns statistical validation,
grouped reductions, HDFE and the process-wide parallelism setting. On the
development branch, callers propagate `SoResult` from products, inverses,
SVD rank selection, leverage, PSD reconstruction and sparse-to-dense conversion.
LinearSpan checks active inputs and output range for GEMM and tensor products.
StatOxide validates masked GEMV columns as well. For grouped sums the caller
can reuse one `so_linalg::NeumaierSum` per group. Only groups flagged by
`finish()` need a second pass with exact accumulation.

`real_eigenvalues` supplies VAR companion roots. `generalized_eigenvalues`
requires a positive definite second matrix for MANOVA. The IV path retains
its explicit positive-eigenspace cutoff when the second matrix can be
singular. `ordered_q_columns` preserves score order and nullspace width
for PCA and natural splines. `EquilibratedCholesky::factor_strict` checks
a scale-adjusted eigenvalue ratio before factoring without jitter.

Run `CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4 cargo test -p so-linalg` to check
these contracts. Repeat with `--no-default-features` for sequential dispatch.

## 1. Scope & Non-Goals

### In Scope

1. **Vocabulary Re-Exports, Parallelism Control & Zero-Copy Views (`view`):**
   - Re-export core LinearSpan matrix/vector vocabulary types and global parallelism controls (`Mat`, `MatRef`, `MatMut`, `Col`, `ColRef`, `ColMut`, `Par`, `get_global_parallelism`, `set_global_parallelism`).
   - Zero-copy column-major and strided row-major `MatRef` views, finite-entry validation (`validate_finite_mat`), column-major SIMD-aligned copies (`mat_from_row_major`), and basic symmetric Gram (`gram_xtx`, `gram_xtx_with_par`, `gram_xtwx`, `gram_xtwx_with_par`), inner-product, norm, trace, and outer-product kernels.
2. **Dense Numerically Stable Decompositions (`decomp`):**
   - `ColPivQrSolver`: Rank-revealing column-pivoted QR ($A \Pi = Q R$, `factor` / `factor_with_par`) for ill-conditioned and rank-deficient least squares, $(X^\top X)^+$ via $R_{11}^{-1} R_{11}^{-\top}$, and $O(m r^2)$ leverage diagonal $h_{ii}$.
   - `SvdSolver`: Thin SVD ($A = U \Sigma V^\top$, `factor_thin` / `factor_thin_with_par`) with relative rank detection, spectral condition number $\kappa_2$, minimum-norm least squares, and Moore–Penrose pseudoinverse.
   - `CholeskySolver`: SPD $L L^\top$ factorization (`factor` / `factor_with_par`), linear solve, lower-triangular whitening solve $L^{-1} b$, symmetric inverse, and overflow-free log-determinant $2 \sum_i \ln L_{ii}$.
   - `SymEigSolver`: Symmetric eigendecomposition ($A = U \Lambda U^\top$, `factor` / `factor_with_par`, eigenvalues sorted non-decreasing), spectral nearest-PSD projection, Roy–Vetterli effective rank, and symmetric PSD square root.
   - `LuSolver`: Partial-pivoting LU ($P A = L U$, `factor` / `factor_with_par`), singularity rejection, solve, inverse, determinant, and overflow-safe `(sign, log_abs_det)`.
3. **Matrix Products & Control/Econometric Equations (`matrix_eq`):**
   - Kronecker ($A \otimes B$) and Khatri–Rao ($A \odot B$) products.
   - Discrete Lyapunov ($X = A X A^\top + Q$) via Smith doubling and discrete Sylvester ($X - A X B = C$) via norm-balanced Smith doubling with Kronecker LU fallback.
   - Sherman–Morrison–Woodbury low-rank inverse update $(A + U C V)^{-1}$.
4. **Sparse CSC & Banded SPD Solvers (`sparse`):**
   - `SparseCsc`: Triplet construction with deterministic duplicate summation, CSC SpMV, Jacobi-preconditioned Conjugate Gradient (`solve_spd_cg`), and exact AMD-ordered sparse Cholesky (`solve_spd_cholesky`).
   - `solve_banded_spd`: Banded Cholesky in $O(n b^2)$ for positive half-bandwidth $b$. If any $L_{ii}^2 \le A_{ii}/1024$, up to four compensated residual corrections reuse the factor in $O(nb)$ time per step with two additional workspace vectors. The threshold applies to all positive bandwidths. See [LinearSpan #6](https://github.com/EthanNOV56/LinearSpan/issues/6) for the HP filter reproducer.
5. **High-Dimensional Fixed-Effects Engine (`hdfe`):**
   - `HdfeSpec`, `HdfeResult`, `HdfeDemeanOutput`: Iterative singleton pruning (Correia 2015), Union–Find connected-component absorbed degrees of freedom, exact $O(n)$ 1-way weighted demeaning, and CG-accelerated symmetric alternating projections for $G \ge 2$ fixed-effect dimensions.

### Explicit Non-Goals

- No statistical estimators (OLS/GLM/panel inference, standard errors, hypothesis tests belong in `so-reg` / `so-panel`).
- No system BLAS/LAPACK FFI (`blas-src`, `lapack-src`, `openblas-src`), `nalgebra`, or `ndarray` copy loops.
- No Python/PyO3 or Arrow FFI types (strictly isolated in `so-py`).
- No `unsafe` code anywhere in the crate (`#![forbid(unsafe_code)]`).

### Dependency Boundary

Enforced mechanically by [tools/policy.toml](../../../../tools/policy.toml):

- Allowed workspace dependencies: `so-core` only.
- The runtime dependency is `linearspan` with `serde`. The default `rayon` feature enables `linearspan/rayon`. A direct `rayon` dependency is used only by tests.

---

## 2. Public Rust API Contract

### Crate-Root Re-Exports (`so_linalg`)

- LinearSpan vocabulary types & parallelism control: `Mat`, `MatRef`, `MatMut`, `Col`, `ColRef`, `ColMut`, `Par`, `get_global_parallelism`, `set_global_parallelism`.
- `view`: `mat_ref_col_major`, `mat_ref_row_major`, `col_ref_from_slice`, `mat_from_row_major`, `validate_finite_mat`, `mat_to_row_major`, `col_to_vec`, `mat_add`, `mat_sub`, `mat_mul`, `mat_mul_into`, `mat_mul_t`, `mat_vec_mul`, `mat_vec_mul_into`, `mat_vec_update`, `gram_xtx`, `gram_xtx_with_par`, `gram_xtwx`, `gram_xtwx_with_par`, `ProductWorkspace`, `dot`, `compensated_dot`, `column_dot`, `frobenius_inner`, `inf_norm`, `l2_norm`, `outer_product`, `trace`, `frobenius_norm`.
- `decomp`: `ColPivQrSolver`, `SvdSolver`, `CholeskySolver`, `SymEigSolver`, `LuSolver`.
- `matrix_eq`: `kronecker`, `khatri_rao`, `solve_discrete_lyapunov`, `solve_discrete_sylvester`, `woodbury_update`.
- `sparse`: `SparseCsc`, `solve_banded_spd`, `banded_spd_trace_ainv_b`.
- `hdfe`: `HdfeSpec`, `HdfeResult`, `HdfeDemeanOutput`.

### Error Taxonomy (`so_core::SoError`)

| Condition | Returned `SoError` Variant |
| :--- | :--- |
| Empty matrix/vector, negative tolerance or negative HDFE weights, out-of-bounds triplet, `max_iter == 0`, bandwidth $\ge n$, overflowed shape product | `SoError::InvalidInput` |
| Incompatible slice length, non-square matrix where square required, mismatched RHS/LHS/weight dimensions | `SoError::DimensionMismatch` |
| Any `NaN`, `+inf`, or `-inf` in input matrices, vectors, weights, triplets, or tolerances | `SoError::NonFiniteInput` |
| Zero active observations before or after HDFE singleton pruning | `SoError::InsufficientObservations` |
| Non-SPD pivot in dense/sparse/banded Cholesky, non-positive curvature in sparse CG, numerically singular LU pivot, singular Woodbury capacitance | `SoError::SingularMatrix` |
| Non-convergent SVD/EVD, Schur-unstable Lyapunov ($\rho(A) \ge 1$), exceeded iteration budget in sparse CG or multi-way HDFE | `SoError::ConvergenceFailure` |
| Intermediate overflow/non-finite solve output (e.g., overflowing $R_{11}^{-1}$, SVD singular value, or symmetric EVD eigenvalue), subnormal/overflowing HDFE group weight reciprocals, or sparse allocation failure | `SoError::NumericalInstability` |

---

## 3. Mathematical & Numerical Invariants

1. **Validation.** Factorizations and solver calls check shapes and finiteness. A zero coefficient cannot hide a non-finite covariate. Dense Cholesky validates both triangles and factors the lower triangle. Signed weights are supported by weighted Gram products.
2. **Scale-Invariant Relative Rank Thresholds:** Both `ColPivQrSolver::factor(a, tol)` and `SvdSolver::{rank, solve_ls, pinv}(tol)` interpret `tol` as a **relative** threshold multiplied by $\max_i |R_{ii}|$ or $\sigma_{\max}$ respectively, defaulting to $\max(m, n) \cdot \varepsilon_{\text{mach}}$ when `tol` is `None`. Rank is invariant under nonzero scalar scaling $c A$.
3. **Basic Pivoted vs. Minimum-Norm Rank-Deficient LS:**
   - `ColPivQrSolver::solve_ls` returns the **basic pivoted solution** (aliased dependent columns receive `0.0`, matching LINPACK `dqrdc2` and R `lm.fit`) while achieving the exact minimal residual $\|A x - b\|_2$. Its `xtx_pinv` returns the matching symmetric reflexive generalized inverse $\Pi \operatorname{diag}(R_{11}^{-1} R_{11}^{-\top}, 0) \Pi^\top$ without ever forming $X^\top X$.
   - `SvdSolver::solve_ls` returns the **minimum-$\ell_2$-norm** solution $V \Sigma^+ U^\top b$, and `SvdSolver::pinv` returns the exact Moore–Penrose pseudoinverse $A^+$.
4. **Eigenvalue Ordering, Equilibration & Bitwise Symmetry:**
   - `SymEigSolver` uses the symmetric part of its input, power-of-two working scales and ascending eigenvalue order. A non-finite or negative floor for `nearest_psd` is an error.
   - `SymEigSolver::effective_rank` normalizes eigenvalues before computing entropy and returns zero for the zero matrix. The result for a nonzero matrix is bounded by $[1,n]$.
   - `gram_xtx`, `gram_xtwx`, `ColPivQrSolver::xtx_pinv`, `SymEigSolver::nearest_psd`, `SymEigSolver::sqrt_psd`, and symmetric-input `solve_discrete_lyapunov` explicitly symmetrize off-diagonal entries with an overflow- and subnormal-safe midpoint so output matrices are bitwise symmetric.
5. **Overflow-Free Determinants & Norms:**
   - `CholeskySolver::log_det` computes $2 \sum_i \ln L_{ii}$ without forming $\det(A)$.
   - `LuSolver::log_abs_det` returns `(sign, sum_i ln |U_ii|)` matching `numpy.linalg.slogdet`.
   - `l2_norm` and `frobenius_norm` use LinearSpan scaled norms. The former propagates IEEE non-finites and the latter returns a checked result.
6. **Zero-Allocation Hot Loops:** Smith doubling (`solve_discrete_lyapunov`, `solve_discrete_sylvester`), Jacobi-PCG (`SparseCsc::solve_spd_cg`), and CG-accelerated HDFE demeaning (`HdfeResult::demean_columns`) pre-allocate all scratch buffers outside their iteration loops.
7. **HDFE Exactness, Scale Equivariance & DOF Contract:**
   - Iterative singleton pruning runs to a deterministic fixed point (Correia 2015); compact active group indices are stored as `u32` (with explicit checked rejection when `n_active > u32::MAX`).
   - Reciprocal group weight sums $1 / W_{g,c}$ are verified finite and strictly positive during `HdfeSpec::prepare`, returning `SoError::NumericalInstability` on subnormal underflow or overflow.
   - CG stopping uses the pure relative target $\max(\text{tol} \cdot \|y\|_W, \text{f64::MIN\_POSITIVE})$ with scale-invariant curvature restarts, preserving exact scale equivariance $M_{\mathcal{F}}(\alpha v) = \alpha M_{\mathcal{F}}(v)$.
   - `HdfeResult::for_each_demeaned_slice` and `HdfeResult::demean_slices` demean arbitrary column batches sharing one CG scratch allocation without cloning `HdfeResult`; `HdfeResult::{active_indices, tol, compact_group_ids, group_inv_weight_bounds, weight_scale, absorbed_dof_for_dims}` support zero-duplication reuse and proportional weight-scale invariance in `so-panel`.
   - Absorbed degrees of freedom are **exact** for 1-way ($K_0$) and 2-way ($K_0 + K_1 - C(0, 1)$ via bipartite Union–Find; Abowd–Creecy–Kramarz 2002), and use the standard pairwise Union–Find deduction $\sum_g K_g - \sum_{g=1}^{G-1} \max_{h < g} C(h, g)$ for $G \ge 3$ (matching `reghdfe`/`fixest`).
   - Detailed derivations and stability analyses live in [HDFE & Decompositions Algorithm Note](../../algorithms/kernel/hdfe-and-decompositions.md).

8. **Parallelism.** LinearSpan selects sequential execution for small workloads and inside outer Rayon workers. Otherwise StatOxide applies its process-wide setting to default dense factorizations, GEMM and Gram products. Explicit `_with_par` methods forward a per-call policy. A factor’s subsequent solves can use LinearSpan’s own scheduling rules.

---

## 4. Surface Exposure Contract

- **Rust Umbrella (`statoxide`):** Re-exported as `statoxide::linalg` behind the `linalg` Cargo feature (included in `kernel` and default `full`), with core matrix types (`Mat`, `MatRef`, `MatMut`, `Col`, `ColRef`, `ColMut`, `ProductWorkspace`), parallelism controls (`Par`, `get_global_parallelism`, `set_global_parallelism`), decompositions (`ColPivQrSolver`, `SvdSolver`, `CholeskySolver`, `SymEigSolver`, `LuSolver`, `EquilibratedLu`, `EquilibratedCholesky`), `SparseCsc`, and `HdfeSpec`/`HdfeResult`/`HdfeDemeanOutput` exposed in `statoxide::prelude`.
- **Python Facade (`so-py`):** Shipped as `statoxide.linalg` (`so.linalg`) exposing zero-copy NumPy-backed dense/sparse/HDFE routines (`col_piv_qr_ls`, `svd`, `cholesky_solve`, `lu_solve`, `sym_eig`, `solve_discrete_lyapunov`, `solve_discrete_sylvester`, `woodbury_update`, `solve_banded_spd`, `sparse_csc_solve_spd_cg`, `sparse_csc_solve_spd_cholesky`, `hdfe_demean`), while also constructing zero-copy `MatRef`/`ColRef` views across all domain estimators with the GIL released.

---

## 5. Oracle Verification Plan

Verification tolerances follow [Verification & Oracles](../../architecture/verification-and-oracles.md) ($\le 10^{-12} \cdot \kappa(A)$ for dense linear algebra, $\le 10^{-10}$ to $10^{-11}$ for well-conditioned HDFE and banded/sparse solves):

| Routine | Reference Oracle / Identity | Target Tolerance |
| :--- | :--- | :--- |
| `ColPivQrSolver` vs. `SvdSolver` | Ill-conditioned Hilbert $H_8$, Longley-scale rank-deficient design, exact $X(X^\top X)^{-1} X^\top$ hat diagonal | Fitted/projection parity $\le 10^{-9}$; full-rank $(X^\top X)^{-1}$ & $h_{ii}$ $\le 10^{-12}$ |
| `CholeskySolver`, `LuSolver` | Exact inverse $A A^{-1} = I$, $\ln \det(A) = 2 \sum \ln L_{ii}$, $L(L^{-1} v) = v$, analytic determinant | $\le 10^{-12}$ |
| `SymEigSolver` | Exact spectrum, idempotency of `nearest_psd`, $(A^{1/2})^2 = A$, $\operatorname{erank}(I_n) = n$ | $\le 10^{-12}$ |
| `solve_discrete_lyapunov`, `solve_discrete_sylvester` | Direct residual $\|X - A X A^\top - Q\|_F$, $\|X - A X B - C\|_F$, Kronecker reference | $\le 10^{-12}$ |
| `woodbury_update` | Direct LU inversion of $A + U C V$ | $\le 10^{-12}$ |
| `SparseCsc::{solve_spd_cg, solve_spd_cholesky}` | Dense `CholeskySolver` reference & residual $\|A x - b\|_2$ | $\le 10^{-10}$ (CG), $\le 10^{-12}$ (Cholesky) |
| `solve_banded_spd` | Dense `CholeskySolver` for HP at $\lambda=1600$, statsmodels cycles through $\lambda=14400$, constant-input identity at $\lambda=14400$ | $10^{-11}$ for dense and statsmodels, $10^{-12}$ for the constant after rescaling |
| `banded_spd_trace_ainv_b` | Analytic two-by-two trace with padded off-diagonals | $10^{-13}$ |
| `HdfeSpec` / `HdfeResult` | Exact dummy-variable weighted OLS projection via `ColPivQrSolver` (1-way, 2-way disconnected, 3-way weighted), Correia cascading singletons, exact rank = `absorbed_dof` | Residual parity $\le 10^{-11}$; exact integer DOF & active mask |

---

[Architecture Overview](../../architecture/overview.md) &bull; [ADR-001](../../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [HDFE & Decompositions Algorithm Note](../../algorithms/kernel/hdfe-and-decompositions.md) &bull; [Crate Specifications](../README.md)
