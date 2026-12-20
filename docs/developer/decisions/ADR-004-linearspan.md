# ADR-004 · LinearSpan as the linear algebra backend

Accepted and implemented on the development branch (targeting the next release;
supersedes the `faer` backend choice in
[ADR-001](ADR-001-first-principles-statistical-workspace.md), which remains the
published baseline for `0.4.0`–`0.6.0` on crates.io and PyPI).

## Context

Weighted regression needs rank diagnostics and reusable solves, while splines
need banded solves and effective degrees of freedom. Callers should be able to
borrow either matrix layout and receive a typed error on an invalid solve.
Keeping separate implementations of scaling, pivoting and sparse storage in
StatOxide and LinearSpan would require maintaining the same safeguards twice.
The `ArborSum` `0.2.1` tree and forest crates also build on `LinearSpan` `0.1.4`
for views and vector kernels, avoiding duplicate numerical dependencies in the
workspace lockfile.

## Decision

Use the published `LinearSpan 0.1.4` family through a single direct dependency
in `so-linalg` (`tools/policy.toml` isolates `linearspan*` to `so-linalg` and
forbids `faer`). Keep statistical validation, error mapping and shared solver
entry points there. Use the backend's matrix types, propagate fallible
operations through Rust callers and retain zero-copy input at the Python
boundary. Delegate CART decision trees, Breiman and Honest Random Forests,
Generalized Random Forests (GRF), and native `f64` Histogram GBDT in
`so-learners` to `arborsum-core`, `arborsum-forest`, and `arborsum-gbdt`
`0.2.1` (isolated exclusively to `so-learners` in `tools/policy.toml`).

## Alternatives considered and rejected

Leaving faer in the dense path would require two matrix vocabularies and
conversion work. A second implementation behind a feature would double the
backend test matrix. Neither removes caller-side copies or simplifies failure
handling.

## Consequences

Downstream Rust code must handle checked views and solver results. Continue
to import shared types and operations from `so-linalg` so implementation
changes inside its solvers stay local. A borrowed view costs constant space.
A tall dense QR still takes O(m n²) work and O(m n) factor storage. These
are complexity estimates. Compare release builds on identical data before
drawing timing conclusions.

The dependency boundary and the Rust type boundary differ. Re-exporting
`Mat`, `MatRef`, `Col` and `Par` preserves borrowed access without a second
matrix API. Code using methods on those types must change when their
signatures change. Prefer the checked products and solver entry points in
`so-linalg` for shared operations. Optimizers use `mat_vec_mul_into` for
caller-owned output. Generated Rust and model code share `mat_mul` and
`gram_xtx`.

Regression, panel, time-series, multivariate, survival and causal models
also have callers of the same five dense products. Local loops can silently
skip a non-finite column when a coefficient is zero, or truncate a short
vector. Route these products through the same checked kernel. Express
transposition with a borrowed view. Reuse output storage in repeated
solves when possible. Propagate failures through the existing statistical
result types, including callers that build covariance matrices.

This removes duplicate product loops and keeps backend-specific validation
in one place. The product still takes O(mkn) work for m × k and k × n
matrices and O(mn) result space. Check short, transposed and non-finite
inputs, compare fits against independent references and measure small
repeated products in release builds. Keep specialized statistical updates
with their models.

The optional Cholesky path for tall OLS designs may fail even when
the fit is representable. For example, a column of 16 alternating
values ±2^510 produces a Gram diagonal of 2^1024. On numerical failure
of a required normal-equation product, fall back to equilibrated QR.
Propagate invalid inputs and shape errors to the caller.

For ill-conditioned OLS designs, the QR fallback in coefficient inference
and reusable stages needs the residual itself. Subtracting a rounded
matrix product from the response can change clustered standard errors
under exact power-of-two rescaling. Evaluate each residual as one sum
of products, including the response, using LinearSpan's exact
`sum_triple_products` through `so-linalg`. The adapter maps errors to
`SoError`. This costs O(np) work with a larger constant and fixed stack
storage. Keep the usual matrix-vector call for well-conditioned fits.
Check the standard error at scales 2^330 and 2^-330, a surviving
subnormal after cancellation, and unrepresentable results.

For unweighted OLS with HC2, HC3 or HC4 covariance, construct the
leverage-adjusted score matrix directly. Compute each multiplier once
and preserve the order of the two products in each entry. This replaces
an intermediate $n \times p$ score matrix with $n$ multipliers.
Weighted and whitened scores use the same leverage adjustment. Check
all three estimators and invalid leverage inputs against those paths.

LinearSpan handles small products through the same checked GEMM entry
point as larger matrices ([LinearSpan #7](https://github.com/EthanNOV56/LinearSpan/issues/7)).
Batch the scaled Schoenfeld residuals into one matrix product. For a
single random effect, the profiled likelihood uses the scalar Cholesky
identity for each group. Check the profile and conditional modes against
the dense score path, including a zero random-effect variance.

In a time-invariant Kalman filter with complete observations, the
covariance recursion is deterministic and independent of the observed
values. If the next predicted covariance matches the current one bit
for bit, reuse the innovation factor, gains and covariance matrices.
Continue updating the state, innovation and likelihood every step.
A missing observation invalidates the cache. Compare against full
recomputation using identical time-varying inputs, including missing
observations after the fixed point.

A zero coefficient can mask an invalid
covariate in GEMV, so the adapter validates the matrix when a vector contains
zeros. LinearSpan handles the product range checks
([LinearSpan #3](https://github.com/EthanNOV56/LinearSpan/issues/3)).
For CR0 and Driscoll–Kraay reductions, one reusable `NeumaierSum` per group
tracks compensation, magnitude and term count. Allocate an exact replay map
only when `finish()` flags cancellation or overflow
([LinearSpan #4](https://github.com/EthanNOV56/LinearSpan/issues/4)).
This changes the Rust scratch element type and keeps O(groups) space.

For a small Schur pivot, delegate compensated band residuals and iterative
corrections to the same factor's `solve_refined_into` method
([LinearSpan #6](https://github.com/EthanNOV56/LinearSpan/issues/6)).
See the [measurements](../../verification/reproducibility-manifest.md)
for timings, including slower cases.

## Implementation and verification

Keep rank-deficient and extreme-scale cases, reconstruction invariants, invalid
shape and non-finite input tests in the Rust suite. Check least squares and
decompositions against the independent Python oracles. Exercise the learners
with deterministic seeds and validation data, including a zero-tree optimum.
Run `cargo test -p so-linalg -p so-learners`, `just test-rust`, `just test-py`
and `just oracle`. The dependency policy must reject direct LinearSpan use
outside the kernel and any return of faer.

## Consolidating the remaining kernels

VAR stability, MANOVA, CCA, covariance whitening and randomized PCA need
spectra, triangular solves and orthogonal bases. Maintaining separate QR
iterations and substitutions in each model duplicates shape, range and
convergence handling. Expose checked operations and reusable factors from
`so-linalg` backed by LinearSpan 0.1.4. Keep rank cutoffs, admissible jitter,
window membership, contrast signs and distribution-specific scaling with
the statistical caller. Separate rounding to the nearest normal power of
two from flooring to a power of two including subnormals.

Dense spectra cost O(n³) time and O(n²) storage, triangular solves cost
O(n²) per right hand side and band refinement uses O(n) extra scratch
(estimates). Preserve borrowed inputs and caller-owned scratch for repeated
solves. Validate a rotation with roots ±i, generalized diagonal eigenvalues,
a rank-deficient basis, mixed scales, extreme symmetric entries and invalid
inputs with `CARGO_BUILD_JOBS=4 cargo test -p so-linalg`. Compare PCA subspaces
and fitted values rather than arbitrary basis signs. The Rust boundary
returns StatOxide errors so subsequent backend changes stay inside the
kernel. Packed dual derivatives and re-anchored rolling summaries need
different storage and update contracts from ordinary dense factorizations.

Regression diagnostics, partial correlation and experiment adjustment reuse
the scaled design after QR. Share the maximum-based power-of-two scaling,
zero-column flags and rank tolerance in `so_linalg::factor_equilibrated_qr_mat`.
This retains one O(mn) design as before and avoids reconstructing it from
a factor in original units. Check zero and non-finite columns separately.
The OLS path that uses relative column norms keeps its distinct rank policy.

### Embedded products in models

LP and QP iterations reuse the weighted Gram output and LinearSpan workspace
across steps. This avoids rebuilding the output matrix on every call and
keeps the backend's packing storage local to one solve. DCC and sparse PCA
reuse Gram and matrix-vector operations. Matrix-normal and Wishart draws
use checked products of explicit lower factors. This costs extra work on
the zero triangles until triangular multiplication is available upstream.
Matrix-normal sampling now returns a result so product failures reach Rust
and Python callers. Matrix-normal draws accumulate directly into the mean
copy and Gaussian mixtures overwrite their existing means using GEMM with
a zero output coefficient. Test both cases with a nonzero initial output.
The compact L-BFGS-B update reuses one transposed product across the three
inner products at each breakpoint, using O(history length) extra storage.

VAR, Kalman and SEM updates share checked elementwise operations with O(mn)
work and one output. Optimizers and samplers use checked dot products.
HAC and bootstrap contrasts need compensation even on short inputs. Keep
their reduction separate from ordinary dot, using LinearSpan TwoSum and
testing cancellation, overflow, strided inputs and scratch reuse. No caller
depends on backend storage or a specific reduction implementation.

Synthetic control, SDID and augmented synthetic control share Gram construction
while retaining their own penalties, centering and simplex constraints. DML
keeps the cluster correction and sign of the influence function in the model.
Its two multi-treatment paths share compensated Jacobian construction.
Reuse score and group matrices for the sandwich and check the clustered
and unclustered cases against the existing estimator oracles.

SEM, GEE and systems regression use Frobenius products, including tr(AB)
via an explicit transpose. A full matrix product would compute unwanted
off-diagonal entries. Use LinearSpan's incremental compensated sum and
exact replay over strided operands in O(mn) time and constant storage.
Check rectangular views, cancellation, invalid shapes and overflowing terms.

Mardia skewness streams pairs of whitened observations as columns instead
of allocating a full n × n Gram matrix. ICA and GAM need selected row or
column products too. The kernel accepts transposed views and checks indices.
Use the contiguous dot path when possible and a strided Frobenius product
otherwise. No allocation is needed for each pair.

### Free variables and mixed effects

After the generalized Cauchy point, L-BFGS-B only needs the free rows
of its temporary W. Consume the factor, pack these rows in ascending index
order over the same allocation, then use borrowed GEMV and Gram operations.
This costs at most O(nk) moves for k history pairs and avoids a second
n × 2k allocation. Preserve the original indices for bound clipping.
Check an interleaved active set against a diagonal reduced Hessian.

For mixed models, retain the scaled random design by group once in place
of a second full design. Apply the same group solve to [X y]. Accumulate
the products of residual and penalty rows directly, preserving the
cancellation-resistant profile and the REML score. Batch the products
in bounded row panels so storage need not grow as n × p per evaluation.
A reusable product workspace serves both weighted Gram and general matrix
updates. Single-effect residuals are rank-one updates. For unit coefficients
use LinearSpan GER and AXPY on contiguous vectors, validating masked inputs
and results because these kernels check dimensions only. For other strides
and coefficients retain GEMM and GEMV. Expose in-place vector accumulation
to subtract fitted values directly from the residual buffer. Compare grouped
profiles with a direct small covariance solve,
including interleaved groups and both ML and REML. Check the existing
single-effect and high-ICC cases before accepting changes in reduction order.

The Kleibergen–Paap projection reuses the identity buffer for I − U Uᵀ.
Its eigenvector selection and rank policy stay unchanged.
Panel QR and IV use borrowed column norms before rounding scales to
powers of two. CUE divides those norms by the square root of the row
count. This avoids squaring extreme entries before equilibration. A zero
column keeps unit scale unless the projected design requires full rank. PCA and rotation
criteria use column views and Frobenius norms. The likelihood for LKJ
factors checks only each lower row prefix after checking the upper triangle.

### Completed upstream delegation &amp; permanent local boundaries (development branch)

With `LinearSpan 0.1.4` and `ArborSum 0.2.1` published and adopted across the workspace (reducing external Cargo dependencies from **137** to **52**), the domain-neutral primitives tracked during migration have landed upstream and are wired through `so-linalg` and `so-learners`:

**Adopted from `LinearSpan 0.1.4` (`so-linalg` boundary):**
- Ordered unpivoted QR ([LinearSpan #8](https://github.com/EthanNOV56/LinearSpan/issues/8)), Givens streaming QR updates/merges ([LinearSpan #9](https://github.com/EthanNOV56/LinearSpan/issues/9)), packed lower-triangular Cholesky and triangular solves ([LinearSpan #10](https://github.com/EthanNOV56/LinearSpan/issues/10)), non-materializing equilibrated triangular solves ([LinearSpan #11](https://github.com/EthanNOV56/LinearSpan/issues/11)), exact-replay compensated dot and Frobenius products ([LinearSpan #12](https://github.com/EthanNOV56/LinearSpan/issues/12)), triangular multiplication ([LinearSpan #13](https://github.com/EthanNOV56/LinearSpan/issues/13)), `SymEig::condition_number`, `LowRankPlusDiag`, and relative-floor PSD projection ([LinearSpan #14](https://github.com/EthanNOV56/LinearSpan/issues/14), [#18](https://github.com/EthanNOV56/LinearSpan/issues/18)), streaming norms and BLAS elementwise/rank-update/compensated-matvec kernels ([LinearSpan #19](https://github.com/EthanNOV56/LinearSpan/issues/19), [#20](https://github.com/EthanNOV56/LinearSpan/issues/20)), dense `Cholesky::solve_refined_into` / `EquilibratedCholesky::solve_refined_into` / blocked `row_quad_form_inv_into` ([LinearSpan #21](https://github.com/EthanNOV56/LinearSpan/issues/21)), symmetric Toeplitz / Levinson–Durbin ([LinearSpan #22](https://github.com/EthanNOV56/LinearSpan/issues/22)), and matrix-free SPD Conjugate Gradient ([LinearSpan #23](https://github.com/EthanNOV56/LinearSpan/issues/23)).

**Adopted from `ArborSum 0.2.1` (`so-learners` boundary):**
- Native `f64` targets and weights ([ArborSum #4](https://github.com/EthanNOV56/ArborSum/issues/4)), honest subsampling and sparse leaf membership ([ArborSum #6](https://github.com/EthanNOV56/ArborSum/issues/6)), exact numeric split search ([ArborSum #10](https://github.com/EthanNOV56/ArborSum/issues/10)), extensible custom split scoring for GRF ([ArborSum #11](https://github.com/EthanNOV56/ArborSum/issues/11)), `RowBlockView` leaf routing ([ArborSum #12](https://github.com/EthanNOV56/ArborSum/issues/12)), early-stopping `rtol` ([ArborSum #13](https://github.com/EthanNOV56/ArborSum/issues/13)), `GbdtModel::into_ensemble` ([ArborSum #14](https://github.com/EthanNOV56/ArborSum/issues/14)), pool-free sequential `RowBlockView`/`ColMajorView` prediction ([ArborSum #17](https://github.com/EthanNOV56/ArborSum/issues/17)), and forest API and edge-case parity ([ArborSum #18](https://github.com/EthanNOV56/ArborSum/issues/18)).

**Permanent StatOxide local boundaries (intentionally kept in StatOxide):**
- **`so-special`:** Retains private pure-Rust special-function and Hurwitz-zeta helpers under `zero_workspace_deps` (`tools/policy.toml`).
- **106-bit double-double (`Dd`) scalar arithmetic (`LinearSpan #15`, closed `wontfix`):** Error-bounded double-double contrast and influence arithmetic stays local in `so-infer` and `so-reg`, building on `LinearSpan`'s `two_prod`, `two_sum`, and `compensated_dot` primitives.
- **Observation-space refinement &amp; application-specific jitter/PSD shells (`LinearSpan #21`):** Estimator-specific diagonal-relative jitter cascades, PSD fallback policy combinators, and observation-space residual refinement remain local in `so-linalg` and statistical callers while delegating core factorizations and refinements to `LinearSpan`.
- **Weighted HDFE Conjugate Gradient (`so-linalg::hdfe`):** Stays local because multi-way fixed-effects projection requires $W$-weighted inner products, `max_group_mean_norm` statistical stopping, and symmetric-projection restarts rather than unweighted Euclidean SPD CG.
- **Exact combinatorial `PolicyTree` DP (`so-causal`):** Stays in `so-causal` as an exact depth-1/depth-2 causal welfare dynamic program distinct from greedy CART/forest splitting.
