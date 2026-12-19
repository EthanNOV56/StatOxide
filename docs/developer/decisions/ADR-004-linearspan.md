# ADR-004 · LinearSpan as the linear algebra backend

Accepted for the development tree. This supersedes the backend choice in
[ADR-001](ADR-001-first-principles-statistical-workspace.md). The published
0.6.0 API predates this change.

## Context

Weighted regression needs rank diagnostics and reusable solves, while splines
need banded solves and effective degrees of freedom. Callers should be able to
borrow either matrix layout and receive a typed error on an invalid solve.
Keeping separate implementations of scaling, pivoting and sparse storage in
StatOxide and LinearSpan would require maintaining the same safeguards twice.
ArborSum 0.1.2 already uses LinearSpan for views and vector kernels.

## Decision

Use the published LinearSpan 0.1.1 family through a single direct dependency
in `so-linalg`. Keep statistical validation, error mapping and shared solver
entry points there. Use the backend's matrix types, propagate fallible
operations through Rust callers and retain zero-copy input at the Python
boundary. Upgrade the histogram learner to ArborSum 0.1.2 and exercise the
fixed stopping and prediction paths through StatOxide.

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

For a 1 × 1 product, use LinearSpan's checked dot and allocate the
same one-element matrix. This avoids the fixed cost of GEMM dispatch
([LinearSpan #7](https://github.com/EthanNOV56/LinearSpan/issues/7)).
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
zeros. It also checks GEMM and tensor products for non-finite output
([LinearSpan #3](https://github.com/EthanNOV56/LinearSpan/issues/3)).
These checks need at most one extra scan and constant additional space.
Grouped statistics keep their own interleaved accumulation and replay
decision until a suitable streaming operation exists
([LinearSpan #4](https://github.com/EthanNOV56/LinearSpan/issues/4)).

The HP filter exposes errors in a small cycle after subtracting the trend.
For a small Schur pivot, compute a compensated band residual and solve
once more with the same LinearSpan factor. Keep the factorization upstream.
The small-system cost and a request for refinement are tracked in
[LinearSpan #6](https://github.com/EthanNOV56/LinearSpan/issues/6).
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
