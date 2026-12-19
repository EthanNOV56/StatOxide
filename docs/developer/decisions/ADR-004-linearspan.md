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
