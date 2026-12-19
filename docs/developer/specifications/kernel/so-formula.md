# Crate Specification: `so-formula`

**Tier:** `kernel` (Rank 0) &bull; **Wave:** Wave 1 &bull; **Status:** Shipped (`0.4.0`)

`so-formula` is StatOxide's pure-Rust model formula compiler, categorical contrast generator, regression spline basis engine, and stateful design matrix materializer. It translates compact Wilkinson–Rogers, econometric (`fixest` / `linearmodels`), and mixed-effects (`lme4`) formula strings into zero-leakage, column-aligned `so-linalg` design matrices over zero-copy `so-core::TableView` inputs.

---

## 1. Scope & Non-Goals

### In Scope

1. **Zero-Dependency Lexer, Recursive-Descent Parser & Algebraic Expander (`ast`, `parser`):**
   - Two-sided (`y ~ x1 + x2`, `log(y) ~ x1 + x2`) and one-sided (`~ x1 + x2`) Wilkinson–Rogers formulas.
   - Full Wilkinson–Rogers operator precedence and algebra: `+` (union), `-` (term removal / `- 1` intercept removal), `*` (crossing: `a + b + a:b`), `/` (nesting: `a + a:b`), `:` (idempotent, commutative interaction), `^` (crossing degree `(a + b + c)^2`), `0`/`1` (intercept control), `.` (table-time wildcard with exact post-substitution algebra such as `y ~ . - x1` and `y ~ .^2`), and backtick-quoted identifiers.
   - Protected inline arithmetic `I(expr)` supporting `+`, `-`, `*`, `/`, `^`, unary `-`, and `log`/`exp`/`sqrt`/`abs`, plus top-level transforms `log`, `exp`, `sqrt`, `abs`, `center`, `scale`, `poly(x, deg, [raw=false])`, `C(var, [Treatment|Sum|Helmert|Poly], [ref=...])`, `bs(x, df, [degree=3], [intercept=false])`, `ns(x, df, [intercept=false])`, `offset(expr)`, `L(x, k)` (lag), and `D(x, k)` (iterated difference).
   - Multi-part econometric extensions: high-dimensional fixed effects (`y ~ x1 + x2 | fe1 + fe2`), instrumental variables (`y ~ x_exog | (x_endog ~ z1 + z2)`), and three-part HDFE + IV (`y ~ x_exog | fe1 + fe2 | (x_endog ~ z1 + z2)`).
   - Mixed-effects `lme4` extensions: correlated blocks `(1 | g)`, `(1 + x | g)`, `(0 + x | g)`, nested grouping `(1 | g1/g2)` expanding to `(1 | g1) + (1 | g1:g2)`, and uncorrelated blocks `(1 + x || g)` splitting into `(1 | g) + (0 + x | g)`.
   - Column-indexed `SoError::FormulaError` diagnostics on syntax and semantic errors.
2. **Categorical Contrast Coding (`contrasts`):**
   - `ContrastKind::{Treatment { reference }, Sum, Helmert, Poly}` matching R `stats::contr.{treatment,sum,helmert,poly}`.
   - Full-rank $K \times K$ indicator matrices and Wilkinson–Rogers marginality-preserving $K \times (K - 1)$ contrast matrices.
3. **Stateful Regression Spline Bases (`splines`):**
   - `BSplineBasis`: Clamped Cox–de Boor B-splines with Type-7 quantile interior knots matching R `splines::bs`, exposing `fit`, `from_knots`, and out-of-sample `eval`.
   - `NaturalSplineBasis`: Natural cubic splines with exact analytic second-derivative-zero boundary constraints via Householder QR null-space projection and $C^2$-continuous linear extrapolation outside boundary knots matching R `splines::ns`, exposing `fit`, `from_knots`, `eval`, and `eval_second_deriv`.
4. **Design Matrix Materializer & Stateful `FormulaEncoding` (`matrix`):**
   - `Formula::materialize(&self, table: &TableView<'_>, missing: MissingPolicy) -> SoResult<DesignMatrix>` producing `y`, `x`, `col_names`, contiguous `0..G_k` `fe_groups` ready for `so_linalg::HdfeSpec`, optional `iv_endog` / `iv_instruments`, `random_effects`, `offset`, `kept_rows`, and a serializable `FormulaEncoding`.
   - `FormulaEncoding::{transform, transform_with_policy}` applying locked training state (dot variables, category levels, contrast codings, `center`/`scale` statistics, orthogonal `poly` recurrence parameters, and spline knots/projections) to new data with zero data leakage and optional missing response `y`.

### Explicit Non-Goals

- No parser-combinator dependencies (`nom`, `pest`, `lalrpop`) and no direct `linearspan` dependency (matrix types come strictly from `so-linalg`).
- No statistical model fitting, standard errors, or optimization (those live in `domain` crates `so-reg`, `so-panel`, `so-tsa`, `so-survival`, `so-causal`, `so-bayes`).
- No DataFrame manipulation engine (operates strictly on zero-copy `so_core::TableView`).
- No `unsafe` code (`#![forbid(unsafe_code)]`).

### Dependency Boundary

Enforced mechanically by [tools/policy.toml](../../../../tools/policy.toml):

- Allowed workspace dependencies: `so-core`, `so-linalg`.
- Allowed external dependencies: `serde`, `indexmap`.
- No `build.rs`, no `linearspan`, no `libm`, no `pyo3`.

---

## 2. Public Rust API Contract

### Crate-Root Re-Exports (`so_formula`)

- **AST & Formula (`ast`):** `Formula`, `Term`, `Factor`, `ArithExpr`, `ArithOp`, `UnaryArithOp`, `ContrastSpec`, `ContrastRef`, `FixedEffectTerm`, `IvSpec`, `RandomEffectTerm`.
- **Contrasts (`contrasts`):** `ContrastKind`, `contrast_matrix`, `contrast_column_names`.
- **Splines (`splines`):** `BSplineBasis`, `NaturalSplineBasis`.
- **Materialization (`matrix`):** `DesignMatrix`, `FormulaEncoding`, `RandomEffectSpec`, `PolyState`, `CategoricalState`, `FittedTransform`, `EncodedBlock`, `EncodedTerm`, `EncodedFactor`, `EncodedCategorical`, `EncodedFixedEffect`, `EncodedRandomEffect`.

### Core Entry Points

```rust
use so_core::{MissingPolicy, TableView};
use so_formula::{DesignMatrix, Formula};

let formula = Formula::parse("y ~ scale(x1) + poly(x2, 2) + C(region, Sum) + ns(age, 4)")?;
let train_dm: DesignMatrix = formula.materialize(&train_view, MissingPolicy::Omit)?;
let test_dm: DesignMatrix = train_dm.encoding.transform(&test_view)?;
```

### Error Taxonomy (`so_core::SoError`)

| Condition | Returned `SoError` Variant |
| :--- | :--- |
| Lexing error, missing `~`, unmatched parens, invalid operator placement, unknown function/argument, empty `.` expansion, unknown level name in `C(..., ref="...")` | `SoError::FormulaError` |
| Missing column, categorical column inside numeric expression, unseen category/FE/RE level during `transform`, out-of-bounds contrast reference, constant column in `scale`/`bs`/`ns`, `df` below minimum | `SoError::InvalidInput` |
| Empty input table, all rows dropped by `MissingPolicy::Omit`, too few observations for `scale` ($n < 2$) or `poly(..., d)` ($n \le d$) | `SoError::InsufficientObservations` |
| Non-finite numeric input (`NaN`/`Inf`) or negative categorical sentinel code under `MissingPolicy::Raise`, or non-finite input to `BSplineBasis::eval` / `NaturalSplineBasis::eval` / `PolyState::eval` | `SoError::NonFiniteInput` |
| Orthogonal `poly` degree exceeding distinct values in predictor, or linearly dependent natural spline boundary constraints | `SoError::SingularMatrix` |
| Degenerate polynomial contrast orthogonalization | `SoError::NumericalInstability` |

---

## 3. Mathematical & Numerical Invariants

1. **Wilkinson–Rogers Full-Rank Coding (Chambers–Hastie Marginality):**
   - Terms are canonically ordered by interaction order (main effects before two-way interactions, etc.) while preserving first-seen appearance order within each order.
   - Under `y ~ 0 + a + b`, the first categorical factor `a` receives full $K_a \times K_a$ indicator coding (which spans the constant vector $\mathbf{1}$), and the second categorical factor `b` receives reduced $K_b \times (K_b - 1)$ coding so the combined matrix has exact full rank $K_a + K_b - 1$.
   - Under nested `y ~ a / b` (`1 + a + a:b`), `a` uses reduced coding in the main effect and full coding inside `a:b`, while `b` uses reduced coding, yielding exact full rank $1 + (K_a - 1) + K_a(K_b - 1) = K_a K_b$.
   - Under `y ~ 1 + a:x` (no main effect `x`), `a` receives full $K_a$ slopes; under `y ~ 1 + x + a:x`, `a` receives $K_a - 1$ slope contrasts.
2. **HDFE Intercept Absorption:**
   - When `fe_terms` is non-empty (`y ~ x1 + x2 | fe1 + fe2`), the main fixed-effects matrix omits `(Intercept)` so `x` remains full-rank after demeaning with `so_linalg::HdfeSpec`. Fixed-effect group labels are mapped to contiguous `0..G_k` codes over `kept_rows`.
3. **Zero-Leakage Train/Test Parity:**
   - `FormulaEncoding` serializes cleanly via `serde` and freezes every training-derived parameter (`dot_vars`, `categorical_levels`, contrast schemes, `full_rank` flags, Welford `center`/`scale` moments, centered three-term `PolyState` norms/alphas, spline knots, QR null-space matrix $Q_2$, and linear boundary extrapolation slopes).
   - Categorical columns in `encoding.transform(test_table)` are mapped strictly by **level name** rather than raw test integer code, preventing silent misalignment when a test subset omits training levels and rejecting unseen levels explicitly.
4. **Spline & Polynomial Stability:**
   - `BSplineBasis` satisfies non-negativity ($B_j(x) \ge 0$) and partition of unity ($\sum_j B_j(x) = 1$) across $[b_0, b_1]$, including exact right-endpoint handling at $x = b_1$.
   - `NaturalSplineBasis` enforces $N_j''(b_0) = N_j''(b_1) = 0$ to machine precision ($\le 10^{-12}$) via two Householder reflections and extrapolates linearly with exact $C^2$ continuity at $[b_0, b_1]$.
   - `ContrastKind::Poly` uses an Arnoldi-style recurrence with twice-applied Modified Gram–Schmidt to avoid Vandermonde overflow; `PolyState` uses centered Welford + Lanczos three-term recurrence matching R `stats::poly`.
5. **Missing-Data Discipline:**
   - `L(x, k)` and `D(x, k)` mark their leading $k$ undefined entries as `NaN` so `MissingPolicy::Omit` excludes them cleanly prior to fitting `center`, `scale`, `poly`, `bs`, or `ns`, while `MissingPolicy::Raise` fails loudly and `MissingPolicy::Propagate` preserves all rows with `NaN` entries.
   - Detailed derivations live in [Formula Algebra, Contrasts & Regression Splines](../../algorithms/kernel/formula-and-splines.md).

---

## 4. Surface Exposure Contract

- **Rust Umbrella (`statoxide`):** Re-exported as `statoxide::formula` behind the `formula` Cargo feature (included in `kernel` and default `full`), with `Formula`, `DesignMatrix`, `FormulaEncoding`, `ContrastKind`, `BSplineBasis`, `NaturalSplineBasis`, and `PolyState` in `statoxide::prelude`.
- **Python Facade (`so-py`):** Shipped as `statoxide.formula` (`so.formula`), exposing `FormulaEncoding`, `BSplineBasis`, `NaturalSplineBasis`, `PolyState`, `materialize_formula`, `fit_formula`, `bspline_basis`, `natural_spline_basis`, `poly_basis`, and `contrast_matrix`, alongside zero-copy Arrow PyCapsule formula entry points across `so.reg`, `so.panel`, and `so.survival`.

---

## 5. Oracle Verification Plan

Tolerances follow [Verification & Oracles](../../architecture/verification-and-oracles.md):

| Component | Reference Oracle | Target Tolerance |
| :--- | :--- | :--- |
| Wilkinson–Rogers expansion (`*`, `/`, `:`, `^`, `-`, `.`, `0`/`1`) | R `stats::terms.formula` / `model.matrix` | Exact term & column-count match |
| Categorical contrasts (`Treatment`, `Sum`, `Helmert`, `Poly`) | R `stats::contr.{treatment,sum,helmert,poly}` | $\le 10^{-14}$ entrywise |
| Full-rank no-intercept & nested categorical designs | R `model.matrix(~ 0 + a + b)`, `model.matrix(~ a / b)`, `model.matrix(~ 1 + a:x)` | Exact column count & rank parity |
| Orthogonal polynomials `poly(x, deg)` & out-of-sample `predict` | R `stats::poly` & `stats::predict.poly` | $\le 10^{-13}$ entrywise & Gram orthogonality |
| B-splines `bs(x, df, degree, intercept)` | R `splines::bs` | $\le 10^{-13}$ (partition of unity & basis values) |
| Natural cubic splines `ns(x, df, intercept)` | R `splines::ns` (up to column-space orthogonal rotation) & exact $N''(b_0) = N''(b_1) = 0$ | Projection span parity $\le 10^{-12}$; boundary $f''$ $\le 10^{-12}$; linear extrapolation $\le 10^{-12}$ |
| Multi-part FE / IV & `lme4` mixed-effects parsing | R `fixest::feols`, `lme4::lmer` | Exact FE group counts, IV blocks, & RE block decomposition |

---

[Architecture Overview](../../architecture/overview.md) &bull; [ADR-001](../../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [Formula & Splines Algorithm Note](../../algorithms/kernel/formula-and-splines.md) &bull; [Crate Specifications](../README.md)
