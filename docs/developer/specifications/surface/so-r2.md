# Crate Specification: `so-r2` (Pure-Rust R-to-Rust Contributor Compiler)

> [!NOTE]
> **Implemented &amp; Verified (`0.4.0` baseline + Phase 5A `--infer-adapter` bridge):** `crates/so-r2` is implemented as StatOxide's `surface`-tier pure-Rust R-to-Rust compiler (`#![forbid(unsafe_code)]`, `no_build_rs`, zero C/C++ dependencies) and passes **26/26** tests, including a **10-estimator mature-R 3-way triangulation suite** against live R (`stats`, `MASS`, `survival`) and native StatOxide domain crates plus opt-in `so-infer` adapter generation (`--infer-adapter` / `--infer-obs-param`). The optional standalone proc-macro helper (`so-r2-macros` / `r_kernel!`) remains a planned future companion.

- **Tier:** `surface` (Rank 2, independent sibling of `statoxide` and `so-py`)
- **Status:** Implemented &amp; Verified (`0.4.0`, ready for crates.io)
- **Source Root:** `crates/so-r2/src/lib.rs` (library) &bull; `crates/so-r2/src/main.rs` (`so-r2` CLI binary)
- **Distribution:** `publish = true` on crates.io (`cargo install so-r2`), dual `MIT OR Apache-2.0`
- **Related Design:** [ADR-002](../../decisions/ADR-002-r-surface-and-so-r2-compiler.md) &bull; [ADR-001](../../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [Architecture Overview](../../architecture/overview.md) &bull; [Verification & Oracles](../../architecture/verification-and-oracles.md)

---

## 1. Scope, Governance & Non-Goals

`so-r2` is a 100% pure-Rust R-to-Rust contributor compiler and oracle verification suite inside the `StatOxide` workspace. It converts unmodified numerical/statistical R reference estimators (`estimator.R`) paired with a runnable usage script (`example.R`) into readable, idiomatic, panic-free StatOxide Rust modules (`SoResult<T>`, zero `unwrap()`) with automatic `so-autodiff` analytical gradients for `optim()` and auto-generated R-oracle parity tests—ready for human review and absorption into StatOxide's `domain` crates.

### In Scope
1. **Zero-Annotation Sandboxed Runtime Tracer (`so_r2::tracer`):** Invokes `Rscript --vanilla` in an isolated temporary directory to capture both runtime parameter/return type profiles (scalars, vectors, matrices, named `list(...)` structs, formulas, dimensions) and 17-digit golden R outputs in a single JSON `TraceArtifact`.
2. **Pure-Rust Span-Tracked R Lexer & Parser (`so_r2::parser`):** Hand-written lexer and Pratt/recursive-descent parser covering R's statistical/numerical subset with exact byte/line/column spans and doc-comment preservation.
3. **Hybrid Type Resolver & Typed Statistical IR (`so_r2::ir`):** Merges `TraceArtifact` profiles with static AST usage inference (disambiguating scalar vs. length-1 vector, synthesizing named return structs, accepting `--override name=type`), lowers R statistical primitives onto `so-linalg`/`so-special`/`so-dist`/`so-optim`, converts 1-based indexing to bounds-checked 0-based indexing, and emits span-located `SoR2Diagnostic` errors for unsupported dynamic R features.
4. **Automatic Differentiation Lowering Pass (`so_r2::autodiff_pass`):** Detects `optim(par, fn)` / `nlm()` / `nlminb()` calls lacking analytical gradients (`gr = NULL`), verifies objective purity, and lowers `fn` to forward-mode `so-autodiff::Dual` or static compiled reverse-mode `so-autodiff::GraphBuilder` exact gradients wired into `so-optim`.
5. **Idiomatic Rust & Golden Parity Test Codegen (`so_r2::codegen`):** Emits formatted, `#![forbid(unsafe_code)]`, clippy-clean `.rs` modules and companion R-oracle golden tests verifying numerical agreement against `TraceArtifact` and live `Rscript`.
6. **Library + `so-r2` CLI (`trace`, `translate`, `absorb`, `verify`):** Exposed both as a composable Rust crate and an installable CLI binary (`cargo install so-r2`).

### Explicit Non-Goals
- **Not a General-Purpose R Runtime or Interpreter:** Dynamic metaprogramming (`eval`, `parse`, `substitute`, `get`/`assign`, super-assignment `<<-`, S4/R6/RefClass dispatch, `rlang` NSE, arbitrary C/Fortran `.Call` internals in external CRAN packages) is rejected explicitly with structured diagnostics rather than silently miscompiled.
- **Zero Proc-Macro Pollution of `kernel` / `domain` Crates:** StatOxide's `kernel` and `domain` crates absorb human-reviewed `.rs` source files produced by `so-r2`; they never depend on `so-r2` or expand R code inside proc-macros.
- **Zero C/C++ Build Dependencies (`no_build_rs`, no `libR`):** `so-r2` never links against `libR` or invokes a C compiler. `Rscript` is an optional runtime subprocess used only by `so-r2 trace` and `so-r2 verify`, while `translate` operates completely offline from a saved `TraceArtifact`.

### Workspace Policy & Governance Boundary

`crates/so-r2` is registered in [tools/policy.toml](../../../../tools/policy.toml) under these strict invariants:

- **Tier:** `surface` (`so-r2 = "surface"`).
- **Independent Sibling:** `independent_siblings = ["statoxide", "so-py", "so-r2"]` — neither `statoxide` nor `so-py` may depend on `so-r2`, nor may `so-r2` depend on them.
- **Safety &amp; Build Rules:** `#![forbid(unsafe_code)]` enforced in `[unsafe_audit] forbid_crates`; `"so-r2"` enforced in `[architecture] no_build_rs`; `crates/so-r2/src/lib.rs` enforced in `[strict_lint_ratchet] crates` (with CLI stdout/stderr reporting isolated strictly to `src/main.rs`).
- **Lean Runtime Dependencies:** Production dependencies are strictly `so-core` plus pure-Rust permissive-license crates passing [deny.toml](../../../../deny.toml) (`indexmap`, `serde`, `serde_json`, `thiserror`) with a zero-dependency hand-parsed CLI in `src/main.rs` (no `linearspan`, `libm`, `pyo3`, `numpy`, or `libR`). Kernel and domain crates (`so-autodiff`, `so-dist`, `so-infer`, `so-linalg`, `so-optim`, `so-special`, `so-reg`, `so-survival`, `so-multivar`, `so-tsa`) appear strictly as `[dev-dependencies]` for compiling and triangulating generated Rust artifacts in integration tests.

---

## 2. Five-Stage Compiler Architecture

```mermaid
flowchart TD
    In1["estimator.R (unmodified R estimator)"]
    In2["example.R (runnable call example)"]

    S1["Stage 1: Sandboxed Runtime Tracer (so_r2::tracer)<br/>Rscript --vanilla wrapper -> JSON TraceArtifact"]
    S2["Stage 2: Pure-Rust R Lexer & Parser (so_r2::parser)<br/>Span-tracked R AST + doc comments"]
    S3["Stage 3: Type Resolver & Typed Statistical IR (so_r2::ir)<br/>Trace + Static Inference + Checked 1->0 Indexing + Primitives"]
    S4["Stage 4: Autodiff Lowering Pass (so_r2::autodiff_pass)<br/>optim(gr = NULL) -> so-autodiff Dual / GraphBuilder"]
    S5["Stage 5: Idiomatic Rust & Oracle Codegen (so_r2::codegen)<br/>Zero-unwrap SoResult .rs + Golden Parity Test"]

    Out1["<estimator>.rs (clippy -D warnings clean)"]
    Out2["<estimator>_oracle_test.rs (TraceArtifact + Live R parity)"]

    In1 --> S1
    In2 --> S1
    In1 --> S2
    S1 -- "TraceArtifact (types, shapes, 17-digit golden outputs)" --> S3
    S2 -- "Span AST" --> S3
    S3 -- "Typed Statistical IR" --> S4
    S4 -- "AD-Enriched Statistical IR" --> S5
    S5 --> Out1
    S5 --> Out2
    S1 -- "Golden Inputs & Outputs" --> S5
```

### Stage 1 — Sandboxed Runtime Tracer (`so_r2::tracer`)

- **Isolated Subprocess Execution:** Spawns `Rscript --vanilla --no-restore --no-save` inside a freshly created temporary working directory with a strict configurable wall-clock timeout (default `30s`) and sanitized environment (preventing `.Rprofile` side effects).
- **Zero-Dependency Base-R Instrumentation Harness:** Injects a self-contained base-R wrapper script (requiring **zero** installed CRAN packages—not even `jsonlite`) that:
  1. Sources `estimator.R` into a dedicated clean environment `.__so_r2_env__`.
  2. Wraps every top-level function (or `--fn <name>` subset) with a lightweight entry/exit tracer.
  3. Sources `example.R` inside that environment.
  4. Serializes every observed invocation into a versioned JSON `TraceArtifact` (`schema_version = 1`):
     - **Observed Value & Type Profiles:** `scalar_f64`, `scalar_i64`, `scalar_bool`, `scalar_str`, `vec_f64 { len }`, `vec_i64 { len }`, `vec_bool { len }`, `mat_f64 { nrow, ncol }`, `list_struct { fields: IndexMap<String, TracedValue> }`, `formula { text }`, `null`.
     - **Bit-Exact Golden Inputs & Outputs:** Floats emitted with full IEEE-754 round-trip precision (`sprintf("%.17g", x)`), explicit `"NaN"` / `"Inf"` / `"-Inf"` / `"NA_real_"` / `"NA_integer_"` tags, column-major matrix storage matching R, and named `list(...)` field preservation.
     - **Provenance Metadata:** R version string, platform triple, RNG kind, and elapsed R execution time (baseline for speedup verification).
- **Offline Replayability:** Once generated, `trace.json` is plain UTF-8 JSON; Stages 2–5 and offline Rust parity tests run with **zero** R installation required.

### Stage 2 — Pure-Rust R Lexer & Parser (`so_r2::parser`)

- **Lexer:** Produces span-tracked tokens (`Span { start, end, line, col }`) preserving leading `#'` / `#` comments, raw/double/single-quoted strings, integer literals (`1L`), numeric/scientific literals, booleans (`TRUE`/`FALSE`), `NULL`, `NA`/`NA_real_`/`NA_integer_`, `Inf`, `NaN`, and custom infix operators (`%*%`, `%%`, `%/%`, `%in%`).
- **Parser (Exact R Precedence Table):**
  - Supports `<-`, `=`, `->`, `::`, `$`, `[[...]]`, `[...]`, right-associative `^` (and `**`), unary `+/-`, `:`, `%*%`/`%%`/`%/%`, `*`/`/`, `+`/`-`, relational `< <= > >= == !=`, `!`, `&`/`&&`, `|`/`||`, formula `~`.
  - Supports `function(a, b = default) { ... }`, named arguments, `if`/`else`, `for (i in expr)`, `while (cond)`, `break`, `next`, `return(expr)`, `c(...)`, `list(...)`, `matrix(...)`, and R's implicit last-expression return semantics.
  - Emits explicit `SoR2Diagnostic` errors on super-assignment (`<<-`) or malformed syntax with source line context and caret underlines.

### Stage 3 — Type Resolver & Typed Statistical IR (`so_r2::ir`)

#### Hybrid Type Resolution (Runtime Trace + Static Inference + Overrides)
1. **Trace Unification:** Aggregates all observed calls in `TraceArtifact` per function. Mixed `i64`/`f64` numeric observations widen deterministically to `f64`; `null` + `T` widens to `Option<T>`; multi-call `list(...)` returns unify field types into a deterministic struct schema.
2. **Scalar vs. Length-1 Vector Disambiguation:** In R, scalars are length-1 vectors (`length(x) == 1`). Static AST dataflow checks whether a length-1 traced variable is ever indexed (`x[i]`), passed to a vector operation (`sum`, `mean`, `length`, `crossprod`), or concatenated into a matrix; if used solely as a scalar, it resolves cleanly to `ScalarF64` / `ScalarI64` / `ScalarBool` instead of `VecF64`.
3. **Struct Synthesis for Named `list(...)` Returns:** Named list literals returned from top-level estimators automatically synthesize public Rust structs deriving `Debug, Clone, PartialEq, Serialize, Deserialize` (e.g., `pub struct EstimatorResult { pub beta: Vec<f64>, pub vcov: Mat<f64>, pub log_likelihood: f64, pub converged: bool }`).
4. **Explicit Overrides:** Callers may pass `--override param=vec_f64` or `--override ret=CustomResult` to widen a single-call trace (e.g., forcing a length-1 vector observed in a toy example to remain `&[f64]`).

#### Typed Statistical IR Nodes
- **`IrType`:** `ScalarF64`, `ScalarI64`, `ScalarBool`, `ScalarStr`, `VecF64`, `VecI64`, `VecBool`, `MatF64`, `Struct(StructId)`, `Formula`, `Option(Box<IrType>)`, `Unit`.
- **Canonical IR Operations:**
  - `LinAlgOp`: `MatMul`, `MatVecMul`, `Crossprod`, `Tcrossprod`, `Transpose`, `Solve`, `Inverse`, `Cholesky`, `QrSolve`, `Svd`, `SymEig`, `DiagVecToMat`, `DiagMatToVec`, `Outer`, `Det`, `LogAbsDet`, `Trace`, `Dot`, `L2Norm`.
  - `SpecialOp`: `Lgamma`, `Tgamma`, `Digamma`, `Trigamma`, `Polygamma`, `Beta`, `Lbeta`, `LnFactorial`, `LnBinomial`, `Erf`, `Erfc`, `Bessel`, `Expit`, `Logit`, `Softplus`, `LogSumExp`, `QuadAdaptive`.
  - `DistOp`: Normalized `(DistFamily, EvalKind::{Pdf, LogPdf, Cdf, Sf, LogCdf, LogSf, Ppf, Isf, Sample}, params)` handling R's `log = TRUE`, `lower.tail = FALSE`, `log.p = TRUE`, and named parameterizations (`rate` vs. `scale`, `prob` vs. `mu`).
  - `OptimOp`: `{ method, par_init, lower, upper, maximize, objective_fn, grad_mode }` where `control = list(fnscale = -1)` sets `maximize = true` and flips objective/gradient signs cleanly.
  - `CheckedIndex1To0`: Every R index expression `x[i]` or `X[i, j]` lowers to an explicit checked conversion (`i >= 1` and `(i - 1) < len`), returning `SoError::InvalidInput` / `SoError::DimensionMismatch` on out-of-bounds access rather than panicking.
  - `ControlFlow`: `If`, `ForRange`, `While`, `Break`, `Continue`, `Return`.

#### Structured Unsupported-Construct Diagnostics (`SoR2Diagnostic`)

| Code | Trigger | Diagnostic Behavior |
| :--- | :--- | :--- |
| `E001` | Dynamic code execution (`eval`, `parse`, `source` inside function, `get`, `assign`) | Hard error with exact `Span` and explanation |
| `E002` | Non-standard evaluation (`substitute`, `deparse(substitute(...))`, `rlang::enquo`) | Hard error suggesting explicit column-name or `so-formula` argument |
| `E003` | Mutable lexical escape (`<<-`, environment mutation) | Hard error requiring explicit return state |
| `E004` | Unmapped external CRAN package call (`pkg::fn`) or `.Call`/`.C`/`.Fortran` | Hard error listing supported `so-*` equivalents |
| `E005` | Ambiguous vector recycling (binary op on two vectors of unequal non-unit length) | Hard error enforcing explicit dimension alignment |
| `E006` | Untyped or un-traced parameter with insufficient static constraints | Hard error advising `so-r2 trace` or `--override name=type` |
| `W001` | Non-differentiable branch inside `optim()` objective when `gr = NULL` | Warning falling back to `so_optim::FiniteDiffObjective` (upgraded to `E007` under `--require-ad`) |
| `W002` | Reverse-range `1:n` loop where `n == 0` in R iterates `c(1, 0)` | Warning suggesting `seq_len(n)` and emitting explicit empty-guard comment |

### Stage 4 — Automatic Differentiation Lowering Pass (`so_r2::autodiff_pass`)

When `OptimOp` has `gr = NULL` (the standard R pattern `optim(par, nll, method = "BFGS")`):

1. **Objective Purity & Differentiability Audit:** Walks the IR body of `fn(par, ...)` (and any static helper functions called by `fn`), verifying that all operations depending on `par` have exact derivatives in [so-autodiff](../kernel/so-autodiff.md) (`+`, `-`, `*`, `/`, unary `-`, `square`, `sqrt`, `pow`, `exp`, `ln`, `ln_1p`, `sin`/`cos`/`tanh`, `abs`, `softplus`, `expit`, `logit`, `lgamma`, `digamma`, `norm_cdf`, `log_ndtr`, `log_norm_sf`, `sum`, `logsumexp`, `dot`, linear combinations, and SPD Cholesky `sym_cholesky_logdet` / `cholesky_logdet_and_quad`).
2. **Automatic Mode Selection (`--ad-mode=auto`):**
   - **Compiled Static Reverse-Mode Graph (`ReverseGraph`, `--ad-mode=reverse`):** Synthesizes a graph builder lowering the objective into `so_autodiff::GraphBuilder`, including **recurrent scalar/vector state loops** (such as GARCH(1,1) conditional variance recursion $\sigma_t^2 = \omega + \alpha r_{t-1}^2 + \beta \sigma_{t-1}^2$ and AR(1) innovations), calls `compile()` once before optimization, allocates a single `EvalWorkspace`, and evaluates zero-allocation `eval_value_and_grad` inside `so_optim::minimize_lbfgs_b` / `minimize_lbfgs` / `minimize_bfgs`.
   - **Forward-Mode `Dual` (`ForwardDual`, `--ad-mode=forward`):** Automatically selected for piecewise-smooth objectives containing parameter-dependent `if`/`else` branches (such as Huber M-estimation), synthesizing `so_autodiff::Dual` (`forward_grad`) exact to machine precision ($\approx 10^{-15}$) inside `so_optim::DiffObjective`.
   - **Graceful Fallback (`--ad-mode=fd` or non-differentiable objective):** Wraps `so_optim::ScalarObjective` with `so_optim::FiniteDiffObjective` and emits `W001` unless `--require-ad` is active.
3. **Maximization & Bounds Normalization:** Handles R's `control = list(fnscale = -1)` by negating both value and analytical gradient cleanly, and translates `lower`/`upper` (including `-Inf`/`Inf`) directly into `so_optim::Bounds`.

### Stage 5 — Idiomatic Rust & R-Oracle Parity Codegen (`so_r2::codegen`)

- **Generated Production Module (`<estimator>.rs`):**
  - Clean module docstring documenting source R filename, traced R version, and generated AD mode.
  - Strictly satisfies StatOxide's workspace lint ratchet: zero `unsafe`, zero `.unwrap()`, zero `.expect()`, zero `panic!`, zero `println!`, zero dead code.
  - Emits up-front `so_core::validate_finite_slice` / `so_linalg::validate_finite_mat` and dimension checks returning typed `SoError` variants.
  - Uses explicit `&mut SoRng` parameters whenever the R script invokes stochastic draws (`rnorm`, `runif`, `sample`)—never hidden global RNG state.
  - Formats cleanly via deterministic pretty-printer (plus optional `rustfmt` invocation if on `PATH`).
- **Generated Golden Oracle Test (`<estimator>_oracle_test.rs`):**
  - Embeds the exact traced inputs and 17-digit golden R outputs from `TraceArtifact`.
  - Generates deterministic assertions per output field (scalars, vectors, matrices, struct fields) using relative/absolute tolerance budgets aligned with [Verification & Oracles](../../architecture/verification-and-oracles.md): default `rtol = 1e-10` for analytic/linear-algebra estimators, `rtol = 1e-7` for iterative MLE/`optim()` estimators (configurable via `--rtol` / `--atol`).
  - Runs 100% offline under `cargo test` once absorbed into the target crate!

---

## 3. Complete R → StatOxide Primitive Lowering Table

### 3.1 Linear Algebra (`so-linalg`)

| R Expression | Lowered StatOxide API | Notes |
| :--- | :--- | :--- |
| `A %*% B` / `A %*% x` | `so_linalg::mat_mul(a, b)?` / `so_linalg::mat_vec_mul(a, x)?` | Dimension check `a.ncols() == b.nrows()` up front |
| `crossprod(X)` | `so_linalg::gram_xtx(x)?` | Exact bitwise symmetric $X^\top X$ |
| `crossprod(X, Y)` | `so_linalg::mat_mul(x.transpose(), y)?` | Zero-copy transpose view |
| `tcrossprod(X, Y)` | `so_linalg::mat_mul_t(x, y)?` | Zero-copy transpose view |
| `t(X)` | `x.transpose()` | Borrowed view when non-escaping |
| `solve(A, b)` / `solve(A)` | `LuSolver::factor(a)?.solve(b)?` / `.inverse()?` | Rejects singular matrices with `SoError::SingularMatrix` |
| `chol(A)` | `CholeskySolver::factor(a)?` | Note R `chol()` returns upper $U$ ($U^\top U = A$); lowered to $L^\top$ consistently |
| `qr.solve(X, y)` | `ColPivQrSolver::factor(x, None)?.solve_ls(y)?` | Matches R LINPACK `dqrdc2` pivoted rank-deficient LS |
| `svd(X)` | `SvdSolver::factor_thin(x)?` | Exposes `u`, `s`, `vt` |
| `eigen(A, symmetric = TRUE)` | `SymEigSolver::factor(a)?` | Note R returns descending eigenvalues; lowered with explicit reversal when indexed |
| `diag(v)` / `diag(A)` | Diagonal `Mat` constructor / diagonal slice extraction | Disambiguated statically by argument `IrType` |
| `outer(x, y)` | `so_linalg::outer_product(x, y)?` | Exact $x y^\top$ |
| `det(A)` / `determinant(A, logarithm = TRUE)` | `LuSolver::factor(a)?.det()` / `.log_abs_det()` | Overflow-safe `(sign, modulus)` |
| `sum(diag(A))` | `so_linalg::trace(a)` | Direct $O(n)$ reduction |
| `sum(x * y)` / `sqrt(sum(x^2))` | `so_linalg::dot(x, y)` / `so_linalg::l2_norm(x)` | Scaled SIMD reduction |

### 3.2 Special Functions & Stable Numerics (`so-special`)

| R Expression | Lowered StatOxide API | Notes |
| :--- | :--- | :--- |
| `lgamma(x)`, `gamma(x)` | `so_special::lgamma(x)`, `so_special::tgamma(x)` | Pure-Rust `libm`-backed |
| `digamma(x)`, `trigamma(x)`, `psigamma(x, n)` | `so_special::digamma`, `trigamma`, `polygamma(n, x)` | Exact polygamma derivatives |
| `beta(a, b)`, `lbeta(a, b)` | `so_special::beta(a, b)`, `so_special::lbeta(a, b)` | Log-space prefactor |
| `lfactorial(n)`, `lchoose(n, k)` | `so_special::ln_factorial`, `so_special::ln_binomial` | Overflow-safe |
| `besselJ`/`Y`/`I`/`K(x, nu, expon.scaled = ...)` | `so_special::bessel_{jn,yn,iv,ive,kv,kve}` | Maps `expon.scaled = TRUE` to `*_e` variants |
| `plogis(x)` / `qlogis(p)` | `so_special::expit(x)` / `so_special::logit(p)` | Tail-accurate |
| `log1p(x)`, `expm1(x)` | `f64::ln_1p`, `f64::exp_m1` | Cancellation-free |
| `log(1 + exp(x))` / `log(sum(exp(x)))` | `so_special::softplus(x)` / `so_special::logsumexp(x)` | Pattern-matched overflow-safe fusion |
| `integrate(f, a, b)` | `so_special::quad_adaptive(f, a, b, ...)` | Gauss–Kronrod G7-K15 adaptive quadrature |

### 3.3 Probability Distributions (`so-dist`)

| R Family (`d`/`p`/`q`/`r`) | Lowered StatOxide Distribution | Key Argument Normalization |
| :--- | :--- | :--- |
| `norm(mean, sd)` | `so_dist::Normal::new(mean, sd)?` | `log = TRUE` → `log_pdf`; `lower.tail = FALSE` → `sf`/`isf`; `log.p = TRUE` → `log_cdf`/`log_sf` |
| `t(df, ncp)` | `StudentT` / `NoncentralT` | Selects central vs. noncentral cleanly |
| `chisq(df, ncp)` | `ChiSquared` / `NoncentralChiSquared` | Direct tail-preserving `sf` |
| `f(df1, df2, ncp)` | `FisherF` / `NoncentralF` | Direct tail-preserving `sf` |
| `gamma(shape, rate, scale)` | `Gamma::new(shape, rate)?` / `Gamma::from_shape_scale(shape, scale)?` | Preserves R's exact `rate` vs. `scale` semantics |
| `beta(shape1, shape2)` | `Beta::new(a, b)?` | Regularized incomplete beta tails |
| `exp(rate)` | `Exponential::new(rate)?` | Rate parameterization matches R |
| `lnorm(meanlog, sdlog)` | `LogNormal::new(meanlog, sdlog)?` | Direct match |
| `weibull(shape, scale)` | `Weibull::new(shape, scale)?` | Direct match |
| `unif(min, max)` | `Uniform::new(min, max)?` | Direct match |
| `cauchy(location, scale)` | `Cauchy::new(loc, scale)?` | Direct match |
| `pois(lambda)` | `Poisson::new(lambda)?` | `log = TRUE` → `log_pmf` |
| `binom(size, prob)` | `Binomial::new(size, prob)?` | Exact `u64` trial validation |
| `nbinom(size, prob, mu)` | `NegativeBinomial::new(size, prob)?` / `from_mean_dispersion(mu, 1.0 / size)?` | Explicit `mu` vs. `prob` dispatch |
| `geom(prob)` | `NegativeBinomial::new(1.0, prob)?` | Note R `dgeom` is 0-based failures (`k >= 0`), whereas `so_dist::Geometric` is 1-based trials (`k >= 1`)! |

### 3.4 Optimization & Autodiff (`so-optim` + `so-autodiff`)

| R Call | Lowered StatOxide API | Autodiff / Handling |
| :--- | :--- | :--- |
| `optim(par, fn, gr = NULL, method = "BFGS")` | `so_optim::minimize_bfgs` | Stage 4 synthesizes exact `Dual` or `CompiledGraph` gradient |
| `optim(par, fn, gr = NULL, method = "L-BFGS-B", lower, upper)` | `so_optim::minimize_lbfgs_b` + `Bounds` | Stage 4 synthesizes exact gradient + box bounds |
| `optim(par, fn, gr = my_gr, ...)` | `so_optim::minimize_bfgs` / `minimize_lbfgs_b` | Uses translated user analytical `gr` directly |
| `optim(par, fn, method = "Nelder-Mead")` | `so_optim::nelder_mead` | Derivative-free Gao–Han simplex |
| `optimize(f, interval)` / `optim(..., method = "Brent")` | `so_optim::brent_min` | Exact bracketed 1D minimization |
| `uniroot(f, interval)` | `so_optim::brent_root` | Exact Brent–Dekker bracketed root finding |
| `control = list(fnscale = -1)` | Objective & gradient sign flip inside wrapper | Preserves maximization return sign in result |

### 3.5 Control Flow, Indexing, Vectorization & RNG

| R Construct | Lowered Rust Construct | Safety Invariant |
| :--- | :--- | :--- |
| `x[i]` (1-based) | Checked `i >= 1`, `x.get(idx).ok_or_else(...)` | Zero out-of-bounds panics |
| `X[i, j]`, `X[, j]`, `X[i, ]` | Checked 0-based `MatRef` element / column / row view | Explicit `DimensionMismatch` / `InvalidInput` on invalid index |
| `for (i in seq_len(n))` / `seq_along(x)` | `for i in 0..n` (adjusting body indexing cleanly) | Exact zero-iteration behavior when `n == 0` |
| `for (i in a:b)` | Forward or reverse range with explicit `W002` check when `a == 1 && b == 0` | Never silently reverses loop direction on empty input |
| `ifelse(cond, a, b)` | Pre-allocated loop validating equal lengths (or scalar broadcast) | Rejects ragged recycling with `E005` |
| `sum(x)` / `mean(x)` / `var(x)` / `sd(x)` | `NeumaierSum` / Welford single-pass moments | Avoids catastrophic cancellation on shifted inputs |
| `set.seed(s)` + `rnorm`/`runif`/`sample` | Injects `rng: &mut SoRng` parameter (or `SoRng::seed(seed)`) | Deterministic, thread-safe, zero global RNG state |
| `is.na(x)` / `is.finite(x)` | `x.is_nan()` / `x.is_finite()` + explicit `MissingPolicy` | Explicit missingness handling |

---

## 4. Public Rust Library API, CLI & Optional Proc-Macro Helper

### 4.1 Library API (`so_r2`)

```rust
pub struct TracerConfig {
    pub rscript_bin: PathBuf,
    pub timeout_secs: u64,
    pub target_functions: Vec<String>,
}

pub enum AutodiffMode {
    Auto,
    ForwardDual,
    ReverseGraph,
    FiniteDiff,
}

pub struct CodegenConfig {
    pub module_name: String,
    pub ad_mode: AutodiffMode,
    pub require_ad: bool,
    pub overrides: TypeOverrides,
    pub rtol: f64,
    pub atol: f64,
    pub run_rustfmt: bool,
    pub emit_infer_adapter: bool,
    pub infer_obs_params: Option<Vec<String>>,
}

pub struct GeneratedArtifact {
    pub rust_source: String,
    pub oracle_test_source: String,
    pub diagnostics: Vec<SoR2Diagnostic>,
    pub ad_strategy_used: Option<AutodiffMode>,
}

pub fn trace_r_script(
    estimator_path: &Path,
    example_path: &Path,
    cfg: &TracerConfig,
) -> Result<TraceArtifact, SoR2Error>;

pub fn parse_r_source(source: &str, filename: &str) -> Result<RModule, Vec<SoR2Diagnostic>>;

pub fn compile_r_to_rust(
    source: &str,
    filename: &str,
    trace: &TraceArtifact,
    cfg: &CodegenConfig,
) -> Result<GeneratedArtifact, Vec<SoR2Diagnostic>>;
```

### 4.2 CLI Contract (`so-r2` Binary)

| Subcommand | Arguments | Behavior |
| :--- | :--- | :--- |
| `so-r2 trace` | `<estimator.R> --example <example.R> [-o\|--out <trace.json>] [--fn <name>] [--timeout-secs <n>] [--rscript <path>]` | Runs sandboxed `Rscript --vanilla` tracer; writes versioned JSON `TraceArtifact` (or prints JSON to stdout). |
| `so-r2 translate` | `<estimator.R> [--trace <trace.json> \| --example <example.R>] [-o\|--out <out.rs>] [--test-out <test.rs>] [--module-name <name>] [--override <name=type>]... [--ad-mode auto\|forward\|reverse\|fd] [--require-ad] [--rustfmt] [--rtol <f64>] [--atol <f64>] [--infer-adapter] [--infer-obs-param <name>]...` | Runs Stages 2–5 offline from `trace.json` (or inline via `--example`); emits formatted Rust module (plus optional `so-infer` adapters when `--infer-adapter` is set), optional golden parity test, and diagnostics summary. |
| `so-r2 absorb` | `<estimator.R> --example <example.R> (--into <target.rs> \| --target-crate <crate> --module <name>) [--test-into <test.rs>] [--override <name=type>]... [--ad-mode auto\|forward\|reverse\|fd] [--require-ad] [--dry-run] [--infer-adapter] [--infer-obs-param <name>]...` | End-to-end contributor workflow: traces, translates, formats with `rustfmt`, writes module and parity test for human review, and prints exact `cargo test -p <crate>` &amp; `just check` steps. Never auto-commits. |
| `so-r2 verify` | `<estimator.R> [--example <example.R> \| --trace <trace.json>] [--override <name=type>]... [--ad-mode auto\|forward\|reverse\|fd] [--require-ad] [--rtol <f64>] [--atol <f64>] [--infer-adapter] [--infer-obs-param <name>]...` | Traces or loads `TraceArtifact`, runs Stages 2–5, audits generated code for `#![forbid(unsafe_code)]` and zero `unwrap()`/`expect()`/`panic!`, and prints the verification summary. |

### 4.2.1 Opt-In `so-infer` Adapter Bridge (`--infer-adapter`)

When `CodegenConfig::emit_infer_adapter == true` (default `false`, preserving existing generated output byte-for-byte), `so-r2` emits composable [so-infer](../kernel/so-infer.md) wrappers with zero new production dependencies and zero guessed influence functions:

- **Observation-parameter resolution:** When `--infer-obs-param <name>` is specified, every named parameter must exist on the traced function, have type `MatF64`/`VecF64`/`VecI64`/`VecBool`, and share a common traced observation count $m \ge 2$ (disambiguating square $m == p$ traces). Otherwise `so-r2` infers $m \ge 2$ deterministically from the first traced `MatF64` (or `Vec*`) argument and marks all matching-length observation arguments.
- **Path A — First-Order `so_infer::Estimate` Wrapper:** Emitted strictly when the returned `list(...)` struct contains an explicit `contributions` field (`estimate: f64` + `contributions: Vec<f64>` -> `<fn>_estimate`; `coef: Vec<f64>` + `contributions: Mat<f64>` -> `<fn>_estimate_coef`), validating observation lengths and matrix dimensions before calling `so_infer::Estimate::from_contributions`. Never fabricates influence functions when `contributions` is absent.
- **Path B — Paired `so_infer::ResamplingPlan` Bootstrap Wrapper:** Emitted as `<fn>_bootstrap_with_plan` for row-indexable estimators returning `f64`, `list(estimate = ...)`, or `list(coef = ...)`, replaying `plan.draw_replicate_indices` (supporting `IidUnits`, variable-$M^{*(b)}$ `OneWayCluster`, and `TimeBlock`) with deterministic smallest-index failure propagation and centered LOO/LOCO `jackknife_deltas`.
- **Loud Diagnostic Rejection &amp; Smoke Tests:** Fails compilation with a hard `E004` `SoR2Diagnostic` when `--infer-adapter` finds zero qualifying functions or invalid `--infer-obs-param` specifications, and appends an offline `oracle_so_infer_adapter_smoke()` test to `oracle_parity_tests`.

### 4.3 Optional Prototype Proc-Macro Helper (`so-r2-macros` / `r_kernel!` — Planned)

- **Purpose:** For standalone user experiments or rapid prototyping outside the `StatOxide` core crates, an optional future companion proc-macro helper (`r_kernel!(file = "estimator.R", trace = "estimator.trace.json")`) may invoke the exact same pure-Rust Stage 2–5 `so_r2` compiler core at macro-expansion time (completely offline, zero `Rscript` invocation during `cargo build`).
- **Strict Boundary:** `r_kernel!` is strictly forbidden inside StatOxide's `kernel`, `domain`, `statoxide`, and `so-py` crates. Production estimators in StatOxide always absorb plain, human-reviewed `.rs` source files via `so-r2 absorb`.

---

## 5. Verified Test & 10-Estimator Mature-R 3-Way Triangulation Suite (`26/26`)

`crates/so-r2` passes **26/26** Rust tests across four test suites (`3` lib unit tests + `6` compiler unit tests + `6` live-R dogfood E2E tests + `11` mature-R 3-way triangulations):

### 5.1 Compiler Unit, Diagnostic &amp; Hardening Suite (`src/codegen.rs` + `crates/so-r2/tests/compiler_units.rs` — 9 Tests)
- **Lexer/Parser:** Exact R operator precedence (right-associative `^`, `%*%`, `~`, `$`, nested brackets/slicing), comment preservation, and span-accurate diagnostics.
- **Type Resolver &amp; IR:** Scalar vs. length-1 vector disambiguation, `--override` precedence, pattern-matched `softplus`/`logsumexp`/`crossprod`/`trace` fusion, loop scoping, SVD/`outer`/MAD scaling, recurrent-loop AD detection, and `W002` reverse-range warnings.
- **Diagnostics, `--infer-adapter` &amp; Hygiene:** Exhaustive rejection of dynamic R (`eval`, `parse`, NSE, `<<-`), external CRAN calls, untraced parameters, non-differentiable objectives under `--require-ad`, nullable `Option<_>` parameters under `--infer-adapter`, and invalid/unqualified `--infer-adapter` / `--infer-obs-param` targets (`E004`); explicit and multi-call $m == p$ disambiguation; `--override vec_i64` / `Formula` test binding parity; strict hygiene audit verifying `#![forbid(unsafe_code)]` and zero `unwrap()`/`expect()`/`panic!`.

### 5.2 Live-R Dogfood End-to-End Suite (`crates/so-r2/tests/dogfood_e2e.rs` — 6 Tests)
- Live `Rscript --vanilla` tracing, Stages 2–5 compilation, `rustc --edition 2024 --test -D warnings` compilation against workspace kernel rlibs, and execution across:
  1. Ridge regression (`< 1e-10` exact parity),
  2. Logistic MLE via unannotated `optim(..., gr = NULL)` &rarr; **`ReverseGraph`** (`GraphBuilder`) AD (`< 1e-7` parity),
  3. Piecewise-smooth Huber MLE via unannotated `optim(..., gr = NULL)` &rarr; **`ForwardDual`** (`Dual`) AD,
  4. Full CLI binary smoke test covering `trace`, `translate`, `absorb`, `verify`, and `--infer-adapter --infer-obs-param`,
  5. Canonical Poisson log-link QMLE (`optim(gr = NULL)` &rarr; **`ReverseGraph`** AD + `--infer-adapter`), verifying Path A `Estimate` parity against live R `stats::glm` + `sandwich::{vcovHC, NeweyWest}`, Path B paired IID &amp; unbalanced `OneWayCluster` BCa intervals, and `EvidenceReport` `serde_json` round-trips, and
  6. Compiled `rustc --test -D warnings` `--override grp=vec_i64` + `Formula` resampling and partial-`NaN` joint-fit `estimate_coef` rejection regressions.

### 5.3 10-Estimator Mature-R 3-Way Triangulation Suite (`crates/so-r2/tests/ecosystem_triangulation.rs` — 11 Tests)
Every triangulation runs on the exact same dataset comparing **(1) Live Mature R Ground Truth** (`stats`, `MASS`, `survival`, live R QML) vs. **(2) `so-r2` Compiled Rust** (zero annotations, compiled under `rustc --edition 2024 --test -D warnings` with strict hygiene checks) vs. **(3) Existing StatOxide Domain Crates**:

| # | Estimator | Live R Ground Truth | `so-r2` AD / Lowering | Native Domain Crate | Verified Bound (`so-r2` vs. R) |
| :-: | :--- | :--- | :--- | :--- | ---: |
| 1 | OLS + HC3 Sandwich SE | `stats::lm` + exact HC3 | QR / contractions | `so-reg::OlsModel` | `< 1e-11` |
| 2 | Weighted Least Squares | `stats::lm(..., weights = w)` | Weighted QR | `so-reg::WlsModel` | `< 1e-11` |
| 3 | Poisson GLM (IRLS) | `stats::glm(poisson)` | Iterative IRLS | `so-reg::GlmModel` | `< 1e-10` |
| 4 | Binomial Logistic GLM | `stats::glm(binomial)` | IRLS (`softplus`) &amp; **`ReverseGraph` AD** | `so-reg::GlmModel` | `< 1e-12` |
| 5 | Huber Robust M-Estimator | `MASS::rlm(psi.huber)` | IRLS &amp; **`ForwardDual` AD** | `so-reg::RlmModel` | `< 1e-11` (IRLS) / `< 1e-8` (AD) |
| 6 | Cox PH Partial Likelihood (Breslow) | `survival::coxph(breslow)` | Unannotated `optim` &rarr; **`ReverseGraph` AD** | `so-survival::CoxPhModel` | `< 1e-12` |
| 7 | Weibull AFT Survival MLE | `survival::survreg(weibull)` | Unannotated `optim` &rarr; **`ReverseGraph` AD** | `so-survival::AftModel` | `< 1e-10` |
| 8 | PCA via Thin SVD | `stats::prcomp(..., scale. = TRUE)` | `SvdSolver::factor_thin` | `so-multivar::Pca` | `< 1e-11` |
| 9 | Linear Discriminant Analysis | `MASS::lda` | `logsumexp` + covariance | `so-multivar::LdaModel` | `< 1e-11` |
| 10a | GARCH(1,1)-Normal QML | Live R analytical-grad QML | Recurrent-loop **`ReverseGraph` AD** | `so-tsa::GarchModel` | `< 1e-7` |
| 10b | AR(2) Yule–Walker &amp; AR(1) MLE | `stats::ar.yw` &amp; `stats::arima(ML)` | Levinson–Durbin &amp; **`ReverseGraph` AD** | `so-tsa::{yule_walker, ArimaModel}` | `< 1e-11` (YW) / `< 1e-6` (AR(1)) |

### 5.4 Workspace Policy Gates
`crates/so-r2` passes `python3 tools/check_policy.py` (**5/5**), `cargo clippy --workspace --lib --no-deps -- -D warnings`, `cargo fmt --all -- --check`, `cargo deny check`, and `cargo test --workspace --exclude so-py` with zero violations.

---

[Crate Specifications](../README.md) &bull; [ADR-002](../../decisions/ADR-002-r-surface-and-so-r2-compiler.md) &bull; [r-statoxide Specification](r-statoxide.md) &bull; [Architecture Overview](../../architecture/overview.md) &bull; [Verification & Oracles](../../architecture/verification-and-oracles.md)
