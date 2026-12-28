# Algorithm Design Note: Wilkinson–Rogers Algebra, Orthogonal Contrasts & Natural Cubic Splines

**Crates:** `so-formula` &bull; **Specification:** [so-formula.md](../../specifications/kernel/so-formula.md)

This design note documents the formal grammar, algebraic expansion rules, full-rank categorical coding proof, orthogonal polynomial recurrences, and Cox–de Boor / QR-nullspace spline algorithms implemented in `so-formula`.

---

## 1. Problem Statement & Notation

Given a model formula string $\mathcal{F}$ and a zero-copy tabular dataset $T$ with $n$ rows and typed columns (`f64`, `i64`, `bool`, or dictionary-encoded categorical):

1. Parse $\mathcal{F}$ into a structured multi-part model specification:
   $$y \sim \underbrace{X \beta}_{\text{main fixed effects}} + \underbrace{\text{offset}}_{\text{known shift}} + \underbrace{\sum_r Z_r u_r}_{\text{lme4 random effects}} \;\Big|\; \underbrace{\sum_g D_g \gamma_g}_{\text{HDFE absorption}} \;\Big|\; \underbrace{(X_{\text{endog}} \sim Z_{\text{instr}})}_{\text{IV first stage}}.$$
2. Materialize $X \in \mathbb{R}^{n_{\text{kept}} \times p}$ with **provably full-rank categorical codings**, numerically stable nonlinear bases (`poly`, `bs`, `ns`), and contiguous `0..G_k` integer group codes.
3. Capture all training-fitted parameters into a deterministic, serializable `FormulaEncoding` $\mathcal{E}$ such that $\mathcal{E}(T_{\text{new}})$ yields an identically aligned $p$-column prediction matrix without inspecting any distributional statistic of $T_{\text{new}}$.

---

## 2. Mathematical Derivation & Stability Analysis

### 2.1 Wilkinson–Rogers Term Algebra & Deferred `.` Substitution

Every formula expression evaluates over a free distributive lattice of factor sets (Wilkinson & Rogers 1973), where a **term** $T = \{f_1, \dots, f_k\}$ is a set of distinct atomic factors (so interaction is commutative $a : b = b : a$ and idempotent $a : a = a$):

- **Addition / Removal:** $A + B = A \cup B$; $A - B = A \setminus B$.
- **Interaction:** $A : B = \{T_a \cup T_b : T_a \in A,\, T_b \in B\}$.
- **Crossing:** $A * B = A \cup B \cup (A : B)$.
- **Nesting:** $A / B = A \cup \left\{\left(\bigcup_{T_a \in A} T_a\right) \cup T_b : T_b \in B\right\}$.
- **Crossing Degree:** $A^1 = A$, $A^d = A^{d-1} * A$ (terminating early once cardinality saturates at the power set).

A subtle edge case arises with the `.` wildcard in expressions like `y ~ . - x1` or `y ~ .^2`: expanding `- x1` at parse time before seeing table columns would lose the subtraction. `so-formula` retains the unexpanded main-part AST `FormulaExpr` inside `Formula`; at materialization time, `.` is substituted with the additive tree of all non-excluded table columns **prior** to running Wilkinson–Rogers expansion, so `y ~ . - x1`, `y ~ .^2`, and `y ~ . * z` match R identically.

Multi-part disambiguation relies on parenthesis depth: `|` at depth $0$ separates econometric parts (`rhs | fe | (endog ~ instruments)`), whereas `|` and `||` at depth $\ge 1$ inside parentheses denote `lme4` correlated and uncorrelated random-effects blocks.

### 2.2 Chambers–Hastie Full-Rank Categorical Coding

Let a formula have intercept flag $I_0 \in \{0, 1\}$ and expanded terms $T_1, \dots, T_m$ sorted stably by interaction order $|T_j|$. Each term decomposes into numeric factors $\mathcal{N}(T)$ and categorical factors $\mathcal{F}(T)$. For a $K$-level categorical factor, full indicator coding $I_K \in \mathbb{R}^{K \times K}$ spans the constant vector $\mathbf{1}_K$ ($\sum_{k=1}^K e_k = \mathbf{1}_K$), whereas a reduced contrast matrix $C \in \mathbb{R}^{K \times (K - 1)}$ spans the $(K - 1)$-dimensional complement orthogonal to the reference/zero-sum constraint.

To prevent collinearity without dropping legitimate degrees of freedom, `so-formula` tracks the set $\mathcal{C}$ of already-spanned $(\mathcal{N}, S)$ pairs (where $S \subseteq \mathcal{F}$ is a subset of categorical factors):

1. Initialize $\mathcal{C} = \{(\emptyset, \emptyset)\}$ if $I_0 = 1$, else $\mathcal{C} = \emptyset$.
2. For each term $T = (\mathcal{N}, \mathcal{F})$ in order:
   - Initialize the active subset list $\mathcal{S} = [\mathcal{F}]$.
   - For each categorical factor $f \in \mathcal{F}$:
     - If $(\mathcal{N}, S \setminus \{f\}) \in \mathcal{C}$ for **every** $S \in \mathcal{S}$, encode $f$ with **reduced** $(K_f - 1)$ contrasts.
     - Otherwise, encode $f$ with **full** $K_f$ indicators and append $S \setminus \{f\}$ to $\mathcal{S}$ for every existing $S \in \mathcal{S}$ (reflecting that full coding of $f$ additionally spans the marginal subspace without $f$).
   - Insert $(\mathcal{N}, S)$ into $\mathcal{C}$ for every $S \in \mathcal{S}$.

This reproduces every canonical R `model.matrix` case exactly:
- `0 + a + b`: `a` receives $K_a$ columns (inserting $(\emptyset, \emptyset)$ into $\mathcal{C}$), then `b` receives $K_b - 1$ columns $\implies K_a + K_b - 1$ full-rank columns.
- `1 + a / b` (`1 + a + a:b`): `a` uses $K_a - 1$ in the main effect; in `a:b`, $(\emptyset, \{b\}) \notin \mathcal{C}$ so `a` uses full $K_a$ while `b` uses reduced $K_b - 1 \implies 1 + (K_a - 1) + K_a(K_b - 1) = K_a K_b$ columns.
- `1 + a:x` vs. `1 + x + a:x`: $(\{x\}, \emptyset) \notin \mathcal{C}$ gives $K_a$ separate slopes when `x` is absent, and $K_a - 1$ slope differences when `x` is present.

### 2.3 Arnoldi–Gram–Schmidt Polynomial Contrasts & Three-Term `poly`

#### Categorical `ContrastKind::Poly`
Forming a raw Vandermonde matrix $[1, s, s^2, \dots, s^{K-1}]$ over centered scores $s_r = r - (K - 1)/2$ overflows IEEE-754 `f64` for large $K$ and suffers exponential condition-number growth. Instead, `contr_poly_row_major` initializes $q_0 = \mathbf{1}_K / \sqrt{K}$ and generates each successive degree via an **Arnoldi step** $v_d = s \odot q_{d-1}$, followed by **two passes of Modified Gram–Schmidt** against $\{q_0, \dots, q_{d-1}\}$ and normalization. Because $\operatorname{span}(q_0, \dots, q_{d-1}, s \odot q_{d-1}) = \operatorname{span}(1, s, \dots, s^d)$ and $q_{d-1}$ has unit norm, intermediate vectors stay $O(K)$ in magnitude and achieve $\|Q^\top Q - I\|_\infty < 10^{-14}$ even at high $K$.

#### Continuous Orthogonal Polynomials (`PolyState`)
Given training values $x_1, \dots, x_n$ and degree $d < n$:
1. Compute $\bar{x}$ via Welford's online algorithm and center $\tilde{x}_i = x_i - \bar{x}$ to eliminate shift cancellation (e.g., calendar-year regressors `2000..2025`).
2. Run the three-term Forsythe/Lanczos recurrence starting from $Z_{-1} = 0$, $Z_0 = \mathbf{1}$ ($\|Z_0\|_2^2 = n$):
   $$\alpha_k = \frac{\sum_{i=1}^n \tilde{x}_i Z_{k, i}^2}{\|Z_k\|_2^2}, \qquad Z_{k+1, i} = (\tilde{x}_i - \alpha_k) Z_{k, i} - \frac{\|Z_k\|_2^2}{\|Z_{k-1}\|_2^2} Z_{k-1, i} \quad (k \ge 1),$$
   with $Z_{1, i} = (\tilde{x}_i - \alpha_0) Z_{0, i}$ and orthonormal output columns $P_{k, i} = Z_{k, i} / \|Z_k\|_2$ for $k = 1, \dots, d$.
3. Storing $(\bar{x}, \{\alpha_k\}_{k=0}^{d-1}, \{\|Z_k\|_2^2\}_{k=0}^d)$ allows exact $O(d)$ pointwise evaluation on arbitrary new data $x_{\text{new}}$ (even a single row), matching R `stats::poly` and `predict.poly`.

### 2.4 Cox–de Boor B-Splines & QR-Nullspace Natural Cubic Splines

#### Clamped B-Splines (`BSplineBasis`)
Given boundary knots $b_0 < b_1$, $r$ interior knots $k_1 \le \dots \le k_r$ placed at R Type-7 empirical quantiles $p_j = j / (r + 1)$, and polynomial degree $d \ge 1$, form the clamped knot vector
$$t = (\underbrace{b_0, \dots, b_0}_{d+1},\; k_1, \dots, k_r,\; \underbrace{b_1, \dots, b_1}_{d+1}) \in \mathbb{R}^{m + d + 1}, \qquad m = r + d + 1.$$
Degree-0 indicators activate a single knot span $\mu \in \{d, \dots, m - 1\}$ with $t_\mu \le x < t_{\mu+1}$ (closing the last active span at the right endpoint $x = b_1$ so $B_{m-1, d}(b_1) = 1$). Higher degrees follow the stable convex-combination Cox–de Boor recurrence with $0 / 0 \equiv 0$:
$$B_{i, p}(x) = \frac{x - t_i}{t_{i+p} - t_i} B_{i, p-1}(x) + \frac{t_{i+p+1} - x}{t_{i+p+1} - t_{i+1}} B_{i+1, p-1}(x).$$
Every entry is non-negative and $\sum_{i=0}^{m-1} B_{i, d}(x) = 1$ on $[b_0, b_1]$. Setting `include_intercept = false` drops $B_{0, d}$ (which satisfies $B_{0, d}(b_0) = 1$ and $B_{j, d}(b_0) = 0$ for $j \ge 1$), leaving $\text{df} = r + d$ columns linearly independent of the model intercept.

#### Natural Cubic Splines (`NaturalSplineBasis`)
A natural cubic spline ($d = 3$, order $4$) satisfies the two linear boundary conditions $f''(b_0) = 0$ and $f''(b_1) = 0$, and continues **linearly** outside $[b_0, b_1]$. Using the exact B-spline derivative recurrence
$$B'_{i, p}(x) = \frac{p}{t_{i+p} - t_i} B_{i, p-1}(x) - \frac{p}{t_{i+p+1} - t_{i+1}} B_{i+1, p-1}(x), \qquad B''_{i, 3}(x) = \frac{3}{t_{i+3} - t_i} B'_{i, 2}(x) - \frac{3}{t_{i+4} - t_{i+1}} B'_{i+1, 2}(x),$$
we evaluate the $2 \times m_{\text{active}}$ constraint matrix
$$C = \begin{bmatrix} \tilde{B}''(b_0) \\ \tilde{B}''(b_1) \end{bmatrix} \in \mathbb{R}^{2 \times m_{\text{active}}},$$
where $\tilde{B}$ drops column $0$ when `include_intercept = false` (giving $\text{df} = m_{\text{active}} - 2 = r + 1 + \mathbb{I}[\text{intercept}]$). Applying two Householder reflections $H_0, H_1$ to $C^\top \in \mathbb{R}^{m_{\text{active}} \times 2}$ yields an orthonormal null-space basis $Q_2 = (H_0 H_1)_{:, 2:m_{\text{active}}} \in \mathbb{R}^{m_{\text{active}} \times \text{df}}$ satisfying $C Q_2 = 0$ and $Q_2^\top Q_2 = I_{\text{df}}$.

The natural spline basis inside $[b_0, b_1]$ is $N(x) = \tilde{B}(x) Q_2$. Outside $[b_0, b_1]$, we precompute boundary values and analytic first derivatives once during `fit`:
$$N(b_0) = \tilde{B}(b_0) Q_2, \quad N'(b_0) = \tilde{B}'(b_0) Q_2, \qquad N(b_1) = \tilde{B}(b_1) Q_2, \quad N'(b_1) = \tilde{B}'(b_1) Q_2,$$
and evaluate the exact $C^2$-continuous linear continuation:
$$N(x) = \begin{cases} N(b_0) + N'(b_0)(x - b_0), & x < b_0, \\ \tilde{B}(x) Q_2, & b_0 \le x \le b_1, \\ N(b_1) + N'(b_1)(x - b_1), & x > b_1. \end{cases}$$

---

## 3. Complexity & Memory Profile

| Stage / Operation | Time Complexity | Working Space | Notes |
| :--- | :--- | :--- | :--- |
| Lexing & recursive-descent parse | $O(\lvert \mathcal{F} \rvert)$ | $O(\lvert \mathcal{F} \rvert)$ | Single-pass token stream, zero external parser crate |
| Wilkinson–Rogers expansion | $O(M \cdot d_{\max})$ | $O(M)$ | $M$ = expanded terms; early stop on power saturation |
| `contr_poly` (Arnoldi–MGS) | $O(K^3)$ | $O(K^2)$ | $K$ = number of factor levels; avoids Vandermonde overflow |
| `PolyState::fit` / `eval` | $O(n d)$ | $O(n)$ / $O(d)$ | Exact 3-term recurrence; $O(d)$ per new point |
| `BSplineBasis::eval` | $O(n m d)$ | $O(m + d)$ | Evaluates all rows cleanly with clamped knot spans |
| `NaturalSplineBasis::fit` | $O(n \log n + m^2)$ | $O(n + m \cdot \text{df})$ | Quantile sort + two $O(m)$ Householder reflections |
| `NaturalSplineBasis::eval` | $O(n (m + m \cdot \text{df}))$ inside; $O(n \cdot \text{df})$ outside | $O(m + \text{df})$ | Linear extrapolation uses precomputed boundary vectors |
| Design matrix materialization | $O(n p)$ | $O(n p)$ | Raw column evaluations cached in `RawEvalCache` |

---

## 4. Edge Cases & Degeneracies

| Edge Case | Handling Strategy |
| :--- | :--- |
| Constant predictor in `scale`, `bs`, `ns`, or insufficient unique values in `poly` | Detected explicitly during `fit` and rejected with `SoError::InvalidInput` or `SoError::SingularMatrix` (never divides by zero or emits `NaN` columns). |
| Right boundary $x = b_1$ in clamped B-splines | `find_knot_span` closes the rightmost non-degenerate knot span `[t_i, t_{i+1}]` so both $B(b_1)$ and its analytic derivatives $B'(b_1), B''(b_1)$ are exact. |
| Leading missing rows from `L(x, k)` / `D(x, k)` or `log(x <= 0)` | Marked `NaN` in pre-evaluation so `MissingPolicy::Omit` excludes them before fitting `center`, `scale`, `poly`, `bs`, or `ns`, while `MissingPolicy::Raise` fails with exact column name and row index. |
| Test dataset missing a training category level (or renumbered dictionary codes) | `FormulaEncoding::transform` maps categories by level **name** into locked training indices; unseen levels raise `SoError::InvalidInput`. |
| Test dataset omitting the response column `y` | `FormulaEncoding::transform` sets `DesignMatrix::y = None` cleanly when `lhs` columns are absent, while still validating all predictor and offset columns. |
| Single-level categorical column ($K = 1$) | Allowed only under full-rank indicator coding; rejected with `SoError::InvalidInput` for reduced contrasts. |

---

## 5. Literature & Oracle References

- **Wilkinson, G. N. & Rogers, C. E. (1973).** *Symbolic Description of Factorial Models for Analysis of Variance.* Applied Statistics, 22(3), 392–399.
- **Chambers, J. M. & Hastie, T. J. (1992).** *Statistical Models in S.* Wadsworth & Brooks/Cole (Chapters 2 & 7: formula algebra, contrasts, orthogonal polynomials, and splines).
- **de Boor, C. (2001).** *A Practical Guide to Splines* (Revised Edition). Springer.
- **Hastie, T., Tibshirani, R., & Friedman, J. (2009).** *The Elements of Statistical Learning* (2nd ed., Chapter 5: Basis Expansions and Regularization).
- **Bates, D., Mächler, M., Bolker, B., & Walker, S. (2015).** *Fitting Linear Mixed-Effects Models Using `lme4`.* Journal of Statistical Software, 67(1), 1–48.
- **Berge, L. (2018).** *Efficient Estimation of Maximum Likelihood Models with Multiple Fixed-Effects: the R Package `FENmlm` / `fixest`.*
- **Reference Oracles:** R `stats::{terms, model.matrix, poly, contr.treatment, contr.sum, contr.helmert, contr.poly}`, R `splines::{bs, ns}`, R `fixest`, R `lme4`, Python `patsy` / `formulaic`. See [Verification & Oracles](../../architecture/verification-and-oracles.md).

---

[Architecture Overview](../../architecture/overview.md) &bull; [Crate Specification: `so-formula`](../../specifications/kernel/so-formula.md) &bull; [Algorithm Design Notes](../README.md)
