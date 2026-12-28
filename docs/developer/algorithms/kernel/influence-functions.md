# First-order joint inference from unit contributions

**Proposed mathematics for [ADR-003](../../decisions/ADR-003-composable-inference.md).** This note specifies targets and reference calculations for [so-infer](../../specifications/kernel/so-infer.md). It describes no released API.

## 1. Problem statement and notation

Let the root sample have $N$ unique units. Initially each unit has one row. Leaf $j$ uses a declared set $S_j$ of $m_j$ units. Its estimator is regular and asymptotically linear under the stated sampling law. Selections are fixed or defined by a predeclared row predicate, with limiting sample fractions bounded away from zero. Estimating a threshold or selecting a model on these data adds uncertainty outside this contract.

The interface stores a **signed contribution** $c_{ij}$, in the units of the estimate. For a leaf with a conventional mean-zero influence function $\hat\phi_j$ on its own sample,

$$
c_{ij} = \mathbf{1}\{i \in S_j\}\,\hat\phi_j(Z_i)/m_j .
$$

Here the function is evaluated only on the selected rows. Outside that support the contribution is zero. For more general estimators the producer derives the contribution directly. In particular, some libraries already return scaled contributions. **The reducer never divides by a sample size.** A unit's contribution estimates the first-order response to increasing its case weight from 1 to $1+\epsilon$, divided by $\epsilon$, for the smooth estimating equations below.

Use independent units with finite second moments for HC0. For CR0 assume many independent clusters, no dominant cluster and a suitable cluster central limit theorem. Within-cluster dependence is allowed. A count of two clusters suffices for the arithmetic check only. The eight-row example below checks algebra and makes no claim about small-sample coverage.

## 2. Derivation and numerical stability

### From estimating equations to signed contributions

For a just-identified solution of $\sum_{i\in S}w_i\psi_i(\hat\theta)=0$, differentiate in the direction of a single weight at $w_i=1$. With column scores and $A=-\sum_{i\in S}\partial\psi_i/\partial\theta^\top$,

$$
-A\,\frac{\partial\hat\theta}{\partial w_i}+\psi_i=0,
\qquad
c_i=A^{-1}\psi_i .
$$

If a producer uses the mean Jacobian $\bar J=m^{-1}\sum_i \partial\psi_i/\partial\theta^\top$, the equivalent expression is $-\bar J^{-1}\psi_i/m$. A sign error can pass every single-model variance test and still reverse a cross-model covariance. For a scalar contrast with gradient $v$, solve $A^\top u=v$ once and emit $u^\top\psi_i$. This transpose matters for nonsymmetric estimating equations. The inverse is notation for a solve.

| Leaf | Estimating equation or sensitivity | Scalar contribution on selected rows |
| --- | --- | --- |
| Mean $M$ | $\psi_i=y_i-M$ | $(y_i-M)/m$ |
| Full-rank OLS contrast $v^\top\hat\beta$ | $A=X^\top X$, $\psi_i=x_i e_i$ | $e_i x_i^\top A^{-1}v$ |
| Canonical Bernoulli logit or Poisson log contrast, later gate | $A=X^\top W X$, $\psi_i=x_i(y_i-\mu_i)$ | $(y_i-\mu_i)x_i^\top A^{-1}v$ |

For a subgroup mean, differentiate $\sum I_i w_i y_i / \sum I_i w_i$. The random denominator gives $I_i(y_i-M)/m$. Renormalizing by $N$ after scattering would attenuate every covariance involving the subgroup.

For OLS, with $X\Pi=QR$ and thin $Q$, solve $R^\top h=\Pi^\top v$. Compute $c=e\odot(Qh)$. Verify the permutation on a forced-pivot fixture. An adapter may reuse the validated inverse Gram already computed by [the linear fit](../../../../crates/so-reg/src/linear.rs) through guarded equilibrated Cholesky or QR. Never rebuild the Gram matrix or invert it in the adapter.

For the two canonical GLMs, $W_{ii}=\mu_i(1-\mu_i)$ or $\mu_i$ respectively. Use the final converged fit's unscaled sensitivity and matching score. Reject singular curvature, separation, missing sensitivity or a failed fit. No multiplication by a residual dispersion estimate.

### From leaves to derived targets

For selected scalars $\hat t\in\mathbb R^k$ and contributions $C\in\mathbb R^{N\times k}$, let $h$ be differentiable at the target and $J$ its Jacobian at $\hat t$. The multivariate delta method gives

$$
D=CJ^\top,\qquad
\widehat V_{\mathrm{HC0}}=D^\top D,\qquad
\widehat V_{\mathrm{CR0}}=\sum_g D_gD_g^\top,\quad
D_g=\sum_{i\in g} D_{i,:}^\top.
$$

For one output, $d_i=\sum_j c_{ij}\partial_j h$. Evaluate the following rules eagerly on root-aligned scalar contributions $u_i$ for $a$ and $v_i$ for $b$. A constant contributes zero. Every row in the table is a first-order rule.

| Output | Signed contribution at unit $i$ |
| --- | --- |
| $-a$ | $-u_i$ |
| $a+b$ | $u_i+v_i$ |
| $a-b$ | $u_i-v_i$ |
| $ab$ | $b u_i + a v_i$ |
| $r=a/b$ | $(u_i-r v_i)/b$ for $b\ne 0$ |

Combine contributions **before** squaring. This preserves cancellation, including $a-a$, and avoids subtracting nearly equal variances. Use deterministic compensated summation for mixed signs and scaled sums of squares for norms. Check finite intermediates. An ordinary contribution vector is enough for this operation set.

With $a,b$ from two fits, $m$ a subgroup mean, $\Delta=b-a$ and $L=\Delta/m$,

$$
d_i^\Delta=c_{ib}-c_{ia},\qquad
d_i^L=(d_i^\Delta-Lc_{im})/m .
$$

Thus $\mathrm{Var}(\Delta)$ includes $-2\mathrm{Cov}(a,b)$. Two disjoint subsets have zero cross-product for HC0. They can have a nonzero cross-product after grouping by a shared cluster.

### Inference

For $0<\alpha<1$, use $z=-\Phi^{-1}(\alpha/2)$ and $\hat h\pm z\Vert d\Vert_2$ with unit or cluster sums as appropriate. Use the lower-tail quantile to avoid cancellation. For a two-sided point null $h_0$, use $2\,\mathrm{SF}(|\hat h-h_0|/\mathrm{SE})$. These are pointwise first-order normal approximations. Report the reference law and the lack of finite-sample correction. A standard error matching a model's HC0 does not imply equality to its Student-$t$ interval.

## 3. Complexity and memory

Each arithmetic operation takes $O(N)$ numeric work and produces one root-aligned vector. With $k$ simultaneously live vectors, including any retained for denominator checks, numeric storage costs $O(Nk)$ plus support maps, metadata and any retained fit state. Share immutable buffers and release temporaries promptly. With pre-indexed clusters, a reduction costs $O(N+G)$ work and $O(G)$ scratch for $G$ clusters. A deterministic ordered map can instead cost $O(N\log G)$ to prepare. A confidence check on each of $q$ distinct random denominators adds at most $q$ scalar passes. Reuse scratch across passes.

A scalar query needs no joint $k\times k$ variance matrix. Existing model fits may already allocate $p\times p$ matrices for $p$ coefficients. Account for those separately in benchmarks. A future block producer can compute $C v$ without storing all columns. Verify that path against this reference before using it by default.

## 4. Edge cases and degeneracies

- Check the estimating-equation residual and numerical rank in the producer. Check contribution centering as a diagnostic. Never silently subtract a mean to repair a wrong score or a failed solve.
- A zero contribution vector can arise from exact cancellation, constant data or a zero derivative at a nonregular target. Return a degenerate status, zero SE and no normal interval or test. A zero first derivative alone cannot certify a deterministic parameter.
- Division by zero fails. For a random denominator whose pointwise normal interval includes zero under the requested design, withhold the ratio interval and test. This is a conservative diagnostic policy. Passing the check gives no guarantee of regular identification or coverage. Fieller confidence sets would require a separate method.
- An observation with unknown identity is an alignment error. Only a verified selection permits zero contributions outside its support. A missing outcome never implies a zero outcome.
- A fixed-parameter transformation is covered by the ordinary chain rule. An empirical average of predictions on the fitting sample also has a direct distribution term. For $T=P f_{\theta(P)}$, the plug-in contribution is $(f_{\hat\theta}(Z_i)-\hat T)/N + (P_N\nabla_\theta f_{\hat\theta})^\top c_i^\theta$ on a common sample. This is a separate gate for future marginal effects and standardization.

## 5. Exact fixture and independent oracles

The [first task](../../architecture/autoinference-start.md) contains runnable Python and R reference programs. They work before the proposed Rust crate exists.

### Eight units, four clusters

Use the input order below. Set `y30 = y7 + late` and `control = (t == 0)`. Fit `y7 ~ t` and `y30 ~ t` with intercepts. Let $a,b$ denote their respective slopes and $m$ the control mean of `late`. The last four columns are **integer multiples** of the expected signed contributions.

| id | site | t | y7 | late | $4c_a$ | $4c_b$ | $4c_m$ | $16d^L$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | 8 | 0 | 4 | 2 | 3 | 5 | -2 | 3 |
| 9  | 8 | 1 | 5 | 4 | -4 | -6 | 0 | -2 |
| 70 | 2 | 0 | 8 | 6 | -1 | -3 | 2 | -3 |
| 18 | 2 | 1 | 9 | 5 | 0 | -1 | 0 | -1 |
| 23 | 7 | 0 | 6 | 4 | 1 | 1 | 0 | 0 |
| 88 | 7 | 1 | 10 | 9 | 1 | 4 | 0 | 3 |
| 4  | 3 | 0 | 10 | 4 | -3 | -3 | 0 | 0 |
| 55 | 3 | 1 | 12 | 6 | 3 | 3 | 0 | 0 |

The point estimates are $(a,b,m,\Delta,L)=(2,4,4,2,1/2)$. In order $(a,b,m)$ the expected covariance matrices are

$$
V_{\mathrm{HC0}}=\frac1{16}
\begin{pmatrix}46&65&-8\\65&106&-16\\-8&-16&8\end{pmatrix},
\qquad
V_{\mathrm{CR0}}=\frac1{16}
\begin{pmatrix}6&15&0\\15&42&-6\\0&-6&8\end{pmatrix}.
$$

| Quantity | HC0 | CR0 |
| --- | ---: | ---: |
| $\mathrm{Var}(\Delta)$ | $11/8$ | $9/8$ |
| $\mathrm{Var}(L)$ | $1/8$ | $13/128$ |
| Covariance of disjoint control and treated `late` means | $0$ | $1/8$ |

Only selected scalar estimates need to be public in the first iteration. Test joint entries internally or recover them using $2\mathrm{Cov}(A,B)=\mathrm{Var}(A+B)-\mathrm{Var}(A)-\mathrm{Var}(B)$ on this well-conditioned fixture.

### Partial overlap with different designs

Keep the root and its clusters. Fit `y7 ~ t` on the first six rows and `y30 ~ t + y7` on the last six, with intercepts. Select the coefficient of `t` in both. Denote them by $u=2$ and $v=221/114$. Shuffle the second subset with its IDs and require identical results. These contrasts compare regression coefficients under different adjustments. No causal interpretation is assumed.

| Quantity | HC0 | CR0 |
| --- | ---: | ---: |
| $\mathrm{Var}(u)$ | $22/9$ | $2/3$ |
| $\mathrm{Var}(v)$ | $61932271/28149336$ | $83914903/28149336$ |
| $\mathrm{Cov}(u,v)$ | $11653/19494$ | $20761/19494$ |
| $\mathrm{Var}(v-u)$ | $97087895/28149336$ | $42723359/28149336$ |

To reproduce these fractions, residualize `t` against the other columns in each fit. Multiply that residual by the outcome residual of the full fit and divide by the residualized treatment's sum of squares. Scatter each vector onto the eight IDs, then take the indicated inner products.

### Independent checks

1. Fit `late ~ t` directly. Its slope and variance must equal those of $\Delta$ when the rows and design are identical. This shortcut fails for different designs, which need a separate stacked-score check.
2. Fit `late ~ 0 + factor(t)`. The two means are $(4,6)$, so the gradient of $\mu_1/\mu_0-1$ in that order is $(-3/8,1/4)$. Contract with this fit's covariance to verify both ratio variances independently.
3. For different designs and overlapping rows, form a block-diagonal sensitivity matrix with each fit's **summed** sensitivity. Stack their scores by root ID with verified zeros outside each support, sum within clusters if requested and form the sandwich. Compare every off-diagonal block. For a sign check perturb one unit's weight by $\pm 10^{-5}$ in **all** affected fits and means, refit and compare the central derivative to its signed contribution.
4. Use [R sandwich](https://cran.r-project.org/web/packages/sandwich/sandwich.pdf) with `vcovHC(fit, type="HC0")` and `vcovCL(fit, cluster=site, type="HC0", cadjust=FALSE)`. In statsmodels use `cov_type="HC0"` or `cov_type="cluster"` with `groups=site` and `use_correction=False` in `cov_kwds`. The SO regression comparison uses `small_sample_correction=false`. Compare variances separately from interval conventions.

### Literature

[Holst's influence-function examples](https://cran.r-project.org/web/packages/lava/vignettes/influencefunction.html) cover common IDs, subgroups and transformations. [Stata's suest manual](https://www.stata.com/manuals/rsuest.pdf) describes joint score-based covariance across fitted equations. [Luedtke's work on automatic debiasing](https://arxiv.org/abs/2405.08675) motivates a later research track for deriving efficient influence functions. The first implementation takes a justified linearization from each producer.

---

## 6. Multi-stage first-order propagation (Phase 2A & 2B)

This section specifies the mathematical derivation, adjoint projection algorithm, numerical tolerances, and failure rules for two-stage estimation on a shared root sample with fixed row selections, fixed cluster codes, and full-column-rank unpenalized OLS.

### 6.1 Reverse-mode pullback for generated columns

Let Stage 1 fit $\hat\theta \in \mathbb{R}^{p_1}$ on root subset $F$ with case-weight derivative $u_i = \partial\hat\theta/\partial w_i \in \mathbb{R}^{p_1}$ ($\mathbf{1}\{i\in F\}(X_F^\top X_F)^{-1}x_i r_i$ for full-rank OLS with residuals $r_i = d_i - x_i^\top \hat\beta$). On any same-root evaluation subset $E$ (allowing $E \not\subseteq F$, $E \cap F \ne \emptyset$, and arbitrary row order), Stage 1 emits generated predictions $p_i(\hat\theta)$ with row Jacobian $G_{i,:} = \partial p_i/\partial \hat\theta^\top$ ($G = X_E$ for OLS).

Consider any smooth Stage-2 scalar target $\hat q$ evaluated on $E$ that depends on case weights both directly on $E$ (holding $p$ fixed, giving local contributions $c_i^{\text{local}}$) and indirectly through $p(\hat\theta)$ with row-wise sensitivity (adjoint) $\alpha_i = \partial \hat q / \partial p_i$:

$$
c_i(\hat q) = c_i^{\text{local}} + g^\top u_i, \qquad g = G^\top \alpha = \sum_{j \in E} \alpha_j \frac{\partial p_j}{\partial \hat\theta} \in \mathbb{R}^{p_1}.
$$

For OLS Stage 1, computing $g^\top u_i = \mathbf{1}\{i \in F\}\bigl(X_F (X_F^\top X_F)^{-1} g\bigr)_i r_i$ evaluates **one contrast projection** through the existing Stage-1 factorization (analytical intercept/binary-treatment solve, equilibrated Cholesky $(X_F^\top X_F)^{-1} g$, or `ColPivQrSolver::solve_x_xtx_inv_contrast(&g)`) in $O(|F| p_1)$ flops—never refitting Stage 1 and never forming an $N \times N$ prediction Jacobian. Total support is recorded as $F \cup E$ even when contributions cancel identically.

### 6.2 Phase 2A — Mean of fitted residuals on $E$

For Stage-1 OLS $y_i = x_i^\top \hat\beta + r_i$ on $F$ and Stage-2 residual mean $q = |E|^{-1}\sum_{i \in E}(y_i - p_i)$ on $E$:

- Local direct contribution: $c_i^{\text{local}} = \mathbf{1}\{i \in E\}(r_i - q)/|E|$ via the exact-shifted TwoSum mean kernel (`mean_estimate_parts`).
- Row-wise prediction adjoint: $\alpha_i = -1/|E|$ for $i \in E$, giving $g = -\bar x_E$.
- Combined contribution:

$$
c_i(q) = \frac{\mathbf{1}\{i \in E\}}{|E|}(r_i - q) - \bar x_E^\top u_i, \qquad u_i = \mathbf{1}\{i \in F\}(X_F^\top X_F)^{-1} x_i r_i.
$$

**Exact full-sample degeneracy without thresholds.** When $X_F$ contains an intercept column and $E = F$ with identical unit weights, the weighted normal equations enforce $\sum_{i \in F} w_i r_i(w) \equiv 0$ for all positive case weights $w$, so $q \equiv 0$ and $c_i(q) \equiv 0$ identically. On the 8-row binary-treatment fixture (`y ~ 1 + t`), the analytical two-arm OLS solver produces exact dyadic cancellation (`0.0` at every row) and returns `InferenceStatus::Degenerate` without introducing any global zeroing threshold.

### 6.3 Phase 2B — Generated-regressor OLS and shared upstream branches

In Stage 2 on subset $A$, fit full-rank OLS $y_A \sim W_A$ where column $k$ of $W_A \in \mathbb{R}^{|A| \times p_2}$ is the generated column $p_A(\hat\theta)$, yielding coefficients $\hat\gamma$ and residuals $e = y_A - W_A \hat\gamma$. Differentiating the Stage-2 normal equations $W_A(\hat\theta)^\top (y_A - W_A(\hat\theta)\hat\gamma) = 0$ with respect to $\hat\theta$ gives the non-symmetric stacked cross-derivative:

$$
(W_A^\top W_A)\, J = e_k (e^\top G_A) - \hat\gamma_k W_A^\top G_A, \qquad J = \frac{\partial \hat\gamma}{\partial \hat\theta^\top} \in \mathbb{R}^{p_2 \times p_1}.
$$

For any scalar target coefficient $\hat\gamma_j = e_j^\top \hat\gamma$ (in Phase 2B, $j = k$), let $h = (W_A^\top W_A)^{-1} e_j$ and $z_W = W_A h$ (already computed for local contributions $c_i^{\text{local}} = z_{W,i} e_i$). By symmetry of $W_A^\top W_A$:

$$
e_j^\top J = h^\top \bigl(e_k (e^\top G_A) - \hat\gamma_k W_A^\top G_A\bigr) = \bigl(h_k e - \hat\gamma_k z_W\bigr)^\top G_A.
$$

Thus the exact row-wise prediction adjoint for generated column $k$ is simply

$$
\alpha_i = h_k e_i - \hat\gamma_k z_{W, i}, \qquad h_k = e_k^\top (W_A^\top W_A)^{-1} e_j,
$$

where $h_k$ is read directly from the existing Stage-2 Cholesky inverse, analytical two-arm formula, or QR bilinear solve $(R^{-\top}\Pi^\top e_k)^\top (R^{-\top}\Pi^\top e_j)$ (`ColPivQrSolver::solve_xtx_inv_bilinear`) without forming $W_A^\top W_A$ or solving a stacked non-symmetric system. For the prediction-mean branch $m = |M|^{-1}\sum_{i\in M} p_i$, $c_i^{\text{local}} = \mathbf{1}\{i\in M\}(p_i - m)/|M|$ and $\alpha_i = +1/|M|$ ($g = +\bar x_M$).

When multiple downstream branches ($a$, $b$, $m$) share one Stage-1 fit and combine into $\delta = b - a$ and $\mathrm{lift} = \delta / m$, scalar arithmetic sums **all** numerical upstream contribution paths while `StageIdentity` deduplicates the shared Stage-1 audit leaf (retaining the strictest CR0 restriction via the restriction lattice).

### 6.4 Tolerances, failure semantics & unsupported designs

| Check | Tolerance / Expected Outcome |
| :--- | :--- |
| 2A 8-row exact fixture (full-sample `Degenerate`, `[18,9,70,41]` subset, frozen control) | Point, all 8 signed contributions, HC0 & CR0 variances within $\le 10^{-12}$ absolute; permutation-invariant |
| 2B 96-unit / 12-cluster fixture (`a`, `b`, `m`, `delta`, `lift`) | Point, HC0 SE & CR0 SE within $\le 10^{-10}$ relative ($\le 10^{-12}$ abs near zero); all 480 signed components within $\le 10^{-10}$ absolute |
| 2B independent 192-refit central finite differences ($w_i = 1 \pm 10^{-4}$) | All 480 signed components within $\le 2 \times 10^{-9}$ absolute; omitting upstream pullback must fail |
| Fit reuse (`#[cfg(test)]` counters only, excluded from public ABI) | 2A: 1 Stage-1 fit; 2B: 3 fits total (1 Stage-1 + 2 Stage-2 OLS); 0 new fits on infer, recompose, or explain |
| Failure cases | Cross-root or misaligned `Rows` → `InvalidInput`; rank-deficient Stage 1 or Stage 2 → `SingularMatrix`; non-representable nonzero bilinear/adjoint product underflow or large-offset Stage-2 predictor quantization ($\sum_k \eta_k > 10^{-3}$) → `NumericalInstability`; missing predictor or response columns checked at their respective use sites (`InvalidInput`/`UnsupportedOperation`/`NonFiniteInput`); single active cluster in any leaf restricts CR0 only (`InsufficientObservations`), leaving HC0 valid; `r = delta / (m - 3)` makes `r - r` report `UnstableDenominator` first under both HC0 and CR0 at 95% while preserving denominator identity and upstream provenance |

**Unsupported designs (explicitly out of scope for Phase 2 first slice):** random/data-dependent sample selection, post-selection inference, weak instruments, causal or IV identification claims on generated-regressor pipelines, differing time axes, repeated cross-fitting, and independent training samples. Direction-wise leave-one-cluster-out CR0 checks verify each queried contrast $g \in \mathrm{row}(X_{-c})$ against candidate high-leverage clusters using the certified threshold $\ell_c \ge 1 - 10^{-6}$ on well-conditioned branches and a condition-adjusted dynamic margin $\tau(\tilde{X}) = \max(0, 1 - \max(10^{-6}, 4 m p (\mathrm{tol}_{\mathrm{hi}}/\sigma_{\min}(\tilde{X}))^2))$ on `ColPivQrSolver` fallbacks.

### 6.5 Phase 2C — Canonical Bernoulli Logit `UpstreamPullback` & Monte Carlo CR0 Coverage

#### Model, canonical score & weighted QR pullback

For binary responses $y_i \in \{0, 1\}$ and covariates $x_i \in \mathbb{R}^{p_1}$ on fitting selection $F$ ($m_F > p_1$), unpenalized canonical Bernoulli logistic regression maximizes $\ell_F(\beta) = -\sum_{i \in F} \mathrm{softplus}(-(2y_i - 1) x_i^\top \beta)$ by solving $\sum_{i \in F} x_i (y_i - \sigma(x_i^\top \hat\beta)) = \mathbf{0}$, where $\sigma(\eta) = (1 + e^{-\eta})^{-1}$. Because the logit link is canonical, the observed negative Hessian $A_F(\beta) = X_F^\top W_F(\beta) X_F$ ($W_F(\beta) = \mathrm{diag}(\mu_i(1-\mu_i))$) does not depend on $y_i$ and equals the expected Fisher information identically; hence the case-weight derivative

$$
u_i = \frac{\partial \hat\beta}{\partial w_i}\Big|_{w = \mathbf{1}} = \mathbf{1}\{i \in F\}\,(X_F^\top W_F X_F)^{-1} x_i (y_i - \hat\mu_i)
$$

remains first-order exact for the quasi-MLE target $\beta^*$ under conditional mean misspecification and within-cluster dependence.

On any same-root evaluation selection $E$ and fixed (observed or counterfactual) design $X_E^* \in \mathbb{R}^{m_E \times p_1}$, predictions are $p_j(\hat\beta) = \sigma(\eta_{E,j}^*)$ ($\eta_{E,j}^* = (x_{E,j}^*)^\top \hat\beta$) with row Jacobian $G_{j,:} = v_j (x_{E,j}^*)^\top$, $v_j = e^{-|\eta_{E,j}^*|} / (1 + e^{-|\eta_{E,j}^*|})^2$. For any downstream row adjoint $\alpha \in \mathbb{R}^{m_E}$:

$$
g = G^\top \alpha = \sum_{j \in E} (\alpha_j v_j)\, x_{E,j}^*, \qquad c_i^{\text{upstream}} = \mathbf{1}\{i \in F\}\,\bigl(X_F (X_F^\top W_F X_F)^{-1} g\bigr)_i (y_i - \hat\mu_i).
$$

To guarantee covariate-scale invariance and eliminate cancellation in the logistic tails ($|\eta| \gg 1$), let $D = \mathrm{diag}(d_0, \dots, d_{p_1-1})$ with overflow-safe column RMS scales $d_l = \|X_{F,\cdot l}\|_2 / \sqrt{m_F} > 0$, equilibrated design $\check{X}_F = X_F D^{-1}$, and cancellation-free binary factors ($s_i = 2 y_i - 1 \in \{-1, +1\}$):

$$
y_i - \hat\mu_i = s_i\,\sigma(-s_i \hat\eta_i), \qquad \sqrt{w_i} = \frac{e^{-|\hat\eta_i|/2}}{1 + e^{-|\hat\eta_i|}}, \qquad r_i^{\text{Pearson}} = \frac{y_i - \hat\mu_i}{\sqrt{w_i}} = s_i \exp\!\left(-\tfrac{1}{2} s_i \hat\eta_i\right).
$$

Factoring $\widetilde{X}_{\text{eq}} = W_F^{1/2}\check{X}_F$ once via `ColPivQrSolver` and storing $X_{E,\text{eq}}^* = X_E^* D^{-1}$ yields $g_{\text{scaled}} = D^{-1} g = (X_{E,\text{eq}}^*)^\top (V_E^* \alpha)$, $\widetilde{q} = \text{qr\_wx.solve\_x\_xtx\_inv\_contrast}(\&g_{\text{scaled}})$, and $c_k^{\text{upstream}} = \widetilde{q}_k r_k^{\text{Pearson}}$ without forming normal equations or squaring $\kappa_2$. Every nonzero product/scaling factor (including $v_j$ underflow to `0.0` when $\alpha_j \ne 0$, $\alpha_j v_j$, $(\alpha_j v_j) x_{E,\text{eq},jl}^*$, and $\widetilde{q}_k r_k^{\text{Pearson}}$) rejects overflow or silent underflow with `SoError::NumericalInstability`.

#### Equilibrated damped QR-Newton, dual convergence & separation guard

`LogitModel::fit_stage` solves in equilibrated coordinates $\check\beta = D \beta$ ($\check\beta^{(0)} = \mathbf{0}$, `max_iter = 100`) without clamping $\mu_i$ or $w_i$:

1. **Unweighted baseline:** Compute $\sigma_0 = \sigma_{\min}(\check{X}_F / \sqrt{m_F})$; reject zero columns or $\mathrm{rank}(\check{X}_F) < p_1$ with `SoError::SingularMatrix`.
2. **Per-step separation guard:** Compute $\sigma_W = \sigma_{\min}(W_F^{1/2}\check{X}_F / \sqrt{m_F})$ from the weighted QR factor; reject $\sigma_W \le 10^{-6}\sigma_0$ or $\|\check\beta\|_\infty > 50.0$ with `SoError::NumericalInstability` (naming complete or quasi-complete separation). If $\sigma_W > 10^{-6}\sigma_0$ yet weighted QR drops rank, return `SoError::SingularMatrix`.
3. **Dual convergence criterion:** Compute the Newton direction $\Delta\check\beta = (\check{X}_F^\top W_F \check{X}_F)^{-1}\check{X}_F^\top(y_F - \mu_F)$ via QR triangular solves (avoiding normal-equation squaring and Pearson-residual explosion on misclassified points). Converge iff **both** $\|\check{X}_F^\top(y_F - \mu_F)\|_\infty / \sqrt{m_F} \le 10^{-11}$ **and** $\|\Delta\check\beta\|_\infty \le 10^{-9}$ (preventing false convergence along separating rays where score and weight decay at the same exponential rate while $\Delta\check\beta = O(1)$, while accepting well-identified interior MLEs with single extreme covariate outliers).
4. **Damping & exhaustion:** Armijo backtracking (`1, 2^-1, ..., 2^-34`) on exact compensated softplus negative log-likelihood; exhaustion or Armijo stall returns `SoError::ConvergenceFailure`.

#### Training-sample score identity & counterfactual standardization

When $X_F$ contains an intercept ($X_F u_0 = \mathbf{1}_{m_F}$) and $E = F$ with $X_E^* = X_F$, the score equation gives $\bar p_F = \bar y_F$ and uniform adjoint $\alpha = m_F^{-1}\mathbf{1}_{m_F}$ yields $g = m_F^{-1} X_F^\top W_F X_F u_0$, so $c_i^{\text{upstream}} = (y_i - \hat\mu_i)/m_F$ and $c_i^{\text{local}} + c_i^{\text{upstream}} = (y_i - \bar y_F)/m_F$ identically (up to iterative solver tolerance $\le 10^{-12}$; general iterative Logit tests assert $\le 10^{-12}$ proximity rather than bit-exact `Degenerate`).

Evaluating two counterfactual designs $X_E^{(1)}$ ($t \leftarrow 1$) and $X_E^{(0)}$ ($t \leftarrow 0$) from one `LogitStage` on the same `eval_rows` gives marginal counterfactual risks $\hat\mu_1 = \text{mean\_generated}(p^{(1)})$, $\hat\mu_0 = \text{mean\_generated}(p^{(0)})$, risk difference $\mathrm{ATE} = \hat\mu_1 - \hat\mu_0$, and risk ratio $\mathrm{RR} = \hat\mu_1 / \hat\mu_0$ (with automatic denominator stability checks and shared-stage provenance deduplication). Passing $p_A$ into `OlsModel::estimate_columns` propagates Stage-1 logistic uncertainty into both generated and non-generated Stage-2 coefficients unchanged.

#### Two-layer CR0 contract, tolerances & Monte Carlo coverage gate

`LogitStage` reuses `StageCr0State` on $\widetilde{X}_{\text{eq}} = W_F^{1/2}\check{X}_F$ with the dynamic QR leverage pre-screen (`used_qr_fallback = true`), checking direction-wise Fisher-linearized leave-one-cluster-out estimability $g_{\text{scaled}} \in \mathrm{row}(\widetilde{X}_{\text{eq},-c})$ with zero per-cluster refits. Nonlinear combinatorial cluster-drop outcome separation at moderate weighted leverage ($\ell_c^W \ll 1$) and small-$G$ normal-approximation corrections remain explicitly outside first-order CR0 scope.

| Check | Tolerance / Expected Outcome |
| :--- | :--- |
| 2C training-sample identity (`mean_generated(p_F)` vs `mean_estimate(y_F)`) | Point, HC0 SE, CR0 SE, and per-unit contributions within $\le 10^{-12}$ abs; frozen Stage-1 negative control diverges (`> 1e-2`) |
| 2C 48-unit / 8-cluster 8-target fixture vs 10×10 stacked LU & 96 weighted FD refits ($h=10^{-5}$) | Point/SE $\le 10^{-10}$ rel ($\le 10^{-12}$ abs near zero); 384 components $\le 10^{-10}$ vs LU and $\le 2 \times 10^{-9}$ vs FD |
| 2C row-permutation & $\mathrm{diag}(1, 10^6, 10^{-6}, 2^{20})$ rescaling invariance | Point, HC0/CR0 SE, and root-ordered components within $\le 10^{-13}$ (perm) / $\le 10^{-12}$ (rescale) |
| 2C fit reuse (`#[cfg(test)]` `LogitSolverCounts`) | `1` Logit Stage-1 fit across all 8 targets, `infer`, `explain`, and recomposition |
| Two-tier Monte Carlo 95% raw-CR0 coverage across 5 targets (`2A_q`, `2B_lift`, `2C_ate`, `2C_rr`, `2C_gp`, clustered partial-overlap DGP) | Routine CI ($R=250$, $G\in\{12,60\}$): $G=12 \in [0.820, 0.945]$, $G=60 \in [0.900, 0.980]$, mean CR0($G=60$) $>$ mean CR0($G=12$), CR0 $-$ HC0 $\ge +0.05$ at $G=60$, frozen `2C_ate` $\le 0.20$; extended `#[ignore]` ($R=2000$, $G\in\{12,30,60\}$): $G=12 \in [0.840, 0.930]$, $G=30 \in [0.900, 0.955]$, $G=60 \in [0.925, 0.965]$ |

---

## 7. Same-Fit Multi-Contrast Reuse & Row-Tiled Batch Inference (Phase 3A)

### 7.1 Single-fit contrast extraction (`OlsStage` & `LogitStage`)

Given a fitted full-column-rank stage on $F$ ($m = |F| \ge p + 1$) and any deterministic finite contrast $c \in \mathbb{R}^p$:

- **OLS linear contrast (`OlsStage`):** $\hat{\theta}(c) = c^\top \hat{\beta}$ with active-row signed contributions $u_i(c) = (X_F(X_F^\top X_F)^{-1} c)_i r_i$. On `InterceptOnly` and `BinaryTreatment`, `scaled_div_contrib` computes `r_i / denom` directly when `scale == ±1.0` rather than `(1.0 / denom) * r_i`, eliminating the 1-ULP reciprocal-multiply discrepancy on non-dyadic sample sizes (e.g., $n = 3$) and guaranteeing **0-ULP bit-exact parity** with `OlsModel::estimate` across all four factorization branches. Contrast centers are accumulated via FMA + `dd_add_with_err` with unshifted `exact_shift` merging so sub-ULP shifted offsets (e.g., $2^{40}$) retain full two-part accuracy.
- **Canonical Bernoulli Logit contrast (`LogitStage`):** $\hat{\theta}(c) = c^\top \hat{\beta}$ on the log-odds scale, with equilibrated direction $g_{\text{eq}} = D_{\text{rms}}^{-1} c$, weighted QR projection $\widetilde{q}(c) = Q_1(R^{-\top}\Pi^\top g_{\text{eq}})$, and active-row score influence $u_i(c) = \widetilde{q}_i(c) r_i^{\text{Pearson}}$ (exact M-estimation Fisher-sandwich parity without dividing by $\sqrt{w_i}$ or forming normal equations).
- **Shared-stage leaf commutativity & CR0 restriction lattice:** `Estimate::from_stage_contributions_two_part` attaches `LeafInfo.label = stage_label` while setting `Estimate.label` to the contrast/coefficient display name, so `merge_leaf_info` deduplicates multi-coefficient and multi-stage expressions touching the same `StageIdentity` into one order-independent `LeafInfo`. Under one-way CR0, post-hoc subtraction `est(c_1).try_sub(&est(c_2))` soundly retains `Cr0Restriction` if either individual contrast touches a single-cluster dummy (opaque `Estimate`s store no design matrix), whereas `stage.estimate_contrast(&(c_1 - c_2))` evaluates `StageCr0State::check_contrast` directly on $c_1 - c_2$ and succeeds whenever the nuisance single-cluster dependence cancels.

### 7.2 Known-upfront row-tiled streaming batch inference (`infer_contrasts` / `infer_coefs`)

When $K$ contrasts $L = [c_1, \dots, c_K] \in \mathbb{R}^{p \times K}$ and a fixed `InferenceRequest` (`HC0` or `CR0`) are known upfront:

1. **Why squared-meat compression is rejected:** Forming $\Omega = S^\top S$ or $\Gamma^\top \Gamma \in \mathbb{R}^{p \times p}$ squares residuals/scores directly (underflowing to false `Degenerate` at $|r_i| \le 10^{-162}$, overflowing at $|r_i| \ge 10^{154}$) and squares $\kappa(\Gamma)$, producing nonzero or negative quadratic forms $d^\top (\Gamma^\top \Gamma) d$ on exact `Degenerate` contrasts where $\Gamma d \equiv \mathbf{0}$.
2. **Row-tiled BLAS-3 & multi-RHS QR streaming:** `Cholesky` computes $D_{\text{tile}} = (X_F^\top X_F)^{-1} L_{\text{tile}}$ and streams $B$-row L2-resident GEMM tiles ($B = 1024, K_{\text{tile}} \le 32$ on HC0; $B = 2048, K_{\text{tile}} \le 8$ on CR0) directly into reducers with zero $O(N)$ allocations and zero inactive-row touches; `Qr` and `LogitStage` execute a single multi-RHS triangular solve + block Householder apply per $K_{\text{tile}} \le 8$ tile via `ColPivQrSolver::solve_x_xtx_inv_contrasts`.
3. **Exact streaming reducers & shared scalar tail:** HC0 streams into `OnlineScaledHypot` (`dlassq`, overflow/subnormal-safe across the entire binary64 exponent range). CR0 streams into $G \times K_{\text{tile}}$ `NeumaierBucket`s; any individual `(g, k)` bucket triggering the Ogita–Rump–Oishi cancellation guard (`needs_exact_resum`) is re-summed sparsely (touching only rows belonging to flagged clusters, with zero $O(N)$ cluster-code or contribution allocations) via `so_linalg::neumaier_sum`'s 2176-bit `ExactAccumulator`. Every contrast finalizes through `so_infer::finish_inference_from_se`, preserving 100% identical `Degenerate`, precision-bound, CI, `erfc`, and diagnostic contracts.

---

## 8. Cross-Domain Paired Resampling & Exact BCa Composition (Phase 4A)

### 8.1 Counter-keyed lazy replay & unbalanced cluster shift equivariance

Given frame selection `rows` of size $m \ge 2$ and $B \ge 10$ replicates, replicate $b \in \{0, \dots, B-1\}$ instantiates an independent ChaCha8 stream `SoRng::replicate_stream(seed, domain_tag, b)` using scheme-specific frozen domain tags (`0x534F_504C_414E_0001..0005`). Replicate draws are therefore strictly invariant to Rayon thread count and work-stealing schedule while using $O(m)$ scratch memory per worker instead of $O(B m)$.

For `OneWayCluster` with $G \ge 2$ active clusters of sizes $n_0, \dots, n_{G-1}$ ($\sum_g n_g = m$), drawing $G$ clusters with replacement assigns cluster multiplicities $k_g^{(b)} \in \{0, \dots, G\}$ and random total resampled observation count $M^{*(b)} = \sum_{g=0}^{G-1} k_g^{(b)} n_g$. Dividing by $M^{*(b)}$ (rather than fixed $m$) preserves exact location-shift equivariance $\hat{\mu}^*(y + c) = \hat{\mu}^*(y) + c$. For OLS, compacting nonzero-multiplicity rows $A = \{i : m_i^{*(b)} > 0\}$ into $\widetilde{X}_{k,j} = \sqrt{m_{i_k}^{*(b)}} X_{i_k,j}$ and $\widetilde{y}_k = \sqrt{m_{i_k}^{*(b)}} y_{i_k}$ satisfies $\widetilde{X}^\top \widetilde{X} = X_{\text{expanded}}^\top X_{\text{expanded}}$ and $\widetilde{X}^\top \widetilde{y} = X_{\text{expanded}}^\top y_{\text{expanded}}$, guaranteeing exact algebraic equivalence to expanded-row OLS and shift equivariance ($\hat{\beta}_0^* \mapsto \hat{\beta}_0^* + c$, slopes invariant) while keeping per-replicate QR cost bounded by $O(m p^2)$ regardless of $M^{*(b)}$.

### 8.2 Exact joint BCa acceleration, scheme validity & extremal pole guard

For two estimators $\hat{\theta}_1 = T_1(\hat{F}_n)$ and $\hat{\theta}_2 = T_2(\hat{F}_n)$ on the same `ResamplingPlan` (including subgroup restriction $S \subseteq F$, where deleting a frame unit/cluster disjoint from $S$ leaves $\hat{\theta}_{S,(-u)} = \hat{\theta}_S$ identically in $O(1)$), any composite functional $\hat{\psi} = g(\hat{\theta}_1, \hat{\theta}_2)$ satisfies the exact delete-1 plug-in identity $(g \circ (T_1, T_2))(\hat{F}_{(-u)}) = g(\hat{\theta}_{1,(-u)}, \hat{\theta}_{2,(-u)})$ with zero Taylor truncation error. Propagating stored LOO (`IidUnits`, $U = m$) or LOCO (`OneWayCluster`, $U = G \ge 3$) vectors elementwise yields paired BCa intervals bit-identical to monolithic joint-callback refits.

- **Scheme validity:** `IidUnits` uses unit LOO; `OneWayCluster` uses delete-one-cluster-out (LOCO) jackknife for $G \ge 3$ and rejects $G = 2$ (`InsufficientObservations`, since $(d_0, -d_0)$ forces $\sum d^3 \equiv 0$); `TimeBlock` always rejects `Bca` (`UnsupportedOperation`) because single-point deletion breaks serial lag adjacency and standard Efron acceleration does not apply under block dependence.
- **Exact BCa guards (`bca_ci_endpoints`):** Mid-rank $p_0 = (\#\{\theta^* < \hat{\theta}\} + \frac{1}{2}\#\{\theta^* = \hat{\theta}\})/B$ rejects $p_0 \in \{0, 1\}$ (`NumericalInstability`, no silent $0.5/B$ clamping). Acceleration $\hat{a} = \sum u_i^3 / (6(\sum u_i^2)^{3/2})$ normalizes $u_i = (\bar{\theta}_{(\cdot)} - \theta_{(-i)}) / \max_j |\bar{\theta}_{(\cdot)} - \theta_{(-j)}|$ via direct division (safe on both $10^{150}$ and subnormal $10^{-311}$ scales) and rejects zero influence variance. Because $|\hat{a}| \le \frac{U - 2}{6\sqrt{U(U - 1)}} < \frac{1}{6}$ can be approached by single-outlier samples, the monotone-transformation denominators $1 - \hat{a}(\hat{z}_0 + z_{\text{lo}})$ and $1 - \hat{a}(\hat{z}_0 + z_{\text{hi}})$ are explicitly checked to be strictly positive; crossing the pole fails with `NumericalInstability` rather than inverting quantile levels.
- **Ratio & failed-replicate contracts:** `try_div` rejects exact-zero denominators (`NumericalInstability`) and flags zero-straddling denominators ($\min_b d^{*(b)} < 0 < \max_b d^{*(b)}$) as `BootstrapStatus::UnstableDenominator` (`ci -> Ok(None)`, persisting across downstream ops). Any failed or non-finite replicate aborts deterministically via `collect_bootstrap_outcomes`, reporting total failed count and smallest failing replicate $b_{\min}$ without truncation bias or paired-index misalignment.

---

## 9. Composable HAC & Panel Driscoll–Kraay Inference (Phase 4B)

### 9.1 Bilinear scalarization equivalence for asymmetric cross-equation HAC

Let $\mathbf{C}_t = (c_{\pi(t), 1}, \dots, c_{\pi(t), K})^\top \in \mathbb{R}^K$ denote chronological root-aligned signed contributions across $K$ estimators on a shared root `Sample` with regular calendar grid $\tau_{\pi(t)} - \tau_{\pi(t-1)} \equiv \Delta\tau > 0$. Although individual lag cross-covariances $\widehat{\Gamma}_\ell = \sum_{t=\ell}^{T-1} \mathbf{C}_t \mathbf{C}_{t-\ell}^\top$ are generally asymmetric ($\widehat{\Gamma}_\ell \ne \widehat{\Gamma}_\ell^\top$), any scalar functional $\hat{\psi} = g(\hat{\theta}_1, \dots, \hat{\theta}_K)$ with gradient $J = \nabla g(\hat{\theta})$ propagates scalarized contributions $\tilde{c}_t = J^\top \mathbf{C}_t$ satisfying:

$$
J^\top \Bigl(\widehat{\Gamma}_0 + \sum_{\ell=1}^M w_\ell \bigl(\widehat{\Gamma}_\ell + \widehat{\Gamma}_\ell^\top\bigr)\Bigr) J = \sum_{t=0}^{T-1} \tilde{c}_t^2 + 2 \sum_{\ell=1}^M w_\ell \sum_{t=\ell}^{T-1} \tilde{c}_t \tilde{c}_{t-\ell}.
$$

Evaluating 1D HAC directly on `Estimate`'s scalarized calendar series $\tilde{c}_t$ therefore captures all symmetrized asymmetric cross-equation lead-lag covariances (including multi-stage upstream pullbacks and subgroup ratios) in $O(T M)$ flops and $O(T)$ scratch memory without storing $K \times T$ score matrices.

### 9.2 Calendar zero-padding, Driscoll–Kraay period aggregation & numerical stability

- **Subgroup (`where`) calendar zero-padding:** Because `Estimate` stores exact `0.0` outside its active support, gathering `c_cal[t] = contributions[sorted_root_order[t]]` preserves physical calendar lag distance $|t - s|$ even on sparse subsets (whereas compacting subset rows fabricates false lag adjacency) and yields 0-ULP invariance to root unit permutation.
- **Panel Driscoll–Kraay aggregation:** Duplicate timestamps are rejected by 1D `Hac` (`InvalidInput`) and handled by `DriscollKraay`, which aggregates root contributions per chronological calendar period via `so_linalg::group_sum_slice_coded_into` before applying 1D HAC kernel weights across periods (matching one-way time `Cr0` bit-for-bit at `FixedLags(0)`).
- **Exact power-of-two equilibration & full-series QS:** Normalizing $\tilde{c}_t$ by exact power-of-two scale $2^k$ (for both normal and subnormal floats) ensures `AutoAndrews1991` (centered 1D AR(1) plug-in, rejecting $|\hat{\rho}| \ge 1 - 10^{-6}$), `AutoNeweyWest1994` (nonparametric plug-in, rejecting near-zero preliminary spectral sums), and `so-reg::andrews_ar1_bandwidth` (column-equilibrated multi-column plug-in) remain scale-equivariant across $10^{-200}\dots 10^{200}$. `QuadraticSpectral` sums all observable lags `1..=T-1` to preserve Bochner positive-semidefiniteness, and non-positive long-run variance on nonzero contributions always fails loudly with `SoError::NumericalInstability`.
