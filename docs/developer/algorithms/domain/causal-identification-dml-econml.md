# Causal Identification, Sensitivity Analysis, DoubleML, EconML & Optimal Policy Trees

> **Crate:** `so-causal` (built on `so-core`, `so-linalg`, `so-dist`, `so-reg`, `so-learners`)
> **Specification:** [so-causal.md](../../specifications/domain/so-causal.md)
> **Status:** Implemented (Wave 4B)

---

## 1. Problem Statement & End-to-End Causal Pipeline

Valid causal inference requires four distinct mathematical stages—none of which can replace the others:

1. **Graphical Identification (`scm.rs`):** Establish whether $P(Y \mid \mathrm{do}(X))$ is uniquely determined from the observational distribution $P(V)$ given structural assumptions encoded as an Acyclic Directed Mixed Graph (ADMG).
2. **Estimation & Orthogonalization (`classical.rs`, `doubleml.rs`, `econml.rs`):** Estimate average (ATE/ATT/LATE) or heterogeneous (CATE $\tau(x)$) causal effects at $\sqrt{n}$-parametric or oracle nonparametric rates using Neyman-orthogonal estimating equations and sample-split cross-fitting so flexible ML nuisance bias enters only at second order $O_p(\|\hat{\eta} - \eta_0\|^2)$.
3. **Validation, Refutation & Sensitivity Analysis (`refutation.rs`, `econml.rs`):** Stress-test identification and estimation against placebo treatments, omitted variable bias ($E$-values, Cinelli–Hazlett $RV_q / RV_{q,\alpha}$), and CATE calibration diagnostics (BLP, GATES, RATE/AUTOC).
4. **Optimal Policy Learning (`econml.rs`):** Translate doubly-robust individual reward scores $\hat{\Gamma}_i$ into interpretable, globally optimal shallow decision trees maximizing welfare $\mathbb{E}[\pi(X) \cdot (Y(1) - Y(0))]$.

---

## 2. Mathematical Derivations

### 2.1 Linear-Time Bayes-Ball on ADMGs & Complete Shpitser–Pearl `ID` (`scm.rs`)

An ADMG $G = (V, E_\to, E_\leftrightarrow)$ represents unmeasured confounding between $u$ and $v$ via a bidirected arc $u \leftrightarrow v$ (semantically $u \leftarrow L_{uv} \to v$ with unobserved $L_{uv}$).

**Exact $O(|V| + |E|)$ Bayes-Ball ($m$-separation):** Precompute $A = \mathrm{An}_G(Z)$ via reverse BFS. Maintain visited states $(u, h)$ where $h \in \{\text{tail}, \text{head}\}$ records whether the active trail entered $u$ along a tail ($u \to c$) or an arrowhead ($p \to u$ or $b \leftrightarrow u$):

- **Arrived via tail ($h = \text{tail}$):** Every continuation at $u$ is a non-collider (including $b \leftrightarrow u \to c$). If $u \notin Z$, propagate to $(p, \text{tail})$ for $p \in \mathrm{Pa}(u)$, $(c, \text{head})$ for $c \in \mathrm{Ch}(u)$, and $(b, \text{head})$ for $b \in \mathrm{Sp}(u)$.
- **Arrived via arrowhead ($h = \text{head}$):**
  - Non-collider continuation to children: if $u \notin Z$, propagate to $(c, \text{head})$ for $c \in \mathrm{Ch}(u)$.
  - Collider activation ($p \to u \leftarrow \dots$ or $b \leftrightarrow u \leftarrow \dots$): if $u \in \mathrm{An}_G(Z)$, propagate to $(p, \text{tail})$ for $p \in \mathrm{Pa}(u)$ and $(b, \text{head})$ for $b \in \mathrm{Sp}(u)$.

**Complete Shpitser–Pearl (2006) `ID(Y, X, P, G)` Algorithm:** Let $\mathcal{C}(G)$ denote the confounded components (districts)—connected components of $(V, E_\leftrightarrow)$—and let $\pi$ be a topological ordering of $G$ with predecessors $V_\pi^{(< v)}$. Maintaining the distribution scope invariant $\mathrm{scope}(P) = V(G)$:

1. If $X = \emptyset$, return $\sum_{V \setminus Y} P(V)$.
2. If $V \setminus \mathrm{An}_G(Y) \ne \emptyset$, marginalize $V \setminus \mathrm{An}_G(Y)$ from $P$ and recurse on $G[\mathrm{An}_G(Y)]$ with $X \cap \mathrm{An}_G(Y)$.
3. Let $W = (V \setminus X) \setminus \mathrm{An}_{G_{\overline{X}}}(Y)$. If $W \ne \emptyset$, recurse on `ID(Y, X \cup W, P, G)`.
4. If $|\mathcal{C}(G \setminus X)| > 1$, return $\sum_{V \setminus (Y \cup X)} \prod_{S_i \in \mathcal{C}(G \setminus X)} \mathrm{ID}(S_i, V \setminus S_i, P, G)$.
5. Let $\mathcal{C}(G \setminus X) = \{S\}$. If $\mathcal{C}(G) = \{V(G)\}$, terminate with **hedge obstruction** $(F, F') = (V(G), S)$.
6. If $S \in \mathcal{C}(G)$, return $\sum_{S \setminus Y} \prod_{v \in S} P(v \mid V_\pi^{(< v)})$.
7. Otherwise pick $S' \in \mathcal{C}(G)$ with $S \subsetneq S'$, construct the c-factor distribution $P'(S') = \prod_{v \in S'} P(v \mid V_\pi^{(< v)})$ (keeping $V \setminus S'$ fixed), and recurse on `ID(Y, X \cap S', P', G[S'])`.

When $P'$ is a derived c-factor rather than the atomic joint distribution, conditional factors $P'(v \mid \text{preds})$ evaluate symbolically as $\frac{\sum_{\mathrm{scope} \setminus (\{v\} \cup \text{preds})} P'}{\sum_{\mathrm{scope} \setminus \text{preds}} P'}$, automatically yielding closed-form ratio estimands such as the Napkin formula:

$$P(y \mid \mathrm{do}(x)) = \frac{\sum_w P(w) P(x \mid w, z) P(y \mid w, z, x)}{\sum_{w, y} P(w) P(x \mid w, z) P(y \mid w, z, x)}.$$

### 2.2 Omitted Variable Sensitivity: E-Value & Cinelli–Hazlett (2020) (`refutation.rs`)

- **VanderWeele & Ding (2017) E-Value:** Map the estimate to risk-ratio scale $\mathrm{RR} > 0$ ($\sqrt{\mathrm{OR}}$ for common OR, $(1 - 0.5^{\sqrt{\mathrm{HR}}})/(1 - 0.5^{\sqrt{1/\mathrm{HR}}})$ for common HR, $\exp(0.91 d)$ for Cohen's $d$), set $R = \max(\mathrm{RR}, 1/\mathrm{RR})$, and compute $E = R + \sqrt{R(R - 1)}$.
- **Cinelli & Hazlett (2020, *JRSS-B*):** Given $(\hat{\tau}, \mathrm{se}, \mathrm{df})$ and observed $t = \hat{\tau}/\mathrm{se}$:
  $$R^2_{Y \sim D \mid X} = \frac{t^2}{t^2 + \mathrm{df}}, \qquad f_q = q \frac{|t|}{\sqrt{\mathrm{df}}}, \qquad RV_q = \frac{1}{2}\left(\sqrt{f_q^4 + 4 f_q^2} - f_q^2\right).$$
  At equal confounder strengths $R^2_{D \sim Z \mid X} = R^2_{Y \sim Z \mid D, X} = r$, the adjusted standard error $\widehat{\mathrm{SE}}_{\text{adj}} = \mathrm{se}\sqrt{\mathrm{df}/(\mathrm{df}-1)}$ is invariant to $r$, giving exact $RV_{q,\alpha}$ from $f_{q,\alpha} = \max\bigl(0,\; f_q - t_{\mathrm{df}-1, 1-\alpha/2}/\sqrt{\mathrm{df}-1}\bigr)$. For general $(R^2_{D \sim Z \mid X}, R^2_{Y \sim Z \mid D, X})$:
  $$|\widehat{\text{bias}}| = \mathrm{se}\sqrt{\mathrm{df}}\sqrt{\frac{R^2_{Y \sim Z \mid D, X} R^2_{D \sim Z \mid X}}{1 - R^2_{D \sim Z \mid X}}}, \qquad \widehat{\mathrm{SE}}_{\text{adj}} = \mathrm{se}\sqrt{\frac{1 - R^2_{Y \sim Z \mid D, X}}{1 - R^2_{D \sim Z \mid X}} \frac{\mathrm{df}}{\mathrm{df} - 1}}.$$
  Theorem 2 covariate benchmarking bounds an unobserved confounder $Z$ ($k_D, k_Y$ times as strong as observed $X_j$) via $R^2_{D \sim Z \mid X} = k_D R^2_{D \sim X_j \mid X_{-j}} / (1 - R^2_{D \sim X_j \mid X_{-j}})$ and collider-induced partial correlation $\rho = \sqrt{k_D R^4_{D \sim X_j \mid X_{-j}} / [(1 - k_D R^2_{D \sim X_j \mid X_{-j}})(1 - R^2_{D \sim X_j \mid X_{-j}})]}$ yielding $R^2_{Y \sim Z \mid D, X} \le \left(\frac{\sqrt{k_Y} + \rho}{\sqrt{1 - \rho^2}}\right)^2 \frac{R^2_{Y \sim X_j \mid D, X_{-j}}}{1 - R^2_{Y \sim X_j \mid D, X_{-j}}}$.

### 2.3 Matching, Overlap Trimming, AIPW & TMLE (`classical.rs`)

- **Crump et al. (2009) Optimal Trimming:** Let $g_i = [e_i (1 - e_i)]^{-1}$. The asymptotic variance of weighted ATE is minimized on $e_i \in [\alpha^*, 1 - \alpha^*]$ where $\gamma^* = [\alpha^*(1-\alpha^*)]^{-1}$ satisfies the empirical fixed point $\gamma^* = 2\,\mathbb{E}[g_i \mid g_i \le \gamma^*]$.
- **Abadie–Imbens (2006, 2011) Matching:** Bias-corrected counterfactual imputation adjusts matched outcomes by $\hat{\mu}_a(X_i) - \hat{\mu}_a(X_j)$, eliminating $O(N^{-1/p})$ matching discrepancy bias. Conditional variance $\hat{\sigma}_i^2 = \frac{L}{L+1}(Y_i - \frac{1}{L}\sum_{\ell \in \mathcal{L}_L(i)} Y_\ell)^2$ is estimated via nearest-$L$ same-arm matches, giving exact variance:
  $$\widehat{V}_{\text{ATE}} = \frac{1}{N^2}\sum_{i=1}^N \left[(\hat{\tau}_i - \hat{\tau}_{\text{ATE}})^2 + \left(K_M(i)^2 + \frac{2M - 1}{M} K_M(i)\right)\hat{\sigma}_i^2\right].$$
- **TMLE (van der Laan & Rubin 2006):** Outcomes are scaled affinely to $Y_i^* = (Y_i - y_{\min}) / (y_{\max} - y_{\min}) \in [0, 1]$. Given initial regressions $\hat{Q}^0(a, X_i)$ and clever covariates $H_1(X_i) = 1/\hat{g}(X_i)$, $H_0(X_i) = -1/(1 - \hat{g}(X_i))$ (with ATT analogue $H_1 = 1/\hat{p}$, $H_0 = -\hat{g}/[\hat{p}(1-\hat{g})]$), safeguarded 1D Newton-Raphson maximizes the strictly concave quasi-binomial log-likelihood $\ell(\epsilon) = \sum_i [Y_i^* \eta_i(\epsilon) - \mathrm{softplus}(\eta_i(\epsilon))]$ with $\eta_i(\epsilon) = \operatorname{logit}\hat{Q}^0(D_i, X_i) + \epsilon H(D_i, X_i)$. Targeted predictions $\hat{\mu}_a^*(X_i) = y_{\min} + (y_{\max} - y_{\min})\sigma(\operatorname{logit}\hat{Q}^0(a, X_i) + \hat{\epsilon} H_a(X_i))$ satisfy the empirical EIF estimating equation to machine precision.

### 2.4 DoubleML Orthogonal Scores & Simultaneous Multiplier Bootstrap (`doubleml.rs`)

All six DoubleML models solve linear Neyman-orthogonal scores $\psi(W; \theta, \eta) = \psi_a(W; \eta)\theta + \psi_b(W; \eta)$ via $K$-fold cross-fitting:

| Model | $\psi_a(W; \eta)$ | $\psi_b(W; \eta)$ |
| :--- | :--- | :--- |
| `DmlPlr` (`PartiallingOut`) | $-V V^\top$, $V = D - \hat{m}(X)$ | $V (Y - \hat{\ell}(X))$ |
| `DmlPlr` (`IvType`) | $-V D^\top$ | $V (Y - \hat{g}(X))$ |
| `DmlPliv` | $-(Z - \hat{m}(X))(D - \hat{r}(X))$ | $(Z - \hat{m}(X))(Y - \hat{\ell}(X))$ |
| `DmlIrm` (`Ate`) | $-1$ | $\hat{g}_1 - \hat{g}_0 + \frac{D(Y - \hat{g}_1)}{\hat{m}} - \frac{(1-D)(Y - \hat{g}_0)}{1 - \hat{m}}$ |
| `DmlIrm` (`Atte`) | $-D / \hat{p}$ | $\frac{D(Y - \hat{g}_0)}{\hat{p}} - \frac{\hat{m}(1-D)(Y - \hat{g}_0)}{\hat{p}(1-\hat{m})}$ |
| `DmlIivm` (LATE) | $-\bigl[\hat{r}_1 - \hat{r}_0 + \frac{Z(D - \hat{r}_1)}{\hat{m}} - \frac{(1-Z)(D - \hat{r}_0)}{1-\hat{m}}\bigr]$ | $\hat{g}_1 - \hat{g}_0 + \frac{Z(Y - \hat{g}_1)}{\hat{m}} - \frac{(1-Z)(Y - \hat{g}_0)}{1-\hat{m}}$ |
| `DmlDid` (Panel) | $-D / \hat{p}$ | $\bigl(\frac{D}{\hat{p}} - \frac{w_0}{\bar{w}_0}\bigr)(\Delta Y - \hat{g}_0(X))$ |
| `DmlDidCs` (RCS) | $-D / \hat{p}$ | Sant'Anna–Zhao (2020) Theorem 3.4 locally efficient DR score across 4 $(D, T)$ cells |
| `DmlSsm` (MAR) | $-1$ | $\hat{g}_1 - \hat{g}_0 + \frac{D S (Y - \hat{g}_1)}{\hat{m}\hat{\pi}_1} - \frac{(1-D) S (Y - \hat{g}_0)}{(1-\hat{m})\hat{\pi}_0}$ |

Across $S > 1$ repetitions, Chernozhukov et al. (2018) Eq. 3.10 aggregates $\tilde{\theta}_k = \operatorname{median}_s \hat{\theta}_{s,k}$ and $\tilde{\sigma}_k = \sqrt{\operatorname{median}_s[\hat{\sigma}_{s,k}^2 + (\hat{\theta}_{s,k} - \tilde{\theta}_k)^2]}$. Simultaneous multiplier bootstrap draws i.i.d. multipliers $\xi_i^{(b)}$ (Normal, Rademacher, or Mammen two-point Wild) to compute $t_{b,k}^* = \frac{1}{n J_k \hat{\sigma}_k}\sum_i \xi_i^{(b)} \psi_{k,i}$, giving the exact simultaneous critical value $c_{1-\alpha} = Q_{1-\alpha}(\max_k |t_{b,k}^*|)$ and Romano–Wolf (2005) stepdown FWER-adjusted $p$-values.

### 2.5 CATE Estimation, Heterogeneity Diagnostics & Globally Optimal PolicyTree (`econml.rs`)

- **CATE Estimators:** `LinearDml` and `SparseLinearDml` project $\tilde{Y}_i$ onto $[\tilde{T}_i, \tilde{T}_i X_i^\top]$ via rank-revealing QR + sandwich covariance or `so_reg::DebiasedLasso`; `NonParamDml` and `RLearner` minimize exact Robinson R-loss $\sum_i \tilde{T}_i^2 (\tilde{Y}_i/\tilde{T}_i - \tau(X_i))^2$; `CausalForestDml` passes $(\tilde{Y}, \tilde{T})$ to honest `GrfCausalForest`; `DrLearner` regresses cross-fitted AIPW pseudo-outcomes $\hat{\Gamma}_i$ on $X_{\text{het}}$ via Linear, GRF Forest, or arbitrary NonParam models.
- **Heterogeneity Validation:**
  - `blp_test` regresses $\tilde{Y}_i = \beta_1 \tilde{T}_i + \beta_2 (\hat{\tau}_i - \bar{\tau})\tilde{T}_i + \varepsilon_i$ with HC3 SEs ($\beta_1 = \text{ATE}$, $\beta_2 = 1$ under perfect calibration).
  - `gates_test` computes quantile-sorted group DR means, top-vs-bottom contrast, and inverse-variance weighted $\chi^2_{K-1}$ omnibus Wald test.
  - `uplift_qini_autoc` computes exact cumulative uplift, Qini AUC, and Yadlowsky et al. (2024) $\widehat{\mathrm{AUTOC}} = \frac{1}{n}\sum_{j=1}^n (w_j - 1)(\hat{\Gamma}_{(j)} - \bar{\Gamma})$ with harmonic tail weights $w_j = \sum_{k=j}^n k^{-1}$ and analytical influence-function SE.
- **Exact Global PolicyTree DP (Athey & Wager 2021):** Features are pre-binned into column-major `u16` bins across exact unique midpoints (or quantile midpoints). Depth-1 optimization evaluates all splits in $O(p(|I| + B))$ histogram prefix scans without sorting. Depth-2 and depth-3 optimization perform exact recursive dynamic programming with Rayon parallelism at the root and exact optimistic upper-bound pruning $\mathrm{UB}(I) = \sum_{i \in I} \max(\hat{\Gamma}_i, 0)$, guaranteeing the globally optimal shallow tree over the threshold grid.

---

## 3. Complexity & Memory Profile

| Component | Time Complexity | Memory Profile | Parallelism |
| :--- | :--- | :--- | :--- |
| Bayes-Ball `is_d_separated` | $O(\lvert V \rvert + \lvert E \rvert)$ | $O(\lvert V \rvert)$ | Sequential |
| Shpitser–Pearl `ID` | Polynomial in $\lvert V \rvert$ per c-component split | $O(\lvert V \rvert^2)$ | Sequential |
| Refuters ($B$ sims) | $O(B \cdot T_{\text{est}})$ | $O(B + n p)$ | Rayon `par_iter` over draws |
| Matching (Mahalanobis + AI SE) | $O(n^2 p^2)$ | $O(n p + p^2)$ | Rayon `par_iter` over units |
| DoubleML ($S$ reps, $K$ folds) | $O(S \cdot K \cdot T_{\text{nuisance}})$ | $O(n p)$ | Rayon `par_iter` over folds |
| Multiplier Bootstrap ($B, K, n$) | $O(B \cdot K \cdot n)$ | $O(B K + K n)$ | Rayon `par_iter` over draws |
| Exact `PolicyTree` (depth $d \le 3$) | $O((p B)^{d-1} \cdot p(\lvert I \rvert + B))$ (pruned by UB) | $O(n p)$ | Rayon `par_iter` over root features |

---

## 4. Edge Cases & Degeneracies

- **Pure-class cross-fitting folds:** In rare-treatment or rare-selection subgroups (`DmlIivm`, `DmlSsm`), if a fold's masked training subset contains a single class, `cross_fit_subset_classifier` returns the clipped empirical probability rather than failing spuriously.
- **Zero-variance residuals / weak instruments:** `DmlPliv` and `DmlIivm` guard against $|\frac{1}{n}\sum \psi_a| \le 10^{-10}$ with explicit `SoError::SingularMatrix`; `NonParamDml` filters $|\tilde{T}_i| \le \text{min\_t\_tilde\_tol}$ so inverse-residual weights never explode.
- **Degenerate outcomes in TMLE:** Constant outcomes ($y_{\max} - y_{\min} \le 10^{-15}$) short-circuit cleanly to `estimate = 0.0`, `std_error = 0.0`, `converged = true` without division by zero.
- **Singular covariance in Mahalanobis matching:** Automatic ridge jitter + `CholeskySolver` with `SvdSolver::pinv` fallback ensures collinear covariates never panic or produce `NaN` distances.
