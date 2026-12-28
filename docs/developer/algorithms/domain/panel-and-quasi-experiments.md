# Panel Econometrics, Instrumental Variables & Quasi-Experiments

> **Crates:** `so-panel` (built on `so-core`, `so-linalg`, `so-dist`, `so-optim`, `so-formula`, `so-reg`)
> **Specification:** [so-panel.md](../../specifications/domain/so-panel.md)
> **Status:** Implemented (Wave 3A)

---

## 1. Problem Statement & Notation

`so-panel` implements six interconnected econometric and quasi-experimental frameworks:

- **Panel data:** Observations indexed by $(i, t)$ across entities $i \in \{1, \dots, N\}$ and time periods $t \in \{1, \dots, T\}$, with arbitrary multi-way fixed-effect partitions $g \in \{1, \dots, G\}$.
- **Instrumental variables:** Structural equation $y = X_1 \beta_1 + X_2 \beta_2 + u$ with exogenous regressors $X_1 \in \mathbb{R}^{n \times k_1}$, endogenous regressors $X_2 \in \mathbb{R}^{n \times k_2}$, and excluded instruments $Z_2 \in \mathbb{R}^{n \times l_2}$ ($l_2 \ge k_2$), optionally absorbing high-dimensional fixed effects.
- **Systems & asset pricing:** $M$ simultaneous or seemingly unrelated equations sharing $n$ observations, and $N$ test asset returns $R_{t,i}$ across $T$ periods priced by $K$ risk factors $f_t$.
- **Quasi-experiments:** Staggered treatment adoption times $G_i \in \mathcal{T} \cup \{\infty\}$, panel outcome matrices $Y \in \mathbb{R}^{N \times T}$ for synthetic counterfactuals, and running-variable discontinuities around cutoff $c$.

---

## 2. Mathematical Derivations & Numerical Stability

### 2.1 Multi-Way HDFE FWL Projection & Nested-FE Cluster DOF

For $y = X \beta + D \alpha + u$ with multi-way fixed-effect indicator matrix $D = [D_1, \dots, D_G]$ and optional analytic weights $W = \operatorname{diag}(w_i)$, Frisch–Waugh–Lovell (FWL) reduces estimation to:

$$\tilde{y} = M_D y, \qquad \tilde{X} = M_D X, \qquad \hat{\beta} = \arg\min_\beta \|\sqrt{W}(\tilde{y} - \tilde{X} \beta)\|_2,$$

where $M_D$ is evaluated by `so_linalg::HdfeSpec` (Correia 2015 iterative singleton pruning, Union–Find bipartite connected-component DOF $K_{\text{FE}} = \sum_g K_g - \text{redundant}$, and Conjugate-Gradient-accelerated symmetric alternating projections, detailed in [hdfe-and-decompositions.md](../kernel/hdfe-and-decompositions.md)). Solving the demeaned system via `ColPivQrSolver` avoids squaring $\kappa_2(\tilde{X})$.

For cluster-robust variance estimation with finite-sample correction $\frac{G_c}{G_c - 1}\frac{n - 1}{\text{df}_{\text{resid,cl}}}$, any fixed-effect dimension $g$ strictly nested inside at least one clustering dimension $c$ (every level $f \in g$ maps to a unique cluster $c(f)$) does not inflate the cluster-level estimation degrees of freedom (Correia 2015; Berge `fixest`). `FeOlsModel` tests nesting in $O(n_{\text{active}})$ directly on compact `u32` group indices from `HdfeResult` and computes non-nested absorbed DOF via `HdfeResult::absorbed_dof_for_dims` without duplicating raw FE arrays.

#### Shared-State Multi-Outcome Reuse (`PreparedFeOls` & `FeOlsModel::fit_multi`)

When estimating $K$ outcomes $Y_1, \dots, Y_K$ against the same regressor matrix $X$, fixed-effect partitions $\mathcal{F}$, and weights $W$, `FeOlsModel::prepare` constructs `PreparedFeOls` holding the prepared `HdfeResult`, demeaned $\tilde{X}$, weighted `ColPivQrSolver`, bread $(X^\top W M_D X)^+$, lazily evaluated leverage diagonal `hat_diag` (materialized only for `HC2`–`HC4`), and precomputed nested-FE cluster DOF. `FeOlsModel::fit` delegates directly to `prepare` + `fit_outcome`, while `FeOlsModel::fit_multi` streams all $K$ outcomes through one shared `HdfeResult::for_each_demeaned_slice` CG scratch buffer directly into the cached QR factorization (zero $N \times K$ temporary matrix copies), reducing CG solves from $K(p + 1)$ to $p + K$ and QR factorizations from $K$ to $1$.

Exact algebraic equivalence with independent `FeOlsModel::fit` calls requires five verified preconditions: (P1) identical non-missing row mask $S$, (P2) identical FE codes and `drop_singletons` policy, (P3) proportional positive weights $w_B = c\,w_A$ ($c > 0$) with identical zero-weight support, (P4) identical regressors $X$, and (P5) monotone tolerance $\text{tol}_{\text{cached}} \le \text{tol}_{\text{query}}$. Slicing pre-demeaned $\tilde{X}_{S_1}$ onto a strict subset $S_2 \subsetneq S_1$ is mathematically invalid because $(\tilde{X}_{S_1})_{S_2}^\top (\tilde{X}_{S_1})_{S_2} = \tilde{X}_{S_2}^\top \tilde{X}_{S_2} + \|P_{D(S_2)}(\tilde{X}_{S_1})_{S_2}\|_2^2$ strictly inflates the Gram matrix and can alter bipartite connected components and multi-round Correia singleton cascades. Accordingly, `PreparedFeOls::fit_outcome` rejects any `NaN`/`±Inf` in $Y_k$ loudly, `fit_outcome_with_config` validates (P1)–(P5) explicitly, and `FeOlsModel::fit_multi` under `MissingPolicy::Omit` restricts all inputs to the joint common-sample mask $S$ *prior* to singleton pruning and HDFE preparation.

### 2.2 Unbalanced Random Effects GLS & Hausman Specification Test

For entity $i$ with $T_i$ observations and harmonic mean $\bar{T}_h = N / \sum_{i=1}^N T_i^{-1}$, Swamy–Arora (1972) estimates variance components from Within ($M_W$) and Between ($M_B$) residuals:

$$\hat{\sigma}_u^2 = \frac{\text{RSS}_W}{n - N - K_w}, \qquad \hat{\sigma}_\alpha^2 = \max\!\left(0,\; \frac{\text{RSS}_B}{N - K_b} - \frac{\hat{\sigma}_u^2}{\bar{T}_h}\right).$$

Exact unbalanced GLS quasi-demeaning computes per-entity weights $\theta_i = 1 - \sqrt{\hat{\sigma}_u^2 / (\hat{\sigma}_u^2 + T_i \hat{\sigma}_\alpha^2)}$ and solves OLS on $(y_{it} - \theta_i \bar{y}_i,\; x_{it} - \theta_i \bar{x}_i)$ via `ColPivQrSolver`.

The Hausman (1978) statistic $H = (\hat{\beta}_{\text{FE}} - \hat{\beta}_{\text{RE}})^\top (V_{\text{FE}} - V_{\text{RE}})^+ (\hat{\beta}_{\text{FE}} - \hat{\beta}_{\text{RE}}) \sim \chi^2_r$ computes the symmetric positive-eigenvalue Moore–Penrose pseudoinverse via `SymEigSolver` (retaining eigenvalues $> 10^{-10} \lambda_{\max}$), coinciding identically with Cholesky inversion when $V_{\text{FE}} - V_{\text{RE}} \succ 0$ while remaining stable under finite-sample rank deficiency.

Diagonal equilibration preserves the inverse quadratic form when the
covariance difference is positive definite and full rank. In other cases,
compute the positive eigenspace in the original coordinates. For example,
a difference with both diagonal entries −1 and both off-diagonal entries 2
has one positive eigenvalue, 1. The contrast (2, 1) gives a statistic of
4.5 with one degree of freedom. Dropping rows with negative diagonals would
discard that direction.

### 2.3 Dynamic Panel GMM & Windmeijer (2005) Two-Step Correction

For $y_{it} = \sum_{\ell=1}^p \rho_\ell y_{i, t-\ell} + x_{it}^\top \beta + \alpha_i + \varepsilon_{it}$, first differencing removes $\alpha_i$ and introduces MA(1) correlation in $\Delta \varepsilon_{it}$. Valid lag instruments $y_{i, t-s}$ ($s \ge 2$) form block-diagonal (or Roodman 2009 collapsed) instrument matrices $Z_i^D$; Blundell–Bond System GMM appends level equations instrumented by $\Delta y_{i, t-1}$ and an explicit level intercept.

1. **1-step optimal weight:** $W_1 = \bigl(\sum_i Z_i^\top H_i Z_i\bigr)^+$ where $H_i^D$ is tridiagonal ($2$ on diagonal, $-1$ on adjacent consecutive periods) and $H_i^L = I$.
2. **2-step GMM:** $W_2 = \hat{S}_1^+ = \bigl(\sum_i Z_i^\top \hat{e}_{1,i} \hat{e}_{1,i}^\top Z_i\bigr)^+$, giving $\hat{\theta}_2 = B_2 (W^\top Z) W_2 (Z^\top y)$ with $B_2 = (W^\top Z W_2 Z^\top W)^{-1}$.
3. **Windmeijer (2005) finite-sample covariance:** To account for estimation noise in $W_2(\hat{\theta}_1)$, evaluate $\frac{\partial \hat{S}_1}{\partial \theta_j}\big|_{\hat{\theta}_1} = -\sum_i Z_i^\top (W_{i,\cdot j} \hat{e}_{1,i}^\top + \hat{e}_{1,i} W_{i,\cdot j}^\top) Z_i$, assemble column $j$ of the sensitivity matrix $D_{\cdot, j} = -B_2 (W^\top Z) W_2 \frac{\partial \hat{S}_1}{\partial \theta_j} W_2 (Z^\top \hat{e}_2)$, and compute:
   $$\widehat{V}_{\text{Windmeijer}}(\hat{\theta}_2) = B_2 + D B_2 + B_2 D^\top + D \widehat{V}_{\text{rob}}(\hat{\theta}_1) D^\top.$$
4. **Arellano–Bond AR($m$) test ($m \in \{1, 2\}$):** Evaluates $w_m = \sum_i (\hat{e}_{i,-m}^*)^\top \hat{e}_i^*$ on differenced residuals with full GMM parameter-estimation variance correction $d_0 - 2 q_m B (W^\top Z) W c_m^\top + q_m \widehat{V}(\hat{\theta}) q_m^\top$.

### 2.4 IV Estimators (2SLS, LIML, Fuller, GMM, CUE) & Weak-IV Diagnostics

Let $X = [X_1, X_2]$, $Z = [X_1, Z_2]$, and $\hat{X} = P_Z X$ obtained via `ColPivQrSolver` on $Z$.

- **LIML & Fuller($\alpha$):** Forming $Y_1 = [y, X_2]$, $W_0 = (M_{X_1} Y_1)^\top (M_{X_1} Y_1)$, and $W_1 = (M_Z Y_1)^\top (M_Z Y_1)$, whitening $S = W_1^{-1/2} W_0 W_1^{-1/2}$ via `SymEigSolver` gives the exact minimum generalized eigenvalue $\kappa_{\min} = \lambda_{\min}(S) \ge 1$. LIML sets $\kappa = \kappa_{\min}$; Fuller sets $\kappa = \kappa_{\min} - \alpha / (n - L - K_{\text{FE}})$. The $k$-class system $\bigl((1 - \kappa) X^\top X + \kappa \hat{X}^\top \hat{X}\bigr) \hat{\beta} = (1 - \kappa) X^\top y + \kappa \hat{X}^\top y$ reduces identically to 2SLS when $l_2 = k_2$ ($\kappa_{\min} = 1$).
- **IV-CUE:** Warm-started from 2-step IV-GMM, minimizes $Q(\beta) = g(\beta)^\top \hat{S}(\beta)^{-1} g(\beta)$ via `so_optim::FiniteDiffObjective` + `minimize_lbfgs`, supporting Homoskedastic, HC, HAC, Clustered, and Driscoll–Kraay moment covariances via `compute_sandwich_vcov(I_L, G, &req)`.
- **Weak-IV diagnostics:**
  - **Cragg–Donald $F$:** $\lambda_{\min}\bigl(\hat{\Sigma}_{VV}^{-1/2} (\tilde{X}_2^\top P_{\tilde{Z}_2} \tilde{X}_2) \hat{\Sigma}_{VV}^{-1/2}\bigr) / l_2$.
  - **Kleibergen–Paap robust $rk$ Wald $F$:** Projects $\hat{\Theta} = Q_{zz}^{1/2} \hat{\Pi}_2 Q_{vv}^{-1/2}$ onto the left/right orthogonal complements $(A_\perp, b_\perp)$ of its smallest singular value, forming observation scores $s_i = (A_\perp^\top Q_{zz}^{-1/2} \tilde{z}_{2,i})(b_\perp^\top Q_{vv}^{-1/2} \hat{v}_i)$ in $O(n l_2 k_2)$ time without $(l_2 k_2) \times (l_2 k_2)$ Kronecker matrices.
  - **Exact 1D Anderson–Rubin CI:** For $k_2 = 1$, homoskedastic $\text{AR}(\beta) \le F_{1-\alpha}(l_2, \text{df}_z)$ reduces to the closed-form quadratic $A \beta^2 - 2 B \beta + C \le 0$ ($A \le 0 \implies$ unbounded confidence set). Under heteroskedasticity/clustering, `brent_root_try` solves exact crossing points of $\text{AR}_{\text{rob}}(\beta) = \chi^2_{l_2, 1-\alpha}$ after checking the asymptotic tail limit $\lim_{|\beta|\to\infty} \text{AR}_{\text{rob}}(\beta) > c_\alpha$.

### 2.5 SUR, 3SLS & Two-Pass Fama–MacBeth (Shanken + GRS)

- **Cholesky-whitened SUR & 3SLS:** Factoring $\hat{\Sigma} = L L^\top$ (`CholeskySolver`) and setting $P = L^{-1}$ maps the GLS objective $(y - X\beta)^\top (\hat{\Sigma}^{-1} \otimes I_n)(y - X\beta)$ into an unweighted QR problem on $(P \otimes I_n)\operatorname{blkdiag}(X_1, \dots, X_M)$ (or $\hat{X}_m = P_Z X_m$ for 3SLS), preserving $\kappa_2(X)$.
- **Fama–MacBeth, Shanken (1992) & GRS (1989):** Pass 1 estimates asset loadings $\hat{B}$ and pricing errors $\hat{\alpha}$ via batched QR; Pass 2 estimates $\hat{\lambda}_t$ across sorted chronological periods. With $1/T$-scaled MLE covariances $(\hat{\Sigma}_{e,\text{MLE}}, \hat{\Sigma}_{f,\text{MLE}})$, the exact finite-sample GRS statistic is $F_{\text{GRS}} = \frac{T - N - K}{N} \frac{\hat{\alpha}^\top \hat{\Sigma}_{e,\text{MLE}}^{-1} \hat{\alpha}}{1 + \bar{f}^\top \hat{\Sigma}_{f,\text{MLE}}^{-1} \bar{f}} \sim F(N, T - N - K)$. The Shanken EIV correction inflates cross-sectional estimation variance by $c_{\text{Shanken}} = \hat{\lambda}_f^\top \hat{\Sigma}_f^{-1} \hat{\lambda}_f$: $\widehat{V}_{\text{Shanken}} = \frac{1}{T}\bigl((1 + c_{\text{Shanken}}) A \hat{\Sigma}_e A^\top + \tilde{\Sigma}_f\bigr)$.

### 2.6 Staggered DiD, BJS Spanning-Tree Imputation & HonestDiD LP

- **Callaway & Sant'Anna (2021) DR & Multiplier Bootstrap:** Each $(g, t)$ cell computes Sant'Anna–Zhao (2020) stabilized Hajek IPW + control-group outcome regression $\widehat{\mathrm{ATT}}_{\text{DR}}(g, t) = \frac{1}{N}\sum_i (w_1(i) - w_0(i))(\Delta Y_i - \hat{m}_0(X_i))$ together with the full asymptotic linear influence function $\psi_{i,g,t}$ (accounting for both OR and Logit propensity-score estimation uncertainty). Simultaneous uniform confidence bands draw unit-level Mammen two-point weights across Rayon-parallel `SoRng::split_streams` to compute the $(1 - \alpha)$ quantile of $\max_{g,t} |\frac{1}{N}\sum_i v_i^{(b)} \psi_{i,g,t}| / \widehat{\mathrm{SE}}_{g,t}$.
- **Borusyak–Jaravel–Spiess (2024) $O(|\Omega_0|)$ Imputation & Variance:** `HdfeSpec` demeans $y_0$ strictly on untreated observations $\Omega_0$, yielding exact fitted sums $\hat{f}_0 = \hat{\alpha}_i + \hat{\lambda}_t$. A single spanning-tree BFS per connected component recovers $(\hat{\alpha}_i, \hat{\lambda}_t)$ to machine precision and excludes treated cells crossing disconnected components. Exact untreated Theorem-3 variance weights $v_{it} = \gamma_i + \eta_t$ solve the bipartite normal equations $D_0^\top D_0 (\gamma, \eta) = (b_u, b_t)$ via matrix-free Conjugate Gradient.
- **HonestDiD (Rambachan & Roth 2023):** Translates two-sided constraints $l \le D \delta_{\text{post}} \le u$ for $\Delta^{\text{RM}}(\bar{M})$ and $\Delta^{\text{SD}}(M)$ into full-row-rank standard-form LPs solved via `so_optim::solve_lp`, and computes Imbens–Manski critical values $c_{\text{IM}}$ via `so_optim::brent_root`.

### 2.7 Synthetic Control, SDID Double Weighting & Ridge-ASCM

- **SDID (Arkhangelsky et al. 2021):** Noise-calibrated regularization sets $\zeta_\omega = (N_{\text{tr}} T_{\text{post}})^{1/4} \hat{\sigma}_\Delta$ and $\zeta_\lambda = 10^{-6} \hat{\sigma}_\Delta$ from control pre-treatment first differences. Eliminating unconstrained intercepts $\omega_0, \lambda_0$ by time-demeaning and unit-demeaning yields two strictly convex simplex QPs solved via `so_optim::solve_qp`, producing the exact double-difference contrast $\hat{\tau}^{\text{sdid}} = (\bar{Y}_{\text{tr},\text{post}} - \bar{Y}_{\text{tr},\text{pre}}^\lambda) - (\bar{Y}_{\text{co},\text{post}}^\omega - \bar{Y}_{\text{co},\text{pre}}^{\omega,\lambda})$.
- **Ridge-ASCM (Ben-Michael et al. 2021):** Augments simplex SCM weights by $\hat{\omega}^{\text{ascm}} = \hat{\omega}^{\text{scm}} + \tilde{X}_0 (\tilde{X}_0^\top \tilde{X}_0 + \lambda I)^{-1} r_{\text{pre}}$, where $\mathbf{1}^\top \tilde{X}_0 = 0$ preserves $\sum_j \hat{\omega}_j^{\text{ascm}} = 1$ while eliminating pre-treatment imbalance.

### 2.8 CCT Robust Bias-Corrected RDD & CJM Density Test

- **Scale-normalized CCT linear smoother:** Using $u_i = (R_i - c)/h$, $v_i = (R_i - c)/b$, and $\rho = h / b$, the order-$p$ main smoother and order-$q$ bias-corrected smoother satisfy $\hat{\mu}_s^{\text{bc}} = \sum_{i \in s} \ell_{s,i}^{\text{bc}} Y_i$ with exact finite-sample weights:
  $$\ell_{s,i}^{\text{bc}} = w_{h,i} \bigl(e_0^\top \hat{\Gamma}_{p,s}^{-1} u_{p,i}\bigr) - \rho^{p+1}\bigl(e_0^\top \hat{\Gamma}_{p,s}^{-1} \hat{\vartheta}_{p,s}\bigr) w_{b,i} \bigl(e_{p+1}^\top \hat{\Gamma}_{q,s}^{-1} v_{q,i}\bigr).$$
  Paired with same-side $J$-nearest-neighbor variance estimates $\hat{\sigma}_{s,i}^2 = \frac{J}{J+1}(Y_i - \bar{Y}_{J(i)})^2$, $\widehat{V}_{\text{bc}, s} = \sum_{i \in s} (\ell_{s,i}^{\text{bc}})^2 \hat{\sigma}_{s,i}^2$ exactly incorporates main-estimator variance, bias-estimator variance, and their cross-covariance (and collapses to local order-$q$ regression variance when $h = b$). Fuzzy RDD applies the identical smoother weights to the linearized variable $U_i = Y_i - \hat{\tau}_{\text{fuzzy}} D_i$.
- **CJM (2020) restricted $O(n \log n)$ U-statistic variance:** Imposing exact CDF continuity $F_-(c) = F_+(c) = \hat{F}_n(c)$ (`rddensity` restricted default) and regressing mirror-symmetric increments $\hat{F}_n(x_i) - \hat{F}_n(c)$ on $[u, u^2]$ ($p = 2$) lowers the boundary variance constant from $14.03$ (unrestricted cubic) to $5.00$ while retaining $O(h^2)$ curvature accuracy. Writing $\hat{f}_+(c) - \hat{f}_-(c) = \frac{1}{n}\sum_{j=1}^n Z_j$ via exact forward prefix sums on the left and backward suffix sums on the right yields the exact CJM Theorem-1 asymptotic variance with zero $O(n^2)$ matrices and zero pre-binning.

---

## 3. Complexity & Memory Profile

| Algorithm | Time Complexity | Memory Profile | Parallelism |
| :--- | :--- | :--- | :--- |
| `FeOlsModel` / `PreparedFeOls` ($G$-way HDFE, $K$ outcomes) | $O(I_{\text{CG}} G n (p + K) + n p^2 + K n p)$ | $O(n p + G n_{\text{u32}} + \sum K_g)$ | LinearSpan via `so-linalg` |
| `DynamicPanelGmm` + Windmeijer | $O(N (m_i L k + L^2) + k L^3)$ | $O(L^2 + \sum m_i L)$ | Sequential |
| `IvModel` (2SLS/LIML/GMM/CUE) | $O(n L^2 + L^3)$ (+ L-BFGS for CUE) | $O(n L + L^2)$ | Sequential |
| `SurModel` / `ThreeSlsModel` | $O(M^2 n K + M n K^2)$ | $O(M n K + K^2)$ | LinearSpan via `so-linalg` |
| `CallawaySantAnna` + Bootstrap | $O(M_{\text{cells}} n p^2 + B N M_{\text{cells}})$ | $O(N M_{\text{cells}})$ | Rayon `par_iter` over `SoRng::split_streams` |
| `BorusyakImputation` | $O(I_{\text{CG}} \lvert \Omega_0 \rvert + \lvert \Omega_1 \rvert)$ | $O(\lvert \Omega_0 \rvert + U_0 + T_0)$ | Sequential (matrix-free CG) |
| `SyntheticControl` / `SyntheticDid` | $O(R \cdot (N^3 + T_{\text{pre}}^3))$ | $O(N T + N^2 + T_{\text{pre}}^2)$ | Rayon `par_iter` over placebo/bootstrap draws |
| `RddModel` / `rdd_density_test` | $O(n \log n + n q^2)$ | $O(n)$ | Sequential |

---

## 4. Edge Cases & Degeneracies

- **HDFE singletons & disconnected components:** `FeOlsModel` and `IvModel` prune singletons iteratively via Correia (2015); `BorusyakImputation` explicitly flags and excludes treated observations whose $(i, t)$ cross disconnected components of $\Omega_0$.
- **Boundary Random Effects variance ($\hat{\sigma}_\alpha^2 = 0$):** Clamped at `0.0` so $\theta_i = 0$ and `RandomEffectsModel` reduces continuously to Pooled OLS.
- **Unbounded weak-IV Anderson–Rubin sets:** When $A \le 0$ (homoskedastic) or $\lim_{|\beta|\to\infty} \text{AR}_{\text{rob}}(\beta) \le c_\alpha$ (robust), `anderson_rubin_ci` is `None` and `anderson_rubin_ci_unbounded` is `true` rather than returning a bogus finite interval.
- **Zero-curvature RDD & boundary ties:** IK/CCT curvature-variance regularization keeps $h_{\text{MSE}}$ finite for linear conditional expectations; `rdd_density_test` groups exact ties in both the empirical CDF and the suffix-sum influence function.
