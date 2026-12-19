# Regression, Robust Inference, Mixed-Effects, Debiased Lasso & Smoothing Splines

> **Crates:** `so-reg` (built on `so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`, `so-formula`)
> **Specification:** [so-reg.md](../../specifications/domain/so-reg.md)
> **Status:** Implemented (Wave 2A)

---

## 1. Problem Statement & Notation

`so-reg` unifies nine regression and inference families around shared numerical contracts:

- Design matrix $X \in \mathbb{R}^{n \times p}$, response $y \in \mathbb{R}^n$, optional observation weights $W = \operatorname{diag}(w_i)$, optional offset $o \in \mathbb{R}^n$, and optional grouping / cluster partition $g(i) \in \{1, \dots, G\}$.
- Generalized sandwich covariance estimator $V = B M B^\top$ contracting an estimator bread $B \in \mathbb{R}^{p \times p}$ against an empirical meat $M \in \mathbb{R}^{p \times p}$ constructed from observation scores $s_i \in \mathbb{R}^p$.
- Mixed-effects random-effect design $Z_g \in \mathbb{R}^{n_g \times q}$ with lower-triangular relative covariance factor $\Lambda(\theta) \in \mathbb{R}^{q \times q}$ such that $G = \sigma^2 \Lambda \Lambda^\top$.
- Nonparametric smoothers minimizing penalized squared error or penalized GLM deviance with automatic cross-validation (LOO-CV / GCV).

---

## 2. Mathematical Derivation & Stability Analysis

### 2.1 Column-Pivoted QR Linear Estimation vs. Normal Equations

Forming normal equations $X^\top X \beta = X^\top y$ squares the 2-norm condition number $\kappa_2(X^\top X) = \kappa_2(X)^2$. On NIST StRD `Longley` (where uncentered `Year` and `GNP` produce $\kappa_2(X) \approx 4.86 \times 10^9$), normal equations exhaust IEEE-754 binary64 precision ($\kappa_2^2 \varepsilon_{\text{mach}} > 1$).

`OlsModel`, `WlsModel`, `GlsModel`, `GlsarModel`, `RlmModel`, and `GlmModel` therefore solve via rank-revealing column-pivoted Householder QR (`so_linalg::ColPivQrSolver`, detailed in [hdfe-and-decompositions.md](../kernel/hdfe-and-decompositions.md)):

$$X \Pi = Q \begin{bmatrix} R_{11} & R_{12} \\ 0 & R_{22} \end{bmatrix}, \qquad \hat{\beta}_{\Pi[0..r]} = R_{11}^{-1} (Q^\top y)_{0..r}, \qquad \hat{\beta}_{\Pi[r..p]} = 0.$$

In `OlsModel::fit` and `RollingOls`, columns are equilibrated beforehand by exact power-of-two scale factors $d_j = 2^{\lfloor \log_2 \|X_{:, j}\|_2 \rfloor}$ (0-ULP IEEE-754 exponent shifts) so extreme column-scale imbalances (e.g. $[1, 10^{16} z_1, z_2]$ on short windows $W < 4p$) never trigger false rank truncation. The generalized inverse $(X^\top X)^+ = D^{-1} \Pi \operatorname{diag}(R_{11}^{-1} R_{11}^{-\top}, 0) \Pi^\top D^{-1}$ and leverage diagonal $h_{ii} = \|Q_{i, 0..r}\|_2^2$ are computed directly from $R_{11}$ and thin $Q$ without ever materializing $X^\top X$ or the $n \times n$ hat matrix.

### 2.1a Hybrid `DirectLeanQr` + Anchored `TwoStackQr` Rolling OLS & Givens-QR Recursive LS

Normal-equation cumulative-sum and sliding Gram downdating ($G_{s+1} = G_s + x_{s+W} x_{s+W}^\top - x_s x_s^\top$) suffer irreversible post-outlier-exit cancellation ($O(\varepsilon_{\text{mach}} M^2)$ permanent noise after a magnitude-$M$ spike exits) and square $\kappa_2(X_w)$ inside active windows.

- **Hybrid `RollingOls` (`DirectLeanQr` + Anchored `TwoStackQr`):**
  - For short windows $W \le W^*(p) := \max(20, 2 p)$, `DirectLeanQr` solves each window directly on a zero-copy view `x.subrows(start, W)` using a single pre-allocated scratch buffer and column-equilibrated `ColPivQrSolver` without computing discarded per-window diagnostics.
  - For long windows $W > W^*(p)$, `TwoStackQr` maintains an Okasaki / SWAG two-stack FIFO queue of associative block summaries storing an upper-triangular $(p+1) \times (p+1)$ augmented orthogonal QR factor $\widetilde{R}_S = \bigl[\begin{smallmatrix} R_{X, S} & \tilde{z}_S \\ 0 & \rho_S \end{smallmatrix}\bigr]$, active count $n_S$, weight sum $W_S$, column constancy bounds, and overflow-safe `hypot`-combined weighted Chan–Golub–LeVeque moments. Merging $\mathcal{N}(L) \oplus \mathcal{N}(R)$ performs **zero subtraction and zero downdating**: it re-anchors constant-column offsets in $\le p$ FMAs using an outlier-shielded anchor ($|c_L| \le |c_R|$) and merges upper-triangular factors via band-aware planar Givens rotations ($\approx \frac{2}{3}(p+1)^3$ flops). Amortized cost is $O(T p^3)$ strictly independent of $W$ in $O(W p^2)$ ring space, with a certified $O(W p)$ residual check only when $\rho_w \le 64 \sqrt{n_w}\,\varepsilon_{\text{mach}}\|\tilde{y}_{\text{rel}, w}\|_2$.
  - **Second-Order Sufficiency Boundary:** Active count $n_w$, numerical rank $r_w$, $\hat\beta_w$, $\hat\sigma_w$, $R_w^2$, and homoskedastic standard errors are recoverable in $O(p^3)$ from $\widetilde{R}_w$ alone; heteroskedasticity- or autocorrelation-robust covariance matrices (HC0–HC4, HAC, CR0) are fourth-order moments of residuals and inherently require $O(W p)$ row access.
- **Orthogonal Givens-QR `RecursiveLs`:** Replaces Sherman–Morrison inverse-Gram subtraction $P_t = P_{t-1} - \frac{P_{t-1} x_t x_t^\top P_{t-1}}{1 + x_t^\top P_{t-1} x_t}$ (which squares $\kappa_2(X_{0:t})$ and can lose positive definiteness) with $O(p^2)$-per-step upper-triangular Givens-QR updates on power-of-two column-equilibrated inputs. Solving $R_{t-1}^\top u_t = x_t$ guarantees $\sqrt{f_t} = \operatorname{hypot}(1, \|u_t\|_2) \ge 1$ unconditionally in IEEE-754 arithmetic, preserving exact Brown–Durbin–Evans recursive residuals, CUSUM, and CUSUM-SQ.

### 2.2 Unified Sandwich, Multi-Way Cluster, Bell–McCaffrey CR2 & Fast Wild Bootstrap

Given bread $B$ and observation score matrix $S \in \mathbb{R}^{n \times p}$:

1. **HC0–HC4:** Scale row $i$ of $S$ by $1$ (`HC0`), $\sqrt{n / \text{df\_resid}}$ (`HC1`), $(1 - h_{ii})^{-1/2}$ (`HC2`), $(1 - h_{ii})^{-1}$ (`HC3`), or $(1 - h_{ii})^{-\delta_i / 2}$ with $\delta_i = \min(4, n h_{ii} / \sum_k h_{kk})$ (`HC4`; Cribari-Neto 2004).
2. **HAC & Andrews (1991) Automatic Bandwidth:**
   $$M_{\text{HAC}} = \Gamma_0 + \sum_{\ell = 1}^{L} k(\ell / b) (\Gamma_\ell + \Gamma_\ell^\top), \qquad \Gamma_\ell = \sum_{t = \ell}^{n - 1} s_t s_{t - \ell}^\top.$$
   When `lags == None`, AR(1) plug-in parameters $(\hat{\rho}_j, \hat{\sigma}_j^2)$ are estimated per score column (with $\hat{\rho}_j$ clamped to $[-0.97, 0.97]$), yielding Andrews (1991) optimal bandwidths:
   - Bartlett ($q=1$): $b^* = 1.1447 (\hat{\alpha}(1) n)^{1/3}$,
   - Parzen ($q=2$): $b^* = 2.6614 (\hat{\alpha}(2) n)^{1/5}$,
   - Quadratic Spectral ($q=2$): $b^* = 1.3221 (\hat{\alpha}(2) n)^{1/5}$.
3. **Cameron–Gelbach–Miller (2011) Multi-Way Clustering:** For $D$ non-nested cluster dimensions, sum over all $2^D - 1$ non-empty subsets $I \subseteq \{1, \dots, D\}$ with inclusion-exclusion sign $(-1)^{|I| - 1}$ and per-subset finite-sample correction $\frac{G_I}{G_I - 1}\frac{n - 1}{\text{df\_resid}}$. Because finite-sample inclusion-exclusion can introduce tiny negative eigenvalues, `SymEigSolver::nearest_psd(0.0)` projects $V$ onto the PSD cone when `clip_psd == true`.
4. **Bell–McCaffrey (2002) CR2 & Exact $O(G^2 p)$ Satterthwaite Degrees of Freedom:**
   With whitened $\tilde{X}_g = W_g^{1/2} X_g$ and cluster hat block $H_{gg} = \tilde{X}_g B \tilde{X}_g^\top$, form the symmetric generalized inverse square root $A_g = (I_{n_g} - H_{gg})^{+1/2}$ via `SymEigSolver` (zeroing eigenvalues $\le 10^{-10}$ per Pustejovsky & Tipton 2018). For any contrast $c \in \mathbb{R}^p$, define $q_g = A_g \tilde{X}_g (B c)$ and $r_g = \tilde{X}_g^\top q_g$. Because $I - \tilde{H}$ is symmetric idempotent, the $G \times G$ Gram matrix of quadratic-form eigenvectors simplifies without forming any $n \times n$ matrix to:
   $$P_{gh} = \delta_{gh} \|q_g\|_2^2 - r_g^\top B r_h, \qquad \nu(c) = \frac{(\operatorname{tr} P)^2}{\operatorname{tr}(P^2)}.$$
   On a balanced one-way intercept model with $G$ clusters, this reproduces $\nu = G - 1$ identically.
5. **Fast Restricted Wild Cluster Bootstrap (WCR):**
   Imposing $c^\top \tilde{\beta} = q$ via exact Lagrange update $\tilde{\beta} = \hat{\beta} - B c \frac{c^\top \hat{\beta} - q}{c^\top B c}$, precompute per-cluster sufficient statistics $d_g = X_g^\top \tilde{e}_g$, $a_g = u^\top d_g$, and $f_g = X_g^\top X_g u$ where $u = B c$. Each bootstrap replicate $b$ with cluster multipliers $v_g^{(b)}$ (Rademacher or Webb 6-point) evaluates $\delta^{*(b)} = B \sum_g v_g^{(b)} d_g$ and $t^{*(b)} = \frac{c^\top \delta^{*(b)}}{\sqrt{c_{\text{ssc}} \sum_g (v_g^{(b)} a_g - f_g^\top \delta^{*(b)})^2}}$ in $O(G p + p^2)$ time per draw (Roodman–Nielsen–MacKinnon–Webb 2019).

### 2.3 GLM QR-IRLS, Analytical AME & Globally Convex Discrete MLEs

- **GLM Marginal Effects:** For $\hat{\mu}_i = g^{-1}(\hat{\eta}_i)$, $\widehat{\text{AME}}_j = \frac{1}{n}\sum_i g'(\hat{\eta}_i) \hat{\beta}_j$ has exact Jacobian $\frac{\partial \widehat{\text{AME}}_j}{\partial \beta_k} = \frac{1}{n}\sum_i [g'(\hat{\eta}_i) \delta_{jk} + g''(\hat{\eta}_i) \hat{\beta}_j x_{ik}]$, yielding closed-form Delta-method covariance $J \hat{V}_\beta J^\top$ with zero finite-difference noise.
- **Ordered Logit/Probit:** Cutpoints $\alpha_0 < \dots < \alpha_{K-2}$ are mapped through `so_dist::Bijector::Ordered` ($\alpha_0 = z_0$, $\alpha_k = \alpha_{k-1} + e^{z_k}$) with exact suffix-sum chain-rule gradients, eliminating boundary rejections during L-BFGS.
- **Tobit (Olsen 1978 Reparameterization):** Reparameterizing $\gamma = \beta / \sigma$, $h = 1 / \sigma > 0$ makes the censored normal negative log-likelihood **globally strictly convex**. Censored tail terms use `so_special::log_ndtr` and `so_special::log_norm_sf` paired with log-space Mills ratios $\exp(-\frac{1}{2} z^2 - \frac{1}{2}\ln(2\pi) - \ln \Phi(z))$ so extreme negative indices never suffer `0 / 0`.
- **Heckman (1979) / Greene (1981):** Computes consistent $\hat{\sigma}_u^2 = \frac{1}{n_1} \text{RSS} + \hat{\beta}_\lambda^2 \bar{\delta}$ and exact heteroskedasticity- and first-stage-estimation-corrected covariance $\hat{\sigma}_u^2 (W^\top W)^{-1} \bigl[W^\top D W + \hat{\rho}^2 (W^\top \Delta Z_1) \hat{V}_\gamma (Z_1^\top \Delta W)\bigr] (W^\top W)^{-1}$.

Near the optimum of a beta regression, a Fisher scoring step can reduce
the analytic score while subtraction of large log-gamma terms rounds the
likelihood down. Accept such a step only within the rounding allowance
and with a strictly smaller score norm. For unpenalized ordered logit,
if a line search stalls, a Newton step may finish the fit within the
remaining iteration budget. Check the predicted and observed change
against rounding error and require the new score to meet the original
gradient tolerance. The methylation and housing fixtures exercise both
cases in `cargo test -p so-reg`.

For a negative-binomial hurdle fit, the gradient in log dispersion can
vanish as dispersion approaches zero. The fitted positive-count likelihood
must exceed the truncated Poisson likelihood at the same coefficients.
A tie or worse fit returns `NumericalInstability`. This is a necessary
condition for an interior maximum.

### 2.4 Bates et al. (`lme4`) Profiled REML/ML & AGQ GLMM

For group $g$ with $V_g = I_{n_g} + Z_g \Lambda \Lambda^\top Z_g^\top$, precompute $(A_g, B_g, c_g) = (Z_g^\top Z_g, Z_g^\top X_g, Z_g^\top y_g)$ once. Defining the $q \times q$ SPD matrix $M_g = I_q + \Lambda^\top A_g \Lambda = L_g L_g^\top$:

$$\ln |V_g| = \ln |M_g| = 2 \sum_{k=0}^{q-1} \ln (L_g)_{kk}, \qquad X^\top V^{-1} X = X^\top X - \sum_{g=1}^G U_g^\top U_g, \quad U_g = L_g^{-1} \Lambda^\top B_g.$$

To avoid catastrophic cancellation in $y^\top V^{-1} y - \hat{\beta}^\top X^\top V^{-1} y$, the profiled quadratic form is evaluated as $r^2(\theta) = \|y - X \hat{\beta}\|_2^2 - \sum_g \|L_g^{-1} \Lambda^\top (c_g - B_g \hat{\beta})\|_2^2$. Conditional modes follow directly via $\hat{b}_g = \Lambda M_g^{-1} \Lambda^\top (c_g - B_g \hat{\beta})$.

For one random-effect coefficient, compare the profile minimum with the
zero-variance boundary. At a positive minimum the objective can be flat to
machine precision. If the analytic score changes from negative to positive
within a relative neighborhood of radius `1e-5` clipped to the search
bracket, refine the solution by finding its root. The balanced random-intercept
test compares the variance components with the exact ANOVA solution.

For random-intercept GLMMs, each group's strictly concave posterior mode $\hat{b}_g$ and curvature $H_g = \tau^{-2} + \sum_{i \in g} w_{gi}$ are found by safeguarded 1D Newton–Raphson, and the marginal integral is evaluated in log-space via `so_special::logsumexp` over $Q$-point Adaptive Gauss–Hermite Quadrature ($b_k = \hat{b}_g + \sqrt{2} H_g^{-1/2} z_k$, collapsing identically to Laplace at $Q = 1$).

### 2.5 SVD Ridge GCV/LOOCV & Debiased Lasso ($p \ge n$)

- **Ridge:** A single thin SVD $X_c = U \Sigma V^\top$ evaluates $\hat{\beta}(\lambda)$, $\operatorname{df}(\lambda) = \sum_k \frac{\sigma_k^2}{\sigma_k^2 + \lambda} + \mathbf{1}(\text{intercept})$, exact leverages $h_{ii}(\lambda) = \frac{\mathbf{1}(\text{int})}{n} + \sum_k \frac{\sigma_k^2}{\sigma_k^2 + \lambda} U_{ik}^2$, GCV, and closed-form LOOCV across all candidate $\lambda$ in $O(n r)$ per $\lambda$.
- **Debiased Lasso (Zhang & Zhang 2014; van de Geer et al. 2014):** After centering/standardizing and fitting an initial CV-Lasso $\hat{\beta}_{\text{init}}$ with Reid–Tibshirani–Friedman noise variance $\hat{\sigma}^2 = \|r\|_2^2 / \max(1, n - \hat{s} - 1)$, $p$ parallel nodewise Lasso regressions construct $\hat{\Theta}$ via $\hat{\tau}_j^2 = \frac{1}{n} z_j^\top X_{\cdot, j}$. Then $\hat{\beta}^{\text{db}} = \hat{\beta}_{\text{init}} + \frac{1}{n}\hat{\Theta} X^\top (y - X \hat{\beta}_{\text{init}})$ is asymptotically normal with valid covariance $\frac{\hat{\sigma}^2}{n} \hat{\Theta} \hat{\Sigma} \hat{\Theta}^\top$ even when $p \ge n$.

### 2.6 Reinsch $O(n)$ Smoothing Splines & Takahashi Exact GCV Trace

Aggregating duplicate $x$ with multiplicity weights $W = \operatorname{diag}(w_i)$, the Reinsch second derivatives $\gamma \in \mathbb{R}^{m - 2}$ satisfy the pentadiagonal SPD system $(R + \lambda Q^\top W^{-1} Q) \gamma = Q^\top y$, solved in $O(m)$ time via `so_linalg::solve_banded_spd`. Because both $A = R + \lambda B$ and $B = Q^\top W^{-1} Q$ have half-bandwidth $b = 2$, Takahashi's (1973) backward recursion computes the exact main, 1st, and 2nd subdiagonals of $Z = A^{-1}$ from the pentadiagonal Cholesky factor $L$ in $O(m)$ operations, yielding exact $\operatorname{tr}(S_\lambda) = m - \lambda \operatorname{tr}(Z B)$ and exact $O(m)$ GCV optimization via `so_optim::brent_min`.

---

## 3. Complexity & Memory Profile

| Algorithm | Time Complexity | Memory Profile | Parallelism |
| :--- | :--- | :--- | :--- |
| OLS / WLS (`ColPivQrSolver`) | $O(n p^2)$ | $O(n p)$ | LinearSpan via `so-linalg` |
| Hybrid `RollingOls` (`DirectLeanQr` / `TwoStackQr`) | $O(T W p^2)$ ($W \le W^*$), $O(T p^3)$ ($W > W^*$) | $O(W p^2)$ | Sequential (zero-allocation ring) |
| Givens-QR `RecursiveLs` | $O(T p^2)$ | $O(T p + p^2)$ | Sequential |
| Multi-Way Cluster ($D$ ways) | $O(2^D (n p + G p^2) + p^3)$ | $O(G p + p^2)$ | Sequential deterministic `BTreeMap` |
| Bell–McCaffrey CR2 + Satterthwaite | $O(\sum_g n_g^3 + G^2 p + n p^2)$ | $O(\max_g n_g^2 + G p)$ | Sequential |
| Fast Wild Cluster Bootstrap ($B$ draws) | $O(n p^2 + B (G p + p^2))$ | $O(G p + B)$ | Rayon `par_iter` over `SoRng::split_streams` |
| LMM Profiled REML/ML (per eval) | $O(n p + G(q^3 + q^2 p + q p^2) + p^3)$ | $O(G(q^2 + q p) + p^2)$ | Sequential (microseconds per eval) |
| Debiased Lasso ($p$ features) | $O(p \cdot T_{\text{CV-Lasso}} + n p^2)$ | $O(n p + p^2)$ | Rayon `par_iter` over $p$ nodewise Lasso problems |
| Reinsch Smoothing Spline + GCV | $O(m \log m + K_{\text{Brent}} \cdot m)$ | $O(m)$ | Sequential ($O(m)$ banded Cholesky + Takahashi) |
| P-Spline GAM PIRLS | $O(I_{\text{PIRLS}} (n P^2 + P^3))$, $P = 1 + \sum_s K_s$ | $O(n P + P^2)$ | Sequential |

---

## 4. Edge Cases & Degeneracies

- **Rank-deficient designs:** `ColPivQrSolver` assigns `0.0` to linearly dependent columns (matching R `lm.fit`) and populates `std_error = 0.0`, `t = 0.0`, `p = 1.0`, valid degenerate `ConfInt(0, 0)`, and a footnote in `SummaryTable`.
- **Unit leverage ($h_{ii} = 1$):** `HC2`, `HC3`, and `HC4` detect $1 - h_{ii} \le 10^{-12}$ and return `SoError::NumericalInstability` rather than dividing by zero.
- **Boundary random-effect variance ($\tau^2 = 0$):** 1D `LmmModel` explicitly compares `brent_min` against exact $\theta = 0$; multi-dim `LmmModel` enforces `lower = Some(0.0)` on $\operatorname{diag}(\Lambda)$ via `minimize_lbfgs_b`.
- **Duplicate `x` in smoothing splines:** Merged within $10^{-12} \cdot \operatorname{span}(x)$ with exact multiplicity weights and within-tie RSS accounted for in GCV.
- **High-leverage & gross outliers:** `MmEstimator` runs deterministic 200-subsample Fast-S ($c_0 = 1.54764$, 50% breakdown) followed by fixed-scale Tukey Biweight ($c_1 = 4.685$, 95% Gaussian efficiency).

---

## 5. Literature & Oracle References

- Andrews, D. W. K. (1991). *Heteroskedasticity and autocorrelation consistent covariance matrix estimation.* Econometrica, 59(3), 817–858.
- Bates, D., Mächler, M., Bolker, B., & Walker, S. (2015). *Fitting linear mixed-effects models using lme4.* Journal of Statistical Software, 67(1), 1–48.
- Bell, R. M., & McCaffrey, D. F. (2002). *Bias reduction in standard errors for linear regression with multi-stage samples.* Survey Methodology, 28(2), 169–181.
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). *Robust inference with multiway clustering.* JBES, 29(2), 238–249.
- Cleveland, W. S. (1979). *Robust locally weighted regression and smoothing scatterplots.* JASA, 74(368), 829–836.
- Eilers, P. H. C., & Marx, B. D. (1996). *Flexible smoothing with B-splines and penalties.* Statistical Science, 11(2), 89–121.
- Greene, W. H. (1981). *Sample selection bias as a specification error: Comment.* Econometrica, 49(3), 795–798.
- Liang, K.-Y., & Zeger, S. L. (1986). *Longitudinal data analysis using generalized linear models.* Biometrika, 73(1), 13–22.
- Olsen, R. J. (1978). *Note on the uniqueness of the maximum likelihood estimator for the Tobit model.* Econometrica, 46(5), 1211–1215.
- Powell, J. L. (1991). *Estimation of monotonic regression models under quantile restrictions.* Nonparametric and Semiparametric Methods in Econometrics and Statistics.
- Reinsch, C. H. (1967). *Smoothing by spline functions.* Numerische Mathematik, 10, 177–183; Hutchinson, M. F., & de Hoog, F. R. (1985). *Smoothing noisy data with spline functions.* Numerische Mathematik, 47, 99–106.
- Roodman, D., Nielsen, M. Ø., MacKinnon, J. G., & Webb, M. D. (2019). *Fast and wild: Bootstrap inference in Stata using boottest.* The Stata Journal, 19(1), 4–60.
- van de Geer, S., Bühlmann, P., Ritov, Y., & Dezeure, R. (2014). *On asymptotically optimal confidence regions and tests for high-dimensional models.* Annals of Statistics, 42(3), 1166–1202.
- Zhang, C.-H., & Zhang, S. S. (2014). *Confidence intervals for low dimensional parameters in high dimensional linear models.* JRSS-B, 76(1), 217–242.

---

[Algorithm Design Notes](../README.md) &bull; [Verification & Oracles](../../architecture/verification-and-oracles.md) &bull; [so-optim Solvers](../kernel/optimization-solvers.md)
