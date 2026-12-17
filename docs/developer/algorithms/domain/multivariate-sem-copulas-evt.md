# Multivariate Analysis, Structural Equation Modeling, Copulas & Extreme Value Theory

> **Crate:** `so-multivar` (built on `so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`, `so-stats`)
> **Specification:** [so-multivar.md](../../specifications/domain/so-multivar.md)
> **Status:** Implemented (Wave 5A)

---

## 1. Problem Statement & Architecture

Classical multivariate statistics, latent-variable modeling, nonlinear tail dependence, and extreme-value risk analysis share a core set of numerical primitives: thin SVD, Cholesky whitening, symmetric eigendecompositions, box-constrained quasi-Newton optimization (`L-BFGS-B`), coordinate descent, and high-precision 1D root finding / Gauss–Legendre quadrature. `so-multivar` composes these kernel primitives into five cohesive pure-Rust modules (`pca`, `sem`, `inference`, `copula`, `evt`) without C/C++ FFI or duplicated linear algebra.

---

## 2. Mathematical Derivations & Numerical Stability

### 2.1 Dimension Reduction, Profiled EFA & Oblique Rotations (`pca.rs`)

1. **Halko–Martinsson–Tropp (2011) Randomized SVD:** Given centered $X_c \in \mathbb{R}^{n \times p}$ and target rank $K$ with oversampling $s$ ($l = \min(n, p, K + s)$), draw $\Omega \sim \mathcal{N}(0, 1)^{p \times l}$ from `SoRng::seed(seed)` and form $Y = X_c \Omega$. Rather than forming $(X_c X_c^\top)^q Y$ directly (which squares singular values and destroys small components in floating-point arithmetic), every subspace iteration re-orthonormalizes via explicit Householder QR:
   $$Q_z = \operatorname{orth}(X_c^\top Q), \qquad Q \leftarrow \operatorname{orth}(X_c Q_z), \qquad B = Q^\top X_c \in \mathbb{R}^{l \times p}.$$
   An exact thin SVD $B = \tilde{U}\Sigma V^\top$ yields $U = Q\tilde{U}$ with machine-precision orthogonality.
2. **Tipping & Bishop (1999) Probabilistic PCA:** For MLE covariance $S_{\text{ML}} = \frac{1}{n} X_c^\top X_c$ with descending eigenvalues $\lambda_1 \ge \dots \ge \lambda_p$, the closed-form MLEs for latent dimension $q < p$ are:
   $$\hat{\sigma}^2 = \frac{1}{p - q} \sum_{j=q+1}^p \lambda_j, \qquad \hat{W} = U_q (\Lambda_q - \hat{\sigma}^2 I_q)_+^{1/2}.$$
   In the eigenbasis $U$, the implied covariance $\hat{C} = \hat{W}\hat{W}^\top + \hat{\sigma}^2 I_p$ shares eigenvectors with $S_{\text{ML}}$ and has eigenvalues $\tilde{\lambda}_j = \max(\lambda_j, \hat{\sigma}^2)$ ($j \le q$) and $\hat{\sigma}^2$ ($j > q$), yielding the overflow-free exact marginal log-likelihood:
   $$\ell = -\frac{n}{2}\left[p \ln(2\pi) + \sum_{j=1}^q \left(\ln \tilde{\lambda}_j + \frac{\lambda_j}{\tilde{\lambda}_j}\right) + (p - q)(\ln \hat{\sigma}^2 + 1)\right].$$
3. **Jöreskog (1967) Profiled ML Exploratory Factor Analysis:** Given correlation matrix $R$ and positive diagonal uniquenesses $\Psi = \operatorname{diag}(\psi_1, \dots, \psi_p)$, define the scaled matrix $R^*(\psi) = \Psi^{-1/2} R \Psi^{-1/2}$ with descending eigenpairs $(\theta_j, \omega_j)$. Conditional on $\psi$, the optimal loading matrix is $\Lambda(\psi) = \Psi^{1/2}\Omega_m(\Theta_m - I_m)_+^{1/2}$. Setting $\tilde{\theta}_j = \max(\theta_j, 1)$ for $j \le m$ and $\tilde{\theta}_j = 1$ for $j > m$, the profiled discrepancy and exact envelope-theorem analytical gradient reduce to:
   $$F_{\text{ML}}(\psi) = \sum_{j=1}^p \left(\frac{\theta_j}{\tilde{\theta}_j} - \ln\frac{\theta_j}{\tilde{\theta}_j} - 1\right), \qquad \frac{\partial F_{\text{ML}}}{\partial \psi_i} = \frac{1}{\psi_i} \sum_{j=1}^p \frac{\tilde{\theta}_j - \theta_j}{\tilde{\theta}_j^2} \omega_{ij}^2,$$
   minimized over Heywood-guarded box bounds $\psi \in [0.005, 1]^p$ via `so_optim::minimize_lbfgs_b`. Similarly, profiled Minimum Residual (`MinRes`) minimizes $\frac{1}{2}\sum_{j \in \text{resid}} \lambda_j(R - \Psi)^2$ with exact Hellmann–Feynman gradient $\partial f / \partial \psi_i = -\sum_{j \in \text{resid}} \lambda_j u_{ij}^2$.
4. **Oblique Rotation Invariance (`Promax` & Jennrich 2002 `Oblimin`):** Representing oblique pattern loadings as $\Lambda_{\text{pat}} = \Lambda_0 (T^{-1})^\top$ with factor correlation $\Phi = T^\top T$ (where columns of $T$ have unit $\ell_2$ norm so $\operatorname{diag}(\Phi) = \mathbf{1}$) guarantees exact covariance invariance $\Lambda_{\text{pat}} \Phi \Lambda_{\text{pat}}^\top = \Lambda_0 \Lambda_0^\top$. For Direct Quartimin ($\gamma = 0$), minimizing $f(L) = \frac{1}{4}\operatorname{tr}((L \odot L)^\top (L \odot L) (\mathbf{1}\mathbf{1}^\top - I_m))$ uses the exact Riemannian gradient $G_T = -(L^\top G_L T^{-1})^\top$ projected onto the tangent space of the oblique manifold $\mathcal{O}\mathcal{B}(m)$ with Armijo backtracking.

### 2.2 Structural Equation Modeling: RAM Engine, Analytical Gradients & Satorra–Bentler (`sem.rs`)

For $p$ observed variables (indices $0..p$) and $q$ latent variables (indices $p..p+q$, $m = p + q$), the Reticular Action Model writes directed paths (loadings `=~` and regressions `~`) into $A(\theta) \in \mathbb{R}^{m \times m}$, symmetric variances/covariances (`~~`) into $S(\theta) \in \mathbb{R}^{m \times m}$, and projects via $F = [I_p \;\; 0_{p \times q}]$:
$$B = (I_m - A)^{-1}, \qquad C = B S B^\top, \qquad \Sigma(\theta) = F C F^\top = C_{0..p, 0..p}.$$

1. **Unified Matrix-Calculus Backpropagation:** For any discrepancy function $F(\Sigma)$ with symmetric derivative $G_\Sigma = \partial F / \partial \Sigma$ — specifically $G_\Sigma = \Sigma^{-1}(\Sigma - S_{\text{obs}})\Sigma^{-1}$ for ML, $S_{\text{obs}}^{-1}(\Sigma - S_{\text{obs}})S_{\text{obs}}^{-1}$ for GLS, $\Sigma - S_{\text{obs}}$ for ULS, and elementwise $W_D$-weighted residuals for DWLS — embed $G_C = F^\top G_\Sigma F \in \mathbb{R}^{m \times m}$. Using $dB = B(dA)B$:
   $$\frac{\partial F}{\partial S} = B^\top G_C B, \qquad \frac{\partial F}{\partial A} = 2 B^\top G_C C.$$
   All $t$ gradient entries are read directly from two $m \times m$ matrix products (with factor `2.0` for off-diagonal symmetric entries $S_{rc}$), achieving $< 10^{-11}$ agreement with finite differences.
2. **Exact Analytical Jacobian, Satorra–Bentler (1994) & Modification Indices:** Each column of $\Delta = \partial \operatorname{vech}(\Sigma) / \partial \theta \in \mathbb{R}^{p^* \times t}$ is computed analytically via rank-1/rank-2 outer products of columns of $B$ and rows of $C$:
   $$\frac{\partial C}{\partial A_{rc}} = b_{\cdot r} c_{c\cdot} + (b_{\cdot r} c_{c\cdot})^\top, \qquad \frac{\partial C}{\partial S_{rr}} = b_{\cdot r} b_{\cdot r}^\top, \qquad \frac{\partial C}{\partial S_{rc}} = b_{\cdot r} b_{\cdot c}^\top + b_{\cdot c} b_{\cdot r}^\top.$$
   Let $V = \frac{1}{2} D_p^\top (\Sigma^{-1} \otimes \Sigma^{-1}) D_p$ be the normal-theory weight matrix (satisfying $V\Gamma = I_{p^*}$ under multivariate normality, where $\Gamma = \operatorname{Cov}(\operatorname{vech}((x_i - \bar{x})(x_i - \bar{x})^\top))$ is the empirical fourth-moment covariance from raw data). With residual projection $U = V - V \Delta (\Delta^\top V \Delta)^{-1} \Delta^\top V$:
   $$c_{\text{SB}} = \frac{\operatorname{tr}(U\Gamma)}{\text{df}}, \qquad T_{\text{SB}} = \frac{\chi^2}{c_{\text{SB}}}, \qquad \widehat{\operatorname{Cov}}_{\text{SB}}(\hat{\theta}) = \frac{1}{N - 1} (\Delta^\top V \Delta)^{-1} (\Delta^\top V \Gamma V \Delta) (\Delta^\top V \Delta)^{-1}.$$
   For any omitted fixed-zero parameter $\eta$ with score $g_\eta = \partial F_{\text{ML}} / \partial \eta$ and Jacobian column $\delta_\eta$, the Schur-complement conditional information $I_{\eta|\theta} = \delta_\eta^\top V \delta_\eta - (\Delta^\top V \delta_\eta)^\top (\Delta^\top V \Delta)^{-1} (\Delta^\top V \delta_\eta)$ yields the exact 1-df Lagrange Multiplier Modification Index $\text{MI}_\eta = \frac{(N-1) g_\eta^2}{4 I_{\eta|\theta}}$ and Expected Parameter Change $\text{EPC}_\eta = -\frac{g_\eta}{2 I_{\eta|\theta}}$.
3. **Exact 90% RMSEA CI:** Inverts $F_{\chi^2_{\text{df}}(\lambda)}(\chi^2) = 0.95$ and $0.05$ for the lower and upper noncentrality parameters $(\lambda_L, \lambda_U)$ using `so_special::nchisq_cdf` and `so_optim::brent_root`, returning $\sqrt{\lambda / (\text{df}(N - 1))}$.

### 2.3 Multivariate Inference, GMM & High-Dimensional Precision (`inference.rs`)

1. **Symmetric Cholesky-Whitened MANOVA:** Rather than forming the non-symmetric matrix $E^{-1} H$, we factor SPD $E = L_E L_E^\top$ and eigendecompose the symmetric PSD matrix $M = L_E^{-1} H L_E^{-\top}$, guaranteeing real non-negative eigenvalues $\lambda_1 \ge \dots \ge \lambda_p \ge 0$ for Pillai, Wilks, Hotelling–Lawley, and Roy statistics.
2. **Exact $O(np^2)$ Ledoit–Wolf, Dual $O(T^2 N)$ Low-Rank, OAS & Canonical Isotropy Limit:** Using $\sum_{k=1}^n \|x_{c,k} x_{c,k}^\top - S\|_F^2 = \sum_{k=1}^n \|x_{c,k}\|_2^4 - n \|S\|_F^2$, `ledoit_wolf_cov` avoids allocating $n \times p^2$ intermediate buffers while matching the asymptotic optimal shrinkage intensity to machine precision; `ledoit_wolf_cov_low_rank` evaluates the exact same invariants from the $T \times T$ dual Gram matrix $K = X_c X_c^\top$ ($\operatorname{tr}(S) = \frac{1}{T}\operatorname{tr}(K)$, $\|S\|_F^2 = \frac{1}{T^2}\|K\|_F^2$, $\sum_t \|x_{c,t}\|_2^4 = \sum_t K_{tt}^2$). Whenever $p \ge 2$ and $S = \mu I_p$ ($\mu > 0$), Cauchy–Schwarz guarantees $\bar{b}_n^2 \ge \frac{p - 1}{n}\mu^2 > 0$ (and the OAS numerator approaches $(p - 1)(p + 2)\mu^2 > 0$) while $d_n^2 \to 0^+$, so both estimators have the exact continuous limit $\lim_{d_n^2 \to 0^+} \hat{\rho} = 1.0$. Reporting `shrinkage = 1.0` across `ledoit_wolf_cov`, `ledoit_wolf_cov_low_rank`, `ledoit_wolf_cov_pairwise_nan`, and `oas_cov` on $p = 1$, isotropic, and constant inputs (whereas `scikit-learn` jumps discontinuously to `0.0`) preserves $C^0$ continuity and ensures `LowRankLedoitWolfResult` emits `diag_shift = \mu > 0, factor = 0` so downstream Sherman–Morrison–Woodbury solves remain nonsingular ($\kappa = 1$).
3. **Graphical Lasso (Friedman–Hastie–Tibshirani 2008):** Solves $\min_{\Theta \succ 0} -\ln|\Theta| + \operatorname{tr}(S\Theta) + \alpha \sum_{i \ne j} |\Theta_{ij}|$ via block coordinate descent over $W = \Theta^{-1}$ with warm-started inner coordinate descent on $\frac{1}{2}\beta^\top W_{11}\beta - s_{12}^\top \beta + \alpha\|\beta\|_1$, updating $w_{12} = W_{11}\beta$ and reconstructing $\hat{\Theta}$ via $\theta_{22} = (w_{22} - w_{12}^\top \beta)^{-1}, \theta_{12} = -\theta_{22}\beta$, monitored by the exact duality gap $\operatorname{tr}(S\hat{\Theta}) + \alpha \sum_{i \ne j}|\hat{\Theta}_{ij}| - p$.

### 2.4 Elliptical, Archimedean & Vine Copulas (`copula.rs`)

1. **Log-Space Overflow-Free Archimedean Primitives:**
   - **Clayton ($\theta > 0$):** Evaluates $\ln(u^{-\theta} + v^{-\theta} - 1)$ via max-shifted log-sum-exp in $a = -\theta\ln u, b = -\theta\ln v$, eliminating overflow for large $\theta$ or extreme tails.
   - **Gumbel ($\theta \ge 1$):** Exact $h^{-1}(p \mid v)$ solves the strictly monotone equation $-A + y + (1-\theta)\ln(A/y) - \ln p = 0$ on the guaranteed bracket $[y, y - \ln p + 1]$ for $A = (x^\theta + y^\theta)^{1/\theta}$ and recovers $x = A\bigl(-\operatorname{expm1}(\theta\ln(y/A))\bigr)^{1/\theta}$ without cancellation.
   - **Frank ($\theta \ne 0$):** Uses exact radial-reflection symmetry $c(u, v; -\alpha) = c(u, 1-v; \alpha)$ and $h(u \mid v; -\alpha) = h(u \mid 1-v; \alpha)$ so all exponentials evaluate with strictly negative arguments $e^{-\alpha u} \in (0, 1]$. Analytical Kendall's $\tau$ uses 32-point Gauss–Legendre quadrature for the first Debye function $D_1(\theta)$.
   - **Joe ($\theta \ge 1$):** Evaluates analytical Kendall's $\tau$ via the closed-form digamma identity $\tau(\theta) = 2 - \frac{a(\psi(a) + \gamma)}{a - 1}$ ($a = 2/\theta$) with smooth polygamma Taylor expansion around $a = 1$ ($\theta = 2$), matching $2 - \pi^2/6$ and $2 - 2\ln 2$ to 15 digits.
   - **Gaussian CDF:** Plackett trigonometric integral $\Phi_2(x, y; \rho) = \Phi(x)\Phi(y) + \frac{1}{2\pi}\int_0^{\arcsin\rho} \exp\!\left(-\frac{x^2 - 2xy\sin\theta + y^2}{2\cos^2\theta}\right)d\theta$ with Fréchet-bound tail integration for $|\rho| > 0.925$.
2. **Unified Dißmann (2013) R-Vine / C-Vine / D-Vine Engine:** Sequential trees $T_1, \dots, T_{d-1}$ select edges by Prim's Maximum Spanning Tree on $|\hat{\tau}|$ (respecting the exact proximity condition $\{v_1, v_2\} \cap \{v'_1, v'_2\} \ne \emptyset$), star roots for C-Vine, or 2-opt maximum-weight Hamiltonian paths for D-Vine, fitting pair copulas in parallel via Rayon. Tree sequences convert into the canonical natural-order lower-triangular R-Vine matrix $M_{\text{nat}}$ (diagonal $d-1, \dots, 0$) and cumulative maximum matrix `max_matrix`, powering unified $O(d^2)$ Dißmann Algorithm 2.1 joint log-density evaluation and Algorithm 2.2 exact Rosenblatt inverse sampling.

### 2.5 Extreme Value Theory: Singularity-Free GEV/GPD & Profile Likelihood (`evt.rs`)

1. **Unified $\xi \to 0$ Cancellation-Free Factor:** Defining $s(z, \xi) = -\frac{\ln(1 + \xi z)}{\xi}$, both log-densities collapse to singularity-free expressions:
   $$\ell_{\text{GEV}} = -\ln\sigma + (1 + \xi) s - e^s, \qquad \ell_{\text{GPD}} = -\ln\sigma + (1 + \xi) s.$$
   For $|\xi z| < 10^{-4}$, five-term power series evaluate $s$ and $\partial s / \partial \xi = \frac{1}{2}z^2 - \frac{2}{3}\xi z^3 + \frac{3}{4}\xi^2 z^4 - \frac{4}{5}\xi^3 z^5$ smoothly to machine precision, yielding exact $C^\infty$ analytical gradients across Gumbel/Exponential ($\xi = 0$).
2. **PWM & Profile-Likelihood Return Levels:** GEV PWM solves $(1 - 3^{-k})/(1 - 2^{-k}) = (3 + t_3)/2$ ($k = -\xi$) to $10^{-13}$ via Brent refinement of Hosking–Wallis–Wood (1985); GPD PWM uses the exact closed form $\hat{\xi} = (a_0 - 4a_1)/(a_0 - 2a_1)$, $\hat{\sigma} = 2a_0 a_1 / (a_0 - 2a_1)$. Coles (2001) profile-likelihood GEV return-level CIs reparameterize $\mu = z_T - \sigma g(-\ln y_p, \xi)$ and solve the 2D profile MLE along $(\ln\sigma, \xi)$ before inverting Wilks' $\frac{1}{2}\chi^2_{1, 1-\alpha}$ threshold via `brent_root`.

---

## 3. Complexity & Memory Profile

| Algorithm | Time Complexity | Memory Profile | Parallelism |
| :--- | :--- | :--- | :--- |
| `Pca` / `ProbabilisticPca` | $O(n p \min(n, p))$ | $O(n p)$ | `faer` BLAS-3 SVD internals |
| `RandomizedPca` ($q$ power iters, width $l$) | $O((2q + 2) n p l + (n + p) l^2)$ | $O((n + p) l)$ | Sequential Householder QR |
| `FactorAnalysis` (ML / MinRes) | $O(I_{\text{LBFGS}} \cdot p^3)$ | $O(p^2)$ | Single-thread L-BFGS-B |
| `SemModel` (RAM ML + SB + MI) | $O(I_{\text{LBFGS}} \cdot m^3 + N (p^*)^2 + (p^*)^3)$ | $O(m^2 + (p^*)^2)$ | Single-thread L-BFGS-B |
| `GaussianMixture` ($R$ restarts, $K$ comps) | $O(R \cdot I_{\text{EM}} \cdot n K p^2)$ | $O(n K + K p^2)$ | Rayon `par_iter` over restarts |
| `graphical_lasso` | $O(I_{\text{BCD}} \cdot p^3)$ | $O(p^2)$ | Warm-started inner CD |
| `VineCopula::fit` ($d$ dims, $F$ families) | $O(d^2 \cdot F \cdot n \cdot I_{\text{Brent}})$ | $O(d^2 n)$ | Rayon `par_iter` per tree level |
| `GevFit` / `GpdFit` (MLE + Profile CI) | $O(I_{\text{LBFGS}} \cdot n)$ | $O(n)$ | Single-thread analytical L-BFGS-B |

---

## 4. Edge Cases & Degeneracies

- **Heywood cases in EFA & negative variances in SEM:** EFA enforces box bounds $\psi_i \in [0.005, 1.0]$; SEM enforces box bounds $\ge 10^{-6}$ on all free variance parameters while keeping loadings, regressions, and covariances unconstrained.
- **Non-SPD intermediate iterates:** SEM and GEV/GPD trial steps that step outside the SPD or support cone return typed `SoError` variants; `so_optim`'s Strong Wolfe / projected Armijo line search automatically treats domain errors as step-size contractions rather than aborting prematurely.
- **Near-singular empirical correlation matrices in elliptical copulas:** `GaussianCopula::fit` and `StudentTCopula::fit` project near-singular correlation matrices onto the SPD correlation cone (`min_eig = 1e-5` / `1e-4` + exact unit diagonal rescaling) via `SymEigSolver::nearest_psd`.
- **Rank-degenerate / zero-variance columns:** Standardized PCA, EFA, Hotelling $T^2$, MANOVA, Box's M, Mardia, and Henze–Zirkler explicitly validate non-zero variance / full-rank SPD error covariance and return typed `SoError::InvalidInput` or `SoError::SingularMatrix`.
- **Pickands spacing collapse & Hill non-positive tails:** `hill_estimator` rejects $X_{(k+1)} \le 0$ and `pickands_estimator` rejects collapsed spacings $X_{(k)} = X_{(2k)}$ or $X_{(2k)} = X_{(4k)}$ with explicit typed errors; Pickands asymptotic variance uses the exact continuous limit $\frac{3}{4 k (\ln 2)^4}$ as $\hat{\gamma}_P \to 0$.
