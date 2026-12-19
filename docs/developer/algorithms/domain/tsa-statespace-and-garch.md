# State-Space Filtering, SARIMAX, Johansen VECM, Markov Switching, GARCH/DCC & Hansen MCS

> **Crates:** `so-tsa` (built on `so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`, `so-reg`)
> **Specification:** [so-tsa.md](../../specifications/domain/so-tsa.md)
> **Status:** Implemented (Wave 3A)

---

## 1. Problem Statement & Notation

`so-tsa` provides unified numerical algorithms across univariate and multivariate time series:

- Univariate series $y_0, \dots, y_{T-1} \in \mathbb{R}$ and multivariate panels $Y \in \mathbb{R}^{T \times K}$ (with optional `NaN` missingness in state-space models).
- Linear Gaussian state-space systems $(Z_t, T_t, R_t, Q_t, H_t, d_t, c_t)$ with observation dimension $p$, latent state dimension $m$, and shock dimension $r$.
- Multiplicative seasonal autoregressive moving-average processes $\phi(L)\Phi(L^s)\Delta^d\Delta_s^D (y_t - X_t \beta) = \mu + \theta(L)\Theta(L^s)\varepsilon_t$.
- Vector Autoregressions $Y_t = c + \sum_{j=1}^p A_j Y_{t-j} + u_t$, structural identifications $A u_t = B \varepsilon_t$, and reduced-rank error-correction systems $\Delta Y_t = \alpha \beta^\top Y_{t-1}^* + \sum_{i=1}^{p-1} \Gamma_i \Delta Y_{t-i} + \Phi D_t + \varepsilon_t$.
- Conditional volatility recursions $\varepsilon_t = \sigma_t z_t$ with zero-mean, unit-variance innovations $z_t \sim D(\eta)$ and dynamic correlations $H_t = D_t R_t D_t$.

---

## 2. Mathematical Derivation & Stability Analysis

### 2.1 FFT Autocorrelation, Levinson–Durbin PACF & MacKinnon Response Surfaces

- **FFT Autocovariance & Cross-Correlation:** Using zero-padded radix-2 / Bluestein FFTs from `so-special` ([special-functions.md](../kernel/special-functions.md)), `acf` and `ccf` run in $O(n \log n)$ time with guaranteed positive-semidefinite Toeplitz autocovariances $\hat{\gamma}(h) = \frac{1}{n}\sum_{t=0}^{n-1-h}(x_t - \bar{x})(x_{t+h} - \bar{x})$. `pacf` solves the Yule–Walker Toeplitz systems via the $O(K^2)$ Levinson–Durbin recursion, preventing non-PSD variance collapse.
- **MacKinnon (1994, 2010) Critical Values & P-Values:** Finite-sample unit-root and Engle–Granger cointegration critical values follow the exact asymptotic expansion
  $$c(p, T) = \beta_\infty + \frac{\beta_1}{T} + \frac{\beta_2}{T^2} + \frac{\beta_3}{T^3},$$
  while left-tail approximate p-values evaluate the spliced MacKinnon (1994) probit surface $\Phi(\gamma_0 + \gamma_1 \tau + \gamma_2 \tau^2 + \gamma_3 \tau^3)$ for small and large $\tau$ regimes. During AIC/BIC lag selection in `adf_test`, all candidate lags $0 \dots p_{\max}$ are scored on a common effective sample $T - 1 - p_{\max}$ before refitting the selected lag on the full $T - 1 - \hat{p}$ sample.

### 2.2 Cleveland (1990) STL & $O(n)$ Banded Hodrick–Prescott Filtering

- **STL Alignment:** Cycle-subseries LOESS smoothers extrapolate one cycle before index `0` and one cycle after index `n - 1` to produce length $n + 2 n_p$. Applying $\text{MA}(n_p) \circ \text{MA}(n_p) \circ \text{MA}(3)$ reduces the buffer length identically to $n$ with exact phase alignment before applying low-pass LOESS of span $n_l$. Outer Tukey biweight iterations $\rho_t = (1 - (|R_t| / 6\,\mathrm{med}|R|)^2)_+^2$ isolate gross outliers cleanly. Unlike Cleveland's 1990 single-precision Fortran-77 `est()` guard (inherited by `statsmodels.tsa.seasonal.STL`, which compares local window index variance against $(0.001 (n - 1))^2$ and therefore silently degrades endpoint degree-1 low-pass LOESS to degree-0 constant at $T \ge 2598$ for `period = 12`, `low_pass = 13` where $\sigma_w = 2.5966$), `so-tsa` checks the scale-invariant relative $2 \times 2$ determinant $\det > 10^{-14} s_0 s_2$, preserving machine-precision linear-trend exactness at arbitrary $T$.
- **Hodrick–Prescott Banded Cholesky:** Minimizing $\sum (y_t - \tau_t)^2 + \lambda \sum (\Delta^2 \tau_t)^2$ yields the pentadiagonal SPD linear system $(I + \lambda D_2^\top D_2)\tau = y$ with half-bandwidth $b = 2$, solved in exact $O(n)$ time and memory via `so_linalg::solve_banded_spd` ([hdfe-and-decompositions.md](../kernel/hdfe-and-decompositions.md)), preserving linear trends to machine precision.

### 2.3 Durbin–Koopman Kalman Filter, Backward Smoother & Simulation Smoother

For each step $t = 0, \dots, T-1$, let $O_t = \{i : y_{t, i} \text{ is not NaN}\}$ with active sub-blocks $(y_t^*, Z_t^*, d_t^*, H_t^*)$:

1. **Forward Filter with Joseph Stabilization:**
   $$v_t^* = y_t^* - Z_t^* a_t - d_t^*, \qquad F_t^* = Z_t^* P_t (Z_t^*)^\top + H_t^* = L_t L_t^\top$$
   $$K_{\text{filt}, t} = P_t (Z_t^*)^\top (F_t^*)^{-1}, \qquad a_{t|t} = a_t + K_{\text{filt}, t} v_t^*$$
   $$P_{t|t} = (I_m - K_{\text{filt}, t} Z_t^*) P_t (I_m - K_{\text{filt}, t} Z_t^*)^\top + K_{\text{filt}, t} H_t^* K_{\text{filt}, t}^\top$$
   The Joseph form guarantees symmetry and positive semidefiniteness even when $H_t^* = 0$ (e.g., exact ARMA state-space representations). Stationary priors solve $P_0 = T_0 P_0 T_0^\top + R_0 Q_0 R_0^\top$ via Smith doubling (`so_linalg::solve_discrete_lyapunov`).
2. **Backward Disturbance & State Smoother ($t = T - 1 \dots 0$, initialized $r_T = 0, N_T = 0$):**
   With $K_t = T_t K_{\text{filt}, t}$ and $L_t^{\text{DK}} = T_t - K_t Z_t^*$ (or $L_t^{\text{DK}} = T_t$ if $O_t = \emptyset$):
   $$r_{t-1} = (Z_t^*)^\top (F_t^*)^{-1} v_t^* + (L_t^{\text{DK}})^\top r_t, \qquad N_{t-1} = (Z_t^*)^\top (F_t^*)^{-1} Z_t^* + (L_t^{\text{DK}})^\top N_t L_t^{\text{DK}}$$
   $$\hat{\alpha}_{t|T} = a_t + P_t r_{t-1}, \qquad V_{t|T} = P_t - P_t N_{t-1} P_t, \qquad \operatorname{Cov}(\alpha_t, \alpha_{t-1} \mid Y) = (I_m - P_t N_{t-1}) L_{t-1}^{\text{DK}} P_{t-1}.$$
   The exact lag-one smoothed covariance directly drives monotonic EM updates in `DynamicFactorModel::fit` under arbitrary missingness.
3. **Durbin–Koopman (2002) Simulation Smoother:** Draw an unconditional synthetic pair $(\alpha^+, Y^+)$ matching the observed `NaN` mask, compute $\hat{\alpha}^* = \mathbb{E}[\alpha \mid Y - Y^+]$ with zero intercepts and zero prior mean, and return $\tilde{\alpha} = \alpha^+ + \hat{\alpha}^* \sim p(\alpha_{0:T-1} \mid Y)$ exactly in two smoother passes.

### 2.4 Jones–Monahan PACF Bijection & $O(r^2)$ Harvey–Gardner SARIMAX MLE

- **Exact Stationarity / Invertibility Bijection:** Unconstrained parameters $u_k \in \mathbb{R}$ map to bounded partial autocorrelations $r_k = 0.995\, u_k / \sqrt{1 + u_k^2} \in (-0.995, 0.995)$, then through the Levinson–Durbin recursion $a_k^{(k)} = r_k$, $a_j^{(k)} = a_j^{(k-1)} - r_k a_{k-j}^{(k-1)}$, guaranteeing all polynomial roots strictly outside the unit circle (Jones 1980; Monahan 1984). MA polynomials apply the identical transform with negated coefficients.
- **$O(r^2)$ Concentrated Scalar Filter:** For expanded orders $(p^*, q^*)$ and state dimension $r = \max(p^*, q^* + 1)$, the Harvey–Gardner transition matrix $T$ has nonzeros only in column `0` and on the superdiagonal. Evaluating $(T P)_{:, 0}$ and $T P T^\top$ directly in $O(r^2)$ per step with unit shock variance concentrates out $\hat{\sigma}^2 = \frac{1}{n} \sum_t v_t^2 / f_t$ analytically, shrinking optimization dimension and eliminating non-positive variance steps.
- **Exact Integrated Forecast Variances:** Multiplying $\Phi_{\text{tot}}(L)$ by $(1 - L)^d (1 - L^s)^D$ yields integrated MA($\infty$) weights $\Psi_0 = 1, \Psi_1, \dots, \Psi_{h-1}$ so $\operatorname{Var}(y_{T+h} - \hat{y}_{T+h|T}) = \hat{\sigma}^2 \sum_{j=0}^{h-1} \Psi_j^2$ reproduces exact random-walk variance growth $h \hat{\sigma}^2$ automatically.

### 2.5 VAR Companion Eigenvalues, Blanchard–Quah SVAR & Johansen Canonical Correlations

- **Companion Stability via Francis Double-Shift QR:** General non-symmetric companion matrices $F \in \mathbb{R}^{K p \times K p}$ are reduced via Householder reflections to Upper Hessenberg form and solved with implicit Francis double-shift QR steps plus periodic Wilkinson exceptional shifts, yielding all complex eigenvalues $\lambda_i \in \mathbb{C}$ to machine precision.
- **Blanchard–Quah (1989) Long-Run Identification:** With $\Psi(1) = (I_K - \sum_{j=1}^p A_j)^{-1}$ and long-run covariance $\Omega_{\text{LR}} = \Psi(1) \hat{\Sigma} \Psi(1)^\top = C C^\top$, setting $B_0 = \Psi(1)^{-1} C$ satisfies both $B_0 B_0^\top = \hat{\Sigma}$ and lower-triangular long-run multipliers $\Psi(1) B_0 = C$.
- **Johansen (1991) Reduced-Rank Eigenproblem:** After QR residualization of $\Delta Y_t$ and $Y_{t-1}^*$ against lagged differences and unrestricted deterministics to obtain moment matrices $S_{00}, S_{01}, S_{11}$, factoring $S_{11} = L_1 L_1^\top$ transforms $|\lambda S_{11} - S_{10} S_{00}^{-1} S_{01}| = 0$ into a standard symmetric eigenproblem $M = L_1^{-1} S_{10} S_{00}^{-1} S_{01} L_1^{-\top}$. Sorting eigenvalues descending gives Trace and Max-Eigenvalue LR statistics, $S_{11}$-orthonormal eigenvectors $V = L_1^{-\top} U$, and Phillips triangular-normalized cointegrating vectors $\hat{\beta}$.

### 2.6 Hamilton–Kim Markov Switching & GARCH / QML / DCC-GARCH

- **Log-Space Hamilton–Kim Filter & Smoother:** Joint probabilities $\ln \xi_{t|t-1, j} + \ln f(y_t \mid S_t = j)$ are normalized with `so_special::logsumexp` to eliminate exponential underflow on long series. EM updates regime slopes via weighted `ColPivQrSolver` on $\sqrt{\xi_{t|T, j}} W$ and transition rows from exact Kim two-slice expectations $\xi_{t, t+1 | T}(i, j)$, optionally followed by unconstrained softmax-transition L-BFGS refinement.
- **Scale-Invariant GARCH MLE & Bollerslev–Wooldridge QML:** Observations are rescaled to unit variance before box-constrained L-BFGS-B optimization across ARCH, GARCH, GJR-GARCH, TARCH, EGARCH, APARCH, FIGARCH (BBM non-negative ARCH($\infty$) weights), and EWMA with exact unit-variance `Normal`, `StudentT`, `HansenSkewT`, and `GeneralizedError` densities from `so-dist` ([distributions-and-bijectors.md](../kernel/distributions-and-bijectors.md)). After unscaling back to natural units, `so_reg::compute_sandwich_vcov` contracts the inverted observed negative Hessian $A^{-1}$ against per-observation score matrix $G$ to yield exact Bollerslev–Wooldridge QML covariances $A^{-1}(G^\top G)A^{-1}$.
- **Engle (2002) DCC-GARCH:** Stage-2 correlation parameters $(a, b)$ are mapped via a 3-class softmax $(e^{u_1}, e^{u_2}, 1) / (1 + e^{u_1} + e^{u_2})$, enforcing $a > 0, b > 0, a + b < 1$ strictly so every $Q_t = (1 - a - b)\bar{Q} + a z_{t-1} z_{t-1}^\top + b Q_{t-1}$ and $R_t$ remains strictly positive definite.

### 2.7 Politis–Romano Stationary Bootstrap, Hansen SPA & Model Confidence Set

- **Exact Stationary Bootstrap Variance in SPA:** `spa_test` evaluates Hansen (2005) Eq. (5) kernel weights $\kappa(T, h) = \frac{T - h}{T}(1 - q)^h + \frac{h}{T}(1 - q)^{T - h}$ over FFT autocovariances in $O(M T \log T)$ and computes Lower, Consistent ($-\sqrt{2 \ln \ln T}$ threshold), and Upper recentered bootstrap statistics in a single parallel pass over `SoRng::split_streams`.
- **Single-Pass MCS Precomputation:** `model_confidence_set` computes the $B \times M$ stationary-bootstrap mean loss matrix once in parallel; all subsequent elimination rounds ($T_R$ or $T_{\max}$) operate purely on $B \times |\mathcal{M}|$ aggregates while enforcing monotone MCS p-values.

---

## 3. Complexity & Memory Profile

| Algorithm | Time Complexity | Memory Profile | Parallelism |
| :--- | :--- | :--- | :--- |
| FFT `acf` / `ccf` / `periodogram` | $O(n \log n)$ | $O(n)$ | Sequential |
| `hp_filter` (`solve_banded_spd`) | $O(n)$ | $O(n)$ | Sequential |
| `kalman_filter` / `kalman_smoother` | $O(T (m^3 + m^2 p + p^3))$ | $O(T (m^2 + p^2))$ | Sequential |
| Harvey–Gardner ARMA evaluation | $O(T r^2 + r^3)$ | $O(T + r^2)$ | Sequential |
| `VarModel` / `johansen_test` | $O(T (K p)^2 + (K p)^3)$ | $O(T K p + (K p)^2)$ | LinearSpan via `so-linalg` |
| `VarFit::oirf` bootstrap ($B$ draws) | $O(B (T K^2 p^2 + H K^3))$ | $O(B H K^2)$ | Rayon `par_iter` (`SoRng::split_streams`) |
| `GarchModel::fit` + QML sandwich | $O(I_{\text{opt}} \cdot T K_{\text{lag}} + K^2 T)$ | $O(T K)$ | Sequential (parallel Simulation/Bootstrap forecast) |
| `spa_test` / `model_confidence_set` | $O(B T M + M^2 B)$ | $O(B M + T M)$ | Rayon `par_iter` (`SoRng::split_streams`) |

---

## 4. Edge Cases & Degeneracies

- **Missing observations in state-space models:** `NaN` entries are skipped dynamically (full-step prediction when all $p$ variables are missing at time $t$), whereas `±Inf` returns `SoError::NonFiniteInput`.
- **Near-boundary variance / stationarity:** `cholesky_with_jitter` adds minimal diagonal stabilization only if an innovation covariance sits at floating-point zero; `GarchModel` enforces strict stationarity and positivity inside `compute_variance_path` and falls back to BHHH $(G^\top G)^{-1}$ if a terminal parameter lies strictly on a boundary constraint where central-difference Hessians cannot step backward.
- **Label switching in Markov switching:** Regimes are canonically sorted by ascending intercept (tie-breaking on variance) so repeated runs yield deterministic regime numbering.
- **Zero-variance or degenerate series:** `acf`, `pacf`, `ccf`, `kpss_test`, `variance_ratio_test`, `GarchModel`, and `bns_jump_test` explicitly reject constant/zero-variance series with typed `SoError::InvalidInput` rather than dividing by zero.

---

## 5. Literature & Oracle References

- Baillie, R. T., Bollerslev, T., & Mikkelsen, H. O. (1996). *Fractionally integrated generalized autoregressive conditional heteroskedasticity.* Journal of Econometrics, 74(1), 3–30.
- Barndorff-Nielsen, O. E., & Shephard, N. (2004, 2006). *Power and bipower variation with stochastic volatility and jumps* (JFEc) & *Econometrics of testing for jumps* (JFEc).
- Barndorff-Nielsen, O. E., Hansen, P. R., Lunde, A., & Shephard, N. (2008). *Designing realized kernels to measure the ex post variation of equity prices in the presence of noise.* Econometrica, 76(6), 1481–1536.
- Baxter, M., & King, R. G. (1999); Christiano, L. J., & Fitzgerald, T. J. (2003). *Measuring business cycles* (REStat) & *The band pass filter* (IER).
- Blanchard, O. J., & Quah, D. (1989). *The dynamic effects of aggregate demand and supply disturbances.* AER, 79(4), 655–673.
- Bollerslev, T. (1986); Bollerslev, T., & Wooldridge, J. M. (1992). *Generalized autoregressive conditional heteroskedasticity* (JoE) & *Quasi-maximum likelihood estimation and inference in dynamic models with time-varying covariances* (Econometric Reviews).
- Cleveland, R. B., Cleveland, W. S., McRae, J. E., & Terpenning, I. (1990). *STL: A seasonal-trend decomposition procedure based on Loess.* JOS, 6(1), 3–73.
- Durbin, J., & Koopman, S. J. (2002, 2012). *A simple and efficient simulation smoother for state space time series analysis* (Biometrika) & *Time Series Analysis by State Space Methods* (2nd ed., Oxford).
- Elliott, G., Rothenberg, T. J., & Stock, J. H. (1996). *Efficient tests for an autoregressive unit root.* Econometrica, 64(4), 813–836.
- Engle, R. F. (1982, 2002); Engle, R. F., & Granger, C. W. J. (1987). *ARCH* (Econometrica), *Dynamic conditional correlation* (JBES), and *Co-integration and error correction* (Econometrica).
- Hamilton, J. D. (1989, 1994, 2018); Kim, C.-J. (1994). *Markov regime switching* (Econometrica / JoE) & *Why you should never use the Hodrick–Prescott filter* (REStat).
- Hansen, B. E. (1994). *Autoregressive conditional density estimation.* International Economic Review, 35(3), 705–730.
- Hansen, P. R. (2005); Hansen, P. R., Lunde, A., & Nason, J. M. (2011). *A test for superior predictive ability* (JBES) & *The Model Confidence Set* (Econometrica).
- Hyndman, R. J., & Billah, B. (2003); Hyndman, R. J., & Khandakar, Y. (2008); Hyndman, R. J., Koehler, A. B., Ord, J. K., & Snyder, R. D. (2008). *Forecasting with Exponential Smoothing* (Springer).
- Johansen, S. (1991, 1995); Osterwald-Lenum, M. (1992). *Likelihood-based inference in cointegrated vector autoregressive models* (Oxford).
- Jones, R. H. (1980); Monahan, J. F. (1984). *Maximum likelihood fitting of ARMA models to time series with missing observations* (Technometrics) & *A note on enforcing stationarity in autoregressive-moving average models* (Biometrika).
- Jordà, Ò. (2005). *Estimation and inference of impulse responses by local projections.* AER, 95(1), 161–182.
- Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992); Hobijn, B., Franses, P. H., & Ooms, M. (1998). *Testing the null hypothesis of stationarity against the alternative of a unit root* (JoE).
- Lo, A. W., & MacKinlay, A. C. (1988). *Stock market prices do not follow random walks.* Review of Financial Studies, 1(1), 41–66.
- MacKinnon, J. G. (1994, 2010). *Approximate asymptotic distribution functions for unit-root and cointegration tests* (JBES) & *Critical values for cointegration tests* (Queen's WP 1227).
- Politis, D. N., & Romano, J. P. (1992, 1994). *A circular block-resampling procedure* & *The stationary bootstrap* (JASA).
- Zivot, E., & Andrews, D. W. K. (1992). *Further evidence on the great crash, the oil-price shock, and the unit-root hypothesis.* JBES, 10(3), 251–270.
