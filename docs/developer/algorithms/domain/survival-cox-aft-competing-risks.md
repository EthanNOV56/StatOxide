# Survival Analysis: Non-Parametric Estimators, Cox PH, Parametric AFT, Royston–Parmar Splines & Competing Risks

> **Crates:** `so-survival` (built on `so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`, `so-formula`)
> **Specification:** [so-survival.md](../../specifications/domain/so-survival.md)
> **Status:** Implemented (Wave 5A)

---

## 1. Problem Statement & Notation

Right-censored survival observations consist of pairs $(T_i, \delta_i)$ where $T_i = \min(T_i^*, C_i) \ge 0$ is the observed follow-up time, $\delta_i = \mathbb{I}(T_i^* \le C_i) \in \{0, 1\}$ is the event indicator, and $x_i \in \mathbb{R}^p$ is a covariate vector. Extensions handled in `so-survival` include:

- **Counting-process (Andersen–Gill) time-varying covariates:** Intervals $(\text{start}_i, \text{stop}_i]$ with $\text{start}_i < \text{stop}_i$, event indicator $\delta_i$, optional subject cluster ID, and piecewise-constant covariate vector $x_i$.
- **Arbitrary censoring (parametric AFT):** Lifetime intervals $[L_i, U_i]$ unifying exact ($L_i = U_i > 0$), right-censored ($U_i = +\infty$), left-censored ($L_i = 0, U_i < \infty$), and interval-censored ($0 < L_i < U_i < \infty$) observations.
- **Competing risks:** Event type $\epsilon_i \in \{0, 1, \dots, K\}$ where `0` denotes right-censoring and $k \ge 1$ denotes failure from cause $k$.

At ties between failures and censoring at the same timestamp $t_j$, failures occur instantaneously before censoring (matching R `survival` and `lifelines`), so censored observations at $t_j$ remain in the risk set $R(t_j) = \{i : T_i \ge t_j\}$.

---

## 2. Mathematical Derivations & Numerical Stability

### 2.1 Kaplan–Meier, Greenwood RMST Variance, Nelson–Aalen & Fleming–Harrington

At sorted unique times $t_1 < \dots < t_m$ with weighted risk-set mass $n_j = \sum_{T_i \ge t_j} w_i$ (accumulated via reverse `NeumaierSum`) and event mass $d_j = \sum_{T_i = t_j, \delta_i = 1} w_i$:

- **Product-limit survival & Greenwood variance:**
  $$\ln \hat{S}(t_j) = \sum_{k \le j} \ln\!\left(1 - \frac{d_k}{n_k}\right), \qquad G_j = \sum_{k \le j,\, d_k < n_k} \frac{d_k}{n_k (n_k - d_k)}, \qquad \widehat{\operatorname{Var}}(\hat{S}(t_j)) = \hat{S}(t_j)^2 G_j.$$
  Using `ln_1p(-d_k / n_k)` avoids precision loss when $d_k \ll n_k$, and explicit tracking of $d_k = n_k$ yields exact $\hat{S}(t_j) = 0$ with zero variance.
- **Complementary log-log CI:** Applying the delta method to $g(S) = \ln(-\ln S)$ yields $\mathrm{SE}_{\mathrm{ll}} = \sqrt{G_j} / |\ln \hat{S}(t_j)|$ and bounds
  $$\bigl[L_j, U_j\bigr] = \left[\exp\!\bigl((\ln \hat{S}_j) e^{+z \mathrm{SE}_{\mathrm{ll}}}\bigr),\; \exp\!\bigl((\ln \hat{S}_j) e^{-z \mathrm{SE}_{\mathrm{ll}}}\bigr)\right] \subset [0, 1].$$
- **Restricted Mean Survival Time (RMST):** Integrating $\widehat{\mathrm{RMST}}(\tau) = \int_0^\tau \hat{S}(t)\,dt$ and applying $\operatorname{Cov}(\hat{S}(u), \hat{S}(v)) = \hat{S}(u)\hat{S}(v) G(\min(u, v))$ gives the exact Greenwood RMST variance via suffix areas $A_j = \int_{t_j}^\tau \hat{S}(u)\,du$:
  $$\widehat{\operatorname{Var}}\!\bigl(\widehat{\mathrm{RMST}}(\tau)\bigr) = \sum_{t_j < \tau,\, d_j > 0,\, n_j > d_j} A_j^2 \frac{d_j}{n_j (n_j - d_j)}.$$
- **Tie-adjusted Fleming–Harrington:** For $m_j$ tied event records at $t_j$ with mean event weight $\bar{w}_j = d_j / m_j$, the cancellation-free denominator $(n_j - d_j) + \frac{m_j - l}{m_j} d_j$ yields
  $$\Delta \hat{H}_{\mathrm{FH}}(t_j) = \sum_{l=0}^{m_j - 1} \frac{\bar{w}_j}{(n_j - d_j) + \frac{m_j - l}{m_j} d_j},$$
  reducing identically to $\sum_{l=0}^{d_j - 1} \frac{1}{n_j - l}$ (R `survfit(type = "fh")`) for unweighted data and identically to Nelson–Aalen when untied.

### 2.2 Stratified $K$-Sample Weighted Log-Rank Tests

Within each stratum $s$ at event time $t_j$ with group risk counts $n_{jg}$, group events $d_{jg}$, total risk $n_j = \sum_g n_{jg}$, and total events $d_j = \sum_g d_{jg}$, define expected events $e_{jg} = d_j n_{jg} / n_j$ and weight $w_j \in \{1,\; n_j,\; \sqrt{n_j},\; \tilde{S}_{\mathrm{Peto}}(t_j),\; \hat{S}(t_j^-)^\rho (1 - \hat{S}(t_j^-))^\gamma\}$. Summing across strata yields the score $U_g = \sum_{s,j} w_{sj}(d_{sjg} - e_{sjg})$ and exact hypergeometric covariance:

$$V_{gh} = \sum_{s,j,\, n_{sj} > 1} w_{sj}^2 \frac{d_{sj}(n_{sj} - d_{sj})}{n_{sj} - 1} \frac{n_{sjg}}{n_{sj}} \left(\delta_{gh} - \frac{n_{sjh}}{n_{sj}}\right).$$

Dropping one linearly redundant group yields the $(K-1) \times (K-1)$ submatrix $V_{\mathrm{sub}}$ and omnibus statistic $\chi^2 = U_{\mathrm{sub}}^\top V_{\mathrm{sub}}^+ U_{\mathrm{sub}} \sim \chi^2_{\mathrm{rank}(V_{\mathrm{sub}})}$.

### 2.3 Cox PH: Efron Cancellation-Free Sums, Log-Space Exact Ties, Proximal Newton & Grambsch–Therneau

Covariates are centered internally as $\tilde{x}_i = x_i - \bar{x}$ (invariantly absorbed into the baseline hazard), and stratum linear predictors are shifted by $\eta_{\max, s} = \max_{i \in s} \eta_i$ to eliminate $\exp(\eta_i)$ overflow.

- **Cancellation-free Efron ties:** Separating strictly-after-event risk mass $S_{\mathrm{after}}^{(r)}$ from tied-event mass $D^{(r)}$ rewrites each sub-step denominator as $A_l = S_{\mathrm{after}}^{(0)} + \frac{m_j - l}{m_j} D^{(0)} > 0$, eliminating subtraction cancellation when $D_j = R_j$ at the final risk set.
- **Overflow-free Kalbfleisch–Prentice `Exact` ties:** For $d = |D_j| \ge 2$ tied failures out of risk set $R_j$, the conditional logistic denominator is the $d$-th elementary symmetric polynomial $e_d(\{e^{\tilde{\eta}_k}\}_{k \in R_j})$. Adding risk-set member $k$ updates the DP states $(\ln Z_m, \mu_m, \Sigma_m)$ via a two-component mixture with probability $q = \exp(\tilde{\eta}_k + \ln Z_{m-1} - \ln Z_m^{\mathrm{new}}) \in [0, 1]$ and $\delta = (\mu_{m-1} + \tilde{x}_k) - \mu_m$:
  $$\ln Z_m^{\mathrm{new}} = \operatorname{logaddexp}(\ln Z_m, \tilde{\eta}_k + \ln Z_{m-1}),$$
  $$\mu_m^{\mathrm{new}} = \mu_m + q \delta, \qquad \Sigma_m^{\mathrm{new}} = (1 - q)\Sigma_m + q \Sigma_{m-1} + q(1 - q)\delta\delta^\top.$$
  This guarantees overflow-free log-probabilities, exact first and second derivatives, and positive-semidefinite observed information $\Sigma_d \succeq 0$ at every step.
- **Exact $L_1$ / $L_2$ Proximal Newton:** For $\lambda_1 = \lambda \alpha_{\ell_1} > 0$, each outer step forms the local quadratic approximation with Hessian $H_s = I(\beta^{(k)}) + \lambda_2 I_p$, solves the $p$-dimensional convex Lasso subproblem via cyclic coordinate-descent soft-thresholding, and executes safeguarded step-halving line search on $\ell(\beta) - \frac{\lambda_2}{2}\|\beta\|_2^2 - \lambda_1 \|\beta\|_1$.
- **Exact $O(n p)$ Score Residuals, Lin–Wei Sandwich & Grambsch–Therneau Test:** Prefix sums $H_{\mathrm{cum}}(t) = \sum_{t_j \le t} \Delta \hat{H}_0(t_j)$ and $M_{\mathrm{cum}}(t) = \sum_{t_j \le t} \Delta \hat{H}_0(t_j)\bar{x}_j$ evaluate exact Breslow and Efron score residuals $R_i^{\mathrm{score}}$ in $O(n p)$ time satisfying $\sum_i w_i R_i^{\mathrm{score}} = 0$ and $\sum_i w_i M_i = 0$. Cluster-summed score vectors $u_g = \sum_{i \in g} w_i R_i^{\mathrm{score}}$ yield the Lin–Wei sandwich variance $I^{-1}(\sum_g u_g u_g^\top)I^{-1}$. Grambsch–Therneau (1994) tests regress centered transformed event times $\tilde{g}_k = g(t_k) - \bar{g}$ against Schoenfeld residuals $s_k$ via $u = \sum_k \tilde{g}_k s_k$, $G = \sum_k \tilde{g}_k^2$, global statistic $T = \frac{d}{G} u^\top I^{-1} u \sim \chi^2_p$, and per-covariate statistics $T_j = \frac{d}{G} \frac{(I^{-1} u)_j^2}{(I^{-1})_{jj}} \sim \chi^2_1$.
- **Andersen–Gill Counting-Process Sweep:** Maintains descending `stop`-entry and `start`-exit pointers for $R(t_j) = \{i : \text{start}_i < t_j \le \text{stop}_i\}$, rebuilding running sums from the active set whenever a removed observation exceeds $25\%$ of $S^{(0)}$ to prevent floating-point drift, and computes interval score residuals in $O((n+m)\log m)$ via prefix-sum differences $H_{\mathrm{cum}}(\text{stop}_i) - H_{\mathrm{cum}}(\text{start}_i)$.

### 2.4 Parametric AFT (Prentice Generalized Gamma) & Royston–Parmar Natural Splines

For location-scale AFT models $\ln T_i = \mu_i + \sigma \varepsilon_i$ with $\psi = \ln \sigma$ and $z_i = (\ln t_i - \mu_i)/\sigma$, all exact, right-, left-, and interval-censored likelihoods and analytic derivatives evaluate stably in log-space (`log_ndtr`, `log_norm_sf`, Laplace continued-fraction Mills ratios for $|z| > 25$, `softplus`, and `logsubexp`).

For **Prentice (1974) Generalized Gamma** with unconstrained shape $q \in \mathbb{R}$ and $k = q^{-2}$:

$$\ln f_\varepsilon(z; q) = \bigl(\ln|q| + k \ln k - k - \ln\Gamma(k)\bigr) - k\bigl(e^{qz} - 1 - qz\bigr),$$

with survival $Q(k, k e^{qz})$ for $q > 0$ and $P(k, k e^{qz})$ for $q < 0$. Near $q = 0$ ($|q| < 10^{-3}$), Stirling and Taylor expansions remove the $k \to \infty$ singularity smoothly to machine precision, matching $\mathcal{N}(0, 1)$ at $q = 0$ while first-order Edgeworth continuity $z_{\mathrm{eff}} = z + \frac{q}{6}(z^2 + 2)$ preserves smooth survival evaluation across $q = 0$.

For **Royston–Parmar (2002)** models $g(S(t \mid x)) = \gamma_0 + B(\ln t)^\top \gamma + x^\top \beta$, the exact analytic first derivative $B'(u)$ of `so_formula::NaturalSplineBasis` is computed to full 15-digit precision using the exact cubic-polynomial Taylor identity on each knot span $[k_r, k_{r+1}]$:

$$B'(u) = \frac{B(u + h) - B(u)}{h} - \frac{h}{6}\bigl(2 B''(u) + B''(u + h)\bigr) \quad \text{(right-sided)},$$

$$B'(u) = \frac{B(u) - B(u - h)}{h} + \frac{h}{6}\bigl(2 B''(u) + B''(u - h)\bigr) \quad \text{(left-sided)},$$

using `eval` and `eval_second_deriv` with $h$ equal to half the larger distance to the span endpoints.

### 2.5 Competing Risks: Aalen–Johansen & Factorized $O(n p^2)$ Fine–Gray

- **Cancellation-free Aalen–Johansen variance:** Writing $R_l = (\hat{F}_k(t) - \hat{F}_k(t_l)) / (1 - d_l/n_l)$ (0 when $d_l = n_l$), $A_l = \hat{S}(t_l^-) - R_l$, $B_l = -R_l$, and $\bar{m}_l = h_{kl} A_l + h_{-k,l} B_l$, each jump contributes the manifestly non-negative 3-square multinomial variance
  $$v_l = \frac{1}{n_l}\Bigl[h_{kl}(A_l - \bar{m}_l)^2 + h_{-k,l}(B_l - \bar{m}_l)^2 + (1 - h_l)\bar{m}_l^2\Bigr] \ge 0,$$
  which is algebraically identical to Aalen (1978) and collapses identically to Greenwood's variance when $h_{-k,l} \equiv 0$.
- **Factorized Fine & Gray (1999) partial likelihood & censoring correction:** Because subdistribution IPCW weights $w_{ij} = \hat{G}(t_j^-) / \hat{G}(t_i^-)$ for prior competing events ($T_i < t_j, \epsilon_i \notin \{0, k\}$) separate into a time factor $\hat{G}(t_j^-)$ and a subject factor $1 / \hat{G}(t_i^-)$, all risk-set moments factorize cleanly as:
  $$S^{(r)}(t_j) = \underbrace{\sum_{T_i \ge t_j} e^{\tilde{\eta}_i} \tilde{x}_i^{\otimes r}}_{A^{(r)}(t_j)} \;+\; \hat{G}(t_j^-) \underbrace{\sum_{T_i < t_j,\, \epsilon_i \notin \{0, k\}} \frac{e^{\tilde{\eta}_i}}{\hat{G}(T_i^-)} \tilde{x}_i^{\otimes r}}_{B^{(r)}(t_j)}, \qquad r \in \{0, 1, 2\},$$
  reducing each Newton step from $O(n^2 p^2)$ to $O(n p^2)$. Similarly, Fine & Gray's eq. (10) censoring-distribution adjustment $q(u) = -(Q^{(0)}(u) P^{(1)}(u) - P^{(0)}(u) Q^{(1)}(u))$ factorizes into ascending competing-event prefix sums $P^{(0,1)}(u)$ and descending target-event suffix sums $Q^{(0,1)}(u)$, giving exact censoring-corrected sandwich SEs $I^{-1}\bigl(\sum_i (\eta_i + \psi_i)(\eta_i + \psi_i)^\top\bigr)I^{-1}$ in $O(n p^2)$ time.

### 2.6 $O(n \log n)$ Concordance & IPCW Metrics

Both `concordance_index` (Harrell) and `uno_c_index` (Uno 2011) coordinate-compress scores into sorted ranks $1, \dots, M$ and sweep descending by observed time over a 1-based Fenwick / Binary Indexed Tree. For Harrell's $C$-index at each unique time $t_m$: (1) censored observations at $t_m$ are inserted first (making tied event-vs-censored pairs permissible), (2) each event at $t_m$ queries strictly-lower, equal, and strictly-greater counts in $O(\log M)$, and (3) event observations at $t_m$ are inserted last (excluding tied event-vs-event pairs). For `uno_c_index` (Uno et al. 2011 Eq. 2.4 / R `survC1`), each event at $t_m < \tau$ queries strictly-later subjects ($T_j > t_m$, weighted by $\hat{G}(t_m^-)^{-2}$) before inserting all observations at $t_m$, matching Harrell's $C$-index identically when uncensored. `time_dependent_auc` sorts controls $T_j > t$ once and evaluates weighted case ranks via binary search in $O(n \log n)$.

---

## 3. Complexity & Memory Profile

| Algorithm | Time Complexity | Memory Profile |
| :--- | :--- | :--- |
| `KaplanMeier`, `NelsonAalen`, `FlemingHarrington`, `rmst` | $O(n \log n)$ | $O(n)$ |
| `weighted_logrank_test` ($K$ groups, $S$ strata) | $O(n \log n + m K^2 + K^3)$ | $O(n + K^2)$ |
| `CoxPhModel` (`Efron` / `Breslow`) + Residuals | $O(I_{\mathrm{NR}} (n p^2 + p^3))$ | $O(n p + p^2)$ |
| `CoxPhModel` (`Exact` ties, block size $d$) | $O(I_{\mathrm{NR}} \sum_j N_j d_j p^2)$ | $O(d_{\max} p^2 + n p)$ |
| `CoxTimeVarying` (Andersen–Gill) | $O(n \log n + I_{\mathrm{NR}} (n p^2 + p^3))$ | $O(n p + p^2)$ |
| `AftModel` & `RoystonParmarModel` | $O(I_{\mathrm{LBFGS}} n d + d^2 n + d^3)$ | $O(n d + d^2)$ |
| `AalenJohansen` CIF & Variance | $O(n \log n + m^2)$ | $O(n)$ |
| `FineGrayModel` + Censoring-Corrected Sandwich | $O(n \log n + I_{\mathrm{NR}} (n p^2 + p^3))$ | $O(n p + p^2)$ |
| `concordance_index`, `uno_c_index`, `time_dependent_auc` | $O(n \log n)$ | $O(n)$ |

---

## 4. Edge Cases & Degeneracies

- **Zero terminal survival ($d_k = n_k$):** Kaplan–Meier tracks exact zero without `0/0` in Greenwood sums, sets terminal variance to `0.0`, and RMST areas $A_k$ beyond $t_k$ are identically zero.
- **Unreached median / upper Brookmeyer–Crowley bound:** Returned cleanly as `None` rather than sentinel infinity values; horizontal plateaus at $\hat{S}(t) = 0.5$ return the exact R `survfit` midpoint.
- **Non-monotone trial steps in Royston–Parmar:** Whenever a line-search step yields $\eta'_i \le 0$ at an event time, returning `SoError::NumericalInstability` causes `so_optim::strong_wolfe_line_search` to automatically contract the bracket back into the valid strictly positive hazard domain.
- **Monotone likelihood / collinearity in Cox PH:** `solve_damped_spd` escalates Levenberg diagonal damping automatically when $I(\beta)$ becomes ill-conditioned, and step-halving bounds $|\eta_i| \le 500$ to prevent exponential overflow.
- **Zero censoring survival $\hat{G}(t) = 0$ in IPCW metrics:** Detected explicitly and reported via `SoError::InvalidInput` rather than silently dividing by zero.
