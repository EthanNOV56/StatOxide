# Algorithm Design Note: Statistical Tests, FFT-KDE, Resampling, A/B Experimentation & Conformal Prediction

**Crates:** `so-stats` &bull; **Specification:** [so-stats.md](../../specifications/domain/so-stats.md)

This design note documents the mathematical derivations, stability formulations, exact dynamic programs, quadrature rules, complexity bounds, and edge-case handling implemented across the nine modules of `so-stats`.

---

## 1. Problem Statement & Notation

`so-stats` delivers pure-Rust statistical testing, nonparametric inference, experimentation, and uncertainty quantification over $n$ observations $x_1, \dots, x_n \in \mathbb{R}$ (and $n \times d$ feature/block matrices). Throughout, $x_{(1)} \le \dots \le x_{(n)}$ denote order statistics, $\Phi$ and $\phi$ denote the standard normal CDF and PDF, $\bar{\Phi}(z) = 1 - \Phi(z)$ denotes the cancellation-free survival function (`so_special::norm_sf`), and $\alpha \in (0, 1)$ denotes the significance or miscoverage level.

---

## 2. Mathematical Derivation & Stability Analysis

### 2.1 Hyndman–Fan Quantiles & $O(n \log n)$ Rousseeuw–Croux $S_n / Q_n$

1. **Hyndman & Fan (1996) Unified Quantile Parameterization:**
   - Discontinuous rules (`R1`, `R2`) apply relative rounding fuzz $4\varepsilon_{\mathrm{mach}} \max(np, 1)$ so exact decimal products (e.g., $n = 10, p = 0.3$) do not jump discontinuously due to 1-ULP rounding; `R3` uses IEEE-754 `round_ties_even`.
   - Continuous piecewise-linear rules (`R4`–`R9`) share plotting-position parameters $(a, b)$ yielding 1-based real index $h = (n + 1 - a - b) p + a$ clamped to $[1, n]$: `R4` $(0, 1)$, `R5` $(1/2, 1/2)$, `R6` $(0, 0)$, `R7` $(1, 1)$, `R8` $(1/3, 1/3)$, `R9` $(3/8, 3/8)$. Interpolation uses $x_{(j)} + \gamma (x_{(j+1)} - x_{(j)})$ so constant spans remain exact.
2. **$O(n \log n)$ $S_n$ Scale (`sn_scale`):**
   On sorted $y_0 \le \dots \le y_{n-1}$, for each pivot $y_i$, left distances $L_a = y_i - y_{i-1-a}$ ($0 \le a < i$) and right distances $R_b = y_{i+b} - y_i$ ($0 \le b < n - i$, including $0$ at $b = 0$) are both non-decreasing. Binary search on the partition index $a \in [\max(0, k+1-n_R), \min(k+1, n_L)]$ locates the $\lfloor n/2 \rfloor$-th smallest distance in $O(\log n)$ time per $i$, avoiding $O(n^2)$ pairwise materialization.
3. **$O(n \log n)$ / $O(1)$-Space $Q_n$ Scale (`qn_scale`):**
   We seek the $k = \binom{\lfloor n/2 \rfloor + 1}{2}$-th smallest pairwise difference $y_j - y_i$ ($i < j$). For any threshold $d$, a single $O(n)$ two-pointer scan counts $\#\{(i, j): y_j - y_i \le d\}$ while simultaneously recording exact realized matrix bounds $\max_{\le d}(y_j - y_i)$ and $\min_{> d}(y_j - y_i)$. Snapping the bisection bracket to these exact values converges in at most 53 iterations to the **bit-exact** $k$-th pairwise difference with $O(1)$ auxiliary memory.

### 2.2 Exact-Denominator Pearson, Cancellation-Free Spearman, Knight's $O(n \log n)$ Kendall $\tau$ & Unbiased U-Centered Distance Correlation

1. **Exact-Denominator Pearson & Dedicated Rank-Mean Spearman (`pearson_corr`, `pearson_r`, `spearman_corr`, `spearman_r`):**
   - Naive `cxy / (vx.sqrt() * vy.sqrt())` suffers up to $1.5$ ULP denominator error and returns `0.9999999999999998` on collinear integers such as $S_{xx} = S_{yy} = 2$ or $5$, which corrupts downstream $n = 3$ Student-$t$ p-values ($1.34 \times 10^{-8}$ instead of `0.0`) and fabricates non-`None` Fisher-$z$ CIs at $n = 4$. Pearson short-circuits $v_x == v_y \implies c_{xy} / v_x$ and uses a single $\sqrt{v_x v_y}$ when $v_x v_y$ is normal finite (halving worst-case denominator error to $\le 0.75$ ULP and preserving exact square roots by Muller's roundtrip theorem), falling back to $\sqrt{v_x}\sqrt{v_y}$ near overflow/underflow boundaries.
   - For 1-based average-tie ranks $r_x, r_y$, the global rank mean $\mu = (n + 1)/2$ and deviations $d_{x,i} = r_{x,i} - \mu$, $d_{y,i} = r_{y,i} - \mu$ are bit-exact half-integers in `f64`, so $4 \sum d^2$ and $4 D_\mp = 4 \sum (d_x \mp d_y)^2$ are exact integers $< 2^{53}$ for all $n \le 131{,}072$ (compensated via `NeumaierSum` for larger $n$). When $S_{xx} == S_{yy}$, checking $D_- == 0 \implies 1.0$, $D_+ == 0 \implies -1.0$, and using the cancellation-free Cauchy–Schwarz identities $\rho = 1 - D_- / (2 S_{xx})$ (for $S_{xy} > \frac{1}{2} S_{xx}$) and $\rho = -1 + D_+ / (2 S_{xx})$ (for $S_{xy} < -\frac{1}{2} S_{xx}$) guarantees bit-exact `±1.0` under all strictly monotone transforms (with or without ties) while preserving 0-ULP `< 1.0` precision on single-swap near-monotone series even when $S_{xx} > 2^{53}$ (e.g., $n = 480{,}000$).
2. **Knight (1966) Merge-Sort Inversion Counting:**
   Sort pairs $(x_i, y_i)$ lexicographically by $(x, y)$. Accumulate $x$-tie pairs $n_1 = \sum \binom{t_i}{2}$ and joint $(x, y)$-tie pairs $n_3 = \sum \binom{u_m}{2}$ while scanning $x$-runs. Because $y$ is already non-decreasing within every equal-$x$ run, bottom-up merge sort on $y$ counts strict inversions equal *exclusively* to discordant pairs $Q$. After sorting $y$, scan $y$-runs for $n_2 = \sum \binom{s_j}{2}$. By inclusion–exclusion:
   $$P + Q = \binom{n}{2} - n_1 - n_2 + n_3, \qquad S = P - Q = (P + Q) - 2 Q.$$
   All pair counts use `u128`/`i128` to prevent overflow for $n > 10^5$. For untied samples ($n_1 = n_2 = 0, n \le 33$), exact Mahonian probabilities are computed via an $O(n^3)$ sliding-window probability DP (never overflowing factorials); otherwise Kendall's exact tie-corrected asymptotic variance $\operatorname{Var}(S) = (v_0 - v_t - v_u)/18 + v_1 + v_2$ is evaluated.
3. **Székely–Rizzo (2014) U-Centered Distance Correlation:**
   With zero diagonal and off-diagonal $\tilde{A}_{jk} = a_{jk} - \frac{1}{n-2}a_{j\cdot} - \frac{1}{n-2}a_{\cdot k} + \frac{1}{(n-1)(n-2)}a_{\cdot\cdot}$, the U-statistic inner product $\Omega_n(X, Y) = \frac{1}{n(n-3)}\sum_{j \ne k} \tilde{A}_{jk}\tilde{B}_{jk}$ yields an unbiased estimator $\mathcal{R}_n^* = \Omega_n(X, Y) / \sqrt{\Omega_n(X, X)\Omega_n(Y, Y)}$ of $\mathcal{R}^2(X, Y)$ that eliminates the $O(1/n)$ positive bias of the V-statistic $\mathcal{R}_n^2$.

### 2.3 Normality, Goodness-of-Fit & Cancellation-Free Studentized Range

1. **Shapiro–Wilk AS R94 (`shapiro_wilk`):**
   Computes Blom normal scores $m_i = \Phi^{-1}((i - 3/8)/(n + 1/4))$ and Royston (1995) fifth-degree polynomials in $u = n^{-1/2}$ for $a_n$ and $a_{n-1}$ normalized so $\|a\|_2 = 1$. For centered unit-norm order statistics $\hat{z} = (y - \bar{y}) / \|y - \bar{y}\|_2$, the Cauchy–Schwarz identity
   $$1 - W = \frac{1}{2}\|\hat{z} - a\|_2^2 \cdot (1 + \sqrt{W})$$
   computes $1 - W$ without catastrophic cancellation near $W = 1$, feeding Royston's exact $n = 3$ arcsine formula, $4 \le n \le 11$ shifted log-normal transform, and $12 \le n \le 5000$ log-normal transform.
2. **Exact & Asymptotic KS / Cramér–von Mises:**
   - One-sided 1-sample KS evaluates Birnbaum–Tingey / Smirnov's strictly positive sum in log-space via `logsumexp`.
   - Two-sided 1-sample KS uses Marsaglia, Tsang & Wang (2003) $m \times m$ Hessenberg matrix powers $H^n$ with $10^{\pm 140}$ rescaling for $n \le 140$ ($n d^2 \le 4$), exact disjoint-event $2 P(D_n^+ \ge d)$ in the upper tail, and Jacobi-theta Kolmogorov survival for large $n$.
   - Two-sample KS computes the exact rejection probability $R(i, j) = P(\text{path exits band by }(i, j))$ via the strictly convex recursion $R(i, j) = \frac{i}{i+j} R(i-1, j) + \frac{j}{i+j} R(i, j-1)$ inside the integer band $|i n_2 - j n_1| < c$ and $R = 1$ outside, eliminating $1 - Q$ cancellation even at $p = 10^{-200}$.
   - Cramér–von Mises evaluates Anderson & Darling's (1952) strictly positive series using exponentially scaled `so_special::bessel_kve(0.25, z)` ($\exp(-z) K_{1/4}(z) = \exp(-2z)\,\mathrm{kve}_{1/4}(z)$) for $x \le 3$ and the exact Wallis-product leading-eigenvalue tail $2\sqrt{2}\,\bar{\Phi}(\pi\sqrt{x})$ for $x > 3$.
3. **Cancellation-Free Studentized Range (`studentized_range_sf`):**
   Using the identity $1 = k \int \phi(z)\bar{\Phi}(z)^{k-1}\,dz$, the upper tail of the normal range $W_k = Z_{(k)} - Z_{(1)}$ factors strictly positively as
   $$P(W_k > w) = k \int_{-\infty}^\infty \phi(z)\,\bar{\Phi}(z + w) \sum_{j=0}^{k-2} \bar{\Phi}(z)^j \bigl[\Phi(z + w) - \Phi(z)\bigr]^{k-2-j}\,dz.$$
   Because $\phi(z)\bar{\Phi}(z+w) \propto \exp(-(z + w/2)^2 - w^2/4)$ peaks at $z = -w/2$, centering two 32-point Gauss–Legendre panels on $[-w/2 - 9, -w/2]$ and $[-w/2, -w/2 + 9]$ retains 14-digit accuracy for arbitrarily large $w$. The outer integral over $S = \sqrt{\chi^2_\nu/\nu}$ integrates over $[\sqrt{\chi^2_{\nu,\text{ppf}}(10^{-12})/\nu}, \sqrt{\chi^2_{\nu,\text{isf}}(10^{-12})/\nu}]$ split at the median in log-density space.

### 2.4 Exact Rank DPs & $O(\log n)$ Exact Binomial Test

- **Mann–Whitney $U$ DP:** Evaluates $p(r, c, u) = \frac{r}{r+c} p(r-1, c, u-c) + \frac{c}{r+c} p(r, c-1, u)$ directly on probabilities (zero combinatorial overflow) using two rolling rows of length $\max(n_1, n_2) + 1$ whenever $n_1 n_2 \le 1600$ without ties.
- **Wilcoxon Signed-Rank DP:** Subset-sum probability recursion $p_k(w) = \frac{1}{2} p_{k-1}(w) + \frac{1}{2} p_{k-1}(w - k)$ for untied `Wilcox` samples ($n_r \le 50$).
- **Exact Two-Sided Binomial Test:** Exploiting unimodality of the Binomial PMF around mode $m = \lfloor (n+1)p_0 \rfloor$, binary searches the opposite tail for the exact boundary where $\ln P(X = j) \le \ln P(X = k) + 10^{-12}$ in $O(\log n)$ evaluations for arbitrary $n \le 2^{63}-1$.

### 2.5 FFT-Binned KDE & Sheather–Jones Plug-In Bandwidth

- **Linear Binning + Zero-Padded FFT Convolution:** Data are linearly interpolated onto a uniform grid of spacing $\Delta$ (padded left/right when data fall outside the query interval), zero-padded to $P = \operatorname{next\_pow2}(2 M_{\mathrm{ext}})$ to eliminate circular aliasing, and convolved in $O(N + M \log M)$ time via `so_special::fft` / `ifft`.
- **Sheather & Jones (1991) STE Selector:** Bin autocorrelation $A_d = \sum_k c_k c_{k+d}$ is computed once via FFT, reducing every evaluation of $\hat{\psi}_4(\alpha)$ and $\hat{\psi}_6(\alpha)$ inside `so_optim::brent_root` to a single $O(M)$ loop solving $h - (R(\phi) / (n \hat{\psi}_4(\alpha_2(h))))^{1/5} = 0$.

### 2.6 Deterministic Resampling, Online Experimentation & Conformal Prediction

1. **Bit-Reproducible Parallel Resampling:** `bootstrap_ci` and `permutation_test` derive child stream $b$ purely from `(seed, b)` via `SoRng::split_stream(b as u64)`. BCa computes tie-unbiased mid-rank bias correction $p_0 = (\#\{\hat{\theta}^* < \hat{\theta}\} + \frac{1}{2}\#\{\hat{\theta}^* = \hat{\theta}\})/B$ with $z_0 = \Phi^{-1}(p_0)$ and scale-normalized leave-one-out jackknife acceleration $\hat{a} = \frac{\sum u_i^3}{6(\sum u_i^2)^{3/2}}$ ($u_i = d_i / \max_j |d_j|$), rejecting outside-hull $p_0 \in \{0, 1\}$, zero jackknife influence variance, and crossed monotone-transformation poles $1 - \hat{a}(z_0 + z_\alpha) \le 0$ with explicit `SoError::NumericalInstability`.
2. **CUPED & Lin (2013) Interacted CUPAC:**
   - CUPED estimates pooled within-arm $\hat{\theta}$ (unbiased under arbitrary treatment effect $\tau$) and evaluates Welch SE and exact variance reduction $100(1 - V_{\mathrm{adj}}/V_{\mathrm{raw}})$.
   - Lin's CUPAC builds $W = [1, T, \tilde{X}, T\tilde{X}]$ with grand-mean centered $\tilde{X}$, solves via `ColPivQrSolver`, and extracts $(B M B^\top)_{1,1} = b_1^\top M b_1$ in $O(p^2)$ with HC2 weights $\omega_i = e_i^2 / (1 - h_{ii})$.
3. **Always-Valid mSPRT & Exact Lan–DeMets Group Sequential Boundaries:**
   - Johari et al. (2017/2022) Gaussian mSPRT computes $\ln\Lambda_n = \frac{1}{2}\ln\frac{V_n}{V_n+\tau^2} + \frac{\tau^2 \bar{\Delta}_n^2}{2 V_n(V_n + \tau^2)}$ with dual always-valid confidence sequence radius $\sqrt{\frac{V_n(V_n+\tau^2)}{\tau^2}(-2\ln\alpha + \ln\frac{V_n+\tau^2}{V_n})}$.
   - Lan–DeMets two-sided O'Brien–Fleming uses $\alpha^*(t) = 4\bar{\Phi}(z_{1 - \alpha/4}/\sqrt{t})$ (derived from the Brownian reflection principle $P(\sup_{s \le t} W(s) \ge b) = 2\bar{\Phi}(b/\sqrt{t})$ with one-sided exit $\alpha/2$ at $t=1$). Interim boundaries $c_k$ are solved recursively via 64-point Gauss–Legendre propagation of the continuation sub-density $g_k(y)$ on $[-c_k\sqrt{t_k}, c_k\sqrt{t_k}]$ paired with `so_optim::brent_root`.
4. **Finite-Sample Conformal Prediction:**
   - Split conformal and CQR calibrate at exact order statistic $k = \lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil$ (returning $\hat{q} = +\infty$ when $k > n_{\mathrm{cal}}$ to preserve unconditional coverage $\ge 1 - \alpha$).
   - Jackknife+ evaluates the $\lfloor \alpha(n+1) \rfloor$-th lower and $\lceil (1 - \alpha)(n+1) \rceil$-th upper endpoints across leave-one-out predictors $\hat{\mu}_{-i}(x_{\mathrm{test}}) \pm R_i^{\mathrm{LOO}}$.
   - Randomized APS scores $E_i = \sum_{m < r(y_i)} \pi_i(c_m) + U_i \pi_i(y_i)$ with independent deterministic `SoRng` uniforms $U_i$, achieving exact coverage in $[1 - \alpha, 1 - \alpha + \frac{1}{n+1})$.

---

## 3. Complexity & Memory Profile

| Algorithm | Time Complexity | Auxiliary Space | Parallelism |
| :--- | :--- | :--- | :--- |
| `sn_scale` / `qn_scale` | $O(n \log n)$ | $O(n)$ (sort) / $O(1)$ search | Sequential |
| `kendall_tau` (Knight) | $O(n \log n)$ (exact DP $O(n^3)$ for $n \le 33$) | $O(n)$ | Sequential |
| `distance_correlation` / `hsic` | $O(n^2)$ | $O(n^2)$ | Sequential |
| `shapiro_wilk` (AS R94) | $O(n \log n)$ | $O(n)$ | Sequential |
| `ks_2samp` (exact DP) | $O(n_1 n_2)$ ($n_1 n_2 \le 2.5 \times 10^5$) | $O(n_2)$ rolling row | Sequential |
| `mann_whitney_u` (exact DP) | $O(n_1 n_2 \cdot \min(n_1, n_2)^2)$ ($n_1 n_2 \le 1600$) | $O(n_1 n_2)$ rolling row | Sequential |
| `romano_wolf_stepdown` | $O(B S + S \log S)$ | $O(S)$ | Sequential |
| `Kde1d::evaluate_grid_fft` | $O(N + M \log M)$ | $O(M)$ | Sequential |
| `bootstrap_ci` / `permutation_test` | $O(B \cdot C_{\mathrm{stat}})$ | $O(B + n)$ | Rayon (`split_stream`) |
| `group_sequential_bounds` ($K$ looks) | $O(K M^2)$ ($M = 64$) | $O(M)$ | Sequential |

---

## 4. Edge Cases & Degeneracies

- **Zero-variance & constant series:** Moments (`skewness`, `kurtosis`), correlations (`pearson_r`, `spearman_r`, `TauB`/`TauC`), parametric tests, and automatic KDE bandwidths reject zero-variance degeneracies with explicit `SoError::InvalidInput`. `brunner_munzel` handles complete separation cleanly ($\hat{p} \in \{0, 1\}$, $p = 0$ or $1$ depending on direction) matching SciPy.
- **Extreme tails & overflows:** All pair counts in `kendall_tau` and `ks_2samp` use 128-bit integers; Marsaglia $H^n$ rescales by $10^{\pm 140}$; Anderson–Darling caps $A^{*2} \ge 13$ before the quadratic vertex of Stephens's polynomial; `msprt_normal` works in log-likelihood-ratio space before exponentiating.
- **Small conformal calibration sets:** When $\lceil (n + 1)(1 - \alpha) \rceil > n$ (or $\lfloor \alpha(n+1) \rfloor = 0$ in Jackknife+), exact conformal endpoints widen to $\pm\infty$ rather than silently violating finite-sample coverage guarantees.

---

## 5. Literature & Oracle References

- Hyndman, R. J. & Fan, Y. (1996). *Sample Quantiles in Statistical Packages.* The American Statistician 50(4):361–365.
- Rousseeuw, P. J. & Croux, C. (1993). *Alternatives to the Median Absolute Deviation.* JASA 88(424):1273–1283.
- Knight, W. R. (1966). *A Computer Method for Calculating Kendall's Tau with Ungrouped Data.* JASA 61(314):436–439.
- Székely, G. J., Rizzo, M. L., & Bakirov, N. K. (2007); Székely & Rizzo (2014). *Partial Distance Correlation with Methods for Dissimilarities.* Annals of Statistics 42(6):2382–2412.
- Gretton, A. et al. (2005). *Measuring Statistical Dependence with Hilbert-Schmidt Norms.* ALT 2005.
- Royston, P. (1992, 1995). *Remark AS R94: A Remark on Algorithm AS 181: The W-test for Normality.* Applied Statistics 44(4):547–551.
- Marsaglia, G., Tsang, W. W., & Wang, J. (2003). *Evaluating Kolmogorov's Distribution.* JSS 8(18):1–4.
- Anderson, T. W. & Darling, D. A. (1952); Stephens, M. A. (1986); Csörgő, S. & Faraway, J. J. (1996). *Goodness-of-Fit Statistics.*
- Brunner, E. & Munzel, U. (2000). *The Nonparametric Behrens–Fisher Problem.* Biometrical Journal 42(1):17–25.
- Hommel, G. (1988); Wright, S. P. (1992); Benjamini, Y. & Hochberg, Y. (1995); Benjamini, Y. & Yekutieli, D. (2001); Storey, J. D. (2002); Romano, J. P. & Wolf, M. (2005, 2016).
- Sheather, S. J. & Jones, M. C. (1991). *A Reliable Data-Based Bandwidth Selection Method for Kernel Density Estimation.* JRSS-B 53(3):683–690.
- Efron, B. (1987). *Better Bootstrap Confidence Intervals.* JASA 82(397):171–185.
- Deng, A., Xu, Y., Kohavi, R., & Walker, T. (2013). *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data (CUPED).* WSDM 2013.
- Lin, W. (2013). *Agnostic Notes on Regression Adjustments to Experimental Data.* Annals of Applied Statistics 7(1):295–318.
- Deng, A. et al. (2018). *Applying the Delta Method in Metric Analytics.* KDD 2018.
- Johari, R., Koomen, P., Pekelis, L., & Walsh, D. (2017/2022). *Always Valid Inference: Continuous Monitoring of A/B Tests.* Operations Research 70(3):1806–1821.
- Lan, K. K. G. & DeMets, D. L. (1983); Jennison, C. & Turnbull, B. W. (2000). *Group Sequential Methods with Applications to Clinical Trials.*
- Lei, J. et al. (2018); Romano, Y., Patterson, E., & Candès, E. J. (2019) (CQR); Romano, Y., Sesia, M., & Candès, E. J. (2020) (APS); Barber, R. F. et al. (2021) (Jackknife+).

---

[Crate Specification](../../specifications/domain/so-stats.md) &bull; [Special Functions Note](../kernel/special-functions.md) &bull; [Distributions Note](../kernel/distributions-and-bijectors.md) &bull; [Verification & Oracles](../../architecture/verification-and-oracles.md) &bull; [Algorithm Design Notes](../README.md)
