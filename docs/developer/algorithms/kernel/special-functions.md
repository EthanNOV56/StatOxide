# Algorithm Design Note: Special Functions & Numerical Primitives

**Crates:** `so-special` (consumed by `so-dist`, `so-stats`, `so-reg`, `so-tsa`, `so-survival`, `so-multivar`, `so-bayes`)  
**Specification:** [so-special Specification](../../specifications/kernel/so-special.md)  
**Wave:** Wave 1  
**Status:** Shipped (`0.4.0`)

---

## 1. Problem Statement & Notation

Statistical computing relies on scalar transcendental functions, distribution tail integrals, quantile inversions, quadrature rules, and discrete Fourier transforms across extreme parameter ranges:

- **Tail probabilities & log-probabilities:** $P(a, x)$, $Q(a, x) = 1 - P(a, x)$, $I_x(a, b)$, $\Phi(x)$, $\bar{\Phi}(x) = 1 - \Phi(x)$, $\ln \Phi(x)$, and noncentral $\chi^2, t, F$ CDFs down to $10^{-300}$.
- **Quantile inversions:** Solving $P(a, x) = p$, $Q(a, x) = q$, $I_x(a, b) = p$, $\Phi(x) = p$, $\operatorname{erf}(x) = y$, and $w e^w = x$ to near full IEEE-754 `f64` precision ($10^{-13}\text{--}10^{-15}$).
- **Special kernels:** Polygamma $\psi^{(n)}(x)$ for MLE/GLM/Dirichlet Fisher information, modified Bessel $I_\nu(x), K_\nu(x)$ for von Mises, Generalized Hyperbolic, noncentral $\chi^2$, and Matérn covariance kernels, Owen's $T(h, a)$ for Skew-Normal CDFs, and hypergeometric ${}_1F_1, \, {}_2F_1$.
- **Numerical integration & transforms:** Compensated summation, overflow-safe log-space reductions, Gauss-Legendre/Gauss-Hermite rules, adaptive Gauss-Kronrod G7-K15 quadrature, and $O(n \log n)$ arbitrary-length FFT / sample autocovariance.

Naive textbook implementations fail catastrophically in statistical workloads due to three recurrent mechanisms: (i) **subtractive cancellation** ($1 - P$, `lgamma(a) + lgamma(b) - lgamma(a+b)` for $a, b \gg 1$, alternating series), (ii) **intermediate overflow/underflow** ($e^{x^2}\operatorname{erfc}(x)$ for $x > 26$, $e^{-\lambda/2}$ in noncentral distributions for $\lambda > 1500$, $H_n(x)$ overflow at $n > 105$), and (iii) **unbracketed root-finding divergence** in skewed small-parameter Beta/Gamma quantiles.

---

## 2. Mathematical Derivation & Stability Analysis

### 2.1 Cancellation-Free Stirling Residuals (`lbeta`, `ln_gamma_prefactor`, `ln_beta_prefactor`)

Define the Stirling correction residual (Binet's function) for $x \ge 10$:

$$\Delta(x) = \ln\Gamma(x) - \left(x - \frac{1}{2}\right)\ln x + x - \frac{1}{2}\ln(2\pi) = \sum_{k=1}^{8} \frac{B_{2k}}{2k(2k - 1)\,x^{2k-1}} + O(x^{-17}).$$

At $x = 10$, the 8th term is $\approx 3 \times 10^{-17} < \epsilon_{\text{mach}}/2$. Combining $\Delta(x)$ with the cancellation-free helper

$$\operatorname{ln1p\_minus\_x}(u) = \ln(1 + u) - u = -u^2 \sum_{k=2}^{\infty} \frac{(-u)^{k-2}}{k} \quad (|u| < 0.05)$$

eliminates leading-digit cancellation across three critical log-prefactors:

1. **Log-Beta $\ln B(p, q)$ ($0 < p \le q$):**
   - When $p < 10 \le q$, writing $u = p / q$:
     $$\ln B(p, q) = \ln\Gamma(p) - q\,\bigl(\ln(1 + u) - u\bigr) + \frac{1}{2}\ln(1 + u) - p\ln(p + q) + \Delta(q) - \Delta(p + q).$$
   - When $10 \le p \le q$:
     $$\ln B(p, q) = \left(p - \frac{1}{2}\right)\ln\frac{u}{1 + u} - \left(q - \frac{1}{2}\right)\ln(1 + u) - \frac{1}{2}\ln(p + q) + \frac{1}{2}\ln(2\pi) + \Delta(p) + \Delta(q) - \Delta(p + q).$$
   For $(p, q) = (2.5, 10^{10})$, naive `lgamma(p) + lgamma(q) - lgamma(p + q)` loses 9 decimal digits ($4 \times 10^{-7}$ error), whereas the Stirling residual formulation retains all 53 bits.

2. **Incomplete Gamma log-prefactor ($a \ge 10$, $\lambda = (x - a)/a > -0.9$):**
   $$\ln\frac{x^a e^{-x}}{\Gamma(a)} = a\bigl(\ln(1 + \lambda) - \lambda\bigr) + \frac{1}{2}\ln\frac{a}{2\pi} - \Delta(a).$$

3. **Incomplete Beta log-prefactor ($a, b \ge 10$, $y = 1 - x$, $r = bx - ay$):**
   Setting $p = a/(a+b)$, $q = b/(a+b)$, $u = r/a$, $v = -r/b$ satisfies $au + bv = 0$ identically, yielding
   $$\ln\frac{x^a y^b}{B(a, b)} = a\bigl(\ln(1+u)-u\bigr) + b\bigl(\ln(1+v)-v\bigr) + \frac{1}{2}\ln\frac{p q (a+b)}{2\pi} - \bigl(\Delta(a)+\Delta(b)-\Delta(a+b)\bigr),$$
   where both leading terms are strictly non-positive ($\le 0$).

### 2.2 Regularized Incomplete Gamma, Temme Uniform Expansion & Modified Lentz CF

- **Power series ($x < a + 1$):** All terms of $P(a, x) = \frac{x^a e^{-x}}{\Gamma(a + 1)}\sum_{n=0}^\infty \frac{x^n}{(a+1)_n}$ are strictly positive. Intermediate rescaling by $10^{-100}$ into an additive `ln_scale` prevents premature underflow of $e^{\ln D}$ when $a$ is large and $x \ll a$.
- **Legendre continued fraction ($x \ge a + 1$):** Computes $Q(a, x)$ directly via modified Lentz's algorithm with `TINY = 1e-300`:
  $$Q(a, x) = \frac{x^a e^{-x}}{\Gamma(a)} \cdot \cfrac{1}{x + 1 - a - \cfrac{1(1-a)}{x + 3 - a - \cfrac{2(2-a)}{x + 5 - a - \cdots}}},$$
  returning $\exp(\ln D - \ln f)$ so small $f$ cannot cancel underflow in $D$.
- **Temme's uniform asymptotic expansion ($a \ge 1000$, $-0.30 \le (x - a)/a \le 0.40$):**
  With $\sigma = (x - a)/a$ and $\eta = \operatorname{sign}(\sigma)\sqrt{-2(\ln(1+\sigma)-\sigma)}$, repeated integration by parts yields
  $$P(a, x) = \frac{1}{2}\operatorname{erfc}\!\left(-\eta\sqrt{\frac{a}{2}}\right) - \frac{e^{-\frac{1}{2}a\eta^2 - \Delta(a)}}{\sqrt{2\pi a}} \sum_{k=0}^{4} \frac{d_k(\eta)}{a^k},$$
  where $d_0(\eta) = \frac{1}{\sigma(\eta)} - \frac{1}{\eta}$ and $\eta\, d_k(\eta) = d_{k-1}'(\eta) - d_{k-1}'(0)$ (the constants $d_{k-1}'(0)$ sum to $\Gamma^*(a) = e^{\Delta(a)}$, canceling the $1/\Gamma^*(a)$ prefactor on $\operatorname{erfc}$). This delivers $O(1)$ runtime and $\le 2 \times 10^{-15}$ relative accuracy even at $a = 10^{12}$.

### 2.3 Regularized Incomplete Beta & Safeguarded Halley-Newton Inversion

- **Symmetry preservation:** Passing both $(x, y = 1 - x)$ into `betainc_impl` switches across $x_t = (a + 1)/(a + b + 2)$ to evaluate $I_x(a, b)$ or $I_y(b, a)$ via modified Lentz CF (`TINY = 1e-300`). Keeping $(x, y)$ paired avoids rounding `1.0 - x` to `1.0` for tiny $x$ when $a \ll 1$ (e.g., $I_{10^{-20}}(0.01, 1) \approx 0.631$, where naive `betainc(1, 0.01, 1 - 1e-20)` erroneously returns `1.0`).
- **Bracketed Halley-Newton inversion (`gammaincinv`, `gammainccinv`, `betaincinv`, `betainccinv`):**
  Initialized via Wilson-Hilferty / tail asymptotics (Gamma) or Cran-Martin-Thomas AS 109 / power-law asymptotics (Beta), refined with cubic Halley steps
  $$\Delta x = \frac{h}{1 + \frac{1}{2} h (f''/f')}, \quad h = -\frac{f(x)}{f'(x)},$$
  strictly confined to a dynamically tightened bracket $[lo, hi]$ (falling back to geometric mean $\sqrt{lo\cdot hi}$ when $hi/lo > 16$, else arithmetic midpoint). For ultra-extreme tails ($\min(p, q) < 10^{-200}$), iterations switch cleanly to log-probability space ($\ln P - \ln p$ or $\ln q - \ln Q$) where derivatives $\exp(\ln f' - \ln P)$ never underflow.

### 2.4 Scaled Error Function, Wichura AS 241 & Owen's $T$

- **`erfcx(x)`:** Uses $e^{x^2}\operatorname{erfc}(x)$ on $[0, 5)$ and Laplace's continued fraction in $z = 2x^2$,
  $$\operatorname{erfcx}(x) = \frac{1}{\sqrt{\pi}\,x} \cfrac{1}{1 + \cfrac{1/z}{1 + \cfrac{2/z}{1 + \cdots}}},$$
  for $x \ge 5$, achieving $< 10^{-15}$ relative accuracy without overflow or subnormal loss up to $x = 10^{150}$.
- **`log_ndtr(x)`:** Evaluates $\ln(1 - \bar{\Phi}(x))$ via `ln_1p` for $x > 0$, $\ln\Phi(x)$ on $[-6, 0]$, and $-\frac{1}{2}x^2 + \ln(\frac{1}{2}\operatorname{erfcx}(-x/\sqrt{2}))$ for $x < -6$, staying accurate down to $x = -10^{150}$.
- **`norm_ppf` / `norm_isf`:** Wichura AS 241 degree-(7, 7) minimax rational approximations across 3 regions ($|p - 0.5| \le 0.425$, $r \le 5$, $r > 5$ for $r = \sqrt{-\ln\min(p, 1-p)}$) followed by one Halley polish step; `norm_isf(q) = -norm_ppf(q)` avoids `1 - q` cancellation.
- **`owens_t(h, a)`:** Reduces $|a| > 1$ to $[0, 1/|a|]$ via the cancellation-free survival form
  $$T(h, a) = \frac{1}{2}\bigl(\bar{\Phi}(h) + \bar{\Phi}(ah)\bigr) - \bar{\Phi}(h)\bar{\Phi}(ah) - T\!\left(ah, \frac{1}{a}\right),$$
  then integrates $T(h, a) = \frac{e^{-h^2/2}}{2\pi}\int_0^{\min(a, 9.5/h)} \frac{e^{-h^2 t^2 / 2}}{1 + t^2}\,dt$ using 32-point Gauss-Legendre quadrature (truncating where $e^{-h^2 t^2/2} < 10^{-19}$ so the panel adapts to steep Gaussian decay).

### 2.5 Modified Bessel Functions & Lambert $W$

- **Orders 0 and 1 (`i0e`, `i1e`, `k0e`, `k1e`):** All-positive power series on $[0, 8]$ for $I_0, I_1$ (0.5 ULP, zero cancellation) paired with 50-digit-derived Chebyshev minimax expansions evaluated by Clenshaw recurrence on $[8, \infty)$ ($u = 16/x - 1$) for $I_0, I_1$ and on $(0, 2]$ ($u = x^2/2 - 1$) and $[2, \infty)$ ($u = 4/x - 1$) for $K_0, K_1$.
- **General real order (`bessel_kv`, `bessel_iv`):**
  - $K_\nu(x)$ reduces $\nu = \mu + n$ with $|\mu| \le 0.5$: evaluates $(e^x K_\mu, e^x K_{\mu+1})$ via Temme's (1975) series with Chebyshev $\Gamma_1(\mu), \Gamma_2(\mu)$ for $x \le 2$, or Thompson & Barnett's (1986) Steed CF2 for $x > 2$, then applies unconditionally stable upward recurrence with dynamic $10^{-200}$ log-rescaling.
  - $I_\nu(x)$ uses all-positive power series for $x \le 20 + 2\nu$, Hankel's asymptotic expansion for $x > 25 + \nu^2$, and CF1 ($r = I_{\nu+1}/I_\nu$) combined with the exact Wronskian
    $$e^{-x} I_\nu(x) = \frac{1}{x\bigl(e^x K_{\nu+1}(x) + r\,e^x K_\nu(x)\bigr)}$$
    for intermediate large $(\nu, x)$, plus the connection formula $I_{-\nu} = I_\nu + \frac{2}{\pi}\sin(\pi\nu)K_\nu$ for non-integer $\nu < 0$.
- **Lambert $W_0, W_{-1}$:** Branch-point Puiseux expansion in $p = \pm\sqrt{2(ex + 1)}$ near $x = -1/e$, Taylor series near $0$, asymptotic $L_1 - L_2 + L_2/L_1$ for large $|x|$ / tiny negative $x$, followed by cubic Halley iteration (switching to $w - e^{\ln x - w} = 0$ for $x > 10^{100}$ and $w + \ln(-w) - \ln(-x) = 0$ for $x \in (-10^{-200}, 0)$ to eliminate overflow/underflow).

### 2.6 Saddlepoint-Centered Noncentral Distributions & Hypergeometric Functions

For Poisson-weighted mixtures $F = \sum_{k=0}^\infty w_k(\lambda)\,G_k(y)$, starting at $k = 0$ underflows $e^{-\lambda}$ to zero whenever $\lambda > 745$, while starting at the Poisson mode $\lfloor\lambda\rfloor$ misses the dominant mass when $y$ lies deep in a distribution tail. Instead, we center the bidirectional Benton-Krishnamoorthy recurrence at the **exact saddlepoint mode $k^*$** solving $\frac{w_k g_k}{w_{k-1} g_{k-1}} = 1$:

- **Noncentral $\chi^2$ ($a = \mathrm{df}/2$, $m = \lambda/2$, $y = x/2$):** $k^*(a + k^*) = m y \implies k^* = \frac{-a + \sqrt{a^2 + 4my}}{2}$ (notice $k^* = m$ identically at the mean $y = a + m$). Lower tail ($y \le a + m$) sums $P(a + k, y)$ directly; upper tail ($y > a + m$) sums $Q(a + k, y)$ directly.
- **Noncentral $F$ ($a = \mathrm{df}_1/2$, $b = \mathrm{df}_2/2$, $m = \lambda/2$, $y = \frac{\mathrm{df}_1 x}{\mathrm{df}_1 x + \mathrm{df}_2}$):** $k^2 + (a - my)k - my(a + b - 1) = 0$.
- **Noncentral Student-$t$:** Split cleanly across all four $(x, \delta)$ quadrants:
  - Quadrants 1 ($x > 0, \delta > 0$) & 3 ($x < 0, \delta < 0$): All-positive saddlepoint-centered bidirectional Poisson-Beta series with $j^* = \frac{\lambda y + \sqrt{(\lambda y)^2 + 4\lambda y b}}{2}$ ($\lambda = \delta^2/2$, $y = x^2/(x^2 + \mathrm{df})$).
  - Quadrant 2 ($x < 0, \delta > 0$): Strictly positive unimodal integral $\int_0^\infty \Phi(-\delta - |x|t/\sqrt{\mathrm{df}})\,f_\chi(t; \mathrm{df})\,dt$ evaluated via `quad_adaptive` (with substitution $t = u^{1/\mathrm{df}}$ when $\mathrm{df} < 1$), eliminating the catastrophic alternating-sign cancellation of AS 243 when $x$ and $\delta$ have opposite signs. Quadrant 4 ($x > 0, \delta < 0$) uses exact symmetry $1 - F_{\mathrm{Q2}}(-x; \mathrm{df}, -\delta)$.
- **Hypergeometric ${}_1F_1$ & ${}_2F_1$:** `hyp1f1` handles terminating polynomials ($a \in \mathbb{Z}_{\le 0}$), Kummer's transformation for $-45 \le z < 0$, and direct large-$|z|$ asymptotic expansions for $z < -45$ (avoiding $0 \cdot \infty$ in Kummer's transform) and $z > 60$. `hyp2f1` maps all $z \in (-\infty, 1)$ into $|w| \le 0.5$ via Pfaff's transformation ($z < -0.5$, passing $u = 1/(1 - z)$ directly for $z < -1$) and Euler's $1 - z$ reflection ($0.5 < z < 1$) with exact A&S 15.3.10–15.3.11 logarithmic digamma handling at integer $c - a - b$.

### 2.7 Quadrature & Arbitrary-Length FFT

- **Gauss-Legendre & Gauss-Hermite:** Newton-Raphson on three-term recurrences from Tricomi / Abramowitz-Stegun asymptotic guesses. Gauss-Hermite uses orthonormalized $\tilde{H}_k(x) = \pi^{-1/4}(2^k k!)^{-1/2} H_k(x)$ so high orders ($n > 100$) never overflow $n!$.
- **Adaptive G7-K15 (`quad_adaptive`):** QUADPACK `dqk15` open rule with rescaled oscillation error estimate `resasc * (200 * err / resasc)^1.5`, binary-heap panel priority queue ordered via `f64::total_cmp`, Neumaier final panel summation, and QUADPACK rational transformations for semi-infinite/infinite domains.
- **FFT & Autocovariance (`fft`):** Iterative radix-2 Cooley-Tukey for $n = 2^m$ (exact per-stage `sin_cos` twiddles, zero phase drift) and Bluestein's chirp-z transform for arbitrary $n$ using `((k as u128) * (k as u128)) % (2 * n as u128)` before multiplying by $-\pi/n$ so quadratic phase angles retain full 53-bit precision even for large $n$. `rfft` uses length-$n/2$ complex packing for even $n$. `autocovariance_fft` centers with `NeumaierSum`, zero-pads to $M = \operatorname{next\_pow2}(2n - 1)$, and computes $\operatorname{IFFT}(|\operatorname{FFT}(y)|^2)/n$.

---

## 3. Complexity & Memory Profile

| Routine Family | Time Complexity | Heap Allocations |
| :--- | :--- | :--- |
| Scalar special functions (`gamma`, `beta`, `erf`, `bessel`, `noncentral`) | $O(1)$ typical (5–60 iterations; Temme $O(1)$ for large $a$) | **Zero** (except `polygamma` negative-$x$ reflection polynomial $O(n)$ and `nct_cdf` Q2/Q4 adaptive heap) |
| `NeumaierSum`, `logsumexp`, `logaddexp`, `logsubexp`, `softplus`, `logit`, `expit` | $O(n)$ for `logsumexp`, $O(1)$ scalar | **Zero** |
| `gauss_legendre_nodes_weights(n)`, `gauss_hermite_nodes_weights(n)` | $O(n^2)$ (typically $n \le 128$) | $O(n)$ output vectors |
| `quad_adaptive(..., max_subdivisions = K)` | $O(K \log K)$ panel management + $15(2K - 1)$ function evals | $O(K)$ binary heap |
| `fft`, `ifft`, `rfft`, `autocovariance_fft` | $O(n \log n)$ for ALL $n$ (including primes via Bluestein) | $O(n)$ working buffers |

---

## 4. Edge Cases & Degeneracies

- **Poles & branch cuts:** Non-positive integers in `digamma` return `NaN`; even-order `polygamma` returns `NaN`, odd-order returns $+\infty$; `lambert_w0`/`lambert_wm1` at $x = -1/e$ return exact `-1.0` without dividing by $w + 1 = 0$; `hyp1f1`/`hyp2f1` handle terminating negative-integer numerator parameters even when denominator parameters are smaller negative integers.
- **Degenerate parameters:** `nchisq_cdf(0, 0, nc)` returns exact point mass $e^{-\mathrm{nc}/2}$; `gammaincinv(1, p)` and `betaincinv(1, b, p)` / `betaincinv(a, 1, p)` use exact closed forms; `betainc(a, b, 0) = 0`, `betainc(a, b, 1) = 1`; `quad_adaptive` handles $a = b$, reversed limits $a > b$, and infinite bounds cleanly.
- **Non-convergence safeguards:** All continued fractions, series, and root-finders enforce hard iteration caps and monotonic bracketing; `quad_adaptive` enforces a roundoff error floor $50 \epsilon_{\text{mach}} \cdot \text{resabs}$ and stops subdividing if interval midpoint collapses (`mid == a || mid == b`).

---

## 5. Literature & Oracle References

1. DiDonato, A. R., & Morris, A. H. (1986). *Computation of the Incomplete Gamma Function Ratios and their Inverse.* ACM TOMS, 12(4), 377–393 (Algorithm 654).
2. DiDonato, A. R., & Morris, A. H. (1992). *Algorithm 708: Significant Digit Computation of the Incomplete Beta Function Ratios.* ACM TOMS, 18(3), 360–373.
3. Temme, N. M. (1975). *On the numerical evaluation of the modified Bessel function of the third kind.* J. Comput. Phys., 19(3), 324–337.
4. Temme, N. M. (1979). *The asymptotic expansion of the incomplete gamma functions.* SIAM J. Math. Anal., 10(4), 757–766.
5. Thompson, I. J., & Barnett, A. R. (1986). *Coulomb and Bessel functions of complex arguments and order.* J. Comput. Phys., 64(2), 490–509.
6. Wichura, M. J. (1988). *Algorithm AS 241: The Percentage Points of the Normal Distribution.* Applied Statistics, 37(3), 477–484.
7. Cran, G. W., Martin, K. J., & Thomas, G. E. (1977). *Algorithm AS 109: Inverse of the Incomplete Beta Function Ratio.* Applied Statistics, 26(1), 111–114.
8. Patefield, M., & Tandy, D. (2000). *Fast and Accurate Calculation of Owen's T Function.* J. Stat. Softw., 5(5), 1–25.
9. Benton, D., & Krishnamoorthy, K. (2003). *Computing discrete mixtures of continuous distributions: noncentral chisquare, noncentral t and the distribution of the square of the sample multiple correlation coefficient.* CSDA, 43(2), 249–267.
10. Mächler, M. (2012). *Accurately Computing $\log(1 - \exp(-|a|))$ Assessed by the Rmpfr Package.* CRAN vignette.
11. Piessens, R., de Doncker-Kapenga, E., Überhuber, C. W., & Kahaner, D. K. (1983). *QUADPACK: A Subroutine Package for Automatic Integration.* Springer.
12. Bluestein, L. I. (1970). *A linear filtering approach to the computation of discrete Fourier transform.* IEEE Trans. Audio Electroacoust., 18(4), 451–455.

Authoritative oracles: `scipy.special`, `scipy.integrate.quad`, `scipy.fft`, Boost.Math, and Rmath (`R stats`) per [Verification & Oracles](../../architecture/verification-and-oracles.md).

---

## Related Documentation

- [Crate Specification: `so-special`](../../specifications/kernel/so-special.md)
- [Architecture Overview](../../architecture/overview.md)
- [Verification & Oracle Parity Framework](../../architecture/verification-and-oracles.md)
- [Algorithm Design Notes Index](../README.md)
