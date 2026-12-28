# Algorithm Design Note: Tail-Accurate Distributions, Exact Samplers, Matrix-Variate Priors & Unconstrained Bijector Jacobians

**Crates:** `so-dist` &bull; **Specification:** [so-dist.md](../../specifications/kernel/so-dist.md)

This design note documents the mathematical derivations, cancellation-free tail formulations, exact sampling algorithms, matrix-variate factorizations, and unconstrained parameter bijector Jacobians implemented in `so-dist`.

---

## 1. Problem Statement & Notation

Statistical estimation, hypothesis testing, survival modeling, financial volatility modeling, extreme value analysis, and Hamiltonian Monte Carlo (`so-bayes`) require probability distributions and parameter transforms that remain accurate across extreme tails ($p, q \in [10^{-200}, 1 - 10^{-15}]$), large parameter regimes ($\lambda \gg 10^3$, $n \gg 10^6$), boundary limits ($\xi \to 0$ in EVT, $\alpha \ll 1$ in Beta/Dirichlet), and high-dimensional constrained manifolds (simplices, ordered vectors, correlation Cholesky factors, SPD covariance matrices).

Throughout, $F(x) = P(X \le x)$ denotes the CDF, $\bar{F}(x) = P(X > x)$ the survival function, $F^{-1}(p)$ the PPF, $\bar{F}^{-1}(q)$ the ISF, and $\ln|\det J_T(z)|$ the forward log-determinant Jacobian of a smooth diffeomorphism $T: \mathbb{R}^m \to \mathcal{M}$.

---

## 2. Mathematical Derivation & Stability Analysis

### 2.1 Cancellation-Free Tail Evaluation & Safeguarded Inversion

1. **Truncated Normal Mass & Inversion:**
   Computing $Z = \Phi(b) - \Phi(a)$ naively cancels completely when $a, b > 5$ or $a, b < -5$. `so-dist` evaluates $\ln Z$ across three disjoint regimes:
   - $a \ge 0$: $\ln Z = \operatorname{logsubexp}(\ln\bar{\Phi}(a), \ln\bar{\Phi}(b))$,
   - $b \le 0$: $\ln Z = \operatorname{logsubexp}(\ln\Phi(b), \ln\Phi(a))$,
   - $a < 0 < b$: when $\Phi(a) + \bar{\Phi}(b) < 0.5$, $\ln Z = \operatorname{ln1p}(-(\Phi(a) + \bar{\Phi}(b)))$; otherwise $Z = \frac{1}{2}(\operatorname{erf}(b/\sqrt{2}) + \operatorname{erf}(-a/\sqrt{2}))$ (sum of two positive terms).
2. **Inverse Gaussian (Wald) Large $2\lambda/\mu$ Stability:**
   With $a = \sqrt{\lambda/x}(x/\mu - 1)$, $b = -\sqrt{\lambda/x}(x/\mu + 1)$, and $c = 2\lambda/\mu$, note the exact cancellation identity $c - b^2/2 = -a^2/2$. Evaluating the second term as $c + \ln\Phi(b)$ via `so_special::log_ndtr` avoids $e^c \to \infty$ overflow even when $c > 10^6$, yielding
   $$\ln F(x) = \operatorname{logaddexp}(\ln\Phi(a),\ c + \ln\Phi(b)), \qquad \ln \bar{F}(x) = \operatorname{logsubexp}(\ln\bar{\Phi}(a),\ c + \ln\Phi(b))\ (a \ge 0).$$
3. **Noncentral-$t$ Strictly Positive Density Integral:**
   Writing $T = (Z + \delta)/\sqrt{V/\nu}$ with $V = t^2$ and completing the square in $t$ ($a = 1 + x^2/\nu$, $b = x\delta / \sqrt{\nu + x^2}$, $u = \sqrt{a}\,t$) yields
   $$f(x; \nu, \delta) = \frac{2^{1 - \nu/2}}{\sqrt{2\pi\nu}\,\Gamma(\nu/2)} a^{-(\nu+1)/2} \exp\!\left(-\frac{\delta^2\nu}{2(\nu + x^2)}\right) \int_0^\infty u^\nu e^{-\frac{1}{2}(u - b)^2}\,du.$$
   Shifting the strictly positive integrand by its exact log-mode $u^* = \frac{b + \sqrt{b^2 + 4\nu}}{2}$ produces peak height $1.0$ with Gaussian decay, converging to 14 digits via two Gauss-Kronrod panels without alternating-sign cancellation or underflow.
4. **Noncentral-$F$ & Skellam Tail Identities:**
   - `NoncentralF::log_pdf` and upper-tail `sf` expand their Poisson-Beta mixtures bidirectionally around the exact saddlepoint mode $j^*$, keeping every term strictly positive.
   - `Skellam` maps exact CDF/SF to Johnson's (1959) noncentral $\chi^2$ identity: for $k < 0$, $F(k) = F_{\chi'^2}(2\mu_2; -2k, 2\mu_1)$; for $k \ge 0$, $\bar{F}(k) = F_{\chi'^2}(2\mu_1; 2(k+1), 2\mu_2)$, eliminating all summation and upper-tail cancellation.
5. **Safeguarded Bracketed Newton-Bisection:**
   Distributions without closed-form inverses (`NoncentralT`, `NoncentralChiSquared`, `NoncentralF`, `SkewNormal`, `InverseGaussian`, `VonMises`) invert $F(x) = p$ and $\bar{F}(x) = q$ directly via separate increasing (`invert_cdf_bracketed`) and decreasing (`invert_sf_bracketed`) safeguarded Newton-bisection solvers, preserving relative accuracy in tiny upper tails.

### 2.2 Financial Volatility Innovations: Hansen (1994) Skew-$t$ & GED

For $\nu > 2$ and $\lambda \in (-1, 1)$, Hansen's unit-variance skewed-$t$ defines
$$c = \frac{\Gamma((\nu + 1)/2)}{\sqrt{\pi(\nu - 2)}\,\Gamma(\nu/2)}, \qquad a = 4\lambda c\frac{\nu - 2}{\nu - 1}, \qquad b = \sqrt{1 + 3\lambda^2 - a^2}.$$
Under the piecewise change of variable $t = \sqrt{\frac{\nu}{\nu - 2}} \frac{bz + a}{1 \pm \lambda}$, the density reduces exactly to $(1 - \lambda) f_{t_\nu}(t)\,dt$ for $z < -a/b$ (total mass $\frac{1-\lambda}{2}$) and $(1 + \lambda) f_{t_\nu}(t)\,dt$ for $z \ge -a/b$ (total mass $\frac{1+\lambda}{2}$). This gives exact closed-form CDF, SF, PPF, ISF, $O(1)$ half-$t$ sampling, Jondeau-Rockinger skewness/kurtosis, and closed-form differential entropy
$$h(Z) = -\ln(bc) + \frac{\nu + 1}{2}\Bigl(\psi\!\left(\tfrac{\nu+1}{2}\right) - \psi\!\left(\tfrac{\nu}{2}\right)\Bigr).$$

### 2.3 Continuous EVT Limits ($\xi \to 0$)

Both GEV and GPD depend on $\frac{\ln(1 + \xi z)}{\xi}$ and its inverse $\frac{e^{\xi y} - 1}{\xi}$. When $|\xi z| < 10^{-5}$ or $|\xi| < 10^{-12}$, `so-dist` switches to exact degree-5 Horner Taylor series:
$$\frac{\ln(1 + \xi z)}{\xi} = z\!\left(1 - \frac{u}{2} + \frac{u^2}{3} - \frac{u^3}{4} + \frac{u^4}{5}\right), \qquad \frac{e^{\xi y} - 1}{\xi} = y\!\left(1 + \frac{v}{2} + \frac{v^2}{6} + \frac{v^3}{24} + \frac{v^4}{120}\right),$$
achieving $< 10^{-25}$ seam error across $\xi = 0$. For GEV skewness and excess kurtosis when $|\xi| < 10^{-2}$, naive combinations of $\Gamma(1 - k\xi)$ cancel $\propto \xi^3, \xi^4$ (blowing up near $|\xi| = 10^{-5}$); `so-dist` integrates central moments of $Z = (E^{-\xi} - 1)/\xi$ over $E \sim \operatorname{Exp}(1)$ via `quad_adaptive`, remaining continuous and 13-digit accurate through $\xi = 0$.

### 2.4 Exact Deterministic Samplers

- **Gamma (Marsaglia & Tsang 2000):** Squeeze-accelerated cubic normal transform for $\alpha \ge 1$; Ahrens-Dieter boost $G(\alpha+1) U^{1/\alpha}$ for $0 < \alpha < 1$; log-space `sample_log_standard_gamma` prevents $0/0$ underflow in `Beta` and `Dirichlet` when $\alpha \ll 1$.
- **Poisson (Knuth + Hörmann 1993 PTRD):** Knuth waiting-time for $\lambda < 30$; PTRD transformed rejection with squeeze for $\lambda \ge 30$ ($O(1)$ expected time for arbitrarily large $\lambda$).
- **Binomial (Waiting-Time + Devroye Beta Reduction):** Geometric waiting-time for $n \min(p, 1-p) < 12$; iterative Beta order-statistic reduction ($U_{(k)} \sim \operatorname{Beta}(k, n+1-k)$) in $O(\log\log n)$ Gamma draws for large $n$.
- **Inverse Gaussian (Michael, Schucany & Haas 1976):** Uses Vieta root pairing $x_{\text{lo}} = \mu^2 / x_{\text{hi}}$ to prevent catastrophic cancellation in the quadratic formula for large $\mu y / \lambda$.
- **Von Mises (Best & Fisher 1979):** Wrapped-Cauchy rejection with overflow-free `bessel_i0e`/`bessel_i1e` normalization.
- **Conway-Maxwell-Poisson (Benson & Friel 2021):** Exact Poisson($\lambda^{1/\nu}$) envelope rejection for underdispersed $\nu \ge 1$ and exact geometric envelope rejection for overdispersed $0 < \nu < 1$, both proven globally bounded at their discrete mode.
- **Zipf (Devroye 1986) & Euler-Maclaurin Zeta:** Exact rejection sampler paired with 6-term Euler-Maclaurin Hurwitz zeta $\zeta(s, q)$ and `so_autodiff::Dual` differentiation for exact $-\zeta'(a)/\zeta(a)$ Shannon entropy.

### 2.5 Matrix-Variate Factorizations & LKJ Cholesky Prior

- **Wishart & Inverse-Wishart:** $\operatorname{tr}(V^{-1} X) = \|L_V^{-1} L_X\|_F^2$ avoids forming $V^{-1}$; Bartlett lower-triangular factor $A$ gives $W = (L_V A)(L_V A)^\top$ and, for Inverse-Wishart, solving $A C = L_\Psi^\top$ gives $X = C^\top C \sim \mathcal{W}_d^{-1}(\nu, \Psi)$ without inverting $\Psi$.
- **LKJ Correlation Prior:** Row-by-row independence of the Cholesky factor $L$ ($L L^\top = R$) over unit balls $\|v_i\|_2 < 1$ yields the exact closed-form normalizing constant
  $$\ln c_d(\eta) = -\frac{d(d-1)}{4}\ln\pi + \sum_{i=1}^{d-1}\!\left[\ln\Gamma\!\left(\eta + \tfrac{d-1}{2}\right) - \ln\Gamma\!\left(\eta + \tfrac{d-1-i}{2}\right)\right],$$
  the exact Cholesky density $\ln p_L(L) = \ln c_d(\eta) + \sum_{i=1}^{d-1}(2\eta - 2 + d - 1 - i)\ln L_{ii} = \ln p_R(L L^\top) + \ln|\det \partial R / \partial L|$, closed-form entropy, and an exact $O(d^2)$ row-ball Beta-sphere sampler ($r_i^2 \sim \operatorname{Beta}(i/2, \eta + (d-1-i)/2)$).
- **Matrix Normal:** Evaluates $\operatorname{tr}(V^{-1}(X - M)^\top U^{-1}(X - M)) = \|L_V^{-1}(L_U^{-1}(X - M))^\top\|_F^2$ in $O(n^2 p + n p^2)$ without materializing $U \otimes V$.

### 2.6 Unconstrained Parameter Bijectors & Exact Jacobians

| Bijector | Forward Map $x = T(z)$ | Exact $\ln \lvert \det J_T(z) \rvert$ | Stability Safeguard |
| :--- | :--- | :--- | :--- |
| `Interval { low, high }` | $a + (b - a)\operatorname{expit}(z)$ | $\ln(b - a) - \operatorname{softplus}(z) - \operatorname{softplus}(-z)$ | Inverse uses $\ln(x - a) - \ln(b - x)$ |
| `Ordered` | $x_0 = z_0,\ x_k = x_{k-1} + e^{z_k}$ | $\sum_{k=1}^{K-1} z_k$ | Lower-triangular Jacobian |
| `Simplex` (Stan) | $y_k = z_k - \ln(K-1-k)$, stick-breaking via $\operatorname{expit}(y_k)$ | $\sum_{k=0}^{K-2}\bigl(-\operatorname{softplus}(-y_k) - (K-1-k)\operatorname{softplus}(y_k)\bigr)$ | Suffix sums in inverse avoid $1 - \sum x_j$ cancellation |
| `CholeskyCorr { dim }` | Row $i$: $L_{ij} = \tanh(z_{ij})\prod_{m<j}\operatorname{sech}(z_{im})$, $L_{ii} = \prod_{j<i}\operatorname{sech}(z_{ij})$ | $\sum_{i=1}^{d-1}\sum_{j=0}^{i-1} (i - j + 1)\ln\operatorname{sech}(z_{ij})$ | $C^\infty$ AD identity $\ln\operatorname{sech}(z) = \ln 2 - z - \operatorname{softplus}(-2z)$; suffix-norm inverse |
| `LowerCholeskyPosDiag` | $L_{ii} = e^{z_{ii}}$, $L_{ij} = z_{ij}$ ($i > j$) | $\sum_{i=0}^{d-1} z_{ii}$ | Diagonal Jacobian |

---

## 3. Complexity & Memory Profile

| Operation | Time Complexity | Allocation Profile |
| :--- | :--- | :--- |
| Univariate closed-form `log_pdf` / `cdf` / `sf` / `ppf` / `isf` / `sample` | $O(1)$ | Zero heap allocations |
| `MultivariateNormal` (`cov` or `from_precision`) `log_pdf` / `sample` | $O(d^2)$ | One $O(d)$ output/diff vector |
| `Wishart` / `InverseWishart` `log_pdf_mat` & `sample_mat` | $O(d^3)$ | Matrix-sized temporaries only |
| `LkjCorr::sample_cholesky` / `log_pdf_cholesky` | $O(d^2)$ | One $d \times d$ matrix |
| `MatrixNormal::log_pdf_mat` & `sample_mat` | $O(n^2 p + n p^2)$ | Zero $np \times np$ Kronecker allocation |
| `ad_logprob` + `Bijector::forward_and_log_det_vars` | Build once $O(\lvert G \rvert)$; hot eval $O(\lvert G \rvert)$ | Zero heap allocation during compiled evaluation |

---

## 4. Edge Cases & Degeneracies

- **Non-finite / out-of-support queries:** All univariate methods propagate `NaN` consistently and return $-\infty$ for `log_pdf`/`log_pmf` outside support, `0.0`/`1.0` for `cdf`/`sf` beyond support bounds, and explicit support endpoints at $p \in \{0, 1\}$.
- **Boundary density singularities:** Gamma, Chi-Squared, Fisher-$F$, Beta, BetaPrime, Weibull, LogLogistic, and GeneralizedGamma distinguish shape $< 1$ ($+\infty$), $= 1$ (exact finite boundary density), and $> 1$ ($-\infty$) at $x = 0$ (and $x = 1$ for Beta).
- **Non-existent moments:** Heavy-tailed regimes (Cauchy, Student-$t$ $\nu \le k$, InverseGamma $\alpha \le k$, Pareto $\alpha \le k$, GEV $\xi \ge 1/k$, GPD $\xi \ge 1/k$, Zipf $a \le k+1$, InverseWishart $\nu \le d + 1$ / $d + 3$) explicitly return `None` rather than silent `NaN` or `inf`.
- **Non-SPD or invalid matrix inputs:** Matrix-variate `log_pdf_mat` validates shape and finiteness (returning `Err` on misuse) and returns `Ok(f64::NEG_INFINITY)` cleanly when a finite matrix lies outside the SPD / correlation / lower-triangular support.

---

## 5. Literature & Oracle References

- Marsaglia, G. & Tsang, W. W. (2000). *A Simple Method for Generating Gamma Variables.* ACM TOMS 26(3):363–372.
- Hörmann, W. (1993). *The Transformed Rejection Method for Generating Poisson Random Variables.* Insurance: Mathematics and Economics 12(1):39–45.
- Devroye, L. (1986). *Non-Uniform Random Variate Generation.* Springer-Verlag.
- Hansen, B. E. (1994). *Autoregressive Conditional Density Estimation.* International Economic Review 35(3):705–730.
- Jondeau, E. & Rockinger, M. (2003). *Conditional Volatility, Skewness, and Kurtosis.* JEDC 27:1699–1737.
- Michael, J. R., Schucany, W. R., & Haas, R. W. (1976). *Generating Random Variates Using Transformations with Multiple Roots.* The American Statistician 30(2):88–90.
- Best, D. J. & Fisher, N. I. (1979). *Efficient Simulation of the von Mises Distribution.* Applied Statistics 28(2):152–157.
- Benson, A. & Friel, N. (2021). *Bayesian Inference, Model Selection and Likelihood Estimation using Fast Rejection Sampling: The Conway-Maxwell-Poisson Distribution.* Bayesian Analysis 16(3):905–931.
- Lewandowski, D., Kurowicka, D., & Joe, H. (2009). *Generating Random Correlation Matrices Based on Vines and Extended Onion Method.* JMVA 100(9):1989–2001.
- Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values.* Springer.
- Stan Development Team. *Stan Reference Manual: Constraint Transforms (§10).*

---

[Crate Specification](../../specifications/kernel/so-dist.md) &bull; [Special Functions Note](special-functions.md) &bull; [Autodiff Graph Note](autodiff-graph.md) &bull; [Algorithm Design Notes](../README.md)
