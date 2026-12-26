# Combinatorially Symmetric Cross-Validation (CSCV)

> **Crates:** `so-tsa` (built on `so-core`, `so-special`, `so-linalg`, and `rayon`)
> **Specification:** [so-tsa.md](../specifications/domain/so-tsa.md)
> **Status:** Implemented (`so-tsa`, `so-py`)

---

## 1. Problem Statement & Notation

Given a performance evaluation matrix $M \in \mathbb{R}^{T \times N}$ of $N \ge 2$ candidate models evaluated over $T$ sequential observations—where **higher values indicate better model performance** (callers holding losses $L_{t,n}$ pass $-L_{t,n}$)—Combinatorially Symmetric Cross-Validation (`cscv_overfitting_test`) estimates the **probability of model-selection overfitting** (`p_overfit`) together with the finite-sample rank-logit distribution, in-sample versus out-of-sample degradation regression, and out-of-sample threshold-underperformance rate.

Let $S \ge 2$ be an even number of contiguous equal-length blocks with $K = S / 2$ and block length $L = T / S \ge 1$ ($T \bmod S = 0$). Block $s \in \{0, \dots, S-1\}$ spans rows $B_s = \{sL, sL + 1, \dots, (s+1)L - 1\}$, and every balanced half-split $(J, \bar{J})$ with $|J| = |\bar{J}| = K$ has identical sample size $m_{\text{half}} = K L$.

Built-in half-sample scoring functionals (`CscvMetric`):

- `CscvMetric::Mean`: arithmetic mean $R_J(n) = \frac{1}{m_{\text{half}}} \sum_{t \in J} M_{t,n}$.
- `CscvMetric::Studentized { ddof }`: location-to-scale $t$-ratio $R_J(n) = \bar{M}_{J,n} / s_{J,n}(\mathrm{ddof})$ with $m_{\text{half}} \ge \mathrm{ddof} + 1$.
- Custom closures via `CscvConfig::run_with_metric`: arbitrary caller-supplied half-sample functionals $f: \mathbb{R}^{m_{\text{half}}} \to \mathbb{R}$.

---

## 2. Mathematical Derivation & Stability Analysis

### 2.1 Complementary-Pair Decomposition & Without-Replacement Subsampling

Let $\mathcal{P}_S = \{J \subset \{0, \dots, S-1\} : |J| = K \text{ and } 0 \in J\}$ with cardinality $|\mathcal{P}_S| = \binom{S-1}{K-1} = \frac{1}{2}\binom{S}{K}$. The bijection $J \mapsto ((J, \bar{J}), (\bar{J}, J))$ partitions all $\binom{S}{K}$ directed balanced splits into disjoint complementary pairs. Evaluating half-sample score vectors $R(J)$ and $R(\bar{J})$ once per pair halves total arithmetic work and preserves exact in-sample/out-of-sample symmetry.

- **Overflow-safe binomial counting:** $\binom{S}{K}$ is computed in `u128` via exact step-by-step GCD-reduced multiplication (exact through $S = 132$, returning `None` for $S \ge 134$).
- **Exact enumeration:** When `max_combinations` is `None` (subject to an unbounded safety cap of $10^6$ splits to prevent accidental OOM at $S \ge 24$) or $\binom{S}{K} \le m$, all $|\mathcal{P}_S|$ subsets are enumerated in deterministic lexicographic order.
- **Unbiased deterministic subsampling (`SoRng`):** When $\binom{S}{K} > m$, let $P_{\text{tot}} = \lceil m / 2 \rceil$:
  - For $S \le 66$ ($|\mathcal{P}_S| \le 3.61 \times 10^{18} < 2^{64}$), Robert Floyd's (1987) exact $O(P_{\text{tot}})$ without-replacement algorithm draws $P_{\text{tot}}$ distinct ranks in $[0, |\mathcal{P}_S|)$ into a `BTreeSet<u64>`, which are then unranked via an exact `u64` Pascal triangle in lexicographic combinadic order—zero rejection loops and $O(P_{\text{tot}})$ memory.
  - For $S > 66$, partial Fisher–Yates draws $(K-1)$-subsets of $\{1, \dots, S-1\}$ into a deduplicated `BTreeSet<Vec<usize>>`.
  - When $m$ is odd, one uniformly chosen pair index emits only one uniformly chosen direction ($(J, \bar{J})$ or $(\bar{J}, J)$), guaranteeing exact marginal inclusion probability $m / \binom{S}{K}$ for every directed split and zero duplicates.

### 2.2 Equilibrated Block Sufficient Statistics ($O(1)$ per Block)

Rather than incremental Gray-code / revolving-door updates—which accumulate irrecoverable floating-point drift whenever a large-magnitude block enters and exits $J$ and cannot run over non-adjacent subsamples—`so-tsa` precomputes block-major $(S, N)$ sufficient statistics once in $O(T N)$ time and aggregates directly over the $K$ active blocks per split:

- **`CscvMetric::Mean` (0-ULP Dyadic Prescaling + Shift-Safe Sterbenz Anchor):** Whenever $\max_{t,n} |M_{t,n}| > 10^{140}$ or $< 10^{-140}$ (and nonzero), entries are first dyadically prescaled by $2^{-e_{\text{pre}}}$ ($e_{\text{pre}} = \mathrm{pow2\_exponent}(\max_{t,n} |M_{t,n}|)$) into $[-2, 2]$ so near-`f64::MAX` block sums never overflow and deep-subnormal entries (`< 2^{-1022}`) never flush to zero. Each column is centered via `so_linalg::accurate_mean_and_residuals` into two-part mean $(\mu_n, \mu_{\text{lo}, n})$ and residuals $r_{t,n}$ (tracking $\max_{t,n} |r_{t,n}|$). With common anchor $\mu_{\text{anchor}} = \mathrm{sterbenz\_anchor}(\min_n \mu_n, \max_n \mu_n)$, offsets $\delta_n = (\mu_n - \mu_{\text{anchor}}) + \mu_{\text{lo}, n}$, and block residual means $\bar{r}_{s,n} = \frac{1}{L}\sum_{t \in B_s} r_{t,n}$, each split evaluates $\tilde{R}_J(n) = \delta_n + \frac{1}{K}\sum_{s \in J} \bar{r}_{s,n}$ using Neumaier summation. All cross-column comparisons, OOS rank counts, prescaled threshold comparisons, and centered degradation OLS operate on $\tilde{R}_J(n)$, preserving full 53-bit precision under $+10^{10}$ common shifts while unscaling only dimensional outputs (`selected_{is,oos}_scores`, `degradation_intercept`) back by $2^{e_{\text{pre}}}$.
- **`CscvMetric::Studentized { ddof }` (0-ULP Dyadic Equilibration + Multi-Block Chan Identity):** Each column $n$ is anchored at $a_n = \mathrm{sterbenz\_anchor}(\min_t M_{t,n}, \max_t M_{t,n})$ and dyadically rescaled to $z_{t,n} = 2^{-e_{d,n}}(M_{t,n} - a_n) \in [-2, 2]$ (0-ULP exact exponent shift, immune to overflow at $2^{950}$ and subnormal underflow at $2^{-1000}$). Per-block means $\tilde{\mu}_{s,n}$ and within-block sums of squares $\widetilde{M}_{2,s,n} = \sum_{t \in B_s}(z_{t,n} - \tilde{\mu}_{s,n})^2$ combine via Chan's exact parallel variance identity:
  $$\tilde{\mu}_{J,n} = \frac{1}{K}\sum_{s \in J} \tilde{\mu}_{s,n}, \qquad \widetilde{SS}_{J,n} = \sum_{s \in J}\widetilde{M}_{2,s,n} + L\sum_{s \in J}(\tilde{\mu}_{s,n} - \tilde{\mu}_{J,n})^2, \qquad \tilde{s}_{J,n} = \sqrt{\frac{\widetilde{SS}_{J,n}}{m_{\text{half}} - \mathrm{ddof}}}.$$
  Every term in $\widetilde{SS}_{J,n}$ is non-negative (zero cancellation). The final ratio $(a_n + 2^{e_{d,n}}\tilde{\mu}_{J,n}) / (2^{e_{d,n}}\tilde{s}_{J,n})$ tracks numerator and denominator power-of-two exponents separately, guaranteeing 0-ULP dyadic scaling invariance.

### 2.3 Mid-Rank Boundary Smoothing, Antisymmetric Logits & Odd-$N$ Null Symmetry

For each directed split $c \in \{0, \dots, C-1\}$, let $n_c^* = \min \arg\max_n R_{\text{IS}}(n)$ (deterministic smallest-index tie-breaking) and $v^* = R_{\text{OOS}}(n_c^*)$. Partition the $N$ out-of-sample scores into $n_<, n_=, n_>$ strictly below, equal to, and strictly above $v^*$. With 1-based mid-rank $r_c = n_< + (n_= + 1)/2$, the boundary-smoothed relative rank is
$$\bar{\omega}_c = \frac{r_c}{N + 1} = \frac{u}{2(N + 1)} \in \left[\frac{1}{N + 1},\; \frac{N}{N + 1}\right] \subset (0, 1),$$
where positive integers $u = 2 n_< + n_= + 1$ and $v = 2 n_> + n_= + 1$ satisfy $u + v = 2(N + 1)$ and $\bar{\omega}_c / (1 - \bar{\omega}_c) = u / v$ identically. Computing
$$\lambda_c = \begin{cases} 0 & u = v, \\ \ln(u / v) & u > v, \\ -\ln(v / u) & u < v \end{cases}$$
guarantees $|\lambda_c| \le \ln N < \infty$, exact `0.0` at ties/medians, and 0-ULP reflection antisymmetry $\lambda(u, v) = -\lambda(v, u)$.

The overfitting probability uses exact mid-mass weighting at $u = v$ ($\lambda_c = 0$):
$$\psi_c = \mathbf{1}(u < v) + \tfrac{1}{2}\mathbf{1}(u = v), \qquad p_{\text{overfit}} = \frac{1}{C}\sum_{c=0}^{C-1} \psi_c.$$
Under exchangeable continuous noise $H_0$, an odd candidate count $N = 2m + 1$ hits the exact median rank $r_c = m + 1$ ($\lambda_c = 0$) with probability $1/N$ even without score ties. Mid-mass weighting ensures $\mathbb{E}_{H_0}[\psi_c] = (m + 1/2) / (2m + 1) = 1/2$ identically for every even and odd $N \ge 2$, and yields $p_{\text{overfit}} = 0.5$ when all $N$ columns are identical.

### 2.4 Quantiles & Degenerate-Safe Degradation OLS

- **Logit summaries:** `logit_mean` and `logit_std` (`ddof = 1`) use two-pass `accurate_mean_and_residuals` with Neumaier summation; `logit_q05`, `logit_q25`, `logit_median`, `logit_q75`, and `logit_q95` apply Hyndman–Fan (1996) Type-7 linear interpolation on `f64::total_cmp`-sorted logits.
- **Degradation regression:** Fits $R_{\text{OOS}}(n_c^*) = \alpha + \beta R_{\text{IS}}(n_c^*)$ over centered residuals $(dx_c, dy_c)$ using dyadic equilibration (`pow2_exponent` / `scale_by_pow2_exp`) and Neumaier accumulation. Let $s_{\text{noise}}$ be the scale-covariant noise reference ($\max(\max_c |\tilde{x}_c|, \max_{t,n} |r_{t,n}|)$ for `Mean`, $\max(\max_c |\tilde{x}_c|, 1)$ for dimensionless `Studentized`, and $\max_c |\tilde{x}_c|$ for `run_with_metric`). If $\max_c |dx_c| \le 64\,\varepsilon_{\text{mach}}\,s_{\text{noise}}$ or $\max_c |dy_c| = 0$ (e.g., identical repeated blocks), the constant-IS guard sets $\beta = 0$ and $\alpha = 2^{e_{\text{pre}}}(\mu_{\text{anchor}} + \bar{\tilde{y}})$.

---

## 3. Complexity & Memory Profile

| Stage | Time Complexity | Memory Profile | Parallelism |
| :--- | :--- | :--- | :--- |
| Layout normalization (`RowMajor` only) | $O(T N)$ (zero-copy for `ColMajor`) | $8 T N$ bytes (`0` for `ColMajor`) | Sequential |
| Upfront block sufficient statistics | $O(T N)$ | $8 S N$ bytes (`Mean`) / $16 S N$ bytes (`Studentized`) | Sequential |
| Pair schedule generation | $O(C)$ (exact) / $O(C \log C)$ (subsampled) | $O(C \cdot S)$ | Sequential |
| Built-in split evaluation (`Mean` / `Studentized`) | $O(C \cdot S \cdot N)$ | $O(N)$ per worker thread (zero inner-loop allocations) | Rayon `par_iter().map_init(...)` |
| Custom closure evaluation (`run_with_metric`) | $O(C \cdot N \cdot T_{\text{metric}}(m_{\text{half}}))$ | $O(m_{\text{half}} + N)$ per worker thread | Rayon `par_iter().map_init(...)` |
| Summary & Type-7 quantiles | $O(C \log C)$ | $O(C)$ | Sequential |

For $S = 16, N = 100$, the block sufficient-statistics tables occupy $25.6\text{ KB}$ (L1-resident) and execute in bit-identical order across `RowMajor` and `ColMajor` layouts and across `1T` and `4T` Rayon pools.

---

## 4. Edge Cases & Degeneracies

- **Non-finite inputs:** Any `NaN` or `±Inf` in `scores` or `oos_threshold` fails immediately with `SoError::NonFiniteInput`.
- **Dimension & divisibility checks:** Fewer than 2 models, odd or `< 2` `n_blocks`, or `T % n_blocks != 0` return `SoError::InvalidInput` (zero silent row truncation so time-reversal invariance holds exactly); insufficient rows return `SoError::InsufficientObservations`.
- **Combination caps:** `max_combinations` outside `2..=10_000_000` or unbounded exact enumeration with $\binom{S}{S/2} > 10^6$ ($S \ge 24$) returns `SoError::InvalidInput`.
- **Zero variance under `Studentized`:** Both globally constant columns and piecewise-constant columns whose variance collapses to zero on an evaluated half-split $J$ return `SoError::InvalidInput` deterministically (smallest failing pair index $p_{\min}$).
- **Custom closure failures:** Errors or non-finite return values from `run_with_metric` are propagated deterministically from the smallest failing pair index $p_{\min}$ across thread counts.
- **Identical columns / repeated blocks:** Identical columns under `Mean` return `p_overfit == 0.5` and `logits == 0.0`; repeated blocks trigger the constant-IS guard with `degradation_slope == 0.0`.

---

## 5. Literature & Oracle References

- Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017). *Combinatorially symmetric cross-validation for model-selection overfitting* (DOI: `10.21314/JCF.2016.322`).
- Chan, T. F., Golub, G. H., & LeVeque, R. J. (1979). *Updating formulae and a pairwise algorithm for computing sample variances.* Stanford Technical Report STAN-CS-79-773.
- Floyd, R. W. (1987). *Algorithm for sampling without replacement.* Communications of the ACM, 30(9), 754–757.
- Hyndman, R. J., & Fan, Y. (1996). *Sample quantiles in statistical packages.* The American Statistician, 50(4), 361–365.
- Neumaier, A. (1974). *Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen.* ZAMM, 54(1), 39–51.
- Sterbenz, P. H. (1974). *Floating-Point Computation.* Prentice-Hall.
- **Independent Oracle Suite:** Verified in `py-statoxide/tests/oracles/test_tsa_cscv_oracles.py` against an independent direct row-concatenation Python reference (`max_abs_err <= 1e-12`) under [Verification & Oracles](../architecture/verification-and-oracles.md).

---

[Algorithm Design Notes](README.md) &bull; [so-tsa Specification](../specifications/domain/so-tsa.md) &bull; [Verification & Oracles](../architecture/verification-and-oracles.md)
