# Crate Specification: `so-special`

**Tier:** `kernel` (independent root crate)  
**Wave:** Wave 1  
**Status:** Shipped (`0.4.0`)

---

## 1. Scope & Non-Goals

### In Scope

`so-special` is StatOxide's sole pure-Rust mathematical special-functions and low-level scalar numerical primitives crate. It supplies the numerical foundation consumed by `so-dist`, `so-stats`, `so-reg`, `so-tsa`, `so-survival`, `so-multivar`, and `so-bayes`:

- **Gamma, Beta & Polygamma family (`gamma`, `beta`):** `lgamma`, `lgamma_sign`, `tgamma`, `ln_factorial`, `ln_binomial`, `beta`, `lbeta`, `digamma`, `trigamma`, `polygamma`, regularized incomplete gamma (`gammainc`, `gammaincc`, `gammaincinv`, `gammainccinv`), and regularized incomplete beta (`betainc`, `betaincc`, `betaincinv`, `betainccinv`).
- **Error, Normal Tail & Owen's $T$ family (`erf`):** `erf`, `erfc`, `erfcx`, `norm_cdf`, `norm_sf`, `log_ndtr`, `log_norm_sf`, `norm_ppf`, `norm_isf`, `erfinv`, `erfcinv`, and `owens_t`.
- **Bessel & Lambert $W$ family (`bessel`):** `bessel_j0`, `bessel_j1`, `bessel_jn`, `bessel_y0`, `bessel_y1`, `bessel_yn`, modified Bessel functions (`bessel_i0`, `bessel_i1`, `bessel_i0e`, `bessel_i1e`, `bessel_k0`, `bessel_k1`, `bessel_k0e`, `bessel_k1e`), general real-order `bessel_iv`, `bessel_ive`, `bessel_kv`, `bessel_kve`, and real Lambert $W$ branches (`lambert_w0`, `lambert_wm1`).
- **Noncentral Distributions & Hypergeometric functions (`noncentral`):** `nchisq_cdf`, `nchisq_sf`, `nct_cdf`, `ncf_cdf`, `hyp1f1`, and `hyp2f1`.
- **Numerical Primitives & Quadrature (`numerics`):** `NeumaierSum`, `logsumexp`, `logaddexp`, `logsubexp`, `softplus`, `logit`, `expit`, `gauss_legendre_nodes_weights`, `gauss_hermite_nodes_weights`, and adaptive Gauss-Kronrod G7-K15 `quad_adaptive`.
- **Pure-Rust Arbitrary-Length FFT (`fft`):** `Complex64`, `fft`, `ifft`, `rfft`, and $O(n \log n)$ `autocovariance_fft`.

### Explicit Non-Goals & Dependency Boundaries

- **Zero workspace dependencies:** `so-special` is an independent kernel root and depends on no other workspace crate (including `so-core`). Domain validation and typed `SoError` wrapping belong to higher kernel/domain callers (`so-dist`, `so-stats`, etc.), while `so-special` follows IEEE-754 scalar special-function semantics (`NaN` for out-of-domain inputs, exact `±∞` at poles/boundaries).
- **Sole workspace owner of `libm`:** `libm` is isolated exclusively inside `so-special` per [tools/policy.toml](../../../../tools/policy.toml). `statrs`, `rand`, `serde`, `linearspan`, and FFI crates are strictly forbidden.
- **No probability distribution structs or random samplers:** Distribution objects, moments, entropy, and RNG sampling belong to `so-dist`.
- **No matrix/vector linear algebra:** Dense and sparse matrix factorizations belong to `so-linalg`.
- **No unsafe code:** Enforced crate-wide via `#![forbid(unsafe_code)]`.

---

## 2. Public Rust API Contract

All items are organized into public submodules and re-exported flat at the crate root `so_special::*`:

### 2.1 Gamma, Beta & Polygamma (`so_special::gamma`, `so_special::beta`)

```rust
pub fn lgamma(x: f64) -> f64;
pub fn lgamma_sign(x: f64) -> (f64, i32);
pub fn tgamma(x: f64) -> f64;
pub fn ln_factorial(n: u64) -> f64;
pub fn ln_binomial(n: u64, k: u64) -> f64;
pub fn lbeta(a: f64, b: f64) -> f64;
pub fn beta(a: f64, b: f64) -> f64;
pub fn digamma(x: f64) -> f64;
pub fn trigamma(x: f64) -> f64;
pub fn polygamma(n: u32, x: f64) -> f64;
pub fn gammainc(a: f64, x: f64) -> f64;
pub fn gammaincc(a: f64, x: f64) -> f64;
pub fn gammaincinv(a: f64, p: f64) -> f64;
pub fn gammainccinv(a: f64, q: f64) -> f64;

pub fn betainc(a: f64, b: f64, x: f64) -> f64;
pub fn betaincc(a: f64, b: f64, x: f64) -> f64;
pub fn betaincinv(a: f64, b: f64, p: f64) -> f64;
pub fn betainccinv(a: f64, b: f64, q: f64) -> f64;
```

### 2.2 Error, Normal Tail & Owen's $T$ (`so_special::erf`)

```rust
pub fn erf(x: f64) -> f64;
pub fn erfc(x: f64) -> f64;
pub fn erfcx(x: f64) -> f64;
pub fn norm_cdf(x: f64) -> f64;
pub fn norm_sf(x: f64) -> f64;
pub fn log_ndtr(x: f64) -> f64;
pub fn log_norm_sf(x: f64) -> f64;
pub fn norm_ppf(p: f64) -> f64;
pub fn norm_isf(q: f64) -> f64;
pub fn erfinv(y: f64) -> f64;
pub fn erfcinv(y: f64) -> f64;
pub fn owens_t(h: f64, a: f64) -> f64;
```

### 2.3 Bessel & Lambert $W$ (`so_special::bessel`)

```rust
pub fn bessel_j0(x: f64) -> f64;
pub fn bessel_j1(x: f64) -> f64;
pub fn bessel_jn(n: i32, x: f64) -> f64;
pub fn bessel_y0(x: f64) -> f64;
pub fn bessel_y1(x: f64) -> f64;
pub fn bessel_yn(n: i32, x: f64) -> f64;

pub fn bessel_i0(x: f64) -> f64;
pub fn bessel_i0e(x: f64) -> f64;
pub fn bessel_i1(x: f64) -> f64;
pub fn bessel_i1e(x: f64) -> f64;
pub fn bessel_k0(x: f64) -> f64;
pub fn bessel_k0e(x: f64) -> f64;
pub fn bessel_k1(x: f64) -> f64;
pub fn bessel_k1e(x: f64) -> f64;
pub fn bessel_iv(nu: f64, x: f64) -> f64;
pub fn bessel_ive(nu: f64, x: f64) -> f64;
pub fn bessel_kv(nu: f64, x: f64) -> f64;
pub fn bessel_kve(nu: f64, x: f64) -> f64;

pub fn lambert_w0(x: f64) -> f64;
pub fn lambert_wm1(x: f64) -> f64;
```

### 2.4 Noncentral & Hypergeometric (`so_special::noncentral`)

```rust
pub fn nchisq_cdf(x: f64, df: f64, nc: f64) -> f64;
pub fn nchisq_sf(x: f64, df: f64, nc: f64) -> f64;
pub fn nct_cdf(x: f64, df: f64, nc: f64) -> f64;
pub fn ncf_cdf(x: f64, df1: f64, df2: f64, nc: f64) -> f64;
pub fn hyp1f1(a: f64, b: f64, z: f64) -> f64;
pub fn hyp2f1(a: f64, b: f64, c: f64, z: f64) -> f64;
```

### 2.5 Numerics, Quadrature & FFT (`so_special::numerics`, `so_special::fft`)

```rust
pub struct NeumaierSum { /* private fields */ }
impl NeumaierSum {
    pub const fn new() -> Self;
    pub fn add(&mut self, x: f64);
    pub fn extend_slice(&mut self, values: &[f64]);
    pub fn from_slice(values: &[f64]) -> Self;
    pub fn sum(&self) -> f64;
}

pub fn logsumexp(values: &[f64]) -> f64;
pub fn logaddexp(a: f64, b: f64) -> f64;
pub fn logsubexp(a: f64, b: f64) -> f64;
pub fn softplus(x: f64) -> f64;
pub fn logit(p: f64) -> f64;
pub fn expit(x: f64) -> f64;

pub fn gauss_legendre_nodes_weights(n: usize) -> (Vec<f64>, Vec<f64>);
pub fn gauss_hermite_nodes_weights(n: usize) -> (Vec<f64>, Vec<f64>);
pub fn quad_adaptive<F: Fn(f64) -> f64>(
    f: F,
    a: f64,
    b: f64,
    abs_tol: f64,
    rel_tol: f64,
    max_subdivisions: usize,
) -> (f64, f64);

pub struct Complex64 { pub re: f64, pub im: f64 }
pub fn fft(input: &[Complex64]) -> Vec<Complex64>;
pub fn ifft(input: &[Complex64]) -> Vec<Complex64>;
pub fn rfft(input: &[f64]) -> Vec<Complex64>;
pub fn autocovariance_fft(x: &[f64]) -> Vec<f64>;
```

### 2.6 Domain & Convention Guarantees

- **Incomplete gamma convention:** Regularized forms $P(a, x) = \frac{1}{\Gamma(a)}\int_0^x t^{a-1}e^{-t}\,dt$ and $Q(a, x) = 1 - P(a, x)$, matching `scipy.special.gammainc` / `gammaincc`.
- **Incomplete beta convention:** Regularized form $I_x(a, b) = \frac{1}{B(a, b)}\int_0^x t^{a-1}(1-t)^{b-1}\,dt$, matching `scipy.special.betainc`.
- **Gauss-Hermite convention:** Physicist's weight $e^{-x^2}$ on $(-\infty, \infty)$ so $\sum_i w_i = \sqrt{\pi}$. Callers integrating against $\mathcal{N}(0, 1)$ rescale nodes by $\sqrt{2}$ and weights by $1/\sqrt{\pi}$.
- **Autocovariance convention:** `autocovariance_fft` computes the biased $1/n$-normalized sample autocovariance $\hat{\gamma}(h) = \frac{1}{n}\sum_{t=0}^{n-1-h}(x_t - \bar{x})(x_{t+h} - \bar{x})$ for lags $h = 0, \dots, n - 1$, guaranteeing a positive-semidefinite Toeplitz autocovariance sequence (matching `statsmodels` default `adjusted=False` and spectral/ESS estimators).
- **Real-input FFT convention:** `rfft` returns the non-redundant Hermitian half-spectrum of length $\lfloor n/2 \rfloor + 1$, matching `numpy.fft.rfft` / `scipy.fft.rfft`.

---

## 3. Mathematical & Numerical Invariants

Detailed derivations and finite-precision error analyses live in [Special Functions & Numerical Primitives](../../algorithms/kernel/special-functions.md). Key runtime invariants:

1. **No panics in production code:** All functions are total over `f64`/`u64`/`usize`/`&[f64]` with zero `unwrap`, `expect`, `panic!`, or `unsafe` blocks.
2. **Domain & NaN propagation:** Any `NaN` input returns `NaN`. Invalid parameter domains (e.g., $a \le 0$ in `gammainc`, $p \notin [0, 1]$ in `norm_ppf`/`betaincinv`, $x < -1/e$ in `lambert_w0`, $x < 0$ in `bessel_kv`, $z > 1$ in `hyp2f1`) return `NaN` cleanly without silent clamping.
3. **Cancellation-free tail pairs, contracted continued fractions, & Temme asymptotics:** Complementary upper/lower functions (`gammaincc`, `betaincc`, `norm_sf`, `log_ndtr`, `log_norm_sf`, `nchisq_sf`) evaluate the smaller tail directly rather than computing `1.0 - cdf`. Regularized incomplete beta (`betainc`/`betaincc`) uses symmetric `ln_1p` log-prefactors with Kahan 2-FMA `b * x - a * y` evaluation, a 5th-order Temme (1975) uniform normal-`erfcx` asymptotic expansion when $\min(a, b) \ge 10^5$ near the transition ridge (eliminating $O(\sqrt{a})$ continued-fraction stall and $a + b$ overflow up to `f64::MAX`), and the even-contracted Jacobi continued fraction (TOMS 708 / DLMF 8.17.23) with $a$-equivalence scaling when $y \le 0.5$ and $a > 1$; central limits in `nct_cdf` and `ncf_cdf` (`nc == 0`) split arguments at $1/2$ to prevent tail-argument cancellation near $1$.
4. **Overflow/underflow-safe scaling:** Exponentially scaled functions (`erfcx`, `bessel_i0e`, `bessel_i1e`, `bessel_k0e`, `bessel_k1e`, `bessel_ive`, `bessel_kve`) and log-space prefactors (`lbeta`, `ln_gamma_prefactor`, `ln_beta_prefactor`, `logsumexp`, `logsubexp`) avoid intermediate overflow and subnormal precision collapse across extreme arguments.
5. **Deterministic execution:** Every routine in `so-special` is purely deterministic with zero global mutable state and zero thread-schedule dependence.

---

## 4. Surface Exposure Contract

- **Rust umbrella (`statoxide`):** Re-exported as `statoxide::special` behind the `special` Cargo feature (included in `kernel` and default `full`), with key helpers re-exported in `statoxide::prelude`.
- **Python surface (`so-py` / `py-statoxide/`):** Shipped as `statoxide.special` (`so.special`), exposing scalar and vectorized NumPy wrappers for all special functions, quadrature rules, and Bluestein FFT/autocovariance with zero-copy buffer marshaling, GIL release, and zero Python-side algorithm duplication.

---

## 5. Oracle Verification Plan

Verification follows [Verification & Oracles](../../architecture/verification-and-oracles.md):

| Function Family | Authoritative Oracles | Target Tolerance |
| :--- | :--- | :--- |
| `lgamma`, `tgamma`, `lbeta`, `digamma`, `trigamma`, `polygamma` | `scipy.special`, Rmath (`R stats`), 50-digit `decimal`/`mpmath` | $\le 10^{-13}$ relative (interior & large-$a,b$ Stirling regime) |
| `gammainc`/`gammaincc`/`gammaincinv`/`gammainccinv`, `betainc`/`betaincc`/`betaincinv` | `scipy.special`, Boost.Math reference tables | $\le 10^{-13}$ interior, $\le 10^{-11}$ extreme tails ($p, q \le 10^{-100}$) |
| `erfcx`, `log_ndtr`, `norm_ppf`, `norm_isf`, `erfinv`, `erfcinv`, `owens_t` | `scipy.special`, R `sn`/`stats` | $\le 10^{-14}$ interior, $\le 10^{-12}$ extreme tails ($x = -10^6$) |
| `bessel_*`, `lambert_w0`, `lambert_wm1` | `scipy.special`, Boost.Math, Wronskian identities | $\le 10^{-13}$ interior & scaled asymptotic, $\le 10^{-12}$ general $(\nu, x)$ |
| `nchisq_*`, `nct_cdf`, `ncf_cdf`, `hyp1f1`, `hyp2f1` | `scipy.special`, `scipy.stats`, R `stats::pchisq`/`pt`/`pf` | $\le 10^{-12}$ across moderate/large noncentrality ($\lambda \le 10^4$) & all 4 $(x, \delta)$ quadrants |
| `gauss_legendre`, `gauss_hermite`, `quad_adaptive`, `fft`/`rfft`/`autocovariance_fft` | `scipy.special.roots_*`, `scipy.integrate.quad`, `scipy.fft`, exact $O(n^2)$ DFT/acov | $\le 10^{-13}$ nodes/weights & Parseval/roundtrip across prime & composite lengths |

Offline algebraic identity, Wronskian, inverse-roundtrip, extreme-tail, and Parseval tests are shipped in `crates/so-special/src/lib.rs` and `crates/so-special/tests/ecosystem_special.rs`, complemented by live cross-ecosystem Python oracle suites (`py-statoxide/tests/oracles/test_wave1_kernel_oracles.py`, `test_ecosystem_wave1_kernel.py`, and `test_ecosystem_wave1_extended.py`).

---

## Related Documentation

- [Algorithm Design Note: Special Functions & Numerical Primitives](../../algorithms/kernel/special-functions.md)
- [Architecture Overview](../../architecture/overview.md)
- [Verification & Oracle Parity Framework](../../architecture/verification-and-oracles.md)
- [ADR-001: First-Principles Statistical Workspace](../../decisions/ADR-001-first-principles-statistical-workspace.md)
- [Crate Specifications Index](../README.md)
