//! Univariate discrete probability distributions with exact log-PMF, tail-accurate
//! CDF/SF, quantile (`ppf`), analytical moments, Shannon entropy, and deterministic
//! [`SoRng`] sampling.
//!
//! Includes 14 discrete families: `Bernoulli`, `Binomial`, `BetaBinomial`, `Poisson`
//! (Knuth + Hörmann PTRD), `NegativeBinomial` (including NB2 mean-dispersion),
//! `ZeroInflatedPoisson`, `ZeroInflatedNegBin`, `Geometric`, `Hypergeometric`,
//! `DiscreteUniform`, `Categorical`, `Skellam` (exact `bessel_ive` PMF & noncentral
//! $\chi^2$ CDF/SF), `Zipf` (Euler-Maclaurin Hurwitz zeta + `Dual` entropy), and
//! `ConwayMaxwellPoisson` (mode-centered log-normalizer + Benson-Friel exact sampler).

use std::f64::consts::{E, LN_2, PI};

use serde::{Deserialize, Serialize};
use so_autodiff::Dual;
use so_core::{
    SoError, SoResult, SoRng, validate_finite_slice, validate_non_empty, validate_positive,
    validate_probability,
};
use so_special::{
    bessel_ive, betainc, betaincc, gammainc, gammaincc, lbeta, lgamma, ln_binomial, logaddexp,
    logsumexp, nchisq_cdf, nchisq_sf, norm_ppf,
};

use crate::continuous::{sample_standard_beta, sample_standard_gamma};
use crate::traits::DiscreteDist;

/// Even Bernoulli numbers $B_2, B_4, \dots, B_{12}$ for Euler-Maclaurin Hurwitz zeta.
const BERNOULLI_EVEN_6: [f64; 6] = [
    1.0 / 6.0,
    -1.0 / 30.0,
    1.0 / 42.0,
    -1.0 / 30.0,
    5.0 / 66.0,
    -691.0 / 2730.0,
];

/// Accumulate Shannon entropy $-\sum p_k \ln p_k$ bidirectionally outward from `mode`
/// over `[min_k, max_k]`, guarding against `0.0 * (-inf) = NaN` when log-PMF underflows.
fn mode_centered_entropy<F: Fn(i64) -> f64>(
    log_pmf: F,
    mode: i64,
    min_k: i64,
    max_k: Option<i64>,
    max_steps: i64,
) -> f64 {
    let mut h = 0.0_f64;
    let lp_m = log_pmf(mode);
    if lp_m.is_finite() && lp_m > -700.0 {
        h -= lp_m.exp() * lp_m;
    }
    for step in 1..=max_steps {
        let Some(k) = mode.checked_sub(step) else {
            break;
        };
        if k < min_k {
            break;
        }
        let lp = log_pmf(k);
        if !lp.is_finite() || lp < -700.0 {
            break;
        }
        let pmf = lp.exp();
        let term = -pmf * lp;
        h += term;
        if step >= 2 && pmf <= 1e-17 && term <= f64::EPSILON * h {
            break;
        }
    }
    for step in 1..=max_steps {
        let Some(k) = mode.checked_add(step) else {
            break;
        };
        if max_k.is_some_and(|hi| k > hi) {
            break;
        }
        let lp = log_pmf(k);
        if !lp.is_finite() || lp < -700.0 {
            break;
        }
        let pmf = lp.exp();
        let term = -pmf * lp;
        h += term;
        if step >= 2 && pmf <= 1e-17 && term <= f64::EPSILON * h {
            break;
        }
    }
    h
}

/// Exact floor-rounding midpoint for `lo < hi`, guaranteeing `lo <= mid < hi` even
/// when `lo` and `hi` are negative (unlike `i64::midpoint`, which rounds toward zero
/// and stalls binary search at `(lo, lo + 1)` for negative `lo`).
#[inline]
const fn floor_midpoint(lo: i64, hi: i64) -> i64 {
    let diff = (hi as i128) - (lo as i128);
    (lo as i128 + diff / 2) as i64
}

/// Binary search on a finite integer interval `[lo_init, hi_init]` for the smallest
/// $k$ satisfying `cdf_fn(k) >= p`.
fn discrete_ppf_bounded<F: Fn(i64) -> f64>(cdf_fn: F, p: f64, min_k: i64, max_k: i64) -> i64 {
    if p <= 0.0 || p.is_nan() {
        return min_k;
    }
    if p >= 1.0 {
        return max_k;
    }
    let mut lo = min_k;
    let mut hi = max_k;
    while lo < hi {
        let mid = floor_midpoint(lo, hi);
        if cdf_fn(mid) >= p {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Bracketed binary search on `[min_k, +inf)` for the smallest $k \ge \text{min\_k}$
/// satisfying `cdf_fn(k) >= p`.
fn discrete_ppf_unbounded_above<F: Fn(i64) -> f64>(
    cdf_fn: F,
    p: f64,
    min_k: i64,
    init: i64,
) -> i64 {
    if p <= 0.0 || p.is_nan() {
        return min_k;
    }
    if cdf_fn(min_k) >= p {
        return min_k;
    }
    let mut lo = min_k;
    let mut hi = init.max(min_k.saturating_add(1));
    if cdf_fn(hi) < p {
        let mut step = (hi - min_k).max(1);
        while cdf_fn(hi) < p {
            lo = hi;
            hi = hi.saturating_add(step);
            if hi == i64::MAX {
                break;
            }
            step = step.saturating_mul(2);
        }
    }
    while lo < hi {
        let mid = floor_midpoint(lo, hi);
        if cdf_fn(mid) >= p {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Bracketed binary search on `(-inf, +inf)` for the smallest $k \in \mathbb{Z}$
/// satisfying `cdf_fn(k) >= p`.
fn discrete_ppf_two_sided<F: Fn(i64) -> f64>(cdf_fn: F, p: f64, init: i64) -> i64 {
    if p.is_nan() {
        return init;
    }
    let mut lo = init;
    let mut hi = init;
    let mut step = 1i64;
    if cdf_fn(init) < p {
        while cdf_fn(hi) < p {
            lo = hi;
            hi = hi.saturating_add(step);
            if hi == i64::MAX {
                break;
            }
            step = step.saturating_mul(2);
        }
    } else {
        while cdf_fn(lo) >= p {
            hi = lo;
            lo = lo.saturating_sub(step);
            if lo == i64::MIN {
                break;
            }
            step = step.saturating_mul(2);
        }
    }
    while lo < hi {
        let mid = floor_midpoint(lo, hi);
        if cdf_fn(mid) >= p {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Exact Poisson sampler: Knuth for $\lambda < 30$, Hörmann (1993) PTRD for $\lambda \ge 30$.
pub(crate) fn sample_poisson_rate(lambda: f64, rng: &mut SoRng) -> i64 {
    if lambda <= 0.0 {
        return 0;
    }
    if lambda < 30.0 {
        let limit = (-lambda).exp();
        let mut k = 0i64;
        let mut prod = 1.0_f64;
        loop {
            k += 1;
            prod *= rng.next_f64();
            if prod <= limit {
                return k - 1;
            }
        }
    }
    // Hörmann (1993) PTRD transformed rejection with squeeze.
    let slam = lambda.sqrt();
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let v_r = 0.9277 - 3.6224 / (b - 2.0);
    let ln_lam = lambda.ln();
    loop {
        let mut v = rng.next_f64();
        if v <= 0.86 * v_r {
            let u = v / v_r - 0.43;
            let k = ((2.0 * a / (0.5 - u.abs()) + b) * u + lambda + 0.445).floor();
            return k as i64;
        }
        let u = if v >= v_r {
            rng.next_f64() - 0.5
        } else {
            let raw = v / v_r - 0.93;
            let mapped = 0.5_f64.copysign(raw) - raw;
            v = rng.next_f64() * v_r;
            mapped
        };
        let us = 0.5 - u.abs();
        if us < 0.013 && v > us {
            continue;
        }
        let kf = ((2.0 * a / us + b) * u + lambda + 0.445).floor();
        if kf < 0.0 || v <= 0.0 {
            continue;
        }
        let lhs = (v * inv_alpha / (a / (us * us) + b)).ln();
        let rhs = -lambda + kf * ln_lam - lgamma(kf + 1.0);
        if lhs <= rhs {
            return kf as i64;
        }
    }
}

/// Exact geometric waiting-time Binomial sampler for $n p < 12$ and $p \le 0.5$.
fn sample_binomial_waiting(n: u64, p: f64, rng: &mut SoRng) -> u64 {
    if n == 0 || p <= 0.0 {
        return 0;
    }
    if p >= 1.0 {
        return n;
    }
    let ln_q = (-p).ln_1p();
    let mut count = 0u64;
    let mut pos = 0u64;
    loop {
        let e = rng.standard_exponential();
        let skip = (-e / ln_q).floor();
        if !skip.is_finite() || skip >= (n - pos) as f64 {
            break;
        }
        let step = (skip as u64) + 1;
        if pos + step > n {
            break;
        }
        pos += step;
        count += 1;
    }
    count
}

/// Exact Binomial sampler: waiting-time for small $n \min(p, 1-p) < 12$, iterative
/// Beta order-statistic reduction (Devroye 1986, $O(\log\log n)$) for arbitrary $n$.
pub(crate) fn sample_binomial_count(n: u64, p: f64, rng: &mut SoRng) -> u64 {
    if n == 0 || p <= 0.0 {
        return 0;
    }
    if p >= 1.0 {
        return n;
    }
    let mut rem_n = n;
    let mut rem_p = p;
    let mut total = 0u64;
    while rem_n > 0 && rem_p > 0.0 && rem_p < 1.0 {
        let q = rem_p.min(1.0 - rem_p);
        if (rem_n as f64) * q < 12.0 {
            let draw = if rem_p <= 0.5 {
                sample_binomial_waiting(rem_n, rem_p, rng)
            } else {
                rem_n - sample_binomial_waiting(rem_n, 1.0 - rem_p, rng)
            };
            total += draw;
            return total;
        }
        let k = (((rem_n + 1) as f64) * rem_p)
            .floor()
            .clamp(1.0, rem_n as f64) as u64;
        let y = sample_standard_beta(k as f64, (rem_n + 1 - k) as f64, rng);
        if y <= rem_p {
            total += k;
            rem_n -= k;
            rem_p = ((rem_p - y) / (1.0 - y)).clamp(0.0, 1.0);
        } else {
            rem_n = k - 1;
            rem_p = (rem_p / y).clamp(0.0, 1.0);
        }
    }
    if rem_p >= 1.0 {
        total += rem_n;
    }
    total
}

/// Euler-Maclaurin Hurwitz zeta $\zeta(s, q) = \sum_{k=0}^\infty (q + k)^{-s}$
/// for $s > 1, q > 0$ accurate to full `f64` precision.
fn hurwitz_zeta(s: f64, q: f64) -> f64 {
    const N: usize = 16;
    let mut total = 0.0_f64;
    for k in 0..N {
        total += (q + (k as f64)).powf(-s);
    }
    let m = q + (N as f64);
    total += m.powf(1.0 - s) / (s - 1.0) + 0.5 * m.powf(-s);
    let mut prod = s;
    let mut m_pow = m.powf(-s - 1.0);
    let inv_m2 = 1.0 / (m * m);
    let mut fact = 2.0_f64;
    for (idx, &b2k) in BERNOULLI_EVEN_6.iter().enumerate() {
        let k = idx + 1;
        if k > 1 {
            let kf = k as f64;
            prod *= (s + 2.0 * kf - 3.0) * (s + 2.0 * kf - 2.0);
            fact *= (2.0 * kf - 1.0) * (2.0 * kf);
            m_pow *= inv_m2;
        }
        total += (b2k / fact) * prod * m_pow;
    }
    total
}

/// Forward-mode [`Dual`] Riemann zeta evaluating $(\zeta(s), \zeta'(s))$ simultaneously
/// via Euler-Maclaurin for exact Zipf Shannon entropy.
fn riemann_zeta_dual(s: Dual) -> Dual {
    const N: usize = 16;
    let mut total = Dual::constant(0.0);
    for k in 1..=N {
        total += Dual::constant(k as f64).pow(-s);
    }
    let m = Dual::constant((N + 1) as f64);
    total += m.pow(Dual::constant(1.0) - s) / (s - 1.0) + m.pow(-s) * 0.5;
    let mut prod = s;
    let mut m_pow = m.pow(-s - 1.0);
    let inv_m2 = 1.0 / (((N + 1) as f64) * ((N + 1) as f64));
    let mut fact = 2.0_f64;
    for (idx, &b2k) in BERNOULLI_EVEN_6.iter().enumerate() {
        let k = idx + 1;
        if k > 1 {
            let kf = k as f64;
            prod *= (s + (2.0 * kf - 3.0)) * (s + (2.0 * kf - 2.0));
            fact *= (2.0 * kf - 1.0) * (2.0 * kf);
            m_pow *= inv_m2;
        }
        total += prod * m_pow * (b2k / fact);
    }
    total
}

// =============================================================================
// 1. Bernoulli
// =============================================================================

/// Bernoulli distribution on $\{0, 1\}$ with success probability $p \in [0, 1]$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Bernoulli {
    p: f64,
}

impl Bernoulli {
    /// Construct $\text{Bernoulli}(p)$ with $p \in [0, 1]$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if $p \notin [0, 1]$.
    pub fn new(p: f64) -> SoResult<Self> {
        validate_probability("p", p)?;
        Ok(Self { p })
    }

    /// Success probability $p \in [0, 1]$.
    #[must_use]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

impl DiscreteDist for Bernoulli {
    fn log_pmf(&self, k: i64) -> f64 {
        match k {
            0 => {
                if self.p == 1.0 {
                    f64::NEG_INFINITY
                } else {
                    (-self.p).ln_1p()
                }
            }
            1 => {
                if self.p == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    self.p.ln()
                }
            }
            _ => f64::NEG_INFINITY,
        }
    }

    fn cdf(&self, k: i64) -> f64 {
        match k {
            ..0 => 0.0,
            0 => 1.0 - self.p,
            _ => 1.0,
        }
    }

    fn sf(&self, k: i64) -> f64 {
        match k {
            ..0 => 1.0,
            0 => self.p,
            _ => 0.0,
        }
    }

    fn ppf(&self, prob: f64) -> i64 {
        if prob <= 1.0 - self.p || prob.is_nan() {
            0
        } else {
            1
        }
    }

    fn mean(&self) -> Option<f64> {
        Some(self.p)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.p * (1.0 - self.p))
    }

    fn entropy(&self) -> f64 {
        if self.p == 0.0 || self.p == 1.0 {
            0.0
        } else {
            -self.p * self.p.ln() - (1.0 - self.p) * (-self.p).ln_1p()
        }
    }

    fn support(&self) -> (i64, Option<i64>) {
        (0, Some(1))
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        i64::from(rng.next_f64() < self.p)
    }
}

// =============================================================================
// 2. Binomial
// =============================================================================

/// Binomial distribution $\text{Binomial}(n, p)$ on $\{0, \dots, n\}$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Binomial {
    n: u64,
    p: f64,
}

impl Binomial {
    /// Construct $\text{Binomial}(n, p)$ with $n \le \text{i64::MAX}$ and $p \in [0, 1]$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(n: u64, p: f64) -> SoResult<Self> {
        if n > i64::MAX as u64 {
            return Err(SoError::InvalidInput(format!(
                "Binomial `n` exceeds i64::MAX: {n}"
            )));
        }
        validate_probability("p", p)?;
        Ok(Self { n, p })
    }

    /// Number of trials $n$.
    #[must_use]
    pub const fn n(&self) -> u64 {
        self.n
    }

    /// Per-trial success probability $p \in [0, 1]$.
    #[must_use]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

impl DiscreteDist for Binomial {
    fn log_pmf(&self, k: i64) -> f64 {
        if k < 0 || (k as u64) > self.n {
            return f64::NEG_INFINITY;
        }
        let ku = k as u64;
        if self.p == 0.0 {
            return if ku == 0 { 0.0 } else { f64::NEG_INFINITY };
        }
        if self.p == 1.0 {
            return if ku == self.n { 0.0 } else { f64::NEG_INFINITY };
        }
        ln_binomial(self.n, ku)
            + (ku as f64) * self.p.ln()
            + ((self.n - ku) as f64) * (-self.p).ln_1p()
    }

    fn cdf(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        let ku = k as u64;
        if ku >= self.n {
            return 1.0;
        }
        if self.p == 0.0 {
            return 1.0;
        }
        if self.p == 1.0 {
            return 0.0;
        }
        betaincc((ku + 1) as f64, (self.n - ku) as f64, self.p)
    }

    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            return 1.0;
        }
        let ku = k as u64;
        if ku >= self.n {
            return 0.0;
        }
        if self.p == 0.0 {
            return 0.0;
        }
        if self.p == 1.0 {
            return 1.0;
        }
        betainc((ku + 1) as f64, (self.n - ku) as f64, self.p)
    }

    fn ppf(&self, prob: f64) -> i64 {
        discrete_ppf_bounded(|k| self.cdf(k), prob, 0, self.n as i64)
    }

    fn mean(&self) -> Option<f64> {
        Some((self.n as f64) * self.p)
    }

    fn variance(&self) -> Option<f64> {
        Some((self.n as f64) * self.p * (1.0 - self.p))
    }

    fn entropy(&self) -> f64 {
        if self.n == 0 || self.p == 0.0 || self.p == 1.0 {
            return 0.0;
        }
        let npq = (self.n as f64) * self.p * (1.0 - self.p);
        if self.n > 10_000 && npq > 100.0 {
            return 0.5 * (2.0 * PI * E * npq).ln();
        }
        let mode = (((self.n + 1) as f64) * self.p).floor() as i64;
        let mode = mode.clamp(0, self.n as i64);
        mode_centered_entropy(|k| self.log_pmf(k), mode, 0, Some(self.n as i64), 200_000)
    }

    fn support(&self) -> (i64, Option<i64>) {
        (0, Some(self.n as i64))
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        sample_binomial_count(self.n, self.p, rng) as i64
    }
}

// =============================================================================
// 3. BetaBinomial
// =============================================================================

/// Beta-Binomial compound distribution on $\{0, \dots, n\}$ with parameters $\alpha > 0, \beta > 0$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BetaBinomial {
    n: u64,
    alpha: f64,
    beta: f64,
}

impl BetaBinomial {
    /// Construct $\text{BetaBinomial}(n, \alpha, \beta)$ with $n \le \text{i64::MAX}$ and $\alpha, \beta > 0$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(n: u64, alpha: f64, beta: f64) -> SoResult<Self> {
        if n > i64::MAX as u64 {
            return Err(SoError::InvalidInput(format!(
                "BetaBinomial `n` exceeds i64::MAX: {n}"
            )));
        }
        validate_positive("alpha", alpha)?;
        validate_positive("beta", beta)?;
        Ok(Self { n, alpha, beta })
    }

    /// Number of trials $n$.
    #[must_use]
    pub const fn n(&self) -> u64 {
        self.n
    }

    /// First Beta shape parameter $\alpha > 0$.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Second Beta shape parameter $\beta > 0$.
    #[must_use]
    pub const fn beta(&self) -> f64 {
        self.beta
    }

    fn log_tail_sum(&self, start: u64, end: u64) -> f64 {
        let mut logs = Vec::with_capacity((end - start + 1) as usize);
        for k in start..=end {
            logs.push(self.log_pmf(k as i64));
        }
        logsumexp(&logs)
    }
}

impl DiscreteDist for BetaBinomial {
    fn log_pmf(&self, k: i64) -> f64 {
        if k < 0 || (k as u64) > self.n {
            return f64::NEG_INFINITY;
        }
        let ku = k as u64;
        ln_binomial(self.n, ku)
            + lbeta((ku as f64) + self.alpha, ((self.n - ku) as f64) + self.beta)
            - lbeta(self.alpha, self.beta)
    }

    fn cdf(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        let ku = k as u64;
        if ku >= self.n {
            return 1.0;
        }
        if ku <= self.n / 2 {
            self.log_tail_sum(0, ku).exp().clamp(0.0, 1.0)
        } else {
            (1.0 - self.log_tail_sum(ku + 1, self.n).exp()).clamp(0.0, 1.0)
        }
    }

    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            return 1.0;
        }
        let ku = k as u64;
        if ku >= self.n {
            return 0.0;
        }
        if ku >= self.n / 2 {
            self.log_tail_sum(ku + 1, self.n).exp().clamp(0.0, 1.0)
        } else {
            (1.0 - self.log_tail_sum(0, ku).exp()).clamp(0.0, 1.0)
        }
    }

    fn ppf(&self, prob: f64) -> i64 {
        discrete_ppf_bounded(|k| self.cdf(k), prob, 0, self.n as i64)
    }

    fn mean(&self) -> Option<f64> {
        Some((self.n as f64) * self.alpha / (self.alpha + self.beta))
    }

    fn variance(&self) -> Option<f64> {
        let nf = self.n as f64;
        let ab = self.alpha + self.beta;
        Some(nf * self.alpha * self.beta * (ab + nf) / (ab * ab * (ab + 1.0)))
    }

    fn entropy(&self) -> f64 {
        let mut h = 0.0_f64;
        for k in 0..=self.n {
            let lp = self.log_pmf(k as i64);
            if lp.is_finite() {
                h -= lp.exp() * lp;
            }
        }
        h
    }

    fn support(&self) -> (i64, Option<i64>) {
        (0, Some(self.n as i64))
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        let p = sample_standard_beta(self.alpha, self.beta, rng);
        sample_binomial_count(self.n, p, rng) as i64
    }
}

// =============================================================================
// 4. Poisson
// =============================================================================

/// Poisson distribution on $\{0, 1, 2, \dots\}$ with rate $\lambda > 0$.
///
/// Uses Knuth's algorithm for $\lambda < 30$ and Hörmann's (1993) PTRD rejection
/// sampler for $\lambda \ge 30$, with exact incomplete-gamma CDF and SF.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Poisson {
    lambda: f64,
}

impl Poisson {
    /// Construct $\text{Poisson}(\lambda)$ with `lambda > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `lambda <= 0`.
    pub fn new(lambda: f64) -> SoResult<Self> {
        validate_positive("lambda", lambda)?;
        Ok(Self { lambda })
    }

    /// Rate (mean and variance) parameter $\lambda > 0$.
    #[must_use]
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }
}

impl DiscreteDist for Poisson {
    fn log_pmf(&self, k: i64) -> f64 {
        if k < 0 {
            return f64::NEG_INFINITY;
        }
        let kf = k as f64;
        kf * self.lambda.ln() - self.lambda - lgamma(kf + 1.0)
    }

    fn cdf(&self, k: i64) -> f64 {
        if k < 0 {
            0.0
        } else {
            gammaincc((k as f64) + 1.0, self.lambda)
        }
    }

    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            1.0
        } else {
            gammainc((k as f64) + 1.0, self.lambda)
        }
    }

    fn ppf(&self, p: f64) -> i64 {
        if p <= 0.0 || p.is_nan() {
            return 0;
        }
        let z = norm_ppf(p.clamp(1e-15, 1.0 - 1e-15));
        let init = (self.lambda + self.lambda.sqrt() * z).round().max(0.0) as i64;
        discrete_ppf_unbounded_above(|k| self.cdf(k), p, 0, init)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.lambda)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.lambda)
    }

    fn entropy(&self) -> f64 {
        if self.lambda > 1e4 {
            let inv = 1.0 / self.lambda;
            return 0.5 * (2.0 * PI * E * self.lambda).ln()
                - inv * (1.0 / 12.0 + inv * (1.0 / 24.0 + inv * (19.0 / 360.0)));
        }
        let mode = self.lambda.floor() as i64;
        mode_centered_entropy(|k| self.log_pmf(k), mode, 0, None, 200_000)
    }

    fn support(&self) -> (i64, Option<i64>) {
        (0, None)
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        sample_poisson_rate(self.lambda, rng)
    }
}

// =============================================================================
// 5. NegativeBinomial
// =============================================================================

/// Negative Binomial distribution counting failures $k \in \{0, 1, 2, \dots\}$
/// before $r > 0$ successes with per-trial success probability $p \in (0, 1]$
/// (matching `scipy.stats.nbinom(n=r, p=p)`).
///
/// Also supports the NB2 GLM mean-dispersion parameterization
/// (`from_mean_dispersion(mu, alpha)` where $\operatorname{Var}(X) = \mu + \alpha \mu^2$).
/// Cancellation-free $\frac{\ln(1 + u)}{u}$ for $u \ge 0$.
#[inline]
fn log1p_over_x(u: f64) -> f64 {
    if u.abs() < 1e-4 {
        1.0 + u * (-0.5 + u * (1.0 / 3.0 + u * (-0.25 + u * (0.2 - u / 6.0))))
    } else {
        u.ln_1p() / u
    }
}

/// Stirling residual $\Delta(x) = \ln\Gamma(x) - ((x - 0.5)\ln x - x + \frac{1}{2}\ln(2\pi))$
/// for $x \ge 10$, overflow-safe up to `f64::MAX`.
#[inline]
fn stirling_delta_nb(x: f64) -> f64 {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    inv * (1.0 / 12.0 + inv2 * (-1.0 / 360.0 + inv2 * (1.0 / 1260.0 - inv2 / 1680.0)))
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NegativeBinomial {
    r: f64,
    p: f64,
    q: f64,
}

impl NegativeBinomial {
    /// Construct $\text{NegativeBinomial}(r, p)$ with `r > 0` and `p in (0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(r: f64, p: f64) -> SoResult<Self> {
        validate_positive("r", r)?;
        validate_probability("p", p)?;
        if p == 0.0 {
            return Err(SoError::InvalidInput(
                "NegativeBinomial requires p > 0".to_owned(),
            ));
        }
        Ok(Self { r, p, q: 1.0 - p })
    }

    /// Construct NB2 count-model parameterization with mean `mu > 0` and dispersion
    /// `alpha > 0` ($\operatorname{Var}(X) = \mu + \alpha \mu^2$, i.e. $r = 1/\alpha$,
    /// $p = 1 / (1 + \alpha\mu)$, $q = \alpha\mu / (1 + \alpha\mu)$).
    ///
    /// Retains complementary failure probability $q = 1 - p$ directly without
    /// $1 - p$ cancellation so $\alpha \to 0^+$ converges smoothly to $\text{Poisson}(\mu)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn from_mean_dispersion(mu: f64, alpha: f64) -> SoResult<Self> {
        validate_positive("mu", mu)?;
        validate_positive("alpha", alpha)?;
        let r = 1.0 / alpha;
        if !r.is_finite() {
            return Err(SoError::InvalidInput(format!(
                "NegativeBinomial alpha = {alpha} underflows finite r = 1 / alpha"
            )));
        }
        let am = alpha * mu;
        let (p, q) = if am <= 1.0 {
            (1.0 / (1.0 + am), am / (1.0 + am))
        } else {
            let inv_am = 1.0 / am;
            (inv_am / (1.0 + inv_am), 1.0 / (1.0 + inv_am))
        };
        if p == 0.0 || !p.is_finite() || !q.is_finite() {
            return Err(SoError::InvalidInput(
                "NegativeBinomial from_mean_dispersion parameters underflow p to 0".to_owned(),
            ));
        }
        Ok(Self { r, p, q })
    }

    /// Number-of-successes (dispersion inverse) parameter $r > 0$.
    #[must_use]
    pub const fn r(&self) -> f64 {
        self.r
    }

    /// Success probability $p \in (0, 1]$.
    #[must_use]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

impl DiscreteDist for NegativeBinomial {
    fn log_pmf(&self, k: i64) -> f64 {
        if k < 0 {
            return f64::NEG_INFINITY;
        }
        if self.q == 0.0 {
            return if k == 0 { 0.0 } else { f64::NEG_INFINITY };
        }
        let kf = k as f64;
        if self.q < 1e-4 {
            // Cancellation-free NB2 / small-q form converging smoothly to Poisson(mu).
            let u = self.q / self.p;
            let mu = self.r * u;
            let rising = if k == 0 {
                0.0
            } else if k <= 256 {
                let mut s = 0.0_f64;
                for j in 0..k {
                    s += ((j as f64) / self.r).ln_1p();
                }
                s
            } else if self.r >= 10.0 {
                let v = kf / self.r;
                let ln1p_m = if v < 1e-3 {
                    -v * v * (0.5 - v / 3.0 + 0.25 * v * v - 0.2 * v.powi(3) + v.powi(4) / 6.0)
                } else {
                    v.ln_1p() - v
                };
                self.r * ln1p_m
                    + (kf - 0.5) * v.ln_1p()
                    + (stirling_delta_nb(kf + self.r) - stirling_delta_nb(self.r))
            } else {
                lgamma(kf + self.r) - lgamma(self.r) - kf * self.r.ln()
            };
            let k_term = if k == 0 {
                0.0
            } else {
                kf * mu.ln() - kf * u.ln_1p() - lgamma(kf + 1.0)
            };
            return rising + k_term - mu * log1p_over_x(u);
        }
        lgamma(kf + self.r) - lgamma(kf + 1.0) - lgamma(self.r)
            + self.r * (-self.q).ln_1p()
            + kf * self.q.ln()
    }

    fn cdf(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        if self.q == 0.0 {
            return 1.0;
        }
        if self.q <= 0.5 {
            betaincc((k as f64) + 1.0, self.r, self.q)
        } else {
            betainc(self.r, (k as f64) + 1.0, self.p)
        }
    }

    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            return 1.0;
        }
        if self.q == 0.0 {
            return 0.0;
        }
        if self.q <= 0.5 {
            betainc((k as f64) + 1.0, self.r, self.q)
        } else {
            betaincc(self.r, (k as f64) + 1.0, self.p)
        }
    }

    fn ppf(&self, prob: f64) -> i64 {
        if prob <= 0.0 || prob.is_nan() || self.q == 0.0 {
            return 0;
        }
        let m = self.r * (self.q / self.p);
        let sd = (m / self.p).sqrt();
        let z = norm_ppf(prob.clamp(1e-15, 1.0 - 1e-15));
        let init = (m + sd * z).round().max(0.0) as i64;
        discrete_ppf_unbounded_above(|k| self.cdf(k), prob, 0, init)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.r * (self.q / self.p))
    }

    fn variance(&self) -> Option<f64> {
        Some((self.r * (self.q / self.p)) / self.p)
    }

    fn entropy(&self) -> f64 {
        if self.q == 0.0 {
            return 0.0;
        }
        let mode = if self.r > 1.0 {
            ((self.r - 1.0) * (self.q / self.p)).floor() as i64
        } else {
            0
        };
        mode_centered_entropy(|k| self.log_pmf(k), mode, 0, None, 500_000)
    }

    fn support(&self) -> (i64, Option<i64>) {
        (0, None)
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        if self.q == 0.0 {
            return 0;
        }
        let gamma_rate = self.p / self.q;
        let lam = sample_standard_gamma(self.r, rng) / gamma_rate;
        sample_poisson_rate(lam, rng)
    }
}

// =============================================================================
// 6. ZeroInflatedPoisson (ZIP)
// =============================================================================

/// Zero-Inflated Poisson (ZIP) distribution with structural-zero probability
/// $\pi \in [0, 1)$ and Poisson rate $\lambda > 0$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ZeroInflatedPoisson {
    pi: f64,
    lambda: f64,
}

impl ZeroInflatedPoisson {
    /// Construct $\text{ZIP}(\pi, \lambda)$ with `pi in [0, 1)` and `lambda > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(pi: f64, lambda: f64) -> SoResult<Self> {
        validate_probability("pi", pi)?;
        if pi >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "ZeroInflatedPoisson requires pi < 1, got {pi}"
            )));
        }
        validate_positive("lambda", lambda)?;
        Ok(Self { pi, lambda })
    }

    /// Structural zero probability $\pi \in [0, 1)$.
    #[must_use]
    pub const fn pi(&self) -> f64 {
        self.pi
    }

    /// Poisson count rate $\lambda > 0$.
    #[must_use]
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }
}

impl DiscreteDist for ZeroInflatedPoisson {
    fn log_pmf(&self, k: i64) -> f64 {
        if k < 0 {
            return f64::NEG_INFINITY;
        }
        let ln_om_pi = (-self.pi).ln_1p();
        if k == 0 {
            if self.pi == 0.0 {
                -self.lambda
            } else {
                logaddexp(self.pi.ln(), ln_om_pi - self.lambda)
            }
        } else {
            let kf = k as f64;
            ln_om_pi + kf * self.lambda.ln() - self.lambda - lgamma(kf + 1.0)
        }
    }

    fn cdf(&self, k: i64) -> f64 {
        if k < 0 {
            0.0
        } else {
            self.pi + (1.0 - self.pi) * gammaincc((k as f64) + 1.0, self.lambda)
        }
    }

    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            1.0
        } else {
            (1.0 - self.pi) * gammainc((k as f64) + 1.0, self.lambda)
        }
    }

    fn ppf(&self, p: f64) -> i64 {
        if p <= self.cdf(0) || p.is_nan() {
            return 0;
        }
        let init = self.lambda.round().max(1.0) as i64;
        discrete_ppf_unbounded_above(|k| self.cdf(k), p, 0, init)
    }

    fn mean(&self) -> Option<f64> {
        Some((1.0 - self.pi) * self.lambda)
    }

    fn variance(&self) -> Option<f64> {
        Some((1.0 - self.pi) * self.lambda * (1.0 + self.pi * self.lambda))
    }

    fn entropy(&self) -> f64 {
        let lp0 = self.log_pmf(0);
        let h0 = if lp0.is_finite() && lp0 > -700.0 {
            -lp0.exp() * lp0
        } else {
            0.0
        };
        let mode = self.lambda.floor().max(1.0) as i64;
        h0 + mode_centered_entropy(|k| self.log_pmf(k), mode, 1, None, 200_000)
    }

    fn support(&self) -> (i64, Option<i64>) {
        (0, None)
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        if rng.next_f64() < self.pi {
            0
        } else {
            sample_poisson_rate(self.lambda, rng)
        }
    }
}

// =============================================================================
// 7. ZeroInflatedNegBin (ZINB)
// =============================================================================

/// Zero-Inflated Negative Binomial (ZINB) distribution with structural-zero
/// probability $\pi \in [0, 1)$ and Negative Binomial parameters $(r > 0, p \in (0, 1])$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ZeroInflatedNegBin {
    pi: f64,
    r: f64,
    p: f64,
    q: f64,
}

impl ZeroInflatedNegBin {
    /// Construct $\text{ZINB}(\pi, r, p)$ with `pi in [0, 1)`, `r > 0`, `p in (0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(pi: f64, r: f64, p: f64) -> SoResult<Self> {
        validate_probability("pi", pi)?;
        if pi >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "ZeroInflatedNegBin requires pi < 1, got {pi}"
            )));
        }
        let nb = NegativeBinomial::new(r, p)?;
        Ok(Self {
            pi,
            r: nb.r,
            p: nb.p,
            q: nb.q,
        })
    }

    /// Construct ZINB using NB2 mean-dispersion parameters (`pi`, `mu > 0`, `alpha > 0`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn from_mean_dispersion(pi: f64, mu: f64, alpha: f64) -> SoResult<Self> {
        validate_probability("pi", pi)?;
        if pi >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "ZeroInflatedNegBin requires pi < 1, got {pi}"
            )));
        }
        let nb = NegativeBinomial::from_mean_dispersion(mu, alpha)?;
        Ok(Self {
            pi,
            r: nb.r,
            p: nb.p,
            q: nb.q,
        })
    }

    /// Structural zero probability $\pi \in [0, 1)$.
    #[must_use]
    pub const fn pi(&self) -> f64 {
        self.pi
    }

    /// Negative Binomial dispersion-inverse parameter $r > 0$.
    #[must_use]
    pub const fn r(&self) -> f64 {
        self.r
    }

    /// Negative Binomial success probability $p \in (0, 1]$.
    #[must_use]
    pub const fn p(&self) -> f64 {
        self.p
    }

    #[inline]
    const fn base(&self) -> NegativeBinomial {
        NegativeBinomial {
            r: self.r,
            p: self.p,
            q: self.q,
        }
    }
}

impl DiscreteDist for ZeroInflatedNegBin {
    fn log_pmf(&self, k: i64) -> f64 {
        if k < 0 {
            return f64::NEG_INFINITY;
        }
        let ln_om_pi = (-self.pi).ln_1p();
        let nb_lp = self.base().log_pmf(k);
        if k == 0 {
            if self.pi == 0.0 {
                nb_lp
            } else {
                logaddexp(self.pi.ln(), ln_om_pi + nb_lp)
            }
        } else {
            ln_om_pi + nb_lp
        }
    }

    fn cdf(&self, k: i64) -> f64 {
        if k < 0 {
            0.0
        } else {
            self.pi + (1.0 - self.pi) * self.base().cdf(k)
        }
    }

    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            1.0
        } else {
            (1.0 - self.pi) * self.base().sf(k)
        }
    }

    fn ppf(&self, prob: f64) -> i64 {
        if prob <= self.cdf(0) || prob.is_nan() {
            return 0;
        }
        let init = self
            .base()
            .ppf(((prob - self.pi) / (1.0 - self.pi)).clamp(0.0, 1.0));
        discrete_ppf_unbounded_above(|k| self.cdf(k), prob, 0, init.max(1))
    }

    fn mean(&self) -> Option<f64> {
        Some((1.0 - self.pi) * self.r * (self.q / self.p))
    }

    fn variance(&self) -> Option<f64> {
        let nb_mean = self.r * (self.q / self.p);
        let nb_var = nb_mean / self.p;
        Some((1.0 - self.pi) * (nb_var + self.pi * nb_mean * nb_mean))
    }

    fn entropy(&self) -> f64 {
        let lp0 = self.log_pmf(0);
        let h0 = if lp0.is_finite() && lp0 > -700.0 {
            -lp0.exp() * lp0
        } else {
            0.0
        };
        let mode = if self.r > 1.0 {
            ((self.r - 1.0) * (1.0 - self.p) / self.p).floor().max(1.0) as i64
        } else {
            1
        };
        h0 + mode_centered_entropy(|k| self.log_pmf(k), mode, 1, None, 500_000)
    }

    fn support(&self) -> (i64, Option<i64>) {
        (0, None)
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        if rng.next_f64() < self.pi {
            0
        } else {
            self.base().sample(rng)
        }
    }
}

// =============================================================================
// 8. Geometric (SciPy trials convention: k >= 1)
// =============================================================================

/// Geometric distribution counting the number of Bernoulli trials $k \in \{1, 2, \dots\}$
/// until the first success, with $p \in (0, 1]$ (matching `scipy.stats.geom(p)`).
///
/// For the 0-based failures convention, use [`NegativeBinomial::new`]`(1.0, p)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Geometric {
    p: f64,
}

impl Geometric {
    /// Construct $\text{Geometric}(p)$ with $p \in (0, 1]$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if $p \notin (0, 1]$.
    pub fn new(p: f64) -> SoResult<Self> {
        validate_probability("p", p)?;
        if p == 0.0 {
            return Err(SoError::InvalidInput("Geometric requires p > 0".to_owned()));
        }
        Ok(Self { p })
    }

    /// Success probability $p \in (0, 1]$.
    #[must_use]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

impl DiscreteDist for Geometric {
    fn log_pmf(&self, k: i64) -> f64 {
        if k < 1 {
            return f64::NEG_INFINITY;
        }
        if self.p == 1.0 {
            return if k == 1 { 0.0 } else { f64::NEG_INFINITY };
        }
        ((k - 1) as f64) * (-self.p).ln_1p() + self.p.ln()
    }

    fn cdf(&self, k: i64) -> f64 {
        if k < 1 {
            return 0.0;
        }
        if self.p == 1.0 {
            return 1.0;
        }
        -((k as f64) * (-self.p).ln_1p()).exp_m1()
    }

    fn sf(&self, k: i64) -> f64 {
        if k < 1 {
            return 1.0;
        }
        if self.p == 1.0 {
            return 0.0;
        }
        ((k as f64) * (-self.p).ln_1p()).exp()
    }

    fn ppf(&self, prob: f64) -> i64 {
        if prob <= 0.0 || prob.is_nan() || self.p == 1.0 {
            return 1;
        }
        if prob >= 1.0 {
            return i64::MAX;
        }
        let k = ((-prob).ln_1p() / (-self.p).ln_1p()).ceil().max(1.0) as i64;
        if k > 1 && self.cdf(k - 1) >= prob {
            k - 1
        } else if self.cdf(k) < prob {
            k + 1
        } else {
            k
        }
    }

    fn mean(&self) -> Option<f64> {
        Some(1.0 / self.p)
    }

    fn variance(&self) -> Option<f64> {
        Some((1.0 - self.p) / (self.p * self.p))
    }

    fn entropy(&self) -> f64 {
        if self.p == 1.0 {
            0.0
        } else {
            (-(1.0 - self.p) * (-self.p).ln_1p() - self.p * self.p.ln()) / self.p
        }
    }

    fn support(&self) -> (i64, Option<i64>) {
        (1, None)
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        if self.p == 1.0 {
            return 1;
        }
        let e = rng.standard_exponential();
        let ln_q = (-self.p).ln_1p();
        1 + (-e / ln_q).floor() as i64
    }
}

// =============================================================================
// 9. Hypergeometric
// =============================================================================

/// Hypergeometric distribution counting successes drawn without replacement
/// from a finite population of size `population` ($N$) containing `successes` ($K$)
/// in `draws` ($n$) trials.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hypergeometric {
    population: u64,
    successes: u64,
    draws: u64,
}

impl Hypergeometric {
    /// Construct $\text{Hypergeometric}(N, K, n)$ with $K \le N, n \le N \le \text{i64::MAX}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `successes > population`, `draws > population`,
    /// or `population > i64::MAX`.
    pub fn new(population: u64, successes: u64, draws: u64) -> SoResult<Self> {
        if population > i64::MAX as u64 {
            return Err(SoError::InvalidInput(format!(
                "Hypergeometric `population` exceeds i64::MAX: {population}"
            )));
        }
        if successes > population {
            return Err(SoError::InvalidInput(format!(
                "Hypergeometric requires successes ({successes}) <= population ({population})"
            )));
        }
        if draws > population {
            return Err(SoError::InvalidInput(format!(
                "Hypergeometric requires draws ({draws}) <= population ({population})"
            )));
        }
        Ok(Self {
            population,
            successes,
            draws,
        })
    }

    /// Total population size $N$.
    #[must_use]
    pub const fn population(&self) -> u64 {
        self.population
    }

    /// Total success items $K$ in the population.
    #[must_use]
    pub const fn successes(&self) -> u64 {
        self.successes
    }

    /// Number of draws without replacement $n$.
    #[must_use]
    pub const fn draws(&self) -> u64 {
        self.draws
    }

    #[inline]
    fn min_k(&self) -> u64 {
        (self.draws + self.successes).saturating_sub(self.population)
    }

    #[inline]
    fn max_k(&self) -> u64 {
        self.draws.min(self.successes)
    }

    fn log_range_sum(&self, start: u64, end: u64) -> f64 {
        let mut logs = Vec::with_capacity((end - start + 1) as usize);
        for k in start..=end {
            logs.push(self.log_pmf(k as i64));
        }
        logsumexp(&logs)
    }
}

impl DiscreteDist for Hypergeometric {
    fn log_pmf(&self, k: i64) -> f64 {
        if k < 0 {
            return f64::NEG_INFINITY;
        }
        let ku = k as u64;
        if !(self.min_k()..=self.max_k()).contains(&ku) {
            return f64::NEG_INFINITY;
        }
        ln_binomial(self.successes, ku)
            + ln_binomial(self.population - self.successes, self.draws - ku)
            - ln_binomial(self.population, self.draws)
    }

    fn cdf(&self, k: i64) -> f64 {
        let lo = self.min_k();
        let hi = self.max_k();
        if k < lo as i64 {
            return 0.0;
        }
        let ku = k as u64;
        if ku >= hi {
            return 1.0;
        }
        if ku - lo <= hi - ku {
            self.log_range_sum(lo, ku).exp().clamp(0.0, 1.0)
        } else {
            (1.0 - self.log_range_sum(ku + 1, hi).exp()).clamp(0.0, 1.0)
        }
    }

    fn sf(&self, k: i64) -> f64 {
        let lo = self.min_k();
        let hi = self.max_k();
        if k < lo as i64 {
            return 1.0;
        }
        let ku = k as u64;
        if ku >= hi {
            return 0.0;
        }
        if hi - ku <= ku - lo {
            self.log_range_sum(ku + 1, hi).exp().clamp(0.0, 1.0)
        } else {
            (1.0 - self.log_range_sum(lo, ku).exp()).clamp(0.0, 1.0)
        }
    }

    fn ppf(&self, p: f64) -> i64 {
        discrete_ppf_bounded(|k| self.cdf(k), p, self.min_k() as i64, self.max_k() as i64)
    }

    fn mean(&self) -> Option<f64> {
        if self.population == 0 {
            Some(0.0)
        } else {
            Some((self.draws as f64) * (self.successes as f64) / (self.population as f64))
        }
    }

    fn variance(&self) -> Option<f64> {
        if self.population <= 1 {
            return Some(0.0);
        }
        let n = self.draws as f64;
        let big_n = self.population as f64;
        let big_k = self.successes as f64;
        Some(n * (big_k / big_n) * ((big_n - big_k) / big_n) * ((big_n - n) / (big_n - 1.0)))
    }

    fn entropy(&self) -> f64 {
        let mut h = 0.0_f64;
        for k in self.min_k()..=self.max_k() {
            let lp = self.log_pmf(k as i64);
            if lp.is_finite() {
                h -= lp.exp() * lp;
            }
        }
        h
    }

    fn support(&self) -> (i64, Option<i64>) {
        (self.min_k() as i64, Some(self.max_k() as i64))
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        if self.draws == 0 || self.successes == 0 {
            return 0;
        }
        if self.draws == self.population {
            return self.successes as i64;
        }
        if self.successes == self.population {
            return self.draws as i64;
        }
        if self.draws <= 1024 {
            let mut rem_pop = self.population;
            let mut rem_succ = self.successes;
            let mut hits = 0u64;
            for _ in 0..self.draws {
                if rem_succ == 0 {
                    break;
                }
                if rem_succ == rem_pop {
                    hits += self.draws - (self.population - rem_pop);
                    break;
                }
                if rng.next_f64() < (rem_succ as f64) / (rem_pop as f64) {
                    hits += 1;
                    rem_succ -= 1;
                }
                rem_pop -= 1;
            }
            hits as i64
        } else {
            self.ppf(rng.next_f64_open01())
        }
    }
}

// =============================================================================
// 10. DiscreteUniform
// =============================================================================

/// Discrete Uniform distribution on the closed integer interval `{low, low + 1, ..., high}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscreteUniform {
    low: i64,
    high: i64,
}

impl DiscreteUniform {
    /// Construct $\text{DiscreteUniform}(\text{low}, \text{high})$ with `low <= high`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `low > high`.
    pub fn new(low: i64, high: i64) -> SoResult<Self> {
        if low > high {
            return Err(SoError::InvalidInput(format!(
                "DiscreteUniform requires low <= high, got [{low}, {high}]"
            )));
        }
        Ok(Self { low, high })
    }

    /// Inclusive lower bound.
    #[must_use]
    pub const fn low(&self) -> i64 {
        self.low
    }

    /// Inclusive upper bound.
    #[must_use]
    pub const fn high(&self) -> i64 {
        self.high
    }

    #[inline]
    fn count(&self) -> u128 {
        (self.high as i128 - self.low as i128 + 1) as u128
    }
}

impl DiscreteDist for DiscreteUniform {
    fn log_pmf(&self, k: i64) -> f64 {
        if !(self.low..=self.high).contains(&k) {
            f64::NEG_INFINITY
        } else {
            -(self.count() as f64).ln()
        }
    }

    fn cdf(&self, k: i64) -> f64 {
        if k < self.low {
            0.0
        } else if k >= self.high {
            1.0
        } else {
            ((k as i128 - self.low as i128 + 1) as f64) / (self.count() as f64)
        }
    }

    fn sf(&self, k: i64) -> f64 {
        if k < self.low {
            1.0
        } else if k >= self.high {
            0.0
        } else {
            ((self.high as i128 - k as i128) as f64) / (self.count() as f64)
        }
    }

    fn ppf(&self, p: f64) -> i64 {
        if p <= 0.0 || p.is_nan() {
            return self.low;
        }
        if p >= 1.0 {
            return self.high;
        }
        let m = self.count() as f64;
        let offset = (p * m).ceil().max(1.0) as i128 - 1;
        ((self.low as i128 + offset).min(self.high as i128)) as i64
    }

    fn mean(&self) -> Option<f64> {
        Some(0.5 * ((self.low as f64) + (self.high as f64)))
    }

    fn variance(&self) -> Option<f64> {
        let m = self.count() as f64;
        Some((m * m - 1.0) / 12.0)
    }

    fn entropy(&self) -> f64 {
        (self.count() as f64).ln()
    }

    fn support(&self) -> (i64, Option<i64>) {
        (self.low, Some(self.high))
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        let span = self.count();
        if let Ok(m) = u64::try_from(span)
            && let Ok(off) = rng.gen_range_u64(m)
        {
            return self.low.wrapping_add_unsigned(off);
        }
        // Only reachable when `low == i64::MIN && high == i64::MAX` (`span == 2^64`):
        // every 64-bit word maps bijectively and uniformly onto `i64`.
        self.low.wrapping_add_unsigned(rng.next_u64())
    }
}

// =============================================================================
// 11. Categorical
// =============================================================================

/// Categorical distribution on $\{0, 1, \dots, K - 1\}$ with probabilities summing to 1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Categorical {
    probs: Vec<f64>,
}

impl Categorical {
    /// Construct $\text{Categorical}(p_0, \dots, p_{K-1})$ with non-empty, non-negative
    /// probabilities summing to 1 within `1e-7` (renormalized internally).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`],
    /// or [`SoError::InvalidInput`] on invalid probabilities.
    pub fn new(probs: Vec<f64>) -> SoResult<Self> {
        validate_non_empty("probs", &probs)?;
        validate_finite_slice("probs", &probs)?;
        let mut sum = 0.0_f64;
        for (idx, &pi) in probs.iter().enumerate() {
            if pi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "Categorical probs[{idx}] must be non-negative, got {pi}"
                )));
            }
            sum += pi;
        }
        if (sum - 1.0).abs() > 1e-7 {
            return Err(SoError::InvalidInput(format!(
                "Categorical probabilities must sum to 1, got {sum}"
            )));
        }
        let normalized = probs.into_iter().map(|pi| pi / sum).collect();
        Ok(Self { probs: normalized })
    }

    /// Probability vector $(p_0, \dots, p_{K-1})$.
    #[must_use]
    pub fn probs(&self) -> &[f64] {
        &self.probs
    }
}

impl DiscreteDist for Categorical {
    fn log_pmf(&self, k: i64) -> f64 {
        if k < 0 || (k as usize) >= self.probs.len() {
            return f64::NEG_INFINITY;
        }
        let p = self.probs[k as usize];
        if p == 0.0 { f64::NEG_INFINITY } else { p.ln() }
    }

    fn cdf(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        let ku = k as usize;
        if ku >= self.probs.len() - 1 {
            return 1.0;
        }
        self.probs[..=ku].iter().sum::<f64>().clamp(0.0, 1.0)
    }

    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            return 1.0;
        }
        let ku = k as usize;
        if ku >= self.probs.len() - 1 {
            return 0.0;
        }
        self.probs[(ku + 1)..].iter().sum::<f64>().clamp(0.0, 1.0)
    }

    fn ppf(&self, p: f64) -> i64 {
        if p <= 0.0 || p.is_nan() {
            return 0;
        }
        let mut acc = 0.0_f64;
        for (idx, &pi) in self.probs.iter().enumerate() {
            acc += pi;
            if acc >= p {
                return idx as i64;
            }
        }
        (self.probs.len() - 1) as i64
    }

    fn mean(&self) -> Option<f64> {
        let mut m = 0.0_f64;
        for (idx, &pi) in self.probs.iter().enumerate() {
            m += (idx as f64) * pi;
        }
        Some(m)
    }

    fn variance(&self) -> Option<f64> {
        let m = self.mean()?;
        let mut v = 0.0_f64;
        for (idx, &pi) in self.probs.iter().enumerate() {
            let d = (idx as f64) - m;
            v += d * d * pi;
        }
        Some(v)
    }

    fn entropy(&self) -> f64 {
        let mut h = 0.0_f64;
        for &pi in &self.probs {
            if pi > 0.0 {
                h -= pi * pi.ln();
            }
        }
        h
    }

    fn support(&self) -> (i64, Option<i64>) {
        (0, Some((self.probs.len() - 1) as i64))
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        let u = rng.next_f64();
        let mut acc = 0.0_f64;
        for (idx, &pi) in self.probs.iter().enumerate() {
            acc += pi;
            if u < acc {
                return idx as i64;
            }
        }
        (self.probs.len() - 1) as i64
    }
}

// =============================================================================
// 12. Skellam
// =============================================================================

/// Skellam distribution $X = N_1 - N_2$ for independent $N_1 \sim \text{Poisson}(\mu_1)$,
/// $N_2 \sim \text{Poisson}(\mu_2)$ on $\mathbb{Z}$.
///
/// Exact PMF uses overflow-free [`so_special::bessel_ive`] and exact CDF/SF use
/// Johnson's (1959) noncentral $\chi^2$ identity via [`so_special::nchisq_cdf`] /
/// [`so_special::nchisq_sf`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Skellam {
    mu1: f64,
    mu2: f64,
}

impl Skellam {
    /// Construct $\text{Skellam}(\mu_1, \mu_2)$ with `mu1 > 0` and `mu2 > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid rates.
    pub fn new(mu1: f64, mu2: f64) -> SoResult<Self> {
        validate_positive("mu1", mu1)?;
        validate_positive("mu2", mu2)?;
        Ok(Self { mu1, mu2 })
    }

    /// First Poisson rate $\mu_1 > 0$.
    #[must_use]
    pub const fn mu1(&self) -> f64 {
        self.mu1
    }

    /// Second Poisson rate $\mu_2 > 0$.
    #[must_use]
    pub const fn mu2(&self) -> f64 {
        self.mu2
    }
}

impl DiscreteDist for Skellam {
    fn log_pmf(&self, k: i64) -> f64 {
        let z = 2.0 * (self.mu1 * self.mu2).sqrt();
        let nu = (k as f64).abs();
        let ive = bessel_ive(nu, z);
        if ive <= 0.0 || !ive.is_finite() {
            return f64::NEG_INFINITY;
        }
        let diff = self.mu1.sqrt() - self.mu2.sqrt();
        -diff * diff + 0.5 * (k as f64) * (self.mu1.ln() - self.mu2.ln()) + ive.ln()
    }

    fn cdf(&self, k: i64) -> f64 {
        if k < 0 {
            nchisq_cdf(2.0 * self.mu2, -2.0 * (k as f64), 2.0 * self.mu1)
        } else {
            nchisq_sf(2.0 * self.mu1, 2.0 * ((k as f64) + 1.0), 2.0 * self.mu2)
        }
    }

    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            nchisq_sf(2.0 * self.mu2, -2.0 * (k as f64), 2.0 * self.mu1)
        } else {
            nchisq_cdf(2.0 * self.mu1, 2.0 * ((k as f64) + 1.0), 2.0 * self.mu2)
        }
    }

    fn ppf(&self, p: f64) -> i64 {
        if p.is_nan() {
            return (self.mu1 - self.mu2).round() as i64;
        }
        if p <= 0.0 {
            return i64::MIN;
        }
        if p >= 1.0 {
            return i64::MAX;
        }
        let mean = self.mu1 - self.mu2;
        let sd = (self.mu1 + self.mu2).sqrt();
        let z = norm_ppf(p.clamp(1e-15, 1.0 - 1e-15));
        let init = (mean + sd * z).round() as i64;
        discrete_ppf_two_sided(|k| self.cdf(k), p, init)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.mu1 - self.mu2)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.mu1 + self.mu2)
    }

    fn entropy(&self) -> f64 {
        let var = self.mu1 + self.mu2;
        if var > 1e4 {
            return 0.5 * (2.0 * PI * E * var).ln();
        }
        let mode = (self.mu1 - self.mu2).round() as i64;
        mode_centered_entropy(|k| self.log_pmf(k), mode, i64::MIN, None, 200_000)
    }

    fn support(&self) -> (i64, Option<i64>) {
        (i64::MIN, None)
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        sample_poisson_rate(self.mu1, rng) - sample_poisson_rate(self.mu2, rng)
    }
}

// =============================================================================
// 13. Zipf (Riemann Zeta)
// =============================================================================

/// Zipf (Riemann Zeta) power-law distribution on $\{1, 2, \dots\}$ with shape $a > 1$:
/// $P(X = k) = k^{-a} / \zeta(a)$ (matching `scipy.stats.zipf(a)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Zipf {
    a: f64,
}

impl Zipf {
    /// Construct $\text{Zipf}(a)$ with `a > 1`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `a <= 1`.
    pub fn new(a: f64) -> SoResult<Self> {
        validate_positive("a", a)?;
        if a <= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "Zipf requires a > 1, got {a}"
            )));
        }
        Ok(Self { a })
    }

    /// Power-law exponent $a > 1$.
    #[must_use]
    pub const fn a(&self) -> f64 {
        self.a
    }
}

impl DiscreteDist for Zipf {
    fn log_pmf(&self, k: i64) -> f64 {
        if k < 1 {
            return f64::NEG_INFINITY;
        }
        -self.a * (k as f64).ln() - hurwitz_zeta(self.a, 1.0).ln()
    }

    fn cdf(&self, k: i64) -> f64 {
        if k < 1 {
            return 0.0;
        }
        let z = hurwitz_zeta(self.a, 1.0);
        if k <= 32 {
            let mut sum = 0.0_f64;
            for j in 1..=k {
                sum += (j as f64).powf(-self.a);
            }
            (sum / z).clamp(0.0, 1.0)
        } else {
            (1.0 - hurwitz_zeta(self.a, (k as f64) + 1.0) / z).clamp(0.0, 1.0)
        }
    }

    fn sf(&self, k: i64) -> f64 {
        if k < 1 {
            return 1.0;
        }
        (hurwitz_zeta(self.a, (k as f64) + 1.0) / hurwitz_zeta(self.a, 1.0)).clamp(0.0, 1.0)
    }

    fn ppf(&self, p: f64) -> i64 {
        if p <= 0.0 || p.is_nan() {
            return 1;
        }
        if p >= 1.0 {
            return i64::MAX;
        }
        let q = 1.0 - p;
        let z = hurwitz_zeta(self.a, 1.0);
        // Asymptotic inversion of zeta(a, k + 1) ~ (k + 1)^(1 - a) / (a - 1)
        let init_f = ((self.a - 1.0) * q * z).powf(-1.0 / (self.a - 1.0));
        let init = if init_f.is_finite() && init_f < (i64::MAX / 2) as f64 {
            (init_f.round() as i64).max(1)
        } else {
            1
        };
        discrete_ppf_unbounded_above(|k| self.cdf(k), p, 1, init)
    }

    fn mean(&self) -> Option<f64> {
        if self.a > 2.0 {
            Some(hurwitz_zeta(self.a - 1.0, 1.0) / hurwitz_zeta(self.a, 1.0))
        } else {
            None
        }
    }

    fn variance(&self) -> Option<f64> {
        if self.a > 3.0 {
            let za = hurwitz_zeta(self.a, 1.0);
            let m1 = hurwitz_zeta(self.a - 1.0, 1.0) / za;
            let m2 = hurwitz_zeta(self.a - 2.0, 1.0) / za;
            Some((m2 - m1 * m1).max(0.0))
        } else {
            None
        }
    }

    fn entropy(&self) -> f64 {
        let zd = riemann_zeta_dual(Dual::variable(self.a));
        zd.val.ln() - self.a * zd.deriv / zd.val
    }

    fn support(&self) -> (i64, Option<i64>) {
        (1, None)
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        // Devroye (1986) Ch. X.6.1 exact rejection sampler.
        let am1 = self.a - 1.0;
        let b = (am1 * LN_2).exp();
        loop {
            let u = rng.next_f64_open01();
            let v = rng.next_f64();
            let x_f = (-u.ln() / am1).exp().floor();
            if !x_f.is_finite() || !(1.0..=((i64::MAX - 1) as f64)).contains(&x_f) {
                continue;
            }
            let t = (am1 * (1.0 / x_f).ln_1p()).exp();
            if v * x_f * (t - 1.0) / (b - 1.0) <= t / b {
                return x_f as i64;
            }
        }
    }
}

// =============================================================================
// 14. ConwayMaxwellPoisson (CMP / COM-Poisson)
// =============================================================================

/// Conway-Maxwell-Poisson (CMP / COM-Poisson) distribution on $\{0, 1, 2, \dots\}$
/// with rate $\lambda > 0$ and dispersion $\nu > 0$:
/// $P(X = k) = \frac{\lambda^k}{(k!)^\nu Z(\lambda, \nu)}$.
///
/// Handles both underdispersion ($\nu > 1$) and overdispersion ($0 < \nu < 1$),
/// recovering Poisson at $\nu = 1$ and Geometric($1 - \lambda$) as $\nu \to 0^+$ ($\lambda < 1$).
/// Sampling uses the exact Benson & Friel (2021) envelope rejection algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConwayMaxwellPoisson {
    lambda: f64,
    nu: f64,
}

impl ConwayMaxwellPoisson {
    /// Construct $\text{CMP}(\lambda, \nu)$ with `lambda > 0` and `nu > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(lambda: f64, nu: f64) -> SoResult<Self> {
        validate_positive("lambda", lambda)?;
        validate_positive("nu", nu)?;
        Ok(Self { lambda, nu })
    }

    /// Rate parameter $\lambda > 0$.
    #[must_use]
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Dispersion parameter $\nu > 0$ ($\nu > 1$ underdispersed, $\nu < 1$ overdispersed).
    #[must_use]
    pub const fn nu(&self) -> f64 {
        self.nu
    }

    #[inline]
    fn log_unnorm(&self, k: i64) -> f64 {
        let kf = k as f64;
        kf * self.lambda.ln() - self.nu * lgamma(kf + 1.0)
    }

    #[inline]
    fn approx_mode(&self) -> f64 {
        self.lambda.powf(1.0 / self.nu)
    }

    /// Mode-centered overflow-free $\ln Z(\lambda, \nu) = \ln \sum_{k=0}^\infty \lambda^k / (k!)^\nu$.
    #[must_use]
    pub fn log_normalizer(&self) -> f64 {
        let mu = self.approx_mode();
        if !mu.is_finite() || mu > 1e5 {
            // Shmueli et al. (2005) asymptotic expansion for very large lambda^(1/nu).
            let c1 = (self.nu * self.nu - 1.0) / (24.0 * self.nu * mu);
            return self.nu * mu
                - 0.5 * (self.nu - 1.0) * (self.lambda.ln() + (2.0 * PI).ln())
                - 0.5 * self.nu.ln()
                + c1.ln_1p();
        }
        let k0 = mu.floor() as i64;
        let peak = self.log_unnorm(k0);
        let mut sum = 1.0_f64;
        let mut k = k0;
        while k > 0 {
            k -= 1;
            let t = (self.log_unnorm(k) - peak).exp();
            sum += t;
            if t <= f64::EPSILON * sum {
                break;
            }
        }
        for step in 1..1_000_000i64 {
            let t = (self.log_unnorm(k0 + step) - peak).exp();
            sum += t;
            if t <= f64::EPSILON * sum {
                break;
            }
        }
        peak + sum.ln()
    }
}

impl DiscreteDist for ConwayMaxwellPoisson {
    fn log_pmf(&self, k: i64) -> f64 {
        if k < 0 {
            return f64::NEG_INFINITY;
        }
        self.log_unnorm(k) - self.log_normalizer()
    }

    fn cdf(&self, k: i64) -> f64 {
        if k < 0 {
            return 0.0;
        }
        let mu = self.approx_mode();
        let log_z = self.log_normalizer();
        if (k as f64) <= mu {
            let mut logs = Vec::new();
            let mut j = k;
            let mut max_lp = f64::NEG_INFINITY;
            while j >= 0 {
                let lp = self.log_unnorm(j) - log_z;
                if lp > max_lp {
                    max_lp = lp;
                }
                logs.push(lp);
                if j < k && lp < max_lp - 40.0 {
                    break;
                }
                j -= 1;
            }
            logsumexp(&logs).exp().clamp(0.0, 1.0)
        } else {
            (1.0 - self.sf(k)).clamp(0.0, 1.0)
        }
    }

    fn sf(&self, k: i64) -> f64 {
        if k < 0 {
            return 1.0;
        }
        let mu = self.approx_mode();
        let log_z = self.log_normalizer();
        if (k as f64) >= mu {
            let mut logs = Vec::new();
            let mut max_lp = f64::NEG_INFINITY;
            for step in 1..1_000_000i64 {
                let lp = self.log_unnorm(k + step) - log_z;
                if lp > max_lp {
                    max_lp = lp;
                }
                logs.push(lp);
                if step > 2 && lp < max_lp - 40.0 {
                    break;
                }
            }
            logsumexp(&logs).exp().clamp(0.0, 1.0)
        } else {
            (1.0 - self.cdf(k)).clamp(0.0, 1.0)
        }
    }

    fn ppf(&self, p: f64) -> i64 {
        let init = self.approx_mode().round().max(0.0) as i64;
        discrete_ppf_unbounded_above(|k| self.cdf(k), p, 0, init)
    }

    fn mean(&self) -> Option<f64> {
        let mu = self.approx_mode();
        if !mu.is_finite() || mu > 1e5 {
            return Some(mu - (self.nu - 1.0) / (2.0 * self.nu));
        }
        let log_z = self.log_normalizer();
        let k0 = mu.floor() as i64;
        let mut total = (k0 as f64) * (self.log_unnorm(k0) - log_z).exp();
        let mut k = k0;
        while k > 0 {
            k -= 1;
            let p = (self.log_unnorm(k) - log_z).exp();
            total += (k as f64) * p;
            if p <= 1e-17 {
                break;
            }
        }
        for step in 1..1_000_000i64 {
            let j = k0 + step;
            let p = (self.log_unnorm(j) - log_z).exp();
            total += (j as f64) * p;
            if p <= 1e-17 {
                break;
            }
        }
        Some(total)
    }

    fn variance(&self) -> Option<f64> {
        let mu = self.approx_mode();
        if !mu.is_finite() || mu > 1e5 {
            return Some(mu / self.nu);
        }
        let m = self.mean()?;
        let log_z = self.log_normalizer();
        let k0 = mu.floor() as i64;
        let d0 = (k0 as f64) - m;
        let mut var = d0 * d0 * (self.log_unnorm(k0) - log_z).exp();
        let mut k = k0;
        while k > 0 {
            k -= 1;
            let p = (self.log_unnorm(k) - log_z).exp();
            let d = (k as f64) - m;
            var += d * d * p;
            if p <= 1e-17 {
                break;
            }
        }
        for step in 1..1_000_000i64 {
            let j = k0 + step;
            let p = (self.log_unnorm(j) - log_z).exp();
            let d = (j as f64) - m;
            var += d * d * p;
            if p <= 1e-17 {
                break;
            }
        }
        Some(var.max(0.0))
    }

    fn entropy(&self) -> f64 {
        let mu = self.approx_mode();
        if !mu.is_finite() || mu > 1e5 {
            return 0.5 * (2.0 * PI * E * mu / self.nu).ln();
        }
        let log_z = self.log_normalizer();
        let k0 = mu.floor() as i64;
        mode_centered_entropy(|k| self.log_unnorm(k) - log_z, k0, 0, None, 1_000_000)
    }

    fn support(&self) -> (i64, Option<i64>) {
        (0, None)
    }

    fn sample(&self, rng: &mut SoRng) -> i64 {
        // Benson & Friel (2021) exact rejection sampler.
        let mu = self.approx_mode();
        if self.nu >= 1.0 {
            // Poisson(mu) envelope: a_k / b_k is globally maximized at k* = floor(mu).
            let k_star = mu.floor() as i64;
            let ln_mu = mu.ln();
            let ln_g_star = lgamma((k_star as f64) + 1.0);
            loop {
                let k = sample_poisson_rate(mu, rng);
                let ln_acc = (self.nu - 1.0)
                    * (((k - k_star) as f64) * ln_mu - (lgamma((k as f64) + 1.0) - ln_g_star));
                if rng.next_f64_open01().ln() <= ln_acc {
                    return k;
                }
            }
        } else {
            // Geometric envelope with p = 2*nu / (2*mu*nu + 1 + nu) for overdispersed nu < 1.
            let p =
                (2.0 * self.nu / (2.0 * mu * self.nu + 1.0 + self.nu)).clamp(1e-12, 1.0 - 1e-12);
            let ln_1mp = (-p).ln_1p();
            let ln_lam = self.lambda.ln();
            let k_max = (self.lambda / (1.0 - p)).powf(1.0 / self.nu).floor() as i64;
            let log_ratio = |k: i64| -> f64 {
                let kf = k as f64;
                kf * (ln_lam - ln_1mp) - self.nu * lgamma(kf + 1.0)
            };
            let peak = log_ratio(k_max).max(log_ratio(k_max + 1));
            loop {
                let k = (-rng.standard_exponential() / ln_1mp).floor() as i64;
                let ln_acc = log_ratio(k) - peak;
                if rng.next_f64_open01().ln() <= ln_acc {
                    return k;
                }
            }
        }
    }
}
