//! Tail-accurate univariate distribution combinators: [`Truncated`], [`Censored`],
//! and [`Mixture`].
//!
//! All three combinators implement [`ContinuousDist`] as well as inherent `ln_pdf` and
//! `inv_cdf` aliases, preserve JSON-finite serialization (`Option<f64>` for unbounded
//! truncation or censoring endpoints), and avoid catastrophic tail cancellation even in
//! extreme far-tail windows such as `Normal(0, 1)` truncated to `\[40.0, 45.0\]`.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng};
use so_special::{NeumaierSum, gauss_legendre_nodes_weights, logaddexp, logsubexp, logsumexp};

use crate::continuous::{invert_cdf_bracketed, invert_sf_bracketed};
use crate::traits::ContinuousDist;

/// Shifted 32-point Gauss-Legendre log-integral of `d.log_pdf` over a finite interval `\[a, b\]`.
fn log_pdf_gl32_mass<D: ContinuousDist>(d: &D, a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || a >= b {
        return f64::NEG_INFINITY;
    }
    let (xi, wi) = gauss_legendre_nodes_weights(32);
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut lps = [f64::NEG_INFINITY; 32];
    let mut max_lp = f64::NEG_INFINITY;
    for (idx, &x_node) in xi.iter().enumerate() {
        let x = mid + half * x_node;
        let lp = d.log_pdf(x);
        lps[idx] = lp;
        if lp.is_finite() && lp > max_lp {
            max_lp = lp;
        }
    }
    if !max_lp.is_finite() {
        return f64::NEG_INFINITY;
    }
    let mut sum = NeumaierSum::new();
    for (&lp, &w) in lps.iter().zip(wi.iter()) {
        if lp.is_finite() {
            sum.add(w * (lp - max_lp).exp());
        }
    }
    let s = sum.sum();
    if s <= 0.0 || !s.is_finite() {
        f64::NEG_INFINITY
    } else {
        max_lp + half.ln() + s.ln()
    }
}

/// Tail-safe log probability mass $\ln P(lo \le X \le hi)$ for any [`ContinuousDist`].
///
/// Uses subtraction-free [`logsubexp`] in the right or left tail, `(-(cdf(lo) + sf(hi))).ln_1p()`
/// when straddling the mode, and shifted 32-point Gauss-Legendre log-density quadrature
/// whenever the interval is narrow or extreme enough to risk cancellation or `f64` underflow.
fn log_interval_mass<D: ContinuousDist>(d: &D, lo: f64, hi: f64) -> f64 {
    let (sup_lo, sup_hi) = d.support();
    let a = lo.max(sup_lo);
    let b = hi.min(sup_hi);
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a >= b {
        return f64::NEG_INFINITY;
    }
    if a == sup_lo && b == sup_hi {
        return 0.0;
    }
    if a == sup_lo {
        return d.log_cdf(b);
    }
    if b == sup_hi {
        return d.log_sf(a);
    }

    let cdf_a = d.cdf(a);
    let cdf_b = d.cdf(b);
    if cdf_a >= 0.5 {
        let la = d.log_sf(a);
        let lb = d.log_sf(b);
        if la.is_finite() {
            if !lb.is_finite() {
                return la;
            }
            if la - lb >= 1e-3 {
                return logsubexp(la, lb);
            }
        }
        return log_pdf_gl32_mass(d, a, b);
    }
    if cdf_b <= 0.5 {
        let la = d.log_cdf(b);
        let lb = d.log_cdf(a);
        if la.is_finite() {
            if !lb.is_finite() {
                return la;
            }
            if la - lb >= 1e-3 {
                return logsubexp(la, lb);
            }
        }
        return log_pdf_gl32_mass(d, a, b);
    }

    let tail_sum = cdf_a + d.sf(b);
    if tail_sum.is_finite() && tail_sum < 1.0 - 1e-3 {
        (-tail_sum).ln_1p()
    } else {
        log_pdf_gl32_mass(d, a, b)
    }
}

/// Evaluate centered moments `(mean, var, skew, excess_kurtosis)` and differential entropy
/// via 2-panel 64-point Gauss-Legendre quadrature in shifted log-density space over `\[a, b\]`.
fn gl64_centered_moments_and_entropy<F>(
    log_pdf_fn: F,
    a: f64,
    split: f64,
    b: f64,
) -> Option<(f64, f64, f64, f64, f64)>
where
    F: Fn(f64) -> f64,
{
    if !a.is_finite() || !b.is_finite() || a >= b {
        return None;
    }
    let (xi, wi) = gauss_legendre_nodes_weights(64);
    let panels: Vec<(f64, f64)> = if split.is_finite() && split > a && split < b {
        vec![(a, split), (split, b)]
    } else {
        vec![(a, b)]
    };

    let n_pts = panels.len() * 64;
    let mut xs = Vec::with_capacity(n_pts);
    let mut lps = Vec::with_capacity(n_pts);
    let mut dws = Vec::with_capacity(n_pts);
    let mut max_lp = f64::NEG_INFINITY;

    for &(pa, pb) in &panels {
        let mid = 0.5 * (pa + pb);
        let half = 0.5 * (pb - pa);
        for (&x_node, &w_node) in xi.iter().zip(wi.iter()) {
            let x = mid + half * x_node;
            let lp = log_pdf_fn(x);
            xs.push(x);
            lps.push(lp);
            dws.push(half * w_node);
            if lp.is_finite() && lp > max_lp {
                max_lp = lp;
            }
        }
    }
    if !max_lp.is_finite() {
        return None;
    }

    let mut weights = Vec::with_capacity(n_pts);
    let mut z_sum = NeumaierSum::new();
    for (&lp, &dw) in lps.iter().zip(dws.iter()) {
        let w = if lp.is_finite() {
            dw * (lp - max_lp).exp()
        } else {
            0.0
        };
        weights.push(w);
        z_sum.add(w);
    }
    let z = z_sum.sum();
    if z <= 0.0 || !z.is_finite() {
        return None;
    }

    let mut mu_sum = NeumaierSum::new();
    let mut ent_sum = NeumaierSum::new();
    for ((&x, &w), &lp) in xs.iter().zip(weights.iter()).zip(lps.iter()) {
        let wn = w / z;
        mu_sum.add(wn * x);
        if wn > 0.0 && lp.is_finite() {
            ent_sum.add(-wn * lp);
        }
    }
    let mu = mu_sum.sum();
    let entropy = ent_sum.sum();

    let mut m2 = NeumaierSum::new();
    let mut m3 = NeumaierSum::new();
    let mut m4 = NeumaierSum::new();
    for (&x, &w) in xs.iter().zip(weights.iter()) {
        let wn = w / z;
        let d = x - mu;
        let d2 = d * d;
        m2.add(wn * d2);
        m3.add(wn * d2 * d);
        m4.add(wn * d2 * d2);
    }
    let var = m2.sum().max(0.0);
    let skew = if var > 0.0 {
        m3.sum() / var.powf(1.5)
    } else {
        0.0
    };
    let ekurt = if var > 0.0 {
        m4.sum() / (var * var) - 3.0
    } else {
        0.0
    };
    Some((mu, var, skew, ekurt, entropy))
}

// ============================================================================
// 1. Truncated<D>
// ============================================================================

/// Generic continuous distribution truncated to `\[lo, hi\]` with tail-safe log-space
/// normalization and quantile inversion.
///
/// Unbounded endpoints are stored as `None` so `serde_json` serialization is guaranteed
/// finite across one-sided and two-sided truncations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Truncated<D> {
    inner: D,
    lo: Option<f64>,
    hi: Option<f64>,
    ln_z: f64,
}

impl<D: ContinuousDist> Truncated<D> {
    /// Construct a truncated distribution restricting `inner` to `\[lo, hi\]`.
    ///
    /// Pass `f64::NEG_INFINITY` for `lo` or `f64::INFINITY` for `hi` to leave that
    /// endpoint unbounded (clamped to `inner.support()`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if either bound is `NaN`, `lo >= hi`, the
    /// intersection with `inner.support()` is empty, or the interval has zero probability
    /// mass.
    pub fn new(inner: D, lo: f64, hi: f64) -> SoResult<Self> {
        if lo.is_nan() || lo == f64::INFINITY {
            return Err(SoError::InvalidInput(format!(
                "Truncated `lo` must be finite or -inf, got {lo}"
            )));
        }
        if hi.is_nan() || hi == f64::NEG_INFINITY {
            return Err(SoError::InvalidInput(format!(
                "Truncated `hi` must be finite or +inf, got {hi}"
            )));
        }
        if lo >= hi {
            return Err(SoError::InvalidInput(format!(
                "Truncated requires lo < hi, got [{lo}, {hi}]"
            )));
        }
        let (sup_lo, sup_hi) = inner.support();
        let eff_lo = lo.max(sup_lo);
        let eff_hi = hi.min(sup_hi);
        if eff_lo >= eff_hi {
            return Err(SoError::InvalidInput(format!(
                "Truncated interval [{lo}, {hi}] does not intersect inner support [{sup_lo}, {sup_hi}]"
            )));
        }
        let ln_z = log_interval_mass(&inner, eff_lo, eff_hi);
        if !ln_z.is_finite() {
            return Err(SoError::InvalidInput(format!(
                "Truncated interval [{eff_lo}, {eff_hi}] has zero probability mass"
            )));
        }
        Ok(Self {
            inner,
            lo: eff_lo.is_finite().then_some(eff_lo),
            hi: eff_hi.is_finite().then_some(eff_hi),
            ln_z,
        })
    }

    /// Borrow the underlying untruncated distribution.
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &D {
        &self.inner
    }

    /// Effective lower truncation bound (or `f64::NEG_INFINITY` if unbounded below).
    #[inline]
    #[must_use]
    pub fn lo(&self) -> f64 {
        self.lo.unwrap_or(f64::NEG_INFINITY)
    }

    /// Effective upper truncation bound (or `f64::INFINITY` if unbounded above).
    #[inline]
    #[must_use]
    pub fn hi(&self) -> f64 {
        self.hi.unwrap_or(f64::INFINITY)
    }

    /// Cached log normalizing mass $\ln Z = \ln P(lo \le X \le hi)$.
    #[inline]
    #[must_use]
    pub const fn log_normalizer(&self) -> f64 {
        self.ln_z
    }

    /// Natural logarithm of the truncated density (alias for [`ContinuousDist::log_pdf`]).
    #[inline]
    #[must_use]
    pub fn ln_pdf(&self, x: f64) -> f64 {
        self.log_pdf(x)
    }

    /// Quantile function (alias for [`ContinuousDist::ppf`]).
    #[inline]
    #[must_use]
    pub fn inv_cdf(&self, p: f64) -> f64 {
        self.ppf(p)
    }

    fn quantile_from_pq(&self, p: f64, q: f64) -> f64 {
        if p.is_nan() || q.is_nan() || !(0.0..=1.0).contains(&p) || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        let lo = self.lo();
        let hi = self.hi();
        if p == 0.0 || q == 1.0 {
            return lo;
        }
        if p == 1.0 || q == 0.0 {
            return hi;
        }

        let (sup_lo, sup_hi) = self.inner.support();
        let init_fallback = match (lo.is_finite(), hi.is_finite()) {
            (true, true) => 0.5 * (lo + hi),
            (true, false) => lo + 1.0,
            (false, true) => hi - 1.0,
            (false, false) => 0.0,
        };

        // Right tail: subtraction-free logaddexp on log_sf.
        if lo > sup_lo && self.inner.cdf(lo) >= 0.5 {
            let ln_sf_lo = self.inner.log_sf(lo);
            let ln_sf_hi = if hi < sup_hi {
                self.inner.log_sf(hi)
            } else {
                f64::NEG_INFINITY
            };
            let ln_sf_x = logaddexp(q.ln() + ln_sf_lo, p.ln() + ln_sf_hi);
            if ln_sf_x.is_finite() && ln_sf_x > -700.0 {
                let cand = self.inner.isf(ln_sf_x.exp());
                if cand.is_finite() && cand >= lo && cand <= hi {
                    return cand;
                }
            }
            // Ultra-far-tail fallback (e.g. [40.0, 45.0] where ln_sf_x <= -700):
            // invert shifted log-space self.cdf / self.sf directly.
            return if q < 0.5 {
                invert_sf_bracketed(|x| self.sf(x), |x| self.pdf(x), q, init_fallback, lo, hi)
            } else {
                invert_cdf_bracketed(|x| self.cdf(x), |x| self.pdf(x), p, init_fallback, lo, hi)
            };
        }

        // Left tail: symmetric logaddexp on log_cdf.
        if hi < sup_hi && self.inner.cdf(hi) <= 0.5 {
            let ln_cdf_hi = self.inner.log_cdf(hi);
            let ln_cdf_lo = if lo > sup_lo {
                self.inner.log_cdf(lo)
            } else {
                f64::NEG_INFINITY
            };
            let ln_cdf_x = logaddexp(p.ln() + ln_cdf_hi, q.ln() + ln_cdf_lo);
            if ln_cdf_x.is_finite() && ln_cdf_x > -700.0 {
                let cand = self.inner.ppf(ln_cdf_x.exp());
                if cand.is_finite() && cand >= lo && cand <= hi {
                    return cand;
                }
            }
            return if p <= 0.5 {
                invert_cdf_bracketed(|x| self.cdf(x), |x| self.pdf(x), p, init_fallback, lo, hi)
            } else {
                invert_sf_bracketed(|x| self.sf(x), |x| self.pdf(x), q, init_fallback, lo, hi)
            };
        }

        // Interior / mode-straddling window.
        let z = self.ln_z.exp();
        let cand = if q < 0.5 {
            let sf_hi = if hi < sup_hi { self.inner.sf(hi) } else { 0.0 };
            let sf_x = (sf_hi + q * z).clamp(0.0, 1.0);
            self.inner.isf(sf_x)
        } else {
            let cdf_lo = if lo > sup_lo { self.inner.cdf(lo) } else { 0.0 };
            let cdf_x = (cdf_lo + p * z).clamp(0.0, 1.0);
            self.inner.ppf(cdf_x)
        };
        if cand.is_finite() && cand >= lo && cand <= hi {
            cand
        } else if q < 0.5 {
            invert_sf_bracketed(|x| self.sf(x), |x| self.pdf(x), q, init_fallback, lo, hi)
        } else {
            invert_cdf_bracketed(|x| self.cdf(x), |x| self.pdf(x), p, init_fallback, lo, hi)
        }
    }

    fn numerical_moments(&self) -> Option<(f64, f64, f64, f64, f64)> {
        let lo = self.lo();
        let hi = self.hi();
        let a_num = if lo.is_finite() { lo } else { self.ppf(1e-13) };
        let b_num = if hi.is_finite() { hi } else { self.isf(1e-13) };
        let mid = self.ppf(0.5);
        gl64_centered_moments_and_entropy(|x| self.log_pdf(x), a_num, mid, b_num)
    }
}

impl<D: ContinuousDist> ContinuousDist for Truncated<D> {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < self.lo() || x > self.hi() {
            return f64::NEG_INFINITY;
        }
        self.inner.log_pdf(x) - self.ln_z
    }

    fn log_cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let lo = self.lo();
        let hi = self.hi();
        if x <= lo {
            return f64::NEG_INFINITY;
        }
        if x >= hi {
            return 0.0;
        }
        (log_interval_mass(&self.inner, lo, x) - self.ln_z).min(0.0)
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let lo = self.lo();
        let hi = self.hi();
        if x <= lo {
            return 0.0;
        }
        if x >= hi {
            return f64::NEG_INFINITY;
        }
        (log_interval_mass(&self.inner, x, hi) - self.ln_z).min(0.0)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= self.lo() {
            return 0.0;
        }
        if x >= self.hi() {
            return 1.0;
        }
        self.log_cdf(x).exp().clamp(0.0, 1.0)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= self.lo() {
            return 1.0;
        }
        if x >= self.hi() {
            return 0.0;
        }
        self.log_sf(x).exp().clamp(0.0, 1.0)
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        self.quantile_from_pq(p, 1.0 - p)
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        self.quantile_from_pq(1.0 - q, q)
    }

    fn mean(&self) -> Option<f64> {
        if (self.lo.is_none() || self.hi.is_none()) && self.inner.mean().is_none() {
            return None;
        }
        self.numerical_moments().map(|m| m.0)
    }

    fn variance(&self) -> Option<f64> {
        if (self.lo.is_none() || self.hi.is_none()) && self.inner.variance().is_none() {
            return None;
        }
        self.numerical_moments().map(|m| m.1)
    }

    fn skewness(&self) -> Option<f64> {
        if (self.lo.is_none() || self.hi.is_none()) && self.inner.skewness().is_none() {
            return None;
        }
        self.numerical_moments().map(|m| m.2)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if (self.lo.is_none() || self.hi.is_none()) && self.inner.excess_kurtosis().is_none() {
            return None;
        }
        self.numerical_moments().map(|m| m.3)
    }

    fn entropy(&self) -> f64 {
        self.numerical_moments().map_or(f64::NAN, |m| m.4)
    }

    fn support(&self) -> (f64, f64) {
        (self.lo(), self.hi())
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        self.ppf(rng.next_f64_open01())
    }
}

// ============================================================================
// 2. Censored<D>
// ============================================================================

/// Censored (clamped / Tobit) continuous distribution $Y = \operatorname{clamp}(X, a, b)$
/// with boundary probability atoms at active censoring thresholds.
///
/// `log_pdf` returns the Radon–Nikodym log-density with respect to Lebesgue measure on
/// $(a_{\text{eff}}, b_{\text{eff}})$ plus counting measure at any active finite censoring
/// threshold (`inner.log_cdf(a)` at the left atom, `inner.log_sf(b)` at the right atom).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Censored<D> {
    inner: D,
    lo: Option<f64>,
    hi: Option<f64>,
}

impl<D: ContinuousDist> Censored<D> {
    /// Construct a censored distribution clamping `inner` to `\[lo, hi\]`.
    ///
    /// `None` leaves that side uncensored.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if a provided bound is non-finite, or
    /// [`SoError::InvalidInput`] if both bounds are provided with `lo >= hi` or the
    /// resulting effective support is empty.
    pub fn new(inner: D, lo: Option<f64>, hi: Option<f64>) -> SoResult<Self> {
        if let Some(a) = lo
            && !a.is_finite()
        {
            return Err(SoError::NonFiniteInput {
                name: "lo".to_owned(),
                index: 0,
            });
        }
        if let Some(b) = hi
            && !b.is_finite()
        {
            return Err(SoError::NonFiniteInput {
                name: "hi".to_owned(),
                index: 0,
            });
        }
        if let (Some(a), Some(b)) = (lo, hi)
            && a >= b
        {
            return Err(SoError::InvalidInput(format!(
                "Censored requires lo < hi, got [{a}, {b}]"
            )));
        }
        let (sup_lo, sup_hi) = inner.support();
        let a_eff = lo.map_or(sup_lo, |a| a.max(sup_lo));
        let b_eff = hi.map_or(sup_hi, |b| b.min(sup_hi));
        if a_eff >= b_eff {
            return Err(SoError::InvalidInput(format!(
                "Censored effective support [{a_eff}, {b_eff}] is empty"
            )));
        }
        Ok(Self { inner, lo, hi })
    }

    /// Convenience constructor for left-censored $Y = \max(X, a)$.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`Self::new`].
    pub fn left(inner: D, lo: f64) -> SoResult<Self> {
        Self::new(inner, Some(lo), None)
    }

    /// Convenience constructor for right-censored $Y = \min(X, b)$.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`Self::new`].
    pub fn right(inner: D, hi: f64) -> SoResult<Self> {
        Self::new(inner, None, Some(hi))
    }

    /// Convenience constructor for two-sided censored $Y = \operatorname{clamp}(X, a, b)$.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`Self::new`].
    pub fn interval(inner: D, lo: f64, hi: f64) -> SoResult<Self> {
        Self::new(inner, Some(lo), Some(hi))
    }

    /// Borrow the underlying uncensored distribution.
    #[inline]
    #[must_use]
    pub const fn inner(&self) -> &D {
        &self.inner
    }

    /// Configured finite left censoring threshold, if any.
    #[inline]
    #[must_use]
    pub const fn lo(&self) -> Option<f64> {
        self.lo
    }

    /// Configured finite right censoring threshold, if any.
    #[inline]
    #[must_use]
    pub const fn hi(&self) -> Option<f64> {
        self.hi
    }

    /// Natural logarithm of the mixed Tobit density (alias for [`ContinuousDist::log_pdf`]).
    #[inline]
    #[must_use]
    pub fn ln_pdf(&self, x: f64) -> f64 {
        self.log_pdf(x)
    }

    /// Quantile function (alias for [`ContinuousDist::ppf`]).
    #[inline]
    #[must_use]
    pub fn inv_cdf(&self, p: f64) -> f64 {
        self.ppf(p)
    }

    #[inline]
    fn eff_bounds(&self) -> (f64, f64) {
        let (sup_lo, sup_hi) = self.inner.support();
        let a_eff = self.lo.map_or(sup_lo, |a| a.max(sup_lo));
        let b_eff = self.hi.map_or(sup_hi, |b| b.min(sup_hi));
        (a_eff, b_eff)
    }

    fn left_atom_active(&self) -> bool {
        let (sup_lo, _) = self.inner.support();
        self.lo.is_some_and(|a| a > sup_lo)
    }

    fn right_atom_active(&self) -> bool {
        let (_, sup_hi) = self.inner.support();
        self.hi.is_some_and(|b| b < sup_hi)
    }

    fn exact_moments_and_entropy(&self) -> Option<(f64, f64, f64, f64, f64)> {
        let (a_eff, b_eff) = self.eff_bounds();
        let p_lo = if self.left_atom_active() {
            self.inner.cdf(a_eff).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let p_hi = if self.right_atom_active() {
            self.inner.sf(b_eff).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let p_int = (1.0 - p_lo - p_hi).max(0.0);

        let a_num = if a_eff.is_finite() {
            a_eff
        } else {
            self.inner.ppf(1e-13)
        };
        let b_num = if b_eff.is_finite() {
            b_eff
        } else {
            self.inner.isf(1e-13)
        };
        if !a_num.is_finite() || !b_num.is_finite() || a_num >= b_num {
            return None;
        }

        let (xi, wi) = gauss_legendre_nodes_weights(64);
        let split = self.inner.ppf(0.5);
        let panels: Vec<(f64, f64)> = if split.is_finite() && split > a_num && split < b_num {
            vec![(a_num, split), (split, b_num)]
        } else {
            vec![(a_num, b_num)]
        };

        let mut xs = Vec::with_capacity(panels.len() * 64);
        let mut ws = Vec::with_capacity(panels.len() * 64);
        let mut lps = Vec::with_capacity(panels.len() * 64);
        let mut int_mass = NeumaierSum::new();

        for &(pa, pb) in &panels {
            let mid = 0.5 * (pa + pb);
            let half = 0.5 * (pb - pa);
            for (&x_node, &w_node) in xi.iter().zip(wi.iter()) {
                let x = mid + half * x_node;
                let lp = self.inner.log_pdf(x);
                let dens = if lp.is_finite() { lp.exp() } else { 0.0 };
                let q = half * w_node * dens;
                xs.push(x);
                ws.push(q);
                lps.push(lp);
                int_mass.add(q);
            }
        }
        let raw_int = int_mass.sum();
        let scale_int = if raw_int > 0.0 && p_int > 0.0 {
            p_int / raw_int
        } else {
            1.0
        };

        let mut mu_sum = NeumaierSum::new();
        let mut ent_sum = NeumaierSum::new();
        if p_lo > 0.0 {
            mu_sum.add(p_lo * a_eff);
            ent_sum.add(-p_lo * self.inner.log_cdf(a_eff));
        }
        if p_hi > 0.0 {
            mu_sum.add(p_hi * b_eff);
            ent_sum.add(-p_hi * self.inner.log_sf(b_eff));
        }
        for ((&x, &w), &lp) in xs.iter().zip(ws.iter()).zip(lps.iter()) {
            let w_adj = w * scale_int;
            mu_sum.add(w_adj * x);
            if w_adj > 0.0 && lp.is_finite() {
                ent_sum.add(-w_adj * lp);
            }
        }
        let mu = mu_sum.sum();
        let entropy = ent_sum.sum();

        let mut m2 = NeumaierSum::new();
        let mut m3 = NeumaierSum::new();
        let mut m4 = NeumaierSum::new();
        if p_lo > 0.0 {
            let d = a_eff - mu;
            let d2 = d * d;
            m2.add(p_lo * d2);
            m3.add(p_lo * d2 * d);
            m4.add(p_lo * d2 * d2);
        }
        if p_hi > 0.0 {
            let d = b_eff - mu;
            let d2 = d * d;
            m2.add(p_hi * d2);
            m3.add(p_hi * d2 * d);
            m4.add(p_hi * d2 * d2);
        }
        for (&x, &w) in xs.iter().zip(ws.iter()) {
            let w_adj = w * scale_int;
            let d = x - mu;
            let d2 = d * d;
            m2.add(w_adj * d2);
            m3.add(w_adj * d2 * d);
            m4.add(w_adj * d2 * d2);
        }
        let var = m2.sum().max(0.0);
        let skew = if var > 0.0 {
            m3.sum() / var.powf(1.5)
        } else {
            0.0
        };
        let ekurt = if var > 0.0 {
            m4.sum() / (var * var) - 3.0
        } else {
            0.0
        };
        Some((mu, var, skew, ekurt, entropy))
    }
}

impl<D: ContinuousDist> ContinuousDist for Censored<D> {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (a_eff, b_eff) = self.eff_bounds();
        if x < a_eff || x > b_eff {
            return f64::NEG_INFINITY;
        }
        if self.left_atom_active() && x == a_eff {
            return self.inner.log_cdf(a_eff);
        }
        if self.right_atom_active() && x == b_eff {
            return self.inner.log_sf(b_eff);
        }
        self.inner.log_pdf(x)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (a_eff, b_eff) = self.eff_bounds();
        if x < a_eff {
            return 0.0;
        }
        if x >= b_eff {
            return 1.0;
        }
        self.inner.cdf(x)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (a_eff, b_eff) = self.eff_bounds();
        if x < a_eff {
            return 1.0;
        }
        if x >= b_eff {
            return 0.0;
        }
        self.inner.sf(x)
    }

    fn log_cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (a_eff, b_eff) = self.eff_bounds();
        if x < a_eff {
            return f64::NEG_INFINITY;
        }
        if x >= b_eff {
            return 0.0;
        }
        self.inner.log_cdf(x)
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (a_eff, b_eff) = self.eff_bounds();
        if x < a_eff {
            return 0.0;
        }
        if x >= b_eff {
            return f64::NEG_INFINITY;
        }
        self.inner.log_sf(x)
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        let (a_eff, b_eff) = self.eff_bounds();
        if p == 0.0 {
            return a_eff;
        }
        if p == 1.0 {
            return b_eff;
        }
        if self.left_atom_active() && p <= self.inner.cdf(a_eff) {
            return a_eff;
        }
        if self.right_atom_active() && (1.0 - p) < self.inner.sf(b_eff) {
            return b_eff;
        }
        self.inner.ppf(p).clamp(a_eff, b_eff)
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        let (a_eff, b_eff) = self.eff_bounds();
        if q == 0.0 {
            return b_eff;
        }
        if q == 1.0 {
            return a_eff;
        }
        if self.right_atom_active() && q < self.inner.sf(b_eff) {
            return b_eff;
        }
        if self.left_atom_active() && q >= self.inner.sf(a_eff) {
            return a_eff;
        }
        self.inner.isf(q).clamp(a_eff, b_eff)
    }

    fn mean(&self) -> Option<f64> {
        let (a_eff, b_eff) = self.eff_bounds();
        if (!a_eff.is_finite() || !b_eff.is_finite()) && self.inner.mean().is_none() {
            return None;
        }
        self.exact_moments_and_entropy().map(|m| m.0)
    }

    fn variance(&self) -> Option<f64> {
        let (a_eff, b_eff) = self.eff_bounds();
        if (!a_eff.is_finite() || !b_eff.is_finite()) && self.inner.variance().is_none() {
            return None;
        }
        self.exact_moments_and_entropy().map(|m| m.1)
    }

    fn skewness(&self) -> Option<f64> {
        let (a_eff, b_eff) = self.eff_bounds();
        if (!a_eff.is_finite() || !b_eff.is_finite()) && self.inner.skewness().is_none() {
            return None;
        }
        self.exact_moments_and_entropy().map(|m| m.2)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let (a_eff, b_eff) = self.eff_bounds();
        if (!a_eff.is_finite() || !b_eff.is_finite()) && self.inner.excess_kurtosis().is_none() {
            return None;
        }
        self.exact_moments_and_entropy().map(|m| m.3)
    }

    fn entropy(&self) -> f64 {
        self.exact_moments_and_entropy().map_or(f64::NAN, |m| m.4)
    }

    fn support(&self) -> (f64, f64) {
        self.eff_bounds()
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let (a_eff, b_eff) = self.eff_bounds();
        self.inner.sample(rng).clamp(a_eff, b_eff)
    }
}

// ============================================================================
// 3. Mixture<D>
// ============================================================================

/// Finite convex mixture $f(x) = \sum_{k=1}^K w_k f_k(x)$ over homogeneous continuous
/// component distributions with log-space density/CDF/SF evaluation, exact analytical
/// mixture moments, strictly bracketed quantile inversion, and ancestral sampling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mixture<D> {
    components: Vec<D>,
    weights: Vec<f64>,
    log_weights: Vec<f64>,
    cum_weights: Vec<f64>,
}

impl<D: ContinuousDist> Mixture<D> {
    /// Construct a validated finite mixture from `components` and strictly positive
    /// `weights` summing to `1.0` (within `1e-6`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `components` is empty, any weight is `<= 0`,
    /// or `sum(weights)` deviates from `1.0` by more than `1e-6`;
    /// [`SoError::DimensionMismatch`] if `components.len() != weights.len()`; or
    /// [`SoError::NonFiniteInput`] if any weight is non-finite.
    pub fn new(components: Vec<D>, weights: Vec<f64>) -> SoResult<Self> {
        if components.is_empty() {
            return Err(SoError::InvalidInput(
                "Mixture requires at least one component".to_owned(),
            ));
        }
        if components.len() != weights.len() {
            return Err(SoError::DimensionMismatch {
                context: "Mixture weights".to_owned(),
                expected: components.len(),
                actual: weights.len(),
            });
        }
        let mut sum = NeumaierSum::new();
        for (idx, &w) in weights.iter().enumerate() {
            if !w.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "weights".to_owned(),
                    index: idx,
                });
            }
            if w <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "Mixture weights must be strictly positive, got {w} at index {idx}"
                )));
            }
            sum.add(w);
        }
        let total = sum.sum();
        if (total - 1.0).abs() > 1e-6 {
            return Err(SoError::InvalidInput(format!(
                "Mixture weights must sum to 1.0, got {total}"
            )));
        }

        let norm_weights: Vec<f64> = weights.iter().map(|&w| w / total).collect();
        let log_weights: Vec<f64> = norm_weights.iter().map(|&w| w.ln()).collect();
        let mut cum_weights = Vec::with_capacity(norm_weights.len());
        let mut acc = 0.0_f64;
        for &w in &norm_weights {
            acc += w;
            cum_weights.push(acc);
        }
        if let Some(last) = cum_weights.last_mut() {
            *last = 1.0;
        }

        Ok(Self {
            components,
            weights: norm_weights,
            log_weights,
            cum_weights,
        })
    }

    /// Component distributions.
    #[inline]
    #[must_use]
    pub fn components(&self) -> &[D] {
        &self.components
    }

    /// Normalized mixture weights summing to `1.0`.
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Number of mixture components $K$.
    #[inline]
    #[must_use]
    pub fn n_components(&self) -> usize {
        self.components.len()
    }

    /// Natural logarithm of the mixture density (alias for [`ContinuousDist::log_pdf`]).
    #[inline]
    #[must_use]
    pub fn ln_pdf(&self, x: f64) -> f64 {
        self.log_pdf(x)
    }

    /// Quantile function (alias for [`ContinuousDist::ppf`]).
    #[inline]
    #[must_use]
    pub fn inv_cdf(&self, p: f64) -> f64 {
        self.ppf(p)
    }
}

impl<D: ContinuousDist> ContinuousDist for Mixture<D> {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let mut terms = Vec::with_capacity(self.components.len());
        for (c, &lw) in self.components.iter().zip(self.log_weights.iter()) {
            let lp = c.log_pdf(x);
            if lp.is_nan() {
                return f64::NAN;
            }
            if lp.is_finite() {
                terms.push(lw + lp);
            }
        }
        if terms.is_empty() {
            f64::NEG_INFINITY
        } else {
            logsumexp(&terms)
        }
    }

    fn log_cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let mut terms = Vec::with_capacity(self.components.len());
        for (c, &lw) in self.components.iter().zip(self.log_weights.iter()) {
            let lc = c.log_cdf(x);
            if lc.is_nan() {
                return f64::NAN;
            }
            if lc.is_finite() {
                terms.push(lw + lc);
            }
        }
        if terms.is_empty() {
            f64::NEG_INFINITY
        } else {
            logsumexp(&terms).min(0.0)
        }
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let mut terms = Vec::with_capacity(self.components.len());
        for (c, &lw) in self.components.iter().zip(self.log_weights.iter()) {
            let ls = c.log_sf(x);
            if ls.is_nan() {
                return f64::NAN;
            }
            if ls.is_finite() {
                terms.push(lw + ls);
            }
        }
        if terms.is_empty() {
            f64::NEG_INFINITY
        } else {
            logsumexp(&terms).min(0.0)
        }
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let mut sum = NeumaierSum::new();
        for (c, &w) in self.components.iter().zip(self.weights.iter()) {
            let v = c.cdf(x);
            if v.is_nan() {
                return f64::NAN;
            }
            sum.add(w * v);
        }
        sum.sum().clamp(0.0, 1.0)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let mut sum = NeumaierSum::new();
        for (c, &w) in self.components.iter().zip(self.weights.iter()) {
            let v = c.sf(x);
            if v.is_nan() {
                return f64::NAN;
            }
            sum.add(w * v);
        }
        sum.sum().clamp(0.0, 1.0)
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        let (sup_lo, sup_hi) = self.support();
        if p == 0.0 {
            return sup_lo;
        }
        if p == 1.0 {
            return sup_hi;
        }
        let mut lo_b = f64::INFINITY;
        let mut hi_b = f64::NEG_INFINITY;
        let mut init = 0.0_f64;
        for (c, &w) in self.components.iter().zip(self.weights.iter()) {
            let qk = c.ppf(p);
            if qk < lo_b {
                lo_b = qk;
            }
            if qk > hi_b {
                hi_b = qk;
            }
            init += w * qk;
        }
        if !lo_b.is_finite() || !hi_b.is_finite() {
            return invert_cdf_bracketed(|x| self.cdf(x), |x| self.pdf(x), p, 0.0, sup_lo, sup_hi);
        }
        if (hi_b - lo_b).abs() <= f64::EPSILON * lo_b.abs().max(1.0) {
            return 0.5 * (lo_b + hi_b);
        }
        let init_clamped = if init.is_finite() && init > lo_b && init < hi_b {
            init
        } else {
            0.5 * (lo_b + hi_b)
        };
        invert_cdf_bracketed(
            |x| self.cdf(x),
            |x| self.pdf(x),
            p,
            init_clamped,
            lo_b,
            hi_b,
        )
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        let (sup_lo, sup_hi) = self.support();
        if q == 0.0 {
            return sup_hi;
        }
        if q == 1.0 {
            return sup_lo;
        }
        let mut lo_b = f64::INFINITY;
        let mut hi_b = f64::NEG_INFINITY;
        let mut init = 0.0_f64;
        for (c, &w) in self.components.iter().zip(self.weights.iter()) {
            let qk = c.isf(q);
            if qk < lo_b {
                lo_b = qk;
            }
            if qk > hi_b {
                hi_b = qk;
            }
            init += w * qk;
        }
        if !lo_b.is_finite() || !hi_b.is_finite() {
            return invert_sf_bracketed(|x| self.sf(x), |x| self.pdf(x), q, 0.0, sup_lo, sup_hi);
        }
        if (hi_b - lo_b).abs() <= f64::EPSILON * lo_b.abs().max(1.0) {
            return 0.5 * (lo_b + hi_b);
        }
        let init_clamped = if init.is_finite() && init > lo_b && init < hi_b {
            init
        } else {
            0.5 * (lo_b + hi_b)
        };
        invert_sf_bracketed(|x| self.sf(x), |x| self.pdf(x), q, init_clamped, lo_b, hi_b)
    }

    fn mean(&self) -> Option<f64> {
        let mut sum = NeumaierSum::new();
        for (c, &w) in self.components.iter().zip(self.weights.iter()) {
            sum.add(w * c.mean()?);
        }
        Some(sum.sum())
    }

    fn variance(&self) -> Option<f64> {
        let mu = self.mean()?;
        let mut sum = NeumaierSum::new();
        for (c, &w) in self.components.iter().zip(self.weights.iter()) {
            let mk = c.mean()?;
            let vk = c.variance()?;
            let dk = mk - mu;
            sum.add(w * (vk + dk * dk));
        }
        Some(sum.sum().max(0.0))
    }

    fn skewness(&self) -> Option<f64> {
        let mu = self.mean()?;
        let var = self.variance()?;
        if var <= 0.0 {
            return Some(0.0);
        }
        let mut m3 = NeumaierSum::new();
        for (c, &w) in self.components.iter().zip(self.weights.iter()) {
            let mk = c.mean()?;
            let vk = c.variance()?;
            let sk = c.skewness()?;
            let dk = mk - mu;
            let mu3_k = sk * vk.powf(1.5);
            m3.add(w * (mu3_k + 3.0 * dk * vk + dk * dk * dk));
        }
        Some(m3.sum() / var.powf(1.5))
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let mu = self.mean()?;
        let var = self.variance()?;
        if var <= 0.0 {
            return Some(0.0);
        }
        let mut m4 = NeumaierSum::new();
        for (c, &w) in self.components.iter().zip(self.weights.iter()) {
            let mk = c.mean()?;
            let vk = c.variance()?;
            let sk = c.skewness()?;
            let ek = c.excess_kurtosis()?;
            let dk = mk - mu;
            let mu3_k = sk * vk.powf(1.5);
            let mu4_k = (ek + 3.0) * vk * vk;
            let dk2 = dk * dk;
            m4.add(w * (mu4_k + 4.0 * dk * mu3_k + 6.0 * dk2 * vk + dk2 * dk2));
        }
        Some(m4.sum() / (var * var) - 3.0)
    }

    fn entropy(&self) -> f64 {
        let a = self.ppf(1e-12);
        let b = self.isf(1e-12);
        if !a.is_finite() || !b.is_finite() || a >= b {
            return f64::NAN;
        }
        let mut knots = Vec::with_capacity(self.components.len() + 2);
        knots.push(a);
        knots.push(b);
        for c in &self.components {
            let m = c.ppf(0.5);
            if m.is_finite() && m > a && m < b {
                knots.push(m);
            }
        }
        knots.sort_by(f64::total_cmp);
        knots.dedup_by(|x, y| (*x - *y).abs() <= 1e-12 * x.abs().max(1.0));

        let (xi, wi) = gauss_legendre_nodes_weights(32);
        let mut ent = NeumaierSum::new();
        for win in knots.windows(2) {
            let mid = 0.5 * (win[0] + win[1]);
            let half = 0.5 * (win[1] - win[0]);
            for (&x_node, &w_node) in xi.iter().zip(wi.iter()) {
                let x = mid + half * x_node;
                let lp = self.log_pdf(x);
                if lp.is_finite() {
                    let fx = lp.exp();
                    if fx > 0.0 {
                        ent.add(-half * w_node * fx * lp);
                    }
                }
            }
        }
        ent.sum()
    }

    fn support(&self) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for c in &self.components {
            let (cl, ch) = c.support();
            if cl < lo {
                lo = cl;
            }
            if ch > hi {
                hi = ch;
            }
        }
        (lo, hi)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let u = rng.next_f64();
        let idx = self
            .cum_weights
            .iter()
            .position(|&cw| u < cw)
            .unwrap_or(self.components.len() - 1);
        self.components[idx].sample(rng)
    }
}
