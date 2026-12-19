//! Unified probability distribution traits for continuous, discrete, and
//! multivariate distributions in StatOxide.

use so_core::{SoResult, SoRng};
use so_linalg::Mat;

/// Unified interface for univariate continuous probability distributions.
///
/// Every implementation guarantees:
/// - Tail-accurate upper survival function [`sf`](Self::sf) without naive
///   `1.0 - cdf(x)` cancellation when the upper tail is small.
/// - Deterministic sampling via [`SoRng`].
/// - Explicit `Option<f64>` moment reporting (`None` when a moment diverges or
///   does not exist, e.g. Cauchy or low-df Student-$t$).
pub trait ContinuousDist {
    /// Probability density function $f(x)$.
    #[must_use]
    fn pdf(&self, x: f64) -> f64 {
        let lp = self.log_pdf(x);
        if lp.is_nan() {
            f64::NAN
        } else if lp == f64::NEG_INFINITY {
            0.0
        } else {
            lp.exp()
        }
    }

    /// Natural logarithm of the probability density function $\ln f(x)$.
    #[must_use]
    fn log_pdf(&self, x: f64) -> f64;

    /// Cumulative distribution function $F(x) = P(X \le x)$.
    #[must_use]
    fn cdf(&self, x: f64) -> f64;

    /// Survival function (complementary CDF) $\bar{F}(x) = P(X > x)$.
    #[must_use]
    fn sf(&self, x: f64) -> f64;

    /// Natural logarithm of the cumulative distribution function $\ln F(x)$.
    #[must_use]
    fn log_cdf(&self, x: f64) -> f64 {
        let c = self.cdf(x);
        if c.is_nan() {
            f64::NAN
        } else if c <= 0.0 {
            f64::NEG_INFINITY
        } else if c >= 1.0 {
            0.0
        } else if c > 0.5 {
            let s = self.sf(x);
            if s <= 0.0 { 0.0 } else { (-s).ln_1p() }
        } else {
            c.ln()
        }
    }

    /// Natural logarithm of the survival function $\ln \bar{F}(x)$.
    #[must_use]
    fn log_sf(&self, x: f64) -> f64 {
        let s = self.sf(x);
        if s.is_nan() {
            f64::NAN
        } else if s <= 0.0 {
            f64::NEG_INFINITY
        } else if s >= 1.0 {
            0.0
        } else if s > 0.5 {
            let c = self.cdf(x);
            if c <= 0.0 { 0.0 } else { (-c).ln_1p() }
        } else {
            s.ln()
        }
    }

    /// Percent point function (quantile / inverse CDF) $F^{-1}(p)$ for $p \in [0, 1]$.
    #[must_use]
    fn ppf(&self, p: f64) -> f64;

    /// Inverse survival function $\bar{F}^{-1}(q)$ for $q \in [0, 1]$.
    #[must_use]
    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        self.ppf(1.0 - q)
    }

    /// Analytical expectation $E\[X\]$, or `None` if undefined or infinite.
    #[must_use]
    fn mean(&self) -> Option<f64>;

    /// Analytical variance $\operatorname{Var}(X)$, or `None` if undefined or infinite.
    #[must_use]
    fn variance(&self) -> Option<f64>;

    /// Analytical skewness $\gamma_1 = \mu_3 / \sigma^3$, or `None` if undefined or infinite.
    #[must_use]
    fn skewness(&self) -> Option<f64>;

    /// Analytical excess kurtosis $\gamma_2 = \mu_4 / \sigma^4 - 3$, or `None` if undefined or infinite.
    #[must_use]
    fn excess_kurtosis(&self) -> Option<f64>;

    /// Differential entropy $h(X) = -\int f(x) \ln f(x)\,dx$ in nats.
    #[must_use]
    fn entropy(&self) -> f64;

    /// Support bounds `(lower, upper)` (may be infinite).
    #[must_use]
    fn support(&self) -> (f64, f64);

    /// Draw a single deterministic variate using `rng`.
    fn sample(&self, rng: &mut SoRng) -> f64;

    /// Draw `n` independent variates using `rng`.
    fn sample_vec(&self, rng: &mut SoRng, n: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.sample(rng));
        }
        out
    }
}

/// Unified interface for univariate integer-valued discrete probability distributions.
pub trait DiscreteDist {
    /// Probability mass function $P(X = k)$.
    #[must_use]
    fn pmf(&self, k: i64) -> f64 {
        let lp = self.log_pmf(k);
        if lp.is_nan() {
            f64::NAN
        } else if lp == f64::NEG_INFINITY {
            0.0
        } else {
            lp.exp()
        }
    }

    /// Natural logarithm of the probability mass function $\ln P(X = k)$.
    #[must_use]
    fn log_pmf(&self, k: i64) -> f64;

    /// Cumulative distribution function $F(k) = P(X \le k)$.
    #[must_use]
    fn cdf(&self, k: i64) -> f64;

    /// Survival function $\bar{F}(k) = P(X > k)$ computed accurately in the upper tail.
    #[must_use]
    fn sf(&self, k: i64) -> f64;

    /// Percent point function: smallest integer $k$ in the support with $F(k) \ge p$.
    #[must_use]
    fn ppf(&self, p: f64) -> i64;

    /// Analytical expectation $E\[X\]$, or `None` if undefined or infinite.
    #[must_use]
    fn mean(&self) -> Option<f64>;

    /// Analytical variance $\operatorname{Var}(X)$, or `None` if undefined or infinite.
    #[must_use]
    fn variance(&self) -> Option<f64>;

    /// Shannon entropy $H(X) = -\sum_k p_k \ln p_k$ in nats.
    #[must_use]
    fn entropy(&self) -> f64;

    /// Support bounds `(min_k, max_k)` where `None` denotes unbounded above (`+inf`).
    #[must_use]
    fn support(&self) -> (i64, Option<i64>);

    /// Draw a single deterministic variate using `rng`.
    fn sample(&self, rng: &mut SoRng) -> i64;

    /// Draw `n` independent variates using `rng`.
    fn sample_vec(&self, rng: &mut SoRng, n: usize) -> Vec<i64> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.sample(rng));
        }
        out
    }
}

/// Unified interface for multivariate and matrix-variate probability distributions.
///
/// Matrix-variate distributions (`Wishart`, `InverseWishart`, `LkjCorr`, `MatrixNormal`)
/// flatten realizations in row-major order for this trait while also exposing typed
/// matrix methods (`log_pdf_mat`, `sample_mat`, etc.).
pub trait MultivariateDist {
    /// Ambient flattened vector dimension $d$.
    #[must_use]
    fn dim(&self) -> usize;

    /// Natural logarithm of the density or mass function $\ln f(x)$.
    ///
    /// # Errors
    ///
    /// Returns [`so_core::SoError::DimensionMismatch`] if `x.len() != self.dim()`, or
    /// [`so_core::SoError::NonFiniteInput`] if `x` contains non-finite values.
    fn log_pdf(&self, x: &[f64]) -> SoResult<f64>;

    /// Density or mass function $f(x) = \exp(\ln f(x))$.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`Self::log_pdf`].
    fn pdf(&self, x: &[f64]) -> SoResult<f64> {
        let lp = self.log_pdf(x)?;
        if lp == f64::NEG_INFINITY {
            Ok(0.0)
        } else {
            Ok(lp.exp())
        }
    }

    /// Analytical expectation vector $E\[X\] \in \mathbb{R}^d$.
    #[must_use]
    fn mean(&self) -> Vec<f64>;

    /// Analytical covariance matrix $\operatorname{Cov}(X) \in \mathbb{R}^{d \times d}$,
    /// or `None` when the covariance is undefined. Numerical failures return an error.
    fn cov(&self) -> SoResult<Option<Mat<f64>>>;

    /// Differential (or discrete) entropy in nats.
    #[must_use]
    fn entropy(&self) -> f64;

    /// Draw a single realization $x \in \mathbb{R}^d$ using `rng`.
    fn sample(&self, rng: &mut SoRng) -> SoResult<Vec<f64>>;
}
