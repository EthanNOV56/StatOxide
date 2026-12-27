//! Forward-mode automatic differentiation via [`Dual`] (exact first derivatives)
//! and [`HyperDual`] (exact mixed second partial derivatives) numbers.
//!
//! All special-function derivatives delegate to `so-special` and avoid catastrophic
//! cancellation in extreme tails (e.g., inverse Mills ratio $\phi(x) / \Phi(x)$ via
//! `erfcx`, cancellation-free `expit(x) * expit(-x)`, and asymptotic tail derivatives
//! for $\ln \Phi(x)$).

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};
use std::iter::{Product, Sum};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use so_core::{SoError, SoResult, validate_finite_slice};
use so_linalg::Mat;

/// Exact $1 / \sqrt{2\pi}$.
const INV_SQRT_2PI: f64 = 0.3989422804014327;

/// Exact $\sqrt{2 / \pi} = \frac{2}{\sqrt{\pi}} \cdot \frac{1}{\sqrt{2}}$.
const SQRT_2_OVER_PI: f64 = FRAC_2_SQRT_PI * FRAC_1_SQRT_2;

/// Cancellation-free $\operatorname{sech}^2(x) = 1 / \cosh^2(x)$.
#[inline]
pub(crate) fn sech_sq(x: f64) -> f64 {
    if x.abs() <= 1.0 {
        let t = x.tanh();
        (1.0 - t) * (1.0 + t)
    } else {
        let c = x.cosh();
        if c.is_infinite() {
            0.0
        } else {
            let inv = 1.0 / c;
            inv * inv
        }
    }
}

/// First derivative of $\ln \Phi(x)$: the inverse Mills ratio $r(x) = \phi(x) / \Phi(x)$.
///
/// Uses the exact identity $r(x) = \sqrt{2/\pi} / \operatorname{erfcx}(-x / \sqrt{2})$
/// for $x < 0$ so that $e^{-x^2/2}$ cancels analytically and extreme left tails
/// (e.g., $x = -40$ or $x = -10^6$) remain accurate and finite without $0/0$.
#[inline]
pub(crate) fn log_ndtr_deriv(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= 0.0 {
        if x == f64::INFINITY {
            return 0.0;
        }
        INV_SQRT_2PI * (-0.5 * x * x).exp() / so_special::norm_cdf(x)
    } else {
        SQRT_2_OVER_PI / so_special::erfcx(-x * FRAC_1_SQRT_2)
    }
}

/// Positive-term Laplace continued fraction for $u_1(t) = r(-t) - t = \phi(t)/\Phi(-t) - t$
/// and its first two derivatives w.r.t. $t = -x \ge 5.5$:
/// $u_k(t) = \frac{k}{t + u_{k+1}(t)}$ (`k = 40..=1`), yielding
/// - $r'(-t) = -1 - u_1'(t)$ (`-1.0 - d1`), and
/// - $r''(-t) = u_1''(t)$ (`d2`),
///
/// free of subtractive cancellation across the entire left tail ($< 10^{-15}$ relative error).
#[inline]
fn log_ndtr_tail_cf(t: f64) -> (f64, f64, f64) {
    let (mut d0, mut d1, mut d2) = (0.0_f64, 0.0_f64, 0.0_f64);
    for k in (1..=40).rev() {
        let kf = f64::from(k);
        let inv = 1.0 / (t + d0);
        let kp = 1.0 + d1;
        let u0 = kf * inv;
        let u1 = -u0 * kp * inv;
        let u2 = u0 * (2.0 * kp * kp * inv - d2) * inv;
        d0 = u0;
        d1 = u1;
        d2 = u2;
    }
    (d0, d1, d2)
}

/// Second derivative of $\ln \Phi(x)$: $r'(x) = -r(x)(x + r(x))$.
///
/// Uses the differentiated positive-term Laplace continued fraction for $x \le -5.5$
/// to eliminate subtractive cancellation in $x + r(x)$ across the entire left tail.
#[inline]
pub(crate) fn log_ndtr_deriv2(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x <= -1e100 {
        return -1.0;
    }
    if x <= -5.5 {
        -1.0 - log_ndtr_tail_cf(-x).1
    } else {
        let r = log_ndtr_deriv(x);
        -r * (x + r)
    }
}

/// Third derivative of $\ln \Phi(x)$: $r''(x) = \frac{d^2}{dx^2}\bigl(\phi(x)/\Phi(x)\bigr)$.
///
/// Uses the differentiated positive-term Laplace continued fraction for $x \le -5.5$
/// to avoid triple subtractive cancellation and seam discontinuities in the left tail.
#[inline]
pub(crate) fn log_ndtr_deriv3(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() || x <= -1e100 {
        return 0.0;
    }
    if x <= -5.5 {
        log_ndtr_tail_cf(-x).2
    } else {
        let r = log_ndtr_deriv(x);
        let r1 = log_ndtr_deriv2(x);
        -r1 * (x + r) - r * (1.0 + r1)
    }
}

/// Helper to raise `x` to integer power `n - offset` without `i32` underflow.
#[inline]
fn pow_int_shifted(x: f64, n: i32, offset: i32) -> f64 {
    if let Some(exp) = n.checked_sub(offset) {
        x.powi(exp)
    } else {
        x.powf(f64::from(n) - f64::from(offset))
    }
}

/// First-order forward-mode dual number $a + b \varepsilon$ with $\varepsilon^2 = 0$.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Dual {
    /// Primal value $f(x)$.
    pub val: f64,
    /// Directional derivative $f'(x) \cdot \dot{x}$.
    pub deriv: f64,
}

impl Dual {
    /// Construct a dual number from primal value and directional derivative.
    #[inline]
    #[must_use]
    pub const fn new(val: f64, deriv: f64) -> Self {
        Self { val, deriv }
    }

    /// Construct a constant dual number with zero derivative.
    #[inline]
    #[must_use]
    pub const fn constant(val: f64) -> Self {
        Self { val, deriv: 0.0 }
    }

    /// Construct an independent variable dual number with unit derivative `1.0`.
    #[inline]
    #[must_use]
    pub const fn variable(val: f64) -> Self {
        Self { val, deriv: 1.0 }
    }

    /// Return `true` if both `val` and `deriv` are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.val.is_finite() && self.deriv.is_finite()
    }

    /// Absolute value $|x|$ with symmetric subgradient `0.0` at $x = 0$.
    #[inline]
    #[must_use]
    pub fn abs(self) -> Self {
        let deriv = if self.val > 0.0 {
            self.deriv
        } else if self.val < 0.0 {
            -self.deriv
        } else {
            0.0
        };
        Self::new(self.val.abs(), deriv)
    }

    /// Multiplicative inverse $1 / x$.
    #[inline]
    #[must_use]
    pub fn recip(self) -> Self {
        let r = self.val.recip();
        let deriv = if self.deriv == 0.0 {
            0.0
        } else {
            -self.deriv * r * r
        };
        Self::new(r, deriv)
    }

    /// Square $x^2$.
    #[inline]
    #[must_use]
    pub fn square(self) -> Self {
        Self::new(self.val * self.val, 2.0 * self.val * self.deriv)
    }

    /// Square root $\sqrt{x}$.
    #[inline]
    #[must_use]
    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        let deriv = if self.deriv == 0.0 {
            0.0
        } else {
            0.5 * self.deriv / s
        };
        Self::new(s, deriv)
    }

    /// Real power $x^p$ with constant exponent $p$.
    #[inline]
    #[must_use]
    pub fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            return Self::new(1.0, 0.0);
        }
        if p == 1.0 {
            return self;
        }
        if p == 2.0 {
            return self.square();
        }
        let val = self.val.powf(p);
        let deriv = if self.deriv == 0.0 {
            0.0
        } else {
            p * self.val.powf(p - 1.0) * self.deriv
        };
        Self::new(val, deriv)
    }

    /// Integer power $x^n$.
    #[inline]
    #[must_use]
    pub fn powi(self, n: i32) -> Self {
        if n == 0 {
            return Self::new(1.0, 0.0);
        }
        if n == 1 {
            return self;
        }
        if n == 2 {
            return self.square();
        }
        let val = self.val.powi(n);
        let deriv = if self.deriv == 0.0 {
            0.0
        } else {
            f64::from(n) * pow_int_shifted(self.val, n, 1) * self.deriv
        };
        Self::new(val, deriv)
    }

    /// General dual power $a^b$ for differentiable base $a$ and exponent $b$.
    #[inline]
    #[must_use]
    pub fn pow(self, exp: Self) -> Self {
        if exp.deriv == 0.0 {
            return self.powf(exp.val);
        }
        let val = self.val.powf(exp.val);
        let da = if self.deriv == 0.0 || exp.val == 0.0 {
            0.0
        } else {
            exp.val * self.val.powf(exp.val - 1.0) * self.deriv
        };
        let db = val * self.val.ln() * exp.deriv;
        Self::new(val, da + db)
    }

    /// Exponential $e^x$.
    #[inline]
    #[must_use]
    pub fn exp(self) -> Self {
        let e = self.val.exp();
        Self::new(e, e * self.deriv)
    }

    /// Cancellation-free $e^x - 1$.
    #[inline]
    #[must_use]
    pub fn exp_m1(self) -> Self {
        Self::new(self.val.exp_m1(), self.val.exp() * self.deriv)
    }

    /// Natural logarithm $\ln(x)$.
    #[inline]
    #[must_use]
    pub fn ln(self) -> Self {
        Self::new(self.val.ln(), self.deriv / self.val)
    }

    /// Cancellation-free $\ln(1 + x)$.
    #[inline]
    #[must_use]
    pub fn ln_1p(self) -> Self {
        Self::new(self.val.ln_1p(), self.deriv / (1.0 + self.val))
    }

    /// Sine $\sin(x)$.
    #[inline]
    #[must_use]
    pub fn sin(self) -> Self {
        let (s, c) = self.val.sin_cos();
        Self::new(s, c * self.deriv)
    }

    /// Cosine $\cos(x)$.
    #[inline]
    #[must_use]
    pub fn cos(self) -> Self {
        let (s, c) = self.val.sin_cos();
        Self::new(c, -s * self.deriv)
    }

    /// Tangent $\tan(x)$.
    #[inline]
    #[must_use]
    pub fn tan(self) -> Self {
        let (s, c) = self.val.sin_cos();
        Self::new(s / c, self.deriv / (c * c))
    }

    /// Hyperbolic sine $\sinh(x)$.
    #[inline]
    #[must_use]
    pub fn sinh(self) -> Self {
        Self::new(self.val.sinh(), self.val.cosh() * self.deriv)
    }

    /// Hyperbolic cosine $\cosh(x)$.
    #[inline]
    #[must_use]
    pub fn cosh(self) -> Self {
        Self::new(self.val.cosh(), self.val.sinh() * self.deriv)
    }

    /// Hyperbolic tangent $\tanh(x)$ with cancellation-free derivative $\operatorname{sech}^2(x)$.
    #[inline]
    #[must_use]
    pub fn tanh(self) -> Self {
        Self::new(self.val.tanh(), sech_sq(self.val) * self.deriv)
    }

    /// Inverse sine $\arcsin(x)$.
    #[inline]
    #[must_use]
    pub fn asin(self) -> Self {
        let denom = ((1.0 - self.val) * (1.0 + self.val)).sqrt();
        Self::new(self.val.asin(), self.deriv / denom)
    }

    /// Inverse cosine $\arccos(x)$.
    #[inline]
    #[must_use]
    pub fn acos(self) -> Self {
        let denom = ((1.0 - self.val) * (1.0 + self.val)).sqrt();
        Self::new(self.val.acos(), -self.deriv / denom)
    }

    /// Inverse tangent $\arctan(x)$.
    #[inline]
    #[must_use]
    pub fn atan(self) -> Self {
        Self::new(self.val.atan(), self.deriv / (1.0 + self.val * self.val))
    }

    /// Overflow-safe softplus $\ln(1 + e^x)$ with derivative $\operatorname{expit}(x)$.
    #[inline]
    #[must_use]
    pub fn softplus(self) -> Self {
        Self::new(
            so_special::softplus(self.val),
            so_special::expit(self.val) * self.deriv,
        )
    }

    /// Logistic sigmoid $\operatorname{expit}(x) = (1 + e^{-x})^{-1}$ with
    /// cancellation-free derivative $\operatorname{expit}(x)\operatorname{expit}(-x)$.
    #[inline]
    #[must_use]
    pub fn expit(self) -> Self {
        let p = so_special::expit(self.val);
        let q = so_special::expit(-self.val);
        Self::new(p, p * q * self.deriv)
    }

    /// Log-odds $\operatorname{logit}(p) = \ln\bigl(\frac{p}{1 - p}\bigr)$ with
    /// derivative $\frac{1}{p (1 - p)}$.
    #[inline]
    #[must_use]
    pub fn logit(self) -> Self {
        Self::new(
            so_special::logit(self.val),
            self.deriv / (self.val * (1.0 - self.val)),
        )
    }

    /// Log-gamma $\ln \Gamma(x)$ with exact derivative $\psi(x)$ (`digamma`).
    #[inline]
    #[must_use]
    pub fn lgamma(self) -> Self {
        Self::new(
            so_special::lgamma(self.val),
            so_special::digamma(self.val) * self.deriv,
        )
    }

    /// Digamma $\psi(x)$ with exact derivative $\psi_1(x)$ (`trigamma`).
    #[inline]
    #[must_use]
    pub fn digamma(self) -> Self {
        Self::new(
            so_special::digamma(self.val),
            so_special::trigamma(self.val) * self.deriv,
        )
    }

    /// Error function $\operatorname{erf}(x)$.
    #[inline]
    #[must_use]
    pub fn erf(self) -> Self {
        let d = FRAC_2_SQRT_PI * (-self.val * self.val).exp();
        Self::new(so_special::erf(self.val), d * self.deriv)
    }

    /// Complementary error function $\operatorname{erfc}(x)$.
    #[inline]
    #[must_use]
    pub fn erfc(self) -> Self {
        let d = -FRAC_2_SQRT_PI * (-self.val * self.val).exp();
        Self::new(so_special::erfc(self.val), d * self.deriv)
    }

    /// Standard normal CDF $\Phi(x)$ with derivative $\phi(x)$.
    #[inline]
    #[must_use]
    pub fn norm_cdf(self) -> Self {
        let pdf = INV_SQRT_2PI * (-0.5 * self.val * self.val).exp();
        Self::new(so_special::norm_cdf(self.val), pdf * self.deriv)
    }

    /// Log standard normal CDF $\ln \Phi(x)$ with extreme-left-tail-stable
    /// derivative $\phi(x) / \Phi(x)$ computed via `erfcx`.
    #[inline]
    #[must_use]
    pub fn log_ndtr(self) -> Self {
        Self::new(
            so_special::log_ndtr(self.val),
            log_ndtr_deriv(self.val) * self.deriv,
        )
    }

    /// Log standard normal survival function $\ln \bar{\Phi}(x) = \ln \Phi(-x)$
    /// with extreme-right-tail-stable derivative $-\phi(x) / \bar{\Phi}(x)$.
    #[inline]
    #[must_use]
    pub fn log_norm_sf(self) -> Self {
        Self::new(
            so_special::log_norm_sf(self.val),
            -log_ndtr_deriv(-self.val) * self.deriv,
        )
    }
}

impl From<f64> for Dual {
    #[inline]
    fn from(val: f64) -> Self {
        Self::constant(val)
    }
}

impl Neg for Dual {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.val, -self.deriv)
    }
}

impl Add for Dual {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.val + rhs.val, self.deriv + rhs.deriv)
    }
}

impl Add<f64> for Dual {
    type Output = Self;

    #[inline]
    fn add(self, rhs: f64) -> Self {
        Self::new(self.val + rhs, self.deriv)
    }
}

impl Add<Dual> for f64 {
    type Output = Dual;

    #[inline]
    fn add(self, rhs: Dual) -> Dual {
        Dual::new(self + rhs.val, rhs.deriv)
    }
}

impl AddAssign for Dual {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.val += rhs.val;
        self.deriv += rhs.deriv;
    }
}

impl AddAssign<f64> for Dual {
    #[inline]
    fn add_assign(&mut self, rhs: f64) {
        self.val += rhs;
    }
}

impl Sub for Dual {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.val - rhs.val, self.deriv - rhs.deriv)
    }
}

impl Sub<f64> for Dual {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: f64) -> Self {
        Self::new(self.val - rhs, self.deriv)
    }
}

impl Sub<Dual> for f64 {
    type Output = Dual;

    #[inline]
    fn sub(self, rhs: Dual) -> Dual {
        Dual::new(self - rhs.val, -rhs.deriv)
    }
}

impl SubAssign for Dual {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.val -= rhs.val;
        self.deriv -= rhs.deriv;
    }
}

impl SubAssign<f64> for Dual {
    #[inline]
    fn sub_assign(&mut self, rhs: f64) {
        self.val -= rhs;
    }
}

impl Mul for Dual {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.val * rhs.val,
            self.deriv * rhs.val + self.val * rhs.deriv,
        )
    }
}

impl Mul<f64> for Dual {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.val * rhs, self.deriv * rhs)
    }
}

impl Mul<Dual> for f64 {
    type Output = Dual;

    #[inline]
    fn mul(self, rhs: Dual) -> Dual {
        Dual::new(self * rhs.val, self * rhs.deriv)
    }
}

impl MulAssign for Dual {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        let val = self.val * rhs.val;
        let deriv = self.deriv * rhs.val + self.val * rhs.deriv;
        self.val = val;
        self.deriv = deriv;
    }
}

impl MulAssign<f64> for Dual {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.val *= rhs;
        self.deriv *= rhs;
    }
}

impl Div for Dual {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q = self.val / rhs.val;
        let deriv = (self.deriv - q * rhs.deriv) / rhs.val;
        Self::new(q, deriv)
    }
}

impl Div<f64> for Dual {
    type Output = Self;

    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self::new(self.val / rhs, self.deriv / rhs)
    }
}

impl Div<Dual> for f64 {
    type Output = Dual;

    #[inline]
    fn div(self, rhs: Dual) -> Dual {
        let q = self / rhs.val;
        Dual::new(q, -q * rhs.deriv / rhs.val)
    }
}

impl DivAssign for Dual {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        let q = self.val / rhs.val;
        let deriv = (self.deriv - q * rhs.deriv) / rhs.val;
        self.val = q;
        self.deriv = deriv;
    }
}

impl DivAssign<f64> for Dual {
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        self.val /= rhs;
        self.deriv /= rhs;
    }
}

impl Sum for Dual {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::constant(0.0), Add::add)
    }
}

impl<'a> Sum<&'a Self> for Dual {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().fold(Self::constant(0.0), Add::add)
    }
}

impl Product for Dual {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::constant(1.0), Mul::mul)
    }
}

impl<'a> Product<&'a Self> for Dual {
    fn product<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().fold(Self::constant(1.0), Mul::mul)
    }
}

/// Second-order hyper-dual number
/// $v + d_1 \varepsilon_1 + d_2 \varepsilon_2 + d_{12} \varepsilon_1 \varepsilon_2$
/// with $\varepsilon_1^2 = \varepsilon_2^2 = 0$ and $\varepsilon_1 \varepsilon_2 \ne 0$.
///
/// Evaluates exact mixed second partial derivatives $\frac{\partial^2 f}{\partial x_i \partial x_j}$
/// free of finite-difference step-size truncation or subtractive cancellation errors.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HyperDual {
    /// Primal value $f(x)$.
    pub val: f64,
    /// First-direction derivative $\partial_{\varepsilon_1} f(x)$.
    pub d1: f64,
    /// Second-direction derivative $\partial_{\varepsilon_2} f(x)$.
    pub d2: f64,
    /// Mixed second partial derivative $\partial_{\varepsilon_1} \partial_{\varepsilon_2} f(x)$.
    pub d12: f64,
}

/// Alias for stack-allocated `#[repr(C)]` second-order hyper-dual numbers used in
/// third-order Forward-over-Reverse sweeps (`CompiledGraph::eval_third_dir`).
pub type Dual2 = HyperDual;

impl HyperDual {
    /// Construct a hyper-dual number from all four components.
    #[inline]
    #[must_use]
    pub const fn new(val: f64, d1: f64, d2: f64, d12: f64) -> Self {
        Self { val, d1, d2, d12 }
    }

    /// Construct a constant hyper-dual number with zero derivatives.
    #[inline]
    #[must_use]
    pub const fn constant(val: f64) -> Self {
        Self {
            val,
            d1: 0.0,
            d2: 0.0,
            d12: 0.0,
        }
    }

    /// Return `true` if all four components are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.val.is_finite() && self.d1.is_finite() && self.d2.is_finite() && self.d12.is_finite()
    }

    /// Return `true` if all derivative components are identically zero.
    #[inline]
    #[must_use]
    fn has_zero_derivs(self) -> bool {
        self.d1 == 0.0 && self.d2 == 0.0 && self.d12 == 0.0
    }

    /// Return `true` if all four components are identically zero.
    #[inline]
    #[must_use]
    pub fn is_zero(self) -> bool {
        self.val == 0.0 && self.d1 == 0.0 && self.d2 == 0.0 && self.d12 == 0.0
    }

    /// Exact second-order univariate chain rule:
    /// $f(x_0 + \Delta) = f_0 + f_1 \Delta + \frac{1}{2} f_2 \Delta^2$
    /// where $\Delta^2 = 2 d_1 d_2 \varepsilon_1 \varepsilon_2$.
    ///
    /// Guards zero tangent components explicitly so `(±Inf) * 0.0` never produces `NaN`
    /// along unperturbed directions in cross-directional or colored sweeps.
    #[inline]
    #[must_use]
    pub(crate) fn chain_univariate(self, f0: f64, f1: f64, f2: f64) -> Self {
        let d1 = if self.d1 == 0.0 { 0.0 } else { f1 * self.d1 };
        let d2 = if self.d2 == 0.0 { 0.0 } else { f1 * self.d2 };
        let t1 = if self.d12 == 0.0 { 0.0 } else { f1 * self.d12 };
        let t2 = if self.d1 == 0.0 || self.d2 == 0.0 {
            0.0
        } else {
            f2 * self.d1 * self.d2
        };
        Self {
            val: f0,
            d1,
            d2,
            d12: t1 + t2,
        }
    }

    /// Absolute value $|x|$ with symmetric subgradient `0.0` at $x = 0$.
    #[inline]
    #[must_use]
    pub fn abs(self) -> Self {
        let sgn = if self.val > 0.0 {
            1.0
        } else if self.val < 0.0 {
            -1.0
        } else {
            0.0
        };
        self.chain_univariate(self.val.abs(), sgn, 0.0)
    }

    /// Multiplicative inverse $1 / x$.
    #[inline]
    #[must_use]
    pub fn recip(self) -> Self {
        let r = self.val.recip();
        if self.has_zero_derivs() {
            return Self::constant(r);
        }
        let r2 = r * r;
        self.chain_univariate(r, -r2, 2.0 * r2 * r)
    }

    /// Square $x^2$.
    #[inline]
    #[must_use]
    pub fn square(self) -> Self {
        self.chain_univariate(self.val * self.val, 2.0 * self.val, 2.0)
    }

    /// Square root $\sqrt{x}$.
    #[inline]
    #[must_use]
    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        if self.has_zero_derivs() {
            return Self::constant(s);
        }
        let f1 = 0.5 / s;
        let f2 = -0.25 / (self.val * s);
        self.chain_univariate(s, f1, f2)
    }

    /// Real power $x^p$ with constant exponent $p$.
    #[inline]
    #[must_use]
    pub fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            return Self::constant(1.0);
        }
        if p == 1.0 {
            return self;
        }
        if p == 2.0 {
            return self.square();
        }
        let f0 = self.val.powf(p);
        if self.has_zero_derivs() {
            return Self::constant(f0);
        }
        let f1 = p * self.val.powf(p - 1.0);
        let f2 = p * (p - 1.0) * self.val.powf(p - 2.0);
        self.chain_univariate(f0, f1, f2)
    }

    /// Integer power $x^n$.
    #[inline]
    #[must_use]
    pub fn powi(self, n: i32) -> Self {
        if n == 0 {
            return Self::constant(1.0);
        }
        if n == 1 {
            return self;
        }
        if n == 2 {
            return self.square();
        }
        let f0 = self.val.powi(n);
        if self.has_zero_derivs() {
            return Self::constant(f0);
        }
        let nf = f64::from(n);
        let f1 = nf * pow_int_shifted(self.val, n, 1);
        let f2 = nf * (nf - 1.0) * pow_int_shifted(self.val, n, 2);
        self.chain_univariate(f0, f1, f2)
    }

    /// General hyper-dual power $a^b$ for differentiable base $a$ and exponent $b$.
    #[inline]
    #[must_use]
    pub fn pow(self, exp: Self) -> Self {
        if exp.has_zero_derivs() {
            return self.powf(exp.val);
        }
        (exp * self.ln()).exp()
    }

    /// Exponential $e^x$.
    #[inline]
    #[must_use]
    pub fn exp(self) -> Self {
        let e = self.val.exp();
        self.chain_univariate(e, e, e)
    }

    /// Cancellation-free $e^x - 1$.
    #[inline]
    #[must_use]
    pub fn exp_m1(self) -> Self {
        let e = self.val.exp();
        self.chain_univariate(self.val.exp_m1(), e, e)
    }

    /// Natural logarithm $\ln(x)$.
    #[inline]
    #[must_use]
    pub fn ln(self) -> Self {
        let inv = 1.0 / self.val;
        self.chain_univariate(self.val.ln(), inv, -inv * inv)
    }

    /// Cancellation-free $\ln(1 + x)$.
    #[inline]
    #[must_use]
    pub fn ln_1p(self) -> Self {
        let inv = 1.0 / (1.0 + self.val);
        self.chain_univariate(self.val.ln_1p(), inv, -inv * inv)
    }

    /// Sine $\sin(x)$.
    #[inline]
    #[must_use]
    pub fn sin(self) -> Self {
        let (s, c) = self.val.sin_cos();
        self.chain_univariate(s, c, -s)
    }

    /// Cosine $\cos(x)$.
    #[inline]
    #[must_use]
    pub fn cos(self) -> Self {
        let (s, c) = self.val.sin_cos();
        self.chain_univariate(c, -s, -c)
    }

    /// Tangent $\tan(x)$.
    #[inline]
    #[must_use]
    pub fn tan(self) -> Self {
        let (s, c) = self.val.sin_cos();
        let t = s / c;
        let sec2 = 1.0 / (c * c);
        self.chain_univariate(t, sec2, 2.0 * t * sec2)
    }

    /// Hyperbolic sine $\sinh(x)$.
    #[inline]
    #[must_use]
    pub fn sinh(self) -> Self {
        let sh = self.val.sinh();
        let ch = self.val.cosh();
        self.chain_univariate(sh, ch, sh)
    }

    /// Hyperbolic cosine $\cosh(x)$.
    #[inline]
    #[must_use]
    pub fn cosh(self) -> Self {
        let sh = self.val.sinh();
        let ch = self.val.cosh();
        self.chain_univariate(ch, sh, ch)
    }

    /// Hyperbolic tangent $\tanh(x)$.
    #[inline]
    #[must_use]
    pub fn tanh(self) -> Self {
        let t = self.val.tanh();
        let s2 = sech_sq(self.val);
        self.chain_univariate(t, s2, -2.0 * t * s2)
    }

    /// Cancellation-free $\operatorname{sech}^2(x) = 1 / \cosh^2(x)$ with exact
    /// first and second derivatives for third-order `tanh` reverse differentiation.
    #[inline]
    #[must_use]
    pub fn sech_sq_val(self) -> Self {
        let t = self.val.tanh();
        let s2 = sech_sq(self.val);
        self.chain_univariate(s2, -2.0 * t * s2, 2.0 * s2 * (2.0 * t * t - s2))
    }

    /// Inverse sine $\arcsin(x)$.
    #[inline]
    #[must_use]
    pub fn asin(self) -> Self {
        let inv = 1.0 / ((1.0 - self.val) * (1.0 + self.val)).sqrt();
        self.chain_univariate(self.val.asin(), inv, self.val * inv * inv * inv)
    }

    /// Inverse cosine $\arccos(x)$.
    #[inline]
    #[must_use]
    pub fn acos(self) -> Self {
        let inv = 1.0 / ((1.0 - self.val) * (1.0 + self.val)).sqrt();
        self.chain_univariate(self.val.acos(), -inv, -self.val * inv * inv * inv)
    }

    /// Inverse tangent $\arctan(x)$.
    #[inline]
    #[must_use]
    pub fn atan(self) -> Self {
        let inv = 1.0 / (1.0 + self.val * self.val);
        self.chain_univariate(self.val.atan(), inv, -2.0 * self.val * inv * inv)
    }

    /// Overflow-safe softplus $\ln(1 + e^x)$.
    #[inline]
    #[must_use]
    pub fn softplus(self) -> Self {
        let p = so_special::expit(self.val);
        let q = so_special::expit(-self.val);
        self.chain_univariate(so_special::softplus(self.val), p, p * q)
    }

    /// Logistic sigmoid $\operatorname{expit}(x)$ with cancellation-free first and second derivatives.
    #[inline]
    #[must_use]
    pub fn expit(self) -> Self {
        let p = so_special::expit(self.val);
        let q = so_special::expit(-self.val);
        let pq = p * q;
        self.chain_univariate(p, pq, pq * (q - p))
    }

    /// Log-odds $\operatorname{logit}(p) = \ln\bigl(\frac{p}{1 - p}\bigr)$.
    #[inline]
    #[must_use]
    pub fn logit(self) -> Self {
        let inv = 1.0 / (self.val * (1.0 - self.val));
        self.chain_univariate(
            so_special::logit(self.val),
            inv,
            (2.0 * self.val - 1.0) * inv * inv,
        )
    }

    /// Log-gamma $\ln \Gamma(x)$ with exact derivatives $\psi(x)$ and $\psi_1(x)$.
    #[inline]
    #[must_use]
    pub fn lgamma(self) -> Self {
        self.chain_univariate(
            so_special::lgamma(self.val),
            so_special::digamma(self.val),
            so_special::trigamma(self.val),
        )
    }

    /// Digamma $\psi(x)$ with exact derivatives $\psi_1(x)$ and $\psi_2(x)$.
    #[inline]
    #[must_use]
    pub fn digamma(self) -> Self {
        self.chain_univariate(
            so_special::digamma(self.val),
            so_special::trigamma(self.val),
            so_special::polygamma(2, self.val),
        )
    }

    /// Error function $\operatorname{erf}(x)$.
    #[inline]
    #[must_use]
    pub fn erf(self) -> Self {
        let d1 = FRAC_2_SQRT_PI * (-self.val * self.val).exp();
        self.chain_univariate(so_special::erf(self.val), d1, -2.0 * self.val * d1)
    }

    /// Complementary error function $\operatorname{erfc}(x)$.
    #[inline]
    #[must_use]
    pub fn erfc(self) -> Self {
        let d1 = -FRAC_2_SQRT_PI * (-self.val * self.val).exp();
        self.chain_univariate(so_special::erfc(self.val), d1, -2.0 * self.val * d1)
    }

    /// Standard normal CDF $\Phi(x)$.
    #[inline]
    #[must_use]
    pub fn norm_cdf(self) -> Self {
        let pdf = INV_SQRT_2PI * (-0.5 * self.val * self.val).exp();
        self.chain_univariate(so_special::norm_cdf(self.val), pdf, -self.val * pdf)
    }

    /// Log standard normal CDF $\ln \Phi(x)$ with tail-stable first and second derivatives.
    #[inline]
    #[must_use]
    pub fn log_ndtr(self) -> Self {
        self.chain_univariate(
            so_special::log_ndtr(self.val),
            log_ndtr_deriv(self.val),
            log_ndtr_deriv2(self.val),
        )
    }

    /// Inverse Mills ratio $r(x) = \phi(x) / \Phi(x)$ in hyper-dual arithmetic for
    /// exact third-order reverse differentiation of $\ln \Phi(x)$.
    #[inline]
    #[must_use]
    pub fn log_ndtr_deriv_val(self) -> Self {
        self.chain_univariate(
            log_ndtr_deriv(self.val),
            log_ndtr_deriv2(self.val),
            log_ndtr_deriv3(self.val),
        )
    }

    /// Log standard normal survival function $\ln \bar{\Phi}(x) = \ln \Phi(-x)$.
    #[inline]
    #[must_use]
    pub fn log_norm_sf(self) -> Self {
        self.chain_univariate(
            so_special::log_norm_sf(self.val),
            -log_ndtr_deriv(-self.val),
            log_ndtr_deriv2(-self.val),
        )
    }

    /// Derivative of $\ln \bar{\Phi}(x) = -r(-x)$ in hyper-dual arithmetic for
    /// exact third-order reverse differentiation of $\ln \bar{\Phi}(x)$.
    #[inline]
    #[must_use]
    pub fn log_norm_sf_deriv_val(self) -> Self {
        self.chain_univariate(
            -log_ndtr_deriv(-self.val),
            log_ndtr_deriv2(-self.val),
            -log_ndtr_deriv3(-self.val),
        )
    }
}

impl From<f64> for HyperDual {
    #[inline]
    fn from(val: f64) -> Self {
        Self::constant(val)
    }
}

impl Neg for HyperDual {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.val, -self.d1, -self.d2, -self.d12)
    }
}

impl Add for HyperDual {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(
            self.val + rhs.val,
            self.d1 + rhs.d1,
            self.d2 + rhs.d2,
            self.d12 + rhs.d12,
        )
    }
}

impl Add<f64> for HyperDual {
    type Output = Self;

    #[inline]
    fn add(self, rhs: f64) -> Self {
        Self::new(self.val + rhs, self.d1, self.d2, self.d12)
    }
}

impl Add<HyperDual> for f64 {
    type Output = HyperDual;

    #[inline]
    fn add(self, rhs: HyperDual) -> HyperDual {
        HyperDual::new(self + rhs.val, rhs.d1, rhs.d2, rhs.d12)
    }
}

impl AddAssign for HyperDual {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.val += rhs.val;
        self.d1 += rhs.d1;
        self.d2 += rhs.d2;
        self.d12 += rhs.d12;
    }
}

impl AddAssign<f64> for HyperDual {
    #[inline]
    fn add_assign(&mut self, rhs: f64) {
        self.val += rhs;
    }
}

impl Sub for HyperDual {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(
            self.val - rhs.val,
            self.d1 - rhs.d1,
            self.d2 - rhs.d2,
            self.d12 - rhs.d12,
        )
    }
}

impl Sub<f64> for HyperDual {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: f64) -> Self {
        Self::new(self.val - rhs, self.d1, self.d2, self.d12)
    }
}

impl Sub<HyperDual> for f64 {
    type Output = HyperDual;

    #[inline]
    fn sub(self, rhs: HyperDual) -> HyperDual {
        HyperDual::new(self - rhs.val, -rhs.d1, -rhs.d2, -rhs.d12)
    }
}

impl SubAssign for HyperDual {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.val -= rhs.val;
        self.d1 -= rhs.d1;
        self.d2 -= rhs.d2;
        self.d12 -= rhs.d12;
    }
}

impl SubAssign<f64> for HyperDual {
    #[inline]
    fn sub_assign(&mut self, rhs: f64) {
        self.val -= rhs;
    }
}

impl Mul for HyperDual {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.val * rhs.val,
            self.d1 * rhs.val + self.val * rhs.d1,
            self.d2 * rhs.val + self.val * rhs.d2,
            self.d12 * rhs.val + self.d1 * rhs.d2 + self.d2 * rhs.d1 + self.val * rhs.d12,
        )
    }
}

impl Mul<f64> for HyperDual {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.val * rhs, self.d1 * rhs, self.d2 * rhs, self.d12 * rhs)
    }
}

impl Mul<HyperDual> for f64 {
    type Output = HyperDual;

    #[inline]
    fn mul(self, rhs: HyperDual) -> HyperDual {
        HyperDual::new(self * rhs.val, self * rhs.d1, self * rhs.d2, self * rhs.d12)
    }
}

impl MulAssign for HyperDual {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        let val = self.val * rhs.val;
        let d1 = self.d1 * rhs.val + self.val * rhs.d1;
        let d2 = self.d2 * rhs.val + self.val * rhs.d2;
        let d12 = self.d12 * rhs.val + self.d1 * rhs.d2 + self.d2 * rhs.d1 + self.val * rhs.d12;
        self.val = val;
        self.d1 = d1;
        self.d2 = d2;
        self.d12 = d12;
    }
}

impl MulAssign<f64> for HyperDual {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.val *= rhs;
        self.d1 *= rhs;
        self.d2 *= rhs;
        self.d12 *= rhs;
    }
}

impl Div for HyperDual {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q0 = self.val / rhs.val;
        let q1 = (self.d1 - q0 * rhs.d1) / rhs.val;
        let q2 = (self.d2 - q0 * rhs.d2) / rhs.val;
        let q12 = (self.d12 - q1 * rhs.d2 - q2 * rhs.d1 - q0 * rhs.d12) / rhs.val;
        Self::new(q0, q1, q2, q12)
    }
}

impl Div<f64> for HyperDual {
    type Output = Self;

    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self::new(self.val / rhs, self.d1 / rhs, self.d2 / rhs, self.d12 / rhs)
    }
}

impl Div<HyperDual> for f64 {
    type Output = HyperDual;

    #[inline]
    fn div(self, rhs: HyperDual) -> HyperDual {
        HyperDual::constant(self) / rhs
    }
}

impl DivAssign for HyperDual {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        let q0 = self.val / rhs.val;
        let q1 = (self.d1 - q0 * rhs.d1) / rhs.val;
        let q2 = (self.d2 - q0 * rhs.d2) / rhs.val;
        let q12 = (self.d12 - q1 * rhs.d2 - q2 * rhs.d1 - q0 * rhs.d12) / rhs.val;
        self.val = q0;
        self.d1 = q1;
        self.d2 = q2;
        self.d12 = q12;
    }
}

impl DivAssign<f64> for HyperDual {
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        self.val /= rhs;
        self.d1 /= rhs;
        self.d2 /= rhs;
        self.d12 /= rhs;
    }
}

impl Sum for HyperDual {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::constant(0.0), Add::add)
    }
}

impl<'a> Sum<&'a Self> for HyperDual {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().fold(Self::constant(0.0), Add::add)
    }
}

impl Product for HyperDual {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::constant(1.0), Mul::mul)
    }
}

impl<'a> Product<&'a Self> for HyperDual {
    fn product<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().fold(Self::constant(1.0), Mul::mul)
    }
}

/// Evaluate value and exact forward-mode gradient $\bigl(f(x), \nabla f(x)\bigr)$
/// in $O(p)$ forward passes over `x`.
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if `x` contains any non-finite element, or
/// [`SoError::NumericalInstability`] if `f` evaluates to a non-finite value or derivative.
pub fn forward_grad<F>(f: F, x: &[f64]) -> SoResult<(f64, Vec<f64>)>
where
    F: Fn(&[Dual]) -> Dual,
{
    validate_finite_slice("x", x)?;
    let n = x.len();
    if n == 0 {
        let y = f(&[]);
        if !y.val.is_finite() {
            return Err(SoError::NumericalInstability(
                "forward_grad produced non-finite value".to_owned(),
            ));
        }
        return Ok((y.val, Vec::new()));
    }

    let mut buf: Vec<Dual> = x.iter().map(|&v| Dual::constant(v)).collect();
    let mut grad = vec![0.0_f64; n];
    let mut val = 0.0_f64;

    for (i, slot) in grad.iter_mut().enumerate() {
        buf[i].deriv = 1.0;
        let y = f(&buf);
        buf[i].deriv = 0.0;
        if !y.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "forward_grad produced non-finite output along coordinate {i}"
            )));
        }
        if i == 0 {
            val = y.val;
        }
        *slot = y.deriv;
    }

    Ok((val, grad))
}

/// Evaluate value, exact gradient, and exact symmetric Hessian
/// $\bigl(f(x), \nabla f(x), \nabla^2 f(x)\bigr)$ via [`HyperDual`] arithmetic
/// in $p(p + 1) / 2$ forward passes.
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if `x` contains any non-finite element, or
/// [`SoError::NumericalInstability`] if `f` produces any non-finite component.
pub fn forward_value_grad_hessian<F>(f: F, x: &[f64]) -> SoResult<(f64, Vec<f64>, Mat<f64>)>
where
    F: Fn(&[HyperDual]) -> HyperDual,
{
    validate_finite_slice("x", x)?;
    let n = x.len();
    if n == 0 {
        let y = f(&[]);
        if !y.val.is_finite() {
            return Err(SoError::NumericalInstability(
                "forward_value_grad_hessian produced non-finite value".to_owned(),
            ));
        }
        return Ok((y.val, Vec::new(), Mat::<f64>::zeros(0, 0)));
    }

    let mut buf: Vec<HyperDual> = x.iter().map(|&v| HyperDual::constant(v)).collect();
    let mut grad = vec![0.0_f64; n];
    let mut hess = Mat::<f64>::zeros(n, n);
    let mut val = 0.0_f64;

    for i in 0..n {
        buf[i].d1 = 1.0;
        buf[i].d2 = 1.0;
        let y = f(&buf);
        buf[i].d1 = 0.0;
        buf[i].d2 = 0.0;
        if !y.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "forward_hessian produced non-finite diagonal output at ({i}, {i})"
            )));
        }
        if i == 0 {
            val = y.val;
        }
        grad[i] = y.d1;
        hess[(i, i)] = y.d12;

        for j in (i + 1)..n {
            buf[i].d1 = 1.0;
            buf[j].d2 = 1.0;
            let y = f(&buf);
            buf[i].d1 = 0.0;
            buf[j].d2 = 0.0;
            if !y.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "forward_hessian produced non-finite off-diagonal output at ({i}, {j})"
                )));
            }
            hess[(i, j)] = y.d12;
            hess[(j, i)] = y.d12;
        }
    }

    Ok((val, grad, hess))
}

/// Evaluate the exact symmetric $p \times p$ Hessian matrix $\nabla^2 f(x)$ via
/// [`HyperDual`] arithmetic in $p(p + 1) / 2$ forward passes.
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if `x` contains any non-finite element, or
/// [`SoError::NumericalInstability`] if `f` produces any non-finite component.
pub fn forward_hessian<F>(f: F, x: &[f64]) -> SoResult<Mat<f64>>
where
    F: Fn(&[HyperDual]) -> HyperDual,
{
    let (_, _, hess) = forward_value_grad_hessian(f, x)?;
    Ok(hess)
}
