//! Error functions, scaled complementary error function, tail-accurate Normal CDF/SF/PPF,
//! inverse error functions, and Owen's $T$ function.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, LN_2, PI, SQRT_2};

use crate::numerics::horner;

/// Exact $1 / \sqrt{\pi}$.
const FRAC_1_SQRT_PI: f64 = 0.5 * FRAC_2_SQRT_PI;

/// Exact $1 / \sqrt{2\pi}$.
const INV_SQRT_2PI: f64 = 0.3989422804014327;

/// Exact $\sqrt{\pi} / 2$.
const SQRT_PI_OVER_2: f64 = 0.886226925452758;

/// Exact $\sqrt{2 / \pi}$.
const SQRT_2_OVER_PI: f64 = 0.7978845608028654;

/// Exact $2\pi$.
const TWO_PI: f64 = 2.0 * PI;

// Wichura (1988) AS 241 minimax rational coefficients for `norm_ppf`.
const AS241_A: [f64; 8] = [
    3.3871328727963665,
    133.14166789178438,
    1971.5909503065513,
    13731.69376550946,
    45921.95393154987,
    67265.7709270087,
    33430.57558358813,
    2509.0809287301227,
];
const AS241_B: [f64; 8] = [
    1.0,
    42.31333070160091,
    687.1870074920579,
    5394.196021424751,
    21213.794301586597,
    39307.89580009271,
    28729.085735721943,
    5226.495278852854,
];
const AS241_C: [f64; 8] = [
    1.4234371107496835,
    4.630337846156546,
    5.769497221460691,
    3.6478483247632045,
    1.2704582524523684,
    0.2417807251774506,
    0.022723844989269184,
    0.0007745450142783414,
];
const AS241_D: [f64; 8] = [
    1.0,
    2.053191626637759,
    1.6763848301838038,
    0.6897673349851,
    0.14810397642748008,
    0.015198666563616457,
    0.0005475938084995345,
    1.0507500716444169e-9,
];
const AS241_E: [f64; 8] = [
    6.657904643501103,
    5.463784911164114,
    1.7848265399172913,
    0.29656057182850487,
    0.026532189526576124,
    0.0012426609473880784,
    2.7115555687434876e-5,
    2.0103343992922881e-7,
];
const AS241_F: [f64; 8] = [
    1.0,
    0.599832206555888,
    0.1369298809227358,
    0.014875361290850615,
    0.0007868691311456133,
    1.8463183175100548e-5,
    1.421511758316446e-7,
    2.0442631033899397e-15,
];

/// Positive 32-point Gauss-Legendre `(node, weight)` pairs on $(0, 1)$ for Owen's $T$ function.
const GL32_POS: [(f64, f64); 16] = [
    (0.9972638618494816, 0.007018610009470096),
    (0.9856115115452684, 0.01627439473090567),
    (0.9647622555875064, 0.02539206530926206),
    (0.9349060759377397, 0.03427386291302143),
    (0.8963211557660521, 0.04283589802222668),
    (0.84936761373257, 0.050998059262376175),
    (0.7944837959679424, 0.058684093478535544),
    (0.7321821187402897, 0.06582222277636185),
    (0.6630442669302152, 0.0723457941088485),
    (0.5877157572407623, 0.07819389578707031),
    (0.5068999089322294, 0.08331192422694675),
    (0.42135127613063533, 0.08765209300440381),
    (0.33186860228212767, 0.09117387869576389),
    (0.23928736225213706, 0.09384439908080457),
    (0.1444719615827965, 0.09563872007927486),
    (0.04830766568773832, 0.0965400885147278),
];

/// Computes the error function $\operatorname{erf}(x)$ via `libm::erf`.
#[inline]
#[must_use]
pub fn erf(x: f64) -> f64 {
    libm::erf(x)
}

/// Computes the complementary error function $\operatorname{erfc}(x) = 1 - \operatorname{erf}(x)$
/// via `libm::erfc`.
#[inline]
#[must_use]
pub fn erfc(x: f64) -> f64 {
    libm::erfc(x)
}

/// Computes the scaled complementary error function $\operatorname{erfcx}(x) = e^{x^2}\operatorname{erfc}(x)$.
///
/// Uses Laplace's continued fraction for $x \ge 5.0$, avoiding overflow of $e^{x^2}$
/// and subnormal underflow of $\operatorname{erfc}(x)$ across all large positive $x$.
#[must_use]
pub fn erfcx(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        if x < -26.7 {
            return f64::INFINITY;
        }
        return 2.0 * (x * x).exp() - erfcx(-x);
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x < 5.0 {
        return (x * x).exp() * libm::erfc(x);
    }
    if x > 1e8 {
        return FRAC_1_SQRT_PI / x;
    }

    // Laplace continued fraction:
    // erfcx(x) = (1 / (sqrt(pi) * x)) / (1 + (1/z) / (1 + (2/z) / (1 + ...))), z = 2 x^2
    const TINY: f64 = 1e-300;
    let inv_z = 0.5 / (x * x);
    let mut f = 1.0;
    let mut c = 1.0;
    let mut d = 0.0;
    for k in 1..200u32 {
        let a = f64::from(k) * inv_z;
        d = 1.0 + a * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + a / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() <= f64::EPSILON {
            break;
        }
    }
    FRAC_1_SQRT_PI / (x * f)
}

/// Computes the standard normal probability density function
/// $\phi(x) = \frac{1}{\sqrt{2\pi}} e^{-x^2 / 2}$.
///
/// Uses a 26-bit significand split $x = x_0 + x_1$ (so $x_0^2$ is exact in IEEE-754 binary64)
/// and half-exponent staging to maintain $\le 2\text{ ULP}$ accuracy across the full normal
/// and subnormal tail range $|x| < 38.6$.
#[inline]
#[must_use]
pub fn norm_pdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax >= 38.6 {
        return 0.0;
    }
    let x0 = f64::from_bits(ax.to_bits() & !0x07ff_ffff);
    let x1 = ax - x0;
    let h = (-0.25 * x0 * x0).exp();
    ((INV_SQRT_2PI * (-0.5 * (ax + x0) * x1).exp()) * h) * h
}

/// Computes the standard normal cumulative distribution function $\Phi(x)$.
#[inline]
#[must_use]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * FRAC_1_SQRT_2)
}

/// Computes the standard normal survival function $\bar{\Phi}(x) = 1 - \Phi(x)$
/// directly without cancellation in the right tail.
#[inline]
#[must_use]
pub fn norm_sf(x: f64) -> f64 {
    0.5 * libm::erfc(x * FRAC_1_SQRT_2)
}

/// Computes the natural logarithm of the standard normal CDF $\ln \Phi(x)$.
///
/// Accurate across extreme left tails (e.g., $x = -10^6$) via `erfcx` and across
/// positive $x$ via `ln_1p(-norm_sf(x))`.
#[must_use]
pub fn log_ndtr(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if x > 0.0 {
        (-norm_sf(x)).ln_1p()
    } else if x >= -6.0 {
        norm_cdf(x).ln()
    } else {
        let z = -x * FRAC_1_SQRT_2;
        -0.5 * x * x + (0.5 * erfcx(z)).ln()
    }
}

/// Computes the natural logarithm of the standard normal survival function
/// $\ln(1 - \Phi(x)) = \ln \Phi(-x)$.
#[inline]
#[must_use]
pub fn log_norm_sf(x: f64) -> f64 {
    log_ndtr(-x)
}

/// Wichura AS 241 raw rational approximation for $\Phi^{-1}(p)$, $p \in (0, 1)$.
fn norm_ppf_as241(p: f64) -> f64 {
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return q * horner(&AS241_A, r) / horner(&AS241_B, r);
    }
    let tail = if q < 0.0 { p } else { 1.0 - p };
    let r = (-tail.ln()).sqrt();
    let val = if r <= 5.0 {
        let t = r - 1.6;
        horner(&AS241_C, t) / horner(&AS241_D, t)
    } else {
        let t = r - 5.0;
        horner(&AS241_E, t) / horner(&AS241_F, t)
    };
    if q < 0.0 { -val } else { val }
}

/// Computes the standard normal inverse CDF (quantile function) $\Phi^{-1}(p)$
/// via Wichura AS 241 followed by one Halley polish step to full 53-bit precision.
#[must_use]
pub fn norm_ppf(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p == 0.5 {
        return 0.0;
    }

    let mut x = norm_ppf_as241(p);
    let pdf = (-0.5 * x * x).exp() * INV_SQRT_2PI;
    if pdf > 0.0 {
        let err = if p <= 0.5 {
            norm_cdf(x) - p
        } else {
            (1.0 - p) - norm_sf(x)
        };
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    x
}

/// Computes the standard normal inverse survival function $\bar{\Phi}^{-1}(q) = -\Phi^{-1}(q)$
/// without precision loss for tiny upper-tail probabilities $q$.
#[inline]
#[must_use]
pub fn norm_isf(q: f64) -> f64 {
    -norm_ppf(q)
}

/// Computes the inverse of [`log_ndtr`]: finds $x \in \mathbb{R}$ such that
/// $\ln \Phi(x) = y$ for $y \in (-\infty, 0]$ without underflow or cancellation
/// across extreme left ($y \ll -30$) and right ($y \to 0^-$) tails.
#[must_use]
pub fn ndtri_exp(y: f64) -> f64 {
    if y.is_nan() || y > 0.0 {
        return f64::NAN;
    }
    if y == 0.0 {
        return f64::INFINITY;
    }
    if y == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if y == -LN_2 {
        return 0.0;
    }
    if y > -LN_2 {
        // y in (-ln 2, 0): p = exp(y) > 0.5, q = 1 - p = -expm1(y) in (0, 0.5).
        return norm_isf(-y.exp_m1());
    }

    let mut x = if y >= -30.0 {
        norm_ppf(y.exp())
    } else {
        if -y > 1e30 {
            return -(-y).sqrt() * SQRT_2;
        }
        let l = -2.0 * y - TWO_PI.ln();
        -(l - l.ln()).sqrt()
    };

    // Cubic Halley refinement on g(x) = log_ndtr(x) - y = 0:
    // g'(x) = sqrt(2 / pi) / erfcx(-x / sqrt(2)), g''(x) / g'(x) = -x - g'(x).
    for _ in 0..8 {
        let g = log_ndtr(x) - y;
        let ex = erfcx(-x * FRAC_1_SQRT_2);
        if !(ex > 0.0 && ex.is_finite()) {
            break;
        }
        let gp = SQRT_2_OVER_PI / ex;
        let u = g / gp;
        let denom = 1.0 - 0.5 * u * (x + gp);
        let dx = if denom.abs() > 0.1 { u / denom } else { u };
        x -= dx;
        if dx.abs() <= f64::EPSILON * x.abs().max(1.0) {
            break;
        }
    }
    x
}

/// Computes the inverse complementary error function $\operatorname{erfc}^{-1}(y)$
/// for $y \in [0, 2]$.
#[must_use]
pub fn erfcinv(y: f64) -> f64 {
    if y.is_nan() || !(0.0..=2.0).contains(&y) {
        return f64::NAN;
    }
    if y == 0.0 {
        return f64::INFINITY;
    }
    if y == 2.0 {
        return f64::NEG_INFINITY;
    }
    if y == 1.0 {
        return 0.0;
    }
    if y > 1.0 {
        return -erfcinv(2.0 - y);
    }

    let mut x = -FRAC_1_SQRT_2 * norm_ppf(0.5 * y);
    let deriv = -FRAC_2_SQRT_PI * (-x * x).exp();
    if deriv < 0.0 {
        let u = (libm::erfc(x) - y) / deriv;
        x -= u / (1.0 + x * u);
    }
    x
}

/// Computes the inverse error function $\operatorname{erf}^{-1}(y)$ for $y \in [-1, 1]$.
#[must_use]
pub fn erfinv(y: f64) -> f64 {
    if y.is_nan() || !(-1.0..=1.0).contains(&y) {
        return f64::NAN;
    }
    if y == 0.0 {
        return 0.0;
    }
    if y == 1.0 {
        return f64::INFINITY;
    }
    if y == -1.0 {
        return f64::NEG_INFINITY;
    }

    let ay = y.abs();
    if ay < 1e-4 {
        // Taylor expansion avoids cancellation in (1 - |y|) near zero.
        let s = SQRT_PI_OVER_2 * ay;
        let s2 = s * s;
        let val = s * (1.0 + s2 * (1.0 / 3.0 + s2 * (7.0 / 30.0 + s2 * (127.0 / 630.0))));
        return val.copysign(y);
    }

    let mut x = if ay <= 0.75 {
        FRAC_1_SQRT_2 * norm_ppf(0.5 * (1.0 + ay))
    } else {
        erfcinv(1.0 - ay)
    };
    let deriv = FRAC_2_SQRT_PI * (-x * x).exp();
    if deriv > 0.0 {
        let u = (libm::erf(x) - ay) / deriv;
        x -= u / (1.0 + x * u);
    }
    x.copysign(y)
}

/// Evaluates Owen's $T(h, a)$ for $h \ge 0$ and $0 < a \le 1$ via 32-point Gauss-Legendre
/// quadrature over $[0, \min(a, 9.5 / h)]$.
fn owens_t_unit(h: f64, a: f64) -> f64 {
    let h2 = 0.5 * h * h;
    if h2 > 745.0 {
        return 0.0;
    }
    let upper = if h > 0.0 { a.min(9.5 / h) } else { a };
    let mid = 0.5 * upper;
    let mut sum = 0.0;
    for &(node, weight) in &GL32_POS {
        let t1 = mid * (1.0 - node);
        let t2 = mid * (1.0 + node);
        let f1 = (-h2 * t1 * t1).exp() / (1.0 + t1 * t1);
        let f2 = (-h2 * t2 * t2).exp() / (1.0 + t2 * t2);
        sum += weight * (f1 + f2);
    }
    ((-h2).exp() / TWO_PI) * mid * sum
}

/// Computes Owen's $T$ function
/// $T(h, a) = \frac{1}{2\pi} \int_0^a \frac{\exp(-\frac{1}{2} h^2 (1 + t^2))}{1 + t^2}\,dt$.
///
/// Uses exact parity symmetries, exact $|a| > 1$ reduction onto $[0, 1/|a|]$ without
/// cancellation in large-$h$ tails, and 32-point Gauss-Legendre quadrature on $[0, 1]$.
#[must_use]
pub fn owens_t(h: f64, a: f64) -> f64 {
    if h.is_nan() || a.is_nan() {
        return f64::NAN;
    }
    if a == 0.0 {
        return 0.0;
    }
    let ah = h.abs();
    let aa = a.abs();
    let sign = if a < 0.0 { -1.0 } else { 1.0 };

    if ah == 0.0 {
        return sign * aa.atan() / TWO_PI;
    }
    if ah.is_infinite() {
        return 0.0;
    }
    if aa.is_infinite() {
        return sign * 0.5 * norm_sf(ah);
    }
    if aa == 1.0 {
        let sf = norm_sf(ah);
        return sign * 0.5 * sf * (1.0 - sf);
    }

    let val = if aa < 1.0 {
        owens_t_unit(ah, aa)
    } else {
        // Cancellation-free reduction for a > 1:
        // T(h, a) = 0.5 * (sf(h) + sf(a*h)) - sf(h)*sf(a*h) - T(a*h, 1/a)
        let s1 = norm_sf(ah);
        let s2 = norm_sf(aa * ah);
        let reduced = owens_t_unit(aa * ah, 1.0 / aa);
        (0.5 * (s1 + s2) - s1 * s2 - reduced).max(0.0)
    };

    sign * val
}
