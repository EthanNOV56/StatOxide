//! Error functions, scaled complementary error function, tail-accurate Normal CDF/SF/PPF,
//! inverse error functions, and Owen's $T$ function.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, LN_2, PI, SQRT_2};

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

/// Half-width of the central `norm_ppf` rational approximation (`|p - 0.5| <= 0.425`,
/// covering 85% of uniform $(0, 1)$ probabilities).
const NORM_PPF_CENTRAL_HALF: f64 = 0.425;

// 3-regime 60-digit Remez minimax rational coefficients for `norm_ppf`:
//
// 1. Central (`|q| <= 0.425`, `q = p - 0.5`, `r = (0.425 - |q|)(0.425 + |q|)`):
//    `Phi^{-1}(p) = 2*q + (q * P_c(r) / Q_c(r) + q_err * dz_dq(r))`
//    where `q_err = p - (q + 0.5)` recovers low mantissa bits lost when `p < 0.25`.
//    Max relative approximation error: 6.58e-18 (< 0.03 ULP); `Q_c(r) >= 1e-3` on all `p in [0, 1]`.
const NORM_PPF_C_NUM: [f64; 9] = [
    1.3871328727963668,
    52.318333321852386,
    715.151566160581,
    4162.539369592474,
    7904.963260518076,
    -11281.595501932816,
    -45353.54225981616,
    -26645.922838982824,
    -576.9074865816567,
];
const NORM_PPF_C_DEN: [f64; 8] = [
    1.0,
    45.05519264421618,
    792.3280576561771,
    6897.03427978939,
    31153.209521321434,
    70026.7567141345,
    68179.63259748377,
    20053.915074153538,
];
// Quadratic approximation to `d(Phi^{-1})/dp` in `r` on `p in [0.075, 0.25]` for the
// sub-ULP `q_err` compensation term (zero identically for `p >= 0.25`).
const NORM_PPF_DZ_DQ: [f64; 3] = [6.84694, -57.255261, 226.834466];

// 2. Intermediate tail (`s = sqrt(-2 * ln(tail)) in [2.25, 8.0]`, `t = s - 2.25`):
//    `|Phi^{-1}(p)| = s - P_1(t) / Q_1(t)`. Max relative error: 3.99e-18 (< 0.02 ULP).
const NORM_PPF_T1_NUM: [f64; 9] = [
    0.8419592959009244,
    1.0092267976935554,
    0.46679165253314325,
    0.10656397602794837,
    0.012639138804844853,
    0.0007156184046457528,
    1.429810049706741e-5,
    2.0881559855378448e-8,
    -7.72232955605243e-11,
];
const NORM_PPF_T1_DEN: [f64; 8] = [
    1.0,
    1.4470595311970837,
    0.8398659404768829,
    0.2519781709513489,
    0.04189051913113098,
    0.003791052258848363,
    0.00016467572462517308,
    2.4083217371733214e-6,
];

// 3. Extreme tail (`s = sqrt(-2 * ln(tail)) in [8.0, 38.7]`, `t = s - 8.0`, down to 5e-324):
//    `|Phi^{-1}(p)| = s - P_2(t) / Q_2(t)`. Max relative error: 7.87e-18 (< 0.04 ULP).
const NORM_PPF_T2_NUM: [f64; 8] = [
    0.37980017474477473,
    0.11745845882876507,
    0.013257083111013803,
    0.0006762789594293449,
    1.5732118185649284e-5,
    1.4858966709610202e-7,
    4.072226118935701e-10,
    4.582306760589383e-14,
];
const NORM_PPF_T2_DEN: [f64; 8] = [
    1.0,
    0.39516062515539674,
    0.06041766112353512,
    0.004511102434382983,
    0.00017132508661965687,
    3.144697551337184e-6,
    2.3913977995381776e-8,
    5.092935990712017e-11,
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

/// Evaluates a degree-7 polynomial via Estrin's parallel binary tree (pure `*`/`+`, SIMD-friendly).
#[inline(always)]
fn eval_estrin_8(c: &[f64; 8], x: f64, x2: f64, x4: f64) -> f64 {
    let t0 = c[0] + c[1] * x;
    let t1 = c[2] + c[3] * x;
    let t2 = c[4] + c[5] * x;
    let t3 = c[6] + c[7] * x;
    (t0 + t1 * x2) + (t2 + t3 * x2) * x4
}

/// Evaluates a degree-8 polynomial via Estrin's parallel binary tree (pure `*`/`+`, SIMD-friendly).
#[inline(always)]
fn eval_estrin_9(c: &[f64; 9], x: f64, x2: f64, x4: f64) -> f64 {
    let t0 = c[0] + c[1] * x;
    let t1 = c[2] + c[3] * x;
    let t2 = c[4] + c[5] * x;
    let t3 = c[6] + c[7] * x;
    (t0 + t1 * x2) + ((t2 + t3 * x2) + c[8] * x4) * x4
}

/// Evaluates a degree-7 polynomial via 2-way even/odd Horner for low latency on larger arguments.
#[inline(always)]
fn eval_even_odd_8(c: &[f64; 8], x: f64, x2: f64) -> f64 {
    let even = ((c[6] * x2 + c[4]) * x2 + c[2]) * x2 + c[0];
    let odd = ((c[7] * x2 + c[5]) * x2 + c[3]) * x2 + c[1];
    even + x * odd
}

/// Evaluates a degree-8 polynomial via 2-way even/odd Horner for low latency on larger arguments.
#[inline(always)]
fn eval_even_odd_9(c: &[f64; 9], x: f64, x2: f64) -> f64 {
    let even = (((c[8] * x2 + c[6]) * x2 + c[4]) * x2 + c[2]) * x2 + c[0];
    let odd = ((c[7] * x2 + c[5]) * x2 + c[3]) * x2 + c[1];
    even + x * odd
}

/// Branchless central-region evaluation of $\Phi^{-1}(p)$ for $|p - 0.5| \le 0.425$.
#[inline(always)]
fn norm_ppf_central(p: f64, q: f64, aq: f64) -> f64 {
    let q_err = p - (q + 0.5);
    let r = (NORM_PPF_CENTRAL_HALF - aq) * (NORM_PPF_CENTRAL_HALF + aq);
    let r2 = r * r;
    let r4 = r2 * r2;
    let num = eval_estrin_9(&NORM_PPF_C_NUM, r, r2, r4);
    let den = eval_estrin_8(&NORM_PPF_C_DEN, r, r2, r4);
    let dz_dq = NORM_PPF_DZ_DQ[0] + NORM_PPF_DZ_DQ[1] * r + NORM_PPF_DZ_DQ[2] * r2;
    2.0 * q + (q * (num / den) + q_err * dz_dq)
}

/// Boundary and out-of-domain values for `norm_ppf` (`p <= 0`, `p >= 1`, or `NaN`).
#[cold]
fn norm_ppf_special(p: f64) -> f64 {
    if p == 0.0 {
        f64::NEG_INFINITY
    } else if p == 1.0 {
        f64::INFINITY
    } else {
        f64::NAN
    }
}

/// Tail and special-value evaluation of $\Phi^{-1}(p)$ for $|p - 0.5| > 0.425$ or `NaN`.
#[inline]
fn norm_ppf_tail_or_special(p: f64) -> f64 {
    if p > 0.0 && p < 1.0 {
        let is_lower = p < 0.5;
        let tail = if is_lower { p } else { 1.0 - p };
        let s = (-2.0 * tail.ln()).sqrt();
        let val = if s <= 8.0 {
            let t = s - 2.25;
            let t2 = t * t;
            s - eval_even_odd_9(&NORM_PPF_T1_NUM, t, t2) / eval_even_odd_8(&NORM_PPF_T1_DEN, t, t2)
        } else {
            let t = s - 8.0;
            let t2 = t * t;
            s - eval_even_odd_8(&NORM_PPF_T2_NUM, t, t2) / eval_even_odd_8(&NORM_PPF_T2_DEN, t, t2)
        };
        if is_lower { -val } else { val }
    } else {
        norm_ppf_special(p)
    }
}

/// Computes the standard normal inverse CDF (quantile function) $\Phi^{-1}(p)$
/// via a 3-regime full-precision Remez minimax rational approximation accurate to
/// $\le 1\text{--}2\text{ ULP}$ across $(0, 1)$, including subnormal lower tails
/// down to $5 \times 10^{-324}$ and upper tails up to $1 - 2^{-53}$.
#[inline]
#[must_use]
pub fn norm_ppf(p: f64) -> f64 {
    let q = p - 0.5;
    let aq = q.abs();
    if aq <= NORM_PPF_CENTRAL_HALF {
        norm_ppf_central(p, q, aq)
    } else {
        norm_ppf_tail_or_special(p)
    }
}

/// Computes the standard normal inverse CDF (quantile function) $\Phi^{-1}(p)$
/// element-wise across `input`, writing bit-for-bit identical results to [`norm_ppf`]
/// into `out`.
///
/// Processes 64-element L1-resident blocks with a branchless SIMD-vectorizable central
/// fast path ($|p - 0.5| \le 0.425$, covering 85% of uniform $(0, 1)$ inputs) and sparse
/// bitmask fixups for tail and boundary lanes. Processes `input.len().min(out.len())`
/// elements if slice lengths differ.
pub fn norm_ppf_slice(input: &[f64], out: &mut [f64]) {
    const BLOCK: usize = 64;
    let len = input.len().min(out.len());
    let (in_blocks, in_rem) = input[..len].as_chunks::<BLOCK>();
    let (out_blocks, out_rem) = out[..len].as_chunks_mut::<BLOCK>();

    for (in_blk, out_blk) in in_blocks.iter().zip(out_blocks.iter_mut()) {
        // Build 64-bit mask of central lanes in 8-wide independent groups (zero branches),
        // then invert once so tail, boundary, and NaN lanes have their bit set in `mask`.
        let mut central_mask: u64 = 0;
        for (chunk_idx, grp) in in_blk.as_chunks::<8>().0.iter().enumerate() {
            let c0 = u64::from((grp[0] - 0.5).abs() <= NORM_PPF_CENTRAL_HALF);
            let c1 = u64::from((grp[1] - 0.5).abs() <= NORM_PPF_CENTRAL_HALF);
            let c2 = u64::from((grp[2] - 0.5).abs() <= NORM_PPF_CENTRAL_HALF);
            let c3 = u64::from((grp[3] - 0.5).abs() <= NORM_PPF_CENTRAL_HALF);
            let c4 = u64::from((grp[4] - 0.5).abs() <= NORM_PPF_CENTRAL_HALF);
            let c5 = u64::from((grp[5] - 0.5).abs() <= NORM_PPF_CENTRAL_HALF);
            let c6 = u64::from((grp[6] - 0.5).abs() <= NORM_PPF_CENTRAL_HALF);
            let c7 = u64::from((grp[7] - 0.5).abs() <= NORM_PPF_CENTRAL_HALF);
            let byte = c0
                | (c1 << 1)
                | (c2 << 2)
                | (c3 << 3)
                | (c4 << 4)
                | (c5 << 5)
                | (c6 << 6)
                | (c7 << 7);
            central_mask |= byte << (chunk_idx * 8);
        }
        let mut mask = !central_mask;

        if mask == u64::MAX {
            // Pure tail/special block: skip central rational evaluation completely.
            for (dst, &p) in out_blk.iter_mut().zip(in_blk.iter()) {
                *dst = norm_ppf_tail_or_special(p);
            }
        } else {
            // Pure straight-line branchless central rational across all 64 lanes.
            for (dst, &p) in out_blk.iter_mut().zip(in_blk.iter()) {
                let q = p - 0.5;
                let aq = q.abs();
                *dst = norm_ppf_central(p, q, aq);
            }

            // Overwrite only sparse tail/special lanes via trailing-zero bit iteration.
            while mask != 0 {
                let idx = (mask.trailing_zeros() as usize) & (BLOCK - 1);
                mask &= mask - 1;
                out_blk[idx] = norm_ppf_tail_or_special(in_blk[idx]);
            }
        }
    }

    for (dst, &p) in out_rem.iter_mut().zip(in_rem.iter()) {
        *dst = norm_ppf(p);
    }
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

#[cfg(test)]
mod tests {
    use super::{norm_cdf, norm_ppf, norm_ppf_slice, norm_sf};

    fn assert_same_bits_or_nan(got: f64, expected: f64, ctx: &str) {
        if expected.is_nan() {
            assert!(got.is_nan(), "{ctx}: expected NaN, got {got}");
        } else {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "{ctx}: bitwise mismatch got={got:.17e} (0x{:016x}) vs expected={expected:.17e} (0x{:016x})",
                got.to_bits(),
                expected.to_bits()
            );
        }
    }

    #[test]
    fn norm_ppf_reference_accuracy_and_boundaries() {
        // Exact boundaries and invalid domain values
        assert_eq!(norm_ppf(0.0), f64::NEG_INFINITY);
        assert_eq!(norm_ppf(-0.0), f64::NEG_INFINITY);
        assert_eq!(norm_ppf(1.0), f64::INFINITY);
        assert_eq!(norm_ppf(0.5).to_bits(), 0.0_f64.to_bits());
        for &bad in &[
            -1e-300,
            -0.1,
            -1e100,
            1.0 + f64::EPSILON,
            1.1,
            1e100,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ] {
            assert!(
                norm_ppf(bad).is_nan(),
                "norm_ppf({bad}) must be NaN, got {}",
                norm_ppf(bad)
            );
        }

        // Certified 60-digit f64-rounded values spanning subnormals, deep tails, transitions, and center
        let cases: &[(f64, f64)] = &[
            (f64::from_bits(1), -38.467405617144344),
            (f64::MIN_POSITIVE, -37.5193793471445),
            (1e-300, -37.0470962993612),
            (1e-100, -21.273453560965326),
            (1e-20, -9.262340089798407),
            (1e-6, -4.753424308822899),
            (0.025, -1.9599639845400543),
            (0.075, -1.439531470938456),
            (0.25, -0.6744897501960817),
            (0.5, 0.0),
            (0.75, 0.6744897501960817),
            (0.925, 1.4395314709384561),
            (0.975, 1.9599639845400538),
            (1.0 - 1e-6, 4.753424308817087),
            (1.0 - 1e-15, 7.941444487415978),
            (1.0 - 0.5 * f64::EPSILON, 8.209536151601387),
        ];
        for &(p, expected) in cases {
            let got = norm_ppf(p);
            if expected == 0.0 {
                assert_eq!(got, 0.0);
            } else {
                let ulp = got.to_bits().abs_diff(expected.to_bits());
                assert!(
                    ulp <= 2,
                    "norm_ppf({p:e}): got={got:.17e}, expected={expected:.17e}, ulp={ulp} > 2"
                );
            }
        }

        // Exact antisymmetry on [0.5, 0.75] where 1.0 - p is Sterbenz-exact, plus roundtrips
        for &p in &[0.5 + 1e-6, 0.5625, 0.625, 0.6875, 0.75] {
            let hi = norm_ppf(p);
            let lo = norm_ppf(1.0 - p);
            assert_eq!(lo.to_bits(), (-hi).to_bits(), "antisymmetry at p={p}");
            let cdf_err = (norm_cdf(lo) - (1.0 - p)).abs();
            assert!(cdf_err <= 2e-15, "cdf roundtrip err={cdf_err:e} at p={p}");
            let sf_err = (norm_sf(hi) - (1.0 - p)).abs();
            assert!(sf_err <= 2e-15, "sf roundtrip err={sf_err:e} at p={p}");
        }
    }

    #[test]
    fn norm_ppf_slice_matches_scalar_bit_for_bit_across_all_regimes() {
        let special_values: [f64; 31] = [
            f64::NAN,
            f64::NEG_INFINITY,
            f64::INFINITY,
            -1e100,
            -0.5,
            -0.0,
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1e-300,
            1e-100,
            1e-20,
            (-32.0_f64).exp(),
            1e-6,
            0.01,
            0.07499999999999998,
            0.075,
            0.07500000000000001,
            0.125,
            0.25,
            0.5 - 0.5 * f64::EPSILON,
            0.5,
            0.5 + f64::EPSILON,
            0.75,
            0.925,
            0.9250000000000002,
            0.99,
            1.0 - 1e-6,
            1.0 - 1e-16,
            1.0 - 0.5 * f64::EPSILON,
            1.0,
        ];

        // 1. Pure central 64-element block (mask == 0)
        let pure_central: Vec<f64> = (0..128)
            .map(|i| 0.075 + 0.85 * ((i as f64) / 127.0))
            .collect();
        let mut out_central = vec![f64::NAN; pure_central.len()];
        norm_ppf_slice(&pure_central, &mut out_central);
        for (i, (&p, &got)) in pure_central.iter().zip(out_central.iter()).enumerate() {
            assert_same_bits_or_nan(got, norm_ppf(p), &format!("pure_central[{i}] p={p:e}"));
        }

        // 2. Pure tail/special 64-element block (mask == u64::MAX)
        let pure_tail: Vec<f64> = (0..128)
            .map(|i| match i % 6 {
                0 => 1e-300,
                1 => 1e-6,
                2 => 1.0 - 1e-15,
                3 => 0.0,
                4 => 1.0,
                _ => f64::NAN,
            })
            .collect();
        let mut out_tail = vec![0.0; pure_tail.len()];
        norm_ppf_slice(&pure_tail, &mut out_tail);
        for (i, (&p, &got)) in pure_tail.iter().zip(out_tail.iter()).enumerate() {
            assert_same_bits_or_nan(got, norm_ppf(p), &format!("pure_tail[{i}] p={p:e}"));
        }

        // 3. Single tail/special lane at every bit position 0..64 inside a central block
        for bit in 0..64 {
            let mut block = [0.5_f64; 64];
            for (j, slot) in block.iter_mut().enumerate() {
                *slot = 0.1 + 0.8 * ((j as f64) / 63.0);
            }
            block[bit] = special_values[bit % special_values.len()];
            let mut out = [0.0_f64; 64];
            norm_ppf_slice(&block, &mut out);
            for (j, (&p, &got)) in block.iter().zip(out.iter()).enumerate() {
                assert_same_bits_or_nan(
                    got,
                    norm_ppf(p),
                    &format!("single_bit={bit} lane={j} p={p:e}"),
                );
            }
        }

        // 4. Mixed lengths including empty, sub-block, exact multiples, and remainders
        for &n in &[0usize, 1, 7, 63, 64, 65, 127, 128, 193, 515] {
            let input: Vec<f64> = (0..n)
                .map(|i| {
                    if i % 5 == 0 {
                        special_values[(i / 5) % special_values.len()]
                    } else if i % 11 == 0 {
                        1.5
                    } else {
                        0.001 + 0.998 * (((i * 37 + 13) % 997) as f64) / 997.0
                    }
                })
                .collect();
            let mut out = vec![-999.0; n];
            norm_ppf_slice(&input, &mut out);
            for (i, (&p, &got)) in input.iter().zip(out.iter()).enumerate() {
                assert_same_bits_or_nan(
                    got,
                    norm_ppf(p),
                    &format!("mixed len={n} idx={i} p={p:e}"),
                );
            }
        }

        // 5. Mismatched slice lengths process min(input.len(), out.len()) without panicking
        let short_in = [0.1, 0.5, 0.9];
        let mut long_out = [42.0_f64; 5];
        norm_ppf_slice(&short_in, &mut long_out);
        for (i, &p) in short_in.iter().enumerate() {
            assert_same_bits_or_nan(long_out[i], norm_ppf(p), "short_in");
        }
        assert_eq!(long_out[3], 42.0);
        assert_eq!(long_out[4], 42.0);

        let long_in = [0.1, 0.5, 0.9, 1e-100, 1.0];
        let mut short_out = [0.0_f64; 2];
        norm_ppf_slice(&long_in, &mut short_out);
        assert_same_bits_or_nan(short_out[0], norm_ppf(long_in[0]), "short_out[0]");
        assert_same_bits_or_nan(short_out[1], norm_ppf(long_in[1]), "short_out[1]");
    }
}
