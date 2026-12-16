//! Regularized Incomplete Beta function $I_x(a, b)$, its complement, and inverse.
//!
//! Eliminates catastrophic cancellation in large-$(a, b)$ prefactors via Stirling
//! residuals, evaluates via modified Lentz continued fractions using the symmetry
//! boundary $x_t = (a + 1)/(a + b + 2)$, and inverts via AS 109 initialization +
//! safeguarded bracketed Halley-Newton refinement.

use std::f64::consts::{EULER_GAMMA, FRAC_1_SQRT_2, LN_2, PI};

use crate::erf::erfcx;
use crate::gamma::{digamma, lbeta, lgamma, ln1p_minus_x, polygamma, stirling_delta, trigamma};
use crate::numerics::log1mexp;

/// Exact $2\pi$.
const TWO_PI: f64 = 2.0 * PI;

/// Exact $\frac{1}{\sqrt{2\pi}}$.
const INV_SQRT_TWO_PI: f64 = 0.398_942_280_401_432_7;

/// Kahan 2-FMA 106-bit evaluation of $b x - a y$, avoiding cancellation when $x \approx a / (a + b)$.
#[inline]
fn exact_bx_minus_ay(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let ay = a * y;
    let ay_err = a.mul_add(y, -ay);
    b.mul_add(x, -ay) - ay_err
}

/// Overflow-safe Stirling residual $\Delta(a + b)$ for $0 < \text{small} \le \text{big}$.
#[inline]
fn stirling_delta_sum(small: f64, big: f64) -> f64 {
    let ab = small + big;
    if ab.is_finite() {
        stirling_delta(ab)
    } else {
        let rab = small / big;
        (1.0 / (12.0 * big)) / (1.0 + rab)
    }
}

/// Computes $\ln\bigl(\frac{x^a y^b}{B(a, b)}\bigr)$ where $y = 1 - x$, avoiding
/// catastrophic cancellation when both $a \ge 10$ and $b \ge 10$ and overflow when $a + b > \text{f64::MAX}$.
pub(crate) fn ln_beta_prefactor(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if a >= 10.0 && b >= 10.0 {
        let r = exact_bx_minus_ay(a, b, x, y);
        let u = r / a;
        let v = -r / b;
        if u > -0.9 && v > -0.9 {
            let (small, big) = if a <= b { (a, b) } else { (b, a) };
            let rab = small / big;
            let mu_sq = small / (1.0 + rab);
            return a * ln1p_minus_x(u) + b * ln1p_minus_x(v) + 0.5 * (mu_sq / TWO_PI).ln()
                - (stirling_delta(a) + stirling_delta(b) - stirling_delta_sum(small, big));
        }
    }
    let ln_x = if y < 0.5 { (-y).ln_1p() } else { x.ln() };
    let ln_y = if x < 0.5 { (-x).ln_1p() } else { y.ln() };
    a * ln_x + b * ln_y - lbeta(a, b)
}

/// Temme (1975) / DLMF 8.18 uniform normal-`erfcx` asymptotic evaluation of
/// $(\ln I_x(a, b), \ln I_y(b, a))$ for large parameters ($\min(a, b) \ge 10^5$)
/// within the central band $|s| = |\eta / \mu| \le 0.035$ where the Jacobi CF slows down.
///
/// Uses $r_{ab} = a / b \in (0, 1]$ after symmetry reduction so `a + b` never overflows
/// up to `f64::MAX`, and computes the smaller tail directly in log space via `erfcx`
/// to avoid both tail cancellation and underflow.
fn betainc_temme_ln_pair(a: f64, b: f64, x: f64, y: f64) -> Option<(f64, f64)> {
    let swapped = a > b;
    let (a, b, x, y) = if swapped { (b, a, y, x) } else { (a, b, x, y) };

    let rab = a / b;
    let inv_1pr = 1.0 / (1.0 + rab);
    let p = rab * inv_1pr;
    let q = inv_1pr;
    let d = (1.0 - rab) * inv_1pr;
    let w = p * q;

    let r = exact_bx_minus_ay(a, b, x, y);
    let u = r / a;
    let v = -r / b;
    if u <= -0.8 || v <= -0.8 {
        return None;
    }

    let half_eta2 = -(a * ln1p_minus_x(u) + b * ln1p_minus_x(v));
    if !half_eta2.is_finite() {
        return None;
    }
    let eta = (2.0 * half_eta2.max(0.0)).sqrt().copysign(r);
    let mu = (a * inv_1pr).sqrt();
    let inv_mu = 1.0 / mu;
    let s = eta * inv_mu;
    if s.abs() > 0.035 {
        return None;
    }

    let inv_mu2 = inv_mu * inv_mu;
    let inv_mu3 = inv_mu2 * inv_mu;
    let a1 = -d / 3.0;
    let a2 = (1.0 - w) / 12.0;
    let a3 = -d * (2.0 + w) / 135.0;
    let a4 = (a2 * a2) / 6.0;
    let a5 = d * (2.0 - w - w * w) / 5670.0;
    let delta1 = a2 * inv_mu2;

    let poly = inv_mu * (a1 + s * (a2 + s * (a3 + s * (a4 + s * a5))))
        + inv_mu3 * (2.0 * a3 + s * (3.0 * a4 + s * (4.0 * a5)));
    let rem_scaled = (-delta1).exp() * INV_SQRT_TWO_PI * poly;

    let z_pos = eta.abs() * FRAC_1_SQRT_2;
    let (ln_p, ln_q) = if eta <= 0.0 {
        let mant = 0.5 * erfcx(z_pos) - rem_scaled;
        if !mant.is_finite() || mant <= 0.0 {
            return None;
        }
        let ln_small = (-half_eta2 + mant.ln()).min(0.0);
        (ln_small, log1mexp(ln_small))
    } else {
        let mant = 0.5 * erfcx(z_pos) + rem_scaled;
        if !mant.is_finite() || mant <= 0.0 {
            return None;
        }
        let ln_small = (-half_eta2 + mant.ln()).min(0.0);
        (log1mexp(ln_small), ln_small)
    };

    Some(if swapped { (ln_q, ln_p) } else { (ln_p, ln_q) })
}

/// Computes $\ln(a \cdot B(a, b)) = \ln\bigl(\frac{a + b}{b} \cdot \frac{\Gamma(a+1)\Gamma(b+1)}{\Gamma(a+b+1)}\bigr)$
/// for $0 < a < 1$, avoiding the $\ln a - (-\ln a)$ catastrophic cancellation that occurs
/// when evaluating `lbeta(a, b) + a.ln()` for ultra-small $a$.
fn ln_a_beta_small_a(a: f64, b: f64) -> f64 {
    const ZETA2: f64 = PI * PI / 6.0;
    const ZETA3: f64 = 1.202_056_903_159_594_2;
    const ZETA4: f64 = (PI * PI) * (PI * PI) / 90.0;
    const ZETA5: f64 = 1.036_927_755_143_37;
    const ZETA6: f64 = (PI * PI) * (PI * PI) * (PI * PI) / 945.0;

    let ln_1p_ab = if a <= b {
        (a / b).ln_1p()
    } else {
        a.ln() - b.ln() + (b / a).ln_1p()
    };

    if a <= 1e-4 && b <= 1e-4 {
        return ln_1p_ab
            - a * b
                * (ZETA2 - ZETA3 * (a + b)
                    + 0.5 * ZETA4 * (2.0 * a * a + 3.0 * a * b + 2.0 * b * b));
    }

    if a < 1e-2 {
        let lg1a = a
            * (-EULER_GAMMA
                + a * (0.5 * ZETA2
                    + a * (-ZETA3 / 3.0
                        + a * (0.25 * ZETA4 + a * (-ZETA5 / 5.0 + a * (ZETA6 / 6.0))))));
        if b < 10.0 {
            let z = b + 1.0;
            let psi0 = digamma(z);
            let psi1 = trigamma(z);
            let psi2 = polygamma(2, z);
            let psi3 = polygamma(3, z);
            let psi4 = polygamma(4, z);
            let psi5 = polygamma(5, z);
            return ln_1p_ab + lg1a
                - a * (psi0
                    + a * (0.5 * psi1
                        + a * (psi2 / 6.0
                            + a * (psi3 / 24.0 + a * (psi4 / 120.0 + a * (psi5 / 720.0))))));
        }
        let psi0 = digamma(b);
        let psi1 = trigamma(b);
        let (psi2, psi3) = if b < 1e100 {
            (polygamma(2, b), polygamma(3, b))
        } else {
            (0.0, 0.0)
        };
        return lg1a - a * (psi0 + a * (0.5 * psi1 + a * (psi2 / 6.0 + a * (psi3 / 24.0))));
    }

    if b < 10.0 {
        ln_1p_ab + lgamma(a + 1.0) + lgamma(b + 1.0) - lgamma(a + b + 1.0)
    } else {
        let u = a / b;
        let d_ab = stirling_delta_sum(a, b);
        lgamma(a + 1.0) - b * ln1p_minus_x(u) + 0.5 * u.ln_1p() - a * (b.ln() + u.ln_1p())
            + (stirling_delta(b) - d_ab)
    }
}

/// Evaluates the complement $1 - I_u(p, q)$ directly without $O(1) - O(1)$ log-CF cancellation
/// when $0 < p < 1$, $(p + 1) v \ge (q + 1) u$ (guaranteeing $u < 2/3$ and $q u < 2$), and
/// $I_u(p, q)$ is close to $1$.
///
/// Uses the exact rising-Pochhammer series:
/// $$1 - I_u(p, q) = -\operatorname{expm1}(\ell) - e^{\ell} \cdot p \sum_{n=1}^{\infty}
///   \frac{(1 - q)_n}{n!\,(p + n)} u^n, \qquad \ell = p \ln u - \ln(p B(p, q)).$$
fn try_one_minus_betainc_small_p(p: f64, q: f64, u: f64, v: f64) -> Option<f64> {
    if p >= 1.0 {
        return None;
    }
    let ln_u = if v < 0.5 { (-v).ln_1p() } else { u.ln() };
    let ln_u_pre = p * ln_u - ln_a_beta_small_a(p, q);
    if !(ln_u_pre > -1.0 && ln_u_pre < 10.0) {
        return None;
    }

    let mut term = 1.0_f64;
    let mut s = 0.0_f64;
    for n in 1..=250u32 {
        let nf = f64::from(n);
        term *= ((nf - q) / nf) * u;
        if term == 0.0 {
            break;
        }
        let add = term / (p + nf);
        s += add;
        if add.abs() <= 1e-16 * s.abs() && n >= 4 {
            break;
        }
    }

    let amp = ln_u_pre.exp();
    let comp = -ln_u_pre.exp_m1() - amp * (p * s);
    if !comp.is_finite() {
        return None;
    }
    Some(comp.clamp(0.0, 1.0))
}

/// Evaluates $\ln I_x(a, b)$ directly via the even-contracted Jacobi continued fraction
/// (DiDonato & Morris TOMS 708 / DLMF 8.17.23) with modified Lentz evaluation.
///
/// Contracting every `(even, odd)` pair of DLMF 8.17.22 eliminates odd-step $1 - 1$
/// cancellation when $a \gg 1$ and $y = 1 - x \ll 1$; when $y \le 0.5$ and $a > 1$, an exact
/// equivalence transformation scales the continued fraction by $a$ so partial numerators
/// and denominators remain $O(1)$ without underflow even at $a \ge 10^{160}$.
///
/// Assumes $(a + 1) y \ge (b + 1) x$ and $x \in (0, 1)$, $y = 1 - x$.
fn ln_betainc_cf(a: f64, b: f64, x: f64, y: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let scale_by_a = y <= 0.5 && a > 1.0;
    let ln_pre = if scale_by_a {
        // I_x(a, b) = (x^a y^b / B(a, b)) / (a * Z_0)
        ln_beta_prefactor(a, b, x, y)
    } else if a < 1.0 {
        let ln_x = if y < 0.5 { (-y).ln_1p() } else { x.ln() };
        let ln_y = if x < 0.5 { (-x).ln_1p() } else { y.ln() };
        a * ln_x + b * ln_y - ln_a_beta_small_a(a, b)
    } else {
        ln_beta_prefactor(a, b, x, y) - a.ln()
    };

    let beta0 = if scale_by_a {
        (a / (a + 1.0)) * (1.0 - exact_bx_minus_ay(a, b, x, y))
    } else if y <= 0.5 {
        (1.0 - exact_bx_minus_ay(a, b, x, y)) / (a + 1.0)
    } else {
        1.0 - (a * x) / (a + 1.0) - (b * x) / (a + 1.0)
    };

    let mut f = if beta0.abs() < TINY {
        if beta0 < 0.0 { -TINY } else { TINY }
    } else {
        beta0
    };
    let mut c = f;
    let mut d = 0.0_f64;

    for m in 1..10_000u32 {
        let mf = f64::from(m);
        let m2 = 2.0 * mf;
        // Exact at m == 1: (a + m - 1) / (a + 2m - 2) == a / a == 1.0 even for a <= 1e-16.
        let lead = if m == 1 {
            1.0
        } else {
            (a + (mf - 1.0)) / (a + (m2 - 2.0))
        };
        let d_m1 = a + (m2 - 1.0);
        let d_0 = a + m2;
        let d_p1 = a + (m2 + 1.0);

        let (alpha_m, beta_m) = if scale_by_a {
            let ab_term = (a + (mf - 1.0)) / d_m1 + b / d_m1;
            let alpha = lead * ab_term * (a / d_m1) * (a / d_0) * mf * (b - mf) * (x * x);
            let beta = a * y
                + x * (2.0 * mf * ((a + mf) / d_p1) * (a / d_m1)
                    + (1.0 - b) * ((a - 1.0) / d_m1) * (a / d_p1));
            (alpha, beta)
        } else if y <= 0.5 {
            let ab_term = (a + (mf - 1.0)) / d_m1 + b / d_m1;
            let alpha = lead * ab_term * (mf / d_m1) * ((b - mf) / d_0) * (x * x);
            let beta = y + x
                * (2.0 * mf * ((a + mf) / d_p1) / d_m1 + (1.0 - b) * ((a - 1.0) / d_m1) / d_p1);
            (alpha, beta)
        } else {
            let ab_x = ((a + (mf - 1.0)) * x) / d_m1 + (b * x) / d_m1;
            let alpha = lead * (mf / d_m1) * ab_x * (((b - mf) * x) / d_0);
            let ab_next_x = ((a + mf) * x) / d_p1 + (b * x) / d_p1;
            let beta = 1.0 + (mf / d_m1) * (((b - mf) * x) / d_0) - ((a + mf) / d_0) * ab_next_x;
            (alpha, beta)
        };

        d = beta_m + alpha_m * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = beta_m + alpha_m / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;

        if (delta - 1.0).abs() <= 1e-15 {
            break;
        }
    }

    ln_pre - f.ln()
}

/// Convert $\ln v \le 0$ to $v \in [0, 1]$ while propagating `NaN` explicitly.
#[inline]
fn exp_unit(ln_val: f64) -> f64 {
    if ln_val.is_nan() {
        f64::NAN
    } else {
        ln_val.min(0.0).exp()
    }
}

/// Convert $\ln v \le 0$ to $1 - v \in [0, 1]$ without cancellation near $v \to 1$,
/// propagating `NaN` explicitly.
#[inline]
fn one_minus_exp_unit(ln_val: f64) -> f64 {
    if ln_val.is_nan() {
        f64::NAN
    } else {
        -ln_val.min(0.0).exp_m1()
    }
}

/// Evaluates $I_x(a, b)$ (when `complement == false`) or $1 - I_x(a, b)$ (when `complement == true`)
/// while retaining both $x$ and $y = 1 - x$ to avoid rounding cancellation near 0 or 1.
fn betainc_impl(a: f64, b: f64, x: f64, y: f64, complement: bool) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() || a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return if complement { 1.0 } else { 0.0 };
    }
    if x == 1.0 {
        return if complement { 0.0 } else { 1.0 };
    }

    if a.min(b) >= 1e5
        && let Some((ln_p, ln_q)) = betainc_temme_ln_pair(a, b, x, y)
    {
        return if complement {
            if ln_q <= ln_p {
                exp_unit(ln_q)
            } else {
                one_minus_exp_unit(ln_p)
            }
        } else if ln_p <= ln_q {
            exp_unit(ln_p)
        } else {
            one_minus_exp_unit(ln_q)
        };
    }

    if (a + 1.0) * y >= (b + 1.0) * x {
        if let Some(q_val) = try_one_minus_betainc_small_p(a, b, x, y) {
            if complement {
                return q_val;
            }
            if q_val < 0.5 {
                return 1.0 - q_val;
            }
        }
        let ln_val = ln_betainc_cf(a, b, x, y);
        if complement {
            one_minus_exp_unit(ln_val)
        } else {
            exp_unit(ln_val)
        }
    } else {
        if let Some(p_val) = try_one_minus_betainc_small_p(b, a, y, x) {
            if !complement {
                return p_val;
            }
            if p_val < 0.5 {
                return 1.0 - p_val;
            }
        }
        let ln_val = ln_betainc_cf(b, a, y, x);
        if complement {
            exp_unit(ln_val)
        } else {
            one_minus_exp_unit(ln_val)
        }
    }
}

/// Computes the regularized incomplete Beta function
/// $I_x(a, b) = \frac{1}{B(a, b)} \int_0^x t^{a-1}(1 - t)^{b-1}\,dt$.
#[must_use]
pub fn betainc(a: f64, b: f64, x: f64) -> f64 {
    betainc_impl(a, b, x, 1.0 - x, false)
}

/// Computes the upper-tail regularized incomplete Beta function
/// $1 - I_x(a, b) = I_{1 - x}(b, a)$ directly without tail cancellation.
#[must_use]
pub fn betaincc(a: f64, b: f64, x: f64) -> f64 {
    betainc_impl(a, b, x, 1.0 - x, true)
}

/// Evaluates $(\ln I_x(a, b), \ln I_y(b, a))$ simultaneously without overflow,
/// underflow, or upper-tail cancellation using the continued-fraction threshold.
fn ln_betainc_pair(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    if a.min(b) >= 1e5
        && let Some(pair) = betainc_temme_ln_pair(a, b, x, y)
    {
        return pair;
    }

    if (a + 1.0) * y >= (b + 1.0) * x {
        if let Some(q_val) = try_one_minus_betainc_small_p(a, b, x, y) {
            let ln_p = if q_val < 0.5 {
                (-q_val).ln_1p()
            } else {
                let ln_raw = ln_betainc_cf(a, b, x, y);
                if ln_raw.is_nan() {
                    return (f64::NAN, f64::NAN);
                }
                ln_raw.min(0.0)
            };
            return (ln_p, q_val.ln());
        }
        let ln_raw = ln_betainc_cf(a, b, x, y);
        if ln_raw.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        let ln_p = ln_raw.min(0.0);
        let ln_q = log1mexp(ln_p);
        (ln_p, ln_q)
    } else {
        if let Some(p_val) = try_one_minus_betainc_small_p(b, a, y, x) {
            let ln_q = if p_val < 0.5 {
                (-p_val).ln_1p()
            } else {
                let ln_raw = ln_betainc_cf(b, a, y, x);
                if ln_raw.is_nan() {
                    return (f64::NAN, f64::NAN);
                }
                ln_raw.min(0.0)
            };
            return (p_val.ln(), ln_q);
        }
        let ln_raw = ln_betainc_cf(b, a, y, x);
        if ln_raw.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        let ln_q = ln_raw.min(0.0);
        let ln_p = log1mexp(ln_q);
        (ln_p, ln_q)
    }
}

/// Solves for $x \in (0, 0.5]$ such that $\ln I_x(a, b) = \text{ln\_p}$ and
/// $\ln(1 - I_x(a, b)) = \text{ln\_q}$ in log-coordinate space $u = \ln x \in (-\infty, -\ln 2]$.
///
/// Always operating on $x \le 0.5$ guarantees $y = 1 - x \ge 0.5$ (zero cancellation near 1)
/// and ensures geometric bracket contraction across extreme-skew parameter ratios.
fn betaincinv_half(a: f64, b: f64, ln_p: f64, ln_q: f64) -> f64 {
    if a == 1.0 {
        return -(ln_q / b).exp_m1();
    }
    if b == 1.0 {
        return (ln_p / a).exp();
    }

    let ln_b = lbeta(a, b);
    let ln_x_asym = (ln_p + a.ln() + ln_b) / a;
    let u_hi_max = -LN_2;
    let mut u = ln_x_asym;
    if !u.is_finite() || u >= u_hi_max - 1e-9 {
        let mean = 1.0 / (1.0 + b / a);
        u = if mean > 0.0 {
            mean.min(0.45).ln()
        } else {
            -1.0
        };
    }

    if u < -700.0 {
        let (ln_p_min, _) = ln_betainc_pair(a, b, (-700.0_f64).exp(), 1.0);
        if ln_p_min > ln_p {
            let u_est = -700.0 + (ln_p - ln_p_min) / a;
            if u_est < -745.14 {
                return 0.0;
            }
            u = u_est.max(-745.0);
        } else {
            u = -700.0;
        }
    }

    let solve_q = ln_q < ln_p;
    let mut lo = -745.14_f64;
    let mut hi = u_hi_max;
    u = u.clamp(lo + 1e-6, hi - 1e-12);

    for _ in 0..100 {
        let x = u.exp();
        if x == 0.0 {
            return 0.0;
        }
        let y = 1.0 - x;
        let (ln_ix, ln_icx) = ln_betainc_pair(a, b, x, y);
        let (f_val, ln_denom, tol_ref) = if solve_q {
            (ln_q - ln_icx, ln_icx, ln_q.abs().max(1.0))
        } else {
            (ln_ix - ln_p, ln_ix, ln_p.abs().max(1.0))
        };

        if f_val == 0.0 {
            return x;
        }
        if f_val < 0.0 {
            lo = lo.max(u);
        } else {
            hi = hi.min(u);
        }
        if f_val.abs() <= 1e-15 * tol_ref {
            return x;
        }

        // Exact derivative in u = ln(x): d(ln I_x)/du = x * pdf / I_x,
        // and d(-ln(1 - I_x))/du = x * pdf / (1 - I_x).
        let ln_y = (-x).ln_1p();
        let ln_gp = ln_beta_prefactor(a, b, x, y) - ln_y - ln_denom;
        let mut u_next = f64::NAN;
        if (-700.0..700.0).contains(&ln_gp) {
            let gp = ln_gp.exp();
            if gp > 0.0 && gp.is_finite() {
                let du = -f_val / gp;
                if du.abs() <= 1e-15 {
                    return x;
                }
                if du.abs() < 100.0 {
                    u_next = u + du;
                }
            }
        }

        if !u_next.is_finite() || u_next <= lo || u_next >= hi {
            u_next = 0.5 * (lo + hi);
        }
        if u_next == u {
            return x;
        }
        u = u_next;
        if (hi - lo) <= 2e-15 * u.abs().max(1.0) {
            break;
        }
    }

    u.exp()
}

/// Computes the inverse regularized incomplete Beta function:
/// finds $x \in [0, 1]$ such that $I_x(a, b) = p$ for $a > 0, b > 0, p \in [0, 1]$.
#[must_use]
pub fn betaincinv(a: f64, b: f64, p: f64) -> f64 {
    if a.is_nan() || b.is_nan() || p.is_nan() || a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return 0.0;
    }
    if p == 1.0 {
        return 1.0;
    }
    let ln_p = p.ln();
    let ln_q = (-p).ln_1p();
    let (ln_p_mid, _) = ln_betainc_pair(a, b, 0.5, 0.5);
    if ln_p == ln_p_mid {
        return 0.5;
    }
    if ln_p < ln_p_mid {
        betaincinv_half(a, b, ln_p, ln_q)
    } else {
        1.0 - betaincinv_half(b, a, ln_q, ln_p)
    }
}

/// Computes the upper-tail inverse regularized incomplete Beta function:
/// finds $x \in [0, 1]$ such that $1 - I_x(a, b) = q$ for $a > 0, b > 0, q \in [0, 1]$.
#[must_use]
pub fn betainccinv(a: f64, b: f64, q: f64) -> f64 {
    if a.is_nan() || b.is_nan() || q.is_nan() || a <= 0.0 || b <= 0.0 || !(0.0..=1.0).contains(&q) {
        return f64::NAN;
    }
    if q == 0.0 {
        return 1.0;
    }
    if q == 1.0 {
        return 0.0;
    }
    let ln_q = q.ln();
    let ln_p = (-q).ln_1p();
    let (_, ln_q_mid) = ln_betainc_pair(a, b, 0.5, 0.5);
    if ln_q == ln_q_mid {
        return 0.5;
    }
    if ln_q < ln_q_mid {
        1.0 - betaincinv_half(b, a, ln_q, ln_p)
    } else {
        betaincinv_half(a, b, ln_p, ln_q)
    }
}
