//! Noncentral distribution CDFs/SFs ($\chi^2$, Student-$t$, $F$) and hypergeometric functions
//! ($_1F_1$, $_2F_1$).
//!
//! Uses saddlepoint/mode-centered bidirectional Poisson mixtures (Benton & Krishnamoorthy 2003)
//! so large noncentrality parameters ($\lambda \gg 1000$) never underflow, strictly positive
//! Gauss-Kronrod quadrature in sign-canceling quadrants of noncentral-$t$, and Kummer/Pfaff/Euler
//! transformations with digamma logarithmic limits for hypergeometric functions.

use std::f64::consts::LN_2;

use crate::beta::{betainc, betaincc, ln_beta_prefactor};
use crate::erf::{log_ndtr, norm_cdf};
use crate::gamma::{
    digamma, gammainc, gammaincc, lgamma, lgamma_sign, ln_gamma_prefactor, ln_poisson_pmf,
};
use crate::numerics::quad_adaptive;

/// Evaluates the noncentral $\chi^2$ pair `(cdf, sf)` simultaneously via saddlepoint-centered
/// bidirectional Poisson-Gamma expansion.
fn nchisq_pair(x: f64, df: f64, nc: f64) -> (f64, f64) {
    if x.is_nan() || df.is_nan() || nc.is_nan() || df < 0.0 || nc < 0.0 {
        return (f64::NAN, f64::NAN);
    }
    if x < 0.0 {
        return (0.0, 1.0);
    }
    if x == 0.0 {
        if df == 0.0 {
            let p0 = (-0.5 * nc).exp();
            return (p0, -(-0.5 * nc).exp_m1());
        }
        return (0.0, 1.0);
    }
    if x.is_infinite() {
        return (1.0, 0.0);
    }
    if nc == 0.0 {
        if df == 0.0 {
            return (1.0, 0.0);
        }
        let p = gammainc(0.5 * df, 0.5 * x);
        let q = gammaincc(0.5 * df, 0.5 * x);
        return (p, q);
    }

    let a = 0.5 * df;
    let m = 0.5 * nc;
    let y = 0.5 * x;

    // Exact saddlepoint mode k* solving k*(a + k*) = m * y; equals m when y = a + m.
    let k_star = 0.5 * (-a + (a * a + 4.0 * m * y).sqrt());
    let k0 = if df == 0.0 {
        (k_star.floor() as u64).max(1)
    } else {
        k_star.floor() as u64
    };
    let k0_f = k0 as f64;
    let ln_w0 = ln_poisson_pmf(k0_f, m);

    if y <= a + m {
        // Compute CDF directly (no cancellation in lower tail).
        let p0 = gammainc(a + k0_f, y);
        let ln_g0 = ln_gamma_prefactor(a + k0_f, y) - (a + k0_f).ln();
        let w0 = ln_w0.exp();
        let g0 = ln_g0.exp();

        // Point mass at k = 0 when df == 0.
        let mut total = w0 * p0;

        // Backward: k = k0 - 1 down to 0 (P increases via positive g, unconditionally stable).
        let mut w = w0;
        let mut p = p0;
        let mut g = g0;
        let mut prev_term = w0 * p0;
        let mut k = k0;
        while k > 0 {
            k -= 1;
            let kf = k as f64;
            if k == 0 && df == 0.0 {
                // P(0, y) = 1 for y > 0
                w *= (kf + 1.0) / m;
                total += w;
                break;
            }
            g = g * (a + kf + 1.0) / y;
            p += g;
            w *= (kf + 1.0) / m;
            let term = w * p;
            total += term;
            if term <= f64::EPSILON * total && term <= prev_term && (k0 - k) >= 2 {
                break;
            }
            prev_term = term;
        }

        // Forward: k = k0 + 1, ... (P decreases; anchor-guarded to bound cancellation to <= 1 bit).
        let mut w = w0;
        let mut p = p0;
        let mut p_anchor = p0;
        let mut g = g0;
        let mut prev_term = w0 * p0;
        for step in 1..200_000u64 {
            let kf = (k0 + step) as f64;
            let mut p_next = p - g;
            if p_next <= 0.0 || p_next < 0.5 * p_anchor {
                p_next = gammainc(a + kf, y);
                let ln_gk = ln_gamma_prefactor(a + kf, y) - (a + kf).ln();
                g = ln_gk.exp();
                p_anchor = p_next;
            } else {
                g = g * y / (a + kf);
            }
            p = p_next;
            w *= m / kf;
            let term = w * p;
            total += term;
            if term <= f64::EPSILON * total && term <= prev_term && step >= 2 {
                break;
            }
            prev_term = term;
            if w == 0.0 {
                break;
            }
        }

        let cdf = total.clamp(0.0, 1.0);
        (cdf, 1.0 - cdf)
    } else {
        // Compute SF directly (no cancellation in upper tail).
        let q0 = gammaincc(a + k0_f, y);
        let ln_g0 = ln_gamma_prefactor(a + k0_f, y) - (a + k0_f).ln();
        let w0 = ln_w0.exp();
        let g0 = ln_g0.exp();

        let mut total = w0 * q0;

        // Forward: k = k0 + 1, ... (Q increases via positive g, unconditionally stable).
        let mut w = w0;
        let mut q = q0;
        let mut g = g0;
        let mut prev_term = w0 * q0;
        for step in 1..200_000u64 {
            let kf = (k0 + step) as f64;
            q += g;
            g = g * y / (a + kf);
            w *= m / kf;
            let term = w * q;
            total += term;
            if term <= f64::EPSILON * total && term <= prev_term && step >= 2 {
                break;
            }
            prev_term = term;
            if w == 0.0 {
                break;
            }
        }

        // Backward: k = k0 - 1 down to 0 (Q decreases; anchor-guarded to bound cancellation to <= 1 bit).
        let mut w = w0;
        let mut q = q0;
        let mut q_anchor = q0;
        let mut g = g0;
        let mut prev_term = w0 * q0;
        let mut k = k0;
        while k > 0 {
            k -= 1;
            let kf = k as f64;
            if k == 0 && df == 0.0 {
                // Q(0, y) = 0 for y > 0
                break;
            }
            g = g * (a + kf + 1.0) / y;
            let mut q_next = q - g;
            if q_next <= 0.0 || q_next < 0.5 * q_anchor {
                q_next = gammaincc(a + kf, y);
                let ln_gk = ln_gamma_prefactor(a + kf, y) - (a + kf).ln();
                g = ln_gk.exp();
                q_anchor = q_next;
            }
            q = q_next;
            w *= (kf + 1.0) / m;
            let term = w * q;
            total += term;
            if term <= f64::EPSILON * total && term <= prev_term && (k0 - k) >= 2 {
                break;
            }
            prev_term = term;
            if w == 0.0 {
                break;
            }
        }

        let sf = total.clamp(0.0, 1.0);
        (1.0 - sf, sf)
    }
}

/// Computes the cumulative distribution function of the noncentral $\chi^2$ distribution
/// with `df` degrees of freedom and noncentrality parameter `nc` ($\lambda \ge 0$).
#[must_use]
pub fn nchisq_cdf(x: f64, df: f64, nc: f64) -> f64 {
    nchisq_pair(x, df, nc).0
}

/// Computes the survival function $1 - F(x)$ of the noncentral $\chi^2$ distribution
/// directly without upper-tail cancellation.
#[must_use]
pub fn nchisq_sf(x: f64, df: f64, nc: f64) -> f64 {
    nchisq_pair(x, df, nc).1
}

/// Evaluates the noncentral Student-$t$ CDF in Quadrant 1 ($x > 0, \text{nc} > 0$)
/// for $y \le \lambda / (\lambda + b)$ using a saddlepoint-centered all-positive
/// Benton-Krishnamoorthy Poisson-Beta mixture.
fn nct_cdf_q1_lower(x: f64, df: f64, nc: f64) -> f64 {
    let x2 = x * x;
    let y = x2 / (x2 + df);
    let om_y = df / (x2 + df);
    let b = 0.5 * df;
    let lam = 0.5 * nc * nc;
    let ly = lam * y;
    let j_star = 0.5 * (ly + (ly * ly + 4.0 * ly * b).sqrt());
    let k0 = j_star.floor().max(0.0) as u64;
    let k0_f = k0 as f64;

    let p0 = ln_poisson_pmf(k0_f, lam).exp();
    let q0 = ln_poisson_pmf(k0_f + 0.5, lam).exp();

    let mut ib_p = betainc(k0_f + 0.5, b, y);
    let mut ib_q = betainc(k0_f + 1.0, b, y);
    let mut g_p = (ln_beta_prefactor(k0_f + 0.5, b, y, om_y) - (k0_f + 0.5).ln()).exp();
    let mut g_q = (ln_beta_prefactor(k0_f + 1.0, b, y, om_y) - (k0_f + 1.0).ln()).exp();

    let t0 = 0.5 * (p0 * ib_p + q0 * ib_q);
    let mut sum = norm_cdf(-nc) + t0;

    // Backward: j = k0 - 1 down to 0 (I_y(a, b) increases as a decreases: positive additions!).
    let (mut pw, mut qw) = (p0, q0);
    let (mut bp, mut bq) = (ib_p, ib_q);
    let (mut gp, mut gq) = (g_p, g_q);
    let mut prev_term = t0;
    let mut j = k0;
    while j > 0 {
        j -= 1;
        let jf = j as f64;
        gp = gp * (jf + 1.5) / (y * (jf + 0.5 + b));
        gq = gq * (jf + 2.0) / (y * (jf + 1.0 + b));
        bp += gp;
        bq += gq;
        pw *= (jf + 1.0) / lam;
        qw *= (jf + 1.5) / lam;
        let term = 0.5 * (pw * bp + qw * bq);
        sum += term;
        if term <= f64::EPSILON * sum && term <= prev_term && (k0 - j) >= 2 {
            break;
        }
        prev_term = term;
    }

    // Forward: j = k0 + 1, ... (I_y decreases; anchor-guarded to bound cancellation to <= 1 bit).
    let (mut pw, mut qw) = (p0, q0);
    let mut bp_anchor = ib_p;
    let mut bq_anchor = ib_q;
    let mut prev_term = t0;
    for step in 1..100_000u64 {
        let jf = (k0 + step) as f64;
        let mut bp_next = ib_p - g_p;
        if bp_next <= 0.0 || bp_next < 0.5 * bp_anchor {
            bp_next = betainc(jf + 0.5, b, y);
            g_p = (ln_beta_prefactor(jf + 0.5, b, y, om_y) - (jf + 0.5).ln()).exp();
            bp_anchor = bp_next;
        } else {
            g_p *= y * (jf - 0.5 + b) / (jf + 0.5);
        }
        let mut bq_next = ib_q - g_q;
        if bq_next <= 0.0 || bq_next < 0.5 * bq_anchor {
            bq_next = betainc(jf + 1.0, b, y);
            g_q = (ln_beta_prefactor(jf + 1.0, b, y, om_y) - (jf + 1.0).ln()).exp();
            bq_anchor = bq_next;
        } else {
            g_q *= y * (jf + b) / (jf + 1.0);
        }
        ib_p = bp_next;
        ib_q = bq_next;

        pw *= lam / jf;
        qw *= lam / (jf + 0.5);
        let term = 0.5 * (pw * ib_p + qw * ib_q);
        sum += term;
        if term <= f64::EPSILON * sum && term <= prev_term && step >= 2 {
            break;
        }
        prev_term = term;
        if pw == 0.0 && qw == 0.0 {
            break;
        }
    }

    sum.clamp(0.0, 1.0)
}

/// Evaluates the noncentral Student-$t$ CDF in Quadrant 3 ($x < 0, \text{nc} < 0$)
/// for $y \ge \lambda / (\lambda + b)$ directly via the saddlepoint-centered all-positive
/// complementary beta series:
/// $P(T_{\nu, \delta} \le x) = P(T_{\nu, -\delta} \ge -x) = \frac{1}{2} \sum [p_j I_{1-y}(\nu/2, j+1/2) + q_j I_{1-y}(\nu/2, j+1)]$.
fn nct_cdf_q3_tail(x: f64, df: f64, nc: f64) -> f64 {
    let xa = -x;
    let na = -nc;
    let x2 = xa * xa;
    let y = x2 / (x2 + df);
    let om_y = df / (x2 + df);
    let b = 0.5 * df;
    let lam = 0.5 * na * na;
    let ly = lam * y;
    let j_star = 0.5 * (ly + (ly * ly + 4.0 * ly * b).sqrt());
    let k0 = j_star.floor().max(0.0) as u64;
    let k0_f = k0 as f64;

    let p0 = ln_poisson_pmf(k0_f, lam).exp();
    let q0 = ln_poisson_pmf(k0_f + 0.5, lam).exp();

    let mut ib_p = betaincc(k0_f + 0.5, b, y);
    let mut ib_q = betaincc(k0_f + 1.0, b, y);
    let mut g_p = (ln_beta_prefactor(k0_f + 0.5, b, y, om_y) - (k0_f + 0.5).ln()).exp();
    let mut g_q = (ln_beta_prefactor(k0_f + 1.0, b, y, om_y) - (k0_f + 1.0).ln()).exp();

    let t0 = 0.5 * (p0 * ib_p + q0 * ib_q);
    let mut sum = t0;

    // Forward: I_{1-y}(b, a) = 1 - I_y(a, b) INCREASES with a (positive additions!).
    let (mut pw, mut qw) = (p0, q0);
    let (mut bp, mut bq) = (ib_p, ib_q);
    let (mut gp, mut gq) = (g_p, g_q);
    let mut prev_term = t0;
    for step in 1..100_000u64 {
        let jf = (k0 + step) as f64;
        bp += gp;
        bq += gq;
        gp *= y * (jf - 0.5 + b) / (jf + 0.5);
        gq *= y * (jf + b) / (jf + 1.0);
        pw *= lam / jf;
        qw *= lam / (jf + 0.5);
        let term = 0.5 * (pw * bp + qw * bq);
        sum += term;
        if term <= f64::EPSILON * sum && term <= prev_term && step >= 2 {
            break;
        }
        prev_term = term;
        if pw == 0.0 && qw == 0.0 {
            break;
        }
    }

    // Backward: j = k0 - 1 down to 0 (I_{1-y} decreases; anchor-guarded to <= 1 bit loss).
    let (mut pw, mut qw) = (p0, q0);
    let mut bp_anchor = ib_p;
    let mut bq_anchor = ib_q;
    let mut prev_term = t0;
    let mut j = k0;
    while j > 0 {
        j -= 1;
        let jf = j as f64;
        g_p = g_p * (jf + 1.5) / (y * (jf + 0.5 + b));
        g_q = g_q * (jf + 2.0) / (y * (jf + 1.0 + b));
        let mut bp_next = ib_p - g_p;
        if bp_next <= 0.0 || bp_next < 0.5 * bp_anchor {
            bp_next = betaincc(jf + 0.5, b, y);
            g_p = (ln_beta_prefactor(jf + 0.5, b, y, om_y) - (jf + 0.5).ln()).exp();
            bp_anchor = bp_next;
        }
        let mut bq_next = ib_q - g_q;
        if bq_next <= 0.0 || bq_next < 0.5 * bq_anchor {
            bq_next = betaincc(jf + 1.0, b, y);
            g_q = (ln_beta_prefactor(jf + 1.0, b, y, om_y) - (jf + 1.0).ln()).exp();
            bq_anchor = bq_next;
        }
        ib_p = bp_next;
        ib_q = bq_next;

        pw *= (jf + 1.0) / lam;
        qw *= (jf + 1.5) / lam;
        let term = 0.5 * (pw * ib_p + qw * ib_q);
        sum += term;
        if term <= f64::EPSILON * sum && term <= prev_term && (k0 - j) >= 2 {
            break;
        }
        prev_term = term;
    }

    sum.clamp(0.0, 1.0)
}

/// Evaluates the noncentral Student-$t$ CDF in Quadrant 2 ($x < 0, \text{nc} > 0$) via
/// strictly positive adaptive Gauss-Kronrod quadrature, completely avoiding the
/// alternating-sign cancellation of Lenth's series when $x$ and $\text{nc}$ have opposite signs.
fn nct_cdf_q2(x: f64, df: f64, nc: f64) -> f64 {
    let xa = -x;
    let c = xa / df.sqrt();
    let log_norm = -(0.5 * df - 1.0) * LN_2 - lgamma(0.5 * df);

    if df < 1.0 {
        // Change of variable t = u^(1/df) removes t^(df - 1) endpoint singularity at 0.
        let inv_df = 1.0 / df;
        let u_max = 12.0_f64.powf(df);
        let pre = (log_norm - df.ln()).exp();
        let (val, _) = quad_adaptive(
            |u| {
                let t = u.powf(inv_df);
                let log_val = log_ndtr(-nc - c * t) - 0.5 * t * t;
                if log_val < -745.0 { 0.0 } else { log_val.exp() }
            },
            0.0,
            u_max,
            0.0,
            1e-14,
            128,
        );
        return (pre * val).clamp(0.0, 1.0);
    }

    // For df >= 1, the integrand in t = sqrt(v) is smooth, strictly positive, and unimodal.
    // Find an accurate upper bound and split at the approximate mode so G7-K15 locks on quickly.
    let chi_mode = (df - 1.0).sqrt();
    let t_hi = chi_mode + 12.0;
    let integrand = |t: f64| -> f64 {
        if t <= 0.0 {
            return 0.0;
        }
        let log_val = log_ndtr(-nc - c * t) + (df - 1.0) * t.ln() - 0.5 * t * t + log_norm;
        if log_val < -745.0 { 0.0 } else { log_val.exp() }
    };

    // Approximate mode of log integrand via 10 Newton/secant steps on derivative
    // d/dt [log Phi(-nc - c*t) + (df-1)*ln(t) - 0.5*t^2] ~ -(nc + c*t)*c + (df-1)/t - t = 0
    // => (1 + c^2) t^2 + (nc * c) t - (df - 1) = 0
    let a_q = 1.0 + c * c;
    let b_q = nc * c;
    let disc = b_q * b_q + 4.0 * a_q * (df - 1.0);
    let t_mode = ((-b_q + disc.sqrt()) / (2.0 * a_q)).clamp(0.0, t_hi);

    let lo = (t_mode - 10.0).max(0.0);
    let hi = (t_mode + 10.0).min(t_hi);
    let val = if t_mode > lo && t_mode < hi {
        let (v1, _) = quad_adaptive(integrand, lo, t_mode, 0.0, 1e-14, 64);
        let (v2, _) = quad_adaptive(integrand, t_mode, hi, 0.0, 1e-14, 64);
        v1 + v2
    } else {
        quad_adaptive(integrand, lo, hi, 0.0, 1e-14, 128).0
    };
    val.clamp(0.0, 1.0)
}

/// Computes the cumulative distribution function of the noncentral Student-$t$ distribution
/// with `df` degrees of freedom ($> 0$) and noncentrality parameter `nc`.
#[must_use]
pub fn nct_cdf(x: f64, df: f64, nc: f64) -> f64 {
    if x.is_nan() || df.is_nan() || nc.is_nan() || df <= 0.0 || !nc.is_finite() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 1.0;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    if nc == 0.0 {
        if x == 0.0 {
            return 0.5;
        }
        let x2 = x * x;
        if x2 <= df {
            let u = x2 / (df + x2);
            return if x < 0.0 {
                0.5 * betaincc(0.5, 0.5 * df, u)
            } else if u <= 1.5 / (0.5 * df + 2.5) {
                0.5 + 0.5 * betainc(0.5, 0.5 * df, u)
            } else {
                1.0 - 0.5 * betaincc(0.5, 0.5 * df, u)
            };
        }
        let z = df / (df + x2);
        let half_tail = 0.5 * betainc(0.5 * df, 0.5, z);
        return if x >= 0.0 { 1.0 - half_tail } else { half_tail };
    }
    if x == 0.0 {
        return norm_cdf(-nc);
    }

    let x2 = x * x;
    let y = x2 / (x2 + df);
    let lam = 0.5 * nc * nc;
    let split = lam / (lam + 0.5 * df);

    if x > 0.0 && nc > 0.0 {
        if y <= split {
            nct_cdf_q1_lower(x, df, nc)
        } else {
            1.0 - nct_cdf_q3_tail(-x, df, -nc)
        }
    } else if x < 0.0 && nc < 0.0 {
        if y >= split {
            nct_cdf_q3_tail(x, df, nc)
        } else {
            1.0 - nct_cdf_q1_lower(-x, df, -nc)
        }
    } else if x < 0.0 && nc > 0.0 {
        nct_cdf_q2(x, df, nc)
    } else {
        // Quadrant 4 (x > 0, nc < 0): P > 0.5 always; complement of Quadrant 2 has zero cancellation.
        1.0 - nct_cdf_q2(-x, df, -nc)
    }
}

/// Computes the cumulative distribution function of the noncentral $F$ distribution
/// with numerator degrees of freedom `df1` ($> 0$), denominator degrees of freedom `df2` ($> 0$),
/// and noncentrality parameter `nc` ($\ge 0$).
#[must_use]
pub fn ncf_cdf(x: f64, df1: f64, df2: f64, nc: f64) -> f64 {
    if x.is_nan()
        || df1.is_nan()
        || df2.is_nan()
        || nc.is_nan()
        || df1 <= 0.0
        || df2 <= 0.0
        || nc < 0.0
    {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return 1.0;
    }

    let a = 0.5 * df1;
    let b = 0.5 * df2;
    if nc == 0.0 {
        let mut r = (df1 / df2) * x;
        if r == 0.0 {
            r = df1 * (x / df2);
        }
        return if !r.is_finite() {
            let z = (df2 / x) / df1;
            if z > 0.0 && z.is_finite() {
                betaincc(b, a, z / (1.0 + z))
            } else {
                1.0
            }
        } else if r <= 1.0 {
            betainc(a, b, r / (1.0 + r))
        } else {
            betaincc(b, a, 1.0 / (1.0 + r))
        };
    }

    let num = df1 * x;
    let y = num / (num + df2);
    let om_y = df2 / (num + df2);

    let m = 0.5 * nc;
    // Saddlepoint mode k* of w_k * g_k: k^2 + (a - m*y)*k - m*y*(a + b - 1) = 0.
    let lin = a - m * y;
    let quad_c = m * y * (a + b - 1.0).max(0.0);
    let k_star = 0.5 * (-lin + (lin * lin + 4.0 * quad_c).sqrt());
    let k0 = k_star.floor().max(0.0) as u64;
    let k0_f = k0 as f64;

    let w0 = ln_poisson_pmf(k0_f, m).exp();
    let g0 = (ln_beta_prefactor(a + k0_f, b, y, om_y) - (a + k0_f).ln()).exp();

    if y <= (a + m) / (a + b + m) {
        // Compute CDF directly.
        let p0 = betainc(a + k0_f, b, y);
        let mut total = w0 * p0;

        // Backward: I_y(a + k, b) increases as k decreases (positive additions).
        let (mut w, mut p, mut g) = (w0, p0, g0);
        let mut prev_term = w0 * p0;
        let mut k = k0;
        while k > 0 {
            k -= 1;
            let kf = k as f64;
            g = g * (a + kf + 1.0) / (y * (a + b + kf));
            p += g;
            w *= (kf + 1.0) / m;
            let term = w * p;
            total += term;
            if term <= f64::EPSILON * total && term <= prev_term && (k0 - k) >= 2 {
                break;
            }
            prev_term = term;
        }

        // Forward: I_y decreases; anchor-guarded to bound cancellation to <= 1 bit.
        let (mut w, mut p, mut g) = (w0, p0, g0);
        let mut p_anchor = p0;
        let mut prev_term = w0 * p0;
        for step in 1..200_000u64 {
            let kf = (k0 + step) as f64;
            let mut p_next = p - g;
            if p_next <= 0.0 || p_next < 0.5 * p_anchor {
                p_next = betainc(a + kf, b, y);
                g = (ln_beta_prefactor(a + kf, b, y, om_y) - (a + kf).ln()).exp();
                p_anchor = p_next;
            } else {
                g *= y * (a + b + kf - 1.0) / (a + kf);
            }
            p = p_next;
            w *= m / kf;
            let term = w * p;
            total += term;
            if term <= f64::EPSILON * total && term <= prev_term && step >= 2 {
                break;
            }
            prev_term = term;
            if w == 0.0 {
                break;
            }
        }

        total.clamp(0.0, 1.0)
    } else {
        // Compute upper tail SF directly and return 1 - SF.
        let q0 = betaincc(a + k0_f, b, y);
        let mut total = w0 * q0;

        // Forward: I_{1-y}(b, a + k) increases with k (positive additions).
        let (mut w, mut q, mut g) = (w0, q0, g0);
        let mut prev_term = w0 * q0;
        for step in 1..200_000u64 {
            let kf = (k0 + step) as f64;
            q += g;
            g *= y * (a + b + kf - 1.0) / (a + kf);
            w *= m / kf;
            let term = w * q;
            total += term;
            if term <= f64::EPSILON * total && term <= prev_term && step >= 2 {
                break;
            }
            prev_term = term;
            if w == 0.0 {
                break;
            }
        }

        // Backward: SF decreases; anchor-guarded to bound cancellation to <= 1 bit.
        let (mut w, mut q, mut g) = (w0, q0, g0);
        let mut q_anchor = q0;
        let mut prev_term = w0 * q0;
        let mut k = k0;
        while k > 0 {
            k -= 1;
            let kf = k as f64;
            g = g * (a + kf + 1.0) / (y * (a + b + kf));
            let mut q_next = q - g;
            if q_next <= 0.0 || q_next < 0.5 * q_anchor {
                q_next = betaincc(a + kf, b, y);
                g = (ln_beta_prefactor(a + kf, b, y, om_y) - (a + kf).ln()).exp();
                q_anchor = q_next;
            }
            q = q_next;
            w *= (kf + 1.0) / m;
            let term = w * q;
            total += term;
            if term <= f64::EPSILON * total && term <= prev_term && (k0 - k) >= 2 {
                break;
            }
            prev_term = term;
            if w == 0.0 {
                break;
            }
        }

        (1.0 - total.clamp(0.0, 1.0)).clamp(0.0, 1.0)
    }
}

/// Evaluates $\frac{\Gamma(a_1)\Gamma(a_2)}{\Gamma(b_1)\Gamma(b_2)}$ in log-space with exact signs.
fn gamma_ratio_2_2(a1: f64, a2: f64, b1: f64, b2: f64) -> f64 {
    let (la1, sa1) = lgamma_sign(a1);
    let (la2, sa2) = lgamma_sign(a2);
    let (lb1, sb1) = lgamma_sign(b1);
    let (lb2, sb2) = lgamma_sign(b2);
    let sign = f64::from(sa1 * sa2 * sb1 * sb2);
    sign * (la1 + la2 - lb1 - lb2).exp()
}

/// Evaluates $_1F_1(-n; b; z) = M(-n, b, z)$ for non-negative integer $n$ via the stable
/// three-term generalized Laguerre recurrence:
/// $(b + k) M(-(k+1), b, z) = (b + 2k - z) M(-k, b, z) - k M(-(k-1), b, z)$.
fn hyp1f1_neg_int_a(n: u64, b: f64, z: f64) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let mut m_prev = 1.0;
    let mut m_curr = 1.0 - z / b;
    for k in 1..n {
        let kf = k as f64;
        let m_next = ((b + 2.0 * kf - z) * m_curr - kf * m_prev) / (b + kf);
        m_prev = m_curr;
        m_curr = m_next;
    }
    m_curr
}

/// Computes Kummer's confluent hypergeometric function $_1F_1(a; b; z) = M(a, b, z)$.
///
/// Uses the stable three-term generalized Laguerre recurrence for non-positive integer $a$,
/// Kummer's transformation for negative $z$ (including exact finite polynomials when
/// $b - a \in \mathbb{Z}_{\le 0}$), large-$|z|$ asymptotic expansions, and direct power series
/// for $z > 0$.
#[must_use]
pub fn hyp1f1(a: f64, b: f64, z: f64) -> f64 {
    if a.is_nan() || b.is_nan() || z.is_nan() {
        return f64::NAN;
    }
    let a_neg_int = a <= 0.0 && a.fract() == 0.0;
    let b_neg_int = b <= 0.0 && b.fract() == 0.0;
    if b_neg_int && !(a_neg_int && (a > b || (a == b && a < 0.0))) {
        return f64::NAN;
    }
    if z == 0.0 || a == 0.0 {
        return 1.0;
    }

    // Terminating generalized Laguerre polynomial when a = -n (non-positive integer).
    // Evaluated before `a == b` so `a == b == -n` (SciPy gh-11099) returns the exact
    // terminating polynomial sum_{k=0}^n z^k / k! rather than exp(z).
    if a_neg_int {
        let n = (-a) as u64;
        return hyp1f1_neg_int_a(n, b, z);
    }
    if a == b {
        return z.exp();
    }

    // Large negative z:
    // - When b - a = -m is a non-positive integer, Kummer's transformation gives the exact
    //   finite polynomial e^z M(-m, b, -z) without asymptotic truncation to 0.
    // - Otherwise use the large-(-z) asymptotic expansion (avoids 0 * inf in Kummer transform):
    //   1F1(a; b; z) ~ (Gamma(b) / Gamma(b - a)) * (-z)^(-a) * sum_k (a)_k (1 + a - b)_k / (k! (-z)^k)
    if z < -45.0 {
        let ba = b - a;
        if ba <= 0.0 && ba.fract() == 0.0 {
            let m = (-ba) as u64;
            let poly = hyp1f1_neg_int_a(m, b, -z);
            if poly == 0.0 {
                return 0.0;
            }
            if z < -700.0 {
                return (z + poly.abs().ln()).exp().copysign(poly);
            }
            return z.exp() * poly;
        }
        let neg_z = -z;
        let (lb, sb) = lgamma_sign(b);
        let (lba, sba) = lgamma_sign(ba);
        let mut sum = 1.0;
        let mut term = 1.0;
        let mut prev_abs = f64::INFINITY;
        for k in 1..60u32 {
            let kf = f64::from(k);
            let next = term * (a + kf - 1.0) * (1.0 + a - b + kf - 1.0) / (kf * neg_z);
            let next_abs = next.abs();
            if next_abs > prev_abs {
                break;
            }
            prev_abs = next_abs;
            term = next;
            sum += term;
            if next_abs <= f64::EPSILON * sum.abs() {
                break;
            }
        }
        let sign = f64::from(sb * sba);
        return sign * (lb - lba - a * neg_z.ln()).exp() * sum;
    }

    // Moderate negative z: Kummer's transformation turns z < 0 into -z > 0.
    if z < 0.0 {
        return z.exp() * hyp1f1(b - a, b, -z);
    }

    // Large positive z asymptotic expansion:
    // 1F1(a; b; z) ~ (Gamma(b) / Gamma(a)) * e^z * z^(a - b) * sum_k (b - a)_k (1 - a)_k / (k! z^k)
    if z > 60.0 {
        let (lb, sb) = lgamma_sign(b);
        let (la, sa) = lgamma_sign(a);
        let mut sum = 1.0;
        let mut term = 1.0;
        let mut prev_abs = f64::INFINITY;
        for k in 1..60u32 {
            let kf = f64::from(k);
            let next = term * (b - a + kf - 1.0) * (1.0 - a + kf - 1.0) / (kf * z);
            let next_abs = next.abs();
            if next_abs > prev_abs {
                break;
            }
            prev_abs = next_abs;
            term = next;
            sum += term;
            if next_abs <= f64::EPSILON * sum.abs() {
                break;
            }
        }
        let sign = f64::from(sb * sa);
        return sign * (lb - la + z + (a - b) * z.ln()).exp() * sum;
    }

    // Direct power series for 0 < z <= 60.
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..2_000u32 {
        let kf = f64::from(k);
        term *= (a + kf - 1.0) * z / ((b + kf - 1.0) * kf);
        sum += term;
        if term.abs() <= f64::EPSILON * sum.abs() && kf > z {
            break;
        }
        if !sum.is_finite() {
            return sum;
        }
    }
    sum
}

/// Direct Gauss power series for $_2F_1(a, b; c; z)$ returning `(sum, condition_number)`.
///
/// Delays early termination until `k` clears all negative-parameter sign flips and the
/// peak-ratio threshold where $|r_k| < 1$ permanently, preventing premature truncation
/// before a second hump when $a, b, c < 0$.
fn hyp2f1_series_cond(a: f64, b: f64, c: f64, z: f64, max_iter: u32) -> (f64, f64) {
    let az = z.abs();
    let k_pole = 0.0_f64.max(1.0 - a).max(1.0 - b).max(1.0 - c);
    let mut k_peak = 0.0_f64;
    if az < 1.0 {
        let qa = 1.0 - az;
        let qb = (c - 1.0) - (a + b - 2.0) * az;
        let qc = -(a - 1.0) * (b - 1.0) * az;
        let disc = qb * qb - 4.0 * qa * qc;
        if disc > 0.0 {
            k_peak = (-qb + disc.sqrt()) / (2.0 * qa);
        }
    }
    let k_min = (k_pole.max(k_peak).ceil().max(0.0) as u32).saturating_add(2);

    let mut sum = 1.0;
    let mut term = 1.0;
    let mut max_term = 1.0_f64;
    for k in 1..=max_iter {
        let kf = f64::from(k);
        let denom = (c + kf - 1.0) * kf;
        if denom == 0.0 {
            return (f64::NAN, f64::INFINITY);
        }
        term *= (a + kf - 1.0) * (b + kf - 1.0) * z / denom;
        let abs_t = term.abs();
        if abs_t > max_term {
            max_term = abs_t;
        }
        sum += term;
        if !sum.is_finite() {
            return (sum, f64::INFINITY);
        }
        if k >= k_min && abs_t <= f64::EPSILON * sum.abs() {
            break;
        }
    }
    let cond = max_term / sum.abs().max(1e-300);
    (sum, cond)
}

/// Direct Gauss power series for $_2F_1(a, b; c; z)$ (used when $|z| \le 0.5$ or fallback).
fn hyp2f1_series(a: f64, b: f64, c: f64, z: f64, max_iter: u32) -> f64 {
    hyp2f1_series_cond(a, b, c, z, max_iter).0
}

/// Evaluates $_2F_1(a, b; a + b + m; 1 - u)$ for integer $m \ge 0$ and $u = 1 - z \in (0, 0.5]$
/// using the exact Abramowitz & Stegun 15.3.10 / 15.3.11 logarithmic digamma formula.
fn hyp2f1_near_one_int_d(a: f64, b: f64, m: u64, u: f64) -> f64 {
    let mf = m as f64;
    let c = a + b + mf;

    // First finite sum (empty when m == 0).
    let s1 = if m > 0 {
        let mut poly = 1.0;
        let mut term = 1.0;
        for n in 1..m {
            let nf = n as f64;
            term *= (a + nf - 1.0) * (b + nf - 1.0) * u / ((1.0 - mf + nf - 1.0) * nf);
            poly += term;
        }
        let (lm, sm) = lgamma_sign(mf);
        let (lc, sc) = lgamma_sign(c);
        let (lam, sam) = lgamma_sign(a + mf);
        let (lbm, sbm) = lgamma_sign(b + mf);
        f64::from(sm * sc * sam * sbm) * (lm + lc - lam - lbm).exp() * poly
    } else {
        0.0
    };

    // Second infinite logarithmic sum (converges geometrically at rate u <= 0.5).
    let ln_u = u.ln();
    let mut s2 = 0.0;
    let mut t = (-lgamma(mf + 1.0)).exp();
    for n in 0..500u64 {
        let nf = n as f64;
        if n > 0 {
            t *= (a + mf + nf - 1.0) * (b + mf + nf - 1.0) * u / (nf * (nf + mf));
        }
        let bracket = ln_u - digamma(nf + 1.0) - digamma(nf + mf + 1.0)
            + digamma(a + nf + mf)
            + digamma(b + nf + mf);
        let add = t * bracket;
        s2 += add;
        if n > 2 && add.abs() <= f64::EPSILON * s2.abs() {
            break;
        }
    }

    let (lc, sc) = lgamma_sign(c);
    let (la, sa) = lgamma_sign(a);
    let (lb, sb) = lgamma_sign(b);
    let sign_m = if m.is_multiple_of(2) { -1.0 } else { 1.0 }; // -(-1)^m
    let pre2 = sign_m * f64::from(sc * sa * sb) * (lc - la - lb + mf * ln_u).exp();
    s1 + pre2 * s2
}

/// Evaluates $_2F_1(a, b; c; 1 - u)$ for $u = 1 - z \in (0, 0.5)$ via linear transformation
/// (A&S 15.3.6) with exact Euler reduction and digamma formula when $c - a - b$ is an integer.
fn hyp2f1_near_one(a: f64, b: f64, c: f64, u: f64) -> f64 {
    let a_neg_int = a <= 0.0 && a.fract() == 0.0;
    let b_neg_int = b <= 0.0 && b.fract() == 0.0;
    if a_neg_int || b_neg_int {
        let z = 1.0 - u;
        let n = if a_neg_int && b_neg_int {
            ((-a) as u64).min((-b) as u64)
        } else if a_neg_int {
            (-a) as u64
        } else {
            (-b) as u64
        };
        let mut sum = 1.0;
        let mut term = 1.0;
        for k in 1..=n {
            let kf = k as f64;
            term *= (a + kf - 1.0) * (b + kf - 1.0) * z / ((c + kf - 1.0) * kf);
            sum += term;
        }
        return sum;
    }

    let d = c - a - b;
    let d_round = d.round();
    let dist_int = (d - d_round).abs();

    if dist_int < 1e-12 {
        let m_signed = d_round as i64;
        if m_signed >= 0 {
            return hyp2f1_near_one_int_d(a, b, m_signed as u64, u);
        }
        // Euler transformation flips d = -m < 0 into +m > 0:
        // 2F1(a, b; c; 1 - u) = u^(c - a - b) * 2F1(c - a, c - b; c; 1 - u).
        return u.powf(d) * hyp2f1_near_one_int_d(c - a, c - b, (-m_signed) as u64, u);
    }

    if dist_int < 1e-4 && u > 0.05 {
        // Near-integer d at moderate z: direct series avoids gamma(d) - gamma(-d) cancellation.
        return hyp2f1_series(a, b, c, 1.0 - u, 4_000);
    }

    let f1 = hyp2f1_series(a, b, 1.0 - d, u, 500);
    let f2 = hyp2f1_series(c - a, c - b, 1.0 + d, u, 500);
    let c1 = gamma_ratio_2_2(c, d, c - a, c - b);
    let c2 = gamma_ratio_2_2(c, -d, a, b);
    c1 * f1 + u.powf(d) * c2 * f2
}

/// Computes the Gauss hypergeometric function $_2F_1(a, b; c; z)$ for real $z \le 1$.
///
/// Uses direct series for $|z| \le 0.5$, Pfaff's transformation for $z < -0.5$, and
/// Euler's $1 - z$ reflection (with exact logarithmic digamma handling at integer $c - a - b$)
/// for $0.5 < z < 1$.
#[must_use]
pub fn hyp2f1(a: f64, b: f64, c: f64, z: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() || z.is_nan() || z > 1.0 {
        return f64::NAN;
    }
    if z == 0.0 {
        return 1.0;
    }

    let a_neg_int = a <= 0.0 && a.fract() == 0.0;
    let b_neg_int = b <= 0.0 && b.fract() == 0.0;
    let c_neg_int = c <= 0.0 && c.fract() == 0.0;

    if c_neg_int && !((a_neg_int && a > c) || (b_neg_int && b > c)) {
        return f64::NAN;
    }
    if a == 0.0 || b == 0.0 {
        return 1.0;
    }

    // Terminating polynomial when a or b is a non-positive integer.
    if a_neg_int || b_neg_int {
        let n = if a_neg_int && b_neg_int {
            ((-a) as u64).min((-b) as u64)
        } else if a_neg_int {
            (-a) as u64
        } else {
            (-b) as u64
        };
        let mut sum = 1.0;
        let mut term = 1.0;
        for k in 1..=n {
            let kf = k as f64;
            term *= (a + kf - 1.0) * (b + kf - 1.0) * z / ((c + kf - 1.0) * kf);
            sum += term;
        }
        return sum;
    }

    // Gauss summation theorem at z = 1.
    if z == 1.0 {
        let d = c - a - b;
        if d > 0.0 {
            return gamma_ratio_2_2(c, d, c - a, c - b);
        }
        return f64::INFINITY;
    }

    if (-0.5..=0.5).contains(&z) {
        let (s1, c1) = hyp2f1_series_cond(a, b, c, z, 4_000);
        if c1 > 100.0 || !s1.is_finite() {
            let (s2, c2) = hyp2f1_series_cond(c - a, c - b, c, z, 4_000);
            let v2 = (1.0 - z).powf(c - a - b) * s2;
            if v2.is_finite() && (c2 < c1 || !s1.is_finite()) {
                return v2;
            }
        }
        return s1;
    }

    if z > 0.5 {
        return hyp2f1_near_one(a, b, c, 1.0 - z);
    }

    // z < -0.5: Pfaff transformation maps z -> w = z / (z - 1) in (1/3, 1),
    // with exact 1 - w = 1 / (1 - z) in (0, 2/3) avoiding catastrophic loss for large |z|.
    let om_z = 1.0 - z;
    if z >= -1.0 {
        let w = z / (z - 1.0);
        let (s1, c1) = hyp2f1_series_cond(a, c - b, c, w, 4_000);
        let v1 = om_z.powf(-a) * s1;
        if c1 > 100.0 || !v1.is_finite() {
            let (s2, c2) = hyp2f1_series_cond(b, c - a, c, w, 4_000);
            let v2 = om_z.powf(-b) * s2;
            if v2.is_finite() && (c2 < c1 || !v1.is_finite()) {
                return v2;
            }
        }
        v1
    } else {
        let u = 1.0 / om_z; // exact 1 - w in (0, 0.5)
        if a < 0.0 && b < 0.0 && b > a {
            om_z.powf(-b) * hyp2f1_near_one(b, c - a, c, u)
        } else {
            om_z.powf(-a) * hyp2f1_near_one(a, c - b, c, u)
        }
    }
}
