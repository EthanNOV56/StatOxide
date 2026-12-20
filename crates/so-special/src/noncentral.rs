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
    digamma, gammainc, gammaincc, lbeta, lgamma, lgamma_sign, ln_gamma_prefactor, ln_poisson_pmf,
};
use crate::numerics::{logaddexp, quad_adaptive};

/// Strictly non-negative Bregman deviance $z - \ln(1 + z)$ with cancellation-free Taylor series
/// for $|z| < 10^{-4}$.
#[inline]
fn bregman_deviance(z: f64, zp1: f64) -> f64 {
    if z.abs() < 1e-4 {
        z * z * (0.5 - z * (1.0 / 3.0 - z * (0.25 - z * (0.2 - z / 6.0))))
    } else {
        z - zp1.ln()
    }
}

/// Evaluates the saddlepoint log-density $\ln f_{\chi^2_{\nu}(\lambda)}(x)$ for large
/// $\nu + \lambda \ge 10^8$ and $x > 0$ in $O(1)$ flops without overflow or underflow.
fn nchisq_log_pdf_large_nc(x: f64, df: f64, nc: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let s = df.max(nc).max(x).max(1.0);
    let df_s = df / s;
    let nc_s = nc / s;
    let x_s = x / s;
    let disc_s = (df_s * df_s + 4.0 * nc_s * x_s).sqrt();
    let denom_u = df_s + disc_s;
    if denom_u <= 0.0 || !denom_u.is_finite() {
        return f64::NEG_INFINITY;
    }
    let dx = if nc >= df {
        (x - nc) - df
    } else {
        (x - df) - nc
    };
    let denom_d = 2.0 * nc_s + df_s + disc_s;
    let d = (2.0 * (dx / s)) / denom_d;
    let u = if d < -0.5 {
        (2.0 * x_s) / denom_u
    } else {
        1.0 + d
    };
    if u <= 0.0 || !u.is_finite() {
        return f64::NEG_INFINITY;
    }
    let half_w2 = 0.5 * nc * (d * d) + 0.5 * df * bregman_deviance(d, u);
    if !half_w2.is_finite() {
        return f64::NEG_INFINITY;
    }
    let sc = df.max(nc).max(1.0);
    let k2_sc = 2.0 * (df / sc) + 4.0 * (nc / sc) * u;
    if k2_sc <= 0.0 || !k2_sc.is_finite() {
        return f64::NEG_INFINITY;
    }
    -half_w2 - 0.5 * ((2.0 * std::f64::consts::PI).ln() + 2.0 * u.ln() + k2_sc.ln() + sc.ln())
}

/// Evaluates the noncentral $\chi^2$ pair `(cdf, sf)` for large noncentrality (`df + nc >= 1e8`)
/// via the exact quadratic Lugannani–Rice (1980) saddlepoint expansion in $O(1)$ flops.
fn nchisq_pair_large_nc(x: f64, df: f64, nc: f64) -> (f64, f64) {
    let s = df.max(nc).max(x).max(1.0);
    let df_s = df / s;
    let nc_s = nc / s;
    let x_s = x / s;
    let disc_s = (df_s * df_s + 4.0 * nc_s * x_s).sqrt();
    let denom_u = df_s + disc_s;
    if denom_u <= 0.0 || !denom_u.is_finite() {
        return (0.0, 1.0);
    }
    // Cancellation-free d = u - 1 solving nc * d^2 + (2*nc + df) * d = x - nc - df.
    let dx = if nc >= df {
        (x - nc) - df
    } else {
        (x - df) - nc
    };
    let denom_d = 2.0 * nc_s + df_s + disc_s;
    let d = (2.0 * (dx / s)) / denom_d;
    let u = if d < -0.5 {
        (2.0 * x_s) / denom_u
    } else {
        1.0 + d
    };
    if u <= 0.0 || !u.is_finite() {
        return (0.0, 1.0);
    }

    // Strictly non-negative deviance: 0.5 * w^2 = 0.5 * nc * d^2 + 0.5 * df * (d - ln u).
    let d_minus_lnu = if d.abs() < 1e-4 {
        d * d * (0.5 - d * (1.0 / 3.0 - d * (0.25 - d * (0.2 - d / 6.0))))
    } else {
        d - u.ln()
    };
    let half_w2 = 0.5 * nc * (d * d) + 0.5 * df * d_minus_lnu;
    if !half_w2.is_finite() || half_w2 > 1000.0 {
        return if d < 0.0 { (0.0, 1.0) } else { (1.0, 0.0) };
    }
    let w = (2.0 * half_w2).max(0.0).sqrt().copysign(d);

    let sc = df.max(nc).max(1.0);
    let df_sc = df / sc;
    let nc_sc = nc / sc;
    let k2_sc = 2.0 * df_sc + 4.0 * nc_sc * u;
    let sqrt_sc = sc.sqrt();
    let v = 0.5 * d * (k2_sc.sqrt() * sqrt_sc);

    let ln_phi_w = -0.5 * w * w - 0.5 * (2.0 * std::f64::consts::PI).ln();
    let phi_w = ln_phi_w.exp();
    let delta = if w.abs() < 1e-4 {
        let k3 = (8.0 * df_sc + 24.0 * nc_sc * u) / (k2_sc * k2_sc.sqrt() * sqrt_sc);
        let k4 = (48.0 * df_sc + 192.0 * nc_sc * u) / (k2_sc * k2_sc * sc);
        phi_w * (k3 / 6.0 + (k3 * k3 - k4) / 24.0 * v)
    } else {
        phi_w * (1.0 / w - 1.0 / v)
    };

    if w <= 0.0 {
        let cdf = (log_ndtr(w).exp() + delta).clamp(0.0, 1.0);
        (cdf, (1.0 - cdf).clamp(0.0, 1.0))
    } else {
        let sf = (log_ndtr(-w).exp() - delta).clamp(0.0, 1.0);
        ((1.0 - sf).clamp(0.0, 1.0), sf)
    }
}

/// Evaluates the noncentral $\chi^2$ pair `(cdf, sf)` simultaneously via saddlepoint-centered
/// bidirectional Poisson-Gamma expansion (or Lugannani–Rice saddlepoint for `nc >= 1e8`).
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
    if df + nc >= 1e8 {
        return nchisq_pair_large_nc(x, df, nc);
    }
    // Exact Chernoff/Markov binary64 underflow guard (df < 1e8, nc < 1e8):
    // E[exp(X / 3)] = 3^(df/2) * exp(nc) => P(X >= x) <= exp(0.5*ln(3)*df + nc - x/3) < e^-750.
    if x > 1.65 * df + 3.0 * nc + 2300.0 {
        return (1.0, 0.0);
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

/// Overflow-safe and cancellation-free `(y, 1 - y)` for noncentral Student-$t$
/// where $y = x^2 / (x^2 + \nu)$ and $1 - y = \nu / (x^2 + \nu)$.
#[inline]
fn nct_y_pair(x_abs: f64, df: f64) -> (f64, f64) {
    let t = x_abs / df.sqrt();
    if !t.is_finite() {
        return (1.0, 0.0);
    }
    let r = t * t;
    if !r.is_finite() {
        let inv_t = df.sqrt() / x_abs;
        let om_y = inv_t * inv_t;
        (1.0, om_y)
    } else if r <= 1.0 {
        (r / (1.0 + r), 1.0 / (1.0 + r))
    } else {
        let inv_r = 1.0 / r;
        (1.0 / (1.0 + inv_r), inv_r / (1.0 + inv_r))
    }
}

/// Overflow-safe and cancellation-free `(y, 1 - y)` for noncentral $F$
/// where $y = (d_1 x) / (d_1 x + d_2)$ and $1 - y = d_2 / (d_1 x + d_2)$.
#[inline]
fn ncf_y_pair(x: f64, df1: f64, df2: f64) -> (f64, f64) {
    let mut r = (df1 / df2) * x;
    if r == 0.0 {
        r = df1 * (x / df2);
    }
    if !r.is_finite() {
        let z = (df2 / x) / df1;
        if z > 0.0 && z.is_finite() {
            (1.0 / (1.0 + z), z / (1.0 + z))
        } else {
            (1.0, 0.0)
        }
    } else if r <= 1.0 {
        (r / (1.0 + r), 1.0 / (1.0 + r))
    } else {
        let inv_r = 1.0 / r;
        (1.0 / (1.0 + inv_r), inv_r / (1.0 + inv_r))
    }
}

/// Evaluates the noncentral Student-$t$ CDF in Quadrant 1 ($x > 0, \text{nc} > 0$)
/// for $y \le \lambda / (\lambda + b)$ using a saddlepoint-centered all-positive
/// Benton-Krishnamoorthy Poisson-Beta mixture.
fn nct_cdf_q1_lower(x: f64, df: f64, nc: f64) -> f64 {
    let (y, om_y) = nct_y_pair(x, df);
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
    let (y, om_y) = nct_y_pair(xa, df);
    if om_y == 0.0 {
        return 0.0;
    }
    let b = 0.5 * df;
    let lam = 0.5 * na * na;
    let ly = lam * y;
    let j_star = 0.5 * (ly + (ly * ly + 4.0 * ly * b).sqrt());
    let k0 = j_star.floor().max(0.0) as u64;
    let k0_f = k0 as f64;

    let p0 = ln_poisson_pmf(k0_f, lam).exp();
    let q0 = ln_poisson_pmf(k0_f + 0.5, lam).exp();

    let mut ib_p = betainc(b, k0_f + 0.5, om_y);
    let mut ib_q = betainc(b, k0_f + 1.0, om_y);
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
            bp_next = betainc(b, jf + 0.5, om_y);
            g_p = (ln_beta_prefactor(jf + 0.5, b, y, om_y) - (jf + 0.5).ln()).exp();
            bp_anchor = bp_next;
        }
        let mut bq_next = ib_q - g_q;
        if bq_next <= 0.0 || bq_next < 0.5 * bq_anchor {
            bq_next = betainc(b, jf + 1.0, om_y);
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

    // Approximate mode of log integrand solving (1 + c^2) t^2 + (nc * c) t - (df - 1) = 0
    // scaled by c^2 when c > 1 so c * c never overflows at |x| >= 1e154.
    let t_mode = if c > 1.0 {
        let inv_c = 1.0 / c;
        let inv_c2 = inv_c * inv_c;
        let a_q = inv_c2 + 1.0;
        let b_q = nc * inv_c;
        let disc = b_q * b_q + 4.0 * a_q * (df - 1.0) * inv_c2;
        ((-b_q + disc.sqrt()) / (2.0 * a_q)).clamp(0.0, t_hi)
    } else {
        let a_q = 1.0 + c * c;
        let b_q = nc * c;
        let disc = b_q * b_q + 4.0 * a_q * (df - 1.0);
        ((-b_q + disc.sqrt()) / (2.0 * a_q)).clamp(0.0, t_hi)
    };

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
    if df == f64::INFINITY {
        return norm_cdf(x - nc);
    }
    if nc == 0.0 {
        if x == 0.0 {
            return 0.5;
        }
        let (u, z) = nct_y_pair(x.abs(), df);
        if u <= 0.5 {
            return if x < 0.0 {
                0.5 * betaincc(0.5, 0.5 * df, u)
            } else if u <= 1.5 / (0.5 * df + 2.5) {
                0.5 + 0.5 * betainc(0.5, 0.5 * df, u)
            } else {
                1.0 - 0.5 * betaincc(0.5, 0.5 * df, u)
            };
        }
        let half_tail = 0.5 * betainc(0.5 * df, 0.5, z);
        return if x >= 0.0 { 1.0 - half_tail } else { half_tail };
    }
    if x == 0.0 {
        return norm_cdf(-nc);
    }

    let (y, _om_y) = nct_y_pair(x.abs(), df);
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

/// Computes the cumulative distribution function of the central Student-$t$ distribution
/// with `df` degrees of freedom ($> 0$).
///
/// Equivalent to [`nct_cdf`]`(t, df, 0.0)`, returning [`norm_cdf`]`(t)`
/// when `df == f64::INFINITY`.
#[inline]
#[must_use]
pub fn student_t_cdf(t: f64, df: f64) -> f64 {
    nct_cdf(t, df, 0.0)
}

/// Evaluates the noncentral $F$ `(cdf, sf)` pair simultaneously without upper-tail
/// cancellation or `df1 * x` overflow.
fn ncf_pair(x: f64, df1: f64, df2: f64, nc: f64) -> (f64, f64) {
    if x.is_nan()
        || df1.is_nan()
        || df2.is_nan()
        || nc.is_nan()
        || df1 <= 0.0
        || df2 <= 0.0
        || nc < 0.0
    {
        return (f64::NAN, f64::NAN);
    }
    if x <= 0.0 {
        return (0.0, 1.0);
    }
    if x.is_infinite() {
        return (1.0, 0.0);
    }

    if nc > 0.0 && df1 + nc >= 1e8 {
        return ncf_pair_large_nc(x, df1, df2, nc);
    }

    let a = 0.5 * df1;
    let b = 0.5 * df2;
    let (y, om_y) = ncf_y_pair(x, df1, df2);
    if om_y == 0.0 {
        return (1.0, 0.0);
    }
    if y == 0.0 {
        return (0.0, 1.0);
    }

    if nc == 0.0 {
        return if y <= 0.5 {
            (betainc(a, b, y), betaincc(a, b, y))
        } else {
            (betaincc(b, a, om_y), betainc(b, a, om_y))
        };
    }

    let m = 0.5 * nc;
    // Saddlepoint mode k* of w_k * g_k: k^2 + (a - m*y)*k - m*y*(a + b - 1) = 0.
    let lin = a - m * y;
    let quad_c = m * y * (a + b - 1.0).max(0.0);
    let k_star = 0.5 * (-lin + (lin * lin + 4.0 * quad_c).sqrt());
    let k0 = k_star.floor().max(0.0) as u64;
    let k0_f = k0 as f64;

    let w0 = ln_poisson_pmf(k0_f, m).exp();
    let g0 = (ln_beta_prefactor(a + k0_f, b, y, om_y) - (a + k0_f).ln()).exp();

    if (a + m) * om_y >= b * y {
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

        let cdf = total.clamp(0.0, 1.0);
        (cdf, (1.0 - cdf).clamp(0.0, 1.0))
    } else {
        // Compute upper tail SF directly via I_{1-y}(b, a + k) using exact om_y.
        let q0 = betainc(b, a + k0_f, om_y);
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
                q_next = betainc(b, a + kf, om_y);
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

        let sf = total.clamp(0.0, 1.0);
        ((1.0 - sf).clamp(0.0, 1.0), sf)
    }
}

/// Joint Bregman-deviance saddlepoint quantities for $W = U - \frac{\nu_1 x}{\nu_2} V$
/// where $U \sim \chi^2_{\nu_1}(\lambda)$ and $V \sim \chi^2_{\nu_2}$ (overflow-free across `f64`).
struct NcfJointSaddle {
    d: f64,
    half_w2: f64,
    ru: f64,
    k2_s: f64,
    m_root: f64,
    ln_m_root: f64,
    r1: f64,
    r2: f64,
    r3: f64,
}

fn ncf_joint_saddle(x: f64, df1: f64, df2: f64, nc: f64) -> Option<NcfJointSaddle> {
    let (y, om_y) = ncf_y_pair(x, df1, df2);
    if om_y == 0.0 || y == 0.0 {
        return None;
    }
    let sc = nc.max(df1).max(df2).max(1.0);
    let (nc_s, df1_s, df2_s) = (nc / sc, df1 / sc, df2 / sc);
    let rhs_s = df2_s * y - (nc_s + df1_s) * om_y;
    let b_lin_s = nc_s * y + df1_s;
    let disc_s = (b_lin_s * b_lin_s + 4.0 * nc_s * (df2_s * y)).sqrt();
    let delta = (2.0 * (df2_s * y)) / (b_lin_s + disc_s);
    let d = (2.0 * rhs_s) / (nc_s + df1_s + nc_s * om_y + disc_s);
    let u = if d < -0.5 { y + delta } else { 1.0 + d };
    if u <= 0.0 || delta <= 0.0 || !u.is_finite() || !delta.is_finite() {
        return None;
    }
    let d_v = -(y * d) / delta;
    let q_v = 1.0 + d_v;
    if q_v <= 0.0 || !q_v.is_finite() {
        return None;
    }
    let half_w2 = 0.5 * nc * (d * d)
        + 0.5 * df1 * bregman_deviance(d, u)
        + 0.5 * df2 * bregman_deviance(d_v, q_v);
    let ru = y / delta;
    let a1 = df1.sqrt();
    let a2 = nc.sqrt() * u.sqrt();
    let a3 = df2.sqrt() * ru;
    let (k2_s, m_root, ln_m_root, r1, r2, r3) = if a3.is_finite() {
        let mr = a1.max(a2).max(a3).max(1.0);
        let r1 = a1 / mr;
        let r2 = a2 / mr;
        let r3 = a3 / mr;
        let k2 = 2.0 * r1 * r1 + 4.0 * r2 * r2 + 2.0 * r3 * r3;
        (k2, mr, mr.ln(), r1, r2, r3)
    } else {
        let ln_a3 = 0.5 * df2.ln() + ru.ln();
        (2.0, f64::INFINITY, ln_a3, 0.0, 0.0, 1.0)
    };
    Some(NcfJointSaddle {
        d,
        half_w2,
        ru,
        k2_s,
        m_root,
        ln_m_root,
        r1,
        r2,
        r3,
    })
}

/// Evaluates the noncentral $F$ pair `(cdf, sf)` for large numerator parameters (`df1 + nc >= 1e8`,
/// `nc > 0`) across three scale-separated regimes:
/// 1. `df1 + nc <= df2 * 1e-15`: denominator converges to 1 within `< 0.5 ULP` -> `nchisq_pair_large_nc`.
/// 2. `df2 >= 1e12`: 20-flop closed-form joint Bregman-deviance Lugannani–Rice saddlepoint.
/// 3. `df2 < 1e12`: strictly non-negative window-split $\operatorname{Gamma}(\nu_2/2, 1)$ integral.
fn ncf_pair_large_nc(x: f64, df1: f64, df2: f64, nc: f64) -> (f64, f64) {
    // Regime 1: V / df2 = 1 + O_p(df2^-0.5) perturbs CDF by < 0.5 ULP.
    if df1 + nc <= df2 * 1e-15 {
        let u_thresh = df1 * x;
        return if u_thresh.is_finite() {
            nchisq_pair_large_nc(u_thresh, df1, nc)
        } else {
            (1.0, 0.0)
        };
    }

    // Regime 2: Both df1 + nc >= 1e8 and df2 >= 1e12 -> closed-form joint Lugannani–Rice.
    if df2 >= 1e12 {
        let (y, om_y) = ncf_y_pair(x, df1, df2);
        if om_y == 0.0 {
            return (1.0, 0.0);
        }
        if y == 0.0 {
            return (0.0, 1.0);
        }
        let Some(sp) = ncf_joint_saddle(x, df1, df2, nc) else {
            return if df2 * y < (nc + df1) * om_y {
                (0.0, 1.0)
            } else {
                (1.0, 0.0)
            };
        };
        if !sp.half_w2.is_finite() || sp.half_w2 > 1000.0 {
            return if sp.d < 0.0 { (0.0, 1.0) } else { (1.0, 0.0) };
        }
        let w = (2.0 * sp.half_w2).max(0.0).sqrt().copysign(sp.d);
        let v = 0.5 * sp.d * (sp.k2_s.sqrt() * sp.m_root);
        let phi_w = (-0.5 * w * w - 0.5 * (2.0 * std::f64::consts::PI).ln()).exp();
        let delta_lr = if w.abs() < 1e-4 {
            let k3_num = (8.0 * sp.r1 * sp.r1 + 24.0 * sp.r2 * sp.r2) / sp.m_root
                - (8.0 * sp.r3 * sp.r3 * sp.r3) / df2.sqrt();
            let k3 = k3_num / (sp.k2_s * sp.k2_s.sqrt());
            phi_w * (k3 / 6.0)
        } else {
            phi_w * (1.0 / w - 1.0 / v)
        };
        return if w <= 0.0 {
            let cdf = (log_ndtr(w).exp() + delta_lr).clamp(0.0, 1.0);
            (cdf, (1.0 - cdf).clamp(0.0, 1.0))
        } else {
            let sf = (log_ndtr(-w).exp() - delta_lr).clamp(0.0, 1.0);
            ((1.0 - sf).clamp(0.0, 1.0), sf)
        };
    }

    // Regime 3: df2 < 1e12 -> window-split Gamma(b, 1) conditioning integral (b < 5e11 << 2^53).
    let b = 0.5 * df2;
    let sc = df1.max(nc).max(1.0);
    let mu_u = df1 + nc;
    let sigma_u = (2.0 * (df1 / sc) + 4.0 * (nc / sc)).sqrt() * sc.sqrt();
    let ln_scale_u = (2.0 * df1).ln() + x.ln() - df2.ln();

    // Direct overflow-ordered scale_u = (2 * df1 * x) / df2 preserves full 53-bit precision
    // (avoiding ~40-ULP ln/exp drift when df2 is large), falling back to log-space only on
    // overflow/underflow.
    let num = 2.0 * df1 * x;
    let r12 = df1 / df2;
    let scale_u = if num.is_finite() && num > 0.0 {
        num / df2
    } else if r12.is_finite() && r12 > 0.0 {
        2.0 * r12 * x
    } else {
        2.0 * df1 * (x / df2)
    };
    let map_u_to_y = |u: f64| -> f64 {
        if u <= 0.0 {
            return 0.0;
        }
        if scale_u.is_finite() && scale_u > 0.0 {
            let y_dir = u / scale_u;
            if y_dir.is_finite() && y_dir > 0.0 {
                return y_dir;
            }
        }
        (u.ln() - ln_scale_u).exp()
    };

    let u_lo = (mu_u - 14.0 * sigma_u).max(0.0);
    let u_hi = mu_u + 14.0 * sigma_u;
    let y_mid = map_u_to_y(mu_u);
    let y_lo = map_u_to_y(u_lo);
    let y_hi = map_u_to_y(u_hi);

    if y_hi == 0.0 {
        return (1.0, 0.0);
    }
    if !y_lo.is_finite() {
        return (0.0, 1.0);
    }

    let gamma_pdf = |y: f64| -> f64 {
        if y <= 0.0 {
            0.0
        } else {
            (ln_gamma_prefactor(b, y) - y.ln()).exp()
        }
    };
    let eval_u = |y: f64| -> f64 {
        if scale_u.is_finite() && scale_u > 0.0 {
            let u_dir = scale_u * y;
            if u_dir.is_finite() && u_dir > 0.0 {
                return u_dir;
            }
        }
        (ln_scale_u + y.ln()).exp()
    };

    // Intersect [y_lo, y_hi] with the 14-sigma Gamma(b, 1) support window so quad_adaptive
    // never misses a narrow Gamma spike when b = df2/2 >> nc.
    let g_lo = (b - 14.0 * b.sqrt() - 20.0).max(0.0);
    let g_hi = b + 14.0 * b.sqrt() + 200.0;
    let int_lo = y_lo.max(g_lo);
    let int_hi = y_hi.min(g_hi);

    if y_mid >= b {
        let tail_hi = if y_hi.is_finite() {
            gammaincc(b, y_hi)
        } else {
            0.0
        };
        if y_lo > 0.0 && gammaincc(b, y_lo) == 0.0 {
            return (0.0, 1.0);
        }
        let (mid, _) = if int_lo < int_hi {
            quad_adaptive(
                |y| {
                    let g = gamma_pdf(y);
                    if g == 0.0 {
                        0.0
                    } else {
                        g * nchisq_pair_large_nc(eval_u(y), df1, nc).0
                    }
                },
                int_lo,
                int_hi,
                0.0,
                1e-13,
                32,
            )
        } else {
            (0.0, 0.0)
        };
        let cdf = (tail_hi + mid).clamp(0.0, 1.0);
        (cdf, (1.0 - cdf).clamp(0.0, 1.0))
    } else {
        let tail_lo = if y_lo > 0.0 { gammainc(b, y_lo) } else { 0.0 };
        if y_hi.is_finite() && gammainc(b, y_hi) == 0.0 {
            return (1.0, 0.0);
        }
        let (mid, _) = if int_lo < int_hi {
            quad_adaptive(
                |y| {
                    let g = gamma_pdf(y);
                    if g == 0.0 {
                        0.0
                    } else {
                        g * nchisq_pair_large_nc(eval_u(y), df1, nc).1
                    }
                },
                int_lo,
                int_hi,
                0.0,
                1e-13,
                32,
            )
        } else {
            (0.0, 0.0)
        };
        let sf = (tail_lo + mid).clamp(0.0, 1.0);
        ((1.0 - sf).clamp(0.0, 1.0), sf)
    }
}

/// Evaluates the noncentral $F$ log-PDF for large numerator parameters (`df1 + nc >= 1e8`, `nc > 0`)
/// matching the three scale-separated regimes of [`ncf_pair_large_nc`].
fn ncf_log_pdf_large_nc(x: f64, df1: f64, df2: f64, nc: f64) -> f64 {
    // Regime 1: V / df2 -> 1 within < 0.5 ULP -> noncentral chi-squared saddlepoint density.
    if df1 + nc <= df2 * 1e-15 {
        let u_thresh = df1 * x;
        return if u_thresh.is_finite() {
            df1.ln() + nchisq_log_pdf_large_nc(u_thresh, df1, nc)
        } else {
            f64::NEG_INFINITY
        };
    }

    // Helper for the closed-form Geary–Daniels joint saddlepoint log-density.
    let joint_saddle_log_pdf = || -> f64 {
        let Some(sp) = ncf_joint_saddle(x, df1, df2, nc) else {
            return f64::NEG_INFINITY;
        };
        if !sp.half_w2.is_finite() || sp.ru <= 0.0 || !sp.ru.is_finite() {
            return f64::NEG_INFINITY;
        }
        df2.ln() + sp.ru.ln()
            - x.ln()
            - 0.5 * ((2.0 * std::f64::consts::PI).ln() + sp.k2_s.ln())
            - sp.ln_m_root
            - sp.half_w2
    };

    // Regime 2: df2 >= 1e12 -> closed-form Geary–Daniels ratio saddlepoint log-density.
    if df2 >= 1e12 {
        return joint_saddle_log_pdf();
    }

    // Regime 3: df2 < 1e12 -> peak-shifted 1D Gamma(b, 1) conditioning quadrature.
    let b = 0.5 * df2;
    let sc = df1.max(nc).max(1.0);
    let mu_u = df1 + nc;
    let sigma_u = (2.0 * (df1 / sc) + 4.0 * (nc / sc)).sqrt() * sc.sqrt();
    let ln_scale_u = (2.0 * df1).ln() + x.ln() - df2.ln();
    let ln_two_r12 = (2.0 * df1).ln() - df2.ln();

    let num = 2.0 * df1 * x;
    let r12 = df1 / df2;
    let scale_u = if num.is_finite() && num > 0.0 {
        num / df2
    } else if r12.is_finite() && r12 > 0.0 {
        2.0 * r12 * x
    } else {
        2.0 * df1 * (x / df2)
    };
    let map_u_to_y = |u: f64| -> f64 {
        if u <= 0.0 {
            return 0.0;
        }
        if scale_u.is_finite() && scale_u > 0.0 {
            let y_dir = u / scale_u;
            if y_dir.is_finite() && y_dir > 0.0 {
                return y_dir;
            }
        }
        (u.ln() - ln_scale_u).exp()
    };
    let eval_u = |y: f64| -> f64 {
        if scale_u.is_finite() && scale_u > 0.0 {
            let u_dir = scale_u * y;
            if u_dir.is_finite() && u_dir > 0.0 {
                return u_dir;
            }
        }
        (ln_scale_u + y.ln()).exp()
    };

    let u_lo = (mu_u - 14.0 * sigma_u).max(0.0);
    let u_hi = mu_u + 14.0 * sigma_u;
    let y_mid = map_u_to_y(mu_u);
    let y_lo = map_u_to_y(u_lo);
    let y_hi = map_u_to_y(u_hi);

    if y_hi == 0.0 || !y_lo.is_finite() {
        return joint_saddle_log_pdf();
    }

    let g_lo = (b - 14.0 * b.sqrt() - 20.0).max(0.0);
    let g_hi = b + 14.0 * b.sqrt() + 200.0;
    let int_lo = y_lo.max(g_lo);
    let int_hi = y_hi.min(g_hi);

    // For points outside the 14-sigma Gamma x Chi2 overlap, use narrow [y_lo, y_hi] if well-resolved
    // or fall back directly to the closed-form joint saddlepoint log-density.
    let (a_int, b_int) = if int_lo < int_hi {
        (int_lo, int_hi)
    } else if y_lo < y_hi && y_hi.is_finite() && (y_hi - y_lo) <= 10.0 * (b.sqrt() + 1.0) {
        (y_lo, y_hi)
    } else {
        return joint_saddle_log_pdf();
    };

    let log_integrand = |y: f64| -> f64 {
        if y <= 0.0 {
            return f64::NEG_INFINITY;
        }
        ln_gamma_prefactor(b, y) + ln_two_r12 + nchisq_log_pdf_large_nc(eval_u(y), df1, nc)
    };

    let y_c = y_mid.clamp(a_int, b_int);
    let m_peak = [a_int, 0.5 * (a_int + y_c), y_c, 0.5 * (y_c + b_int), b_int]
        .into_iter()
        .map(log_integrand)
        .fold(f64::NEG_INFINITY, f64::max);

    if !m_peak.is_finite() {
        return joint_saddle_log_pdf();
    }

    let (integral, _) = quad_adaptive(
        |y| {
            let lv = log_integrand(y);
            if lv.is_finite() {
                (lv - m_peak).exp()
            } else {
                0.0
            }
        },
        a_int,
        b_int,
        0.0,
        1e-12,
        32,
    );
    if integral > 0.0 && integral.is_finite() {
        m_peak + integral.ln()
    } else {
        joint_saddle_log_pdf()
    }
}

/// Computes the log-density $\ln f(x; \nu_1, \nu_2, \lambda)$ of the noncentral $F$ distribution
/// cancellation-free across interior, large-parameter, and extreme-tail regimes.
#[must_use]
pub fn ncf_log_pdf(x: f64, df1: f64, df2: f64, nc: f64) -> f64 {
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
    if x < 0.0 || x.is_infinite() {
        return f64::NEG_INFINITY;
    }
    let a = 0.5 * df1;
    let b = 0.5 * df2;
    if x == 0.0 {
        return if a < 1.0 {
            f64::INFINITY
        } else if a == 1.0 {
            (df1 / df2).ln() - 0.5 * nc - lbeta(a, b)
        } else {
            f64::NEG_INFINITY
        };
    }

    if nc == 0.0 {
        let (y, om_y) = ncf_y_pair(x, df1, df2);
        return if y > 0.0 && om_y > 0.0 {
            ln_beta_prefactor(a, b, y, om_y) - x.ln()
        } else {
            a * df1.ln() + b * df2.ln() + (a - 1.0) * x.ln()
                - (a + b) * logaddexp(df1.ln() + x.ln(), df2.ln())
                - lbeta(a, b)
        };
    }

    if df1 + nc >= 1e8 {
        return ncf_log_pdf_large_nc(x, df1, df2, nc);
    }

    let (y, om_y) = ncf_y_pair(x, df1, df2);
    let m = 0.5 * nc;
    let ln_x = x.ln();

    // Exact cancellation-free log-term using (df1/df2) * (1-y) / y == 1/x:
    // ln_term(j) = ln_poisson_pmf(j, m) + ln_beta_prefactor(a + j, b, y, om_y) - ln(x).
    let (ln_y_fb, ln_om_y_fb) = if y == 0.0 || om_y == 0.0 {
        let l1 = df1.ln() + ln_x;
        let l2 = df2.ln();
        let lsum = logaddexp(l1, l2);
        (l1 - lsum, l2 - lsum)
    } else {
        (0.0, 0.0)
    };
    let ln_term = |j: u64| -> f64 {
        let jf = j as f64;
        let lp = ln_poisson_pmf(jf, m);
        if y > 0.0 && om_y > 0.0 {
            lp + ln_beta_prefactor(a + jf, b, y, om_y) - ln_x
        } else {
            lp + (df1 / df2).ln() + (a + jf - 1.0) * ln_y_fb + (b + 1.0) * ln_om_y_fb
                - lbeta(a + jf, b)
        }
    };

    // Mode j* solving (j + 1)(a + j) = m * y * (a + b + j).
    let lin = a - m * y;
    let quad_c = m * y * (a + b);
    let j_star = (0.5 * (-lin + (lin * lin + 4.0 * quad_c).sqrt()))
        .floor()
        .max(0.0) as u64;

    let peak = ln_term(j_star);
    if !peak.is_finite() {
        return f64::NEG_INFINITY;
    }
    if y == 0.0 {
        return peak;
    }

    let mut sum = 1.0_f64;
    let mut ratio = 1.0_f64;
    let mut j = j_star;
    while j > 0 {
        let jf = j as f64;
        j -= 1;
        ratio *= (jf / m) * ((a + jf - 1.0) / (a + b + jf - 1.0)) / y;
        sum += ratio;
        if ratio <= f64::EPSILON * sum {
            break;
        }
    }
    let mut ratio = 1.0_f64;
    for step in 0..200_000u64 {
        let jf = (j_star + step) as f64;
        ratio *= (m / (jf + 1.0)) * ((a + b + jf) / (a + jf)) * y;
        sum += ratio;
        if ratio <= f64::EPSILON * sum {
            break;
        }
    }
    peak + sum.ln()
}

/// Computes the cumulative distribution function of the noncentral $F$ distribution
/// with numerator degrees of freedom `df1` ($> 0$), denominator degrees of freedom `df2` ($> 0$),
/// and noncentrality parameter `nc` ($\ge 0$).
#[must_use]
pub fn ncf_cdf(x: f64, df1: f64, df2: f64, nc: f64) -> f64 {
    ncf_pair(x, df1, df2, nc).0
}

/// Computes the survival function $1 - F(x)$ of the noncentral $F$ distribution
/// directly without upper-tail cancellation or `df1 * x` overflow.
#[must_use]
pub fn ncf_sf(x: f64, df1: f64, df2: f64, nc: f64) -> f64 {
    ncf_pair(x, df1, df2, nc).1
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
