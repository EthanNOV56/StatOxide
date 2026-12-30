//! Univariate continuous probability distributions with tail-accurate CDF/SF/PPF/ISF,
//! analytical moments, differential entropy, and deterministic [`SoRng`] sampling.
//!
//! Includes 33 continuous families spanning core location-scale models, sampling and
//! noncentral test distributions, financial/volatility innovations (`SkewNormal`,
//! `HansenSkewT`, `GeneralizedError`), survival/reliability distributions (`Weibull`,
//! `LogLogistic`, `InverseGaussian`, `Gompertz`, `GeneralizedGamma`, `Rayleigh`),
//! extreme value theory (`Gumbel`, `GeneralizedExtremeValue`, `GeneralizedPareto`,
//! `Pareto`), and circular statistics (`VonMises`).

use std::f64::consts::{E, EULER_GAMMA, FRAC_1_SQRT_2, FRAC_2_PI, LN_2, PI, SQRT_2};

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_non_negative, validate_positive};
use so_special::{
    bessel_i0e, bessel_i1e, bessel_ive, betainc, betaincc, betainccinv, betaincinv, digamma, erf,
    erfc, erfcinv, erfcx, erfinv, expit, gammainc, gammaincc, gammainccinv, gammaincinv,
    gauss_legendre_nodes_weights, lbeta, lgamma, log_ndtr, log_norm_sf, log1mexp, logaddexp, logit,
    logsubexp, ncf_cdf, ncf_log_pdf, ncf_sf, nchisq_cdf, nchisq_sf, nct_cdf, norm_cdf, norm_isf,
    norm_ppf, norm_sf, owens_t, quad_adaptive, softplus, tgamma,
};

use crate::traits::ContinuousDist;

/// Exact $\frac{1}{2}\ln(2\pi)$.
pub(crate) const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// Apéry's constant $\zeta(3) \approx 1.2020569031595942$.
const APERY_ZETA3: f64 = 1.202_056_903_159_594_2;

/// Exact Gumbel skewness $12 \sqrt{6}\,\zeta(3) / \pi^3$.
const GUMBEL_SKEWNESS: f64 = 1.139_547_099_404_648_8;

/// Validate that a single scalar parameter is finite.
#[inline]
pub(crate) fn validate_finite_scalar(name: &str, value: f64) -> SoResult<()> {
    if !value.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    Ok(())
}

/// Marsaglia & Tsang (2000) exact sampler for $\text{Gamma}(\alpha, \text{rate}=1)$.
///
/// Uses the Ahrens-Dieter / Marsaglia-Tsang boost $G(\alpha + 1) U^{1/\alpha}$
/// when $0 < \alpha < 1$.
pub(crate) fn sample_standard_gamma(alpha: f64, rng: &mut SoRng) -> f64 {
    if alpha < 1.0 {
        let g = sample_standard_gamma(alpha + 1.0, rng);
        let u = rng.next_f64_open01();
        return g * (u.ln() / alpha).exp();
    }
    let d = alpha - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = rng.standard_normal();
        let v_root = 1.0 + c * x;
        if v_root <= 0.0 {
            continue;
        }
        let v = v_root * v_root * v_root;
        let u = rng.next_f64_open01();
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v;
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

/// Draw $\ln G$ where $G \sim \text{Gamma}(\alpha, 1)$ without underflow for tiny $\alpha \ll 1$.
pub(crate) fn sample_log_standard_gamma(alpha: f64, rng: &mut SoRng) -> f64 {
    if alpha < 1.0 {
        let g = sample_standard_gamma(alpha + 1.0, rng);
        let u = rng.next_f64_open01();
        g.ln() + u.ln() / alpha
    } else {
        sample_standard_gamma(alpha, rng).ln()
    }
}

/// Draw $X \sim \text{Beta}(\alpha, \beta)$ stably across all $\alpha, \beta > 0$.
pub(crate) fn sample_standard_beta(alpha: f64, beta: f64, rng: &mut SoRng) -> f64 {
    if alpha >= 0.1 && beta >= 0.1 {
        let g1 = sample_standard_gamma(alpha, rng);
        let g2 = sample_standard_gamma(beta, rng);
        let sum = g1 + g2;
        if sum > 0.0 && sum.is_finite() {
            return g1 / sum;
        }
    }
    let lg1 = sample_log_standard_gamma(alpha, rng);
    let lg2 = sample_log_standard_gamma(beta, rng);
    expit(lg1 - lg2)
}

/// Compute `(skewness, excess_kurtosis)` from the first four raw moments.
fn raw_moments_to_skew_ekurt(m1: f64, m2: f64, m3: f64, m4: f64) -> (f64, f64) {
    let var = (m2 - m1 * m1).max(0.0);
    let mu3 = m3 - 3.0 * m1 * m2 + 2.0 * m1 * m1 * m1;
    let mu4 = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1.powi(4);
    let skew = mu3 / var.powf(1.5);
    let ekurt = mu4 / (var * var) - 3.0;
    (skew, ekurt)
}

/// Cancellation-free $w - (e^w - 1) = w - \operatorname{expm1}(w)$ near $w = 0$.
#[inline]
fn w_minus_expm1(w: f64) -> f64 {
    if w.abs() < 1e-4 {
        -w * w * (0.5 + w * (1.0 / 6.0 + w * (1.0 / 24.0 + w * (1.0 / 120.0 + w / 720.0))))
    } else {
        w - w.exp_m1()
    }
}

/// Centered `(unit_var, skewness, excess_kurtosis)` for high-shape `LogLogistic(shape, 1.0)`
/// via split 48-point Gauss-Legendre quadrature on $Z \sim \text{Logistic}(0, 1)$,
/// evaluating $\operatorname{expm1}(Z / c)$ directly without $1 - 1$ raw-moment cancellation.
fn log_logistic_centered_moments(shape: f64) -> (f64, f64, f64) {
    let (xi, wi) = gauss_legendre_nodes_weights(48);
    let half_span = 22.5_f64;
    let mut z_vals = Vec::with_capacity(96);
    let mut q_vals = Vec::with_capacity(96);
    let mut e_vals = Vec::with_capacity(96);
    let mut z_norm = 0.0_f64;
    let mut e_sum = 0.0_f64;

    for sign in [-1.0_f64, 1.0_f64] {
        for (&x_node, &w_node) in xi.iter().zip(wi.iter()) {
            let z = half_span * (x_node + sign);
            let az = z.abs();
            let em = (-az).exp();
            let pdf = em / ((1.0 + em) * (1.0 + em));
            let q = half_span * w_node * pdf;
            let e = (z / shape).exp_m1();
            z_vals.push(z);
            q_vals.push(q);
            e_vals.push(e);
            z_norm += q;
            e_sum += q * e;
        }
    }
    let _ = z_vals;
    let e_bar = e_sum / z_norm;
    let mut mu2 = 0.0_f64;
    let mut mu3 = 0.0_f64;
    let mut mu4 = 0.0_f64;
    for (&q, &e) in q_vals.iter().zip(e_vals.iter()) {
        let d = e - e_bar;
        let d2 = d * d;
        mu2 += q * d2;
        mu3 += q * d2 * d;
        mu4 += q * d2 * d2;
    }
    mu2 /= z_norm;
    mu3 /= z_norm;
    mu4 /= z_norm;
    (mu2, mu3 / mu2.powf(1.5), mu4 / (mu2 * mu2) - 3.0)
}

/// Centered `(unit_var, skewness, excess_kurtosis)` for $Y = G^{1/p}$ where
/// $G \sim \text{Gamma}(\alpha, 1)$ (covers both `Weibull` at $\alpha = 1$ and
/// `GeneralizedGamma` at $\alpha = d / p$) using shifted log-gamma coordinates
/// $w = \ln(G / \alpha)$ so $\operatorname{expm1}(w / p)$ avoids raw-moment cancellation.
fn generalized_gamma_centered_moments(alpha: f64, p: f64) -> (f64, f64, f64) {
    let rhs = 52.0 / alpha;
    let mut w_lo = -(rhs + (2.0 * rhs).sqrt() + 1.0);
    let mut w_hi = (rhs + (2.0 * rhs).sqrt()).ln_1p() + 0.5;
    for _ in 0..5 {
        let fl = -w_minus_expm1(w_lo) - rhs;
        let dfl = w_lo.exp_m1();
        if dfl.abs() > 1e-300 {
            w_lo -= fl / dfl;
        }
        let fr = -w_minus_expm1(w_hi) - rhs;
        let dfr = w_hi.exp_m1();
        if dfr.abs() > 1e-300 {
            w_hi -= fr / dfr;
        }
    }

    let w_mid = (-6.0 / alpha.sqrt()).max(0.25 * w_lo);
    let segs = [(w_lo, w_mid), (w_mid, 0.0), (0.0, w_hi)];

    let (xi, wi) = gauss_legendre_nodes_weights(48);
    let mut q_vals = Vec::with_capacity(144);
    let mut e_vals = Vec::with_capacity(144);
    let mut z_norm = 0.0_f64;
    let mut e_sum = 0.0_f64;

    for &(seg_a, seg_b) in &segs {
        let half = 0.5 * (seg_b - seg_a);
        let center = 0.5 * (seg_a + seg_b);
        for (&x_node, &w_node) in xi.iter().zip(wi.iter()) {
            let w = center + half * x_node;
            let expo = alpha * w_minus_expm1(w);
            let q = if expo < -745.0 {
                0.0
            } else {
                half * w_node * expo.exp()
            };
            let e = (w / p).exp_m1();
            q_vals.push(q);
            e_vals.push(e);
            z_norm += q;
            e_sum += q * e;
        }
    }

    let e_bar = e_sum / z_norm;
    let mut mu2 = 0.0_f64;
    let mut mu3 = 0.0_f64;
    let mut mu4 = 0.0_f64;
    for (&q, &e) in q_vals.iter().zip(e_vals.iter()) {
        let d = e - e_bar;
        let d2 = d * d;
        mu2 += q * d2;
        mu3 += q * d2 * d;
        mu4 += q * d2 * d2;
    }
    mu2 /= z_norm;
    mu3 /= z_norm;
    mu4 /= z_norm;
    let scale2 = (2.0 * alpha.ln() / p).exp();
    (scale2 * mu2, mu3 / mu2.powf(1.5), mu4 / (mu2 * mu2) - 3.0)
}

/// Cancellation-free positive difference $\operatorname{erfcx}(u) - \operatorname{erfcx}(v)$
/// for $0 \le u < v$ with exact gap $du = v - u > 0$.
fn erfcx_diff_pos(u: f64, v: f64, du: f64) -> f64 {
    const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;
    if du <= 0.0 {
        return 0.0;
    }
    if u > 25.0 && du < 0.1 * u {
        let iu = 1.0 / u;
        let iv = 1.0 / v;
        let mut sum = 1.0_f64;
        let mut coeff = 1.0_f64;
        for m in 1..=7u32 {
            coeff *= -0.5 * f64::from(2 * m - 1);
            let mut pow_sum = 0.0_f64;
            let mut iu_p = 1.0_f64;
            let deg = 2 * m;
            let mut iv_p = iv.powi(deg as i32);
            for _ in 0..=deg {
                pow_sum += iu_p * iv_p;
                iu_p *= iu;
                iv_p *= v;
            }
            let term = coeff * pow_sum;
            sum += term;
            if term.abs() <= f64::EPSILON * sum.abs() {
                break;
            }
        }
        return (INV_SQRT_PI * du * iu * iv * sum).max(0.0);
    }
    if u <= 25.0 && du < 1e-3 {
        let (xi, wi) = gauss_legendre_nodes_weights(4);
        let mid = u + 0.5 * du;
        let half = 0.5 * du;
        let two_inv_sqrt_pi = 2.0 * INV_SQRT_PI;
        let mut acc = 0.0_f64;
        for (&x_node, &w_node) in xi.iter().zip(wi.iter()) {
            let t = mid + half * x_node;
            acc += w_node * (two_inv_sqrt_pi - 2.0 * t * erfcx(t));
        }
        return (half * acc).max(0.0);
    }
    (erfcx(u) - erfcx(v)).max(0.0)
}

/// Safeguarded bracketed Newton-bisection solver for $F(x) = p$ with $F$ increasing.
pub(crate) fn invert_cdf_bracketed<F, D>(
    cdf_fn: F,
    pdf_fn: D,
    p: f64,
    init: f64,
    lo_bound: f64,
    hi_bound: f64,
) -> f64
where
    F: Fn(f64) -> f64,
    D: Fn(f64) -> f64,
{
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return lo_bound;
    }
    if p == 1.0 {
        return hi_bound;
    }

    let mut x = init.clamp(
        if lo_bound.is_finite() {
            lo_bound
        } else {
            -1e100
        },
        if hi_bound.is_finite() {
            hi_bound
        } else {
            1e100
        },
    );
    if lo_bound.is_finite() && x <= lo_bound {
        x = if hi_bound.is_finite() {
            0.5 * (lo_bound + hi_bound)
        } else {
            lo_bound + 1.0
        };
    }
    if hi_bound.is_finite() && x >= hi_bound {
        x = if lo_bound.is_finite() {
            0.5 * (lo_bound + hi_bound)
        } else {
            hi_bound - 1.0
        };
    }

    let mut lo = x;
    let mut hi = x;
    let mut step = x.abs().max(1.0);
    if cdf_fn(x) < p {
        for _ in 0..200 {
            let next = if hi_bound.is_finite() {
                (hi + step).min(hi_bound)
            } else {
                hi + step
            };
            hi = next;
            if cdf_fn(hi) >= p || (hi_bound.is_finite() && hi == hi_bound) {
                break;
            }
            lo = hi;
            step *= 2.0;
        }
    } else {
        for _ in 0..200 {
            let next = if lo_bound.is_finite() {
                (lo - step).max(lo_bound)
            } else {
                lo - step
            };
            lo = next;
            if cdf_fn(lo) <= p || (lo_bound.is_finite() && lo == lo_bound) {
                break;
            }
            hi = lo;
            step *= 2.0;
        }
    }

    x = 0.5 * (lo + hi);
    for _ in 0..100 {
        let fx = cdf_fn(x) - p;
        if fx.abs() <= 1e-14 * p.max(1e-300) {
            return x;
        }
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if (hi - lo) <= 1e-14 * x.abs().max(1.0) {
            return 0.5 * (lo + hi);
        }
        let df = pdf_fn(x);
        let cand = if df > 0.0 && df.is_finite() {
            x - fx / df
        } else {
            f64::NAN
        };
        if cand.is_finite() && cand > lo && cand < hi {
            x = cand;
        } else {
            x = 0.5 * (lo + hi);
        }
    }
    0.5 * (lo + hi)
}

/// Safeguarded bracketed Newton-bisection solver for $\bar{F}(x) = q$ with $\bar{F}$ decreasing.
pub(crate) fn invert_sf_bracketed<F, D>(
    sf_fn: F,
    pdf_fn: D,
    q: f64,
    init: f64,
    lo_bound: f64,
    hi_bound: f64,
) -> f64
where
    F: Fn(f64) -> f64,
    D: Fn(f64) -> f64,
{
    if q.is_nan() || !(0.0..=1.0).contains(&q) {
        return f64::NAN;
    }
    if q == 0.0 {
        return hi_bound;
    }
    if q == 1.0 {
        return lo_bound;
    }

    let mut x = init.clamp(
        if lo_bound.is_finite() {
            lo_bound
        } else {
            -1e100
        },
        if hi_bound.is_finite() {
            hi_bound
        } else {
            1e100
        },
    );
    if lo_bound.is_finite() && x <= lo_bound {
        x = if hi_bound.is_finite() {
            0.5 * (lo_bound + hi_bound)
        } else {
            lo_bound + 1.0
        };
    }
    if hi_bound.is_finite() && x >= hi_bound {
        x = if lo_bound.is_finite() {
            0.5 * (lo_bound + hi_bound)
        } else {
            hi_bound - 1.0
        };
    }

    let mut lo = x;
    let mut hi = x;
    let mut step = x.abs().max(1.0);
    if sf_fn(x) > q {
        for _ in 0..200 {
            let next = if hi_bound.is_finite() {
                (hi + step).min(hi_bound)
            } else {
                hi + step
            };
            hi = next;
            if sf_fn(hi) <= q || (hi_bound.is_finite() && hi == hi_bound) {
                break;
            }
            lo = hi;
            step *= 2.0;
        }
    } else {
        for _ in 0..200 {
            let next = if lo_bound.is_finite() {
                (lo - step).max(lo_bound)
            } else {
                lo - step
            };
            lo = next;
            if sf_fn(lo) >= q || (lo_bound.is_finite() && lo == lo_bound) {
                break;
            }
            hi = lo;
            step *= 2.0;
        }
    }

    x = 0.5 * (lo + hi);
    for _ in 0..100 {
        let fx = sf_fn(x) - q;
        if fx.abs() <= 1e-14 * q.max(1e-300) {
            return x;
        }
        if fx > 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if (hi - lo) <= 1e-14 * x.abs().max(1.0) {
            return 0.5 * (lo + hi);
        }
        let df = pdf_fn(x);
        let cand = if df > 0.0 && df.is_finite() {
            x + fx / df
        } else {
            f64::NAN
        };
        if cand.is_finite() && cand > lo && cand < hi {
            x = cand;
        } else {
            x = 0.5 * (lo + hi);
        }
    }
    0.5 * (lo + hi)
}

/// Cancellation-free $\ln\bigl(\Phi(b) - \Phi(a)\bigr)$ for $-\infty \le a < b \le +\infty$.
fn log_normal_interval_mass(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY && b == f64::INFINITY {
        return 0.0;
    }
    if a == f64::NEG_INFINITY {
        return log_ndtr(b);
    }
    if b == f64::INFINITY {
        return log_norm_sf(a);
    }
    if b <= a {
        return f64::NEG_INFINITY;
    }
    // For narrow intervals in either tail (where log_norm_sf(a) and log_norm_sf(b)
    // nearly cancel inside logsubexp), integrate the shifted density directly via
    // symmetric 8-point Gauss-Legendre quadrature:
    //   \int_a^b \phi(t) dt = (b - a) * \phi(m) * \int_0^1 \cosh(|m| h u) exp(-0.5 h^2 u^2) du,
    // where m = (a + b) / 2 and h = (b - a) / 2. Every integrand term is strictly
    // positive and accurate to < 1 ULP for |m| h + 0.5 h^2 <= 1.0.
    let width = b - a;
    let h = 0.5 * width;
    let m = a + h;
    let c1 = m.abs() * h;
    let c2 = 0.5 * h * h;
    if c1 + c2 <= 1.0 {
        const GL8_HALF: [(f64, f64); 4] = [
            (0.183_434_642_495_649_8, 0.362_683_783_378_362),
            (0.525_532_409_916_329, 0.313_706_645_877_887_3),
            (0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
            (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
        ];
        let mut avg = 0.0;
        for &(u, w) in &GL8_HALF {
            avg += w * (c1 * u).cosh() * (-c2 * u * u).exp();
        }
        return -0.5 * m * m - HALF_LN_2PI + width.ln() + avg.ln();
    }
    if a >= 0.0 {
        return logsubexp(log_norm_sf(a), log_norm_sf(b));
    }
    if b <= 0.0 {
        return logsubexp(log_ndtr(b), log_ndtr(a));
    }
    // a < 0 < b: sum of tails is < 1; avoid cancellation both near 0 and near 1.
    let tails = norm_cdf(a) + norm_sf(b);
    if tails < 0.5 {
        (-tails).ln_1p()
    } else {
        let mass = 0.5 * (erf(b * FRAC_1_SQRT_2) + erf(-a * FRAC_1_SQRT_2));
        mass.ln()
    }
}

/// Exact $\sqrt{3}$.
const SQRT_3: f64 = 1.7320508075688772;

/// Exact polynomial coefficients $d_k = \frac{(2k)!!}{(2k+1)!!}$ for odd integer
/// Student-$t$ CDFs $\nu = 2m + 1 \in \{3, 5, \dots, 19\}$.
const ODD_T_POLY: [f64; 9] = [
    1.0,
    2.0 / 3.0,
    8.0 / 15.0,
    16.0 / 35.0,
    128.0 / 315.0,
    256.0 / 693.0,
    1024.0 / 3003.0,
    2048.0 / 6435.0,
    32768.0 / 109395.0,
];

/// Exact dyadic polynomial coefficients $c_k = \frac{(2k-1)!!}{(2k)!!}$ for even integer
/// Student-$t$ CDFs $\nu = 2m \in \{4, 6, \dots, 20\}$.
const EVEN_T_POLY: [f64; 10] = [
    1.0,
    0.5,
    3.0 / 8.0,
    5.0 / 16.0,
    35.0 / 128.0,
    63.0 / 256.0,
    231.0 / 1024.0,
    429.0 / 2048.0,
    6435.0 / 32768.0,
    12155.0 / 65536.0,
];

/// Maclaurin coefficients of $\frac{\ln(a\,B(a, 1/2))}{a} = 2\ln 2 + \sum_{k=2}^{12} \frac{(-1)^k \zeta(k)}{k}(2 - 2^k) a^{k-1}$
/// via Legendre duplication, eliminating cancellation in `lbeta(a, 0.5) + a.ln()` for $a \le 0.02$.
const LN_A_BETA_HALF_OVER_A_COEFFS: [f64; 12] = [
    1.3862943611198906,
    -1.6449340668482264,
    2.4041138063191885,
    -3.7881313179889826,
    6.22156653086022,
    -10.512544973839306,
    18.15028699287461,
    -31.87945605928472,
    56.78047559347799,
    -102.30164557806297,
    186.0919190803662,
    -341.2506231957701,
];

/// Evaluate a polynomial $\sum_{k=0}^{n-1} c_k x^k$ via pure `*`/`+` Horner's rule.
#[inline(always)]
fn eval_poly_horner(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// 5-term Cornish-Fisher asymptotic expansion of $Q_\nu(1 - u)$ from $z = -\Phi^{-1}(u) > 0$.
///
/// Accurate to $< 10^{-15}$ relative error whenever $(z^2 + 1) \le 0.008\,\nu$, and
/// overflow/underflow-safe up to $\nu = 10^{308}$.
#[inline]
fn student_t_cf_asymptotic(df: f64, z: f64) -> f64 {
    let z2 = z * z;
    let g1 = z * (z2 + 1.0) * 0.25;
    let g2 = z * ((5.0 * z2 + 16.0) * z2 + 3.0) * (1.0 / 96.0);
    let g3 = z * (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * (1.0 / 384.0);
    let g4 =
        z * ((((79.0 * z2 + 776.0) * z2 + 1482.0) * z2 - 1920.0) * z2 - 945.0) * (1.0 / 92160.0);
    let g5 = z
        * (((((27.0 * z2 + 339.0) * z2 + 930.0) * z2 - 1782.0) * z2 - 765.0) * z2 + 17955.0)
        * (1.0 / 368640.0);
    let inv = 1.0 / df;
    z + inv * (g1 + inv * (g2 + inv * (g3 + inv * (g4 + inv * g5))))
}

/// Even-contracted Jacobi continued-fraction factor $Z_0$ for $I_x(a, \tfrac{1}{2})$
/// satisfying $I_x(a, \tfrac{1}{2}) = \frac{2 t}{\nu} f_\nu(t) / Z_0$, where
/// $a = \nu / 2$, $x = \nu / (\nu + t^2)$, $y = 1 - x$, and $(a + 1) y \ge \tfrac{3}{2} x$.
///
/// Uses the exact identity $1 - (\tfrac{1}{2} x - a y) = 1 + \tfrac{1}{2} x (t^2 - 1)$
/// for cancellation-free initialization without FMA or `lbeta` calls.
fn betainc_half_cf_factor(a: f64, x: f64, y: f64, t: f64) -> f64 {
    const B: f64 = 0.5;
    const TINY: f64 = 1e-300;
    let scale_by_a = y <= 0.5 && a > 1.0;
    let one_minus_diff = 1.0 + 0.5 * x * ((t - 1.0) * (t + 1.0));
    let beta0 = if scale_by_a {
        (a / (a + 1.0)) * one_minus_diff
    } else if y <= 0.5 {
        one_minus_diff / (a + 1.0)
    } else {
        1.0 - ((a + B) * x) / (a + 1.0)
    };

    let mut f = if beta0.abs() < TINY {
        if beta0 < 0.0 { -TINY } else { TINY }
    } else {
        beta0
    };
    let mut c = f;
    let mut d = 0.0_f64;

    for m in 1..500u32 {
        let mf = f64::from(m);
        let m2 = 2.0 * mf;
        let lead = if m == 1 {
            1.0
        } else {
            (a + (mf - 1.0)) / (a + (m2 - 2.0))
        };
        let d_m1 = a + (m2 - 1.0);
        let d_0 = a + m2;
        let d_p1 = a + (m2 + 1.0);

        let (alpha, beta) = if scale_by_a {
            let ab_term = (a + (mf - 1.0) + B) / d_m1;
            let al = lead * ab_term * (a / d_m1) * (a / d_0) * mf * (B - mf) * (x * x);
            let be = a * y
                + x * (2.0 * mf * ((a + mf) / d_p1) * (a / d_m1)
                    + 0.5 * ((a - 1.0) / d_m1) * (a / d_p1));
            (al, be)
        } else if y <= 0.5 {
            let ab_term = (a + (mf - 1.0) + B) / d_m1;
            let al = lead * ab_term * (mf / d_m1) * ((B - mf) / d_0) * (x * x);
            let be =
                y + x * (2.0 * mf * ((a + mf) / d_p1) / d_m1 + 0.5 * ((a - 1.0) / d_m1) / d_p1);
            (al, be)
        } else {
            let ab_x = ((a + (mf - 1.0)) * x + B * x) / d_m1;
            let al = lead * (mf / d_m1) * ab_x * (((B - mf) * x) / d_0);
            let ab_next_x = ((a + mf) * x + B * x) / d_p1;
            let be = 1.0 + (mf / d_m1) * (((B - mf) * x) / d_0) - ((a + mf) / d_0) * ab_next_x;
            (al, be)
        };

        d = beta + alpha * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = beta + alpha / c;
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

    if scale_by_a { f / a } else { f }
}

/// Boundary and out-of-domain values for standard Student-$t$ PPF (`p <= 0`, `p >= 1`, or `NaN`).
#[cold]
fn student_t_ppf_special(p: f64) -> f64 {
    if p == 0.0 {
        f64::NEG_INFINITY
    } else if p == 1.0 {
        f64::INFINITY
    } else {
        f64::NAN
    }
}

/// Precomputed degrees-of-freedom kernel for fast, tail-accurate Student-$t$
/// quantile (`ppf`/`isf`), CDF/SF, and log-density evaluation.
#[derive(Debug, Clone, Copy)]
struct StudentTKernel {
    df: f64,
    a: f64,
    sqrt_df: f64,
    inv_df: f64,
    inv_sqrt_df: f64,
    ln_a_beta_over_a: f64,
    ln_pdf_const: f64,
    pdf_const: f64,
    // 5-term Lagrange tail reversion coefficients for I_z(a, 1/2) = 2u
    d1: f64,
    d2: f64,
    d3: f64,
    d4: f64,
    // Hill (1970, AS 396) normal-asymptotic initializer constants (for df >= 2.25)
    ha: f64,
    hb: f64,
    hc: f64,
    hd: f64,
    u_hill_thresh: f64,
    // Exact integer df in 3..=20 (uses elementary finite sum), or 0 otherwise
    small_int_df: u8,
    // True when df >= 2e5 (5-term Cornish-Fisher is exact across all f64 probs)
    pure_cf: bool,
}

impl StudentTKernel {
    fn new(df: f64) -> Self {
        let a = 0.5 * df;
        let sqrt_df = df.sqrt();
        let inv_df = 1.0 / df;
        let inv_sqrt_df = 1.0 / sqrt_df;

        if df >= 2e5 {
            let inv2 = inv_df * inv_df;
            let ln_pdf_const = -HALF_LN_2PI - inv_df * (0.25 - inv2 * (1.0 / 24.0 - 0.05 * inv2));
            return Self {
                df,
                a,
                sqrt_df,
                inv_df,
                inv_sqrt_df,
                ln_a_beta_over_a: 0.0,
                ln_pdf_const,
                pdf_const: ln_pdf_const.exp(),
                d1: 0.0,
                d2: 0.0,
                d3: 0.0,
                d4: 0.0,
                ha: 0.0,
                hb: 0.0,
                hc: 0.0,
                hd: 0.0,
                u_hill_thresh: 0.0,
                small_int_df: 0,
                pure_cf: true,
            };
        }

        let ln_beta = lbeta(a, 0.5);
        let ln_a_beta_over_a = if a <= 0.02 {
            eval_poly_horner(&LN_A_BETA_HALF_OVER_A_COEFFS, a)
        } else {
            (ln_beta + a.ln()) / a
        };
        let ln_pdf_const = if df >= 1000.0 {
            let inv2 = inv_df * inv_df;
            -HALF_LN_2PI - inv_df * (0.25 - inv2 * (1.0 / 24.0 - 0.05 * inv2))
        } else {
            -0.5 * df.ln() - ln_beta
        };
        let pdf_const = if ln_pdf_const > -700.0 {
            ln_pdf_const.exp()
        } else {
            0.0
        };

        // Precompute Lagrange tail reversion coefficients d1..d4 without dividing by small a.
        let r1 = 0.5 / (a + 1.0);
        let r2 = 0.375 / (a + 2.0);
        let r3 = 0.3125 / (a + 3.0);
        let r4 = (35.0 / 128.0) / (a + 4.0);
        let ar1 = a * r1;
        let q1 = r1;
        let q2 = r2 - 0.5 * ar1 * r1;
        let q3 = r3 - ar1 * r2 + (1.0 / 3.0) * ar1 * ar1 * r1;
        let q4 = r4 - ar1 * r3 - 0.5 * a * r2 * r2 + ar1 * ar1 * r2 - 0.25 * ar1 * ar1 * ar1 * r1;
        let b1 = q1;
        let b2 = q2 + 0.5 * q1 * q1;
        let b3 = q3 + q1 * q2 + (1.0 / 6.0) * q1 * q1 * q1;
        let b4 =
            q4 + q1 * q3 + 0.5 * q2 * q2 + 0.5 * q1 * q1 * q2 + (1.0 / 24.0) * q1 * q1 * q1 * q1;
        let b1_2 = b1 * b1;
        let b1_3 = b1_2 * b1;
        let b1_4 = b1_2 * b1_2;
        let d1 = -b1;
        let d2 = 2.0 * b1_2 - b2;
        let d3 = -5.0 * b1_3 + 5.0 * b1 * b2 - b3;
        let d4 = 14.0 * b1_4 - 21.0 * b1_2 * b2 + 6.0 * b1 * b3 + 3.0 * b2 * b2 - b4;

        let (ha, hb, hc, hd, u_hill_thresh) = if df >= 2.25 {
            let ha = 1.0 / (df - 0.5);
            let hb = 48.0 / (ha * ha);
            let hc = ((20_700.0 * ha / hb - 98.0) * ha - 16.0) * ha + 96.36;
            let hd = ((94.5 / (hb + hc) - 3.0) / hb + 1.0) * (ha * 0.5 * PI).sqrt() * df;
            let y_th = 0.05 + ha;
            let ln_2u_th = a * y_th.ln() - hd.ln();
            let u_th = if ln_2u_th > -700.0 {
                0.5 * ln_2u_th.exp()
            } else {
                0.0
            };
            (ha, hb, hc, hd, u_th)
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0)
        };

        let df_round = df.round();
        let small_int_df = if df == df_round && (3.0..=20.0).contains(&df_round) {
            df_round as u8
        } else {
            0
        };

        Self {
            df,
            a,
            sqrt_df,
            inv_df,
            inv_sqrt_df,
            ln_a_beta_over_a,
            ln_pdf_const,
            pdf_const,
            d1,
            d2,
            d3,
            d4,
            ha,
            hb,
            hc,
            hd,
            u_hill_thresh,
            small_int_df,
            pure_cf: false,
        }
    }

    #[inline]
    fn s0_z_w_lnz(&self, t: f64) -> (f64, f64, f64, f64, f64) {
        let s0 = t * self.inv_sqrt_df;
        if s0 > 1e150 {
            return (s0, f64::INFINITY, 0.0, 1.0, -2.0 * s0.ln());
        }
        let s0_sq = s0 * s0;
        if s0_sq <= 1.0 {
            let z = 1.0 / (1.0 + s0_sq);
            let w = s0_sq * z;
            (s0, s0_sq, z, w, -s0_sq.ln_1p())
        } else {
            let inv_s0_sq = 1.0 / s0_sq;
            let z = inv_s0_sq / (1.0 + inv_s0_sq);
            let w = 1.0 / (1.0 + inv_s0_sq);
            let ln_z = if z > 0.0 { z.ln() } else { -2.0 * s0.ln() };
            (s0, s0_sq, z, w, ln_z)
        }
    }

    #[inline]
    fn ln_pdf_from_lnz(&self, ln_z: f64) -> f64 {
        self.ln_pdf_const + 0.5 * (self.df + 1.0) * ln_z
    }

    #[inline]
    fn pdf_from_z_lnz(&self, z: f64, ln_z: f64) -> f64 {
        if self.small_int_df > 0 {
            if self.small_int_df & 1 == 1 {
                let exp = i32::from((self.small_int_df + 1) >> 1);
                return self.pdf_const * z.powi(exp);
            }
            let m = i32::from(self.small_int_df >> 1);
            return self.pdf_const * z.powi(m) * z.sqrt();
        }
        self.ln_pdf_from_lnz(ln_z).exp()
    }

    /// Evaluates $R(z)$ satisfying $I_z(a, \tfrac{1}{2}) = \frac{2 t}{\nu} f_\nu(t)\, R(z)$.
    #[inline]
    fn tail_ratio_r(&self, t: f64, z: f64, w: f64) -> f64 {
        if z <= 0.30 {
            let mut term = 1.0;
            let mut total = 1.0;
            let mut num = self.a + 0.5;
            let mut den = self.a + 1.0;
            for _ in 0..100u32 {
                term *= (num / den) * z;
                total += term;
                if term <= 1e-16 * total {
                    break;
                }
                num += 1.0;
                den += 1.0;
            }
            return total;
        }
        1.0 / betainc_half_cf_factor(self.a, z, w, t)
    }

    #[inline]
    fn eval_central_iw(&self, t: f64, s0: f64, z: f64, w: f64, pdf: f64) -> f64 {
        if self.small_int_df > 0 {
            if self.small_int_df & 1 == 1 {
                let m = usize::from((self.small_int_df - 1) >> 1);
                let p = eval_poly_horner(&ODD_T_POLY[..m], z);
                return FRAC_2_PI * (s0.atan() + s0 * z * p);
            }
            let m = usize::from(self.small_int_df >> 1);
            let p = eval_poly_horner(&EVEN_T_POLY[..m], z);
            return (s0 * z.sqrt()) * p;
        }
        if z <= 0.30 {
            return 1.0 - (2.0 * t * self.inv_df) * pdf * self.tail_ratio_r(t, z, w);
        }
        let pre = (2.0 * t) * pdf;
        let mut term = 1.0;
        let mut total = 1.0;
        let mut num = self.a + 0.5;
        let mut den = 1.5;
        for _ in 0..200u32 {
            term *= (num / den) * w;
            total += term;
            if term <= 1e-16 * total {
                break;
            }
            num += 1.0;
            den += 1.0;
        }
        pre * total
    }

    #[inline]
    fn eval_tail_and_pdf(&self, t: f64) -> (f64, f64) {
        let (s0, s0_sq, z, w, ln_z) = self.s0_z_w_lnz(t);
        let pdf = self.pdf_from_z_lnz(z, ln_z);

        if z <= 0.30 {
            return (
                (2.0 * t * self.inv_df) * pdf * self.tail_ratio_r(t, z, w),
                pdf,
            );
        }

        if self.small_int_df > 0 && (self.small_int_df <= 9 || z >= 0.60) {
            let iz = if self.small_int_df & 1 == 1 {
                let m = usize::from((self.small_int_df - 1) >> 1);
                let p = eval_poly_horner(&ODD_T_POLY[..m], z);
                FRAC_2_PI * ((1.0 / s0).atan() - s0 * z * p)
            } else {
                let m = usize::from(self.small_int_df >> 1);
                let p = eval_poly_horner(&EVEN_T_POLY[..m], z);
                1.0 - (s0 * z.sqrt()) * p
            };
            if iz > 0.05 {
                return (iz, pdf);
            }
        }

        if (self.df + 2.0) * s0_sq >= 3.0 {
            (
                (2.0 * t * self.inv_df) * pdf * self.tail_ratio_r(t, z, w),
                pdf,
            )
        } else {
            let iw = self.eval_central_iw(t, s0, z, w, pdf);
            (1.0 - iw, pdf)
        }
    }

    #[inline]
    fn eval_central_and_pdf(&self, t: f64) -> (f64, f64) {
        let (s0, _s0_sq, z, w, ln_z) = self.s0_z_w_lnz(t);
        let pdf = self.pdf_from_z_lnz(z, ln_z);
        (self.eval_central_iw(t, s0, z, w, pdf), pdf)
    }

    /// Log-space safeguarded Newton refinement for subnormal tails ($u < 10^{-290}$)
    /// where linear density $f_\nu(t)$ would underflow.
    #[cold]
    fn refine_log_tail(&self, mut t: f64, u: f64) -> f64 {
        let ln_2u = u.ln() + LN_2;
        let mut lo = 0.0_f64;
        let mut hi = f64::INFINITY;
        for _ in 0..20u32 {
            let (_s0, _s0_sq, z, w, ln_z) = self.s0_z_w_lnz(t);
            let ln_pdf = self.ln_pdf_from_lnz(ln_z);
            let r_val = self.tail_ratio_r(t, z, w);
            let ln_iz = (2.0 * t * self.inv_df).ln() + ln_pdf + r_val.ln();
            let err_ln = ln_2u - ln_iz;
            if err_ln < 0.0 {
                lo = lo.max(t);
            } else if err_ln > 0.0 {
                hi = hi.min(t);
            } else {
                return t;
            }
            let delta = -(err_ln * t * r_val) * self.inv_df;
            let mut t_next = t + delta;
            if delta.abs() <= 1e-15 * t.max(1e-300) {
                return t_next.max(0.0);
            }
            if t_next <= lo || t_next >= hi || !t_next.is_finite() {
                t_next = if hi.is_finite() {
                    0.5 * (lo + hi)
                } else if delta > 0.0 {
                    t * 2.0
                } else {
                    0.5 * (lo + t)
                };
            }
            t = t_next;
        }
        t
    }

    /// Positive standard Student-$t$ quantile $t \ge 0$ solving $P(T_\nu > t) = u$
    /// for $u \in (0, 0.5]$, with cancellation-free central mass $c = 1 - 2u$.
    #[inline]
    fn ppf_pos(&self, u: f64, c: f64) -> f64 {
        let df = self.df;
        if self.pure_cf {
            return student_t_cf_asymptotic(df, -norm_ppf(u));
        }
        if df == 1.0 {
            return if u < 0.25 {
                1.0 / (PI * u).tan()
            } else {
                (0.5 * PI * c).tan()
            };
        }
        if df == 2.0 {
            return c / (2.0 * u * (1.0 - u)).sqrt();
        }
        if df == 4.0 {
            return if u < 0.25 {
                let psi = (2.0 / 3.0) * u.sqrt().asin();
                let h = (0.5 * psi).sin();
                let om_s = 2.0 * h * h + SQRT_3 * psi.sin();
                let s = 1.0 - om_s;
                2.0 * s / (om_s * (1.0 + s)).sqrt()
            } else {
                let phi = (1.0 / 3.0) * c.asin();
                let s = 2.0 * phi.sin();
                2.0 * s / (1.0 - s * s).sqrt()
            };
        }

        // Initializer (and 0-iteration fast paths for large df & extreme tails)
        let mut t = if df >= 2.25 {
            if u > self.u_hill_thresh {
                let z_norm = -norm_ppf(u);
                let y2 = z_norm * z_norm;
                if df >= 1000.0 && y2 + 1.0 <= 0.008 * df {
                    return student_t_cf_asymptotic(df, z_norm);
                }
                let mut hc = self.hc;
                if df < 5.0 {
                    hc += 0.3 * (df - 4.5) * (z_norm + 0.6);
                }
                hc += (((0.05 * self.hd * z_norm - 5.0) * z_norm - 7.0) * z_norm - 2.0) * z_norm
                    + self.hb;
                let y_lin = (((((0.4 * y2 + 6.3) * y2 + 36.0) * y2 + 94.5) / hc - y2 - 3.0)
                    / self.hb
                    + 1.0)
                    * z_norm;
                let y_exp = self.ha * y_lin * y_lin;
                let y = if y_exp <= 0.05 {
                    y_exp * (1.0 + y_exp * (0.5 + y_exp * (1.0 / 6.0 + (1.0 / 24.0) * y_exp)))
                } else if y_exp < 700.0 {
                    y_exp.exp() - 1.0
                } else {
                    y_exp.exp_m1()
                };
                (df * y.max(0.0)).sqrt()
            } else {
                let ln_2u = if u > 0.25 {
                    (-c).ln_1p()
                } else {
                    u.ln() + LN_2
                };
                let ln_w0 = ln_2u / self.a + self.ln_a_beta_over_a;
                if ln_w0 < -6.9 {
                    if ln_w0 < -700.0 {
                        let ln_t = 0.5 * df.ln() - 0.5 * ln_w0;
                        return if ln_t > 709.78 {
                            f64::INFINITY
                        } else {
                            ln_t.exp()
                        };
                    }
                    let w0 = ln_w0.exp();
                    let poly =
                        1.0 + w0 * (self.d1 + w0 * (self.d2 + w0 * (self.d3 + w0 * self.d4)));
                    let z_est = w0 * poly;
                    return self.sqrt_df * (-0.5 * ln_w0).exp() * ((1.0 - z_est) / poly).sqrt();
                }
                let w0 = ln_w0.exp();
                let poly = 1.0 + w0 * (self.d1 + w0 * (self.d2 + w0 * (self.d3 + w0 * self.d4)));
                let z_est = (w0 * poly).clamp(1e-300, 1.0 - 1e-15);
                (df * (1.0 - z_est) / z_est).sqrt()
            }
        } else {
            let ln_2u = if u > 0.25 {
                (-c).ln_1p()
            } else {
                u.ln() + LN_2
            };
            let ln_w0 = ln_2u / self.a + self.ln_a_beta_over_a;
            if ln_w0 < -6.9 {
                if ln_w0 < -700.0 {
                    let ln_t = 0.5 * df.ln() - 0.5 * ln_w0;
                    return if ln_t > 709.78 {
                        f64::INFINITY
                    } else {
                        ln_t.exp()
                    };
                }
                let w0 = ln_w0.exp();
                let poly = 1.0 + w0 * (self.d1 + w0 * (self.d2 + w0 * (self.d3 + w0 * self.d4)));
                let z_est = w0 * poly;
                return self.sqrt_df * (-0.5 * ln_w0).exp() * ((1.0 - z_est) / poly).sqrt();
            }
            if ln_w0 < -0.5 {
                let w0 = ln_w0.exp();
                let z_est = if w0 < 0.2 {
                    let poly =
                        1.0 + w0 * (self.d1 + w0 * (self.d2 + w0 * (self.d3 + w0 * self.d4)));
                    (w0 * poly).clamp(1e-300, 1.0 - 1e-15)
                } else {
                    (w0 / (1.0 + w0 / (df + 2.0))).clamp(1e-300, 0.999)
                };
                (df * (1.0 - z_est) / z_est).sqrt()
            } else {
                let v0 = c / (2.0 * self.pdf_const);
                let v2 = v0 * v0;
                if v2 < df {
                    v0 * (1.0 + ((df + 1.0) / (6.0 * df)) * v2)
                } else {
                    v0.max(0.5)
                }
            }
        };

        if u < 1e-290 {
            return self.refine_log_tail(t, u);
        }

        // Safeguarded 4th-order Householder-3 refinement (1 iteration on >99.9% of df >= 2.25)
        let central_mode = u >= 0.25;
        let target = if central_mode { c } else { 2.0 * u };
        let mut lo = 0.0_f64;
        let mut hi = f64::INFINITY;

        for _ in 0..30u32 {
            let (err, pdf) = if central_mode {
                let (val, pdf) = self.eval_central_and_pdf(t);
                (val - target, pdf)
            } else {
                let (val, pdf) = self.eval_tail_and_pdf(t);
                (target - val, pdf)
            };

            if err < 0.0 {
                lo = lo.max(t);
            } else if err > 0.0 {
                hi = hi.min(t);
            } else {
                return t;
            }

            if pdf == 0.0 || !pdf.is_finite() {
                t = if hi.is_finite() {
                    0.5 * (lo + hi)
                } else if err > 0.0 {
                    t * 0.5
                } else {
                    t * 2.0
                };
                continue;
            }

            let h = -err / (2.0 * pdf);
            let t2 = t * t;
            let inv_d = 1.0 / (df + t2);
            let l1 = -(df + 1.0) * t * inv_d;
            let l2 = (df + 1.0) * ((df + 2.0) * t2 - df) * (inv_d * inv_d);
            let l1h = l1 * h;
            let l2h2 = l2 * h * h;
            let denom = 1.0 + l1h + (1.0 / 6.0) * l2h2;
            let used_h3 = denom > 0.25 && l1h.abs() < 0.5;
            let delta = if used_h3 {
                h * (1.0 + 0.5 * l1h) / denom
            } else {
                let h_den = 1.0 + 0.5 * l1h;
                if h_den > 0.25 { h / h_den } else { h }
            };

            let mut t_next = t + delta;
            if delta.abs() <= 1e-15 * t.max(1e-300) {
                return t_next.max(0.0);
            }
            if used_h3 && delta.abs() <= 2e-4 * t && l1h.abs() <= 2e-3 && l2h2.abs() <= 4e-6 {
                return t_next.max(0.0);
            }
            if t_next <= lo || t_next >= hi || !t_next.is_finite() {
                if hi.is_finite() {
                    t_next = 0.5 * (lo + hi);
                    if hi - lo <= 2e-15 * t_next.max(1e-300) {
                        return t_next;
                    }
                } else if delta > 0.0 {
                    t_next = t * 2.0;
                } else {
                    t_next = 0.5 * (lo + t);
                }
            }
            t = t_next;
        }
        t
    }

    /// Standard Student-$t$ PPF $Q_\nu(p)$ for all $p \in \mathbb{R}$.
    #[inline]
    fn standard_ppf(&self, p: f64) -> f64 {
        if p > 0.0 && p < 1.0 {
            if p == 0.5 {
                return 0.0;
            }
            let is_lower = p < 0.5;
            let u = if is_lower { p } else { 1.0 - p };
            let c = if (0.25..=0.75).contains(&p) {
                (2.0 * p - 1.0).abs()
            } else {
                1.0 - 2.0 * u
            };
            let t = self.ppf_pos(u, c);
            if is_lower { -t } else { t }
        } else {
            student_t_ppf_special(p)
        }
    }

    /// Exact fast `(cdf, sf)` pair for small integer degrees of freedom $\nu \in \{1, 2, \dots, 20\}$.
    #[inline]
    fn eval_int_cdf_sf(&self, t: f64) -> (f64, f64) {
        if t.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if t == f64::NEG_INFINITY {
            return (0.0, 1.0);
        }
        if t == f64::INFINITY {
            return (1.0, 0.0);
        }
        if t == 0.0 {
            return (0.5, 0.5);
        }
        let at = t.abs();
        if self.df == 1.0 {
            let (small, big) = if at <= 1.0 {
                let half = (1.0 / PI) * at.atan();
                (0.5 - half, 0.5 + half)
            } else {
                let small = (1.0 / at).atan() / PI;
                (small, 1.0 - small)
            };
            return if t < 0.0 { (small, big) } else { (big, small) };
        }
        if self.df == 2.0 {
            let (small, big) = if at <= 2.0 {
                let half = 0.5 * at / (2.0 + at * at).sqrt();
                (0.5 - half, 0.5 + half)
            } else if at > 1e150 {
                let small = 0.5 / (at * at);
                (small, 1.0 - small)
            } else {
                let r = (2.0 + at * at).sqrt();
                let small = 1.0 / (r * (r + at));
                (small, 1.0 - small)
            };
            return if t < 0.0 { (small, big) } else { (big, small) };
        }

        let s0 = at * self.inv_sqrt_df;
        if s0 > 1e150 {
            return if t < 0.0 { (0.0, 1.0) } else { (1.0, 0.0) };
        }
        let s0_sq = s0 * s0;
        let (z, w) = if s0_sq <= 1.0 {
            let z = 1.0 / (1.0 + s0_sq);
            (z, s0_sq * z)
        } else {
            let inv = 1.0 / s0_sq;
            (inv / (1.0 + inv), 1.0 / (1.0 + inv))
        };

        let pdf = if self.small_int_df & 1 == 1 {
            let exp = i32::from((self.small_int_df + 1) >> 1);
            self.pdf_const * z.powi(exp)
        } else {
            let m = i32::from(self.small_int_df >> 1);
            self.pdf_const * z.powi(m) * z.sqrt()
        };

        let (small, big) = if z <= 0.30 {
            let iz = (2.0 * at * self.inv_df) * pdf * self.tail_ratio_r(at, z, w);
            let s = 0.5 * iz;
            (s, 1.0 - s)
        } else if (self.df + 2.0) * s0_sq < 3.0 {
            let iw = if self.small_int_df & 1 == 1 {
                let m = usize::from((self.small_int_df - 1) >> 1);
                let p = eval_poly_horner(&ODD_T_POLY[..m], z);
                FRAC_2_PI * (s0.atan() + s0 * z * p)
            } else {
                let m = usize::from(self.small_int_df >> 1);
                let p = eval_poly_horner(&EVEN_T_POLY[..m], z);
                (s0 * z.sqrt()) * p
            };
            (0.5 - 0.5 * iw, 0.5 + 0.5 * iw)
        } else {
            if self.small_int_df <= 9 || z >= 0.65 {
                let iz = if self.small_int_df & 1 == 1 {
                    let m = usize::from((self.small_int_df - 1) >> 1);
                    let p = eval_poly_horner(&ODD_T_POLY[..m], z);
                    FRAC_2_PI * ((1.0 / s0).atan() - s0 * z * p)
                } else {
                    let m = usize::from(self.small_int_df >> 1);
                    let p = eval_poly_horner(&EVEN_T_POLY[..m], z);
                    1.0 - (s0 * z.sqrt()) * p
                };
                if iz > 0.1 {
                    let s = 0.5 * iz;
                    return if t < 0.0 { (s, 1.0 - s) } else { (1.0 - s, s) };
                }
            }
            let iz = (2.0 * at * self.inv_df) * pdf * self.tail_ratio_r(at, z, w);
            let s = 0.5 * iz;
            (s, 1.0 - s)
        };
        if t < 0.0 { (small, big) } else { (big, small) }
    }
}

/// Standard Student-$t$ PPF for $p \in (0, 1)$ without center or tail cancellation.
fn standard_student_t_ppf(df: f64, p: f64) -> f64 {
    if p > 0.0 && p < 1.0 {
        if p == 0.5 {
            return 0.0;
        }
        StudentTKernel::new(df).standard_ppf(p)
    } else {
        student_t_ppf_special(p)
    }
}

/// Exact standard Student-$t$ CDF and SF for $t \in \mathbb{R}$.
fn standard_student_t_cdf(df: f64, t: f64) -> f64 {
    if t.is_nan() {
        return f64::NAN;
    }
    if t == f64::NEG_INFINITY {
        return 0.0;
    }
    if t == f64::INFINITY {
        return 1.0;
    }
    if t == 0.0 {
        return 0.5;
    }
    let t2 = t * t;
    if t2 <= df {
        let u = t2 / (df + t2);
        if t < 0.0 {
            0.5 * betaincc(0.5, 0.5 * df, u)
        } else if u <= 1.5 / (0.5 * df + 2.5) {
            0.5 + 0.5 * betainc(0.5, 0.5 * df, u)
        } else {
            1.0 - 0.5 * betaincc(0.5, 0.5 * df, u)
        }
    } else {
        let z = df / (df + t2);
        if t < 0.0 {
            0.5 * betainc(0.5 * df, 0.5, z)
        } else {
            1.0 - 0.5 * betainc(0.5 * df, 0.5, z)
        }
    }
}

/// Simultaneous standard Student-$t$ `(cdf, sf)` pair via a single incomplete-beta evaluation.
fn standard_student_t_cdf_sf(df: f64, t: f64) -> (f64, f64) {
    if t.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if t == f64::NEG_INFINITY {
        return (0.0, 1.0);
    }
    if t == f64::INFINITY {
        return (1.0, 0.0);
    }
    if t == 0.0 {
        return (0.5, 0.5);
    }
    let t2 = t * t;
    let (small, big) = if t2 <= df {
        let u = t2 / (df + t2);
        if u <= 1.5 / (0.5 * df + 2.5) {
            let half = 0.5 * betainc(0.5, 0.5 * df, u);
            (0.5 - half, 0.5 + half)
        } else {
            let small = 0.5 * betaincc(0.5, 0.5 * df, u);
            (small, 1.0 - small)
        }
    } else {
        let z = df / (df + t2);
        let small = 0.5 * betainc(0.5 * df, 0.5, z);
        (small, 1.0 - small)
    };
    if t < 0.0 { (small, big) } else { (big, small) }
}

fn standard_student_t_sf(df: f64, t: f64) -> f64 {
    standard_student_t_cdf(df, -t)
}

/// Evaluate numerical differential entropy $-\int f(x) \ln f(x)\,dx$ over the full
/// distribution support via quantile-knot splitting and scale-adapted semi-infinite
/// Gauss-Kronrod quadrature.
fn numeric_entropy<D: ContinuousDist>(dist: &D) -> f64 {
    let (lo, hi) = dist.support();
    let integrand = |x: f64| -> f64 {
        let lp = dist.log_pdf(x);
        if !lp.is_finite() || lp < -740.0 {
            0.0
        } else {
            -lp.exp() * lp
        }
    };

    let mut knots = Vec::with_capacity(9);
    knots.push(lo);
    let candidates = [
        dist.ppf(1e-6),
        dist.ppf(1e-3),
        dist.ppf(0.1),
        dist.ppf(0.5),
        dist.isf(0.1),
        dist.isf(1e-3),
        dist.isf(1e-6),
    ];
    for q in candidates {
        if q.is_finite() && q < hi && knots.last().is_some_and(|&prev| q > prev) {
            knots.push(q);
        }
    }
    if knots.last().is_some_and(|&prev| hi > prev) {
        knots.push(hi);
    }

    let mut total = 0.0;
    for (idx, w) in knots.windows(2).enumerate() {
        let a = w[0];
        let b = w[1];
        let val = if !a.is_finite() && b.is_finite() {
            let raw_s = knots
                .get(idx + 2)
                .copied()
                .filter(|v| v.is_finite())
                .map_or(1.0, |next| (next - b).abs());
            let s = if raw_s > 0.0 && raw_s.is_finite() {
                raw_s
            } else {
                1.0
            };
            quad_adaptive(
                |u| s * integrand(b - s * u),
                0.0,
                f64::INFINITY,
                1e-13,
                1e-12,
                192,
            )
            .0
        } else if a.is_finite() && !b.is_finite() {
            let raw_s = idx
                .checked_sub(1)
                .and_then(|p| knots.get(p).copied())
                .filter(|v| v.is_finite())
                .map_or(1.0, |prev| (a - prev).abs());
            let s = if raw_s > 0.0 && raw_s.is_finite() {
                raw_s
            } else {
                1.0
            };
            quad_adaptive(
                |u| s * integrand(a + s * u),
                0.0,
                f64::INFINITY,
                1e-13,
                1e-12,
                192,
            )
            .0
        } else {
            quad_adaptive(integrand, a, b, 1e-13, 1e-12, 192).0
        };
        total += val;
    }
    total
}

// =============================================================================
// 1. Core & Location-Scale Distributions
// =============================================================================

/// Normal (Gaussian) distribution $\mathcal{N}(\mu, \sigma^2)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Normal {
    mu: f64,
    sigma: f64,
}

impl Normal {
    /// Construct $\mathcal{N}(\mu, \sigma^2)$ with finite `mu` and strictly positive `sigma`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(mu: f64, sigma: f64) -> SoResult<Self> {
        validate_finite_scalar("mu", mu)?;
        validate_positive("sigma", sigma)?;
        Ok(Self { mu, sigma })
    }

    /// Standard normal distribution $\mathcal{N}(0, 1)$.
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            mu: 0.0,
            sigma: 1.0,
        }
    }

    /// Mean parameter $\mu$.
    #[must_use]
    pub const fn mu(&self) -> f64 {
        self.mu
    }

    /// Standard deviation parameter $\sigma > 0$.
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }
}

impl ContinuousDist for Normal {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let z = (x - self.mu) / self.sigma;
        -0.5 * z * z - self.sigma.ln() - HALF_LN_2PI
    }

    fn cdf(&self, x: f64) -> f64 {
        norm_cdf((x - self.mu) / self.sigma)
    }

    fn sf(&self, x: f64) -> f64 {
        norm_sf((x - self.mu) / self.sigma)
    }

    fn log_cdf(&self, x: f64) -> f64 {
        log_ndtr((x - self.mu) / self.sigma)
    }

    fn log_sf(&self, x: f64) -> f64 {
        log_norm_sf((x - self.mu) / self.sigma)
    }

    fn ppf(&self, p: f64) -> f64 {
        let z = norm_ppf(p);
        if z.is_finite() {
            self.mu + self.sigma * z
        } else {
            z
        }
    }

    fn isf(&self, q: f64) -> f64 {
        let z = norm_isf(q);
        if z.is_finite() {
            self.mu + self.sigma * z
        } else {
            z
        }
    }

    fn mean(&self) -> Option<f64> {
        Some(self.mu)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.sigma * self.sigma)
    }

    fn skewness(&self) -> Option<f64> {
        Some(0.0)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(0.0)
    }

    fn entropy(&self) -> f64 {
        0.5 + HALF_LN_2PI + self.sigma.ln()
    }

    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        self.mu + self.sigma * rng.standard_normal()
    }
}

/// Log-Normal distribution: $\ln X \sim \mathcal{N}(\mu, \sigma^2)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LogNormal {
    mu: f64,
    sigma: f64,
}

impl LogNormal {
    /// Construct $\text{LogNormal}(\mu, \sigma)$ with finite `mu` and `sigma > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(mu: f64, sigma: f64) -> SoResult<Self> {
        validate_finite_scalar("mu", mu)?;
        validate_positive("sigma", sigma)?;
        Ok(Self { mu, sigma })
    }

    /// Log-scale location $\mu$.
    #[must_use]
    pub const fn mu(&self) -> f64 {
        self.mu
    }

    /// Log-scale standard deviation $\sigma > 0$.
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }
}

impl ContinuousDist for LogNormal {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let lx = x.ln();
        let z = (lx - self.mu) / self.sigma;
        -lx - self.sigma.ln() - HALF_LN_2PI - 0.5 * z * z
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return 1.0;
        }
        norm_cdf((x.ln() - self.mu) / self.sigma)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        if x.is_infinite() {
            return 0.0;
        }
        norm_sf((x.ln() - self.mu) / self.sigma)
    }

    fn log_cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        if x.is_infinite() {
            return 0.0;
        }
        log_ndtr((x.ln() - self.mu) / self.sigma)
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        log_norm_sf((x.ln() - self.mu) / self.sigma)
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return 0.0;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        (self.mu + self.sigma * norm_ppf(p)).exp()
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
        (self.mu + self.sigma * norm_isf(q)).exp()
    }

    fn mean(&self) -> Option<f64> {
        Some((self.mu + 0.5 * self.sigma * self.sigma).exp())
    }

    fn variance(&self) -> Option<f64> {
        let s2 = self.sigma * self.sigma;
        Some(s2.exp_m1() * (2.0 * self.mu + s2).exp())
    }

    fn skewness(&self) -> Option<f64> {
        let s2 = self.sigma * self.sigma;
        Some((s2.exp() + 2.0) * s2.exp_m1().sqrt())
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let s2 = self.sigma * self.sigma;
        Some((4.0 * s2).exp_m1() + 2.0 * (3.0 * s2).exp_m1() + 3.0 * (2.0 * s2).exp_m1())
    }

    fn entropy(&self) -> f64 {
        self.mu + 0.5 + HALF_LN_2PI + self.sigma.ln()
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        (self.mu + self.sigma * rng.standard_normal()).exp()
    }
}

/// Half-Normal distribution $|Z|$ for $Z \sim \mathcal{N}(0, \sigma^2)$ on $[0, \infty)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HalfNormal {
    sigma: f64,
}

impl HalfNormal {
    /// Construct $\text{HalfNormal}(\sigma)$ with `sigma > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid `sigma`.
    pub fn new(sigma: f64) -> SoResult<Self> {
        validate_positive("sigma", sigma)?;
        Ok(Self { sigma })
    }

    /// Scale parameter $\sigma > 0$.
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }
}

impl ContinuousDist for HalfNormal {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let z = x / self.sigma;
        LN_2 - self.sigma.ln() - HALF_LN_2PI - 0.5 * z * z
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return 1.0;
        }
        erf(x / (self.sigma * SQRT_2))
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        if x.is_infinite() {
            return 0.0;
        }
        erfc(x / (self.sigma * SQRT_2))
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        LN_2 + log_norm_sf(x / self.sigma)
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return 0.0;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        self.sigma * SQRT_2 * erfinv(p)
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
        self.sigma * SQRT_2 * erfcinv(q)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.sigma * FRAC_2_PI.sqrt())
    }

    fn variance(&self) -> Option<f64> {
        Some(self.sigma * self.sigma * (1.0 - FRAC_2_PI))
    }

    fn skewness(&self) -> Option<f64> {
        Some(SQRT_2 * (4.0 - PI) / (PI - 2.0).powf(1.5))
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let pm2 = PI - 2.0;
        Some(8.0 * (PI - 3.0) / (pm2 * pm2))
    }

    fn entropy(&self) -> f64 {
        0.5 * (0.5 * PI * E).ln() + self.sigma.ln()
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        self.sigma * rng.standard_normal().abs()
    }
}

/// Truncated Normal distribution $\mathcal{N}(\mu, \sigma^2)$ restricted to $[\text{low}, \text{high}]$.
///
/// Supports one-sided (`low = -inf` or `high = +inf`) and two-sided truncation, with
/// log-space normalization via [`so_special::logsubexp`] to avoid cancellation in far tails.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TruncatedNormal {
    mu: f64,
    sigma: f64,
    low: f64,
    high: f64,
}

impl TruncatedNormal {
    /// Construct a truncated normal distribution on `[low, high]`.
    ///
    /// `low` may be `f64::NEG_INFINITY` and `high` may be `f64::INFINITY`, provided `low < high`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(mu: f64, sigma: f64, low: f64, high: f64) -> SoResult<Self> {
        validate_finite_scalar("mu", mu)?;
        validate_positive("sigma", sigma)?;
        if low.is_nan() || low == f64::INFINITY {
            return Err(SoError::InvalidInput(format!(
                "TruncatedNormal `low` must be finite or -inf, got {low}"
            )));
        }
        if high.is_nan() || high == f64::NEG_INFINITY {
            return Err(SoError::InvalidInput(format!(
                "TruncatedNormal `high` must be finite or +inf, got {high}"
            )));
        }
        if low >= high {
            return Err(SoError::InvalidInput(format!(
                "TruncatedNormal requires low < high, got [{low}, {high}]"
            )));
        }
        Ok(Self {
            mu,
            sigma,
            low,
            high,
        })
    }

    /// Underlying normal mean $\mu$.
    #[must_use]
    pub const fn mu(&self) -> f64 {
        self.mu
    }

    /// Underlying normal scale $\sigma > 0$.
    #[must_use]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Lower truncation bound.
    #[must_use]
    pub const fn low(&self) -> f64 {
        self.low
    }

    /// Upper truncation bound.
    #[must_use]
    pub const fn high(&self) -> f64 {
        self.high
    }

    #[inline]
    fn std_bounds(&self) -> (f64, f64) {
        let a = if self.low.is_infinite() {
            f64::NEG_INFINITY
        } else {
            (self.low - self.mu) / self.sigma
        };
        let b = if self.high.is_infinite() {
            f64::INFINITY
        } else {
            (self.high - self.mu) / self.sigma
        };
        (a, b)
    }

    #[inline]
    fn boundary_ratios(&self) -> (f64, f64, f64, f64, f64) {
        let (a, b) = self.std_bounds();
        let log_z = log_normal_interval_mass(a, b);
        let alpha = if a.is_finite() {
            (-0.5 * a * a - HALF_LN_2PI - log_z).exp()
        } else {
            0.0
        };
        let beta = if b.is_finite() {
            (-0.5 * b * b - HALF_LN_2PI - log_z).exp()
        } else {
            0.0
        };
        (a, b, log_z, alpha, beta)
    }

    /// Midpoint-shifted 16-point Gauss-Legendre central moments `(mean_z, var_z, skew, ekurt)`
    /// Cancellation-free shifted 32-point Gauss–Legendre quadrature for standardized moments
    /// on narrow or far-tail finite intervals `[a, b]`, eliminating endpoint subtraction
    /// cancellation even where $\Phi(a) = 0$ in binary64.
    fn narrow_tail_moments(&self) -> Option<(f64, f64, f64, f64)> {
        let (a, b) = self.std_bounds();
        if !(a.is_finite() && b.is_finite()) {
            return None;
        }
        let width = b - a;
        let mid = 0.5 * (a + b);
        let far_tail = a >= 6.0 || b <= -6.0;
        if !far_tail && width * (1.0 + mid.abs()) >= 0.75 {
            return None;
        }

        // Shift coordinates to the maximum-density point t0 in [a, b] so the log-weight
        // -0.5 * (t^2 - t0^2) <= 0 everywhere (max weight = 1.0, zero overflow/underflow).
        // On far tails (|t0| >= 6), split at 40 / |t0| so 32-pt GL resolves the exponential
        // boundary layer to full binary64 precision even for wide intervals [20, 1000].
        let (t0, sign, lo_s, hi_s) = if a >= 6.0 {
            (a, 1.0_f64, 0.0_f64, width)
        } else if b <= -6.0 {
            // Mirror [-b, -a] -> positive tail, then negate mean and skewness at the end.
            (-b, -1.0_f64, 0.0_f64, width)
        } else {
            (mid, 1.0_f64, -0.5 * width, 0.5 * width)
        };

        let mut segs: [(f64, f64); 2] = [(lo_s, hi_s), (0.0, 0.0)];
        let mut n_segs = 1usize;
        if far_tail {
            let cut = (40.0 / t0.abs()).min(hi_s);
            if cut < hi_s {
                segs[0] = (0.0, cut);
                segs[1] = (cut, hi_s);
                n_segs = 2;
            }
        }

        let (xi, wi) = gauss_legendre_nodes_weights(32);
        let mut s_vals = Vec::with_capacity(32 * n_segs);
        let mut q_vals = Vec::with_capacity(32 * n_segs);
        let mut z_norm = 0.0_f64;
        let mut s_sum = 0.0_f64;

        for &(seg_a, seg_b) in &segs[..n_segs] {
            let half = 0.5 * (seg_b - seg_a);
            let center = 0.5 * (seg_a + seg_b);
            for i in 0..32 {
                let s = center + half * xi[i];
                let expo = -t0 * s - 0.5 * s * s;
                let q = if expo < -745.0 {
                    0.0
                } else {
                    half * wi[i] * expo.exp()
                };
                s_vals.push(s);
                q_vals.push(q);
                z_norm += q;
                s_sum += q * s;
            }
        }
        if !(z_norm > 0.0 && z_norm.is_finite()) {
            return None;
        }
        let s_bar = s_sum / z_norm;
        let mut mu2 = 0.0_f64;
        let mut mu3 = 0.0_f64;
        let mut mu4 = 0.0_f64;
        for (&s, &q) in s_vals.iter().zip(q_vals.iter()) {
            let d = s - s_bar;
            let d2 = d * d;
            mu2 += q * d2;
            mu3 += q * d2 * d;
            mu4 += q * d2 * d2;
        }
        mu2 /= z_norm;
        mu3 /= z_norm;
        mu4 /= z_norm;
        if !(mu2 > 0.0 && mu2.is_finite()) {
            return None;
        }
        let mean_z = sign * (t0 + s_bar);
        let skew = sign * (mu3 / mu2.powf(1.5));
        let ekurt = mu4 / (mu2 * mu2) - 3.0;
        Some((mean_z, mu2, skew, ekurt))
    }
}

impl ContinuousDist for TruncatedNormal {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if !(self.low..=self.high).contains(&x) || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let (a, b) = self.std_bounds();
        let log_z = log_normal_interval_mass(a, b);
        let z = (x - self.mu) / self.sigma;
        -0.5 * z * z - HALF_LN_2PI - self.sigma.ln() - log_z
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= self.low {
            return 0.0;
        }
        if x >= self.high {
            return 1.0;
        }
        self.log_cdf(x).exp().clamp(0.0, 1.0)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= self.low {
            return 1.0;
        }
        if x >= self.high {
            return 0.0;
        }
        self.log_sf(x).exp().clamp(0.0, 1.0)
    }

    fn log_cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= self.low {
            return f64::NEG_INFINITY;
        }
        if x >= self.high {
            return 0.0;
        }
        let (a, b) = self.std_bounds();
        let z = (x - self.mu) / self.sigma;
        let log_z = log_normal_interval_mass(a, b);
        let log_left = log_normal_interval_mass(a, z);
        let log_right = log_normal_interval_mass(z, b);
        if log_left <= log_right {
            (log_left - log_z).min(0.0)
        } else {
            let log_sf = (log_right - log_z).min(0.0);
            log1mexp(log_sf)
        }
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= self.low {
            return 0.0;
        }
        if x >= self.high {
            return f64::NEG_INFINITY;
        }
        let (a, b) = self.std_bounds();
        let z = (x - self.mu) / self.sigma;
        let log_z = log_normal_interval_mass(a, b);
        let log_left = log_normal_interval_mass(a, z);
        let log_right = log_normal_interval_mass(z, b);
        if log_right <= log_left {
            (log_right - log_z).min(0.0)
        } else {
            let log_cdf = (log_left - log_z).min(0.0);
            log1mexp(log_cdf)
        }
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return self.low;
        }
        if p == 1.0 {
            return self.high;
        }
        let (a, b) = self.std_bounds();
        let z = if a >= 0.0 {
            let log_sf_a = log_norm_sf(a);
            if log_sf_a > -650.0 {
                let sf_a = norm_sf(a);
                let sf_b = norm_sf(b);
                let target_sf = (1.0 - p) * sf_a + p * sf_b;
                norm_isf(target_sf)
            } else {
                let init = if b.is_finite() {
                    0.5 * (a + b)
                } else {
                    a + 1.0
                };
                return invert_cdf_bracketed(
                    |xv| self.cdf(xv),
                    |xv| self.pdf(xv),
                    p,
                    self.mu + self.sigma * init,
                    self.low,
                    self.high,
                );
            }
        } else if b <= 0.0 {
            let log_cdf_b = log_ndtr(b);
            if log_cdf_b > -650.0 {
                let cdf_a = norm_cdf(a);
                let cdf_b = norm_cdf(b);
                let target_cdf = (1.0 - p) * cdf_a + p * cdf_b;
                norm_ppf(target_cdf)
            } else {
                let init = if a.is_finite() {
                    0.5 * (a + b)
                } else {
                    b - 1.0
                };
                return invert_cdf_bracketed(
                    |xv| self.cdf(xv),
                    |xv| self.pdf(xv),
                    p,
                    self.mu + self.sigma * init,
                    self.low,
                    self.high,
                );
            }
        } else {
            let z_mass = log_normal_interval_mass(a, b).exp();
            if p <= 0.5 {
                norm_ppf(norm_cdf(a) + p * z_mass)
            } else {
                norm_isf(norm_sf(b) + (1.0 - p) * z_mass)
            }
        };
        (self.mu + self.sigma * z).clamp(self.low, self.high)
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return self.high;
        }
        if q == 1.0 {
            return self.low;
        }
        let (a, b) = self.std_bounds();
        let z = if a >= 0.0 {
            if log_norm_sf(a) > -650.0 {
                let sf_a = norm_sf(a);
                let sf_b = norm_sf(b);
                norm_isf(q * sf_a + (1.0 - q) * sf_b)
            } else {
                let init = if b.is_finite() {
                    0.5 * (a + b)
                } else {
                    a + 1.0
                };
                return invert_sf_bracketed(
                    |xv| self.sf(xv),
                    |xv| self.pdf(xv),
                    q,
                    self.mu + self.sigma * init,
                    self.low,
                    self.high,
                );
            }
        } else if b <= 0.0 {
            if log_ndtr(b) > -650.0 {
                let cdf_a = norm_cdf(a);
                let cdf_b = norm_cdf(b);
                norm_ppf(q * cdf_a + (1.0 - q) * cdf_b)
            } else {
                let init = if a.is_finite() {
                    0.5 * (a + b)
                } else {
                    b - 1.0
                };
                return invert_sf_bracketed(
                    |xv| self.sf(xv),
                    |xv| self.pdf(xv),
                    q,
                    self.mu + self.sigma * init,
                    self.low,
                    self.high,
                );
            }
        } else {
            let z_mass = log_normal_interval_mass(a, b).exp();
            if q <= 0.5 {
                norm_isf(norm_sf(b) + q * z_mass)
            } else {
                norm_ppf(norm_cdf(a) + (1.0 - q) * z_mass)
            }
        };
        (self.mu + self.sigma * z).clamp(self.low, self.high)
    }

    fn mean(&self) -> Option<f64> {
        if let Some((mean_z, _, _, _)) = self.narrow_tail_moments() {
            return Some(self.mu + self.sigma * mean_z);
        }
        let (_, _, _, alpha, beta) = self.boundary_ratios();
        Some(self.mu + self.sigma * (alpha - beta))
    }

    fn variance(&self) -> Option<f64> {
        if let Some((_, var_z, _, _)) = self.narrow_tail_moments() {
            return Some(self.sigma * (self.sigma * var_z));
        }
        let (a, b, _, alpha, beta) = self.boundary_ratios();
        let a_term = if a.is_finite() { a * alpha } else { 0.0 };
        let b_term = if b.is_finite() { b * beta } else { 0.0 };
        let m1 = alpha - beta;
        let v0 = (1.0 + a_term - b_term - m1 * m1).max(0.0);
        Some(self.sigma * self.sigma * v0)
    }

    fn skewness(&self) -> Option<f64> {
        if let Some((_, _, skew, _)) = self.narrow_tail_moments() {
            return Some(skew);
        }
        let (a, b, _, alpha, beta) = self.boundary_ratios();
        let a_p = |p: i32| {
            if a.is_finite() {
                a.powi(p) * alpha
            } else {
                0.0
            }
        };
        let b_p = |p: i32| if b.is_finite() { b.powi(p) * beta } else { 0.0 };
        let m1 = alpha - beta;
        let m2 = 1.0 + a_p(1) - b_p(1);
        let m3 = 2.0 * m1 + a_p(2) - b_p(2);
        let m4 = 3.0 * m2 + a_p(3) - b_p(3);
        Some(raw_moments_to_skew_ekurt(m1, m2, m3, m4).0)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if let Some((_, _, _, ekurt)) = self.narrow_tail_moments() {
            return Some(ekurt);
        }
        let (a, b, _, alpha, beta) = self.boundary_ratios();
        let a_p = |p: i32| {
            if a.is_finite() {
                a.powi(p) * alpha
            } else {
                0.0
            }
        };
        let b_p = |p: i32| if b.is_finite() { b.powi(p) * beta } else { 0.0 };
        let m1 = alpha - beta;
        let m2 = 1.0 + a_p(1) - b_p(1);
        let m3 = 2.0 * m1 + a_p(2) - b_p(2);
        let m4 = 3.0 * m2 + a_p(3) - b_p(3);
        Some(raw_moments_to_skew_ekurt(m1, m2, m3, m4).1)
    }

    fn entropy(&self) -> f64 {
        let (a, b, log_z, alpha, beta) = self.boundary_ratios();
        let a_term = if a.is_finite() { a * alpha } else { 0.0 };
        let b_term = if b.is_finite() { b * beta } else { 0.0 };
        0.5 + HALF_LN_2PI + self.sigma.ln() + log_z + 0.5 * (a_term - b_term)
    }

    fn support(&self) -> (f64, f64) {
        (self.low, self.high)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let (a, b) = self.std_bounds();
        // Fast direct normal rejection when acceptance probability > 0.25.
        if a <= 0.0 && b >= 0.0 && log_normal_interval_mass(a, b) > -1.38 {
            loop {
                let z = rng.standard_normal();
                if (a..=b).contains(&z) {
                    return self.mu + self.sigma * z;
                }
            }
        }
        // Robert (1995) shifted-exponential rejection for extreme far one-sided tails.
        if a > 35.0 && b == f64::INFINITY {
            let lam = 0.5 * (a + (a * a + 4.0).sqrt());
            loop {
                let z = a + rng.standard_exponential() / lam;
                let diff = z - lam;
                if rng.next_f64() <= (-0.5 * diff * diff).exp() {
                    return self.mu + self.sigma * z;
                }
            }
        }
        if b < -35.0 && a == f64::NEG_INFINITY {
            let a_pos = -b;
            let lam = 0.5 * (a_pos + (a_pos * a_pos + 4.0).sqrt());
            loop {
                let z = a_pos + rng.standard_exponential() / lam;
                let diff = z - lam;
                if rng.next_f64() <= (-0.5 * diff * diff).exp() {
                    return self.mu - self.sigma * z;
                }
            }
        }
        self.ppf(rng.next_f64_open01())
    }
}

/// Serializable parameter wire representation for [`StudentT`].
#[derive(Serialize, Deserialize)]
struct StudentTParams {
    df: f64,
    loc: f64,
    scale: f64,
}

/// Student's $t$ distribution with degrees of freedom $\nu > 0$, location $\mu$, and scale $s > 0$.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(try_from = "StudentTParams", into = "StudentTParams")]
pub struct StudentT {
    df: f64,
    loc: f64,
    scale: f64,
    ln_scale: f64,
    kernel: StudentTKernel,
}

impl PartialEq for StudentT {
    fn eq(&self, other: &Self) -> bool {
        self.df == other.df && self.loc == other.loc && self.scale == other.scale
    }
}

impl From<StudentT> for StudentTParams {
    fn from(dist: StudentT) -> Self {
        Self {
            df: dist.df,
            loc: dist.loc,
            scale: dist.scale,
        }
    }
}

impl TryFrom<StudentTParams> for StudentT {
    type Error = SoError;

    fn try_from(params: StudentTParams) -> Result<Self, Self::Error> {
        Self::with_loc_scale(params.df, params.loc, params.scale)
    }
}

impl StudentT {
    /// Construct a standard Student-$t$ distribution ($\mu = 0, s = 1$) with `df > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `df <= 0`.
    pub fn new(df: f64) -> SoResult<Self> {
        Self::with_loc_scale(df, 0.0, 1.0)
    }

    /// Construct a location-scale Student-$t$ distribution with `df > 0`, finite `loc`, `scale > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn with_loc_scale(df: f64, loc: f64, scale: f64) -> SoResult<Self> {
        validate_positive("df", df)?;
        validate_finite_scalar("loc", loc)?;
        validate_positive("scale", scale)?;
        Ok(Self {
            df,
            loc,
            scale,
            ln_scale: scale.ln(),
            kernel: StudentTKernel::new(df),
        })
    }

    /// Degrees of freedom $\nu > 0$.
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }

    /// Location parameter $\mu$.
    #[must_use]
    pub const fn loc(&self) -> f64 {
        self.loc
    }

    /// Scale parameter $s > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Evaluate `(cdf(x), sf(x))` simultaneously from a single kernel evaluation.
    #[inline]
    #[must_use]
    pub fn cdf_sf_pair(&self, x: f64) -> (f64, f64) {
        let z = (x - self.loc) / self.scale;
        if self.df == 1.0 || self.df == 2.0 || self.kernel.small_int_df > 0 {
            self.kernel.eval_int_cdf_sf(z)
        } else {
            standard_student_t_cdf_sf(self.df, z)
        }
    }

    /// Simultaneously evaluate `ppf(p)` and `isf(p)` for every probability in `ps`.
    ///
    /// Exploits exact Student-$t$ symmetry around `loc` to compute both quantiles from a
    /// single standard-quantile evaluation per element.
    pub fn ppf_isf_slice(&self, ps: &[f64], out_ppf: &mut [f64], out_isf: &mut [f64]) {
        let len = ps.len().min(out_ppf.len()).min(out_isf.len());
        if self.loc == 0.0 && self.scale == 1.0 {
            for ((dst_p, dst_i), &p) in out_ppf[..len]
                .iter_mut()
                .zip(out_isf[..len].iter_mut())
                .zip(ps[..len].iter())
            {
                let t = self.kernel.standard_ppf(p);
                *dst_p = t;
                *dst_i = 0.0 - t;
            }
        } else {
            for ((dst_p, dst_i), &p) in out_ppf[..len]
                .iter_mut()
                .zip(out_isf[..len].iter_mut())
                .zip(ps[..len].iter())
            {
                let t = self.kernel.standard_ppf(p);
                let neg_t = -t;
                *dst_p = if t.is_finite() {
                    self.loc + self.scale * t
                } else {
                    t
                };
                *dst_i = if neg_t.is_finite() {
                    self.loc + self.scale * neg_t
                } else {
                    neg_t
                };
            }
        }
    }
}

impl ContinuousDist for StudentT {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let t = (x - self.loc) / self.scale;
        let at = t.abs();
        let s0 = at * self.kernel.inv_sqrt_df;
        let ln_tail = if s0 <= 1e-8 {
            // Dimensionless s0^2 <= 1e-16: ln(1 + s0^2) = s0^2 to < 0.5 ULP with zero underflow.
            -0.5 * (at * at) * (1.0 + self.kernel.inv_df)
        } else if s0 > 1e150 {
            let ln_s0 = s0.ln();
            -(ln_s0 * self.df + ln_s0)
        } else {
            let l1p = (s0 * s0).ln_1p();
            -0.5 * (l1p * self.df + l1p)
        };
        self.kernel.ln_pdf_const - self.ln_scale + ln_tail
    }

    fn cdf(&self, x: f64) -> f64 {
        let z = (x - self.loc) / self.scale;
        if self.df == 1.0 || self.df == 2.0 || self.kernel.small_int_df > 0 {
            self.kernel.eval_int_cdf_sf(z).0
        } else {
            standard_student_t_cdf(self.df, z)
        }
    }

    fn sf(&self, x: f64) -> f64 {
        let z = (x - self.loc) / self.scale;
        if self.df == 1.0 || self.df == 2.0 || self.kernel.small_int_df > 0 {
            self.kernel.eval_int_cdf_sf(z).1
        } else {
            standard_student_t_sf(self.df, z)
        }
    }

    fn ppf(&self, p: f64) -> f64 {
        let t = self.kernel.standard_ppf(p);
        if t.is_finite() {
            self.loc + self.scale * t
        } else {
            t
        }
    }

    fn isf(&self, q: f64) -> f64 {
        let t = -self.kernel.standard_ppf(q);
        if t.is_finite() {
            self.loc + self.scale * t
        } else {
            t
        }
    }

    fn mean(&self) -> Option<f64> {
        if self.df > 1.0 { Some(self.loc) } else { None }
    }

    fn variance(&self) -> Option<f64> {
        if self.df > 2.0 {
            Some(self.scale * self.scale * self.df / (self.df - 2.0))
        } else {
            None
        }
    }

    fn skewness(&self) -> Option<f64> {
        if self.df > 3.0 { Some(0.0) } else { None }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.df > 4.0 {
            Some(6.0 / (self.df - 4.0))
        } else {
            None
        }
    }

    fn entropy(&self) -> f64 {
        let nu = self.df;
        self.ln_scale + 0.5 * (nu + 1.0) * (digamma(0.5 * (nu + 1.0)) - digamma(0.5 * nu))
            - self.kernel.ln_pdf_const
    }

    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let z = rng.standard_normal();
        let v = 2.0 * sample_standard_gamma(0.5 * self.df, rng);
        self.loc + self.scale * z / (v / self.df).sqrt()
    }
}

/// Noncentral Student's $t$ distribution with degrees of freedom $\nu > 0$ and
/// noncentrality parameter $\delta \in \mathbb{R}$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoncentralT {
    df: f64,
    nc: f64,
}

impl NoncentralT {
    /// Construct $\text{NoncentralT}(\nu, \delta)$ with `df > 0` and finite `nc`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(df: f64, nc: f64) -> SoResult<Self> {
        validate_positive("df", df)?;
        validate_finite_scalar("nc", nc)?;
        Ok(Self { df, nc })
    }

    /// Degrees of freedom $\nu > 0$.
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }

    /// Noncentrality parameter $\delta$.
    #[must_use]
    pub const fn nc(&self) -> f64 {
        self.nc
    }

    #[inline]
    fn c_nu(&self) -> f64 {
        let nu = self.df;
        if nu > 1e5 {
            let inv = 1.0 / nu;
            1.0 + inv * (0.75 + inv * (25.0 / 32.0 + inv * (105.0 / 128.0)))
        } else {
            (0.5 * (0.5 * nu).ln() + lgamma(0.5 * (nu - 1.0)) - lgamma(0.5 * nu)).exp()
        }
    }
}

impl ContinuousDist for NoncentralT {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let nu = self.df;
        let nc = self.nc;
        if nc == 0.0 {
            return lgamma(0.5 * (nu + 1.0))
                - lgamma(0.5 * nu)
                - 0.5 * (nu * PI).ln()
                - 0.5 * (nu + 1.0) * (x * x / nu).ln_1p();
        }
        if x == 0.0 {
            return lgamma(0.5 * (nu + 1.0))
                - lgamma(0.5 * nu)
                - 0.5 * (nu * PI).ln()
                - 0.5 * nc * nc;
        }

        // Exact strictly positive log-shifted integral representation:
        // f(x) = [2^(1 - nu/2) / (sqrt(2*pi*nu) * Gamma(nu/2))] * a^(-(nu+1)/2)
        //        * exp(-nc^2 * nu / (2*(nu + x^2))) * int_0^inf u^nu * exp(-0.5*(u - b)^2) du
        let sqrt_nu = nu.sqrt();
        let r = x.hypot(sqrt_nu);
        let a_ln = if x.abs() > 1e7 * sqrt_nu {
            2.0 * r.ln() - nu.ln()
        } else {
            (x * x / nu).ln_1p()
        };
        let b = (x / r) * nc;
        let ratio_nu = sqrt_nu / r;
        let u_star = 0.5 * (b + (b * b + 4.0 * nu).sqrt());
        let peak_log = nu * u_star.ln() - 0.5 * (u_star - b) * (u_star - b);

        let integrand = |u: f64| -> f64 {
            if u <= 0.0 {
                return 0.0;
            }
            let lv = nu * u.ln() - 0.5 * (u - b) * (u - b) - peak_log;
            if lv < -745.0 { 0.0 } else { lv.exp() }
        };

        let lo = (u_star - 12.0).max(0.0);
        let hi = u_star + 12.0;
        let integral = if u_star > lo && u_star < hi {
            let (i1, _) = quad_adaptive(integrand, lo, u_star, 0.0, 1e-13, 64);
            let (i2, _) = quad_adaptive(integrand, u_star, hi, 0.0, 1e-13, 64);
            i1 + i2
        } else {
            quad_adaptive(integrand, lo, hi, 0.0, 1e-13, 96).0
        };

        let pre = (1.0 - 0.5 * nu) * LN_2
            - HALF_LN_2PI
            - 0.5 * nu.ln()
            - lgamma(0.5 * nu)
            - 0.5 * (nu + 1.0) * a_ln
            - 0.5 * nc * nc * ratio_nu * ratio_nu;
        pre + peak_log + integral.ln()
    }

    fn cdf(&self, x: f64) -> f64 {
        nct_cdf(x, self.df, self.nc)
    }

    fn sf(&self, x: f64) -> f64 {
        // Exact symmetry P(T_{nu, nc} > x) = P(T_{nu, -nc} <= -x) avoids upper-tail cancellation.
        nct_cdf(-x, self.df, -self.nc)
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if self.nc == 0.0 {
            return standard_student_t_ppf(self.df, p);
        }
        if p > 0.5 {
            return self.isf(1.0 - p);
        }
        let init = self.nc + norm_ppf(p.clamp(1e-15, 1.0 - 1e-15));
        invert_cdf_bracketed(
            |x| self.cdf(x),
            |x| self.pdf(x),
            p,
            init,
            f64::NEG_INFINITY,
            f64::INFINITY,
        )
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if self.nc == 0.0 {
            return -standard_student_t_ppf(self.df, q);
        }
        if q > 0.5 {
            return self.ppf(1.0 - q);
        }
        let init = self.nc + norm_isf(q.clamp(1e-15, 1.0 - 1e-15));
        invert_sf_bracketed(
            |x| self.sf(x),
            |x| self.pdf(x),
            q,
            init,
            f64::NEG_INFINITY,
            f64::INFINITY,
        )
    }

    fn mean(&self) -> Option<f64> {
        if self.df > 1.0 {
            Some(self.nc * self.c_nu())
        } else {
            None
        }
    }

    fn variance(&self) -> Option<f64> {
        if self.df > 2.0 {
            let m1 = self.nc * self.c_nu();
            let m2 = self.df * (1.0 + self.nc * self.nc) / (self.df - 2.0);
            Some((m2 - m1 * m1).max(0.0))
        } else {
            None
        }
    }

    fn skewness(&self) -> Option<f64> {
        if self.df > 3.0 {
            let nu = self.df;
            let nc = self.nc;
            let m1 = nc * self.c_nu();
            let m2 = nu * (1.0 + nc * nc) / (nu - 2.0);
            let m3 = m1 * nu * (nc * nc + 3.0) / (nu - 3.0);
            let var = (m2 - m1 * m1).max(0.0);
            let mu3 = m3 - 3.0 * m1 * m2 + 2.0 * m1.powi(3);
            Some(mu3 / var.powf(1.5))
        } else {
            None
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.df > 4.0 {
            let nu = self.df;
            let nc = self.nc;
            let nc2 = nc * nc;
            let m1 = nc * self.c_nu();
            let m2 = nu * (1.0 + nc2) / (nu - 2.0);
            let m3 = m1 * nu * (nc2 + 3.0) / (nu - 3.0);
            let m4 = nu * nu * (3.0 + 6.0 * nc2 + nc2 * nc2) / ((nu - 2.0) * (nu - 4.0));
            Some(raw_moments_to_skew_ekurt(m1, m2, m3, m4).1)
        } else {
            None
        }
    }

    fn entropy(&self) -> f64 {
        if self.nc == 0.0 {
            let nu = self.df;
            return 0.5 * (nu + 1.0) * (digamma(0.5 * (nu + 1.0)) - digamma(0.5 * nu))
                + 0.5 * nu.ln()
                + lbeta(0.5 * nu, 0.5);
        }
        numeric_entropy(self)
    }

    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let z = rng.standard_normal() + self.nc;
        let v = 2.0 * sample_standard_gamma(0.5 * self.df, rng);
        z / (v / self.df).sqrt()
    }
}

/// Cauchy (Lorentz) distribution with location $x_0$ and scale $\gamma > 0$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Cauchy {
    loc: f64,
    scale: f64,
}

impl Cauchy {
    /// Construct $\text{Cauchy}(\text{loc}, \text{scale})$ with finite `loc` and `scale > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(loc: f64, scale: f64) -> SoResult<Self> {
        validate_finite_scalar("loc", loc)?;
        validate_positive("scale", scale)?;
        Ok(Self { loc, scale })
    }

    /// Standard Cauchy distribution $\text{Cauchy}(0, 1)$.
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            loc: 0.0,
            scale: 1.0,
        }
    }

    /// Location parameter $x_0$.
    #[must_use]
    pub const fn loc(&self) -> f64 {
        self.loc
    }

    /// Scale parameter $\gamma > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

impl ContinuousDist for Cauchy {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let z = (x - self.loc) / self.scale;
        -PI.ln() - self.scale.ln() - (z * z).ln_1p()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == f64::NEG_INFINITY {
            return 0.0;
        }
        if x == f64::INFINITY {
            return 1.0;
        }
        let z = (x - self.loc) / self.scale;
        if z < -1.0 {
            (-1.0 / z).atan() / PI
        } else if z > 1.0 {
            1.0 - (1.0 / z).atan() / PI
        } else {
            0.5 + z.atan() / PI
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == f64::NEG_INFINITY {
            return 1.0;
        }
        if x == f64::INFINITY {
            return 0.0;
        }
        let z = (x - self.loc) / self.scale;
        if z > 1.0 {
            (1.0 / z).atan() / PI
        } else if z < -1.0 {
            1.0 - (-1.0 / z).atan() / PI
        } else {
            0.5 - z.atan() / PI
        }
    }

    fn ppf(&self, p: f64) -> f64 {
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
            return self.loc;
        }
        if p < 0.5 {
            self.loc - self.scale / (PI * p).tan()
        } else {
            self.loc + self.scale / (PI * (1.0 - p)).tan()
        }
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return f64::NEG_INFINITY;
        }
        if q == 0.5 {
            return self.loc;
        }
        if q < 0.5 {
            self.loc + self.scale / (PI * q).tan()
        } else {
            self.loc - self.scale / (PI * (1.0 - q)).tan()
        }
    }

    fn mean(&self) -> Option<f64> {
        None
    }

    fn variance(&self) -> Option<f64> {
        None
    }

    fn skewness(&self) -> Option<f64> {
        None
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        None
    }

    fn entropy(&self) -> f64 {
        (4.0 * PI * self.scale).ln()
    }

    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let u = rng.next_f64_open01();
        self.loc + self.scale * (PI * (u - 0.5)).tan()
    }
}

/// Laplace (double exponential) distribution with location $\mu$ and scale $b > 0$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Laplace {
    loc: f64,
    scale: f64,
}

impl Laplace {
    /// Construct $\text{Laplace}(\mu, b)$ with finite `loc` and `scale > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(loc: f64, scale: f64) -> SoResult<Self> {
        validate_finite_scalar("loc", loc)?;
        validate_positive("scale", scale)?;
        Ok(Self { loc, scale })
    }

    /// Location parameter $\mu$.
    #[must_use]
    pub const fn loc(&self) -> f64 {
        self.loc
    }

    /// Scale parameter $b > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

impl ContinuousDist for Laplace {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        -(2.0 * self.scale).ln() - (x - self.loc).abs() / self.scale
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let z = (x - self.loc) / self.scale;
        if z <= 0.0 {
            0.5 * z.exp()
        } else {
            0.5 - 0.5 * (-z).exp_m1()
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let z = (x - self.loc) / self.scale;
        if z >= 0.0 {
            0.5 * (-z).exp()
        } else {
            0.5 - 0.5 * z.exp_m1()
        }
    }

    fn log_cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let z = (x - self.loc) / self.scale;
        if z <= 0.0 {
            z - LN_2
        } else {
            (-0.5 * (-z).exp()).ln_1p()
        }
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let z = (x - self.loc) / self.scale;
        if z >= 0.0 {
            -z - LN_2
        } else {
            (-0.5 * z.exp()).ln_1p()
        }
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return f64::NEG_INFINITY;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        if p <= 0.5 {
            self.loc + self.scale * (2.0 * p).ln()
        } else {
            self.loc - self.scale * (2.0 * (1.0 - p)).ln()
        }
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return f64::NEG_INFINITY;
        }
        if q <= 0.5 {
            self.loc - self.scale * (2.0 * q).ln()
        } else {
            self.loc + self.scale * (2.0 * (1.0 - q)).ln()
        }
    }

    fn mean(&self) -> Option<f64> {
        Some(self.loc)
    }

    fn variance(&self) -> Option<f64> {
        Some(2.0 * self.scale * self.scale)
    }

    fn skewness(&self) -> Option<f64> {
        Some(0.0)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(3.0)
    }

    fn entropy(&self) -> f64 {
        1.0 + (2.0 * self.scale).ln()
    }

    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let e = rng.standard_exponential();
        let sign = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
        self.loc + sign * self.scale * e
    }
}

/// Logistic distribution with location $\mu$ and scale $s > 0$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Logistic {
    loc: f64,
    scale: f64,
}

impl Logistic {
    /// Construct $\text{Logistic}(\mu, s)$ with finite `loc` and `scale > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(loc: f64, scale: f64) -> SoResult<Self> {
        validate_finite_scalar("loc", loc)?;
        validate_positive("scale", scale)?;
        Ok(Self { loc, scale })
    }

    /// Location parameter $\mu$.
    #[must_use]
    pub const fn loc(&self) -> f64 {
        self.loc
    }

    /// Scale parameter $s > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

impl ContinuousDist for Logistic {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let z = (x - self.loc) / self.scale;
        -self.scale.ln() - softplus(z) - softplus(-z)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        expit((x - self.loc) / self.scale)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        expit(-(x - self.loc) / self.scale)
    }

    fn log_cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        -softplus(-(x - self.loc) / self.scale)
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        -softplus((x - self.loc) / self.scale)
    }

    fn ppf(&self, p: f64) -> f64 {
        let z = logit(p);
        if z.is_finite() {
            self.loc + self.scale * z
        } else {
            z
        }
    }

    fn isf(&self, q: f64) -> f64 {
        let z = -logit(q);
        if z.is_finite() {
            self.loc + self.scale * z
        } else {
            z
        }
    }

    fn mean(&self) -> Option<f64> {
        Some(self.loc)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.scale * self.scale * PI * PI / 3.0)
    }

    fn skewness(&self) -> Option<f64> {
        Some(0.0)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(1.2)
    }

    fn entropy(&self) -> f64 {
        2.0 + self.scale.ln()
    }

    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        self.loc + self.scale * logit(rng.next_f64_open01())
    }
}

/// Continuous Uniform distribution on $[\text{low}, \text{high}]$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Uniform {
    low: f64,
    high: f64,
}

impl Uniform {
    /// Construct $\text{Uniform}(\text{low}, \text{high})$ with finite `low < high`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid bounds.
    pub fn new(low: f64, high: f64) -> SoResult<Self> {
        validate_finite_scalar("low", low)?;
        validate_finite_scalar("high", high)?;
        if low >= high {
            return Err(SoError::InvalidInput(format!(
                "Uniform requires low < high, got [{low}, {high}]"
            )));
        }
        if !(high - low).is_finite() {
            return Err(SoError::InvalidInput(format!(
                "Uniform span (high - low) overflows f64 for [{low}, {high}]"
            )));
        }
        Ok(Self { low, high })
    }

    /// Lower bound $a$.
    #[must_use]
    pub const fn low(&self) -> f64 {
        self.low
    }

    /// Upper bound $b$.
    #[must_use]
    pub const fn high(&self) -> f64 {
        self.high
    }
}

impl ContinuousDist for Uniform {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if !(self.low..=self.high).contains(&x) {
            f64::NEG_INFINITY
        } else {
            -(self.high - self.low).ln()
        }
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= self.low {
            0.0
        } else if x >= self.high {
            1.0
        } else {
            (x - self.low) / (self.high - self.low)
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= self.low {
            1.0
        } else if x >= self.high {
            0.0
        } else {
            (self.high - x) / (self.high - self.low)
        }
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        self.low + p * (self.high - self.low)
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        self.high - q * (self.high - self.low)
    }

    fn mean(&self) -> Option<f64> {
        Some(0.5 * (self.low + self.high))
    }

    fn variance(&self) -> Option<f64> {
        let span = self.high - self.low;
        Some(span * span / 12.0)
    }

    fn skewness(&self) -> Option<f64> {
        Some(0.0)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(-1.2)
    }

    fn entropy(&self) -> f64 {
        (self.high - self.low).ln()
    }

    fn support(&self) -> (f64, f64) {
        (self.low, self.high)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        self.low + rng.next_f64() * (self.high - self.low)
    }
}

// =============================================================================
// 2. Gamma, Beta & Sampling Distributions
// =============================================================================

/// Exponential distribution with rate $\lambda > 0$ (density $\lambda e^{-\lambda x}$ on $[0, \infty)$).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Exponential {
    rate: f64,
}

impl Exponential {
    /// Construct $\text{Exponential}(\text{rate})$ with `rate > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid `rate`.
    pub fn new(rate: f64) -> SoResult<Self> {
        validate_positive("rate", rate)?;
        Ok(Self { rate })
    }

    /// Construct from mean/scale $\theta = 1 / \lambda > 0$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid `scale`.
    pub fn from_scale(scale: f64) -> SoResult<Self> {
        validate_positive("scale", scale)?;
        Self::new(1.0 / scale)
    }

    /// Rate parameter $\lambda > 0$.
    #[must_use]
    pub const fn rate(&self) -> f64 {
        self.rate
    }

    /// Scale parameter $\theta = 1 / \lambda$.
    #[must_use]
    pub fn scale(&self) -> f64 {
        1.0 / self.rate
    }
}

impl ContinuousDist for Exponential {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        self.rate.ln() - self.rate * x
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        -(-self.rate * x).exp_m1()
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        (-self.rate * x).exp()
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 { 0.0 } else { -self.rate * x }
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return 0.0;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        -(-p).ln_1p() / self.rate
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
        -q.ln() / self.rate
    }

    fn mean(&self) -> Option<f64> {
        Some(1.0 / self.rate)
    }

    fn variance(&self) -> Option<f64> {
        Some(1.0 / (self.rate * self.rate))
    }

    fn skewness(&self) -> Option<f64> {
        Some(2.0)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(6.0)
    }

    fn entropy(&self) -> f64 {
        1.0 - self.rate.ln()
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        rng.standard_exponential() / self.rate
    }
}

/// Gamma distribution parameterized by shape $\alpha > 0$ and rate $\beta > 0$:
/// $f(x) = \frac{\beta^\alpha}{\Gamma(\alpha)} x^{\alpha - 1} e^{-\beta x}$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gamma {
    shape: f64,
    rate: f64,
}

impl Gamma {
    /// Construct $\text{Gamma}(\alpha, \beta)$ with shape `shape > 0` and rate `rate > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(shape: f64, rate: f64) -> SoResult<Self> {
        validate_positive("shape", shape)?;
        validate_positive("rate", rate)?;
        Ok(Self { shape, rate })
    }

    /// Construct $\text{Gamma}$ from shape $\alpha > 0$ and scale $\theta = 1 / \beta > 0$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn from_shape_scale(shape: f64, scale: f64) -> SoResult<Self> {
        validate_positive("shape", shape)?;
        validate_positive("scale", scale)?;
        Self::new(shape, 1.0 / scale)
    }

    /// Shape parameter $\alpha > 0$.
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Rate parameter $\beta > 0$.
    #[must_use]
    pub const fn rate(&self) -> f64 {
        self.rate
    }

    /// Scale parameter $\theta = 1 / \beta$.
    #[must_use]
    pub fn scale(&self) -> f64 {
        1.0 / self.rate
    }
}

impl ContinuousDist for Gamma {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return if self.shape < 1.0 {
                f64::INFINITY
            } else if self.shape == 1.0 {
                self.rate.ln()
            } else {
                f64::NEG_INFINITY
            };
        }
        self.shape * self.rate.ln() - lgamma(self.shape) + (self.shape - 1.0) * x.ln()
            - self.rate * x
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        gammainc(self.shape, self.rate * x)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        gammaincc(self.shape, self.rate * x)
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return 0.0;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        gammaincinv(self.shape, p) / self.rate
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
        gammainccinv(self.shape, q) / self.rate
    }

    fn mean(&self) -> Option<f64> {
        Some(self.shape / self.rate)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.shape / (self.rate * self.rate))
    }

    fn skewness(&self) -> Option<f64> {
        Some(2.0 / self.shape.sqrt())
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(6.0 / self.shape)
    }

    fn entropy(&self) -> f64 {
        self.shape - self.rate.ln() + lgamma(self.shape) + (1.0 - self.shape) * digamma(self.shape)
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        sample_standard_gamma(self.shape, rng) / self.rate
    }
}

/// Inverse-Gamma distribution with shape $\alpha > 0$ and scale $\beta > 0$:
/// $f(x) = \frac{\beta^\alpha}{\Gamma(\alpha)} x^{-\alpha - 1} e^{-\beta / x}$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InverseGamma {
    shape: f64,
    scale: f64,
}

impl InverseGamma {
    /// Construct $\text{InverseGamma}(\alpha, \beta)$ with `shape > 0` and `scale > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(shape: f64, scale: f64) -> SoResult<Self> {
        validate_positive("shape", shape)?;
        validate_positive("scale", scale)?;
        Ok(Self { shape, scale })
    }

    /// Shape parameter $\alpha > 0$.
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Scale parameter $\beta > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

impl ContinuousDist for InverseGamma {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        self.shape * self.scale.ln()
            - lgamma(self.shape)
            - (self.shape + 1.0) * x.ln()
            - self.scale / x
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return 1.0;
        }
        gammaincc(self.shape, self.scale / x)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        if x.is_infinite() {
            return 0.0;
        }
        gammainc(self.shape, self.scale / x)
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return 0.0;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        self.scale / gammainccinv(self.shape, p)
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
        self.scale / gammaincinv(self.shape, q)
    }

    fn mean(&self) -> Option<f64> {
        if self.shape > 1.0 {
            Some(self.scale / (self.shape - 1.0))
        } else {
            None
        }
    }

    fn variance(&self) -> Option<f64> {
        if self.shape > 2.0 {
            let am1 = self.shape - 1.0;
            Some(self.scale * self.scale / (am1 * am1 * (self.shape - 2.0)))
        } else {
            None
        }
    }

    fn skewness(&self) -> Option<f64> {
        if self.shape > 3.0 {
            Some(4.0 * (self.shape - 2.0).sqrt() / (self.shape - 3.0))
        } else {
            None
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.shape > 4.0 {
            Some(6.0 * (5.0 * self.shape - 11.0) / ((self.shape - 3.0) * (self.shape - 4.0)))
        } else {
            None
        }
    }

    fn entropy(&self) -> f64 {
        self.shape + self.scale.ln() + lgamma(self.shape) - (1.0 + self.shape) * digamma(self.shape)
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        self.scale / sample_standard_gamma(self.shape, rng)
    }
}

/// Central Chi-Squared distribution $\chi^2_k = \text{Gamma}(k/2, \text{rate}=1/2)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChiSquared {
    df: f64,
}

impl ChiSquared {
    /// Construct $\chi^2_k$ with `df > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `df <= 0`.
    pub fn new(df: f64) -> SoResult<Self> {
        validate_positive("df", df)?;
        Ok(Self { df })
    }

    /// Degrees of freedom $k > 0$.
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }
}

impl ContinuousDist for ChiSquared {
    fn log_pdf(&self, x: f64) -> f64 {
        let a = 0.5 * self.df;
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return if a < 1.0 {
                f64::INFINITY
            } else if a == 1.0 {
                -LN_2
            } else {
                f64::NEG_INFINITY
            };
        }
        -a * LN_2 - lgamma(a) + (a - 1.0) * x.ln() - 0.5 * x
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        gammainc(0.5 * self.df, 0.5 * x)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        gammaincc(0.5 * self.df, 0.5 * x)
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return 0.0;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        2.0 * gammaincinv(0.5 * self.df, p)
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
        2.0 * gammainccinv(0.5 * self.df, q)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.df)
    }

    fn variance(&self) -> Option<f64> {
        Some(2.0 * self.df)
    }

    fn skewness(&self) -> Option<f64> {
        Some((8.0 / self.df).sqrt())
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(12.0 / self.df)
    }

    fn entropy(&self) -> f64 {
        let a = 0.5 * self.df;
        a + LN_2 + lgamma(a) + (1.0 - a) * digamma(a)
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        2.0 * sample_standard_gamma(0.5 * self.df, rng)
    }
}

/// Noncentral Chi-Squared distribution $\chi'^2_k(\lambda)$ with `df > 0` and `nc >= 0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoncentralChiSquared {
    df: f64,
    nc: f64,
}

impl NoncentralChiSquared {
    /// Construct $\chi'^2_k(\lambda)$ with `df > 0` and `nc >= 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(df: f64, nc: f64) -> SoResult<Self> {
        validate_positive("df", df)?;
        validate_non_negative("nc", nc)?;
        Ok(Self { df, nc })
    }

    /// Degrees of freedom $k > 0$.
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }

    /// Noncentrality parameter $\lambda \ge 0$.
    #[must_use]
    pub const fn nc(&self) -> f64 {
        self.nc
    }

    /// Log-space mode-centered Poisson-Gamma mixture fallback for extreme small $z = \sqrt{\lambda x}$.
    fn log_pdf_series(&self, x: f64) -> f64 {
        let a = 0.5 * self.df;
        let m = 0.5 * self.nc;
        let y = 0.5 * x;
        let j_star = (0.5 * (-a + (a * a + 4.0 * m * y).sqrt())).floor().max(0.0) as u64;
        let ln_term = |j: u64| -> f64 {
            let jf = j as f64;
            let aj = a + jf;
            (jf * m.ln() - m - lgamma(jf + 1.0)) + (aj - 1.0) * y.ln() - y - lgamma(aj) - LN_2
        };
        let peak = ln_term(j_star);
        if !peak.is_finite() {
            return f64::NEG_INFINITY;
        }
        let mut sum = 1.0_f64;
        let mut j = j_star;
        while j > 0 {
            j -= 1;
            let t = (ln_term(j) - peak).exp();
            sum += t;
            if t <= f64::EPSILON * sum {
                break;
            }
        }
        for step in 1..50_000u64 {
            let t = (ln_term(j_star + step) - peak).exp();
            sum += t;
            if t <= f64::EPSILON * sum {
                break;
            }
        }
        peak + sum.ln()
    }
}

impl ContinuousDist for NoncentralChiSquared {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let a = 0.5 * self.df;
        if self.nc == 0.0 {
            if x == 0.0 {
                return if a < 1.0 {
                    f64::INFINITY
                } else if a == 1.0 {
                    -LN_2
                } else {
                    f64::NEG_INFINITY
                };
            }
            return -a * LN_2 - lgamma(a) + (a - 1.0) * x.ln() - 0.5 * x;
        }
        if x == 0.0 {
            return if a < 1.0 {
                f64::INFINITY
            } else if a == 1.0 {
                -LN_2 - 0.5 * self.nc
            } else {
                f64::NEG_INFINITY
            };
        }
        let nu = a - 1.0;
        let z = self.nc.sqrt() * x.sqrt();
        let ive = bessel_ive(nu, z);
        if ive > 0.0 && ive.is_finite() {
            let diff = x.sqrt() - self.nc.sqrt();
            -LN_2 - 0.5 * diff * diff + 0.5 * nu * (x.ln() - self.nc.ln()) + ive.ln()
        } else {
            self.log_pdf_series(x)
        }
    }

    fn cdf(&self, x: f64) -> f64 {
        nchisq_cdf(x, self.df, self.nc)
    }

    fn sf(&self, x: f64) -> f64 {
        nchisq_sf(x, self.df, self.nc)
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if self.nc == 0.0 {
            return 2.0 * gammaincinv(0.5 * self.df, p);
        }
        if p > 0.5 {
            return self.isf(1.0 - p);
        }
        let mean = self.df + self.nc;
        let sd = (2.0 * (self.df + 2.0 * self.nc)).sqrt();
        let init = (mean + sd * norm_ppf(p.clamp(1e-15, 1.0 - 1e-15))).max(1e-8);
        invert_cdf_bracketed(
            |x| self.cdf(x),
            |x| self.pdf(x),
            p,
            init,
            0.0,
            f64::INFINITY,
        )
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if self.nc == 0.0 {
            return 2.0 * gammainccinv(0.5 * self.df, q);
        }
        if q > 0.5 {
            return self.ppf(1.0 - q);
        }
        let mean = self.df + self.nc;
        let sd = (2.0 * (self.df + 2.0 * self.nc)).sqrt();
        let init = (mean + sd * norm_isf(q.clamp(1e-15, 1.0 - 1e-15))).max(1e-8);
        invert_sf_bracketed(|x| self.sf(x), |x| self.pdf(x), q, init, 0.0, f64::INFINITY)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.df + self.nc)
    }

    fn variance(&self) -> Option<f64> {
        Some(2.0 * (self.df + 2.0 * self.nc))
    }

    fn skewness(&self) -> Option<f64> {
        let denom = (self.df + 2.0 * self.nc).powf(1.5);
        Some(2.0 * SQRT_2 * (self.df + 3.0 * self.nc) / denom)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let d = self.df + 2.0 * self.nc;
        Some(12.0 * (self.df + 4.0 * self.nc) / (d * d))
    }

    fn entropy(&self) -> f64 {
        if self.nc == 0.0 {
            let a = 0.5 * self.df;
            return a + LN_2 + lgamma(a) + (1.0 - a) * digamma(a);
        }
        numeric_entropy(self)
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        if self.nc == 0.0 {
            return 2.0 * sample_standard_gamma(0.5 * self.df, rng);
        }
        if self.df > 1.0 {
            let z = rng.standard_normal() + self.nc.sqrt();
            let w = 2.0 * sample_standard_gamma(0.5 * (self.df - 1.0), rng);
            z * z + w
        } else {
            let j = crate::discrete::sample_poisson_rate(0.5 * self.nc, rng);
            2.0 * sample_standard_gamma(0.5 * self.df + (j as f64), rng)
        }
    }
}

/// Central Fisher-Snedecor $F$ distribution with degrees of freedom $d_1 > 0, d_2 > 0$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FisherF {
    df1: f64,
    df2: f64,
}

impl FisherF {
    /// Construct $F(d_1, d_2)$ with `df1 > 0` and `df2 > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(df1: f64, df2: f64) -> SoResult<Self> {
        validate_positive("df1", df1)?;
        validate_positive("df2", df2)?;
        Ok(Self { df1, df2 })
    }

    /// Numerator degrees of freedom $d_1 > 0$.
    #[must_use]
    pub const fn df1(&self) -> f64 {
        self.df1
    }

    /// Denominator degrees of freedom $d_2 > 0$.
    #[must_use]
    pub const fn df2(&self) -> f64 {
        self.df2
    }
}

impl ContinuousDist for FisherF {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let a = 0.5 * self.df1;
        let b = 0.5 * self.df2;
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return if a < 1.0 {
                f64::INFINITY
            } else if a == 1.0 {
                (self.df1 / self.df2).ln() - lbeta(a, b)
            } else {
                f64::NEG_INFINITY
            };
        }
        let r = self.df1 / self.df2;
        let rx = r * x;
        let ln_1p_rx = if rx > 1e8 {
            rx.ln() + (1.0 / rx).ln_1p()
        } else {
            rx.ln_1p()
        };
        a * r.ln() + (a - 1.0) * x.ln() - (a + b) * ln_1p_rx - lbeta(a, b)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return 1.0;
        }
        let a = 0.5 * self.df1;
        let b = 0.5 * self.df2;
        let mut r = (self.df1 / self.df2) * x;
        if r == 0.0 {
            r = self.df1 * (x / self.df2);
        }
        if !r.is_finite() {
            let z = (self.df2 / x) / self.df1;
            if z > 0.0 && z.is_finite() {
                betaincc(b, a, z / (1.0 + z))
            } else {
                1.0
            }
        } else if r <= 1.0 {
            betainc(a, b, r / (1.0 + r))
        } else {
            betaincc(b, a, 1.0 / (1.0 + r))
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        if x.is_infinite() {
            return 0.0;
        }
        let a = 0.5 * self.df1;
        let b = 0.5 * self.df2;
        let mut r = (self.df1 / self.df2) * x;
        if r == 0.0 {
            r = self.df1 * (x / self.df2);
        }
        if !r.is_finite() {
            let z = (self.df2 / x) / self.df1;
            if z > 0.0 && z.is_finite() {
                betainc(b, a, z / (1.0 + z))
            } else {
                0.0
            }
        } else if r <= 1.0 {
            betaincc(a, b, r / (1.0 + r))
        } else {
            betainc(b, a, 1.0 / (1.0 + r))
        }
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return 0.0;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        let a = 0.5 * self.df1;
        let b = 0.5 * self.df2;
        if p <= 0.5 {
            let u = betaincinv(a, b, p);
            (self.df2 / self.df1) * (u / (1.0 - u))
        } else {
            let v = betaincinv(b, a, 1.0 - p);
            (self.df2 / self.df1) * ((1.0 - v) / v)
        }
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
        let a = 0.5 * self.df1;
        let b = 0.5 * self.df2;
        if q <= 0.5 {
            let v = betaincinv(b, a, q);
            (self.df2 / self.df1) * ((1.0 - v) / v)
        } else {
            let u = betaincinv(a, b, 1.0 - q);
            (self.df2 / self.df1) * (u / (1.0 - u))
        }
    }

    fn mean(&self) -> Option<f64> {
        if self.df2 > 2.0 {
            Some(self.df2 / (self.df2 - 2.0))
        } else {
            None
        }
    }

    fn variance(&self) -> Option<f64> {
        if self.df2 > 4.0 {
            let d1 = self.df1;
            let d2 = self.df2;
            let d2m2 = d2 - 2.0;
            Some(2.0 * d2 * d2 * (d1 + d2 - 2.0) / (d1 * d2m2 * d2m2 * (d2 - 4.0)))
        } else {
            None
        }
    }

    fn skewness(&self) -> Option<f64> {
        if self.df2 > 6.0 {
            let d1 = self.df1;
            let d2 = self.df2;
            Some(
                (2.0 * d1 + d2 - 2.0) * (8.0 * (d2 - 4.0)).sqrt()
                    / ((d2 - 6.0) * (d1 * (d1 + d2 - 2.0)).sqrt()),
            )
        } else {
            None
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.df2 > 8.0 {
            let d1 = self.df1;
            let d2 = self.df2;
            let num =
                d1 * (5.0 * d2 - 22.0) * (d1 + d2 - 2.0) + (d2 - 4.0) * (d2 - 2.0) * (d2 - 2.0);
            let den = d1 * (d2 - 6.0) * (d2 - 8.0) * (d1 + d2 - 2.0);
            Some(12.0 * num / den)
        } else {
            None
        }
    }

    fn entropy(&self) -> f64 {
        let a = 0.5 * self.df1;
        let b = 0.5 * self.df2;
        (self.df2 / self.df1).ln() + lbeta(a, b) + (1.0 - a) * digamma(a) - (1.0 + b) * digamma(b)
            + (a + b) * digamma(a + b)
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let g1 = sample_standard_gamma(0.5 * self.df1, rng);
        let g2 = sample_standard_gamma(0.5 * self.df2, rng);
        (g1 / self.df1) / (g2 / self.df2)
    }
}

/// Noncentral $F$ distribution with `df1 > 0`, `df2 > 0`, and noncentrality `nc >= 0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoncentralF {
    df1: f64,
    df2: f64,
    nc: f64,
}

impl NoncentralF {
    /// Construct noncentral $F(d_1, d_2, \lambda)$ with `df1 > 0`, `df2 > 0`, `nc >= 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(df1: f64, df2: f64, nc: f64) -> SoResult<Self> {
        validate_positive("df1", df1)?;
        validate_positive("df2", df2)?;
        validate_non_negative("nc", nc)?;
        Ok(Self { df1, df2, nc })
    }

    /// Numerator degrees of freedom $d_1 > 0$.
    #[must_use]
    pub const fn df1(&self) -> f64 {
        self.df1
    }

    /// Denominator degrees of freedom $d_2 > 0$.
    #[must_use]
    pub const fn df2(&self) -> f64 {
        self.df2
    }

    /// Noncentrality parameter $\lambda \ge 0$.
    #[must_use]
    pub const fn nc(&self) -> f64 {
        self.nc
    }
}

impl ContinuousDist for NoncentralF {
    fn log_pdf(&self, x: f64) -> f64 {
        ncf_log_pdf(x, self.df1, self.df2, self.nc)
    }

    fn cdf(&self, x: f64) -> f64 {
        ncf_cdf(x, self.df1, self.df2, self.nc)
    }

    fn sf(&self, x: f64) -> f64 {
        ncf_sf(x, self.df1, self.df2, self.nc)
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if self.nc == 0.0 {
            return FisherF {
                df1: self.df1,
                df2: self.df2,
            }
            .ppf(p);
        }
        if p > 0.5 {
            return self.isf(1.0 - p);
        }
        let init = self.mean().unwrap_or(1.0 + self.nc / self.df1).max(1e-6);
        invert_cdf_bracketed(
            |x| self.cdf(x),
            |x| self.pdf(x),
            p,
            init,
            0.0,
            f64::INFINITY,
        )
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if self.nc == 0.0 {
            return FisherF {
                df1: self.df1,
                df2: self.df2,
            }
            .isf(q);
        }
        if q > 0.5 {
            return self.ppf(1.0 - q);
        }
        let init = self.mean().unwrap_or(1.0 + self.nc / self.df1).max(1e-6);
        invert_sf_bracketed(|x| self.sf(x), |x| self.pdf(x), q, init, 0.0, f64::INFINITY)
    }

    fn mean(&self) -> Option<f64> {
        if self.df2 > 2.0 {
            Some(self.df2 * (self.df1 + self.nc) / (self.df1 * (self.df2 - 2.0)))
        } else {
            None
        }
    }

    fn variance(&self) -> Option<f64> {
        if self.df2 > 4.0 {
            let d1 = self.df1;
            let d2 = self.df2;
            let nc = self.nc;
            let ratio = d2 / d1;
            let num = (d1 + nc) * (d1 + nc) + (d1 + 2.0 * nc) * (d2 - 2.0);
            let den = (d2 - 2.0) * (d2 - 2.0) * (d2 - 4.0);
            Some(2.0 * ratio * ratio * num / den)
        } else {
            None
        }
    }

    fn skewness(&self) -> Option<f64> {
        if self.df2 > 6.0 {
            let d1 = self.df1;
            let d2 = self.df2;
            let nc = self.nc;
            let k1 = d1 + nc;
            let k2 = 2.0 * (d1 + 2.0 * nc);
            let k3 = 8.0 * (d1 + 3.0 * nc);
            let m1 = k1 / (d2 - 2.0);
            let m2 = (k2 + k1 * k1) / ((d2 - 2.0) * (d2 - 4.0));
            let m3 = (k3 + 3.0 * k2 * k1 + k1.powi(3)) / ((d2 - 2.0) * (d2 - 4.0) * (d2 - 6.0));
            let var = (m2 - m1 * m1).max(0.0);
            let mu3 = m3 - 3.0 * m1 * m2 + 2.0 * m1.powi(3);
            Some(mu3 / var.powf(1.5))
        } else {
            None
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.df2 > 8.0 {
            let d1 = self.df1;
            let d2 = self.df2;
            let nc = self.nc;
            let k1 = d1 + nc;
            let k2 = 2.0 * (d1 + 2.0 * nc);
            let k3 = 8.0 * (d1 + 3.0 * nc);
            let k4 = 48.0 * (d1 + 4.0 * nc);
            let d22 = d2 - 2.0;
            let d24 = d2 - 4.0;
            let d26 = d2 - 6.0;
            let d28 = d2 - 8.0;
            let m1 = k1 / d22;
            let m2 = (k2 + k1 * k1) / (d22 * d24);
            let m3 = (k3 + 3.0 * k2 * k1 + k1.powi(3)) / (d22 * d24 * d26);
            let m4 = (k4 + 4.0 * k3 * k1 + 3.0 * k2 * k2 + 6.0 * k2 * k1 * k1 + k1.powi(4))
                / (d22 * d24 * d26 * d28);
            Some(raw_moments_to_skew_ekurt(m1, m2, m3, m4).1)
        } else {
            None
        }
    }

    fn entropy(&self) -> f64 {
        if self.nc == 0.0 {
            return FisherF {
                df1: self.df1,
                df2: self.df2,
            }
            .entropy();
        }
        numeric_entropy(self)
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let x1 = NoncentralChiSquared {
            df: self.df1,
            nc: self.nc,
        }
        .sample(rng);
        let x2 = 2.0 * sample_standard_gamma(0.5 * self.df2, rng);
        (x1 / self.df1) / (x2 / self.df2)
    }
}

/// Beta distribution on $[0, 1]$ with shape parameters $\alpha > 0, \beta > 0$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Beta {
    alpha: f64,
    beta: f64,
}

impl Beta {
    /// Construct $\text{Beta}(\alpha, \beta)$ with `alpha > 0` and `beta > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(alpha: f64, beta: f64) -> SoResult<Self> {
        validate_positive("alpha", alpha)?;
        validate_positive("beta", beta)?;
        Ok(Self { alpha, beta })
    }

    /// First shape parameter $\alpha > 0$.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Second shape parameter $\beta > 0$.
    #[must_use]
    pub const fn beta(&self) -> f64 {
        self.beta
    }
}

impl ContinuousDist for Beta {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if !(0.0..=1.0).contains(&x) {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return if self.alpha < 1.0 {
                f64::INFINITY
            } else if self.alpha == 1.0 {
                -lbeta(self.alpha, self.beta)
            } else {
                f64::NEG_INFINITY
            };
        }
        if x == 1.0 {
            return if self.beta < 1.0 {
                f64::INFINITY
            } else if self.beta == 1.0 {
                -lbeta(self.alpha, self.beta)
            } else {
                f64::NEG_INFINITY
            };
        }
        (self.alpha - 1.0) * x.ln() + (self.beta - 1.0) * (-x).ln_1p()
            - lbeta(self.alpha, self.beta)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x >= 1.0 {
            return 1.0;
        }
        betainc(self.alpha, self.beta, x)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        if x >= 1.0 {
            return 0.0;
        }
        betaincc(self.alpha, self.beta, x)
    }

    fn ppf(&self, p: f64) -> f64 {
        betaincinv(self.alpha, self.beta, p)
    }

    fn isf(&self, q: f64) -> f64 {
        betainccinv(self.alpha, self.beta, q)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.alpha / (self.alpha + self.beta))
    }

    fn variance(&self) -> Option<f64> {
        let ab = self.alpha + self.beta;
        Some(self.alpha * self.beta / (ab * ab * (ab + 1.0)))
    }

    fn skewness(&self) -> Option<f64> {
        let a = self.alpha;
        let b = self.beta;
        let ab = a + b;
        Some(2.0 * (b - a) * (ab + 1.0).sqrt() / ((ab + 2.0) * (a * b).sqrt()))
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let a = self.alpha;
        let b = self.beta;
        let ab = a + b;
        let diff = a - b;
        let num = 6.0 * (diff * diff * (ab + 1.0) - a * b * (ab + 2.0));
        let den = a * b * (ab + 2.0) * (ab + 3.0);
        Some(num / den)
    }

    fn entropy(&self) -> f64 {
        let a = self.alpha;
        let b = self.beta;
        lbeta(a, b) - (a - 1.0) * digamma(a) - (b - 1.0) * digamma(b)
            + (a + b - 2.0) * digamma(a + b)
    }

    fn support(&self) -> (f64, f64) {
        (0.0, 1.0)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        sample_standard_beta(self.alpha, self.beta, rng)
    }
}

/// Beta-Prime (inverted Beta / Beta distribution of the second kind) distribution
/// on $(0, \infty)$: $X = Y / (1 - Y)$ where $Y \sim \text{Beta}(\alpha, \beta)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BetaPrime {
    alpha: f64,
    beta: f64,
}

impl BetaPrime {
    /// Construct $\text{BetaPrime}(\alpha, \beta)$ with `alpha > 0` and `beta > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(alpha: f64, beta: f64) -> SoResult<Self> {
        validate_positive("alpha", alpha)?;
        validate_positive("beta", beta)?;
        Ok(Self { alpha, beta })
    }

    /// First shape parameter $\alpha > 0$.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Second shape parameter $\beta > 0$.
    #[must_use]
    pub const fn beta(&self) -> f64 {
        self.beta
    }
}

impl ContinuousDist for BetaPrime {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return if self.alpha < 1.0 {
                f64::INFINITY
            } else if self.alpha == 1.0 {
                -lbeta(self.alpha, self.beta)
            } else {
                f64::NEG_INFINITY
            };
        }
        let ln_1px = if x > 1e8 {
            x.ln() + (1.0 / x).ln_1p()
        } else {
            x.ln_1p()
        };
        (self.alpha - 1.0) * x.ln()
            - (self.alpha + self.beta) * ln_1px
            - lbeta(self.alpha, self.beta)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return 1.0;
        }
        if x <= 1.0 {
            betainc(self.alpha, self.beta, x / (1.0 + x))
        } else {
            betaincc(self.beta, self.alpha, 1.0 / (1.0 + x))
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        if x.is_infinite() {
            return 0.0;
        }
        if x <= 1.0 {
            betaincc(self.alpha, self.beta, x / (1.0 + x))
        } else {
            betainc(self.beta, self.alpha, 1.0 / (1.0 + x))
        }
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return 0.0;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        if p <= 0.5 {
            let u = betaincinv(self.alpha, self.beta, p);
            u / (1.0 - u)
        } else {
            let v = betaincinv(self.beta, self.alpha, 1.0 - p);
            (1.0 - v) / v
        }
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
        if q <= 0.5 {
            let v = betaincinv(self.beta, self.alpha, q);
            (1.0 - v) / v
        } else {
            let u = betaincinv(self.alpha, self.beta, 1.0 - q);
            u / (1.0 - u)
        }
    }

    fn mean(&self) -> Option<f64> {
        if self.beta > 1.0 {
            Some(self.alpha / (self.beta - 1.0))
        } else {
            None
        }
    }

    fn variance(&self) -> Option<f64> {
        if self.beta > 2.0 {
            let bm1 = self.beta - 1.0;
            Some(self.alpha * (self.alpha + bm1) / ((self.beta - 2.0) * bm1 * bm1))
        } else {
            None
        }
    }

    fn skewness(&self) -> Option<f64> {
        if self.beta > 3.0 {
            let a = self.alpha;
            let b = self.beta;
            Some(2.0 * (2.0 * a + b - 1.0) / (b - 3.0) * ((b - 2.0) / (a * (a + b - 1.0))).sqrt())
        } else {
            None
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.beta > 4.0 {
            let a = self.alpha;
            let b = self.beta;
            let bm1 = b - 1.0;
            let num = 6.0 * (a * (a + bm1) * (5.0 * b - 11.0) + bm1 * bm1 * (b - 2.0));
            let den = a * (a + bm1) * (b - 3.0) * (b - 4.0);
            Some(num / den)
        } else {
            None
        }
    }

    fn entropy(&self) -> f64 {
        let a = self.alpha;
        let b = self.beta;
        lbeta(a, b) - (a - 1.0) * digamma(a) - (b + 1.0) * digamma(b) + (a + b) * digamma(a + b)
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let g1 = sample_standard_gamma(self.alpha, rng);
        let g2 = sample_standard_gamma(self.beta, rng);
        g1 / g2
    }
}

// =============================================================================
// 3. Financial & Volatility Distributions (arch)
// =============================================================================

/// Exact standard Skew-Normal CDF $F(z; \alpha)$ with strictly positive tail
/// quadrature in the compressed tail where $\Phi(z) - 2 T(z, \alpha)$ cancels.
fn std_skew_normal_cdf(z: f64, alpha: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z == f64::NEG_INFINITY {
        return 0.0;
    }
    if z == f64::INFINITY {
        return 1.0;
    }
    if alpha == 0.0 {
        return norm_cdf(z);
    }
    if z < 0.0 && alpha > 0.0 && alpha * z < -3.5 {
        let log_f = |t: f64| LN_2 - 0.5 * t * t - HALF_LN_2PI + log_ndtr(alpha * t);
        let scale = 1.0 / (1.0 + alpha * alpha).sqrt();
        let lo = z - 16.0 * scale.max(0.25);
        let (val, _) = quad_adaptive(
            |t| {
                let lv = log_f(t);
                if lv < -745.0 { 0.0 } else { lv.exp() }
            },
            lo,
            z,
            0.0,
            1e-13,
            128,
        );
        return val.clamp(0.0, 1.0);
    }
    (norm_cdf(z) - 2.0 * owens_t(z, alpha)).clamp(0.0, 1.0)
}

/// Azzalini Skew-Normal distribution with location $\xi$, scale $\omega > 0$,
/// and skewness parameter $\alpha \in \mathbb{R}$.
///
/// Exact CDF and survival function delegate to [`so_special::owens_t`] with
/// cancellation-free compressed-tail quadrature.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkewNormal {
    loc: f64,
    scale: f64,
    alpha: f64,
}

impl SkewNormal {
    /// Construct $\text{SkewNormal}(\xi, \omega, \alpha)$ with finite `loc`, `scale > 0`, finite `alpha`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(loc: f64, scale: f64, alpha: f64) -> SoResult<Self> {
        validate_finite_scalar("loc", loc)?;
        validate_positive("scale", scale)?;
        validate_finite_scalar("alpha", alpha)?;
        Ok(Self { loc, scale, alpha })
    }

    /// Location parameter $\xi$.
    #[must_use]
    pub const fn loc(&self) -> f64 {
        self.loc
    }

    /// Scale parameter $\omega > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Skewness (slant) parameter $\alpha \in \mathbb{R}$.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    #[inline]
    fn delta(&self) -> f64 {
        self.alpha / self.alpha.hypot(1.0)
    }
}

impl ContinuousDist for SkewNormal {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let z = (x - self.loc) / self.scale;
        if !z.is_finite() {
            return f64::NEG_INFINITY;
        }
        LN_2 - 0.5 * z * z - HALF_LN_2PI - self.scale.ln() + log_ndtr(self.alpha * z)
    }

    fn cdf(&self, x: f64) -> f64 {
        std_skew_normal_cdf((x - self.loc) / self.scale, self.alpha)
    }

    fn sf(&self, x: f64) -> f64 {
        // Exact reflection symmetry: P(SN(alpha) > z) = P(SN(-alpha) <= -z).
        std_skew_normal_cdf(-(x - self.loc) / self.scale, -self.alpha)
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if self.alpha == 0.0 {
            let z = norm_ppf(p);
            return if z.is_finite() {
                self.loc + self.scale * z
            } else {
                z
            };
        }
        if p > 0.5 {
            return self.isf(1.0 - p);
        }
        let m = self.mean().unwrap_or(self.loc);
        let s = self.variance().map_or(self.scale, f64::sqrt);
        let init = m + s * norm_ppf(p.clamp(1e-15, 1.0 - 1e-15));
        invert_cdf_bracketed(
            |x| self.cdf(x),
            |x| self.pdf(x),
            p,
            init,
            f64::NEG_INFINITY,
            f64::INFINITY,
        )
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if self.alpha == 0.0 {
            let z = norm_isf(q);
            return if z.is_finite() {
                self.loc + self.scale * z
            } else {
                z
            };
        }
        if q > 0.5 {
            return self.ppf(1.0 - q);
        }
        let m = self.mean().unwrap_or(self.loc);
        let s = self.variance().map_or(self.scale, f64::sqrt);
        let init = m + s * norm_isf(q.clamp(1e-15, 1.0 - 1e-15));
        invert_sf_bracketed(
            |x| self.sf(x),
            |x| self.pdf(x),
            q,
            init,
            f64::NEG_INFINITY,
            f64::INFINITY,
        )
    }

    fn mean(&self) -> Option<f64> {
        Some(self.loc + self.scale * self.delta() * FRAC_2_PI.sqrt())
    }

    fn variance(&self) -> Option<f64> {
        let d = self.delta();
        Some(self.scale * self.scale * (1.0 - FRAC_2_PI * d * d))
    }

    fn skewness(&self) -> Option<f64> {
        let d = self.delta();
        let mz = d * FRAC_2_PI.sqrt();
        let vz = 1.0 - FRAC_2_PI * d * d;
        Some(0.5 * (4.0 - PI) * mz.powi(3) / vz.powf(1.5))
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let d = self.delta();
        let mz = d * FRAC_2_PI.sqrt();
        let vz = 1.0 - FRAC_2_PI * d * d;
        Some(2.0 * (PI - 3.0) * mz.powi(4) / (vz * vz))
    }

    fn entropy(&self) -> f64 {
        if self.alpha == 0.0 {
            return 0.5 + HALF_LN_2PI + self.scale.ln();
        }
        numeric_entropy(self)
    }

    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let u0 = rng.standard_normal();
        let u1 = rng.standard_normal();
        let norm = self.alpha.hypot(1.0);
        let z = (self.alpha * u0.abs() + u1) / norm;
        self.loc + self.scale * z
    }
}

/// Hansen (1994) unit-variance Skewed-$t$ distribution with degrees of freedom $\nu > 2$
/// and asymmetry parameter $\lambda \in (-1, 1)$.
///
/// Standardized to zero mean and unit variance for all valid $(\nu, \lambda)$, matching
/// Hansen (1994) and `arch` GARCH skewed-$t$ innovations with exact closed-form PDF,
/// CDF, SF, PPF, ISF, moments, entropy, and $O(1)$ sampling.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HansenSkewT {
    nu: f64,
    lambda: f64,
}

impl HansenSkewT {
    /// Construct Hansen's Skew-$t$ distribution with `nu > 2` and `-1 < lambda < 1`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(nu: f64, lambda: f64) -> SoResult<Self> {
        validate_finite_scalar("nu", nu)?;
        validate_finite_scalar("lambda", lambda)?;
        if nu <= 2.0 {
            return Err(SoError::InvalidInput(format!(
                "HansenSkewT requires nu > 2, got {nu}"
            )));
        }
        if lambda <= -1.0 || lambda >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "HansenSkewT requires lambda in (-1, 1), got {lambda}"
            )));
        }
        Ok(Self { nu, lambda })
    }

    /// Degrees of freedom $\nu > 2$.
    #[must_use]
    pub const fn nu(&self) -> f64 {
        self.nu
    }

    /// Asymmetry parameter $\lambda \in (-1, 1)$.
    #[must_use]
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Hansen's normalizing constant $c = \frac{\Gamma((\nu+1)/2)}{\sqrt{\pi(\nu-2)}\,\Gamma(\nu/2)}$.
    #[must_use]
    pub fn const_c(&self) -> f64 {
        self.ln_const_c().exp()
    }

    #[inline]
    fn ln_const_c(&self) -> f64 {
        lgamma(0.5 * (self.nu + 1.0)) - lgamma(0.5 * self.nu) - 0.5 * (PI * (self.nu - 2.0)).ln()
    }

    /// Hansen's location shift constant $a = 4 \lambda c \frac{\nu - 2}{\nu - 1}$.
    #[must_use]
    pub fn const_a(&self) -> f64 {
        4.0 * self.lambda * self.const_c() * (self.nu - 2.0) / (self.nu - 1.0)
    }

    /// Hansen's scale constant $b = \sqrt{1 + 3\lambda^2 - a^2}$.
    #[must_use]
    pub fn const_b(&self) -> f64 {
        let a = self.const_a();
        (1.0 + 3.0 * self.lambda * self.lambda - a * a).sqrt()
    }
}

impl ContinuousDist for HansenSkewT {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let ln_c = self.ln_const_c();
        let c = ln_c.exp();
        let a = 4.0 * self.lambda * c * (self.nu - 2.0) / (self.nu - 1.0);
        let b = (1.0 + 3.0 * self.lambda * self.lambda - a * a).sqrt();
        let u = b * x + a;
        let denom = if u < 0.0 {
            1.0 - self.lambda
        } else {
            1.0 + self.lambda
        };
        let ratio = u / denom;
        b.ln() + ln_c - 0.5 * (self.nu + 1.0) * (ratio * ratio / (self.nu - 2.0)).ln_1p()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == f64::NEG_INFINITY {
            return 0.0;
        }
        if x == f64::INFINITY {
            return 1.0;
        }
        let a = self.const_a();
        let b = (1.0 + 3.0 * self.lambda * self.lambda - a * a).sqrt();
        let u = b * x + a;
        let scale_t = (self.nu / (self.nu - 2.0)).sqrt();
        if u < 0.0 {
            let t = scale_t * u / (1.0 - self.lambda);
            (1.0 - self.lambda) * standard_student_t_cdf(self.nu, t)
        } else {
            let t = scale_t * u / (1.0 + self.lambda);
            let sf = (1.0 + self.lambda) * standard_student_t_sf(self.nu, t);
            (1.0 - sf).clamp(0.0, 1.0)
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == f64::NEG_INFINITY {
            return 1.0;
        }
        if x == f64::INFINITY {
            return 0.0;
        }
        let a = self.const_a();
        let b = (1.0 + 3.0 * self.lambda * self.lambda - a * a).sqrt();
        let u = b * x + a;
        let scale_t = (self.nu / (self.nu - 2.0)).sqrt();
        if u >= 0.0 {
            let t = scale_t * u / (1.0 + self.lambda);
            (1.0 + self.lambda) * standard_student_t_sf(self.nu, t)
        } else {
            let t = scale_t * u / (1.0 - self.lambda);
            let cdf = (1.0 - self.lambda) * standard_student_t_cdf(self.nu, t);
            (1.0 - cdf).clamp(0.0, 1.0)
        }
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return f64::NEG_INFINITY;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        let a = self.const_a();
        let b = (1.0 + 3.0 * self.lambda * self.lambda - a * a).sqrt();
        let inv_scale_t = ((self.nu - 2.0) / self.nu).sqrt();
        let split = 0.5 * (1.0 - self.lambda);
        if p < split {
            let t = standard_student_t_ppf(self.nu, p / (1.0 - self.lambda));
            ((1.0 - self.lambda) * inv_scale_t * t - a) / b
        } else {
            let q = 1.0 - p;
            let t = -standard_student_t_ppf(self.nu, q / (1.0 + self.lambda));
            ((1.0 + self.lambda) * inv_scale_t * t - a) / b
        }
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return f64::NEG_INFINITY;
        }
        let a = self.const_a();
        let b = (1.0 + 3.0 * self.lambda * self.lambda - a * a).sqrt();
        let inv_scale_t = ((self.nu - 2.0) / self.nu).sqrt();
        let right_mass = 0.5 * (1.0 + self.lambda);
        if q <= right_mass {
            let t = -standard_student_t_ppf(self.nu, q / (1.0 + self.lambda));
            ((1.0 + self.lambda) * inv_scale_t * t - a) / b
        } else {
            let p = 1.0 - q;
            let t = standard_student_t_ppf(self.nu, p / (1.0 - self.lambda));
            ((1.0 - self.lambda) * inv_scale_t * t - a) / b
        }
    }

    fn mean(&self) -> Option<f64> {
        Some(0.0)
    }

    fn variance(&self) -> Option<f64> {
        Some(1.0)
    }

    fn skewness(&self) -> Option<f64> {
        if self.nu <= 3.0 {
            return None;
        }
        let c = self.const_c();
        let a = 4.0 * self.lambda * c * (self.nu - 2.0) / (self.nu - 1.0);
        let l2 = self.lambda * self.lambda;
        let m2 = 1.0 + 3.0 * l2;
        let b = (m2 - a * a).sqrt();
        let m3 = 16.0 * c * self.lambda * (1.0 + l2) * (self.nu - 2.0).powi(2)
            / ((self.nu - 1.0) * (self.nu - 3.0));
        Some((m3 - 3.0 * a * m2 + 2.0 * a.powi(3)) / b.powi(3))
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.nu <= 4.0 {
            return None;
        }
        let c = self.const_c();
        let a = 4.0 * self.lambda * c * (self.nu - 2.0) / (self.nu - 1.0);
        let l2 = self.lambda * self.lambda;
        let m2 = 1.0 + 3.0 * l2;
        let b2 = m2 - a * a;
        let m3 = 16.0 * c * self.lambda * (1.0 + l2) * (self.nu - 2.0).powi(2)
            / ((self.nu - 1.0) * (self.nu - 3.0));
        let m4 = 3.0 * (self.nu - 2.0) / (self.nu - 4.0) * (1.0 + 10.0 * l2 + 5.0 * l2 * l2);
        let mu4 = m4 - 4.0 * a * m3 + 6.0 * a * a * m2 - 3.0 * a.powi(4);
        Some(mu4 / (b2 * b2) - 3.0)
    }

    fn entropy(&self) -> f64 {
        let ln_c = self.ln_const_c();
        let c = ln_c.exp();
        let a = 4.0 * self.lambda * c * (self.nu - 2.0) / (self.nu - 1.0);
        let b = (1.0 + 3.0 * self.lambda * self.lambda - a * a).sqrt();
        -(b.ln() + ln_c)
            + 0.5 * (self.nu + 1.0) * (digamma(0.5 * (self.nu + 1.0)) - digamma(0.5 * self.nu))
    }

    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let a = self.const_a();
        let b = (1.0 + 3.0 * self.lambda * self.lambda - a * a).sqrt();
        let inv_scale_t = ((self.nu - 2.0) / self.nu).sqrt();
        let z = rng.standard_normal();
        let v = 2.0 * sample_standard_gamma(0.5 * self.nu, rng);
        let half_t = (z / (v / self.nu).sqrt()).abs();
        let u = rng.next_f64();
        let y = if u < 0.5 * (1.0 - self.lambda) {
            -(1.0 - self.lambda) * inv_scale_t * half_t
        } else {
            (1.0 + self.lambda) * inv_scale_t * half_t
        };
        (y - a) / b
    }
}

/// Generalized Error Distribution (GED / Subbotin / Generalized Normal) with
/// location $\mu$, scale $s > 0$, and shape $\beta > 0$:
/// $f(x) = \frac{\beta}{2 s \Gamma(1/\beta)} \exp\bigl(-|(x - \mu)/s|^\beta\bigr)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeneralizedError {
    loc: f64,
    scale: f64,
    beta: f64,
}

impl GeneralizedError {
    /// Construct $\text{GED}(\mu, s, \beta)$ with finite `loc`, `scale > 0`, `beta > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(loc: f64, scale: f64, beta: f64) -> SoResult<Self> {
        validate_finite_scalar("loc", loc)?;
        validate_positive("scale", scale)?;
        validate_positive("beta", beta)?;
        Ok(Self { loc, scale, beta })
    }

    /// Construct zero-mean, unit-variance GED with shape $\beta > 0$ (standard `arch` GARCH innovation).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `beta <= 0`.
    pub fn unit_variance(beta: f64) -> SoResult<Self> {
        validate_positive("beta", beta)?;
        let scale = (0.5 * (lgamma(1.0 / beta) - lgamma(3.0 / beta))).exp();
        Ok(Self {
            loc: 0.0,
            scale,
            beta,
        })
    }

    /// Location parameter $\mu$.
    #[must_use]
    pub const fn loc(&self) -> f64 {
        self.loc
    }

    /// Scale parameter $s > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Shape parameter $\beta > 0$ ($\beta = 2$ Gaussian, $\beta = 1$ Laplace).
    #[must_use]
    pub const fn beta(&self) -> f64 {
        self.beta
    }
}

impl ContinuousDist for GeneralizedError {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let z = (x - self.loc).abs() / self.scale;
        self.beta.ln() - LN_2 - self.scale.ln() - lgamma(1.0 / self.beta) - z.powf(self.beta)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == f64::NEG_INFINITY {
            return 0.0;
        }
        if x == f64::INFINITY {
            return 1.0;
        }
        let z = (x - self.loc) / self.scale;
        let a = 1.0 / self.beta;
        let u = z.abs().powf(self.beta);
        if z < 0.0 {
            0.5 * gammaincc(a, u)
        } else {
            0.5 + 0.5 * gammainc(a, u)
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == f64::NEG_INFINITY {
            return 1.0;
        }
        if x == f64::INFINITY {
            return 0.0;
        }
        let z = (x - self.loc) / self.scale;
        let a = 1.0 / self.beta;
        let u = z.abs().powf(self.beta);
        if z >= 0.0 {
            0.5 * gammaincc(a, u)
        } else {
            0.5 + 0.5 * gammainc(a, u)
        }
    }

    fn ppf(&self, p: f64) -> f64 {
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
            return self.loc;
        }
        let a = 1.0 / self.beta;
        if p < 0.5 {
            let u = if p < 0.25 {
                gammainccinv(a, 2.0 * p)
            } else {
                gammaincinv(a, 1.0 - 2.0 * p)
            };
            self.loc - self.scale * u.powf(a)
        } else {
            let q = 1.0 - p;
            let u = if q < 0.25 {
                gammainccinv(a, 2.0 * q)
            } else {
                gammaincinv(a, 1.0 - 2.0 * q)
            };
            self.loc + self.scale * u.powf(a)
        }
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return f64::NEG_INFINITY;
        }
        if q == 0.5 {
            return self.loc;
        }
        let a = 1.0 / self.beta;
        if q < 0.5 {
            let u = if q < 0.25 {
                gammainccinv(a, 2.0 * q)
            } else {
                gammaincinv(a, 1.0 - 2.0 * q)
            };
            self.loc + self.scale * u.powf(a)
        } else {
            let p = 1.0 - q;
            let u = if p < 0.25 {
                gammainccinv(a, 2.0 * p)
            } else {
                gammaincinv(a, 1.0 - 2.0 * p)
            };
            self.loc - self.scale * u.powf(a)
        }
    }

    fn mean(&self) -> Option<f64> {
        Some(self.loc)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.scale * self.scale * (lgamma(3.0 / self.beta) - lgamma(1.0 / self.beta)).exp())
    }

    fn skewness(&self) -> Option<f64> {
        Some(0.0)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let log_k =
            lgamma(5.0 / self.beta) + lgamma(1.0 / self.beta) - 2.0 * lgamma(3.0 / self.beta);
        Some(log_k.exp() - 3.0)
    }

    fn entropy(&self) -> f64 {
        let inv_b = 1.0 / self.beta;
        inv_b + (2.0 * self.scale).ln() + lgamma(inv_b) - self.beta.ln()
    }

    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let inv_b = 1.0 / self.beta;
        let g = sample_standard_gamma(inv_b, rng);
        let sign = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
        self.loc + sign * self.scale * g.powf(inv_b)
    }
}

// =============================================================================
// 4. Survival & Reliability Distributions (lifelines)
// =============================================================================

/// Weibull distribution with shape $k > 0$ and scale $\lambda > 0$:
/// $S(x) = \exp\bigl(-(x / \lambda)^k\bigr)$ on $[0, \infty)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Weibull {
    shape: f64,
    scale: f64,
}

impl Weibull {
    /// Construct $\text{Weibull}(k, \lambda)$ with `shape > 0` and `scale > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(shape: f64, scale: f64) -> SoResult<Self> {
        validate_positive("shape", shape)?;
        validate_positive("scale", scale)?;
        Ok(Self { shape, scale })
    }

    /// Shape parameter $k > 0$.
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Scale parameter $\lambda > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

impl ContinuousDist for Weibull {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return if self.shape < 1.0 {
                f64::INFINITY
            } else if self.shape == 1.0 {
                -self.scale.ln()
            } else {
                f64::NEG_INFINITY
            };
        }
        let u = x / self.scale;
        self.shape.ln() - self.scale.ln() + (self.shape - 1.0) * u.ln() - u.powf(self.shape)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return 1.0;
        }
        -(-(x / self.scale).powf(self.shape)).exp_m1()
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        if x.is_infinite() {
            return 0.0;
        }
        (-(x / self.scale).powf(self.shape)).exp()
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            0.0
        } else {
            -(x / self.scale).powf(self.shape)
        }
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return 0.0;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        self.scale * (-(-p).ln_1p()).powf(1.0 / self.shape)
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
        self.scale * (-q.ln()).powf(1.0 / self.shape)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.scale * lgamma(1.0 + 1.0 / self.shape).exp())
    }

    fn variance(&self) -> Option<f64> {
        if self.shape > 50.0 {
            let (unit_var, _, _) = generalized_gamma_centered_moments(1.0, self.shape);
            return Some(self.scale * (self.scale * unit_var));
        }
        let g1 = lgamma(1.0 + 1.0 / self.shape).exp();
        let g2 = lgamma(1.0 + 2.0 / self.shape).exp();
        Some(self.scale * (self.scale * (g2 - g1 * g1).max(0.0)))
    }

    fn skewness(&self) -> Option<f64> {
        if self.shape > 50.0 {
            return Some(generalized_gamma_centered_moments(1.0, self.shape).1);
        }
        let g1 = lgamma(1.0 + 1.0 / self.shape).exp();
        let g2 = lgamma(1.0 + 2.0 / self.shape).exp();
        let g3 = lgamma(1.0 + 3.0 / self.shape).exp();
        let var = (g2 - g1 * g1).max(0.0);
        Some((g3 - 3.0 * g1 * g2 + 2.0 * g1.powi(3)) / var.powf(1.5))
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.shape > 50.0 {
            return Some(generalized_gamma_centered_moments(1.0, self.shape).2);
        }
        let g1 = lgamma(1.0 + 1.0 / self.shape).exp();
        let g2 = lgamma(1.0 + 2.0 / self.shape).exp();
        let g3 = lgamma(1.0 + 3.0 / self.shape).exp();
        let g4 = lgamma(1.0 + 4.0 / self.shape).exp();
        Some(raw_moments_to_skew_ekurt(g1, g2, g3, g4).1)
    }

    fn entropy(&self) -> f64 {
        EULER_GAMMA * (1.0 - 1.0 / self.shape) + (self.scale / self.shape).ln() + 1.0
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        self.scale * rng.standard_exponential().powf(1.0 / self.shape)
    }
}

/// Log-Logistic (Fisk) distribution with shape $\beta > 0$ and scale $\alpha > 0$:
/// $F(x) = \bigl(1 + (x / \alpha)^{-\beta}\bigr)^{-1}$ on $[0, \infty)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LogLogistic {
    shape: f64,
    scale: f64,
}

impl LogLogistic {
    /// Construct $\text{LogLogistic}(\beta, \alpha)$ with `shape > 0` and `scale > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(shape: f64, scale: f64) -> SoResult<Self> {
        validate_positive("shape", shape)?;
        validate_positive("scale", scale)?;
        Ok(Self { shape, scale })
    }

    /// Shape parameter $\beta > 0$.
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Scale (median) parameter $\alpha > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    #[inline]
    fn unit_raw_moment(&self, r: f64) -> f64 {
        let t = r * PI / self.shape;
        t / t.sin()
    }
}

impl ContinuousDist for LogLogistic {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return if self.shape < 1.0 {
                f64::INFINITY
            } else if self.shape == 1.0 {
                -self.scale.ln()
            } else {
                f64::NEG_INFINITY
            };
        }
        let u = self.shape * (x.ln() - self.scale.ln());
        self.shape.ln() - x.ln() - softplus(u) - softplus(-u)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return 1.0;
        }
        expit(self.shape * (x.ln() - self.scale.ln()))
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        if x.is_infinite() {
            return 0.0;
        }
        expit(-self.shape * (x.ln() - self.scale.ln()))
    }

    fn log_cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        if x.is_infinite() {
            return 0.0;
        }
        -softplus(-self.shape * (x.ln() - self.scale.ln()))
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        -softplus(self.shape * (x.ln() - self.scale.ln()))
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return 0.0;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        self.scale * (logit(p) / self.shape).exp()
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
        self.scale * (-logit(q) / self.shape).exp()
    }

    fn mean(&self) -> Option<f64> {
        if self.shape > 1.0 {
            Some(self.scale * self.unit_raw_moment(1.0))
        } else {
            None
        }
    }

    fn variance(&self) -> Option<f64> {
        if self.shape > 2.0 {
            if self.shape > 50.0 {
                let (unit_var, _, _) = log_logistic_centered_moments(self.shape);
                return Some(self.scale * (self.scale * unit_var));
            }
            let m1 = self.unit_raw_moment(1.0);
            let m2 = self.unit_raw_moment(2.0);
            Some(self.scale * (self.scale * (m2 - m1 * m1).max(0.0)))
        } else {
            None
        }
    }

    fn skewness(&self) -> Option<f64> {
        if self.shape > 3.0 {
            if self.shape > 50.0 {
                return Some(log_logistic_centered_moments(self.shape).1);
            }
            let m1 = self.unit_raw_moment(1.0);
            let m2 = self.unit_raw_moment(2.0);
            let m3 = self.unit_raw_moment(3.0);
            let var = (m2 - m1 * m1).max(0.0);
            Some((m3 - 3.0 * m1 * m2 + 2.0 * m1.powi(3)) / var.powf(1.5))
        } else {
            None
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.shape > 4.0 {
            if self.shape > 50.0 {
                return Some(log_logistic_centered_moments(self.shape).2);
            }
            let m1 = self.unit_raw_moment(1.0);
            let m2 = self.unit_raw_moment(2.0);
            let m3 = self.unit_raw_moment(3.0);
            let m4 = self.unit_raw_moment(4.0);
            Some(raw_moments_to_skew_ekurt(m1, m2, m3, m4).1)
        } else {
            None
        }
    }

    fn entropy(&self) -> f64 {
        (self.scale / self.shape).ln() + 2.0
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        self.scale * (logit(rng.next_f64_open01()) / self.shape).exp()
    }
}

/// Inverse Gaussian (Wald) distribution with mean $\mu > 0$ and shape $\lambda > 0$.
///
/// Uses overflow-free log-space CDF/SF evaluation and the exact Michael-Schucany-Haas
/// (1976) sampling algorithm with Vieta root selection to avoid cancellation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InverseGaussian {
    mu: f64,
    lambda: f64,
}

impl InverseGaussian {
    /// Construct $\text{InverseGaussian}(\mu, \lambda)$ with `mu > 0` and `lambda > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(mu: f64, lambda: f64) -> SoResult<Self> {
        validate_positive("mu", mu)?;
        validate_positive("lambda", lambda)?;
        Ok(Self { mu, lambda })
    }

    /// Mean parameter $\mu > 0$.
    #[must_use]
    pub const fn mu(&self) -> f64 {
        self.mu
    }

    /// Shape parameter $\lambda > 0$.
    #[must_use]
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Cancellation-free `(log_cdf, log_sf)` pair using $e^{2\lambda/\mu}\Phi(b) = \frac{1}{2} e^{-a^2/2}\operatorname{erfcx}(-b/\sqrt{2})$.
    fn log_cdf_sf_pair(&self, x: f64) -> (f64, f64) {
        let s = self.lambda.sqrt() / x.sqrt();
        let ratio = x / self.mu;
        let a = s * (ratio - 1.0);
        let b = -s * (ratio + 1.0);
        if a > 0.0 {
            let half_a2 = 0.5 * a * a;
            if !half_a2.is_finite() {
                return (0.0, f64::NEG_INFINITY);
            }
            let u = a * FRAC_1_SQRT_2;
            let v = -b * FRAC_1_SQRT_2;
            let du = SQRT_2 * s;
            let diff = erfcx_diff_pos(u, v, du);
            let log_sf = if diff > 0.0 {
                (-half_a2 + (0.5 * diff).ln()).min(0.0)
            } else {
                f64::NEG_INFINITY
            };
            (log1mexp(log_sf), log_sf)
        } else {
            let half_a2 = 0.5 * a * a;
            let ln_t2 = if half_a2.is_finite() {
                let ex = erfcx(-b * FRAC_1_SQRT_2);
                if ex > 0.0 {
                    -half_a2 + (0.5 * ex).ln()
                } else {
                    f64::NEG_INFINITY
                }
            } else {
                f64::NEG_INFINITY
            };
            let log_cdf = logaddexp(log_ndtr(a), ln_t2).min(0.0);
            let log_sf = if log_cdf < -LN_2 {
                log1mexp(log_cdf)
            } else {
                logsubexp(log_norm_sf(a), ln_t2).min(0.0)
            };
            (log_cdf, log_sf)
        }
    }
}

impl ContinuousDist for InverseGaussian {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let t = (x - self.mu) / x.sqrt() / self.mu;
        0.5 * self.lambda.ln() - HALF_LN_2PI - 1.5 * x.ln() - 0.5 * self.lambda * t * t
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return 1.0;
        }
        self.log_cdf(x).exp().clamp(0.0, 1.0)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        if x.is_infinite() {
            return 0.0;
        }
        self.log_sf(x).exp().clamp(0.0, 1.0)
    }

    fn log_cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        if x.is_infinite() {
            return 0.0;
        }
        self.log_cdf_sf_pair(x).0
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        self.log_cdf_sf_pair(x).1
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p > 0.5 {
            return self.isf(1.0 - p);
        }
        let init = self.mu;
        invert_cdf_bracketed(
            |x| self.cdf(x),
            |x| self.pdf(x),
            p,
            init,
            0.0,
            f64::INFINITY,
        )
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q > 0.5 {
            return self.ppf(1.0 - q);
        }
        let init = self.mu;
        invert_sf_bracketed(|x| self.sf(x), |x| self.pdf(x), q, init, 0.0, f64::INFINITY)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.mu)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.mu.powi(3) / self.lambda)
    }

    fn skewness(&self) -> Option<f64> {
        Some(3.0 * (self.mu / self.lambda).sqrt())
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(15.0 * self.mu / self.lambda)
    }

    fn entropy(&self) -> f64 {
        numeric_entropy(self)
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        // Michael, Schucany & Haas (1976) with Vieta root selection for zero cancellation.
        let v = rng.standard_normal();
        let y = v * v;
        let half_ratio = 0.5 * self.mu / self.lambda;
        let disc = (4.0 * self.mu * self.lambda * y + self.mu * self.mu * y * y).sqrt();
        let x_hi = self.mu + half_ratio * (self.mu * y + disc);
        let x_lo = (self.mu * self.mu) / x_hi;
        if rng.next_f64() <= self.mu / (self.mu + x_lo) {
            x_lo
        } else {
            x_hi
        }
    }
}

/// Gompertz survival distribution with shape $c > 0$ and scale $s > 0$
/// (matching `scipy.stats.gompertz(c, scale)`):
/// $S(x) = \exp\bigl(-c (e^{x/s} - 1)\bigr)$ on $[0, \infty)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gompertz {
    shape: f64,
    scale: f64,
}

impl Gompertz {
    /// Construct $\text{Gompertz}(c, s)$ with `shape > 0` and `scale > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(shape: f64, scale: f64) -> SoResult<Self> {
        validate_positive("shape", shape)?;
        validate_positive("scale", scale)?;
        Ok(Self { shape, scale })
    }

    /// Shape parameter $c > 0$.
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Scale parameter $s > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Standard mean $E[Z] = \int_0^\infty e^{-u} \ln(1 + u / c)\,du = e^c E_1(c)$.
    fn std_mean(&self) -> f64 {
        let c = self.shape;
        quad_adaptive(
            |u| (-u).exp() * (u / c).ln_1p(),
            0.0,
            f64::INFINITY,
            1e-13,
            1e-13,
            128,
        )
        .0
    }
}

impl ContinuousDist for Gompertz {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let z = x / self.scale;
        if z > 700.0 {
            return f64::NEG_INFINITY;
        }
        self.shape.ln() - self.scale.ln() + z - self.shape * z.exp_m1()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        let z = x / self.scale;
        if z > 700.0 {
            return 1.0;
        }
        -(-self.shape * z.exp_m1()).exp_m1()
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        let z = x / self.scale;
        if z > 700.0 {
            return 0.0;
        }
        (-self.shape * z.exp_m1()).exp()
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        let z = x / self.scale;
        if z > 700.0 {
            f64::NEG_INFINITY
        } else {
            -self.shape * z.exp_m1()
        }
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return 0.0;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        self.scale * (-(-p).ln_1p() / self.shape).ln_1p()
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
        self.scale * (-q.ln() / self.shape).ln_1p()
    }

    fn mean(&self) -> Option<f64> {
        Some(self.scale * self.std_mean())
    }

    fn variance(&self) -> Option<f64> {
        let c = self.shape;
        let m = self.std_mean();
        let v0 = quad_adaptive(
            |u| {
                let d = (u / c).ln_1p() - m;
                (-u).exp() * d * d
            },
            0.0,
            f64::INFINITY,
            1e-12,
            1e-12,
            128,
        )
        .0;
        Some(self.scale * self.scale * v0)
    }

    fn skewness(&self) -> Option<f64> {
        let c = self.shape;
        let m = self.std_mean();
        let v0 = quad_adaptive(
            |u| {
                let d = (u / c).ln_1p() - m;
                (-u).exp() * d * d
            },
            0.0,
            f64::INFINITY,
            1e-12,
            1e-12,
            128,
        )
        .0;
        let mu3 = quad_adaptive(
            |u| {
                let d = (u / c).ln_1p() - m;
                (-u).exp() * d * d * d
            },
            0.0,
            f64::INFINITY,
            1e-12,
            1e-12,
            128,
        )
        .0;
        Some(mu3 / v0.powf(1.5))
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let c = self.shape;
        let m = self.std_mean();
        let v0 = quad_adaptive(
            |u| {
                let d = (u / c).ln_1p() - m;
                (-u).exp() * d * d
            },
            0.0,
            f64::INFINITY,
            1e-12,
            1e-12,
            128,
        )
        .0;
        let mu4 = quad_adaptive(
            |u| {
                let d = (u / c).ln_1p() - m;
                (-u).exp() * d.powi(4)
            },
            0.0,
            f64::INFINITY,
            1e-12,
            1e-12,
            128,
        )
        .0;
        Some(mu4 / (v0 * v0) - 3.0)
    }

    fn entropy(&self) -> f64 {
        1.0 + self.scale.ln() - self.shape.ln() - self.std_mean()
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        self.scale * (rng.standard_exponential() / self.shape).ln_1p()
    }
}

/// Stacy (1962) Generalized Gamma distribution with scale $a > 0$ and shape
/// parameters $d > 0, p > 0$:
/// $f(x) = \frac{p / a^d}{\Gamma(d / p)} x^{d - 1} \exp\bigl(-(x / a)^p\bigr)$ on $[0, \infty)$.
///
/// Unifies Gamma ($p = 1$), Weibull ($d = p$), Exponential ($d = p = 1$),
/// Rayleigh ($d = 2, p = 2$), and Half-Normal ($d = 1, p = 2$).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeneralizedGamma {
    scale: f64,
    d: f64,
    p: f64,
}

impl GeneralizedGamma {
    /// Construct Stacy's $\text{GeneralizedGamma}(a = \text{scale}, d, p)$ with all parameters $> 0$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(scale: f64, d: f64, p: f64) -> SoResult<Self> {
        validate_positive("scale", scale)?;
        validate_positive("d", d)?;
        validate_positive("p", p)?;
        Ok(Self { scale, d, p })
    }

    /// Construct from SciPy `gengamma(a, c, scale)` parameters (`d = a * c`, `p = c`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn from_scipy(a: f64, c: f64, scale: f64) -> SoResult<Self> {
        validate_positive("a", a)?;
        validate_positive("c", c)?;
        validate_positive("scale", scale)?;
        Self::new(scale, a * c, c)
    }

    /// Scale parameter $a > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Power-gamma parameter $d > 0$.
    #[must_use]
    pub const fn d(&self) -> f64 {
        self.d
    }

    /// Exponent parameter $p > 0$.
    #[must_use]
    pub const fn p(&self) -> f64 {
        self.p
    }

    #[inline]
    fn raw_moment_unit(&self, r: f64) -> f64 {
        (lgamma((self.d + r) / self.p) - lgamma(self.d / self.p)).exp()
    }
}

impl ContinuousDist for GeneralizedGamma {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let k = self.d / self.p;
        if x == 0.0 {
            return if self.d < 1.0 {
                f64::INFINITY
            } else if self.d == 1.0 {
                self.p.ln() - self.scale.ln() - lgamma(k)
            } else {
                f64::NEG_INFINITY
            };
        }
        let u = x / self.scale;
        self.p.ln() - self.scale.ln() - lgamma(k) + (self.d - 1.0) * u.ln() - u.powf(self.p)
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return 1.0;
        }
        gammainc(self.d / self.p, (x / self.scale).powf(self.p))
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        if x.is_infinite() {
            return 0.0;
        }
        gammaincc(self.d / self.p, (x / self.scale).powf(self.p))
    }

    fn ppf(&self, prob: f64) -> f64 {
        if prob.is_nan() || !(0.0..=1.0).contains(&prob) {
            return f64::NAN;
        }
        if prob == 0.0 {
            return 0.0;
        }
        if prob == 1.0 {
            return f64::INFINITY;
        }
        self.scale * gammaincinv(self.d / self.p, prob).powf(1.0 / self.p)
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
        self.scale * gammainccinv(self.d / self.p, q).powf(1.0 / self.p)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.scale * self.raw_moment_unit(1.0))
    }

    fn variance(&self) -> Option<f64> {
        let alpha = self.d / self.p;
        if self.d > 50.0 && (self.p > 50.0 || alpha > 1e4) {
            let (unit_var, _, _) = generalized_gamma_centered_moments(alpha, self.p);
            return Some(self.scale * (self.scale * unit_var));
        }
        let m1 = self.raw_moment_unit(1.0);
        let m2 = self.raw_moment_unit(2.0);
        Some(self.scale * (self.scale * (m2 - m1 * m1).max(0.0)))
    }

    fn skewness(&self) -> Option<f64> {
        let alpha = self.d / self.p;
        if self.d > 50.0 && (self.p > 50.0 || alpha > 1e4) {
            return Some(generalized_gamma_centered_moments(alpha, self.p).1);
        }
        let m1 = self.raw_moment_unit(1.0);
        let m2 = self.raw_moment_unit(2.0);
        let m3 = self.raw_moment_unit(3.0);
        let var = (m2 - m1 * m1).max(0.0);
        Some((m3 - 3.0 * m1 * m2 + 2.0 * m1.powi(3)) / var.powf(1.5))
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let alpha = self.d / self.p;
        if self.d > 50.0 && (self.p > 50.0 || alpha > 1e4) {
            return Some(generalized_gamma_centered_moments(alpha, self.p).2);
        }
        let m1 = self.raw_moment_unit(1.0);
        let m2 = self.raw_moment_unit(2.0);
        let m3 = self.raw_moment_unit(3.0);
        let m4 = self.raw_moment_unit(4.0);
        Some(raw_moments_to_skew_ekurt(m1, m2, m3, m4).1)
    }

    fn entropy(&self) -> f64 {
        let k = self.d / self.p;
        self.scale.ln() + lgamma(k) - self.p.ln() + k + (1.0 / self.p - k) * digamma(k)
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let g = sample_standard_gamma(self.d / self.p, rng);
        self.scale * g.powf(1.0 / self.p)
    }
}

/// Rayleigh distribution with scale $\sigma > 0$ on $[0, \infty)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rayleigh {
    scale: f64,
}

impl Rayleigh {
    /// Construct $\text{Rayleigh}(\sigma)$ with `scale > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `scale <= 0`.
    pub fn new(scale: f64) -> SoResult<Self> {
        validate_positive("scale", scale)?;
        Ok(Self { scale })
    }

    /// Scale parameter $\sigma > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

impl ContinuousDist for Rayleigh {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let z = x / self.scale;
        x.ln() - 2.0 * self.scale.ln() - 0.5 * z * z
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        let z = x / self.scale;
        -(-0.5 * z * z).exp_m1()
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        let z = x / self.scale;
        (-0.5 * z * z).exp()
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            0.0
        } else {
            let z = x / self.scale;
            -0.5 * z * z
        }
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return 0.0;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        self.scale * (-2.0 * (-p).ln_1p()).sqrt()
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return 0.0;
        }
        self.scale * (-2.0 * q.ln()).sqrt()
    }

    fn mean(&self) -> Option<f64> {
        Some(self.scale * (0.5 * PI).sqrt())
    }

    fn variance(&self) -> Option<f64> {
        Some(self.scale * self.scale * (2.0 - 0.5 * PI))
    }

    fn skewness(&self) -> Option<f64> {
        Some(2.0 * PI.sqrt() * (PI - 3.0) / (4.0 - PI).powf(1.5))
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        let d = 4.0 - PI;
        Some(-(6.0 * PI * PI - 24.0 * PI + 16.0) / (d * d))
    }

    fn entropy(&self) -> f64 {
        1.0 + (self.scale / SQRT_2).ln() + 0.5 * EULER_GAMMA
    }

    fn support(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        self.scale * (2.0 * rng.standard_exponential()).sqrt()
    }
}

// =============================================================================
// 5. Extreme Value Theory (EVT) Distributions
// =============================================================================

/// Right-skewed Gumbel (Type I extreme value maxima) distribution:
/// $F(x) = \exp\bigl(-e^{-(x - \mu)/\beta}\bigr)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gumbel {
    loc: f64,
    scale: f64,
}

impl Gumbel {
    /// Construct $\text{Gumbel}(\mu, \beta)$ with finite `loc` and `scale > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(loc: f64, scale: f64) -> SoResult<Self> {
        validate_finite_scalar("loc", loc)?;
        validate_positive("scale", scale)?;
        Ok(Self { loc, scale })
    }

    /// Location parameter $\mu$.
    #[must_use]
    pub const fn loc(&self) -> f64 {
        self.loc
    }

    /// Scale parameter $\beta > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

impl ContinuousDist for Gumbel {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let z = (x - self.loc) / self.scale;
        -self.scale.ln() - z - (-z).exp()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == f64::NEG_INFINITY {
            return 0.0;
        }
        if x == f64::INFINITY {
            return 1.0;
        }
        (-(-(x - self.loc) / self.scale).exp()).exp()
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == f64::NEG_INFINITY {
            return 1.0;
        }
        if x == f64::INFINITY {
            return 0.0;
        }
        let t = (-(x - self.loc) / self.scale).exp();
        -(-t).exp_m1()
    }

    fn log_cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        if x == f64::INFINITY {
            return 0.0;
        }
        -(-(x - self.loc) / self.scale).exp()
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return f64::NEG_INFINITY;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        self.loc - self.scale * (-p.ln()).ln()
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return f64::NEG_INFINITY;
        }
        self.loc - self.scale * (-(-q).ln_1p()).ln()
    }

    fn mean(&self) -> Option<f64> {
        Some(self.loc + self.scale * EULER_GAMMA)
    }

    fn variance(&self) -> Option<f64> {
        Some(self.scale * self.scale * PI * PI / 6.0)
    }

    fn skewness(&self) -> Option<f64> {
        Some(12.0 * 6.0_f64.sqrt() * APERY_ZETA3 / PI.powi(3))
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        Some(2.4)
    }

    fn entropy(&self) -> f64 {
        self.scale.ln() + EULER_GAMMA + 1.0
    }

    fn support(&self) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let e = -rng.next_f64_open01().ln();
        self.loc - self.scale * e.ln()
    }
}

/// Smooth $\frac{\ln(1 + \xi z)}{\xi}$ continuous through $\xi = 0$ (requires $1 + \xi z > 0$).
#[inline]
fn evt_log1p_over_xi(z: f64, xi: f64) -> f64 {
    let u = xi * z;
    if u.abs() < 1e-5 || xi.abs() < 1e-12 {
        z * (1.0 - u * (0.5 - u * (1.0 / 3.0 - u * (0.25 - 0.2 * u))))
    } else {
        u.ln_1p() / xi
    }
}

/// Smooth $\frac{e^{\xi y} - 1}{\xi}$ continuous through $\xi = 0$.
#[inline]
fn evt_expm1_over_xi(y: f64, xi: f64) -> f64 {
    let u = xi * y;
    if u.abs() < 1e-5 || xi.abs() < 1e-12 {
        y * (1.0 + u * (0.5 + u * (1.0 / 6.0 + u * (1.0 / 24.0 + u / 120.0))))
    } else {
        u.exp_m1() / xi
    }
}

/// Generalized Extreme Value (GEV) distribution with location $\mu$, scale $\sigma > 0$,
/// and shape $\xi \in \mathbb{R}$ (Coles 2001 convention: $\xi > 0$ Fréchet, $\xi = 0$
/// Gumbel, $\xi < 0$ Weibull; note `scipy.stats.genextreme` uses $c = -\xi$).
///
/// Evaluates the exact continuous limit as $\xi \to 0$ across density, CDF, SF,
/// PPF, ISF, and all four moments without subtractive cancellation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeneralizedExtremeValue {
    loc: f64,
    scale: f64,
    shape: f64,
}

impl GeneralizedExtremeValue {
    /// Construct $\text{GEV}(\mu, \sigma, \xi)$ with finite `loc`, `scale > 0`, finite `shape`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(loc: f64, scale: f64, shape: f64) -> SoResult<Self> {
        validate_finite_scalar("loc", loc)?;
        validate_positive("scale", scale)?;
        validate_finite_scalar("shape", shape)?;
        Ok(Self { loc, scale, shape })
    }

    /// Location parameter $\mu$.
    #[must_use]
    pub const fn loc(&self) -> f64 {
        self.loc
    }

    /// Scale parameter $\sigma > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Shape parameter $\xi$ ($\xi > 0$ Fréchet, $\xi = 0$ Gumbel, $\xi < 0$ Weibull).
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Cancellation-free central moments of standardized $Z = (E^{-\xi} - 1)/\xi$ for small $|\xi|$.
    fn small_xi_std_moments(&self) -> (f64, f64, f64, f64) {
        let xi = self.shape;
        let z_of_e = |e: f64| evt_expm1_over_xi(-e.ln(), xi);
        let mean = quad_adaptive(
            |e| {
                if e <= 0.0 {
                    0.0
                } else {
                    (-e).exp() * z_of_e(e)
                }
            },
            0.0,
            f64::INFINITY,
            1e-13,
            1e-13,
            128,
        )
        .0;
        let central = |p: i32| {
            quad_adaptive(
                |e| {
                    if e <= 0.0 {
                        0.0
                    } else {
                        (-e).exp() * (z_of_e(e) - mean).powi(p)
                    }
                },
                0.0,
                f64::INFINITY,
                1e-12,
                1e-12,
                128,
            )
            .0
        };
        (mean, central(2), central(3), central(4))
    }
}

impl ContinuousDist for GeneralizedExtremeValue {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if !(lo..=hi).contains(&x) || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let z = (x - self.loc) / self.scale;
        let base = 1.0 + self.shape * z;
        if base <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let ln_t = -evt_log1p_over_xi(z, self.shape);
        let t = ln_t.exp();
        -self.scale.ln() + (1.0 + self.shape) * ln_t - t
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if x <= lo {
            return 0.0;
        }
        if x >= hi {
            return 1.0;
        }
        let z = (x - self.loc) / self.scale;
        let t = (-evt_log1p_over_xi(z, self.shape)).exp();
        (-t).exp()
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if x <= lo {
            return 1.0;
        }
        if x >= hi {
            return 0.0;
        }
        let z = (x - self.loc) / self.scale;
        let t = (-evt_log1p_over_xi(z, self.shape)).exp();
        -(-t).exp_m1()
    }

    fn log_cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if x <= lo {
            return f64::NEG_INFINITY;
        }
        if x >= hi {
            return 0.0;
        }
        let z = (x - self.loc) / self.scale;
        -(-evt_log1p_over_xi(z, self.shape)).exp()
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if p == 0.0 {
            return lo;
        }
        if p == 1.0 {
            return hi;
        }
        let w = -p.ln();
        let z = evt_expm1_over_xi(-w.ln(), self.shape);
        self.loc + self.scale * z
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if q == 0.0 {
            return hi;
        }
        if q == 1.0 {
            return lo;
        }
        let w = -(-q).ln_1p();
        let z = evt_expm1_over_xi(-w.ln(), self.shape);
        self.loc + self.scale * z
    }

    fn mean(&self) -> Option<f64> {
        if self.shape >= 1.0 {
            return None;
        }
        if self.shape.abs() < 1e-12 {
            return Some(self.loc + self.scale * EULER_GAMMA);
        }
        if self.shape.abs() < 1e-4 {
            let (m, _, _, _) = self.small_xi_std_moments();
            return Some(self.loc + self.scale * m);
        }
        Some(self.loc + self.scale * (tgamma(1.0 - self.shape) - 1.0) / self.shape)
    }

    fn variance(&self) -> Option<f64> {
        if self.shape >= 0.5 {
            return None;
        }
        if self.shape.abs() < 1e-12 {
            return Some(self.scale * self.scale * PI * PI / 6.0);
        }
        if self.shape.abs() < 1e-3 {
            let (_, mu2, _, _) = self.small_xi_std_moments();
            return Some(self.scale * self.scale * mu2);
        }
        let g1 = tgamma(1.0 - self.shape);
        let g2 = tgamma(1.0 - 2.0 * self.shape);
        Some(self.scale * self.scale * (g2 - g1 * g1) / (self.shape * self.shape))
    }

    fn skewness(&self) -> Option<f64> {
        if self.shape >= 1.0 / 3.0 {
            return None;
        }
        if self.shape.abs() < 1e-12 {
            return Some(GUMBEL_SKEWNESS);
        }
        if self.shape.abs() < 5e-3 {
            let (_, mu2, mu3, _) = self.small_xi_std_moments();
            return Some(mu3 / mu2.powf(1.5));
        }
        let g1 = tgamma(1.0 - self.shape);
        let g2 = tgamma(1.0 - 2.0 * self.shape);
        let g3 = tgamma(1.0 - 3.0 * self.shape);
        let sign = self.shape.signum();
        Some(sign * (g3 - 3.0 * g2 * g1 + 2.0 * g1.powi(3)) / (g2 - g1 * g1).powf(1.5))
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.shape >= 0.25 {
            return None;
        }
        if self.shape.abs() < 1e-12 {
            return Some(2.4);
        }
        if self.shape.abs() < 1e-2 {
            let (_, mu2, _, mu4) = self.small_xi_std_moments();
            return Some(mu4 / (mu2 * mu2) - 3.0);
        }
        let g1 = tgamma(1.0 - self.shape);
        let g2 = tgamma(1.0 - 2.0 * self.shape);
        let g3 = tgamma(1.0 - 3.0 * self.shape);
        let g4 = tgamma(1.0 - 4.0 * self.shape);
        let v = g2 - g1 * g1;
        Some((g4 - 4.0 * g3 * g1 + 6.0 * g2 * g1 * g1 - 3.0 * g1.powi(4)) / (v * v) - 3.0)
    }

    fn entropy(&self) -> f64 {
        self.scale.ln() + (1.0 + self.shape) * EULER_GAMMA + 1.0
    }

    fn support(&self) -> (f64, f64) {
        if self.shape > 0.0 {
            (self.loc - self.scale / self.shape, f64::INFINITY)
        } else if self.shape < 0.0 {
            (f64::NEG_INFINITY, self.loc - self.scale / self.shape)
        } else {
            (f64::NEG_INFINITY, f64::INFINITY)
        }
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let e = -rng.next_f64_open01().ln();
        let z = evt_expm1_over_xi(-e.ln(), self.shape);
        self.loc + self.scale * z
    }
}

/// Generalized Pareto Distribution (GPD) for peaks-over-threshold modeling with
/// threshold $\mu$, scale $\sigma > 0$, and shape $\xi \in \mathbb{R}$
/// (matching both Coles 2001 and `scipy.stats.genpareto(c = xi)`).
///
/// Exact continuous limit as $\xi \to 0$ recovers the shifted Exponential distribution.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeneralizedPareto {
    loc: f64,
    scale: f64,
    shape: f64,
}

impl GeneralizedPareto {
    /// Construct $\text{GPD}(\mu, \sigma, \xi)$ with finite `loc`, `scale > 0`, finite `shape`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(loc: f64, scale: f64, shape: f64) -> SoResult<Self> {
        validate_finite_scalar("loc", loc)?;
        validate_positive("scale", scale)?;
        validate_finite_scalar("shape", shape)?;
        Ok(Self { loc, scale, shape })
    }

    /// Threshold (location) parameter $\mu$.
    #[must_use]
    pub const fn loc(&self) -> f64 {
        self.loc
    }

    /// Scale parameter $\sigma > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Shape parameter $\xi$.
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }
}

impl ContinuousDist for GeneralizedPareto {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if !(lo..=hi).contains(&x) || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let z = (x - self.loc) / self.scale;
        let base = 1.0 + self.shape * z;
        if base <= 0.0 {
            return if self.shape == -1.0 && (x - hi).abs() == 0.0 {
                -self.scale.ln()
            } else {
                f64::NEG_INFINITY
            };
        }
        let r = evt_log1p_over_xi(z, self.shape);
        -self.scale.ln() - (1.0 + self.shape) * r
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if x <= lo {
            return 0.0;
        }
        if x >= hi {
            return 1.0;
        }
        let z = (x - self.loc) / self.scale;
        let r = evt_log1p_over_xi(z, self.shape);
        -(-r).exp_m1()
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if x <= lo {
            return 1.0;
        }
        if x >= hi {
            return 0.0;
        }
        let z = (x - self.loc) / self.scale;
        let r = evt_log1p_over_xi(z, self.shape);
        (-r).exp()
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if x <= lo {
            return 0.0;
        }
        if x >= hi {
            return f64::NEG_INFINITY;
        }
        let z = (x - self.loc) / self.scale;
        -evt_log1p_over_xi(z, self.shape)
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if p == 0.0 {
            return lo;
        }
        if p == 1.0 {
            return hi;
        }
        let w = -(-p).ln_1p();
        self.loc + self.scale * evt_expm1_over_xi(w, self.shape)
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        let (lo, hi) = self.support();
        if q == 0.0 {
            return hi;
        }
        if q == 1.0 {
            return lo;
        }
        let w = -q.ln();
        self.loc + self.scale * evt_expm1_over_xi(w, self.shape)
    }

    fn mean(&self) -> Option<f64> {
        if self.shape < 1.0 {
            Some(self.loc + self.scale / (1.0 - self.shape))
        } else {
            None
        }
    }

    fn variance(&self) -> Option<f64> {
        if self.shape < 0.5 {
            let om = 1.0 - self.shape;
            Some(self.scale * self.scale / (om * om * (1.0 - 2.0 * self.shape)))
        } else {
            None
        }
    }

    fn skewness(&self) -> Option<f64> {
        if self.shape < 1.0 / 3.0 {
            let xi = self.shape;
            Some(2.0 * (1.0 + xi) * (1.0 - 2.0 * xi).sqrt() / (1.0 - 3.0 * xi))
        } else {
            None
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.shape < 0.25 {
            let xi = self.shape;
            let k = 3.0 * (1.0 - 2.0 * xi) * (2.0 * xi * xi + xi + 3.0)
                / ((1.0 - 3.0 * xi) * (1.0 - 4.0 * xi));
            Some(k - 3.0)
        } else {
            None
        }
    }

    fn entropy(&self) -> f64 {
        self.scale.ln() + self.shape + 1.0
    }

    fn support(&self) -> (f64, f64) {
        if self.shape < 0.0 {
            (self.loc, self.loc - self.scale / self.shape)
        } else {
            (self.loc, f64::INFINITY)
        }
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        let e = rng.standard_exponential();
        self.loc + self.scale * evt_expm1_over_xi(e, self.shape)
    }
}

/// Classical Type I Pareto distribution on $[x_m, \infty)$ with scale $x_m > 0$
/// and tail index $\alpha > 0$: $S(x) = (x_m / x)^\alpha$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pareto {
    scale: f64,
    shape: f64,
}

impl Pareto {
    /// Construct $\text{Pareto}(x_m = \text{scale}, \alpha = \text{shape})$ with both $> 0$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(scale: f64, shape: f64) -> SoResult<Self> {
        validate_positive("scale", scale)?;
        validate_positive("shape", shape)?;
        Ok(Self { scale, shape })
    }

    /// Lower-bound scale parameter $x_m > 0$.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Tail-index shape parameter $\alpha > 0$.
    #[must_use]
    pub const fn shape(&self) -> f64 {
        self.shape
    }
}

impl ContinuousDist for Pareto {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < self.scale || x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        self.shape.ln() + self.shape * self.scale.ln() - (self.shape + 1.0) * x.ln()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= self.scale {
            return 0.0;
        }
        if x.is_infinite() {
            return 1.0;
        }
        let log_sf = self.shape * (self.scale.ln() - x.ln());
        -log_sf.exp_m1()
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= self.scale {
            return 1.0;
        }
        if x.is_infinite() {
            return 0.0;
        }
        (self.shape * (self.scale.ln() - x.ln())).exp()
    }

    fn log_cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= self.scale {
            return f64::NEG_INFINITY;
        }
        if x.is_infinite() {
            return 0.0;
        }
        let rel = (x - self.scale) / self.scale;
        let log_sf = if rel < 0.5 {
            -self.shape * rel.ln_1p()
        } else {
            self.shape * (self.scale.ln() - x.ln())
        };
        log1mexp(log_sf)
    }

    fn log_sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= self.scale {
            0.0
        } else if x.is_infinite() {
            f64::NEG_INFINITY
        } else {
            let rel = (x - self.scale) / self.scale;
            if rel < 0.5 {
                -self.shape * rel.ln_1p()
            } else {
                self.shape * (self.scale.ln() - x.ln())
            }
        }
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return self.scale;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        self.scale * (-(-p).ln_1p() / self.shape).exp()
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q == 1.0 {
            return self.scale;
        }
        self.scale * (-q.ln() / self.shape).exp()
    }

    fn mean(&self) -> Option<f64> {
        if self.shape > 1.0 {
            Some(self.shape * self.scale / (self.shape - 1.0))
        } else {
            None
        }
    }

    fn variance(&self) -> Option<f64> {
        if self.shape > 2.0 {
            let am1 = self.shape - 1.0;
            Some(self.scale * self.scale * self.shape / (am1 * am1 * (self.shape - 2.0)))
        } else {
            None
        }
    }

    fn skewness(&self) -> Option<f64> {
        if self.shape > 3.0 {
            Some(
                2.0 * (1.0 + self.shape) / (self.shape - 3.0)
                    * ((self.shape - 2.0) / self.shape).sqrt(),
            )
        } else {
            None
        }
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.shape > 4.0 {
            let a = self.shape;
            let num = 6.0 * (a.powi(3) + a * a - 6.0 * a - 2.0);
            let den = a * (a - 3.0) * (a - 4.0);
            Some(num / den)
        } else {
            None
        }
    }

    fn entropy(&self) -> f64 {
        (self.scale / self.shape).ln() + 1.0 + 1.0 / self.shape
    }

    fn support(&self) -> (f64, f64) {
        (self.scale, f64::INFINITY)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        self.scale * (rng.standard_exponential() / self.shape).exp()
    }
}

// =============================================================================
// 6. Circular & Specialty Distributions
// =============================================================================

/// Von Mises circular distribution on $[\mu - \pi, \mu + \pi]$ with mean direction
/// $\mu$ and concentration $\kappa \ge 0$.
///
/// Uses overflow-free [`so_special::bessel_i0e`] / [`so_special::bessel_i1e`]
/// normalization and the exact Best & Fisher (1979) wrapped-Cauchy rejection sampler.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VonMises {
    mu: f64,
    kappa: f64,
}

impl VonMises {
    /// Construct $\text{VonMises}(\mu, \kappa)$ with finite `mu` and `kappa >= 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid parameters.
    pub fn new(mu: f64, kappa: f64) -> SoResult<Self> {
        validate_finite_scalar("mu", mu)?;
        validate_non_negative("kappa", kappa)?;
        Ok(Self { mu, kappa })
    }

    /// Mean direction $\mu$.
    #[must_use]
    pub const fn mu(&self) -> f64 {
        self.mu
    }

    /// Concentration parameter $\kappa \ge 0$.
    #[must_use]
    pub const fn kappa(&self) -> f64 {
        self.kappa
    }

    /// Strictly positive left-tail integral $\int_{-\pi}^{\theta} f(\mu + t)\,dt$ for $\theta \in [-\pi, 0]$.
    fn left_half_cdf(&self, theta: f64) -> f64 {
        if theta <= -PI {
            return 0.0;
        }
        if theta >= 0.0 {
            return 0.5;
        }
        if self.kappa == 0.0 {
            return (theta + PI) / (2.0 * PI);
        }
        let ln_norm = -(2.0 * PI).ln() - bessel_i0e(self.kappa).ln();
        let pdf_theta = |t: f64| -> f64 {
            let lv = self.kappa * (t.cos() - 1.0) + ln_norm;
            if lv < -745.0 { 0.0 } else { lv.exp() }
        };
        let width = 8.0 / self.kappa.sqrt();
        let split = (theta - width).max(-PI);
        let val = if split > -PI && split < theta {
            let (i1, _) = quad_adaptive(pdf_theta, -PI, split, 0.0, 1e-13, 64);
            let (i2, _) = quad_adaptive(pdf_theta, split, theta, 0.0, 1e-13, 64);
            i1 + i2
        } else {
            quad_adaptive(pdf_theta, -PI, theta, 0.0, 1e-13, 96).0
        };
        val.clamp(0.0, 0.5)
    }
}

impl ContinuousDist for VonMises {
    fn log_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let theta = x - self.mu;
        if !(-PI..=PI).contains(&theta) {
            return f64::NEG_INFINITY;
        }
        self.kappa * (theta.cos() - 1.0) - (2.0 * PI).ln() - bessel_i0e(self.kappa).ln()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let theta = x - self.mu;
        if theta <= -PI {
            return 0.0;
        }
        if theta >= PI {
            return 1.0;
        }
        if theta <= 0.0 {
            self.left_half_cdf(theta)
        } else {
            (1.0 - self.left_half_cdf(-theta)).clamp(0.5, 1.0)
        }
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let theta = x - self.mu;
        if theta <= -PI {
            return 1.0;
        }
        if theta >= PI {
            return 0.0;
        }
        if theta >= 0.0 {
            self.left_half_cdf(-theta)
        } else {
            (1.0 - self.left_half_cdf(theta)).clamp(0.5, 1.0)
        }
    }

    fn ppf(&self, p: f64) -> f64 {
        if p.is_nan() || !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return self.mu - PI;
        }
        if p == 1.0 {
            return self.mu + PI;
        }
        if p == 0.5 {
            return self.mu;
        }
        if self.kappa == 0.0 {
            return self.mu + (2.0 * p - 1.0) * PI;
        }
        if p > 0.5 {
            return 2.0 * self.mu - self.ppf(1.0 - p);
        }
        let init_theta = (norm_ppf(p) / self.kappa.sqrt()).clamp(-PI + 1e-6, -1e-6);
        invert_cdf_bracketed(
            |x| self.cdf(x),
            |x| self.pdf(x),
            p,
            self.mu + init_theta,
            self.mu - PI,
            self.mu,
        )
    }

    fn isf(&self, q: f64) -> f64 {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return self.mu + PI;
        }
        if q == 1.0 {
            return self.mu - PI;
        }
        // Exact symmetry around mu: isf(q) - mu = -(ppf(q) - mu).
        2.0 * self.mu - self.ppf(q)
    }

    fn mean(&self) -> Option<f64> {
        Some(self.mu)
    }

    fn variance(&self) -> Option<f64> {
        if self.kappa == 0.0 {
            return Some(PI * PI / 3.0);
        }
        let ln_norm = -(2.0 * PI).ln() - bessel_i0e(self.kappa).ln();
        let (half_m2, _) = quad_adaptive(
            |t| {
                let lv = self.kappa * (t.cos() - 1.0) + ln_norm;
                if lv < -745.0 { 0.0 } else { t * t * lv.exp() }
            },
            0.0,
            PI,
            1e-13,
            1e-13,
            128,
        );
        Some(2.0 * half_m2)
    }

    fn skewness(&self) -> Option<f64> {
        Some(0.0)
    }

    fn excess_kurtosis(&self) -> Option<f64> {
        if self.kappa == 0.0 {
            return Some(-1.2);
        }
        let ln_norm = -(2.0 * PI).ln() - bessel_i0e(self.kappa).ln();
        let m2 = self.variance()?;
        let (half_m4, _) = quad_adaptive(
            |t| {
                let lv = self.kappa * (t.cos() - 1.0) + ln_norm;
                if lv < -745.0 {
                    0.0
                } else {
                    t.powi(4) * lv.exp()
                }
            },
            0.0,
            PI,
            1e-13,
            1e-13,
            128,
        );
        Some((2.0 * half_m4) / (m2 * m2) - 3.0)
    }

    fn entropy(&self) -> f64 {
        let i0e = bessel_i0e(self.kappa);
        if self.kappa == 0.0 {
            return (2.0 * PI).ln();
        }
        let ratio = bessel_i1e(self.kappa) / i0e;
        (2.0 * PI).ln() + i0e.ln() + self.kappa * (1.0 - ratio)
    }

    fn support(&self) -> (f64, f64) {
        (self.mu - PI, self.mu + PI)
    }

    fn sample(&self, rng: &mut SoRng) -> f64 {
        if self.kappa < 1e-8 {
            return self.mu + (2.0 * rng.next_f64() - 1.0) * PI;
        }
        // Best & Fisher (1979) exact wrapped-Cauchy rejection sampler.
        let tau = 1.0 + (1.0 + 4.0 * self.kappa * self.kappa).sqrt();
        let rho = (tau - (2.0 * tau).sqrt()) / (2.0 * self.kappa);
        let r = (1.0 + rho * rho) / (2.0 * rho);
        loop {
            let u1 = rng.next_f64();
            let u2 = rng.next_f64_open01();
            let z = (PI * u1).cos();
            let f = (1.0 + r * z) / (r + z);
            let c = self.kappa * (r - f);
            if c * (2.0 - c) - u2 > 0.0 || (c > 0.0 && (c / u2).ln() + 1.0 - c >= 0.0) {
                let u3 = rng.next_f64();
                let sign = if u3 >= 0.5 { 1.0 } else { -1.0 };
                return self.mu + sign * f.clamp(-1.0, 1.0).acos();
            }
        }
    }
}

#[cfg(test)]
mod student_t_tests {
    use super::*;

    /// Completely independent direct `betaincinv`/`betainccinv` Student-$t$ reference (non-homologous).
    fn direct_betaincinv_student_t_ppf(df: f64, p: f64) -> f64 {
        if p == 0.5 {
            return 0.0;
        }
        if p > 0.5 {
            return -direct_betaincinv_student_t_ppf(df, 1.0 - p);
        }
        if p < 0.25 {
            if df >= 10.0 {
                let w = betainccinv(0.5, 0.5 * df, 2.0 * p);
                -(df * w / (1.0 - w)).sqrt()
            } else {
                let z = betaincinv(0.5 * df, 0.5, 2.0 * p);
                -(df * (1.0 - z) / z).sqrt()
            }
        } else {
            let w = betaincinv(0.5, 0.5 * df, 1.0 - 2.0 * p);
            -(df * w / (1.0 - w)).sqrt()
        }
    }

    fn assert_rel_close(got: f64, expected: f64, rel_tol: f64, ctx: &str) {
        assert!(
            got.is_finite() && expected.is_finite(),
            "{ctx}: non-finite got={got}, expected={expected}"
        );
        let denom = expected.abs().max(1e-300);
        let rel = (got - expected).abs() / denom;
        assert!(
            rel <= rel_tol,
            "{ctx}: got={got:.17e}, expected={expected:.17e}, rel_err={rel:.3e} > tol={rel_tol:.3e}"
        );
    }

    #[test]
    fn student_t_ppf_isf_direct_betaincinv_parity_and_roundtrip() {
        let dfs = [
            0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.3, 6.0, 7.0,
            10.0, 20.0, 30.0, 100.0, 500.0, 1000.0, 1e4,
        ];
        let probs = [
            1e-12,
            1e-6,
            1e-4,
            0.005,
            0.01,
            0.025,
            0.05,
            0.1,
            0.249_999,
            0.25,
            0.250_001,
            0.4,
            0.499,
            0.5,
            0.501,
            0.75,
            0.975,
            1.0 - 1e-4,
            1.0 - 1e-12,
        ];

        for &df in &dfs {
            let dist = StudentT::new(df).unwrap();
            for &p in &probs {
                let q = dist.ppf(p);
                let isf_q = dist.isf(p);
                assert_eq!(
                    isf_q.to_bits(),
                    (0.0 - q).to_bits(),
                    "isf(p) == -ppf(p) for df={df}, p={p}"
                );

                // Independent direct betaincinv oracle (skip tiny df where z underflows f64)
                let z_est = if q.is_finite() && q.abs() < 1e150 {
                    df / (df + q * q)
                } else {
                    0.0
                };
                if z_est > 1e-280 && (1e-12..=1.0 - 1e-12).contains(&p) {
                    let ref_q = direct_betaincinv_student_t_ppf(df, p);
                    if ref_q.is_finite() {
                        assert_rel_close(
                            q,
                            ref_q,
                            1e-12,
                            &format!("direct betaincinv parity df={df} p={p}"),
                        );
                    }
                }

                // Independent roundtrip via betainc/betaincc standard_student_t_cdf AND dist.cdf/sf
                if q.is_finite() && q.abs() < 1e140 {
                    let c_betainc = standard_student_t_cdf(df, q);
                    let c_dist = dist.cdf(q);
                    let s_dist = dist.sf(isf_q);
                    if p <= 0.5 {
                        let tail_tol = 1e-12 * p;
                        assert!(
                            (c_betainc - p).abs() <= tail_tol,
                            "betainc roundtrip df={df} p={p:e} q={q:e}: got={c_betainc:.17e}, diff={:.3e}",
                            (c_betainc - p).abs()
                        );
                        assert!(
                            (c_dist - p).abs() <= tail_tol,
                            "dist.cdf roundtrip df={df} p={p:e} q={q:e}: got={c_dist:.17e}, diff={:.3e}",
                            (c_dist - p).abs()
                        );
                        assert!(
                            (s_dist - p).abs() <= tail_tol,
                            "dist.sf(isf) roundtrip df={df} p={p:e}: got={s_dist:.17e}, diff={:.3e}",
                            (s_dist - p).abs()
                        );
                    } else {
                        let tail = 1.0 - p;
                        let tail_tol = 1e-12 * tail;
                        assert!(
                            (c_betainc - p).abs() <= 1e-13,
                            "betainc upper roundtrip df={df} p={p:e}: got={c_betainc:.17e}"
                        );
                        assert!(
                            (c_dist - p).abs() <= 1e-13,
                            "dist.cdf upper roundtrip df={df} p={p:e}: got={c_dist:.17e}"
                        );
                        assert!(
                            (dist.sf(q) - tail).abs() <= tail_tol,
                            "dist.sf(ppf) upper tail df={df} p={p:e}: got={:.17e}, expected={tail:e}",
                            dist.sf(q)
                        );
                        assert!(
                            (s_dist - p).abs() <= 1e-13,
                            "dist.sf(isf) upper roundtrip df={df} p={p:e}: got={s_dist:.17e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn student_t_closed_forms_large_df_extreme_tails_and_scipy_oracle() {
        // Certified SciPy 1.18.1 reference table spanning tiny df, exact closed forms,
        // fractional df, moderate/large df, and V11 df up to 1e200.
        let scipy_cases: &[(f64, f64, f64)] = &[
            (0.1, 0.0001, -1.6044257056665583e36),
            (0.1, 0.25, -168.23607319770693),
            (0.5, 1e-15, -1.0284911563163399e29),
            (0.5, 0.0001, -10284911.56316338),
            (0.5, 0.25, -1.5537739740300383),
            (1.0, 1e-15, -318309886183790.7),
            (1.0, 0.0001, -3183.0987571181513),
            (1.0, 0.25, -1.0000000000000002),
            (1.0, 0.75, 1.0000000000000002),
            (1.5, 1e-15, -5219469427.344637),
            (1.5, 0.0001, -242.2640988465063),
            (1.5, 0.25, -0.8725946625415716),
            (2.0, 1e-15, -22360679.77499786),
            (2.0, 0.0001, -70.70007107496428),
            (2.0, 0.25, -0.8164965809277261),
            (3.0, 1e-15, -103311.08359284987),
            (3.0, 0.0001, -22.203742273204178),
            (3.0, 0.1, -1.6377443536962089),
            (3.0, 0.4, -0.2766706623326898),
            (4.0, 1e-15, -7400.827819722824),
            (4.0, 0.0001, -13.033671720896455),
            (4.0, 0.25, -0.7406970841126829),
            (4.0, 0.9, 1.533206274058944),
            (5.0, 1e-15, -1568.3911928228774),
            (5.0, 1e-6, -24.771029720515948),
            (5.0, 0.0001, -9.677566300882592),
            (5.0, 0.005, -4.032142983555229),
            (5.0, 0.025, -2.5705818356363155),
            (5.0, 0.25, -0.7266868438004226),
            (5.0, 0.4, -0.2671808657041451),
            (5.0, 0.999999999999999, 1568.642029629608),
            (5.3, 1e-15, -1108.803898043174),
            (5.3, 0.0001, -9.07143791243198),
            (5.3, 0.025, -2.527427788268118),
            (5.3, 0.25, -0.7235675349172083),
            (10.0, 1e-15, -81.04089088003934),
            (10.0, 0.0001, -5.693820101457513),
            (10.0, 0.25, -0.6998120613124317),
            (30.0, 1e-100, -10810.645001143976),
            (30.0, 1e-15, -14.925858475139002),
            (30.0, 0.0001, -4.233985957272021),
            (30.0, 0.25, -0.6827556933212927),
            (100.0, 1e-100, -96.31474307783093),
            (100.0, 1e-15, -9.40459275466728),
            (100.0, 0.0001, -3.8615997909500597),
            (100.0, 0.25, -0.6769510430114717),
            (1e6, 1e-100, -21.27586598549062),
            (1e6, 1e-15, -7.941472518403508),
            (1e6, 0.0001, -3.7190302747625434),
            (1e6, 0.25, -0.6744899955310875),
            (1e12, 1e-100, -21.27345356337752),
            (1e12, 1e-15, -7.941345326298188),
            (1e12, 0.25, -0.6744897501963267),
            (1e200, 1e-300, -37.04709629936121),
            (1e200, 1e-100, -21.273453560965326),
            (1e200, 1e-15, -7.941345326170997),
            (1e200, 0.25, -0.6744897501960818),
        ];

        for &(df, p, expected) in scipy_cases {
            let dist = StudentT::new(df).unwrap();
            let got = dist.ppf(p);
            assert_rel_close(
                got,
                expected,
                1e-13,
                &format!("scipy oracle df={df} p={p:e}"),
            );
            let got_isf = dist.isf(p);
            assert_rel_close(
                got_isf,
                -expected,
                1e-13,
                &format!("scipy isf oracle df={df} p={p:e}"),
            );
        }

        // Exact algebraic identity checks for df = 1, 2, 4 (zero cancellation near 0.5 and tails)
        let t1 = StudentT::new(1.0).unwrap();
        let t2 = StudentT::new(2.0).unwrap();
        let t4 = StudentT::new(4.0).unwrap();
        for &p in &[
            1e-300,
            1e-100,
            1e-15,
            0.01,
            0.25,
            0.5 - 1e-12,
            0.75,
            1.0 - 1e-15,
        ] {
            let q1 = t1.ppf(p);
            assert!(q1.is_finite());
            let q2 = t2.ppf(p);
            assert!(q2.is_finite());
            if (0.01..=0.99).contains(&p) {
                let exact2 = (2.0 * p - 1.0) / (2.0 * p * (1.0 - p)).sqrt();
                assert_rel_close(q2, exact2, 1e-14, "df=2 closed form");
            }
            let q4 = t4.ppf(p);
            assert!(q4.is_finite());
            // Verify df=4 cubic identity: s * (3 - s^2) / 2 == 2p - 1 where s = t / sqrt(4 + t^2)
            if (1e-10..=1.0 - 1e-10).contains(&p) {
                let s = q4 / (4.0 + q4 * q4).sqrt();
                let lhs = 0.5 * s * (3.0 - s * s);
                let rhs = 2.0 * p - 1.0;
                assert!(
                    (lhs - rhs).abs() <= 1e-14,
                    "df=4 cubic identity p={p:e}: lhs={lhs:.17e}, rhs={rhs:.17e}"
                );
            }
        }

        // V11 large-df asymptotic convergence to Normal + exact leading (z^3 + z)/(4*df) correction
        for &df in &[1e6_f64, 1e12, 1e16, 1e100, 1e200] {
            let dist = StudentT::new(df).unwrap();
            for &p in &[1e-300, 1e-100, 1e-15, 1e-4, 0.25, 0.5, 0.75, 1.0 - 1e-15] {
                let got = dist.ppf(p);
                let z = norm_ppf(p);
                let z2 = z * z;
                let z_cf1 = z + (z * z2 + z) / (4.0 * df);
                let r = (z2 + 1.0) / df;
                let tol = (1e-14 + 2.0 * r * r) * z.abs().max(1.0);
                assert!(
                    (got - z_cf1).abs() <= tol,
                    "V11 large-df CF1 limit df={df:e} p={p:e}: got={got}, z_cf1={z_cf1}, diff={:.3e} > tol={tol:.3e}",
                    (got - z_cf1).abs()
                );
                if df >= 1e20 {
                    assert!(
                        (got - z).abs() <= 1e-14 * z.abs().max(1.0),
                        "V11 normal limit df={df:e} p={p:e}: got={got}, z={z}"
                    );
                }
            }
        }

        // Extreme tail p = 1e-300 on moderate df=5 matches analytical power-law asymptote
        let t5 = StudentT::new(5.0).unwrap();
        let q5_300 = t5.ppf(1e-300);
        assert_rel_close(q5_300, -1.568392559099332e60, 1e-13, "df=5 p=1e-300");
        assert_rel_close(
            t5.isf(1e-300),
            1.568392559099332e60,
            1e-13,
            "df=5 isf 1e-300",
        );
    }

    #[test]
    fn student_t_boundaries_slices_loc_scale_and_serde() {
        let std_t = StudentT::new(5.0).unwrap();
        let shifted = StudentT::with_loc_scale(5.0, -2.25, 3.5).unwrap();

        // Exact boundaries, out-of-range, and NaN
        for dist in [std_t, shifted] {
            assert_eq!(dist.ppf(0.0), f64::NEG_INFINITY);
            assert_eq!(dist.ppf(-0.0), f64::NEG_INFINITY);
            assert_eq!(dist.ppf(1.0), f64::INFINITY);
            assert_eq!(dist.ppf(0.5), dist.loc());
            assert_eq!(dist.isf(0.0), f64::INFINITY);
            assert_eq!(dist.isf(1.0), f64::NEG_INFINITY);
            assert_eq!(dist.isf(0.5), dist.loc());
            for &bad in &[
                -1e-300,
                -0.5,
                1.0 + f64::EPSILON,
                2.0,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NAN,
            ] {
                assert!(dist.ppf(bad).is_nan(), "ppf({bad}) must be NaN");
                assert!(dist.isf(bad).is_nan(), "isf({bad}) must be NaN");
            }
        }

        // Bit-for-bit parity of slice methods vs scalar methods + location-scale equivariance
        let ps = [
            f64::NAN,
            -0.1,
            0.0,
            1e-300,
            1e-15,
            1e-4,
            0.005,
            0.025,
            0.25,
            0.5,
            0.75,
            1.0 - 1e-4,
            1.0 - 1e-15,
            1.0,
            1.5,
        ];
        for dist in [std_t, shifted] {
            let mut fused_ppf = vec![0.0; ps.len()];
            let mut fused_isf = vec![0.0; ps.len()];
            dist.ppf_isf_slice(&ps, &mut fused_ppf, &mut fused_isf);
            for (i, &p) in ps.iter().enumerate() {
                let sp = dist.ppf(p);
                let si = dist.isf(p);
                if sp.is_nan() {
                    assert!(fused_ppf[i].is_nan());
                    assert!(fused_isf[i].is_nan());
                } else {
                    assert_eq!(fused_ppf[i].to_bits(), sp.to_bits(), "fused_ppf[{i}]");
                    assert_eq!(fused_isf[i].to_bits(), si.to_bits(), "fused_isf[{i}]");
                }
            }
        }

        // Serde JSON wire compatibility: {"df":5.0,"loc":-2.25,"scale":3.5}
        let json = serde_json::to_string(&shifted).unwrap();
        assert!(
            !json.contains("kernel"),
            "serde wire format must only contain df/loc/scale"
        );
        let roundtrip: StudentT = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, shifted);
        assert_rel_close(roundtrip.ppf(0.025), shifted.ppf(0.025), 1e-15, "serde ppf");
        assert_rel_close(
            roundtrip.log_pdf(1.5),
            shifted.log_pdf(1.5),
            1e-15,
            "serde log_pdf",
        );
    }

    #[test]
    fn student_t_log_pdf_large_df_and_s0_boundary_continuity() {
        // 260-digit certified reference values covering df in [1e16, 1e20, 1e200],
        // the s0 = |t| / sqrt(df) == 1e-8 crossover, large x (9e5, 1e6, 1e7, 1e92, 1e93, 1e100),
        // and tiny x = 1e-150 (regression for the old hardcoded at < 1e6 truncation jump).
        let cases: &[(f64, f64, f64)] = &[
            (1e16, 1e-150, -0.9189385332046728),
            (1e16, 0.999999, -1.4189375332051728),
            (1e16, 1.0, -1.418938533204673),
            (1e16, 1.000001, -1.4189395332051729),
            (1e16, 1e5, -4999997500.920606),
            (1e16, 9e5, -404983598386.60016),
            (1e16, 1e6, -499975001667.4607),
            (1e16, 1e7, -49751654265841.336),
            (1e20, 1e-150, -0.9189385332046728),
            (1e20, 1.0, -1.4189385332046727),
            (1e20, 9e5, -404999998360.66895),
            (1e20, 1e6, -499999997500.91895),
            (1e20, 1e7, -49999975000017.586),
            (1e200, 1e-150, -0.9189385332046728),
            (1e200, 1.0, -1.4189385332046727),
            (1e200, 1e5, -5000000000.918939),
            (1e200, 9e5, -405000000000.91895),
            (1e200, 1e6, -500000000000.91895),
            (1e200, 1e7, -50000000000000.92),
            (1e200, 1e92, -5e183),
            (1e200, 1e93, -4.999999999999975e185),
            (1e200, 1e100, -3.4657359027997267e199),
        ];

        for &(df, x, expected) in cases {
            let dist = StudentT::new(df).unwrap();
            let got = dist.log_pdf(x);
            assert_rel_close(
                got,
                expected,
                1e-14,
                &format!("StudentT::log_pdf df={df:e} x={x:e}"),
            );
            assert_eq!(
                dist.log_pdf(-x).to_bits(),
                got.to_bits(),
                "even symmetry of log_pdf at df={df:e} x={x:e}"
            );
        }

        // Strict continuity right across the dimensionless s0 = 1e-8 crossover
        for &df in &[1e16_f64, 1e20, 1e200] {
            let dist = StudentT::new(df).unwrap();
            let x_cross = 1e-8 * df.sqrt();
            let lo = dist.log_pdf(x_cross * (1.0 - 1e-12));
            let mid = dist.log_pdf(x_cross);
            let hi = dist.log_pdf(x_cross * (1.0 + 1e-12));
            assert!(
                lo >= mid && mid >= hi,
                "monotonicity across s0=1e-8 for df={df:e}: lo={lo}, mid={mid}, hi={hi}"
            );
            assert_rel_close(lo, hi, 1e-10, &format!("s0=1e-8 continuity df={df:e}"));
        }
    }
}
