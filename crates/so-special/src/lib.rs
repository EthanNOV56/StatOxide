//! Audited pure-Rust special functions, tail-accurate inverses, quadrature, and FFT primitives
//! for StatOxide.
//!
//! `so-special` is an independent kernel root crate with zero workspace dependencies and
//! sole workspace ownership of `libm`. Every special function and numerical primitive is
//! engineered for $10^{-12}\text{--}10^{-15}$ relative accuracy across interior, large-parameter,
//! and extreme-tail regimes without catastrophic cancellation.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod analytic;
pub mod bessel;
pub mod beta;
pub mod erf;
pub mod fft;
pub mod gamma;
pub mod noncentral;
pub mod numerics;

pub use analytic::{exp1, expi, hurwitz_zeta, spence, zeta};
pub use bessel::{
    bessel_i0, bessel_i0e, bessel_i1, bessel_i1e, bessel_iv, bessel_ive, bessel_j0, bessel_j1,
    bessel_jn, bessel_k0, bessel_k0e, bessel_k1, bessel_k1e, bessel_kv, bessel_kve, bessel_y0,
    bessel_y1, bessel_yn, lambert_w0, lambert_wm1, wright_omega,
};
pub use beta::{betainc, betaincc, betainccinv, betaincinv};
pub use erf::{
    erf, erfc, erfcinv, erfcx, erfinv, log_ndtr, log_norm_sf, ndtri_exp, norm_cdf, norm_isf,
    norm_pdf, norm_ppf, norm_ppf_slice, norm_sf, owens_t,
};
pub use fft::{Complex64, autocovariance_fft, correlate_fft_lags, fft, ifft, rfft};
pub use gamma::{
    beta, digamma, gammainc, gammaincc, gammainccinv, gammaincinv, lbeta, lgamma, lgamma_sign,
    ln_binomial, ln_factorial, polygamma, tgamma, trigamma,
};
pub use noncentral::{
    hyp1f1, hyp2f1, ncf_cdf, ncf_log_pdf, ncf_sf, nchisq_cdf, nchisq_sf, nct_cdf, student_t_cdf,
};
pub use numerics::{
    NeumaierSum, boxcox, boxcox1p, expit, gauss_hermite_nodes_weights,
    gauss_legendre_nodes_weights, log1mexp, logaddexp, logit, logsubexp, logsumexp, quad_adaptive,
    softplus, xlog1py, xlogy,
};

#[cfg(test)]
mod tests {
    use std::f64::consts::{E, LN_2, PI};

    use super::*;

    fn assert_rel_close(got: f64, expected: f64, rel_tol: f64, ctx: &str) {
        assert!(
            got.is_finite() && expected.is_finite(),
            "{ctx}: non-finite value got={got}, expected={expected}"
        );
        let denom = expected.abs().max(1e-300);
        let rel = (got - expected).abs() / denom;
        assert!(
            rel <= rel_tol,
            "{ctx}: got={got:.16e}, expected={expected:.16e}, rel_err={rel:.3e} > tol={rel_tol:.3e}"
        );
    }

    fn assert_abs_close(got: f64, expected: f64, abs_tol: f64, ctx: &str) {
        let diff = (got - expected).abs();
        assert!(
            diff <= abs_tol,
            "{ctx}: got={got:.16e}, expected={expected:.16e}, abs_err={diff:.3e} > tol={abs_tol:.3e}"
        );
    }

    #[test]
    fn gamma_beta_factorials_and_stirling_accuracy() {
        assert_rel_close(tgamma(5.0), 24.0, 1e-15, "tgamma(5)");
        assert_rel_close(tgamma(0.5), PI.sqrt(), 1e-15, "tgamma(0.5)");

        let (lg, sgn) = lgamma_sign(-2.5);
        assert_eq!(sgn, -1);
        // Gamma(-2.5) = -8/15 * sqrt(pi)
        assert_rel_close(
            lg.exp(),
            (8.0 / 15.0) * PI.sqrt(),
            1e-14,
            "lgamma_sign(-2.5)",
        );

        assert_eq!(ln_factorial(0), 0.0);
        assert_eq!(ln_factorial(1), 0.0);
        assert_rel_close(ln_factorial(10).exp(), 3_628_800.0, 1e-14, "10!");
        assert_rel_close(ln_binomial(10, 3).exp(), 120.0, 1e-14, "C(10,3)");
        assert_eq!(ln_binomial(5, 6), f64::NEG_INFINITY);

        // Beta symmetry & identity B(a, b) = B(b, a) and B(a + 1, b) = (a / (a + b)) * B(a, b)
        for &(a, b) in &[(0.5, 0.5), (2.5, 1e10), (1e-6, 1e8), (1e6, 1e6), (1e3, 1e9)] {
            assert_rel_close(lbeta(a, b), lbeta(b, a), 1e-15, "lbeta symmetry");
            let lhs = lbeta(a + 1.0, b);
            let rhs = lbeta(a, b) + (a / (a + b)).ln();
            assert_rel_close(lhs, rhs, 1e-13, "lbeta recurrence");
        }
        assert_rel_close(beta(0.5, 0.5), PI, 1e-15, "beta(0.5, 0.5) = pi");
        assert_rel_close(beta(3.0, 4.0), 1.0 / 60.0, 1e-15, "beta(3, 4)");
    }

    #[test]
    fn digamma_trigamma_polygamma_identities() {
        use std::f64::consts::EULER_GAMMA;
        assert_rel_close(digamma(1.0), -EULER_GAMMA, 1e-14, "digamma(1)");
        assert_rel_close(
            digamma(0.5),
            -EULER_GAMMA - 2.0 * LN_2,
            1e-14,
            "digamma(0.5)",
        );
        assert_rel_close(trigamma(1.0), PI * PI / 6.0, 1e-15, "trigamma(1)");
        assert_rel_close(trigamma(0.5), PI * PI / 2.0, 1e-15, "trigamma(0.5)");

        // Recurrence: psi(x + 1) = psi(x) + 1/x, psi_1(x + 1) = psi_1(x) - 1/x^2
        for &x in &[-3.3, -0.25, 0.15, 2.7, 15.4] {
            assert_rel_close(digamma(x + 1.0), digamma(x) + 1.0 / x, 1e-13, "digamma rec");
            assert_rel_close(
                trigamma(x + 1.0),
                trigamma(x) - 1.0 / (x * x),
                1e-13,
                "trigamma rec",
            );
            // psi''(x + 1) = psi''(x) + 2/x^3
            assert_rel_close(
                polygamma(2, x + 1.0),
                polygamma(2, x) + 2.0 / (x * x * x),
                1e-12,
                "polygamma(2) rec",
            );
        }

        // Known values: psi^{(2)}(1) = -2 zeta(3), psi^{(3)}(1) = pi^4 / 15
        assert_rel_close(polygamma(2, 1.0), -2.4041138063191885, 1e-14, "psi2(1)");
        assert_rel_close(polygamma(3, 1.0), PI.powi(4) / 15.0, 1e-14, "psi3(1)");
        assert!(digamma(0.0).is_nan());
        assert!(digamma(-3.0).is_nan());
        assert_eq!(trigamma(-2.0), f64::INFINITY);
    }

    #[test]
    fn gammainc_and_inverse_roundtrips() {
        // Exact closed forms: P(1, x) = 1 - e^{-x}, Q(1, x) = e^{-x}, P(0.5, x) = erf(sqrt(x))
        for &x in &[0.1, 1.0, 5.0, 30.0] {
            assert_rel_close(gammainc(1.0, x), -(-x).exp_m1(), 1e-14, "P(1, x)");
            assert_rel_close(gammaincc(1.0, x), (-x).exp(), 1e-14, "Q(1, x)");
            assert_rel_close(gammainc(0.5, x), erf(x.sqrt()), 1e-14, "P(0.5, x)");
            assert_rel_close(gammaincc(0.5, x), erfc(x.sqrt()), 1e-14, "Q(0.5, x)");
        }

        // Partition of unity across small, medium, and large a (including Temme regime)
        for &(a, x) in &[
            (0.25, 0.8),
            (3.5, 4.2),
            (50.0, 48.0),
            (1500.0, 1480.0),
            (10_000.0, 10_000.0),
            (1e6, 1.001e6),
        ] {
            assert_abs_close(gammainc(a, x) + gammaincc(a, x), 1.0, 1e-14, "P + Q = 1");
        }

        // Inverse roundtrips across wide a and extreme probabilities
        for &a in &[0.2, 0.5, 1.0, 3.5, 25.0, 2000.0] {
            for &p in &[1e-12, 1e-6, 0.05, 0.5, 0.95, 1.0 - 1e-10] {
                let x = gammaincinv(a, p);
                assert_rel_close(gammainc(a, x), p, 1e-12, "gammainc(gammaincinv)");
            }
            for &q in &[1e-200, 1e-100, 1e-20, 1e-6, 0.25, 0.9] {
                let x = gammainccinv(a, q);
                assert_rel_close(gammaincc(a, x), q, 1e-11, "gammaincc(gammainccinv)");
            }
        }
    }

    #[test]
    fn betainc_and_inverse_roundtrips() {
        // Exact polynomial: I_x(2, 3) = 6 x^2 - 8 x^3 + 3 x^4
        for &x in &[0.05_f64, 0.3, 0.5, 0.8, 0.99] {
            let exact = 6.0 * x * x - 8.0 * x.powi(3) + 3.0 * x.powi(4);
            assert_rel_close(betainc(2.0, 3.0, x), exact, 1e-14, "I_x(2, 3)");
            assert_abs_close(
                betainc(2.0, 3.0, x) + betaincc(2.0, 3.0, x),
                1.0,
                1e-15,
                "I + Ic = 1",
            );
        }

        // Symmetry I_{0.5}(a, a) = 0.5 even for very large a
        for &a in &[0.1, 1.5, 50.0, 5000.0, 50_000.0] {
            assert_abs_close(betainc(a, a, 0.5), 0.5, 1e-13, "I_0.5(a,a)=0.5");
        }

        // Near-zero tiny a where 1 - x == 1.0 in f64: betaincc must NOT round 1 - x to 1.0
        let x_tiny: f64 = 1e-20;
        let expected_c = 1.0 - x_tiny.powf(0.01);
        assert_rel_close(
            betaincc(0.01, 1.0, x_tiny),
            expected_c,
            1e-13,
            "betaincc tiny x",
        );

        // Inverse roundtrips across small (< 1), medium, and large (> 1e4) parameters
        for &(a, b) in &[
            (0.25, 0.35),
            (0.5, 5.0),
            (2.0, 3.0),
            (15.0, 40.0),
            (20_000.0, 30_000.0),
        ] {
            for &p in &[1e-10, 1e-4, 0.1, 0.5, 0.9, 1.0 - 1e-8] {
                let x = betaincinv(a, b, p);
                if p <= 0.5 {
                    assert_rel_close(betainc(a, b, x), p, 1e-12, "betainc(betaincinv)");
                } else if x < 1.0 {
                    assert_rel_close(betaincc(a, b, x), 1.0 - p, 1e-11, "betaincc(betaincinv)");
                } else {
                    // When b < 1 causes true 1 - x < f64::EPSILON / 2 (e.g. a=0.25, b=0.35, q=1e-8 => 1 - x ~ 1.27e-22),
                    // x rounds to exact 1.0 in f64; verify the mirrored lower quantile directly!
                    let y = betaincinv(b, a, 1.0 - p);
                    assert_rel_close(betainc(b, a, y), 1.0 - p, 1e-12, "mirrored betaincinv");
                }
            }
        }
        // Direct upper-tail betainccinv roundtrips where 1 - x is representable in f64
        for &(a, b) in &[(0.5, 5.0), (2.0, 3.0), (15.0, 40.0), (20_000.0, 30_000.0)] {
            for &q in &[1e-12, 1e-6, 0.05, 0.5] {
                let x = betainccinv(a, b, q);
                assert_rel_close(betaincc(a, b, x), q, 1e-11, "betaincc(betainccinv)");
            }
        }
    }

    #[test]
    fn erf_norm_tails_inverses_and_owens_t() {
        // erfcx agreement and large-x no-overflow
        for &x in &[0.0_f64, 1.0, 4.9, 5.0, 5.1, 15.0, 25.0] {
            let ref_val = (x * x).exp() * erfc(x);
            assert_rel_close(erfcx(x), ref_val, 1e-14, "erfcx interior");
        }
        // Extreme x = 1000: erfcx(x) ~ 1/(sqrt(pi)*x) * (1 - 1/(2x^2))
        let x_big: f64 = 1000.0;
        let asym = (1.0 - 0.5 / (x_big * x_big)) / (PI.sqrt() * x_big);
        assert_rel_close(erfcx(x_big), asym, 1e-11, "erfcx(1000)");

        // Extreme left tail log_ndtr(-50) and log_ndtr(-1e6)
        // ln Phi(-x) = -x^2/2 - 0.5*ln(2*pi) - ln(x) - 1/x^2 + 5/(2 x^4) - ...
        let x50: f64 = 50.0;
        let asym50 = -0.5 * x50 * x50 - 0.5 * (2.0 * PI).ln() - x50.ln() - 1.0 / (x50 * x50)
            + 2.5 / x50.powi(4);
        assert_rel_close(log_ndtr(-x50), asym50, 1e-12, "log_ndtr(-50)");
        assert_rel_close(log_norm_sf(x50), asym50, 1e-12, "log_norm_sf(50)");
        assert!(log_ndtr(-1e6).is_finite());
        assert_rel_close(log_ndtr(-1e6), -0.5e12, 1e-9, "log_ndtr(-1e6)");

        // Normal PPF / ISF roundtrips
        for &p in &[1e-100, 1e-15, 1e-6, 0.025, 0.5, 0.975, 1.0 - 1e-14] {
            let z = norm_ppf(p);
            if p <= 0.5 {
                assert_rel_close(norm_cdf(z), p, 1e-13, "norm_cdf(norm_ppf)");
            } else {
                assert_rel_close(norm_sf(z), 1.0 - p, 1e-12, "norm_sf(norm_ppf)");
            }
        }
        assert_rel_close(
            norm_isf(1e-200),
            -norm_ppf(1e-200),
            1e-15,
            "norm_isf symmetry",
        );

        // erfinv / erfcinv roundtrips (including tiny y)
        for &y in &[-0.999999, -0.5, -1e-10, 0.0, 1e-10, 0.5, 0.999999] {
            let x = erfinv(y);
            assert_abs_close(erf(x), y, 1e-14, "erf(erfinv)");
        }
        for &y in &[1e-100, 1e-8, 0.5, 1.0, 1.5, 2.0 - 1e-8] {
            let x = erfcinv(y);
            if y <= 1.0 {
                assert_rel_close(erfc(x), y, 1e-13, "erfc(erfcinv)");
            } else {
                assert_rel_close(2.0 - erfc(x), 2.0 - y, 1e-12, "erfc(erfcinv) upper");
            }
        }

        // Owen's T identities: T(0, a) = atan(a)/(2*pi), T(h, 1) = 0.5*Phi(-h)*(1 - Phi(-h)),
        // T(h, -a) = -T(h, a), T(-h, a) = T(h, a), and continuity across a = 1
        assert_rel_close(
            owens_t(0.0, 2.5),
            2.5_f64.atan() / (2.0 * PI),
            1e-15,
            "T(0, a)",
        );
        let h = 1.7;
        let sf = norm_sf(h);
        assert_rel_close(owens_t(h, 1.0), 0.5 * sf * (1.0 - sf), 1e-15, "T(h, 1)");
        assert_rel_close(
            owens_t(h, 0.9999999),
            owens_t(h, 1.0000001),
            1e-6,
            "T continuity at a=1",
        );
        assert_eq!(owens_t(h, -0.7), -owens_t(h, 0.7));
        assert_eq!(owens_t(-h, 2.3), owens_t(h, 2.3));
    }

    #[test]
    fn bessel_wronskians_general_order_and_lambert_w() {
        // Wronskian for J, Y: J_0(x) Y_1(x) - J_1(x) Y_0(x) = -2 / (pi * x)
        for &x in &[0.5, 2.0, 10.0] {
            let w = bessel_j0(x) * bessel_y1(x) - bessel_j1(x) * bessel_y0(x);
            assert_rel_close(w, -2.0 / (PI * x), 1e-13, "J/Y Wronskian");
            assert_rel_close(bessel_jn(0, x), bessel_j0(x), 1e-15, "jn(0)");
            assert_rel_close(bessel_yn(1, x), bessel_y1(x), 1e-15, "yn(1)");
        }

        // Scaled Wronskian for I_0, I_1, K_0, K_1 across huge range: i0e*k1e + i1e*k0e = 1/x
        for &x in &[
            1e-4, 0.5, 1.99, 2.0, 2.01, 7.99, 8.0, 8.01, 50.0, 1000.0, 1e6,
        ] {
            let w = bessel_i0e(x) * bessel_k1e(x) + bessel_i1e(x) * bessel_k0e(x);
            assert_rel_close(w, 1.0 / x, 1e-13, "I/K order-0 Wronskian");
        }
        assert_rel_close(
            bessel_i0(3.0),
            bessel_i0e(3.0) * 3.0_f64.exp(),
            1e-15,
            "i0/i0e",
        );
        assert_rel_close(
            bessel_k1(3.0),
            bessel_k1e(3.0) * (-3.0_f64).exp(),
            1e-15,
            "k1/k1e",
        );

        // General-order Wronskian: ive(nu, x)*kve(nu+1, x) + ive(nu+1, x)*kve(nu, x) = 1/x
        for &nu in &[0.0, 0.25, 0.5, 1.5, 2.5, 7.3] {
            for &x in &[0.2, 2.0, 10.0, 40.0] {
                let w = bessel_ive(nu, x) * bessel_kve(nu + 1.0, x)
                    + bessel_ive(nu + 1.0, x) * bessel_kve(nu, x);
                assert_rel_close(w, 1.0 / x, 1e-12, "general I/K Wronskian");
            }
        }

        // Exact half-integer K_{3/2}(x) = sqrt(pi/(2x)) * e^{-x} * (1 + 1/x) (Matérn 3/2!)
        for &x in &[0.3_f64, 2.0, 12.0] {
            let exact = (0.5 * PI / x).sqrt() * (-x).exp() * (1.0 + 1.0 / x);
            assert_rel_close(bessel_kv(1.5, x), exact, 1e-14, "K_{3/2}");
            assert_rel_close(bessel_kv(-1.5, x), exact, 1e-14, "K_{-3/2} symmetry");
        }

        // Negative-order I_{-1/2}(x) = sqrt(2/(pi*x)) cosh(x)
        let x: f64 = 2.5;
        assert_rel_close(
            bessel_iv(-0.5, x),
            (2.0 / (PI * x)).sqrt() * x.cosh(),
            1e-13,
            "I_{-1/2}",
        );

        // Lambert W roundtrips w * exp(w) == x
        for &x in &[-0.3678, -0.2, -1e-6, 0.0, 1e-6, 1.0, E, 100.0, 1e50] {
            let w = lambert_w0(x);
            if x == 0.0 {
                assert_eq!(w, 0.0);
            } else {
                assert_rel_close(w * w.exp(), x, 1e-14, "W0(x) * exp(W0(x)) = x");
            }
        }
        assert_rel_close(lambert_w0(E), 1.0, 1e-15, "W0(e) = 1");
        assert_eq!(lambert_w0(-1.0 / E), -1.0);

        for &x in &[-0.3678, -0.2, -0.01, -1e-12, -1e-100] {
            let w = lambert_wm1(x);
            assert!(w <= -1.0);
            assert_rel_close(w + (-w).ln(), (-x).ln(), 1e-14, "Wm1 log identity");
        }
    }

    #[test]
    fn noncentral_and_hypergeometric_identities() {
        // Noncentral matches central at nc == 0
        assert_rel_close(
            nchisq_cdf(6.0, 4.0, 0.0),
            gammainc(2.0, 3.0),
            1e-15,
            "nchisq nc=0",
        );
        assert_rel_close(
            nchisq_sf(6.0, 4.0, 0.0),
            gammaincc(2.0, 3.0),
            1e-15,
            "nchisq sf nc=0",
        );
        assert_abs_close(nct_cdf(0.0, 5.0, 0.0), 0.5, 1e-15, "nct(0, df, 0)");
        assert_rel_close(
            ncf_cdf(2.0, 4.0, 6.0, 0.0),
            betainc(2.0, 3.0, 8.0 / 14.0),
            1e-15,
            "ncf nc=0",
        );

        // Large nc = 1000: no underflow, CDF + SF = 1
        let c = nchisq_cdf(1050.0, 50.0, 1000.0);
        let s = nchisq_sf(1050.0, 50.0, 1000.0);
        assert!(c > 0.45 && c < 0.55);
        assert_abs_close(c + s, 1.0, 1e-14, "nchisq large nc partition");

        // Noncentral t symmetry across all 4 quadrants: F(x; df, nc) + F(-x; df, -nc) == 1
        for &(x, df, nc) in &[
            (2.5, 5.0, 1.5),
            (1.0, 10.0, 10.0),
            (12.0, 10.0, 10.0),
            (-1.8, 7.0, 2.5),
            (-2.0, 0.5, 1.5),
        ] {
            let lhs = nct_cdf(x, df, nc) + nct_cdf(-x, df, -nc);
            assert_abs_close(lhs, 1.0, 1e-12, "nct symmetry");
        }
        // Extreme left tail of Q1 noncentral t (verified to 50 digits)
        assert_rel_close(
            nct_cdf(1.0, 10.0, 10.0),
            7.959145429887553e-19,
            1e-12,
            "nct extreme tail",
        );
        assert_rel_close(
            nct_cdf(0.0, 8.0, 2.0),
            norm_cdf(-2.0),
            1e-15,
            "nct(0) = Phi(-nc)",
        );

        // Noncentral F monotonicity and large nc = 500
        let f1 = ncf_cdf(1.0, 5.0, 20.0, 500.0);
        let f2 = ncf_cdf(100.0, 5.0, 20.0, 500.0);
        let f3 = ncf_cdf(200.0, 5.0, 20.0, 500.0);
        assert!(f1 < f2 && f2 < f3 && f3 < 1.0);

        // 1F1 identities: 1F1(a; a; z) = exp(z), 1F1(1; 2; z) = (exp(z) - 1)/z,
        // Kummer transform, and large negative z
        assert_rel_close(hyp1f1(2.5, 2.5, 3.0), 3.0_f64.exp(), 1e-15, "1F1(a;a;z)");
        assert_rel_close(
            hyp1f1(1.0, 2.0, 2.5),
            2.5_f64.exp_m1() / 2.5,
            1e-14,
            "1F1(1;2;z)",
        );
        assert_rel_close(
            hyp1f1(1.0, 2.0, -2.5),
            (-2.5_f64).exp_m1() / -2.5,
            1e-14,
            "1F1(1;2;-z)",
        );
        assert_rel_close(
            hyp1f1(1.0, 2.0, -100.0),
            (-100.0_f64).exp_m1() / -100.0,
            1e-12,
            "1F1(1;2;-100)",
        );

        // 2F1 identities: 2F1(1, 1; 2; z) = -ln(1 - z) / z across (-inf, 1)
        for &z in &[-10.0_f64, -1.5, -0.75, -0.3, 0.3, 0.75, 0.99] {
            let exact = -(-z).ln_1p() / z;
            assert_rel_close(hyp2f1(1.0, 1.0, 2.0, z), exact, 1e-12, "2F1(1,1;2;z)");
        }
        // Gauss summation at z = 1: 2F1(0.5, 0.5; 2.0; 1.0) = 4 / pi
        assert_rel_close(hyp2f1(0.5, 0.5, 2.0, 1.0), 4.0 / PI, 1e-14, "2F1 Gauss z=1");
        // Pfaff terminating polynomial when c - b is a negative integer:
        // 2F1(1.5, 3; 2; -2) = 3^(-1.5) * (1 + (1.5)*(-1)/2 * (2/3)) = 3^(-1.5) * 0.5
        assert_rel_close(
            hyp2f1(1.5, 3.0, 2.0, -2.0),
            0.5 * 3.0_f64.powf(-1.5),
            1e-14,
            "2F1 Pfaff terminating",
        );
    }

    #[test]
    fn numerics_quadrature_and_fft() {
        // Neumaier catastrophic cancellation test: [1.0, 1e16, 1.0, -1e16] -> exact 2.0
        let s = NeumaierSum::from_slice(&[1.0, 1e16, 1.0, -1e16]).sum();
        assert_eq!(s, 2.0);

        // logsumexp / logaddexp / logsubexp / softplus / logit / expit
        assert_rel_close(
            logsumexp(&[1000.0, 1000.0]),
            1000.0 + LN_2,
            1e-15,
            "logsumexp",
        );
        assert_rel_close(logaddexp(-500.0, -500.0), -500.0 + LN_2, 1e-15, "logaddexp");
        assert_rel_close(
            logsubexp(0.0, -1e-12),
            (1e-12_f64).ln(),
            1e-11,
            "logsubexp cancellation-free",
        );
        assert_rel_close(softplus(100.0), 100.0, 1e-15, "softplus large");
        assert_rel_close(logit(expit(5.0)), 5.0, 1e-14, "logit(expit)");
        assert_rel_close(expit(logit(1e-12)), 1e-12, 1e-14, "expit(logit) tiny");

        // Gauss-Legendre exact up to degree 2n - 1
        let (gl_x, gl_w) = gauss_legendre_nodes_weights(12);
        assert_eq!(gl_x.len(), 12);
        let int_x10: f64 = gl_x
            .iter()
            .zip(gl_w.iter())
            .map(|(&x, &w)| w * x.powi(10))
            .sum();
        assert_rel_close(int_x10, 2.0 / 11.0, 1e-14, "GL12 x^10");

        // Gauss-Hermite exact moments int e^{-x^2} x^{2k} dx
        let (gh_x, gh_w) = gauss_hermite_nodes_weights(16);
        let m0: f64 = gh_w.iter().sum();
        let m4: f64 = gh_x
            .iter()
            .zip(gh_w.iter())
            .map(|(&x, &w)| w * x.powi(4))
            .sum();
        assert_rel_close(m0, PI.sqrt(), 1e-14, "GH16 m0");
        assert_rel_close(m4, 0.75 * PI.sqrt(), 1e-14, "GH16 m4");

        // Adaptive Gauss-Kronrod G7-K15 on finite, peaked, and infinite domains
        let (val_sin, err_sin) = quad_adaptive(f64::sin, 0.0, PI, 1e-14, 1e-14, 64);
        assert_rel_close(val_sin, 2.0, 1e-14, "quad sin");
        assert!(err_sin < 1e-13);

        let (val_gauss, _) = quad_adaptive(
            |x| (-x * x).exp(),
            f64::NEG_INFINITY,
            f64::INFINITY,
            1e-12,
            1e-12,
            128,
        );
        assert_rel_close(val_gauss, PI.sqrt(), 1e-12, "quad Gaussian (-inf, inf)");

        // FFT roundtrip & Parseval's theorem for power-of-2, composite, and prime lengths
        for &n in &[1usize, 8, 15, 17, 64, 97] {
            let sig: Vec<Complex64> = (0..n)
                .map(|k| {
                    let t = k as f64;
                    Complex64::new((0.7 * t).sin() + 0.3 * t, (0.4 * t).cos())
                })
                .collect();
            let spec = fft(&sig);
            let rec = ifft(&spec);
            assert_eq!(rec.len(), n);

            let energy_time: f64 = sig.iter().map(|z| z.norm_sqr()).sum();
            let energy_freq: f64 = spec.iter().map(|z| z.norm_sqr()).sum::<f64>() / (n as f64);
            assert_rel_close(energy_freq, energy_time, 1e-12, "Parseval");

            for (a, b) in sig.iter().zip(rec.iter()) {
                assert_abs_close(a.re, b.re, 1e-12, "ifft re roundtrip");
                assert_abs_close(a.im, b.im, 1e-12, "ifft im roundtrip");
            }
        }

        // rfft matches first n/2 + 1 bins of full fft for both even and odd lengths
        for &n in &[16usize, 17] {
            let real: Vec<f64> = (0..n).map(|k| ((k as f64) * 0.6).sin()).collect();
            let rspec = rfft(&real);
            let cspec = fft(&real
                .iter()
                .map(|&v| Complex64::from_real(v))
                .collect::<Vec<_>>());
            assert_eq!(rspec.len(), n / 2 + 1);
            for (r, c) in rspec.iter().zip(cspec.iter()) {
                assert_abs_close(r.re, c.re, 1e-12, "rfft re");
                assert_abs_close(r.im, c.im, 1e-12, "rfft im");
            }
        }

        // autocovariance_fft matches direct O(n^2) definition to machine precision
        let data = [1.5, -0.5, 2.2, 0.8, -1.1, 3.0, 0.4, -2.0, 1.1, 0.7, -0.3];
        let acov = autocovariance_fft(&data);
        let n = data.len();
        let mean: f64 = data.iter().sum::<f64>() / (n as f64);
        for (h, &got) in acov.iter().enumerate() {
            let exact: f64 = (0..(n - h))
                .map(|t| (data[t] - mean) * (data[t + h] - mean))
                .sum::<f64>()
                / (n as f64);
            assert_abs_close(got, exact, 1e-13, "autocovariance_fft vs O(n^2)");
        }
    }

    #[test]
    fn bessel_ive_half_zeta_overflow_and_hurwitz_negative_s_regressions() {
        // 1. bessel_ive(0.5, x) small-x cancellation regression
        for &x in &[1e-17_f64, 1e-12, 1e-10, 1e-8] {
            let expected = (2.0 * x / PI).sqrt() * (1.0 - x + (2.0 / 3.0) * x * x);
            assert_rel_close(
                bessel_ive(0.5, x),
                expected,
                1e-13,
                "bessel_ive(0.5, small x)",
            );
        }
        // 2. zeta(-260.00000000001) overflow avoidance
        assert_rel_close(
            zeta(-260.000_000_000_01),
            -5.696_630_784_440_268e297,
            5e-14,
            "zeta(-260.00000000001)",
        );
        // 3. hurwitz_zeta for negative s (certified mpmath values)
        assert_rel_close(
            hurwitz_zeta(-8.5, 0.7),
            -0.002_822_799_495_331_288,
            1e-13,
            "hurwitz_zeta(-8.5, 0.7)",
        );
        assert_rel_close(
            hurwitz_zeta(-12.5, 0.7),
            -0.026_043_586_687_027_341,
            1e-13,
            "hurwitz_zeta(-12.5, 0.7)",
        );
        assert_rel_close(
            hurwitz_zeta(-2.0, 0.7),
            0.014,
            1e-13,
            "hurwitz_zeta(-2, 0.7) = -B_3(0.7)/3",
        );
    }

    #[test]
    fn betainc_large_a_even_contracted_cf_and_nct_ncf_tail_regressions() {
        // Exact SciPy 1.17.0 reference values for central Student-t via betaincc(0.5, 0.5*df, u)
        // and nct_cdf(t, df, 0.0) across the |t| = sqrt(3) symmetry boundary and large df.
        let cases: &[(f64, f64, f64)] = &[
            (1e6, -1e-4, 4.999_601_057_819_999e-1),
            (1e8, -1e-4, 4.999_601_057_721_261e-1),
            (1e9, -1e-4, 4.999_601_057_720_363e-1),
            (1e8, 1.70, 9.554_345_356_865_907e-1),
            (1e8, 1.75, 9.599_408_416_027_384e-1),
            (1e9, -2.25, 1.222_447_276_328_188e-2),
        ];
        for &(df, t, expected) in cases {
            let u = (t * t) / (df + t * t);
            let via_cc = if t < 0.0 {
                0.5 * betaincc(0.5, 0.5 * df, u)
            } else {
                1.0 - 0.5 * betaincc(0.5, 0.5 * df, u)
            };
            assert_abs_close(via_cc, expected, 2e-15, "betaincc large-df t");
            assert_abs_close(nct_cdf(t, df, 0.0), expected, 2e-15, "nct_cdf(nc=0)");
        }

        // Extreme df up to 1e200 must converge smoothly to norm_cdf without NaN or odd-step cancellation.
        for &df in &[1e12_f64, 1e15, 1e18, 1e100, 1e200] {
            for &t in &[-10.0_f64, -2.25, -1.75, -1e-4, 0.0, 1.75, 2.25] {
                let got = nct_cdf(t, df, 0.0);
                assert!(got.is_finite(), "nct_cdf finite for df={df:e}, t={t}");
                let tol = if df >= 1e15 { 5e-15 } else { 1e-11 };
                assert_abs_close(got, norm_cdf(t), tol, "nct_cdf large-df normal limit");
            }
        }

        // Central F twin in ncf_cdf(nc = 0): exact closed form for df1 = 2 is 1 - (1 + 2x/df2)^(-df2/2)
        // and overflow safety when df1 * x overflows f64::MAX.
        let x_big = 1e12_f64;
        let df2 = 4.0_f64;
        let exact_f = 1.0 - (1.0 + 2.0 * x_big / df2).powf(-0.5 * df2);
        assert_abs_close(
            ncf_cdf(x_big, 2.0, df2, 0.0),
            exact_f,
            1e-15,
            "ncf_cdf(nc=0) tail",
        );
        let huge_f = ncf_cdf(1e305, 1000.0, 10.0, 0.0);
        assert!(huge_f.is_finite() && (huge_f - 1.0).abs() <= 1e-15);

        // Extreme both-large parameters (Temme uniform normal asymptotic regime & overflow safety):
        // symmetric symmetry I_{0.5}(a, a) == 0.5 up to f64::MAX without a + b overflow or CF stall.
        for &a in &[1e8_f64, 1e12, 1e100, 1e308] {
            assert_eq!(betainc(a, a, 0.5), 0.5, "betainc({a:e}, {a:e}, 0.5)");
            assert_eq!(betaincc(a, a, 0.5), 0.5, "betaincc({a:e}, {a:e}, 0.5)");
            assert_eq!(betaincinv(a, a, 0.5), 0.5, "betaincinv({a:e}, {a:e}, 0.5)");
            assert_eq!(
                betainccinv(a, a, 0.5),
                0.5,
                "betainccinv({a:e}, {a:e}, 0.5)"
            );
        }
        assert_eq!(ncf_cdf(1.0, 1e100, 1e100, 0.0), 0.5);

        // Asymmetric huge-parameter Temme evaluation:
        // (1) Exact binary64 inputs (1e12, 1e100, 1e-88) where exact_bx_minus_ay preserves the
        //     -5.020171424656545e-5 FMA product residual of fl(1e100)*fl(1e-88) - fl(1e12).
        assert_abs_close(
            betainc(1e12, 1e100, 1e-88),
            0.500_000_132_960_732_5,
            1e-14,
            "betainc(1e12, 1e100, 1e-88)",
        );
        // (2) Exact dyadic point (2^40, 2^300, 2^-260) where b*x == a exactly in binary64,
        //     matching the analytical Gamma/Normal median skew 1 / (3 * sqrt(2*pi*a)).
        let a_dyad = 2.0_f64.powi(40);
        let b_dyad = 2.0_f64.powi(300);
        let x_dyad = 2.0_f64.powi(-260);
        let exact_dyad = 0.5 + 1.0 / (3.0 * (2.0 * std::f64::consts::PI * a_dyad).sqrt());
        assert_abs_close(
            betainc(a_dyad, b_dyad, x_dyad),
            exact_dyad,
            1e-14,
            "betainc(2^40, 2^300, 2^-260)",
        );

        // Ultra-small parameters (a, b < eps): avoid 0/0 -> NaN at contracted CF step m = 1.
        let small_p = betainc(1e-17, 1e-17, 0.1);
        let small_q = betaincc(1e-17, 1e-17, 0.1);
        assert!(
            small_p.is_finite() && (small_p - 0.5).abs() < 1e-14,
            "betainc(1e-17, 1e-17, 0.1) = {small_p}"
        );
        assert!(
            small_q.is_finite() && (small_q - 0.5).abs() < 1e-14,
            "betaincc(1e-17, 1e-17, 0.1) = {small_q}"
        );

        // Near-boundary small b with a = 2: exact closed form I_x(2, b) = 1 - (1 - x)^b * (1 + b * x).
        let b_tiny = 1e-6_f64;
        let x_hi = 0.75_f64;
        let exact_2b = 1.0 - (1.0 - x_hi).powf(b_tiny) * (1.0 + b_tiny * x_hi);
        assert_abs_close(
            betainc(2.0, b_tiny, x_hi),
            exact_2b,
            1e-14,
            "betainc(2, 1e-6, 0.75)",
        );

        // Asymmetric ultra-small b (a >= 1, b = 1e-25) complement cancellation regression:
        // exact I_0.8(2, 1e-25) = 1 - 0.2^(1e-25) * (1 + 0.8e-25) = 8.094379124341005e-26.
        let exact_asym_small = 8.094_379_124_341_005e-26_f64;
        let got_asym_small = betainc(2.0, 1e-25, 0.8);
        assert!(
            ((got_asym_small - exact_asym_small) / exact_asym_small).abs() < 1e-14,
            "betainc(2, 1e-25, 0.8)={got_asym_small:.17e} vs {exact_asym_small:.17e}"
        );
        assert_eq!(betaincc(2.0, 1e-25, 0.8), 1.0);
        let got_asym_sym = betaincc(1e-25, 2.0, 0.2);
        assert!(
            ((got_asym_sym - exact_asym_small) / exact_asym_small).abs() < 1e-14,
            "betaincc(1e-25, 2, 0.2)={got_asym_sym:.17e} vs {exact_asym_small:.17e}"
        );
        let inv_asym_small = betaincinv(2.0, 1e-25, exact_asym_small);
        assert!(
            ((inv_asym_small - 0.8) / 0.8).abs() < 1e-14,
            "betaincinv(2, 1e-25, exact)={inv_asym_small:.17e} vs 0.8"
        );
    }

    #[test]
    fn norm_pdf_and_student_t_cdf_precision_and_boundaries() {
        // Exact 80-digit reference values across interior, far normal tail, and subnormal tail.
        let pdf_cases: &[(f64, f64)] = &[
            (0.0, 3.989_422_804_014_327e-1),
            (0.5, 3.520_653_267_642_994_7e-1),
            (1.0, 2.419_707_245_191_433_4e-1),
            (3.0, 4.431_848_411_938_007_5e-3),
            (10.0, 7.694_598_626_706_419e-23),
            (20.0, 5.520_948_362_159_763_5e-88),
            (30.0, 1.473_646_134_878_547_6e-196),
            (37.0, 2.120_006_551_524_605_6e-298),
            (37.123_456_789_012_344, 2.183_801_973_234_185_4e-300),
            (37.3, 3.062_846_290_695_667_3e-303),
            (38.0, 1.097_221_051_994_971_2e-314),
            (38.5, 5.434_722_104_253_712e-323),
            (38.55, 9.881_312_916_824_931e-324),
        ];
        for &(x, expected) in pdf_cases {
            let got = norm_pdf(x);
            let ulp = got.to_bits().abs_diff(expected.to_bits());
            assert!(
                ulp <= 2,
                "norm_pdf({x}) got={got:.17e}, expected={expected:.17e}, ulp={ulp} > 2"
            );
            // Exact bitwise even symmetry: phi(-x) == phi(x)
            assert_eq!(norm_pdf(-x).to_bits(), got.to_bits());
        }
        assert!(norm_pdf(f64::NAN).is_nan());
        assert_eq!(norm_pdf(f64::INFINITY), 0.0);
        assert_eq!(norm_pdf(f64::NEG_INFINITY), 0.0);
        assert_eq!(norm_pdf(38.6), 0.0);
        assert_eq!(norm_pdf(-38.6), 0.0);

        // student_t_cdf alias parity and df = +Inf normal limit (including noncentral nct_cdf)
        for &df in &[0.5_f64, 1.0, 2.0, 10.0, 100.0, 1e8] {
            for &t in &[-5.0_f64, -1.5, 0.0, 1.5, 5.0] {
                assert_eq!(
                    student_t_cdf(t, df).to_bits(),
                    nct_cdf(t, df, 0.0).to_bits()
                );
                assert_abs_close(
                    student_t_cdf(t, df) + student_t_cdf(-t, df),
                    1.0,
                    1e-14,
                    "student_t_cdf symmetry",
                );
            }
        }
        // Closed-form df = 1 (Cauchy): 0.5 + atan(t) / pi
        for &t in &[-3.0_f64, -1.0, 0.0, 1.0, 3.0] {
            assert_rel_close(
                student_t_cdf(t, 1.0),
                0.5 + t.atan() / PI,
                1e-14,
                "student_t_cdf Cauchy df=1",
            );
        }
        // df = +Inf must return norm_cdf(t - nc), never 0.5
        for &t in &[-5.0_f64, -1.96, -0.5, 0.0, 0.5, 1.96, 5.0] {
            assert_eq!(
                student_t_cdf(t, f64::INFINITY).to_bits(),
                norm_cdf(t).to_bits()
            );
            assert_eq!(
                nct_cdf(t, f64::INFINITY, 0.0).to_bits(),
                norm_cdf(t).to_bits()
            );
            assert_eq!(
                nct_cdf(t, f64::INFINITY, 1.25).to_bits(),
                norm_cdf(t - 1.25).to_bits()
            );
        }
        assert_eq!(student_t_cdf(f64::INFINITY, 5.0), 1.0);
        assert_eq!(student_t_cdf(f64::NEG_INFINITY, 5.0), 0.0);
        assert_eq!(student_t_cdf(f64::INFINITY, f64::INFINITY), 1.0);
        assert_eq!(student_t_cdf(f64::NEG_INFINITY, f64::INFINITY), 0.0);
        assert!(student_t_cdf(f64::NAN, 5.0).is_nan());
        assert!(student_t_cdf(f64::NAN, f64::INFINITY).is_nan());
        assert!(student_t_cdf(1.0, 0.0).is_nan());
        assert!(student_t_cdf(1.0, -2.0).is_nan());
        assert!(student_t_cdf(1.0, f64::NAN).is_nan());
        assert!(nct_cdf(1.0, f64::INFINITY, f64::INFINITY).is_nan());
    }
}
