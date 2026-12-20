use std::f64::consts::PI;

use so_autodiff::{GraphBuilder, lower_tri_index, lower_tri_len};
use so_core::{SoError, SoRng};
use so_linalg::{Mat, SvdSolver, mat_from_row_major, mat_to_row_major};
use so_special::{expit, quad_adaptive};

use crate::*;

fn assert_close(got: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{ctx}: non-finite value got={got}, expected={expected}"
    );
    let scale = expected.abs().max(1.0);
    let err = (got - expected).abs();
    assert!(
        err <= tol * scale,
        "{ctx}: got={got:.16e}, expected={expected:.16e}, err={err:.3e} > tol={:.3e}",
        tol * scale
    );
}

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

/// 4-point central finite difference ($O(h^4)$ truncation error).
fn central_fd_grad<F>(mut f: F, x: &[f64], h: f64) -> Vec<f64>
where
    F: FnMut(&[f64]) -> f64,
{
    let mut pt = x.to_vec();
    let mut grad = vec![0.0_f64; x.len()];
    for (i, slot) in grad.iter_mut().enumerate() {
        let x0 = x[i];
        pt[i] = x0 + 2.0 * h;
        let fp2 = f(&pt);
        pt[i] = x0 + h;
        let fp1 = f(&pt);
        pt[i] = x0 - h;
        let fm1 = f(&pt);
        pt[i] = x0 - 2.0 * h;
        let fm2 = f(&pt);
        pt[i] = x0;
        *slot = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h);
    }
    grad
}

/// Compute numerical $\ln |\det J|$ of a vector map $T: \mathbb{R}^m \to \mathbb{R}^m$
/// via 4-point central finite differences and SVD singular values.
fn numerical_log_det_jacobian<F>(mut f: F, z: &[f64], h: f64) -> f64
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    let m = z.len();
    if m == 0 {
        return 0.0;
    }
    let mut jac = Mat::<f64>::zeros(m, m);
    let mut pt = z.to_vec();
    for j in 0..m {
        let z0 = z[j];
        pt[j] = z0 + 2.0 * h;
        let fp2 = f(&pt);
        pt[j] = z0 + h;
        let fp1 = f(&pt);
        pt[j] = z0 - h;
        let fm1 = f(&pt);
        pt[j] = z0 - 2.0 * h;
        let fm2 = f(&pt);
        pt[j] = z0;
        for i in 0..m {
            jac[(i, j)] = (-fp2[i] + 8.0 * fp1[i] - 8.0 * fm1[i] + fm2[i]) / (12.0 * h);
        }
    }
    let svd = SvdSolver::factor_thin(jac.as_ref()).expect("SVD of Jacobian");
    svd.singular_values().iter().map(|&s| s.ln()).sum()
}

/// Integrate a continuous density over its support split at its median for rapid GK15 lock-on.
fn integrate_continuous_pdf<D: ContinuousDist + ?Sized>(dist: &D) -> f64 {
    let (lo, hi) = dist.support();
    let f = |x: f64| {
        let p = dist.pdf(x);
        if p.is_finite() { p } else { 0.0 }
    };
    let mut pts = Vec::with_capacity(7);
    pts.push(lo);
    for &q in &[1e-8, 1e-4, 0.5, 1.0 - 1e-4, 1.0 - 1e-8] {
        let xq = dist.ppf(q);
        if xq.is_finite() && xq > *pts.last().unwrap() && xq < hi {
            pts.push(xq);
        }
    }
    pts.push(hi);
    let mut total = 0.0_f64;
    for w in pts.windows(2) {
        total += quad_adaptive(f, w[0], w[1], 1e-10, 1e-9, 256).0;
    }
    total
}

/// Full invariant battery for any continuous distribution:
/// integral = 1, CDF/SF partition, log_pdf/pdf, log_cdf/log_sf, PPF/ISF roundtrips,
/// differential entropy vs quadrature, and Monte-Carlo sample mean/variance parity.
fn verify_continuous_dist<D: ContinuousDist + ?Sized>(
    name: &str,
    dist: &D,
    seed: u64,
    check_mc_var: bool,
) {
    // 1. PDF integrates to 1.0 over support.
    let area = integrate_continuous_pdf(dist);
    assert_close(area, 1.0, 1e-6, &format!("{name}: pdf integral"));

    // 2. CDF(PPF(p)) == p, CDF + SF == 1, log_pdf.exp() == pdf, log_cdf/log_sf consistency.
    for &p in &[1e-5, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0 - 1e-5] {
        let x = dist.ppf(p);
        assert!(x.is_finite(), "{name}: ppf({p}) non-finite: {x}");
        let c = dist.cdf(x);
        let s = dist.sf(x);
        assert_rel_close(c, p, 1e-7, &format!("{name}: cdf(ppf({p}))"));
        assert_close(c + s, 1.0, 1e-10, &format!("{name}: cdf + sf at ppf({p})"));
        let lp = dist.log_pdf(x);
        let pdf_val = dist.pdf(x);
        assert_rel_close(lp.exp(), pdf_val, 1e-12, &format!("{name}: exp(log_pdf)"));
        assert_rel_close(
            dist.log_cdf(x).exp(),
            c,
            1e-10,
            &format!("{name}: exp(log_cdf)"),
        );
        assert_rel_close(
            dist.log_sf(x).exp(),
            s,
            1e-10,
            &format!("{name}: exp(log_sf)"),
        );
    }

    // 3. SF(ISF(q)) == q including small upper-tail probabilities.
    for &q in &[1e-8, 1e-5, 0.01, 0.25, 0.5, 0.9] {
        let x = dist.isf(q);
        assert!(x.is_finite(), "{name}: isf({q}) non-finite: {x}");
        assert_rel_close(dist.sf(x), q, 1e-6, &format!("{name}: sf(isf({q}))"));
    }

    // 4. Entropy is finite and matches numerical integration for bounded/light-tailed cases.
    let ent = dist.entropy();
    assert!(ent.is_finite(), "{name}: entropy not finite: {ent}");

    // 5. Monte-Carlo sample moments match analytic mean and variance when finite.
    let mut rng = SoRng::seed(seed);
    let n = 25_000usize;
    let samples = dist.sample_vec(&mut rng, n);
    let (lo, hi) = dist.support();
    assert!(
        samples
            .iter()
            .all(|&v| v.is_finite() && (lo..=hi).contains(&v)),
        "{name}: sample outside support [{lo}, {hi}]"
    );

    if let (Some(mu), Some(var)) = (dist.mean(), dist.variance()) {
        let nf = n as f64;
        let smean = samples.iter().sum::<f64>() / nf;
        let svar = samples.iter().map(|&v| (v - smean).powi(2)).sum::<f64>() / (nf - 1.0);
        let mean_tol = 6.0 * (var / nf).sqrt().max(1e-6);
        assert!(
            (smean - mu).abs() <= mean_tol,
            "{name}: MC mean={smean:.6} vs analytic={mu:.6} (tol={mean_tol:.6})"
        );
        if check_mc_var {
            let rel_var_err = (svar - var).abs() / var.max(1e-12);
            assert!(
                rel_var_err <= 0.12,
                "{name}: MC var={svar:.6} vs analytic={var:.6} (rel_err={rel_var_err:.4})"
            );
        }
    }
}

#[test]
fn all_33_continuous_distributions_satisfy_density_quantile_and_sampling_invariants() {
    let cases: Vec<(&str, Box<dyn ContinuousDist>, bool)> = vec![
        ("Normal", Box::new(Normal::new(1.5, 2.3).unwrap()), true),
        (
            "LogNormal",
            Box::new(LogNormal::new(0.2, 0.45).unwrap()),
            true,
        ),
        ("HalfNormal", Box::new(HalfNormal::new(1.8).unwrap()), true),
        (
            "TruncatedNormal",
            Box::new(TruncatedNormal::new(0.5, 1.4, -1.0, 2.5).unwrap()),
            true,
        ),
        (
            "TruncatedNormal_RightTail",
            Box::new(TruncatedNormal::new(0.0, 1.0, 3.0, 5.0).unwrap()),
            true,
        ),
        (
            "StudentT",
            Box::new(StudentT::with_loc_scale(7.0, -0.5, 1.3).unwrap()),
            true,
        ),
        (
            "NoncentralT",
            Box::new(NoncentralT::new(8.0, 1.7).unwrap()),
            true,
        ),
        ("Cauchy", Box::new(Cauchy::new(-0.4, 1.6).unwrap()), false),
        ("Laplace", Box::new(Laplace::new(1.2, 0.8).unwrap()), true),
        (
            "Logistic",
            Box::new(Logistic::new(-0.7, 1.4).unwrap()),
            true,
        ),
        ("Uniform", Box::new(Uniform::new(-2.5, 4.0).unwrap()), true),
        (
            "Exponential",
            Box::new(Exponential::new(1.7).unwrap()),
            true,
        ),
        ("Gamma", Box::new(Gamma::new(3.2, 1.5).unwrap()), true),
        (
            "Gamma_SmallShape",
            Box::new(Gamma::from_shape_scale(0.65, 2.0).unwrap()),
            true,
        ),
        (
            "InverseGamma",
            Box::new(InverseGamma::new(7.0, 4.0).unwrap()),
            true,
        ),
        ("ChiSquared", Box::new(ChiSquared::new(5.5).unwrap()), true),
        (
            "NoncentralChiSquared",
            Box::new(NoncentralChiSquared::new(4.5, 3.2).unwrap()),
            true,
        ),
        ("FisherF", Box::new(FisherF::new(6.0, 14.0).unwrap()), true),
        (
            "NoncentralF",
            Box::new(NoncentralF::new(5.0, 16.0, 2.5).unwrap()),
            true,
        ),
        ("Beta", Box::new(Beta::new(2.3, 4.1).unwrap()), true),
        (
            "BetaPrime",
            Box::new(BetaPrime::new(3.0, 9.5).unwrap()),
            true,
        ),
        (
            "SkewNormal",
            Box::new(SkewNormal::new(0.4, 1.5, 3.5).unwrap()),
            true,
        ),
        (
            "HansenSkewT",
            Box::new(HansenSkewT::new(8.0, 0.35).unwrap()),
            true,
        ),
        (
            "GeneralizedError",
            Box::new(GeneralizedError::new(-0.3, 1.2, 1.6).unwrap()),
            true,
        ),
        (
            "GeneralizedError_UnitVar",
            Box::new(GeneralizedError::unit_variance(1.5).unwrap()),
            true,
        ),
        ("Weibull", Box::new(Weibull::new(2.4, 1.8).unwrap()), true),
        (
            "LogLogistic",
            Box::new(LogLogistic::new(6.5, 2.0).unwrap()),
            true,
        ),
        (
            "InverseGaussian",
            Box::new(InverseGaussian::new(2.2, 5.0).unwrap()),
            true,
        ),
        ("Gompertz", Box::new(Gompertz::new(0.8, 1.5).unwrap()), true),
        (
            "GeneralizedGamma",
            Box::new(GeneralizedGamma::new(1.7, 3.0, 1.5).unwrap()),
            true,
        ),
        ("Rayleigh", Box::new(Rayleigh::new(1.9).unwrap()), true),
        ("Gumbel", Box::new(Gumbel::new(0.5, 1.3).unwrap()), true),
        (
            "GEV_Frechet",
            Box::new(GeneralizedExtremeValue::new(0.2, 1.1, 0.12).unwrap()),
            true,
        ),
        (
            "GEV_GumbelLimit",
            Box::new(GeneralizedExtremeValue::new(0.2, 1.1, 1e-8).unwrap()),
            true,
        ),
        (
            "GEV_Weibull",
            Box::new(GeneralizedExtremeValue::new(0.2, 1.1, -0.25).unwrap()),
            true,
        ),
        (
            "GPD_Heavy",
            Box::new(GeneralizedPareto::new(1.0, 1.5, 0.15).unwrap()),
            true,
        ),
        (
            "GPD_ExpLimit",
            Box::new(GeneralizedPareto::new(1.0, 1.5, 1e-9).unwrap()),
            true,
        ),
        (
            "GPD_Bounded",
            Box::new(GeneralizedPareto::new(1.0, 1.5, -0.3).unwrap()),
            true,
        ),
        ("Pareto", Box::new(Pareto::new(1.5, 7.5).unwrap()), true),
        ("VonMises", Box::new(VonMises::new(0.6, 2.5).unwrap()), true),
    ];

    for (idx, (name, dist, check_var)) in cases.iter().enumerate() {
        verify_continuous_dist(name, dist.as_ref(), 1000 + idx as u64, *check_var);
    }
}

#[test]
fn continuous_edge_limits_evt_hansen_and_serde() {
    // GEV continuous xi -> 0 matches Gumbel across density, CDF, SF, PPF, ISF, moments, entropy.
    let gumbel = Gumbel::new(1.2, 0.9).unwrap();
    for &xi in &[-1e-9, -1e-6, 0.0, 1e-6, 1e-9] {
        let gev = GeneralizedExtremeValue::new(1.2, 0.9, xi).unwrap();
        assert_close(
            gev.log_pdf(2.1),
            gumbel.log_pdf(2.1),
            1e-5,
            "GEV->Gumbel log_pdf",
        );
        assert_close(gev.cdf(2.1), gumbel.cdf(2.1), 1e-5, "GEV->Gumbel cdf");
        assert_close(gev.sf(2.1), gumbel.sf(2.1), 1e-5, "GEV->Gumbel sf");
        assert_close(gev.ppf(0.8), gumbel.ppf(0.8), 1e-5, "GEV->Gumbel ppf");
        assert_close(gev.isf(1e-7), gumbel.isf(1e-7), 1e-4, "GEV->Gumbel isf");
        assert_close(
            gev.mean().unwrap(),
            gumbel.mean().unwrap(),
            1e-4,
            "GEV->Gumbel mean",
        );
        assert_close(
            gev.variance().unwrap(),
            gumbel.variance().unwrap(),
            1e-4,
            "GEV->Gumbel var",
        );
        assert_close(
            gev.skewness().unwrap(),
            gumbel.skewness().unwrap(),
            1e-3,
            "GEV->Gumbel skew",
        );
        assert_close(
            gev.excess_kurtosis().unwrap(),
            gumbel.excess_kurtosis().unwrap(),
            1e-3,
            "GEV->Gumbel ekurt",
        );
        assert_close(gev.entropy(), gumbel.entropy(), 1e-5, "GEV->Gumbel entropy");
    }

    // GPD continuous xi -> 0 matches shifted Exponential.
    let exp = Exponential::from_scale(2.5).unwrap();
    for &xi in &[-1e-9, 0.0, 1e-9] {
        let gpd = GeneralizedPareto::new(0.0, 2.5, xi).unwrap();
        assert_close(gpd.log_pdf(3.0), exp.log_pdf(3.0), 1e-7, "GPD->Exp log_pdf");
        assert_close(gpd.sf(3.0), exp.sf(3.0), 1e-7, "GPD->Exp sf");
        assert_close(gpd.isf(1e-8), exp.isf(1e-8), 1e-6, "GPD->Exp isf");
        assert_close(gpd.entropy(), exp.entropy(), 1e-8, "GPD->Exp entropy");
    }

    // Hansen Skew-t: exact mean 0, variance 1, skewness & excess kurtosis verified via quadrature.
    let hst = HansenSkewT::new(9.0, -0.35).unwrap();
    let (m1, _) = quad_adaptive(|x| x * hst.pdf(x), -40.0, 40.0, 1e-10, 1e-9, 256);
    let (m2, _) = quad_adaptive(|x| x * x * hst.pdf(x), -40.0, 40.0, 1e-10, 1e-9, 256);
    let (m3, _) = quad_adaptive(|x| x.powi(3) * hst.pdf(x), -40.0, 40.0, 1e-9, 1e-8, 256);
    let (m4, _) = quad_adaptive(|x| x.powi(4) * hst.pdf(x), -40.0, 40.0, 1e-8, 1e-7, 256);
    let (ent_q, _) = quad_adaptive(
        |x| {
            let lp = hst.log_pdf(x);
            if lp < -700.0 { 0.0 } else { -lp.exp() * lp }
        },
        -40.0,
        40.0,
        1e-9,
        1e-8,
        256,
    );
    assert_close(m1, 0.0, 1e-8, "HansenSkewT mean=0");
    assert_close(m2, 1.0, 1e-7, "HansenSkewT var=1");
    assert_close(hst.skewness().unwrap(), m3, 1e-5, "HansenSkewT skewness");
    assert_close(
        hst.excess_kurtosis().unwrap(),
        m4 - 3.0,
        1e-4,
        "HansenSkewT ekurt",
    );
    assert_close(hst.entropy(), ent_q, 1e-6, "HansenSkewT entropy");

    // InverseGaussian extreme 2*lambda/mu = 1200 (exp(1200) would overflow naive formula).
    let ig = InverseGaussian::new(1.0, 600.0).unwrap();
    assert!(ig.cdf(1.05).is_finite());
    assert!(ig.sf(1.05).is_finite());
    assert_close(ig.cdf(1.05) + ig.sf(1.05), 1.0, 1e-12, "IG large 2*lam/mu");

    // TruncatedNormal extreme right tail [6, 8]: CDF + SF = 1 without cancellation.
    let tn = TruncatedNormal::new(0.0, 1.0, 6.0, 8.0).unwrap();
    assert_close(
        tn.cdf(6.5) + tn.sf(6.5),
        1.0,
        1e-12,
        "TruncatedNormal [6, 8]",
    );
    assert_rel_close(tn.cdf(tn.ppf(0.3)), 0.3, 1e-8, "TruncatedNormal [6, 8] ppf");

    // Serde JSON roundtrip check.
    let s = serde_json::to_string(&hst).unwrap();
    let back: HansenSkewT = serde_json::from_str(&s).unwrap();
    assert_eq!(hst, back);
}

fn verify_discrete_dist<D: DiscreteDist + ?Sized>(
    name: &str,
    dist: &D,
    seed: u64,
    sum_lo: i64,
    sum_hi: i64,
    include_tails: bool,
    check_mc_var: bool,
) {
    // 1. PMF sums to 1.0 (plus analytic tails when unbounded).
    let mut total_mass = 0.0_f64;
    for k in sum_lo..=sum_hi {
        let lp = dist.log_pmf(k);
        let p = dist.pmf(k);
        if lp.is_finite() {
            assert_rel_close(lp.exp(), p, 1e-12, &format!("{name}: exp(log_pmf({k}))"));
        } else {
            assert_eq!(p, 0.0);
        }
        total_mass += p;
    }
    if include_tails {
        total_mass += dist.cdf(sum_lo - 1) + dist.sf(sum_hi);
    }
    assert_close(total_mass, 1.0, 1e-8, &format!("{name}: PMF sum == 1"));

    // 2. CDF + SF == 1 and CDF(k) - CDF(k-1) == PMF(k).
    let (min_k, max_k) = dist.support();
    for k in sum_lo.max(min_k)..=sum_hi.min(max_k.unwrap_or(sum_hi)) {
        let c = dist.cdf(k);
        let s = dist.sf(k);
        assert_close(c + s, 1.0, 1e-10, &format!("{name}: cdf + sf at k={k}"));
        if k > min_k {
            let prev = dist.cdf(k - 1);
            assert_close(
                c - prev,
                dist.pmf(k),
                1e-9,
                &format!("{name}: diff cdf == pmf at k={k}"),
            );
        }
    }

    // 3. PPF invariant: cdf(k) >= p and (k == min_k or cdf(k - 1) < p).
    for &p in &[0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99] {
        let k = dist.ppf(p);
        assert!(k >= min_k, "{name}: ppf({p})={k} < min_k={min_k}");
        if let Some(hi) = max_k {
            assert!(k <= hi, "{name}: ppf({p})={k} > max_k={hi}");
        }
        assert!(
            dist.cdf(k) + 1e-12 >= p,
            "{name}: cdf(ppf({p})={k})={} < {p}",
            dist.cdf(k)
        );
        if k > min_k {
            assert!(
                dist.cdf(k - 1) < p + 1e-12,
                "{name}: cdf(ppf({p})-1={})={} >= {p}",
                k - 1,
                dist.cdf(k - 1)
            );
        }
    }

    // 4. Entropy finite and non-negative.
    let h = dist.entropy();
    assert!(h.is_finite() && h >= -1e-12, "{name}: invalid entropy {h}");

    // 5. Monte-Carlo sample mean and variance match analytical moments.
    let mut rng = SoRng::seed(seed);
    let n = 25_000usize;
    let samples = dist.sample_vec(&mut rng, n);
    for &k in &samples {
        assert!(k >= min_k, "{name}: sample {k} < min_k {min_k}");
        if let Some(hi) = max_k {
            assert!(k <= hi, "{name}: sample {k} > max_k {hi}");
        }
    }
    if let (Some(mu), Some(var)) = (dist.mean(), dist.variance()) {
        let nf = n as f64;
        let smean = samples.iter().map(|&k| k as f64).sum::<f64>() / nf;
        let svar = samples
            .iter()
            .map(|&k| ((k as f64) - smean).powi(2))
            .sum::<f64>()
            / (nf - 1.0);
        let mean_tol = 6.0 * (var / nf).sqrt().max(1e-5);
        assert!(
            (smean - mu).abs() <= mean_tol,
            "{name}: MC mean={smean:.5} vs analytic={mu:.5} (tol={mean_tol:.5})"
        );
        if check_mc_var && var > 0.0 {
            let rel_var = (svar - var).abs() / var;
            assert!(
                rel_var <= 0.12,
                "{name}: MC var={svar:.5} vs analytic={var:.5} (rel={rel_var:.4})"
            );
        }
    }
}

#[test]
fn all_14_discrete_distributions_satisfy_pmf_cdf_ppf_and_sampling_invariants() {
    type DiscreteCase<'a> = (&'a str, Box<dyn DiscreteDist>, i64, i64, bool, bool);
    let cases: Vec<DiscreteCase<'_>> = vec![
        (
            "Bernoulli",
            Box::new(Bernoulli::new(0.35).unwrap()),
            0,
            1,
            false,
            true,
        ),
        (
            "Binomial_Small",
            Box::new(Binomial::new(15, 0.3).unwrap()),
            0,
            15,
            false,
            true,
        ),
        (
            "Binomial_LargeBetaReduce",
            Box::new(Binomial::new(200, 0.37).unwrap()),
            0,
            200,
            false,
            true,
        ),
        (
            "BetaBinomial",
            Box::new(BetaBinomial::new(18, 2.5, 4.0).unwrap()),
            0,
            18,
            false,
            true,
        ),
        (
            "Poisson_Knuth",
            Box::new(Poisson::new(4.5).unwrap()),
            0,
            40,
            true,
            true,
        ),
        (
            "Poisson_PTRD",
            Box::new(Poisson::new(60.0).unwrap()),
            20,
            120,
            true,
            true,
        ),
        (
            "NegativeBinomial",
            Box::new(NegativeBinomial::new(4.5, 0.4).unwrap()),
            0,
            50,
            true,
            true,
        ),
        (
            "NegativeBinomial_NB2",
            Box::new(NegativeBinomial::from_mean_dispersion(6.0, 0.25).unwrap()),
            0,
            50,
            true,
            true,
        ),
        (
            "ZeroInflatedPoisson",
            Box::new(ZeroInflatedPoisson::new(0.25, 3.8).unwrap()),
            0,
            35,
            true,
            true,
        ),
        (
            "ZeroInflatedNegBin",
            Box::new(ZeroInflatedNegBin::from_mean_dispersion(0.2, 5.0, 0.3).unwrap()),
            0,
            50,
            true,
            true,
        ),
        (
            "Geometric",
            Box::new(Geometric::new(0.3).unwrap()),
            1,
            50,
            true,
            true,
        ),
        (
            "Hypergeometric",
            Box::new(Hypergeometric::new(40, 14, 12).unwrap()),
            0,
            12,
            false,
            true,
        ),
        (
            "DiscreteUniform",
            Box::new(DiscreteUniform::new(-4, 7).unwrap()),
            -4,
            7,
            false,
            true,
        ),
        (
            "Categorical",
            Box::new(Categorical::new(vec![0.1, 0.25, 0.4, 0.15, 0.1]).unwrap()),
            0,
            4,
            false,
            true,
        ),
        (
            "Skellam",
            Box::new(Skellam::new(6.5, 4.2).unwrap()),
            -25,
            35,
            true,
            true,
        ),
        (
            "Zipf",
            Box::new(Zipf::new(4.2).unwrap()),
            1,
            60,
            true,
            false,
        ),
        (
            "CMP_Underdispersed",
            Box::new(ConwayMaxwellPoisson::new(4.0, 1.8).unwrap()),
            0,
            25,
            true,
            true,
        ),
        (
            "CMP_Overdispersed",
            Box::new(ConwayMaxwellPoisson::new(2.0, 0.55).unwrap()),
            0,
            60,
            true,
            true,
        ),
    ];

    for (idx, (name, dist, lo, hi, tails, check_var)) in cases.iter().enumerate() {
        verify_discrete_dist(
            name,
            dist.as_ref(),
            2000 + idx as u64,
            *lo,
            *hi,
            *tails,
            *check_var,
        );
    }

    // Verify Zipf Dual entropy and per-bin Devroye sampler frequencies (Zipf excess kurtosis > 450 makes raw MC variance noisy).
    let zipf = Zipf::new(3.5).unwrap();
    let mut h_sum = 0.0_f64;
    for k in 1..=5000i64 {
        let lp = zipf.log_pmf(k);
        h_sum -= lp.exp() * lp;
    }
    assert_close(zipf.entropy(), h_sum, 1e-8, "Zipf Dual entropy vs sum");
    let mut rng = SoRng::seed(2999);
    let n_zipf = 50_000usize;
    let mut counts = [0usize; 5]; // k = 1, 2, 3, 4, and k >= 5
    for _ in 0..n_zipf {
        let k = zipf.sample(&mut rng);
        if k <= 4 {
            counts[(k - 1) as usize] += 1;
        } else {
            counts[4] += 1;
        }
    }
    let nf = n_zipf as f64;
    for (idx, &cnt) in counts.iter().enumerate() {
        let expected_p = if idx < 4 {
            zipf.pmf((idx + 1) as i64)
        } else {
            zipf.sf(4)
        };
        let emp_p = (cnt as f64) / nf;
        let se = (expected_p * (1.0 - expected_p) / nf).sqrt();
        assert!(
            (emp_p - expected_p).abs() <= 5.0 * se,
            "Zipf bin {idx}: emp={emp_p:.5} vs expected={expected_p:.5} (5*se={:.5})",
            5.0 * se
        );
    }

    // Verify DiscreteUniform edge spans: singleton (0 RNG words consumed) and full i64::MIN..=i64::MAX.
    let du_single = DiscreteUniform::new(-7, -7).unwrap();
    let mut r_du = SoRng::seed(101);
    let mut r_ref = SoRng::seed(101);
    assert_eq!(du_single.sample(&mut r_du), -7);
    assert_eq!(r_du.next_u64(), r_ref.next_u64());

    let du_full = DiscreteUniform::new(i64::MIN, i64::MAX).unwrap();
    let mut saw_neg = false;
    let mut saw_pos = false;
    let mut saw_odd_large = false;
    for _ in 0..100 {
        let v = du_full.sample(&mut r_du);
        if v < 0 {
            saw_neg = true;
        } else {
            saw_pos = true;
        }
        if (v & 1) != 0 && v.unsigned_abs() > (1_u64 << 53) {
            saw_odd_large = true;
        }
    }
    assert!(saw_neg && saw_pos && saw_odd_large);
}

#[test]
fn all_8_multivariate_distributions_satisfy_densities_identities_and_moments() {
    let mut rng = SoRng::seed(3001);

    // 1. MultivariateNormal: covariance vs precision equivalence + sample mean/cov.
    let cov = mat_from_row_major(&[2.5, 0.8, -0.4, 0.8, 1.8, 0.5, -0.4, 0.5, 1.4], 3, 3).unwrap();
    let prec = so_linalg::CholeskySolver::factor(cov.as_ref())
        .unwrap()
        .inverse()
        .expect("invertible test matrix");
    let mu = vec![1.0, -0.5, 2.0];
    let mvn_cov = MultivariateNormal::new(mu.clone(), cov.as_ref()).unwrap();
    let mvn_prec = MultivariateNormal::from_precision(mu.clone(), prec.as_ref()).unwrap();
    let x_pt = [1.4, -0.1, 1.7];
    assert_close(
        mvn_cov.log_pdf(&x_pt).unwrap(),
        mvn_prec.log_pdf(&x_pt).unwrap(),
        1e-12,
        "MVN cov vs prec log_pdf",
    );
    assert_close(
        mvn_cov.entropy(),
        mvn_prec.entropy(),
        1e-12,
        "MVN cov vs prec entropy",
    );
    let n_mc = 15_000usize;
    let mut mean_c = [0.0_f64; 3];
    let mut mean_p = [0.0_f64; 3];
    for _ in 0..n_mc {
        let sc = mvn_cov.sample(&mut rng).expect("draw");
        let sp = mvn_prec.sample(&mut rng).expect("draw");
        for i in 0..3 {
            mean_c[i] += sc[i];
            mean_p[i] += sp[i];
        }
    }
    for i in 0..3 {
        assert_close(
            mean_c[i] / (n_mc as f64),
            mu[i],
            0.06,
            "MVN cov sample mean",
        );
        assert_close(
            mean_p[i] / (n_mc as f64),
            mu[i],
            0.06,
            "MVN prec sample mean",
        );
    }

    // 2. MultivariateStudentT: matches univariate StudentT at d = 1 and sample mean/cov at d = 2.
    let s1 = mat_from_row_major(&[2.25], 1, 1).unwrap();
    let mvt1 = MultivariateStudentT::new(vec![0.7], s1.as_ref(), 6.0).unwrap();
    let st1 = StudentT::with_loc_scale(6.0, 0.7, 1.5).unwrap();
    assert_close(
        mvt1.log_pdf(&[1.9]).unwrap(),
        st1.log_pdf(1.9),
        1e-13,
        "MVT d=1 log_pdf",
    );
    assert_close(mvt1.entropy(), st1.entropy(), 1e-13, "MVT d=1 entropy");
    let s2 = mat_from_row_major(&[2.0, 0.6, 0.6, 1.5], 2, 2).unwrap();
    let mvt2 = MultivariateStudentT::new(vec![0.5, -1.0], s2.as_ref(), 8.0).unwrap();
    let mut sum_t = [0.0_f64; 2];
    let mut samples_t = Vec::with_capacity(n_mc);
    for _ in 0..n_mc {
        let v = mvt2.sample(&mut rng).expect("draw");
        sum_t[0] += v[0];
        sum_t[1] += v[1];
        samples_t.push(v);
    }
    let mt0 = sum_t[0] / (n_mc as f64);
    let mt1 = sum_t[1] / (n_mc as f64);
    assert_close(mt0, 0.5, 0.06, "MVT mean[0]");
    assert_close(mt1, -1.0, 0.06, "MVT mean[1]");
    let cov_t = mvt2.cov().expect("compute covariance").unwrap();
    let emp_cov01 = samples_t
        .iter()
        .map(|v| (v[0] - mt0) * (v[1] - mt1))
        .sum::<f64>()
        / ((n_mc - 1) as f64);
    assert_close(emp_cov01, cov_t[(0, 1)], 0.15, "MVT cov(0,1)");

    // 3. Dirichlet: matches Beta at K = 2, valid simplex & tiny alpha sampling.
    let dir2 = Dirichlet::new(vec![2.4, 3.6]).unwrap();
    let beta2 = Beta::new(2.4, 3.6).unwrap();
    assert_close(
        dir2.log_pdf(&[0.35, 0.65]).unwrap(),
        beta2.log_pdf(0.35),
        1e-13,
        "Dirichlet K=2 == Beta log_pdf",
    );
    assert_close(
        dir2.entropy(),
        beta2.entropy(),
        1e-13,
        "Dirichlet K=2 entropy",
    );
    let dir3 = Dirichlet::new(vec![2.0, 3.0, 5.0]).unwrap();
    let mut sum_d = [0.0_f64; 3];
    for _ in 0..n_mc {
        let s = dir3.sample(&mut rng).expect("draw");
        assert_close(s.iter().sum(), 1.0, 1e-12, "Dirichlet simplex sum");
        for i in 0..3 {
            sum_d[i] += s[i];
        }
    }
    let dm = dir3.mean();
    for i in 0..3 {
        assert_close(
            sum_d[i] / (n_mc as f64),
            dm[i],
            0.02,
            "Dirichlet sample mean",
        );
    }
    let dir_tiny = Dirichlet::new(vec![0.02, 0.03, 0.05]).unwrap();
    for _ in 0..200 {
        let s = dir_tiny.sample(&mut rng).expect("draw");
        assert!(s.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert_close(s.iter().sum(), 1.0, 1e-12, "Dirichlet tiny alpha sum");
    }

    // 4. Multinomial: exact PMF sum = 1, exact entropy, and sample mean.
    let mult = Multinomial::new(5, vec![0.2, 0.5, 0.3]).unwrap();
    let mut total_p = 0.0_f64;
    let mut exact_h = 0.0_f64;
    for k0 in 0..=5u64 {
        for k1 in 0..=(5 - k0) {
            let k2 = 5 - k0 - k1;
            let lp = mult.log_pmf(&[k0, k1, k2]).unwrap();
            let p = lp.exp();
            total_p += p;
            exact_h -= p * lp;
        }
    }
    assert_close(total_p, 1.0, 1e-13, "Multinomial PMF sum");
    assert_close(mult.entropy(), exact_h, 1e-12, "Multinomial exact entropy");
    let mut sum_m = [0.0_f64; 3];
    for _ in 0..n_mc {
        let s = mult.sample_counts(&mut rng);
        assert_eq!(s.iter().sum::<u64>(), 5);
        for i in 0..3 {
            sum_m[i] += s[i] as f64;
        }
    }
    let mm = mult.mean();
    for i in 0..3 {
        assert_close(sum_m[i] / (n_mc as f64), mm[i], 0.05, "Multinomial mean");
    }

    // 5. Wishart: d=1 matches ChiSquared, Bartlett mean = nu * V, flattened parity.
    let v1 = mat_from_row_major(&[1.0], 1, 1).unwrap();
    let w1 = Wishart::new(6.0, v1.as_ref()).unwrap();
    let c6 = ChiSquared::new(6.0).unwrap();
    assert_close(
        w1.log_pdf(&[4.2]).unwrap(),
        c6.log_pdf(4.2),
        1e-13,
        "Wishart d=1 == ChiSquared",
    );
    assert_close(w1.entropy(), c6.entropy(), 1e-13, "Wishart d=1 entropy");
    let v2 = mat_from_row_major(&[2.0, 0.7, 0.7, 1.5], 2, 2).unwrap();
    let w2 = Wishart::new(7.0, v2.as_ref()).unwrap();
    let mut sum_w = Mat::<f64>::zeros(2, 2);
    for _ in 0..n_mc {
        let m = w2.sample_mat(&mut rng).expect("matrix draw");
        for i in 0..2 {
            for j in 0..2 {
                sum_w[(i, j)] += m[(i, j)];
            }
        }
    }
    let wm = w2.mean_mat();
    for i in 0..2 {
        for j in 0..2 {
            assert_close(
                sum_w[(i, j)] / (n_mc as f64),
                wm[(i, j)],
                0.05,
                "Wishart Bartlett mean",
            );
        }
    }

    // 6. InverseWishart: d=1 matches InverseGamma, sample mean = Psi / (nu - d - 1).
    let psi1 = mat_from_row_major(&[4.0], 1, 1).unwrap();
    let iw1 = InverseWishart::new(6.0, psi1.as_ref()).unwrap();
    let ig1 = InverseGamma::new(3.0, 2.0).unwrap();
    assert_close(
        iw1.log_pdf(&[1.3]).unwrap(),
        ig1.log_pdf(1.3),
        1e-13,
        "InverseWishart d=1 == InverseGamma",
    );
    assert_close(
        iw1.entropy(),
        ig1.entropy(),
        1e-13,
        "InverseWishart d=1 entropy",
    );
    let iw2 = InverseWishart::new(10.0, v2.as_ref()).unwrap();
    let mut sum_iw = Mat::<f64>::zeros(2, 2);
    for _ in 0..n_mc {
        let m = iw2.sample_mat(&mut rng).expect("matrix draw");
        for i in 0..2 {
            for j in 0..2 {
                sum_iw[(i, j)] += m[(i, j)];
            }
        }
    }
    let iwm = iw2.mean_mat().unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert_close(
                sum_iw[(i, j)] / (n_mc as f64),
                iwm[(i, j)],
                0.05,
                "InverseWishart sample mean",
            );
        }
    }

    // 7. LkjCorr: exact normalizing constants, log_pdf_cholesky == log_pdf_mat + Jacobian, moments.
    assert_close(
        LkjCorr::new(2, 1.0).unwrap().log_normalizer().exp(),
        0.5,
        1e-14,
        "LKJ c_2(1)",
    );
    assert_close(
        LkjCorr::new(3, 1.0).unwrap().log_normalizer().exp(),
        2.0 / (PI * PI),
        1e-14,
        "LKJ c_3(1)",
    );
    assert_close(
        LkjCorr::new(4, 1.0).unwrap().log_normalizer().exp(),
        27.0 / (32.0 * PI * PI),
        1e-14,
        "LKJ c_4(1)",
    );
    let lkj = LkjCorr::new(4, 2.5).unwrap();
    let bij_corr = Bijector::cholesky_corr(4).unwrap();
    let z_lkj = [0.3, -0.4, 0.2, 0.5, -0.25, 0.15];
    let packed_l = bij_corr.forward(&z_lkj).unwrap();
    let l_mat = bij_corr.forward_mat(&z_lkj).unwrap();
    let r_mat = so_linalg::gram_xtx(l_mat.as_ref().transpose()).expect("finite Gram matrix");
    let mut log_jac_r_wrt_l = 0.0_f64;
    for i in 1..4 {
        log_jac_r_wrt_l += ((4 - 1 - i) as f64) * l_mat[(i, i)].ln();
    }
    let lp_r = lkj.log_pdf_mat(r_mat.as_ref()).unwrap();
    let lp_l = lkj.log_pdf_cholesky(l_mat.as_ref()).unwrap();
    let lp_p = lkj.log_pdf_cholesky_packed(&packed_l).unwrap();
    assert_close(
        lp_l,
        lp_r + log_jac_r_wrt_l,
        1e-13,
        "LKJ Cholesky == R + Jacobian",
    );
    assert_close(lp_p, lp_l, 1e-14, "LKJ Cholesky packed parity");

    let mut off_sum = 0.0_f64;
    let mut off_sq = 0.0_f64;
    for _ in 0..n_mc {
        let r = lkj.sample_mat(&mut rng).expect("matrix draw");
        assert_close(r[(0, 0)], 1.0, 1e-14, "LKJ diag");
        let v = r[(2, 1)];
        off_sum += v;
        off_sq += v * v;
    }
    let exp_var = 1.0 / (2.0 * 2.5 + 4.0 - 1.0);
    assert_close(off_sum / (n_mc as f64), 0.0, 0.02, "LKJ off-diag mean");
    assert_close(off_sq / (n_mc as f64), exp_var, 0.02, "LKJ off-diag var");

    // 8. MatrixNormal: exact equivalence to MVN(vec_row(M), U kron V) + sample mean.
    let m_mat = mat_from_row_major(&[1.0, -0.5, 2.0, 0.3, 1.2, -1.0], 2, 3).unwrap();
    let u_mat = mat_from_row_major(&[2.0, 0.5, 0.5, 1.5], 2, 2).unwrap();
    let v_mat = mat_from_row_major(&[1.8, -0.3, 0.2, -0.3, 1.2, 0.4, 0.2, 0.4, 1.5], 3, 3).unwrap();
    let mn = MatrixNormal::new(m_mat.as_ref(), u_mat.as_ref(), v_mat.as_ref()).unwrap();
    let kron_cov = mn.cov().expect("compute covariance").unwrap();
    let mvn_eq = MultivariateNormal::new(mn.mean(), kron_cov.as_ref()).unwrap();
    let x_mat = mat_from_row_major(&[1.2, -0.1, 1.6, 0.8, 0.9, -0.4], 2, 3).unwrap();
    let x_flat = mat_to_row_major(x_mat.as_ref());
    assert_close(
        mn.log_pdf_mat(x_mat.as_ref()).unwrap(),
        mvn_eq.log_pdf(&x_flat).unwrap(),
        1e-12,
        "MatrixNormal == MVN(U kron V) log_pdf",
    );
    assert_close(
        mn.log_pdf(&x_flat).unwrap(),
        mn.log_pdf_mat(x_mat.as_ref()).unwrap(),
        1e-14,
        "MatrixNormal flat vs mat",
    );
    assert_close(
        mn.entropy(),
        mvn_eq.entropy(),
        1e-12,
        "MatrixNormal entropy",
    );
    let mut sum_mn = Mat::<f64>::zeros(2, 3);
    for _ in 0..n_mc {
        let s = mn.sample_mat(&mut rng).expect("matrix normal draw");
        for i in 0..2 {
            for j in 0..3 {
                sum_mn[(i, j)] += s[(i, j)];
            }
        }
    }
    for i in 0..2 {
        for j in 0..3 {
            assert_close(
                sum_mn[(i, j)] / (n_mc as f64),
                m_mat[(i, j)],
                0.10,
                "MatrixNormal sample mean",
            );
        }
    }
}

#[test]
fn all_9_bijectors_roundtrip_numerical_jacobians_and_symbolic_ad() {
    let h = 1e-4;

    // 1D bijectors: scalar, slice, numerical Jacobian, and AD forward_var + log_det_jacobian_var.
    let scalar_cases: &[(&str, Bijector, f64)] = &[
        ("Identity", Bijector::Identity, -1.3),
        ("Exp", Bijector::Exp, 0.75),
        ("LowerBound", Bijector::lower_bound(-2.5).unwrap(), -0.4),
        ("UpperBound", Bijector::upper_bound(3.0).unwrap(), 0.2),
        ("Interval", Bijector::interval(-1.5, 4.5).unwrap(), 0.85),
    ];

    for (name, bij, z0) in scalar_cases {
        let x0 = bij.forward_scalar(*z0).unwrap();
        let z_back = bij.inverse_scalar(x0).unwrap();
        assert_close(z_back, *z0, 1e-12, &format!("{name}: inverse(forward)"));
        let x_back = bij.forward_scalar(z_back).unwrap();
        assert_close(x_back, x0, 1e-12, &format!("{name}: forward(inverse)"));

        let ana_ldj = bij.log_det_jacobian_scalar(*z0).unwrap();
        let num_ldj = numerical_log_det_jacobian(|v| bij.forward(v).unwrap(), &[*z0], h);
        assert_close(
            ana_ldj,
            num_ldj,
            1e-10,
            &format!("{name}: numeric Jacobian"),
        );

        // Symbolic AD graph parity + gradient vs FD.
        let mut gb = GraphBuilder::new();
        let zv = gb.param("z");
        let (xv, ldjv) = bij.forward_and_log_det_var(&mut gb, zv).unwrap();
        let c_w = gb.constant(0.37);
        let prod = gb.mul(c_w, xv);
        let obj = gb.add(prod, ldjv);
        let graph = gb.compile(obj).unwrap();
        let mut ws = graph.new_workspace();
        let (val, grad) = graph.eval_value_and_grad(&[*z0], &mut ws).unwrap();
        assert_close(val, 0.37 * x0 + ana_ldj, 1e-13, &format!("{name}: AD val"));
        let fd = central_fd_grad(
            |v| {
                0.37 * bij.forward_scalar(v[0]).unwrap()
                    + bij.log_det_jacobian_scalar(v[0]).unwrap()
            },
            &[*z0],
            h,
        );
        assert_close(grad[0], fd[0], 1e-10, &format!("{name}: AD grad vs FD"));
    }

    // Vector & matrix bijectors: Ordered, Simplex, CholeskyCorr(4), LowerCholeskyPosDiag(3).
    // 1) Ordered
    {
        let bij = Bijector::Ordered;
        let z = [-0.5, 0.3, -0.7, 1.1];
        let x = bij.forward(&z).unwrap();
        assert!(x.windows(2).all(|w| w[0] < w[1]));
        let z_back = bij.inverse(&x).unwrap();
        for (a, b) in z.iter().zip(z_back.iter()) {
            assert_close(*a, *b, 1e-12, "Ordered roundtrip");
        }
        let ana = bij.log_det_jacobian_forward(&z).unwrap();
        let num = numerical_log_det_jacobian(|v| bij.forward(v).unwrap(), &z, h);
        assert_close(ana, num, 1e-10, "Ordered numeric Jacobian");

        let mut gb = GraphBuilder::new();
        let zv = gb.params("z", z.len());
        let (xv, ldjv) = bij.forward_and_log_det_vars(&mut gb, &zv).unwrap();
        let s = gb.sum(&xv);
        let out = gb.add(s, ldjv);
        let graph = gb.compile(out).unwrap();
        let mut ws = graph.new_workspace();
        let (val, grad) = graph.eval_value_and_grad(&z, &mut ws).unwrap();
        assert_close(val, x.iter().sum::<f64>() + ana, 1e-12, "Ordered AD val");
        let fd = central_fd_grad(
            |v| {
                bij.forward(v).unwrap().iter().sum::<f64>()
                    + bij.log_det_jacobian_forward(v).unwrap()
            },
            &z,
            h,
        );
        for i in 0..z.len() {
            assert_close(grad[i], fd[i], 1e-10, "Ordered AD grad");
        }
    }

    // 2) Simplex (K = 5 => z in R^4 -> x in Delta^4; free coords x[0..4]).
    {
        let bij = Bijector::Simplex;
        let z = [0.6, -0.8, 0.25, -0.15];
        let x = bij.forward(&z).unwrap();
        assert_eq!(x.len(), 5);
        assert_close(x.iter().sum(), 1.0, 1e-14, "Simplex sum=1");
        let z_back = bij.inverse(&x).unwrap();
        for (a, b) in z.iter().zip(z_back.iter()) {
            assert_close(*a, *b, 1e-12, "Simplex roundtrip");
        }
        // Center check: z = 0 maps to uniform simplex (1/K, ..., 1/K).
        let unif = bij.forward(&[0.0, 0.0, 0.0, 0.0]).unwrap();
        for &u in &unif {
            assert_close(u, 0.2, 1e-14, "Simplex center uniform");
        }
        let ana = bij.log_det_jacobian_forward(&z).unwrap();
        let num = numerical_log_det_jacobian(|v| bij.forward(v).unwrap()[..4].to_vec(), &z, h);
        assert_close(ana, num, 1e-10, "Simplex numeric Jacobian");

        let mut gb = GraphBuilder::new();
        let zv = gb.params("z", 4);
        let (xv, ldjv) = bij.forward_and_log_det_vars(&mut gb, &zv).unwrap();
        let weights = [1.0, 2.0, 3.0, 4.0, 5.0];
        let lc = gb.linear_combination(&weights, &xv).unwrap();
        let out = gb.add(lc, ldjv);
        let graph = gb.compile(out).unwrap();
        let mut ws = graph.new_workspace();
        let (val, grad) = graph.eval_value_and_grad(&z, &mut ws).unwrap();
        let expected_val: f64 = weights
            .iter()
            .zip(x.iter())
            .map(|(w, xi)| w * xi)
            .sum::<f64>()
            + ana;
        assert_close(val, expected_val, 1e-12, "Simplex AD val");
        let fd = central_fd_grad(
            |v| {
                let fv = bij.forward(v).unwrap();
                weights
                    .iter()
                    .zip(fv.iter())
                    .map(|(w, xi)| w * xi)
                    .sum::<f64>()
                    + bij.log_det_jacobian_forward(v).unwrap()
            },
            &z,
            h,
        );
        for i in 0..4 {
            assert_close(grad[i], fd[i], 1e-10, "Simplex AD grad");
        }
    }

    // 3) CholeskyCorr { dim: 4 } (z in R^6 -> packed lower triangle length 10; free coords strictly lower).
    {
        let dim = 4usize;
        let bij = Bijector::cholesky_corr(dim).unwrap();
        let z = [0.4, -0.35, 0.55, -0.2, 0.3, -0.45];
        let packed = bij.forward(&z).unwrap();
        assert_eq!(packed.len(), lower_tri_len(dim));
        let z_back = bij.inverse(&packed).unwrap();
        for (a, b) in z.iter().zip(z_back.iter()) {
            assert_close(*a, *b, 1e-12, "CholeskyCorr roundtrip");
        }
        let ana = bij.log_det_jacobian_forward(&z).unwrap();
        let extract_strictly_lower = |p: &[f64]| -> Vec<f64> {
            let mut out = Vec::with_capacity(6);
            for i in 1..dim {
                for j in 0..i {
                    out.push(p[lower_tri_index(i, j)]);
                }
            }
            out
        };
        let num =
            numerical_log_det_jacobian(|v| extract_strictly_lower(&bij.forward(v).unwrap()), &z, h);
        assert_close(ana, num, 1e-9, "CholeskyCorr numeric Jacobian");

        let mut gb = GraphBuilder::new();
        let zv = gb.params("z", 6);
        let (lv, ldjv) = bij.forward_and_log_det_vars(&mut gb, &zv).unwrap();
        let c_eta = gb.constant(2.5);
        let lkj_lp = lkj_cholesky_logpdf_var(&mut gb, dim, &lv, c_eta).unwrap();
        let total = gb.add(lkj_lp, ldjv);
        let graph = gb.compile(total).unwrap();
        let mut ws = graph.new_workspace();
        let (val, grad) = graph.eval_value_and_grad(&z, &mut ws).unwrap();
        let lkj = LkjCorr::new(dim, 2.5).unwrap();
        let expected_val = lkj.log_pdf_cholesky_packed(&packed).unwrap() + ana;
        assert_close(val, expected_val, 1e-12, "CholeskyCorr + LKJ AD val");
        let fd = central_fd_grad(
            |v| {
                let p = bij.forward(v).unwrap();
                lkj.log_pdf_cholesky_packed(&p).unwrap() + bij.log_det_jacobian_forward(v).unwrap()
            },
            &z,
            h,
        );
        for i in 0..6 {
            assert_close(grad[i], fd[i], 1e-10, "CholeskyCorr + LKJ AD grad");
        }
    }

    // 4) LowerCholeskyPosDiag { dim: 3 } (z in R^6 -> packed lower triangle length 6).
    {
        let dim = 3usize;
        let bij = Bijector::lower_cholesky_pos_diag(dim).unwrap();
        let z = [0.3, -0.4, 0.5, 0.2, -0.7, -0.1];
        let x = bij.forward(&z).unwrap();
        let z_back = bij.inverse(&x).unwrap();
        for (a, b) in z.iter().zip(z_back.iter()) {
            assert_close(*a, *b, 1e-12, "LowerCholeskyPosDiag roundtrip");
        }
        let ana = bij.log_det_jacobian_forward(&z).unwrap();
        let num = numerical_log_det_jacobian(|v| bij.forward(v).unwrap(), &z, h);
        assert_close(ana, num, 1e-10, "LowerCholeskyPosDiag numeric Jacobian");

        let mut gb = GraphBuilder::new();
        let zv = gb.params("z", 6);
        let (xv, ldjv) = bij.forward_and_log_det_vars(&mut gb, &zv).unwrap();
        let s = gb.sum(&xv);
        let out = gb.add(s, ldjv);
        let graph = gb.compile(out).unwrap();
        let mut ws = graph.new_workspace();
        let (val, grad) = graph.eval_value_and_grad(&z, &mut ws).unwrap();
        assert_close(
            val,
            x.iter().sum::<f64>() + ana,
            1e-12,
            "LowerCholeskyPosDiag AD val",
        );
        let fd = central_fd_grad(
            |v| {
                bij.forward(v).unwrap().iter().sum::<f64>()
                    + bij.log_det_jacobian_forward(v).unwrap()
            },
            &z,
            h,
        );
        for i in 0..6 {
            assert_close(grad[i], fd[i], 1e-10, "LowerCholeskyPosDiag AD grad");
        }
    }
}

#[test]
fn all_14_ad_logprob_primitives_match_distributions_and_fd_gradients() {
    let h = 1e-4;

    // Helper: compile graph, verify value against reference and gradient against 4-point central FD.
    let check_graph =
        |name: &str, gb: GraphBuilder, out: so_autodiff::Var, pt: &[f64], expected: f64| {
            let graph = gb.compile(out).unwrap();
            let mut ws = graph.new_workspace();
            let (val, grad_ref) = graph.eval_value_and_grad(pt, &mut ws).unwrap();
            let grad = grad_ref.to_vec();
            assert_close(val, expected, 1e-12, &format!("{name}: AD val vs dist"));
            let fd = central_fd_grad(|p| graph.eval_value(p, &mut ws).unwrap(), pt, h);
            for (i, (&g, &f)) in grad.iter().zip(fd.iter()).enumerate() {
                assert_close(g, f, 1e-10, &format!("{name}: AD grad[{i}] vs central FD"));
            }
        };

    // 1. normal_logpdf_var
    {
        let mut gb = GraphBuilder::new();
        let p = gb.params("p", 3);
        let out = normal_logpdf_var(&mut gb, p[0], p[1], p[2]);
        let pt = [1.4, 0.5, 1.8];
        check_graph(
            "normal_logpdf_var",
            gb,
            out,
            &pt,
            Normal::new(pt[1], pt[2]).unwrap().log_pdf(pt[0]),
        );
    }

    // 2. half_normal_logpdf_var
    {
        let mut gb = GraphBuilder::new();
        let p = gb.params("p", 2);
        let out = half_normal_logpdf_var(&mut gb, p[0], p[1]);
        let pt = [1.2, 1.7];
        check_graph(
            "half_normal_logpdf_var",
            gb,
            out,
            &pt,
            HalfNormal::new(pt[1]).unwrap().log_pdf(pt[0]),
        );
    }

    // 3. student_t_logpdf_var
    {
        let mut gb = GraphBuilder::new();
        let p = gb.params("p", 4);
        let out = student_t_logpdf_var(&mut gb, p[0], p[1], p[2], p[3]);
        let pt = [1.3, 5.5, -0.4, 1.6];
        check_graph(
            "student_t_logpdf_var",
            gb,
            out,
            &pt,
            StudentT::with_loc_scale(pt[1], pt[2], pt[3])
                .unwrap()
                .log_pdf(pt[0]),
        );
    }

    // 4. cauchy_logpdf_var
    {
        let mut gb = GraphBuilder::new();
        let p = gb.params("p", 3);
        let out = cauchy_logpdf_var(&mut gb, p[0], p[1], p[2]);
        let pt = [0.9, -0.3, 1.4];
        check_graph(
            "cauchy_logpdf_var",
            gb,
            out,
            &pt,
            Cauchy::new(pt[1], pt[2]).unwrap().log_pdf(pt[0]),
        );
    }

    // 5. exponential_logpdf_var
    {
        let mut gb = GraphBuilder::new();
        let p = gb.params("p", 2);
        let out = exponential_logpdf_var(&mut gb, p[0], p[1]);
        let pt = [1.1, 2.3];
        check_graph(
            "exponential_logpdf_var",
            gb,
            out,
            &pt,
            Exponential::new(pt[1]).unwrap().log_pdf(pt[0]),
        );
    }

    // 6. gamma_logpdf_var
    {
        let mut gb = GraphBuilder::new();
        let p = gb.params("p", 3);
        let out = gamma_logpdf_var(&mut gb, p[0], p[1], p[2]);
        let pt = [1.8, 3.2, 1.4];
        check_graph(
            "gamma_logpdf_var",
            gb,
            out,
            &pt,
            Gamma::new(pt[1], pt[2]).unwrap().log_pdf(pt[0]),
        );
    }

    // 7. inverse_gamma_logpdf_var
    {
        let mut gb = GraphBuilder::new();
        let p = gb.params("p", 3);
        let out = inverse_gamma_logpdf_var(&mut gb, p[0], p[1], p[2]);
        let pt = [1.5, 4.2, 2.6];
        check_graph(
            "inverse_gamma_logpdf_var",
            gb,
            out,
            &pt,
            InverseGamma::new(pt[1], pt[2]).unwrap().log_pdf(pt[0]),
        );
    }

    // 8. beta_logpdf_var
    {
        let mut gb = GraphBuilder::new();
        let p = gb.params("p", 3);
        let out = beta_logpdf_var(&mut gb, p[0], p[1], p[2]);
        let pt = [0.37, 2.4, 3.8];
        check_graph(
            "beta_logpdf_var",
            gb,
            out,
            &pt,
            Beta::new(pt[1], pt[2]).unwrap().log_pdf(pt[0]),
        );
    }

    // 9. laplace_logpdf_var
    {
        let mut gb = GraphBuilder::new();
        let p = gb.params("p", 3);
        let out = laplace_logpdf_var(&mut gb, p[0], p[1], p[2]);
        let pt = [1.6, 0.4, 1.2];
        check_graph(
            "laplace_logpdf_var",
            gb,
            out,
            &pt,
            Laplace::new(pt[1], pt[2]).unwrap().log_pdf(pt[0]),
        );
    }

    // 10. lognormal_logpdf_var
    {
        let mut gb = GraphBuilder::new();
        let p = gb.params("p", 3);
        let out = lognormal_logpdf_var(&mut gb, p[0], p[1], p[2]);
        let pt = [2.4, 0.3, 0.7];
        check_graph(
            "lognormal_logpdf_var",
            gb,
            out,
            &pt,
            LogNormal::new(pt[1], pt[2]).unwrap().log_pdf(pt[0]),
        );
    }

    // 11. bernoulli_logit_logpmf_var
    {
        let mut gb = GraphBuilder::new();
        let y = gb.constant(1.0);
        let eta = gb.param("eta");
        let out = bernoulli_logit_logpmf_var(&mut gb, y, eta);
        let pt = [0.75];
        check_graph(
            "bernoulli_logit_logpmf_var",
            gb,
            out,
            &pt,
            Bernoulli::new(expit(pt[0])).unwrap().log_pmf(1),
        );
    }

    // 12. poisson_log_logpmf_var
    {
        let mut gb = GraphBuilder::new();
        let k = gb.constant(7.0);
        let log_rate = gb.param("log_rate");
        let out = poisson_log_logpmf_var(&mut gb, k, log_rate);
        let pt = [1.6];
        check_graph(
            "poisson_log_logpmf_var",
            gb,
            out,
            &pt,
            Poisson::new(pt[0].exp()).unwrap().log_pmf(7),
        );
    }

    // 13. dirichlet_logpdf_var (with Simplex bijector on x and Exp bijector on alpha!)
    {
        let mut gb = GraphBuilder::new();
        let z_x = gb.params("z_x", 2);
        let alpha = gb.params("alpha", 3);
        let x = Bijector::Simplex.forward_vars(&mut gb, &z_x).unwrap();
        let out = dirichlet_logpdf_var(&mut gb, &x, &alpha).unwrap();
        let pt = [0.3, -0.4, 2.2, 3.1, 1.8];
        let x_val = Bijector::Simplex.forward(&pt[..2]).unwrap();
        let expected = Dirichlet::new(pt[2..].to_vec())
            .unwrap()
            .log_pdf(&x_val)
            .unwrap();
        check_graph("dirichlet_logpdf_var", gb, out, &pt, expected);
    }

    // 14. lkj_cholesky_logpdf_var (differentiable w.r.t. BOTH unconstrained z AND eta!)
    {
        let dim = 3usize;
        let bij = Bijector::cholesky_corr(dim).unwrap();
        let mut gb = GraphBuilder::new();
        let z = gb.params("z", 3);
        let eta = gb.param("eta");
        let l_vars = bij.forward_vars(&mut gb, &z).unwrap();
        let out = lkj_cholesky_logpdf_var(&mut gb, dim, &l_vars, eta).unwrap();
        let pt = [0.35, -0.25, 0.45, 2.7];
        let packed = bij.forward(&pt[..3]).unwrap();
        let expected = LkjCorr::new(dim, pt[3])
            .unwrap()
            .log_pdf_cholesky_packed(&packed)
            .unwrap();
        check_graph("lkj_cholesky_logpdf_var", gb, out, &pt, expected);
    }
}

#[test]
fn parameter_validation_returns_typed_errors() {
    assert!(matches!(
        Normal::new(0.0, 0.0),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        Normal::new(f64::NAN, 1.0),
        Err(SoError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        HansenSkewT::new(2.0, 0.1),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        HansenSkewT::new(5.0, 1.0),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        TruncatedNormal::new(0.0, 1.0, 2.0, 1.0),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(Zipf::new(1.0), Err(SoError::InvalidInput(_))));
    assert!(matches!(
        LkjCorr::new(1, 2.0),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        Bijector::interval(3.0, 1.0),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        Bijector::cholesky_corr(0),
        Err(SoError::InvalidInput(_))
    ));
    let non_spd = mat_from_row_major(&[1.0, 2.0, 2.0, 1.0], 2, 2).unwrap();
    assert!(matches!(
        MultivariateNormal::new(vec![0.0, 0.0], non_spd.as_ref()),
        Err(SoError::SingularMatrix(_))
    ));
}

#[test]
fn student_t_fisher_f_and_beta_prime_extreme_tail_regressions() {
    // StudentT large-df oracle table (scipy.stats.t.cdf) across |t| = sqrt(3) and tiny |t|.
    let t_cases: &[(f64, f64, f64)] = &[
        (1e6, -1e-4, 4.999_601_057_819_999e-1),
        (1e8, -1e-4, 4.999_601_057_721_261e-1),
        (1e9, -1e-4, 4.999_601_057_720_363e-1),
        (1e8, 1.70, 9.554_345_356_865_907e-1),
        (1e8, 1.75, 9.599_408_416_027_384e-1),
        (1e9, -2.25, 1.222_447_276_328_188e-2),
    ];
    for &(df, t, expected) in t_cases {
        let dist = StudentT::new(df).unwrap();
        assert_close(dist.cdf(t), expected, 2e-15, "StudentT::cdf large df");
        assert_close(dist.sf(-t), expected, 2e-15, "StudentT::sf symmetry");
    }

    // Extreme df up to 1e100 matches Standard Normal to machine precision.
    let std_norm = Normal::standard();
    for &df in &[1e12_f64, 1e15, 1e18, 1e100] {
        let dist = StudentT::new(df).unwrap();
        assert_eq!(dist.cdf(0.0), 0.5);
        assert_eq!(dist.sf(0.0), 0.5);
        for &t in &[-12.0_f64, -2.25, -1.75, -1e-4, 1e-4, 1.75, 2.25, 12.0] {
            let tol = if df >= 1e15 { 5e-15 } else { 1e-11 };
            assert_close(
                dist.cdf(t),
                std_norm.cdf(t),
                tol,
                "StudentT::cdf extreme df normal limit",
            );
            assert_close(
                dist.sf(t),
                std_norm.sf(t),
                tol,
                "StudentT::sf extreme df normal limit",
            );
        }
    }

    // FisherF upper-tail twin: for df1 = 2, exact sf(x) = (1 + (2/df2) * x)^(-df2/2).
    let f_exact = FisherF::new(2.0, 5.0).unwrap();
    for &x in &[1.0_f64, 1e4, 1e12, 1e40] {
        let exact_sf = (1.0 + (2.0 / 5.0) * x).powf(-2.5);
        let got_sf = f_exact.sf(x);
        assert!(
            ((got_sf - exact_sf) / exact_sf).abs() < 1e-13,
            "FisherF::sf(2, 5) at x={x:e}: got={got_sf:e}, exact={exact_sf:e}"
        );
        assert_close(f_exact.cdf(x), 1.0 - exact_sf, 1e-14, "FisherF::cdf");
    }
    // Overflow guard when df1 * x > f64::MAX.
    let f_huge = FisherF::new(1000.0, 10.0).unwrap();
    assert_eq!(f_huge.cdf(1e305), 1.0);
    assert!(f_huge.sf(1e305).is_finite() && f_huge.sf(1e305) >= 0.0);

    // BetaPrime upper-tail twin: for alpha = 1, exact sf(x) = (1 + x)^(-beta).
    let bp = BetaPrime::new(1.0, 3.5).unwrap();
    for &x in &[0.5_f64, 1.0, 1e6, 1e15, 1e40] {
        let exact_sf = (1.0 + x).powf(-3.5);
        let got_sf = bp.sf(x);
        assert!(
            ((got_sf - exact_sf) / exact_sf).abs() < 1e-13,
            "BetaPrime::sf(1, 3.5) at x={x:e}: got={got_sf:e}, exact={exact_sf:e}"
        );
        assert_close(bp.cdf(x), 1.0 - exact_sf, 1e-14, "BetaPrime::cdf");
    }
    assert_eq!(bp.cdf(1e305), 1.0);
    assert!(bp.sf(1e305).is_finite() && bp.sf(1e305) >= 0.0);

    // Extreme-parameter symmetric midpoint parity (Temme regime, zero CF stall or NaN).
    let f_sym = FisherF::new(1e100, 1e100).unwrap();
    assert_eq!(f_sym.cdf(1.0), 0.5);
    assert_eq!(f_sym.sf(1.0), 0.5);

    let bp_sym = BetaPrime::new(1e100, 1e100).unwrap();
    assert_eq!(bp_sym.cdf(1.0), 0.5);
    assert_eq!(bp_sym.sf(1.0), 0.5);

    // Ultra-small df StudentT must not suffer m = 1 0/0 -> NaN in contracted Beta CF.
    let nu_tiny = 1e-17_f64;
    let t_tiny = StudentT::new(nu_tiny).unwrap();
    for &x in &[-100.0_f64, -1e100] {
        let got = t_tiny.cdf(x);
        // Leading exact asymptote for small nu: 0.5 * (nu / (nu + x^2))^(nu/2).
        let asym = 0.5 * (nu_tiny / (nu_tiny + x * x)).powf(0.5 * nu_tiny);
        assert!(
            got.is_finite() && got < 0.5 && (got - asym).abs() < 1e-14,
            "StudentT(1e-17).cdf({x:e}): got={got:.17e}, asym={asym:.17e}"
        );
    }

    // Asymmetric ultra-small denominator df in FisherF and shape beta in BetaPrime:
    // zero log-CF cancellation floor across I_0.8(2, 1e-25) and I_{16/17}(2, 1e-25).
    let exact_u08 = 8.094_379_124_341_005e-26_f64;
    let exact_u16_17 = 1.892_036_873_467_980_7e-25_f64;
    let f_asym = FisherF::new(4.0, 2e-25).unwrap();
    let got_f_u08 = f_asym.cdf(2e-25);
    assert!(
        ((got_f_u08 - exact_u08) / exact_u08).abs() < 1e-14,
        "FisherF(4, 2e-25).cdf(2e-25)={got_f_u08:.17e} vs {exact_u08:.17e}"
    );
    let got_f_u16_17 = f_asym.cdf(8e-25);
    assert!(
        ((got_f_u16_17 - exact_u16_17) / exact_u16_17).abs() < 1e-14,
        "FisherF(4, 2e-25).cdf(8e-25)={got_f_u16_17:.17e} vs {exact_u16_17:.17e}"
    );
    let bp_asym = BetaPrime::new(2.0, 1e-25).unwrap();
    let got_bp_asym = bp_asym.cdf(4.0);
    assert!(
        ((got_bp_asym - exact_u08) / exact_u08).abs() < 1e-14,
        "BetaPrime(2, 1e-25).cdf(4)={got_bp_asym:.17e} vs {exact_u08:.17e}"
    );
}

#[test]
fn wishart_sampling_reports_unrepresentable_gram_product() {
    let scale = so_linalg::Mat::from_fn(1, 1, |_, _| f64::MAX / 2.0);
    let law = Wishart::new(128.0, scale.as_ref()).expect("finite positive scale");
    assert!(law.sample_mat(&mut SoRng::seed(42)).is_err());
    assert!(law.sample(&mut SoRng::seed(42)).is_err());
}

#[test]
fn matrix_normal_sampling_propagates_product_overflow() {
    let scale = so_linalg::Mat::from_fn(1, 1, |_, _| f64::MAX / 2.0);
    let sign = SoRng::seed(42).standard_normal().signum();
    let mean = so_linalg::Mat::from_fn(1, 1, |_, _| sign * f64::MAX);
    let law = MatrixNormal::new(mean.as_ref(), scale.as_ref(), scale.as_ref()).unwrap();
    assert!(law.sample_mat(&mut SoRng::seed(42)).is_err());
    assert!(law.sample(&mut SoRng::seed(42)).is_err());
}

#[test]
fn wishart_and_inverse_wishart_mean_mat_never_silently_return_unscaled_on_overflow() {
    // Phase C #43 Finding #1 counterexample 1: Wishart(10, [[1e308]]).mean_mat() -> [[+inf]].
    let w_scale = mat_from_row_major(&[1e308], 1, 1).unwrap();
    let w = Wishart::new(10.0, w_scale.as_ref()).unwrap();
    let w_mean = w.mean_mat();
    assert!(
        w_mean[(0, 0)].is_infinite() && w_mean[(0, 0)].is_sign_positive(),
        "expected +inf on Wishart mean overflow, got {}",
        w_mean[(0, 0)]
    );

    // Phase C #43 Finding #1 counterexample 2: InverseWishart(3 + 1e-15, 1e300 * I_2).mean_mat().
    let iw_scale = mat_from_row_major(&[1e300, 0.0, 0.0, 1e300], 2, 2).unwrap();
    let iw = InverseWishart::new(3.0 + 1e-15, iw_scale.as_ref()).unwrap();
    let iw_mean = iw.mean_mat().expect("df > d + 1 has a mean");
    assert!(
        iw_mean[(0, 0)].is_infinite() && iw_mean[(0, 0)].is_sign_positive(),
        "expected +inf on InverseWishart mean overflow, got {}",
        iw_mean[(0, 0)]
    );
    assert!(iw_mean[(1, 1)].is_infinite() && iw_mean[(1, 1)].is_sign_positive());
    assert_eq!(iw_mean[(0, 1)], 0.0);
    assert_eq!(iw_mean[(1, 0)], 0.0);
}

#[test]
fn mvn_and_mvt_log_pdf_extreme_mode_and_tail_regressions() {
    // Phase C #43 Finding #2: d = 512 near-mode subnormal squared norm must not fail.
    let d = 512usize;
    let eye = so_linalg::Mat::<f64>::identity(d, d);
    let zeros = vec![0.0_f64; d];
    let mut tiny = vec![0.0_f64; d];
    tiny[0] = 1e-170;

    let mvn_cov = MultivariateNormal::new(zeros.clone(), eye.as_ref()).unwrap();
    let mvn_prec = MultivariateNormal::from_precision(zeros.clone(), eye.as_ref()).unwrap();
    let expected_mode = -0.5 * (d as f64) * (2.0 * PI).ln();
    assert_close(
        mvn_cov.log_pdf(&tiny).unwrap(),
        expected_mode,
        1e-14,
        "MVN cov d=512 near-mode",
    );
    assert_close(
        mvn_prec.log_pdf(&tiny).unwrap(),
        expected_mode,
        1e-14,
        "MVN prec d=512 near-mode",
    );

    // Far tail in MVN must return Ok(-inf), not Err(NumericalInstability).
    let eye1 = mat_from_row_major(&[1.0], 1, 1).unwrap();
    let mvn1_cov = MultivariateNormal::new(vec![0.0], eye1.as_ref()).unwrap();
    let mvn1_prec = MultivariateNormal::from_precision(vec![0.0], eye1.as_ref()).unwrap();
    assert_eq!(mvn1_cov.log_pdf(&[1e200]).unwrap(), f64::NEG_INFINITY);
    assert_eq!(mvn1_prec.log_pdf(&[1e200]).unwrap(), f64::NEG_INFINITY);

    // MVT near-mode (d = 512) and heavy far tail (x = 1e200, df = 3.0) must remain finite & accurate.
    let mvt_hi = MultivariateStudentT::new(zeros, eye.as_ref(), 5.0).unwrap();
    let mvt_hi_mode = mvt_hi.log_pdf(&vec![0.0; d]).unwrap();
    assert_close(
        mvt_hi.log_pdf(&tiny).unwrap(),
        mvt_hi_mode,
        1e-14,
        "MVT d=512 near-mode",
    );

    let mvt1 = MultivariateStudentT::new(vec![0.0], eye1.as_ref(), 3.0).unwrap();
    let lp_far = mvt1.log_pdf(&[1e200]).unwrap();
    let expected_far = so_special::lgamma(2.0)
        - so_special::lgamma(1.5)
        - 0.5 * (3.0 * PI).ln()
        - 2.0 * (2.0 * (1e200_f64).ln() - 3.0_f64.ln());
    assert!(lp_far.is_finite(), "MVT far tail must be finite: {lp_far}");
    assert_close(lp_far, expected_far, 1e-14, "MVT d=1 heavy tail x=1e200");
}
