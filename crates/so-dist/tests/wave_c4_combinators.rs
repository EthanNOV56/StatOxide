//! Comprehensive integration tests for `so-dist::combinators` (`Truncated`, `Censored`, `Mixture`).

use so_core::SoRng;
use so_dist::{Censored, ContinuousDist, Exponential, Mixture, Normal, Truncated, TruncatedNormal};

#[test]
fn truncated_normal_matches_closed_form_and_far_tails() {
    // 1. Interior & right tail [6, 10] parity against specialized TruncatedNormal.
    for &(lo, hi) in &[
        (-1.5, 2.0),
        (6.0, 10.0),
        (-10.0, -6.0),
        (0.0, f64::INFINITY),
    ] {
        let trunc = Truncated::new(Normal::standard(), lo, hi).expect("valid Truncated");
        let spec = TruncatedNormal::new(0.0, 1.0, lo, hi).expect("valid TruncatedNormal");

        for &p in &[0.01, 0.25, 0.5, 0.75, 0.99] {
            let q_gen = trunc.ppf(p);
            let q_spec = spec.ppf(p);
            assert!(
                (q_gen - q_spec).abs() <= 1e-11 * q_spec.abs().max(1.0),
                "[{lo}, {hi}] p={p}: gen={q_gen}, spec={q_spec}"
            );
            assert!((trunc.cdf(q_gen) - p).abs() <= 1e-11);
            assert!((trunc.sf(q_gen) - (1.0 - p)).abs() <= 1e-11);
            assert!((trunc.ln_pdf(q_gen) - spec.log_pdf(q_gen)).abs() <= 1e-11);
        }

        let m_gen = trunc.mean().expect("mean");
        let m_spec = spec.mean().expect("spec mean");
        let v_gen = trunc.variance().expect("var");
        let v_spec = spec.variance().expect("spec var");
        assert!(
            (m_gen - m_spec).abs() <= 1e-10 * m_spec.abs().max(1.0),
            "[{lo}, {hi}] mean: gen={m_gen}, spec={m_spec}"
        );
        assert!(
            (v_gen - v_spec).abs() <= 1e-9 * v_spec.abs().max(1e-6),
            "[{lo}, {hi}] var: gen={v_gen}, spec={v_spec}"
        );
    }

    // 2. Ultra-far right tail [40.0, 45.0] where ln_sf <= -700: zero NaN, exact inversion!
    let far = Truncated::new(Normal::standard(), 40.0, 45.0).expect("valid far tail");
    assert!(far.log_normalizer().is_finite());
    for &p in &[0.05, 0.5, 0.95] {
        let x = far.inv_cdf(p);
        assert!(
            x.is_finite() && x > 40.0 && x < 45.0,
            "far-tail ppf({p})={x}"
        );
        let c = far.cdf(x);
        assert!((c - p).abs() <= 1e-10, "far-tail cdf(ppf({p}))={c}");
    }
    let far_mean = far.mean().expect("far mean");
    assert!(far_mean > 40.0 && far_mean < 40.1, "far_mean={far_mean}");

    // 3. JSON finiteness even with infinite upper bound!
    let half = Truncated::new(Normal::standard(), 0.0, f64::INFINITY).expect("half normal");
    let json = serde_json::to_string(&half).expect("serialize half");
    let back: Truncated<Normal> = serde_json::from_str(&json).expect("deserialize half");
    assert_eq!(half, back);
}

#[test]
fn censored_tobit_atoms_quantiles_and_moments() {
    let base = Normal::new(0.5, 1.5).expect("normal");
    let cens = Censored::interval(base, 0.0, 2.0).expect("censored");

    let p0 = base.cdf(0.0);
    let p2 = base.sf(2.0);
    assert!((cens.pdf(0.0) - p0).abs() < 1e-14);
    assert!((cens.pdf(2.0) - p2).abs() < 1e-14);
    assert!((cens.ln_pdf(1.0) - base.log_pdf(1.0)).abs() < 1e-14);
    assert_eq!(cens.cdf(-0.01), 0.0);
    assert_eq!(cens.cdf(2.0), 1.0);
    assert_eq!(cens.sf(2.0), 0.0);
    assert_eq!(cens.ppf(0.5 * p0), 0.0);
    assert_eq!(cens.ppf(1.0 - 0.5 * p2), 2.0);
    assert_eq!(cens.isf(0.5 * p2), 2.0);

    // Monte Carlo validation of moments
    let mut rng = SoRng::seed(12345);
    let samples = cens.sample_vec(&mut rng, 40_000);
    let mc_mean = samples.iter().sum::<f64>() / (samples.len() as f64);
    let mc_var =
        samples.iter().map(|&v| (v - mc_mean).powi(2)).sum::<f64>() / ((samples.len() - 1) as f64);
    let an_mean = cens.mean().expect("mean");
    let an_var = cens.variance().expect("var");
    assert!(
        (an_mean - mc_mean).abs() < 0.02,
        "mean {an_mean} vs {mc_mean}"
    );
    assert!((an_var - mc_var).abs() < 0.02, "var {an_var} vs {mc_var}");

    let json = serde_json::to_string(&cens).expect("serialize");
    let back: Censored<Normal> = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(cens, back);
}

#[test]
fn mixture_moments_cdf_ppf_and_sampling() {
    let c1 = Normal::new(-2.0, 0.8).expect("c1");
    let c2 = Normal::new(3.0, 1.2).expect("c2");
    let mix = Mixture::new(vec![c1, c2], vec![0.35, 0.65]).expect("mixture");

    // Exact analytical moments
    let mu_expected: f64 = 0.35 * (-2.0) + 0.65 * 3.0;
    let var_expected: f64 = 0.35 * (0.64 + (-2.0_f64 - mu_expected).powi(2))
        + 0.65 * (1.44 + (3.0_f64 - mu_expected).powi(2));
    assert!((mix.mean().expect("mean") - mu_expected).abs() < 1e-14);
    assert!((mix.variance().expect("var") - var_expected).abs() < 1e-14);

    for &p in &[1e-6, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0 - 1e-6] {
        let q = mix.ppf(p);
        assert!(
            (mix.cdf(q) - p).abs() < 1e-11,
            "p={p}, cdf(ppf)={}",
            mix.cdf(q)
        );
        let qs = mix.isf(p);
        assert!(
            (mix.sf(qs) - p).abs() < 1e-11,
            "q={p}, sf(isf)={}",
            mix.sf(qs)
        );
    }

    // Exponential mixture support & sampling
    let emix = Mixture::new(
        vec![
            Exponential::new(0.5).expect("e1"),
            Exponential::new(2.0).expect("e2"),
        ],
        vec![0.4, 0.6],
    )
    .expect("exp mix");
    assert_eq!(emix.support(), (0.0, f64::INFINITY));
    let mut rng = SoRng::seed(99);
    let xs = emix.sample_vec(&mut rng, 10_000);
    let mc_mean = xs.iter().sum::<f64>() / (xs.len() as f64);
    assert!((mc_mean - emix.mean().expect("emean")).abs() < 0.08);
    assert!(emix.entropy().is_finite() && emix.entropy() > 0.0);

    let json = serde_json::to_string(&mix).expect("serialize");
    let back: Mixture<Normal> = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(mix, back);
}
