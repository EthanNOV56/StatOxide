//! Comprehensive numerical hardening regression suite covering all 18 P0 fixes
//! across `so-special`, `so-dist`, `so-formula`, `so-stats`, `so-reg`, and `so-multivar`.

#![allow(
    clippy::panic_in_result_fn,
    reason = "integration tests use ? for fixture construction and assert! for invariants"
)]

use statoxide::core::{
    Alternative, MissingPolicy, OwnedColumn, SoError, SoResult, SoRng, Table, VcovKind,
};
use statoxide::dist::{
    ContinuousDist, DiscreteDist, GeneralizedGamma, InverseGaussian, LogLogistic, NegativeBinomial,
    NoncentralF, NoncentralT, Poisson, TruncatedNormal, Weibull, ZeroInflatedNegBin,
};
use statoxide::formula::{Formula, NaturalSplineBasis};
use statoxide::infer::{InferenceRequest, Sample};
use statoxide::linalg::Mat;
use statoxide::multivar::{
    BivariateCopula, Cca, SemConfig, SemEstimator, SemModel, SemModelSpec, SemSeKind,
    graphical_lasso, manova,
};
use statoxide::reg::{
    BetaRegConfig, BetaRegModel, ClusterSpec, DiscreteConfig, GeeConfig, GeeModel, GlmConfig,
    GlmFamily, GlmLink, GlmModel, GlmmConfig, GlmmFamily, GlmmModel, GlsarModel, HurdleKind,
    HurdleModel, KernelReg, KernelRegKind, LmmConfig, LmmModel, LogitModel, MultinomialLogit,
    NegBinModel, OlsModel, OrderedLink, OrderedModel, ProbitModel, RestrictedLsModel, SmoothKernel,
    TobitModel, VcovRequest, WildBootstrapConfig, WlsModel, WorkingCorrelation, ZeroInflatedKind,
    ZeroInflatedModel, breusch_godfrey_test, breusch_pagan_test, compute_cr2_vcov, lowess,
    ramsey_reset_test, white_test, wild_cluster_bootstrap,
};
use statoxide::special::{
    gammainc, gammaincc, lgamma, ncf_cdf, ncf_log_pdf, ncf_sf, nchisq_cdf, nchisq_sf, norm_cdf,
};
use statoxide::stats::{
    AdDistribution, LillieforsDist, anderson_darling_test, cupac_lin_ab_test, lilliefors_test,
    partial_correlation, shapiro_wilk,
};

fn assert_rel_close(actual: f64, expected: f64, rtol: f64, atol: f64, label: &str) {
    assert!(
        actual.is_finite(),
        "{label}: actual value is non-finite ({actual})"
    );
    let diff = (actual - expected).abs();
    let tol = atol + rtol * expected.abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

#[test]
fn a01_inverse_gaussian_large_lambda_erfcx_tail_parity() -> SoResult<()> {
    // Exact SciPy/80-digit reference oracles for InverseGaussian(mu = 1.0, lambda).
    let cases = [
        (
            1000.0_f64,
            0.9_f64,
            4.534_060_402_782_255e-4_f64,
            9.995_465_939_597_218e-1_f64,
            -7.698_722_497_795_585_f64,
            -4.535_088_598_774_322e-4_f64,
        ),
        (
            1000.0_f64,
            1.0_f64,
            5.063_062_555_284_609e-1_f64,
            4.936_937_444_715_391e-1_f64,
            -6.806_135_447_034_561e-1_f64,
            -7.058_399_045_054_344e-1_f64,
        ),
        (
            1000.0_f64,
            1.1_f64,
            9.987_824_514_193_928e-1_f64,
            1.217_548_580_607_209e-3_f64,
            -1.218_290_395_071_511e-3_f64,
            -6.710_915_801_867_484_f64,
        ),
        (
            1.0e6_f64,
            1.0_f64,
            5.001_994_710_902_73e-1_f64,
            4.998_005_289_097_27e-1_f64,
            -6.927_483_179_356_728e-1_f64,
            -6.935_462_023_390_938e-1_f64,
        ),
        (
            1.0e6_f64,
            1.005_f64,
            9.999_996_950_368_173e-1_f64,
            3.049_631_826_637_697e-7_f64,
            -3.049_632_291_650_504e-7_f64,
            -1.500_307_478_020_315e1_f64,
        ),
    ];

    for (lam, x, cdf_ref, sf_ref, lcdf_ref, lsf_ref) in cases {
        let ig = InverseGaussian::new(1.0, lam)?;
        let cdf = ig.cdf(x);
        let sf = ig.sf(x);
        let lcdf = ig.log_cdf(x);
        let lsf = ig.log_sf(x);
        assert_rel_close(cdf, cdf_ref, 1e-11, 1e-14, &format!("IG({lam}) cdf({x})"));
        assert_rel_close(sf, sf_ref, 1e-11, 1e-14, &format!("IG({lam}) sf({x})"));
        assert_rel_close(
            lcdf,
            lcdf_ref,
            1e-10,
            1e-13,
            &format!("IG({lam}) log_cdf({x})"),
        );
        assert_rel_close(
            lsf,
            lsf_ref,
            1e-10,
            1e-13,
            &format!("IG({lam}) log_sf({x})"),
        );
        assert_rel_close(
            cdf + sf,
            1.0,
            1e-14,
            1e-14,
            &format!("IG({lam}) cdf+sf({x})"),
        );
    }

    // Extreme lambda = 1e8 must never emit NaN or overflow exp(2*lambda/mu).
    let ig_ext = InverseGaussian::new(1.0, 1e8)?;
    let c_ext = ig_ext.cdf(1.0);
    let s_ext = ig_ext.sf(1.0);
    assert!(c_ext.is_finite() && s_ext.is_finite());
    assert_rel_close(c_ext, 0.5, 1e-3, 1e-4, "IG(1e8) median cdf");
    assert_rel_close(c_ext + s_ext, 1.0, 1e-14, 1e-14, "IG(1e8) cdf+sf");
    Ok(())
}

#[test]
fn a02_negative_binomial_and_zinb_poisson_limit_small_alpha() -> SoResult<()> {
    let nb = NegativeBinomial::from_mean_dispersion(5.0, 1e-18)?;
    let pois = Poisson::new(5.0)?;
    for k in [0_i64, 1, 3, 5, 10, 15] {
        assert_rel_close(
            nb.log_pmf(k),
            pois.log_pmf(k),
            1e-13,
            1e-13,
            &format!("NB Poisson-limit log_pmf({k})"),
        );
        assert_rel_close(
            nb.cdf(k),
            pois.cdf(k),
            1e-13,
            1e-13,
            &format!("NB Poisson-limit cdf({k})"),
        );
        assert_rel_close(
            nb.sf(k),
            pois.sf(k),
            1e-13,
            1e-13,
            &format!("NB Poisson-limit sf({k})"),
        );
    }

    // ZeroInflatedNegBin with tiny alpha = 1e-18 must match ZIP(pi = 0.25, mu = 5.0).
    let pi = 0.25_f64;
    let zinb = ZeroInflatedNegBin::from_mean_dispersion(pi, 5.0, 1e-18)?;
    let zip_p0 = pi + (1.0 - pi) * pois.pmf(0);
    assert_rel_close(
        zinb.pmf(0),
        zip_p0,
        1e-13,
        1e-13,
        "ZINB Poisson-limit pmf(0)",
    );
    for k in [1_i64, 4, 9] {
        let zip_pk = (1.0 - pi) * pois.pmf(k);
        assert_rel_close(
            zinb.pmf(k),
            zip_pk,
            1e-13,
            1e-13,
            &format!("ZINB Poisson-limit pmf({k})"),
        );
    }
    Ok(())
}

#[test]
fn a03_noncentral_t_and_f_extreme_tails_and_moments() -> SoResult<()> {
    // Noncentral t extreme upper tails (SciPy reference values).
    let nct1 = NoncentralT::new(5.0, 2.5)?;
    assert_rel_close(
        nct1.sf(250.0),
        8.869_115_628_152_044e-10,
        1e-9,
        1e-14,
        "nct_sf(5, 2.5, 250)",
    );
    let nct2 = NoncentralT::new(10.0, 3.0)?;
    assert_rel_close(
        nct2.sf(1.0e4),
        2.896_309_341_800_442e-33,
        1e-8,
        1e-40,
        "nct_sf(10, 3, 1e4)",
    );

    // Noncentral F extreme upper tail via both so_special::ncf_sf and NoncentralF::sf.
    let sf_sp = ncf_sf(1.0e6, 5.0, 10.0, 3.0);
    let ncf = NoncentralF::new(5.0, 10.0, 3.0)?;
    let sf_dist = ncf.sf(1.0e6);
    assert_rel_close(
        sf_sp,
        2.834_350_471_997_032e-27,
        1e-9,
        1e-34,
        "ncf_sf(5, 10, 3, 1e6)",
    );
    assert_rel_close(sf_dist, sf_sp, 1e-14, 0.0, "NoncentralF::sf matches ncf_sf");

    // Noncentral F moments (SciPy exact oracles + large-dof non-overflow).
    let ncf1 = NoncentralF::new(5.0, 20.0, 3.0)?;
    assert_rel_close(
        ncf1.skewness().unwrap_or(f64::NAN),
        1.965_024_260_041_14,
        1e-12,
        1e-12,
        "ncf(5,20,3) skewness",
    );
    assert_rel_close(
        ncf1.excess_kurtosis().unwrap_or(f64::NAN),
        7.680_596_368_842_975,
        1e-12,
        1e-12,
        "ncf(5,20,3) excess_kurtosis",
    );

    let ncf_big = NoncentralF::new(1.0e5, 2.0e5, 10.0)?;
    let sk_big = ncf_big.skewness().unwrap_or(f64::NAN);
    let ku_big = ncf_big.excess_kurtosis().unwrap_or(f64::NAN);
    assert!(sk_big.is_finite() && sk_big > 0.0);
    assert!(ku_big.is_finite() && ku_big > 0.0);
    Ok(())
}

#[test]
fn a04_high_shape_and_narrow_tail_moments_cancellation_free() -> SoResult<()> {
    // 1. TruncatedNormal(0, 1, 20, 21) exact 80-digit oracle.
    let tn = TruncatedNormal::new(0.0, 1.0, 20.0, 21.0)?;
    assert_rel_close(
        tn.mean().unwrap_or(f64::NAN),
        2.004_975_306_733_975e1,
        1e-13,
        1e-13,
        "TruncNormal(0,1,20,21) mean",
    );
    assert_rel_close(
        tn.variance().unwrap_or(f64::NAN),
        2.463_260_430_011e-3,
        1e-11,
        1e-13,
        "TruncNormal(0,1,20,21) variance",
    );

    // 2. Weibull(shape = 500, scale = 1) exact 80-digit oracle.
    let wb = Weibull::new(500.0, 1.0)?;
    assert_rel_close(
        wb.variance().unwrap_or(f64::NAN),
        6.545_498_297_661_829e-6,
        1e-11,
        1e-15,
        "Weibull(500, 1) variance",
    );
    assert_rel_close(
        wb.skewness().unwrap_or(f64::NAN),
        -1.127_662_705_619_004,
        1e-10,
        1e-12,
        "Weibull(500, 1) skewness",
    );
    assert_rel_close(
        wb.excess_kurtosis().unwrap_or(f64::NAN),
        2.342_769_801_525_141,
        1e-10,
        1e-12,
        "Weibull(500, 1) excess_kurtosis",
    );

    // 3. LogLogistic(shape = 500, scale = 1) exact 80-digit oracle.
    let ll = LogLogistic::new(500.0, 1.0)?;
    assert_rel_close(
        ll.variance().unwrap_or(f64::NAN),
        1.315_985_351_998_674e-5,
        1e-11,
        1e-15,
        "LogLogistic(500, 1) variance",
    );
    assert_rel_close(
        ll.skewness().unwrap_or(f64::NAN),
        1.741_295_619_642_806e-2,
        1e-10,
        1e-12,
        "LogLogistic(500, 1) skewness",
    );
    assert_rel_close(
        ll.excess_kurtosis().unwrap_or(f64::NAN),
        1.200_747_215_650_843,
        1e-10,
        1e-12,
        "LogLogistic(500, 1) excess_kurtosis",
    );

    // 4. GeneralizedGamma(a = 1, d = 200, p = 200) exact 80-digit oracle.
    let gg = GeneralizedGamma::new(1.0, 200.0, 200.0)?;
    assert_rel_close(
        gg.variance().unwrap_or(f64::NAN),
        4.059_270_896_079_906e-5,
        1e-11,
        1e-15,
        "GeneralizedGamma(1, 200, 200) variance",
    );
    assert_rel_close(
        gg.skewness().unwrap_or(f64::NAN),
        -1.110_016_569_300_912,
        1e-10,
        1e-12,
        "GeneralizedGamma(1, 200, 200) skewness",
    );
    assert_rel_close(
        gg.excess_kurtosis().unwrap_or(f64::NAN),
        2.259_145_414_645_812,
        1e-10,
        1e-12,
        "GeneralizedGamma(1, 200, 200) excess_kurtosis",
    );
    Ok(())
}

#[test]
fn a05_natural_spline_basis_extreme_domain_scale_invariance() -> SoResult<()> {
    let unit_knots = vec![0.25_f64, 0.5, 0.75];
    let unit_basis = NaturalSplineBasis::from_knots([0.0, 1.0], unit_knots.clone(), false)?;
    let xs_unit = [0.0_f64, 0.1, 0.37, 0.63, 0.9, 1.0];
    let m_unit = unit_basis.eval(&xs_unit)?;

    for span in [1.0e8_f64, 1.0e-8_f64, 1.0e30_f64] {
        let scaled_knots: Vec<f64> = unit_knots.iter().map(|&k| k * span).collect();
        let scaled_basis = NaturalSplineBasis::from_knots([0.0, span], scaled_knots, false)?;
        let xs_scaled: Vec<f64> = xs_unit.iter().map(|&x| x * span).collect();
        let m_scaled = scaled_basis.eval(&xs_scaled)?;

        assert_eq!(m_scaled.nrows(), m_unit.nrows());
        assert_eq!(m_scaled.ncols(), m_unit.ncols());
        for i in 0..m_unit.nrows() {
            for j in 0..m_unit.ncols() {
                assert_rel_close(
                    m_scaled[(i, j)],
                    m_unit[(i, j)],
                    1e-11,
                    1e-12,
                    &format!("NaturalSpline span={span:.0e} [{i},{j}]"),
                );
            }
        }
    }
    Ok(())
}

#[test]
fn a06_formula_scale_transform_noise_guard_and_micro_signal() -> SoResult<()> {
    // Rounding noise from 0.1 + 0.2 - 0.3 must be rejected as numerically constant.
    let noise_tbl = Table::from_columns([
        ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0])),
        ("x1", OwnedColumn::F64(vec![0.1, 0.2, 0.3])),
        ("x2", OwnedColumn::F64(vec![0.2, 0.1, 0.0])),
        ("x3", OwnedColumn::F64(vec![0.3, 0.3, 0.3])),
    ])?;
    let f_noise = Formula::parse("y ~ scale(x1 + x2 - x3)")?;
    let err = f_noise
        .materialize(&noise_tbl.as_view(), MissingPolicy::Raise)
        .err();
    assert!(
        matches!(err, Some(SoError::InvalidInput(_))),
        "expected InvalidInput on scale(x1 + x2 - x3) rounding noise, got {err:?}"
    );

    // Genuine 1e-30 micro-scale predictor must standardize cleanly to zero mean and unit SD.
    let micro_tbl = Table::from_columns([
        ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
        ("x", OwnedColumn::F64(vec![1e-30, 2e-30, 3e-30, 4e-30])),
    ])?;
    let f_micro = Formula::parse("y ~ scale(x)")?;
    let dm = f_micro.materialize(&micro_tbl.as_view(), MissingPolicy::Raise)?;
    let n = dm.x.nrows();
    let col: Vec<f64> = (0..n).map(|i| dm.x[(i, 1)]).collect();
    let mean = col.iter().sum::<f64>() / (n as f64);
    let sd = (col.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / ((n - 1) as f64)).sqrt();
    assert_rel_close(mean, 0.0, 0.0, 1e-14, "scale(1e-30 * x) mean");
    assert_rel_close(sd, 1.0, 1e-13, 1e-13, "scale(1e-30 * x) sd");
    Ok(())
}

#[test]
fn a07_cupac_lin_singleton_leverage_and_partial_correlation_scale_invariance() -> SoResult<()> {
    // 1. Singleton indicator control creates leverage h_ii = 1.0 -> NumericalInstability.
    let y = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let treated = vec![
        false, false, false, false, false, true, true, true, true, true,
    ];
    let mut x = Mat::<f64>::zeros(10, 2);
    for i in 0..10 {
        x[(i, 0)] = i as f64;
        x[(i, 1)] = if i == 0 { 1.0 } else { 0.0 };
    }
    let err = cupac_lin_ab_test(&y, &treated, x.as_ref(), 0.05).err();
    assert!(
        matches!(err, Some(SoError::NumericalInstability(_))),
        "expected NumericalInstability on h_ii = 1.0, got {err:?}"
    );

    // 2. partial_correlation invariant under 1e20 / 1e-20 control column rescaling.
    let mut rng = SoRng::seed(107);
    let n = 40usize;
    let z: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let w: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x_vec: Vec<f64> = (0..n)
        .map(|i| 0.8 * z[i] - 0.5 * w[i] + rng.standard_normal())
        .collect();
    let y_vec: Vec<f64> = (0..n)
        .map(|i| 0.4 * x_vec[i] + 0.6 * z[i] + 0.7 * w[i] + rng.standard_normal())
        .collect();

    let z_mat = Mat::from_fn(n, 2, |i, j| if j == 0 { z[i] } else { w[i] });
    let z_mat_sc = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            z[i] * 1.0e20
        } else {
            w[i] * 1.0e-20
        }
    });

    let base = partial_correlation(&x_vec, &y_vec, z_mat.as_ref(), Alternative::TwoSided)?;
    let scaled = partial_correlation(&x_vec, &y_vec, z_mat_sc.as_ref(), Alternative::TwoSided)?;
    assert_rel_close(
        scaled.statistic,
        base.statistic,
        1e-13,
        1e-13,
        "partial_correlation statistic",
    );
    assert_rel_close(
        scaled.p_value,
        base.p_value,
        1e-12,
        1e-13,
        "partial_correlation p_value",
    );
    Ok(())
}

#[test]
fn a08_anderson_darling_logistic_and_gumbel_scale_invariance() -> SoResult<()> {
    let mut rng = SoRng::seed(108);
    let x: Vec<f64> = (0..60).map(|_| rng.standard_normal()).collect();
    let x_scaled: Vec<f64> = x.iter().map(|&v| v * 1.0e20 + 1.0e22).collect();

    for dist in [
        AdDistribution::Logistic,
        AdDistribution::GumbelRight,
        AdDistribution::GumbelLeft,
    ] {
        let r_base = anderson_darling_test(&x, dist)?;
        let r_scaled = anderson_darling_test(&x_scaled, dist)?;
        assert_rel_close(
            r_scaled.statistic,
            r_base.statistic,
            1e-11,
            1e-12,
            &format!("AD({dist:?}) statistic"),
        );
        assert_rel_close(
            r_scaled.p_value,
            r_base.p_value,
            1e-11,
            1e-12,
            &format!("AD({dist:?}) p_value"),
        );
    }
    Ok(())
}

#[test]
fn a09_nonlinear_mle_separation_collinearity_and_fd_scale_invariance() -> SoResult<()> {
    let cfg = DiscreteConfig::default();

    // 1. Complete binary separation in GLM/Logit/Probit -> NumericalInstability.
    let n_sep = 20usize;
    let x_sep = Mat::from_fn(n_sep, 2, |i, j| if j == 0 { 1.0 } else { (i as f64) - 9.5 });
    let y_sep: Vec<f64> = (0..n_sep)
        .map(|i| if i >= 10 { 1.0 } else { 0.0 })
        .collect();

    assert!(matches!(
        GlmModel::fit(
            x_sep.as_ref(),
            &y_sep,
            &GlmConfig::new(GlmFamily::Binomial),
            None
        ),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        LogitModel::fit(x_sep.as_ref(), &y_sep, &cfg, None),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        ProbitModel::fit(x_sep.as_ref(), &y_sep, &cfg, None),
        Err(SoError::NumericalInstability(_))
    ));

    // 2. Complete separation in MultinomialLogit and OrderedModel -> NumericalInstability.
    let y_mn_sep: Vec<usize> = (0..n_sep)
        .map(|i| {
            if i < 7 {
                0
            } else if i < 14 {
                1
            } else {
                2
            }
        })
        .collect();
    assert!(matches!(
        MultinomialLogit::fit(x_sep.as_ref(), &y_mn_sep, 3, &cfg),
        Err(SoError::NumericalInstability(_))
    ));
    let x_ord_sep = Mat::from_fn(n_sep, 1, |i, _| (i as f64) - 9.5);
    assert!(matches!(
        OrderedModel::fit(x_ord_sep.as_ref(), &y_mn_sep, OrderedLink::Logit, &cfg),
        Err(SoError::NumericalInstability(_))
    ));

    // 3. Collinear design matrices -> SingularMatrix across nonlinear MLEs.
    let mut rng = SoRng::seed(109);
    let n = 60usize;
    let mut x_col = Mat::<f64>::zeros(n, 3);
    let mut y_cls = Vec::with_capacity(n);
    let mut y_beta = Vec::with_capacity(n);
    let mut y_cnt = Vec::with_capacity(n);
    let mut clusters = Vec::with_capacity(n);
    for i in 0..n {
        let u = rng.standard_normal();
        x_col[(i, 0)] = 1.0;
        x_col[(i, 1)] = u;
        x_col[(i, 2)] = 2.0 * u; // exact collinearity
        y_cls.push(i % 3);
        y_beta.push((0.3 + 0.4 * (1.0 / (1.0 + (-u).exp()))).clamp(0.05, 0.95));
        y_cnt.push(((i % 5) as f64) + if i % 7 == 0 { 0.0 } else { 1.0 });
        clusters.push(i / 6);
    }
    let x_ord_col = Mat::from_fn(n, 2, |i, j| x_col[(i, j + 1)]);
    assert!(matches!(
        MultinomialLogit::fit(x_col.as_ref(), &y_cls, 3, &cfg),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        OrderedModel::fit(x_ord_col.as_ref(), &y_cls, OrderedLink::Logit, &cfg),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        NegBinModel::fit(x_col.as_ref(), &y_cnt, &cfg),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        BetaRegModel::fit(x_col.as_ref(), &y_beta, &BetaRegConfig::default(), None),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        GeeModel::fit(
            x_col.as_ref(),
            &y_cnt,
            &clusters,
            &GeeConfig::new(GlmFamily::Poisson, WorkingCorrelation::Exchangeable)
                .with_link(GlmLink::Log),
            None,
        ),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        GlmmModel::fit(
            x_col.as_ref(),
            &y_cnt,
            &clusters,
            GlmmFamily::Poisson,
            5,
            &GlmmConfig::default(),
            None,
        ),
        Err(SoError::SingularMatrix(_))
    ));

    // 4. Predictor scaling by 1e6 in GLMM, ZeroInflated (ZIP/ZINB), and Hurdle (Poisson/NegBin).
    let n_s = 120usize;
    let scale = 1.0e6_f64;
    let mut x1 = Mat::<f64>::zeros(n_s, 2);
    let mut x1_big = Mat::<f64>::zeros(n_s, 2);
    let mut groups = Vec::with_capacity(n_s);
    let mut y_zi = Vec::with_capacity(n_s);
    let mut y_glmm = Vec::with_capacity(n_s);
    for i in 0..n_s {
        let g = i / 6;
        groups.push(g);
        let xv = rng.standard_normal();
        x1[(i, 0)] = 1.0;
        x1[(i, 1)] = xv;
        x1_big[(i, 0)] = 1.0;
        x1_big[(i, 1)] = xv * scale;

        let re = 0.4 * ((g as f64) - 9.5) / 10.0;
        let mu = (0.7 + 0.4 * xv + re).exp();
        let draw_p = Poisson::new(mu)?;
        let cnt = draw_p.sample(&mut rng) as f64;
        y_glmm.push(cnt);
        let p_zero = 1.0 / (1.0 + (0.6 - 0.5 * xv).exp());
        let is_struct_zero = rng.next_f64() < p_zero;
        // Overdispersed counts for ZINB / Hurdle NegBin.
        let extra = if rng.next_f64() < 0.25 { 3.0 } else { 0.0 };
        y_zi.push(if is_struct_zero { 0.0 } else { cnt + extra });
    }

    let glmm_cfg = GlmmConfig::default();
    let g_base = GlmmModel::fit(
        x1.as_ref(),
        &y_glmm,
        &groups,
        GlmmFamily::Poisson,
        5,
        &glmm_cfg,
        None,
    )?;
    let g_big = GlmmModel::fit(
        x1_big.as_ref(),
        &y_glmm,
        &groups,
        GlmmFamily::Poisson,
        5,
        &glmm_cfg,
        None,
    )?;
    assert_rel_close(
        g_big.log_likelihood,
        g_base.log_likelihood,
        1e-6,
        1e-6,
        "GLMM 1e6 log_likelihood",
    );
    assert_rel_close(
        g_big.beta[1] * scale,
        g_base.beta[1],
        1e-5,
        1e-6,
        "GLMM 1e6 slope",
    );
    assert_rel_close(
        g_big.std_errors[1] * scale,
        g_base.std_errors[1],
        1e-5,
        1e-6,
        "GLMM 1e6 slope SE",
    );

    for kind in [ZeroInflatedKind::Zip, ZeroInflatedKind::Zinb] {
        let z_base = ZeroInflatedModel::fit(x1.as_ref(), x1.as_ref(), &y_zi, kind, &cfg)?;
        let z_big = ZeroInflatedModel::fit(x1_big.as_ref(), x1_big.as_ref(), &y_zi, kind, &cfg)?;
        assert_rel_close(
            z_big.log_likelihood,
            z_base.log_likelihood,
            1e-6,
            1e-6,
            &format!("ZI({kind:?}) 1e6 log_likelihood"),
        );
        assert_rel_close(
            z_big.count_std_errors[1] * scale,
            z_base.count_std_errors[1],
            1e-5,
            1e-6,
            &format!("ZI({kind:?}) 1e6 count SE"),
        );
        assert_rel_close(
            z_big.inflate_std_errors[1] * scale,
            z_base.inflate_std_errors[1],
            1e-5,
            1e-6,
            &format!("ZI({kind:?}) 1e6 inflate SE"),
        );
    }

    for kind in [HurdleKind::Poisson, HurdleKind::NegBin] {
        let h_base = HurdleModel::fit(x1.as_ref(), x1.as_ref(), &y_zi, kind, &cfg)?;
        let h_big = HurdleModel::fit(x1_big.as_ref(), x1_big.as_ref(), &y_zi, kind, &cfg)?;
        assert_rel_close(
            h_big.log_likelihood,
            h_base.log_likelihood,
            1e-6,
            1e-6,
            &format!("Hurdle({kind:?}) 1e6 log_likelihood"),
        );
        assert_rel_close(
            h_big.count_std_errors[1] * scale,
            h_base.count_std_errors[1],
            1e-5,
            1e-6,
            &format!("Hurdle({kind:?}) 1e6 count SE"),
        );
    }
    Ok(())
}

#[test]
fn a10_tobit_scale_equivariance_and_micro_censoring_boundary() -> SoResult<()> {
    let mut rng = SoRng::seed(110);
    let n = 100usize;
    let mut x = Mat::<f64>::zeros(n, 2);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let xv = rng.standard_normal();
        x[(i, 0)] = 1.0;
        x[(i, 1)] = xv;
        let y_star = 0.5 + 1.2 * xv + 0.9 * rng.standard_normal();
        y.push(y_star.max(0.0));
    }

    let cfg = DiscreteConfig::default();
    let base = TobitModel::fit(x.as_ref(), &y, Some(0.0), None, &cfg)?;

    for c in [1.0e-14_f64, 1.0e12_f64] {
        let y_s: Vec<f64> = y.iter().map(|&v| v * c).collect();
        let fit = TobitModel::fit(x.as_ref(), &y_s, Some(0.0), None, &cfg)?;
        assert_eq!(fit.n_left_censored, base.n_left_censored);
        assert_eq!(fit.n_uncensored, base.n_uncensored);
        assert_rel_close(
            fit.sigma / c,
            base.sigma,
            1e-8,
            1e-10,
            &format!("Tobit(c={c:.0e}) sigma"),
        );
        for j in 0..2 {
            assert_rel_close(
                fit.coefficients[j] / c,
                base.coefficients[j],
                1e-8,
                1e-10,
                &format!("Tobit(c={c:.0e}) beta[{j}]"),
            );
            assert_rel_close(
                fit.z_values[j],
                base.z_values[j],
                1e-7,
                1e-8,
                &format!("Tobit(c={c:.0e}) z[{j}]"),
            );
        }
        assert_rel_close(
            fit.log_likelihood + (fit.n_uncensored as f64) * c.ln(),
            base.log_likelihood,
            1e-9,
            1e-8,
            &format!("Tobit(c={c:.0e}) log_likelihood"),
        );
    }
    Ok(())
}

#[test]
fn a11_wls_zero_weight_row_exclusion_and_effective_df() -> SoResult<()> {
    let mut rng = SoRng::seed(111);
    let n_act = 30usize;
    let n_zero = 50usize;
    let mut x_clean = Mat::<f64>::zeros(n_act, 2);
    let mut y_clean = Vec::with_capacity(n_act);
    let mut w_clean = Vec::with_capacity(n_act);
    for i in 0..n_act {
        let xv = (i as f64) * 0.25;
        x_clean[(i, 0)] = 1.0;
        x_clean[(i, 1)] = xv;
        y_clean.push(1.5 + 2.2 * xv + 0.3 * rng.standard_normal());
        w_clean.push(0.5 + ((i % 4) as f64));
    }

    let mut x_pad = Mat::<f64>::zeros(n_act + n_zero, 2);
    let mut y_pad = y_clean.clone();
    let mut w_pad = w_clean.clone();
    for i in 0..n_act {
        x_pad[(i, 0)] = x_clean[(i, 0)];
        x_pad[(i, 1)] = x_clean[(i, 1)];
    }
    for i in n_act..(n_act + n_zero) {
        x_pad[(i, 0)] = 1.0;
        x_pad[(i, 1)] = 999.0;
        y_pad.push(-777.0);
        w_pad.push(0.0);
    }

    let f_clean = WlsModel::fit(x_clean.as_ref(), &y_clean, &w_clean, None)?;
    let f_pad = WlsModel::fit(x_pad.as_ref(), &y_pad, &w_pad, None)?;

    assert_rel_close(f_pad.df_resid, f_clean.df_resid, 0.0, 1e-13, "WLS df_resid");
    assert_rel_close(f_pad.sigma, f_clean.sigma, 1e-13, 1e-13, "WLS sigma");
    assert_rel_close(f_pad.r_squared, f_clean.r_squared, 1e-13, 1e-13, "WLS R^2");
    assert_rel_close(
        f_pad.adj_r_squared,
        f_clean.adj_r_squared,
        1e-13,
        1e-13,
        "WLS adj R^2",
    );
    assert_rel_close(
        f_pad.f_statistic,
        f_clean.f_statistic,
        1e-13,
        1e-13,
        "WLS F-stat",
    );
    assert_rel_close(
        f_pad.log_likelihood,
        f_clean.log_likelihood,
        1e-13,
        1e-13,
        "WLS log_likelihood",
    );
    assert_rel_close(f_pad.aic, f_clean.aic, 1e-13, 1e-13, "WLS AIC");
    assert_rel_close(f_pad.bic, f_clean.bic, 1e-13, 1e-13, "WLS BIC");
    for j in 0..2 {
        assert_rel_close(
            f_pad.coefficients[j],
            f_clean.coefficients[j],
            1e-13,
            1e-13,
            &format!("WLS beta[{j}]"),
        );
        assert_rel_close(
            f_pad.std_errors[j],
            f_clean.std_errors[j],
            1e-13,
            1e-13,
            &format!("WLS se[{j}]"),
        );
    }
    for i in n_act..(n_act + n_zero) {
        assert_eq!(f_pad.hat_diag[i], 0.0);
        assert_eq!(f_pad.cooks_distance[i], 0.0);
        assert_eq!(f_pad.studentized_residuals[i], 0.0);
        assert_eq!(f_pad.dffits[i], 0.0);
    }

    // Active count n_eff = 2 <= rank = 2 must return InsufficientObservations.
    let x_small = Mat::from_fn(5, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    let y_small = [1.0, 2.0, 3.0, 4.0, 5.0];
    let w_small = [1.0, 1.0, 0.0, 0.0, 0.0];
    assert!(matches!(
        WlsModel::fit(x_small.as_ref(), &y_small, &w_small, None),
        Err(SoError::InsufficientObservations { .. })
    ));
    Ok(())
}

#[test]
fn a12_diagnostics_scale_invariance_and_constant_column_precision() -> SoResult<()> {
    let mut rng = SoRng::seed(112);
    let n = 50usize;
    let mut x = Mat::<f64>::zeros(n, 3);
    let mut y = Vec::with_capacity(n);
    let mut resid = Vec::with_capacity(n);
    for i in 0..n {
        let a = rng.standard_normal();
        let b = rng.standard_normal();
        x[(i, 0)] = 1.0;
        x[(i, 1)] = a;
        x[(i, 2)] = b;
        let eps = (1.0 + 0.5 * a.abs()) * rng.standard_normal();
        y.push(1.0 + 2.0 * a - 1.5 * b + 0.4 * a * a + eps);
        resid.push(eps);
    }

    let bp0 = breusch_pagan_test(x.as_ref(), &resid)?;
    let wh0 = white_test(x.as_ref(), &resid)?;
    let bg0 = breusch_godfrey_test(x.as_ref(), &resid, 2)?;
    let rs0 = ramsey_reset_test(x.as_ref(), &y, 3)?;

    for s in [1.0e20_f64, 1.0e-20_f64] {
        let xs = Mat::from_fn(n, 3, |i, j| if j == 0 { 1.0 } else { x[(i, j)] * s });
        let bp = breusch_pagan_test(xs.as_ref(), &resid)?;
        let wh = white_test(xs.as_ref(), &resid)?;
        let bg = breusch_godfrey_test(xs.as_ref(), &resid, 2)?;
        let rs = ramsey_reset_test(xs.as_ref(), &y, 3)?;

        assert_rel_close(
            bp.lm.statistic,
            bp0.lm.statistic,
            1e-11,
            1e-12,
            &format!("BP(s={s:.0e})"),
        );
        assert_rel_close(
            wh.lm.statistic,
            wh0.lm.statistic,
            1e-11,
            1e-12,
            &format!("White(s={s:.0e})"),
        );
        assert_rel_close(
            bg.lm.statistic,
            bg0.lm.statistic,
            1e-11,
            1e-12,
            &format!("BG(s={s:.0e})"),
        );
        assert_rel_close(
            rs.statistic,
            rs0.statistic,
            1e-11,
            1e-12,
            &format!("RESET(s={s:.0e})"),
        );
    }

    // Precision constant-column detection: x = [1.0, 1.0 + 1e-13, ...] and [1e15, 1e15 + 1.0, ...]
    // must NOT be falsely classified as constant columns by white_test or OlsModel.
    let x_tiny_var = Mat::from_fn(4, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            1.0 + (i as f64) * 1.0e-13
        }
    });
    let y_lin = [2.0, 4.0, 6.0, 8.0];
    let fit_tiny = OlsModel::fit(x_tiny_var.as_ref(), &y_lin, None)?;
    // 1.0 + 1e-13*i has ~450 ULPs of separation (~2.6 digits in x), so R^2 matches exact rounded-x OLS (~0.999995+).
    assert!(
        fit_tiny.r_squared > 0.9999,
        "OLS on [1, 1+1e-13*i] must preserve near-unit R^2, got {}",
        fit_tiny.r_squared
    );
    // Single-column [1.0 + 1e-13*i] without an intercept must NOT be misclassified as constant.
    let x_tiny_only = Mat::from_fn(8, 1, |i, _| 1.0 + (i as f64) * 1.0e-13);
    let r_tiny = [0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.15, -0.15];
    assert!(white_test(x_tiny_only.as_ref(), &r_tiny).is_ok());

    // Single-column [1e15, 1e15 + 1, ..., 1e15 + 7] must NOT be misclassified as constant
    // by white_test (which centers before squaring) or no-intercept OlsModel::fit.
    let x_huge_only = Mat::from_fn(8, 1, |i, _| 1.0e15 + (i as f64));
    assert!(white_test(x_huge_only.as_ref(), &r_tiny).is_ok());
    let y_huge = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0];
    let fit_huge_noint = OlsModel::fit(x_huge_only.as_ref(), &y_huge, None)?;
    // Uncentered R^2 for y = 2*(i+1) regressed on ~1e15 constant-like column without intercept
    // equals (sum y)^2 / (n * sum y^2) = 72^2 / (8 * 816) = 5184 / 6528 = 0.7941176470588235
    // (NOT centered R^2 = 0.0 that a false has_intercept = true would produce).
    assert_rel_close(
        fit_huge_noint.r_squared,
        5184.0 / 6528.0,
        1e-8,
        1e-8,
        "OLS no-intercept 1e15+i uncentered R^2",
    );
    Ok(())
}

#[test]
fn a13_lowess_and_kernel_reg_shift_and_scale_invariance() -> SoResult<()> {
    // Use exact integer timestamps so x + 1e12 is 0-ULP exact in binary64 (< 2^53).
    let n = 40usize;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let y: Vec<f64> = x.iter().map(|&xi| (0.12 * xi).sin() + 0.025 * xi).collect();

    // 1. LOWESS degree 1 and degree 2 shifted by +1e12.
    let x_shift: Vec<f64> = x.iter().map(|&v| v + 1.0e12).collect();
    for deg in [1usize, 2usize] {
        let l_base = lowess(&x, &y, 0.4, 2, deg)?;
        let l_shift = lowess(&x_shift, &y, 0.4, 2, deg)?;
        for i in 0..n {
            assert_rel_close(
                l_shift.fitted[i],
                l_base.fitted[i],
                1e-12,
                1e-12,
                &format!("LOWESS(deg={deg}) shifted [{i}]"),
            );
        }
    }

    // 2. KernelReg LocalLinear on (x * 1e12 + 1e15, y) matches (x, y).
    // Use exact power-of-two scale/shift so input differences have zero representation rounding.
    let x_aff: Vec<f64> = x.iter().map(|&v| v * 1.0e12 + 1.0e15).collect();
    let k_base = KernelReg::fit(
        &x,
        &y,
        KernelRegKind::LocalLinear,
        SmoothKernel::Gaussian,
        Some(4.0),
    )?;
    let k_aff = KernelReg::fit(
        &x_aff,
        &y,
        KernelRegKind::LocalLinear,
        SmoothKernel::Gaussian,
        Some(4.0 * 1.0e12),
    )?;
    for i in 0..n {
        assert_rel_close(
            k_aff.fitted[i],
            k_base.fitted[i],
            1e-12,
            1e-12,
            &format!("KernelReg LocalLinear affine [{i}]"),
        );
    }
    Ok(())
}

#[test]
fn a14_cr2_wild_bootstrap_ols_estimate_and_rls_equilibrated_qr() -> SoResult<()> {
    let mut rng = SoRng::seed(114);
    let n = 40usize;
    let p = 3usize;
    let s1 = 1.0e12_f64;
    let s2 = 1.0e-12_f64;
    let scales = [1.0_f64, s1, s2];

    let mut x = Mat::<f64>::zeros(n, p);
    let mut x_sc = Mat::<f64>::zeros(n, p);
    let mut y = Vec::with_capacity(n);
    let mut clusters = Vec::with_capacity(n);
    for i in 0..n {
        let a = rng.standard_normal();
        let b = rng.standard_normal();
        x[(i, 0)] = 1.0;
        x[(i, 1)] = a;
        x[(i, 2)] = b;
        x_sc[(i, 0)] = 1.0;
        x_sc[(i, 1)] = a * s1;
        x_sc[(i, 2)] = b * s2;
        y.push(1.0 + 2.0 * a - 1.5 * b + 0.5 * rng.standard_normal());
        clusters.push(i / 4);
    }

    // 1. CR2 covariance & Satterthwaite df.
    let ols = OlsModel::fit(x.as_ref(), &y, None)?;
    let cr2_base = compute_cr2_vcov(x.as_ref(), &ols.residuals, &clusters, None)?;
    let cr2_sc = compute_cr2_vcov(x_sc.as_ref(), &ols.residuals, &clusters, None)?;
    for j in 0..p {
        assert_rel_close(
            cr2_sc.std_errors[j] * scales[j],
            cr2_base.std_errors[j],
            1e-11,
            1e-12,
            &format!("CR2 se[{j}]"),
        );
        assert_rel_close(
            cr2_sc.satterthwaite_df[j],
            cr2_base.satterthwaite_df[j],
            1e-11,
            1e-12,
            &format!("CR2 df[{j}]"),
        );
    }

    // 2. Wild cluster bootstrap.
    let wb_cfg = WildBootstrapConfig {
        n_boot: 199,
        seed: 2026,
        ..WildBootstrapConfig::default()
    };
    let wb_base =
        wild_cluster_bootstrap(x.as_ref(), &y, &clusters, &[0.0, 1.0, 0.0], 0.0, &wb_cfg)?;
    let wb_sc =
        wild_cluster_bootstrap(x_sc.as_ref(), &y, &clusters, &[0.0, s1, 0.0], 0.0, &wb_cfg)?;
    assert_rel_close(
        wb_sc.estimate,
        wb_base.estimate,
        1e-11,
        1e-12,
        "WCB estimate",
    );
    assert_rel_close(
        wb_sc.t_observed,
        wb_base.t_observed,
        1e-11,
        1e-12,
        "WCB t_observed",
    );
    assert_rel_close(wb_sc.p_value, wb_base.p_value, 1e-12, 1e-12, "WCB p_value");

    // 3. OlsModel::estimate (n = 10 < 4 * p = 12 forces QR fallback path).
    let n_sm = 10usize;
    let unit_ids: Vec<i64> = (0..(n_sm as i64)).collect();
    let sample_sm = Sample::new(&unit_ids, None)?;
    let rows_sm = sample_sm.rows();
    let x_sm = Mat::from_fn(n_sm, p, |i, j| x[(i, j)]);
    let x_sm_sc = Mat::from_fn(n_sm, p, |i, j| x_sc[(i, j)]);
    let y_sm = &y[..n_sm];
    let est_base = OlsModel::estimate(&rows_sm, x_sm.as_ref(), y_sm, 1)?;
    let est_sc = OlsModel::estimate(&rows_sm, x_sm_sc.as_ref(), y_sm, 1)?;
    let req_hc0 = InferenceRequest::from_vcov_kind(VcovKind::HC0)?;
    let inf_base = est_base.infer(&req_hc0)?;
    let inf_sc = est_sc.infer(&req_hc0)?;
    assert_rel_close(
        est_sc.value() * s1,
        est_base.value(),
        1e-11,
        1e-12,
        "OlsModel::estimate QR point",
    );
    assert_rel_close(
        inf_sc.std_error.unwrap_or(f64::NAN) * s1,
        inf_base.std_error.unwrap_or(f64::NAN),
        1e-11,
        1e-12,
        "OlsModel::estimate QR se",
    );

    // 4. RestrictedLsModel::fit: constraint beta_1 + beta_2 = 0.5 (rescaled: s1*b1_s + s2*b2_s = 0.5).
    let r_base = Mat::from_fn(1, p, |_, j| if j == 0 { 0.0 } else { 1.0 });
    let r_sc = Mat::from_fn(1, p, |_, j| if j == 0 { 0.0 } else { scales[j] });
    let rls_base = RestrictedLsModel::fit(x.as_ref(), &y, r_base.as_ref(), &[0.5])?;
    let rls_sc = RestrictedLsModel::fit(x_sc.as_ref(), &y, r_sc.as_ref(), &[0.5])?;
    for j in 0..p {
        assert_rel_close(
            rls_sc.coefficients[j] * scales[j],
            rls_base.coefficients[j],
            1e-11,
            1e-12,
            &format!("RLS beta[{j}]"),
        );
        assert_rel_close(
            rls_sc.std_errors[j] * scales[j],
            rls_base.std_errors[j],
            1e-11,
            1e-12,
            &format!("RLS se[{j}]"),
        );
    }
    Ok(())
}

#[test]
fn a15_lmm_high_icc_scale_invariance_and_glsar_ar2_stationarity() -> SoResult<()> {
    // 1. LmmModel::fit with extreme ICC (sigma_u0 = 1e4, sigma_e = 1.0) and scaled X, Z (1e10).
    let mut rng = SoRng::seed(115);
    let n_groups = 20usize;
    let per_g = 10usize;
    let n = n_groups * per_g;
    let mut x = Mat::<f64>::zeros(n, 2);
    let mut z = Mat::<f64>::zeros(n, 1);
    let mut y = Vec::with_capacity(n);
    let mut groups = Vec::with_capacity(n);

    for g in 0..n_groups {
        let u_g = 1.0e4 * rng.standard_normal();
        for k in 0..per_g {
            let i = g * per_g + k;
            let xv = rng.standard_normal();
            x[(i, 0)] = 1.0;
            x[(i, 1)] = xv;
            z[(i, 0)] = 1.0;
            y.push(5.0 + 2.5 * xv + u_g + rng.standard_normal());
            groups.push(g);
        }
    }

    let cfg = LmmConfig::default();
    let fit_base = LmmModel::fit(x.as_ref(), &y, z.as_ref(), &groups, &cfg, None)?;
    assert_rel_close(fit_base.beta[1], 2.5, 0.05, 0.05, "LMM high-ICC slope");
    assert!(
        (fit_base.sigma2 - 1.0).abs() < 0.35,
        "LMM high-ICC sigma2 should recover ~1.0 without cancellation, got {}",
        fit_base.sigma2
    );
    let sd_u = fit_base.random_cov[(0, 0)].sqrt();
    assert!(
        sd_u > 3000.0 && sd_u < 25000.0,
        "LMM high-ICC random-intercept SD should recover ~1e4 (not capped at 480), got {sd_u}"
    );

    let sc = 1.0e10_f64;
    let x_sc = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x[(i, j)] * sc });
    let z_sc = Mat::from_fn(n, 1, |i, _| z[(i, 0)] * sc);
    let fit_sc = LmmModel::fit(x_sc.as_ref(), &y, z_sc.as_ref(), &groups, &cfg, None)?;
    assert_rel_close(
        fit_sc.beta[1] * sc,
        fit_base.beta[1],
        1e-6,
        1e-8,
        "LMM scaled slope",
    );
    assert_rel_close(
        fit_sc.sigma2,
        fit_base.sigma2,
        1e-6,
        1e-8,
        "LMM scaled sigma2",
    );
    assert_rel_close(
        fit_sc.random_cov[(0, 0)] * sc * sc,
        fit_base.random_cov[(0, 0)],
        1e-6,
        1e-2,
        "LMM scaled random_cov",
    );

    // 2. GlsarModel::fit with rho_order = 2 on near-unit-root AR(2) errors stays stationary.
    let n_ts = 120usize;
    let mut e = vec![0.0_f64; n_ts];
    for t in 2..n_ts {
        e[t] = 1.3 * e[t - 1] - 0.35 * e[t - 2] + rng.standard_normal();
    }
    let x_ts = Mat::from_fn(n_ts, 2, |t, j| {
        if j == 0 {
            1.0
        } else {
            ((t as f64) * 0.1).sin()
        }
    });
    let y_ts: Vec<f64> = (0..n_ts).map(|t| 1.0 + 3.0 * x_ts[(t, 1)] + e[t]).collect();
    let gls = GlsarModel::fit(x_ts.as_ref(), &y_ts, 2, 50, 1e-8)?;
    let (r1, r2) = (gls.rho[0], gls.rho[1]);
    assert!(r1.is_finite() && r2.is_finite());
    assert!(
        r2.abs() < 1.0 && r1 + r2 < 1.0 && r2 - r1 < 1.0,
        "GLSAR AR(2) rho = [{r1}, {r2}] left stationary triangle"
    );
    assert!(gls.fit.coefficients.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn a16_frank_copula_extreme_theta_80digit_oracle_parity() -> SoResult<()> {
    let cases = [
        (
            100.0_f64,
            0.5_f64,
            0.5_f64,
            4.930_685_281_944_006e-1_f64,
            3.218_875_824_868_201_f64,
            0.5_f64,
        ),
        (
            100.0_f64,
            0.2_f64,
            0.8_f64,
            0.2_f64,
            -5.539_482_981_401_191e1_f64,
            8.756_510_744_648_007e-27_f64,
        ),
        (
            -100.0_f64,
            0.5_f64,
            0.5_f64,
            6.931_471_805_599_453e-3_f64,
            3.218_875_824_868_201_f64,
            0.5_f64,
        ),
        (
            -100.0_f64,
            0.2_f64,
            0.8_f64,
            6.931_471_795_293_685e-3_f64,
            3.218_875_826_929_354_f64,
            4.999_999_994_847_116e-1_f64,
        ),
    ];

    for (theta, u, v, cdf_ref, lpdf_ref, h_ref) in cases {
        let cop = BivariateCopula::Frank { theta };
        let cdf = cop.cdf(u, v)?;
        let lpdf = cop.log_pdf(u, v)?;
        let h = cop.h_func(u, v)?;
        let u_rec = cop.h_inv(h, v)?;

        assert_rel_close(
            cdf,
            cdf_ref,
            1e-13,
            1e-15,
            &format!("Frank({theta}) cdf({u},{v})"),
        );
        assert_rel_close(
            lpdf,
            lpdf_ref,
            1e-13,
            1e-13,
            &format!("Frank({theta}) log_pdf({u},{v})"),
        );
        assert_rel_close(
            h,
            h_ref,
            1e-13,
            1e-35,
            &format!("Frank({theta}) h({u}|{v})"),
        );
        assert_rel_close(
            u_rec,
            u,
            1e-13,
            1e-13,
            &format!("Frank({theta}) h_inv(h({u}|{v})|{v})"),
        );
    }
    Ok(())
}

#[test]
fn a17_graphical_lasso_power2_scale_equivariance() -> SoResult<()> {
    let s = Mat::from_fn(4, 4, |i, j| match (i, j) {
        (0, 0) | (1, 1) | (2, 2) | (3, 3) => 1.5,
        (0, 1) | (1, 0) => 0.65,
        (1, 2) | (2, 1) => 0.45,
        (2, 3) | (3, 2) => -0.55,
        _ => 0.05,
    });
    let alpha = 0.15_f64;
    let base = graphical_lasso(s.as_ref(), alpha, 1e-10, 500)?;

    for c in [1.0e-10_f64, 1.0e10_f64] {
        let s_c = Mat::from_fn(4, 4, |i, j| s[(i, j)] * c);
        let res = graphical_lasso(s_c.as_ref(), alpha * c, 1e-10, 500)?;
        assert!(res.converged);
        for i in 0..4 {
            for j in 0..4 {
                assert_rel_close(
                    res.covariance[(i, j)] / c,
                    base.covariance[(i, j)],
                    1e-11,
                    1e-12,
                    &format!("GLasso(c={c:.0e}) W[{i},{j}]"),
                );
                assert_rel_close(
                    res.precision[(i, j)] * c,
                    base.precision[(i, j)],
                    1e-11,
                    1e-12,
                    &format!("GLasso(c={c:.0e}) Theta[{i},{j}]"),
                );
            }
        }
    }
    Ok(())
}

#[test]
fn a18_sem_identification_scale_invariance_manova_and_cca_no_nan() -> SoResult<()> {
    let mut rng = SoRng::seed(118);

    // 1. Under-identified 2-indicator CFA (t = 4 > p* = 3) -> SingularMatrix.
    let spec_under = SemModelSpec::parse("f =~ x1 + x2")?;
    let data_2 = Mat::from_fn(50, 2, |_, _| rng.standard_normal());
    let err_under = SemModel::fit(
        &spec_under,
        data_2.as_ref(),
        &["x1", "x2"],
        &SemConfig::default(),
    )
    .err();
    assert!(
        matches!(err_under, Some(SoError::SingularMatrix(_))),
        "expected SingularMatrix on under-identified 2-indicator CFA, got {err_under:?}"
    );

    // 2. SemModel scale invariance under data * 1e-5 and data * 1e5.
    let spec_cfa = SemModelSpec::parse("f =~ x1 + x2 + x3 + x4")?;
    let n_sem = 200usize;
    let mut data_sem = Mat::<f64>::zeros(n_sem, 4);
    for i in 0..n_sem {
        let f = rng.standard_normal();
        data_sem[(i, 0)] = 1.0 * f + 0.5 * rng.standard_normal();
        data_sem[(i, 1)] = 0.85 * f + 0.5 * rng.standard_normal();
        data_sem[(i, 2)] = 1.15 * f + 0.5 * rng.standard_normal();
        data_sem[(i, 3)] = 0.70 * f + 0.5 * rng.standard_normal();
    }
    let cols = ["x1", "x2", "x3", "x4"];
    let sem_cfg = SemConfig::default();
    let sem_base = SemModel::fit(&spec_cfa, data_sem.as_ref(), &cols, &sem_cfg)?;

    for c in [1.0e-5_f64, 1.0e5_f64] {
        let data_c = Mat::from_fn(n_sem, 4, |i, j| data_sem[(i, j)] * c);
        let sem_c = SemModel::fit(&spec_cfa, data_c.as_ref(), &cols, &sem_cfg)?;
        assert_rel_close(
            sem_c.fit_indices.chi2,
            sem_base.fit_indices.chi2,
            1e-6,
            1e-6,
            &format!("SEM(c={c:.0e}) chi2"),
        );
        for (p_c, p_b) in sem_c.params.iter().zip(sem_base.params.iter()) {
            if p_b.free {
                assert_rel_close(
                    p_c.z_value,
                    p_b.z_value,
                    1e-5,
                    1e-5,
                    &format!("SEM(c={c:.0e}) z({} {:?} {})", p_b.lhs, p_b.op, p_b.rhs),
                );
            }
        }
    }

    // 3. MANOVA with N = 5, g = 3, p = 2 and full-rank E (hl_df2 == 0) -> InsufficientObservations (never NaN).
    let y_man_rows = [
        [1.0_f64, 0.2_f64],
        [2.5, 0.5],
        [0.4, 3.1],
        [0.9, 1.2],
        [4.0, 4.0],
    ];
    let y_man = Mat::from_fn(5, 2, |i, j| y_man_rows[i][j]);
    let g_man = [0usize, 0, 1, 1, 2];
    let err_man = manova(y_man.as_ref(), &g_man).err();
    assert!(
        matches!(err_man, Some(SoError::InsufficientObservations { .. })),
        "expected InsufficientObservations on N=5, g=3, p=2 MANOVA, got {err_man:?}"
    );

    // 4. CCA: regularized small-n returns finite non-NaN Wilks tests; unregularized rank-deficient -> SingularMatrix.
    let x_cca = Mat::from_fn(6, 5, |_, _| rng.standard_normal());
    let y_cca = Mat::from_fn(6, 5, |_, _| rng.standard_normal());
    let rcca = Cca::fit(x_cca.as_ref(), y_cca.as_ref(), 3, 0.2, 0.2)?;
    for wt in &rcca.wilks_tests {
        assert!(
            wt.f_stat.is_finite() || wt.f_stat == f64::INFINITY,
            "regularized CCA Wilks stat is NaN"
        );
        assert!(
            wt.p_value.is_finite() && (0.0..=1.0).contains(&wt.p_value),
            "regularized CCA p-value out of [0, 1]: {}",
            wt.p_value
        );
    }
    let x_rank_def = Mat::from_fn(4, 5, |_, _| rng.standard_normal());
    let y_rank_def = Mat::from_fn(4, 5, |_, _| rng.standard_normal());
    assert!(matches!(
        Cca::fit(x_rank_def.as_ref(), y_rank_def.as_ref(), 2, 0.0, 0.0),
        Err(SoError::SingularMatrix(_))
    ));
    Ok(())
}

// ============================================================================
// Phase C Round 1 Audit Regressions (F1–F7)
// ============================================================================

#[test]
fn f1_zero_weight_rows_and_dead_clusters_exact_invariance() -> SoResult<()> {
    // 1. WlsModel: 8 active rows (4 clusters) + 4 appended zero-weight rows (2 dead clusters).
    let x_vals = [
        -1.5_f64, -1.0, -0.5, -0.1, 0.2, 0.7, 1.1, 1.6, 5.0, -4.0, 3.5, -2.5,
    ];
    let y_vals = [
        -0.4_f64, 0.2, 0.6, 1.3, 1.1, 2.5, 2.7, 3.8, 99.0, -88.0, 44.0, -33.0,
    ];
    let w_pad = [
        1.5_f64, 0.7, 2.3, 1.1, 0.9, 1.8, 0.5, 2.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let cl_pad = [0usize, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5];

    let x_pad = Mat::from_fn(12, 2, |i, j| if j == 0 { 1.0 } else { x_vals[i] });
    let x_act = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { x_vals[i] });

    let fit_pad = WlsModel::fit(x_pad.as_ref(), &y_vals, &w_pad, None)?;
    let fit_act = WlsModel::fit(x_act.as_ref(), &y_vals[..8], &w_pad[..8], None)?;

    for kind in [
        VcovKind::Homoskedastic,
        VcovKind::HC0,
        VcovKind::HC1,
        VcovKind::HC2,
        VcovKind::HC3,
        VcovKind::HC4,
    ] {
        let vp = fit_pad.with_vcov(x_pad.as_ref(), &VcovRequest::new(kind, 0.0))?;
        let va = fit_act.with_vcov(x_act.as_ref(), &VcovRequest::new(kind, 0.0))?;
        for j in 0..2 {
            assert_rel_close(
                vp.std_errors[j],
                va.std_errors[j],
                1e-12,
                1e-12,
                &format!("WLS {kind:?} SE[{j}]"),
            );
        }
    }

    // One-way Clustered with 2 dead all-zero clusters.
    let cl_kind = VcovKind::Clustered {
        groups: 1,
        small_sample_correction: true,
    };
    let cl_req_pad = VcovRequest::new(cl_kind, 0.0).with_cluster(ClusterSpec::OneWay(&cl_pad));
    let cl_req_act = VcovRequest::new(cl_kind, 0.0).with_cluster(ClusterSpec::OneWay(&cl_pad[..8]));
    let v_cl_pad = fit_pad.with_vcov(x_pad.as_ref(), &cl_req_pad)?;
    let v_cl_act = fit_act.with_vcov(x_act.as_ref(), &cl_req_act)?;
    for j in 0..2 {
        assert_rel_close(
            v_cl_pad.std_errors[j],
            v_cl_act.std_errors[j],
            1e-12,
            1e-12,
            &format!("WLS Clustered SE[{j}]"),
        );
    }

    // CR2 covariance & Satterthwaite df with 2 dead all-zero clusters.
    let cr2_pad = compute_cr2_vcov(x_pad.as_ref(), &fit_pad.residuals, &cl_pad, Some(&w_pad))?;
    let cr2_act = compute_cr2_vcov(
        x_act.as_ref(),
        &fit_act.residuals,
        &cl_pad[..8],
        Some(&w_pad[..8]),
    )?;
    for j in 0..2 {
        assert_rel_close(
            cr2_pad.std_errors[j],
            cr2_act.std_errors[j],
            1e-12,
            1e-12,
            &format!("CR2 zero-weight SE[{j}]"),
        );
        assert_rel_close(
            cr2_pad.satterthwaite_df[j],
            cr2_act.satterthwaite_df[j],
            1e-12,
            1e-12,
            &format!("CR2 zero-weight df[{j}]"),
        );
    }

    // 2. GlmModel(QuasiPoisson) with zero prior_weights & dead clusters.
    let xg_vals = [
        -1.2_f64, -0.9, -0.6, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.4, 2.0, -2.0, 3.0, -3.0,
    ];
    let yg_vals = [
        1.0_f64, 2.0, 1.0, 3.0, 2.0, 4.0, 5.0, 3.0, 6.0, 8.0, 7.0, 11.0, 50.0, 0.0, 40.0, 0.0,
    ];
    let wg_pad = [
        1.0_f64, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let clg_pad = vec![0usize, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5];
    let clg_act = clg_pad[..12].to_vec();
    let xg_pad = Mat::from_fn(16, 2, |i, j| if j == 0 { 1.0 } else { xg_vals[i] });
    let xg_act = Mat::from_fn(12, 2, |i, j| if j == 0 { 1.0 } else { xg_vals[i] });

    for kind in [
        VcovKind::Homoskedastic,
        VcovKind::HC1,
        VcovKind::HC4,
        cl_kind,
    ] {
        let mut cfg_pad = GlmConfig::new(GlmFamily::QuasiPoisson);
        cfg_pad.vcov_kind = kind;
        cfg_pad.prior_weights = Some(wg_pad.to_vec());
        let mut cfg_act = GlmConfig::new(GlmFamily::QuasiPoisson);
        cfg_act.vcov_kind = kind;
        cfg_act.prior_weights = Some(wg_pad[..12].to_vec());
        if kind == cl_kind {
            cfg_pad.clusters = Some(vec![clg_pad.clone()]);
            cfg_act.clusters = Some(vec![clg_act.clone()]);
        }
        let g_pad = GlmModel::fit(xg_pad.as_ref(), &yg_vals, &cfg_pad, None)?;
        let g_act = GlmModel::fit(xg_act.as_ref(), &yg_vals[..12], &cfg_act, None)?;
        assert_rel_close(g_pad.df_resid, 10.0, 0.0, 1e-12, "QuasiPoisson df_resid");
        assert_rel_close(
            g_pad.df_resid,
            g_act.df_resid,
            0.0,
            1e-12,
            "QuasiPoisson df match",
        );
        assert_rel_close(g_pad.scale, g_act.scale, 1e-12, 1e-12, "QuasiPoisson scale");
        assert_rel_close(g_pad.bic, g_act.bic, 1e-12, 1e-12, "QuasiPoisson BIC");
        for j in 0..2 {
            assert_rel_close(
                g_pad.std_errors[j],
                g_act.std_errors[j],
                1e-12,
                1e-12,
                &format!("QuasiPoisson {kind:?} SE[{j}]"),
            );
        }
    }
    Ok(())
}

#[test]
fn f2_sem_heterogeneous_indicator_scales_and_uls_unscaling() -> SoResult<()> {
    let mut rng = SoRng::seed(202);
    let spec = SemModelSpec::parse("f =~ x1 + x2 + x3 + x4")?;
    let cols = ["x1", "x2", "x3", "x4"];
    let n = 250usize;
    let mut x_base = Mat::<f64>::zeros(n, 4);
    for i in 0..n {
        let f = rng.standard_normal();
        x_base[(i, 0)] = 1.0 * f + 0.55 * rng.standard_normal();
        x_base[(i, 1)] = 0.85 * f + 0.50 * rng.standard_normal();
        x_base[(i, 2)] = 1.15 * f + 0.45 * rng.standard_normal();
        x_base[(i, 3)] = 0.75 * f + 0.60 * rng.standard_normal();
    }

    // 1. Heterogeneous indicator scales [1e8, 1.0, 1e-4, 1.0] across Ml, Gls, Dwls (se = Robust).
    let het_scales = [1.0e8_f64, 1.0, 1.0e-4, 1.0];
    let x_het = Mat::from_fn(n, 4, |i, j| x_base[(i, j)] * het_scales[j]);
    let expected_ll_shift = -(n as f64) * het_scales.iter().map(|&s| s.ln()).sum::<f64>();

    for est in [SemEstimator::Ml, SemEstimator::Gls, SemEstimator::Dwls] {
        let cfg = SemConfig {
            estimator: est,
            se_kind: SemSeKind::Robust,
            ..SemConfig::default()
        };
        let fit_b = SemModel::fit(&spec, x_base.as_ref(), &cols, &cfg)?;
        let fit_h = SemModel::fit(&spec, x_het.as_ref(), &cols, &cfg)?;

        assert_rel_close(
            fit_h.fit_indices.chi2,
            fit_b.fit_indices.chi2,
            1e-7,
            1e-7,
            &format!("SEM({est:?}) het chi2"),
        );
        assert_rel_close(
            fit_h.fit_indices.cfi,
            fit_b.fit_indices.cfi,
            1e-7,
            1e-7,
            &format!("SEM({est:?}) het cfi"),
        );
        assert_rel_close(
            fit_h.fit_indices.rmsea,
            fit_b.fit_indices.rmsea,
            1e-7,
            1e-7,
            &format!("SEM({est:?}) het rmsea"),
        );
        assert_rel_close(
            fit_h.fit_indices.srmr,
            fit_b.fit_indices.srmr,
            1e-7,
            1e-7,
            &format!("SEM({est:?}) het srmr"),
        );
        assert_rel_close(
            fit_h.fit_indices.sb_chi2.unwrap(),
            fit_b.fit_indices.sb_chi2.unwrap(),
            1e-7,
            1e-7,
            &format!("SEM({est:?}) het sb_chi2"),
        );
        assert_rel_close(
            fit_h.fit_indices.log_likelihood,
            fit_b.fit_indices.log_likelihood + expected_ll_shift,
            1e-7,
            1e-5,
            &format!("SEM({est:?}) het log_likelihood"),
        );
        for (ph, pb) in fit_h.params.iter().zip(fit_b.params.iter()) {
            assert_rel_close(
                ph.std_all,
                pb.std_all,
                1e-7,
                1e-7,
                &format!(
                    "SEM({est:?}) het std_all({} {:?} {})",
                    pb.lhs, pb.op, pb.rhs
                ),
            );
            if pb.free {
                assert_rel_close(
                    ph.z_value,
                    pb.z_value,
                    1e-7,
                    1e-7,
                    &format!("SEM({est:?}) het z({} {:?} {})", pb.lhs, pb.op, pb.rhs),
                );
            }
        }
    }

    // 2. SemEstimator::Uls on X * 10.0 and X * 1e4 across Robust, Expected, Observed SEs.
    let cfg_uls_rob = SemConfig {
        estimator: SemEstimator::Uls,
        se_kind: SemSeKind::Robust,
        ..SemConfig::default()
    };
    let uls_rob_b = SemModel::fit(&spec, x_base.as_ref(), &cols, &cfg_uls_rob)?;
    for c in [10.0_f64, 1.0e4_f64] {
        let x_c = Mat::from_fn(n, 4, |i, j| x_base[(i, j)] * c);
        let uls_rob_c = SemModel::fit(&spec, x_c.as_ref(), &cols, &cfg_uls_rob)?;
        assert_rel_close(
            uls_rob_c.fit_indices.sb_chi2.unwrap(),
            uls_rob_b.fit_indices.sb_chi2.unwrap(),
            1e-8,
            1e-8,
            &format!("ULS(c={c:.0e}) sb_chi2"),
        );
        assert_rel_close(
            uls_rob_c.fit_indices.sb_p_value.unwrap(),
            uls_rob_b.fit_indices.sb_p_value.unwrap(),
            1e-8,
            1e-8,
            &format!("ULS(c={c:.0e}) sb_p_value"),
        );
        assert_rel_close(
            uls_rob_c.fit_indices.chi2 / c.powi(4),
            uls_rob_b.fit_indices.chi2,
            1e-8,
            1e-8,
            &format!("ULS(c={c:.0e}) chi2/c^4"),
        );
        assert_rel_close(
            uls_rob_c.fit_indices.sb_scaling_factor.unwrap() / c.powi(4),
            uls_rob_b.fit_indices.sb_scaling_factor.unwrap(),
            1e-8,
            1e-8,
            &format!("ULS(c={c:.0e}) c_sb/c^4"),
        );
        for (pc, pb) in uls_rob_c.params.iter().zip(uls_rob_b.params.iter()) {
            if pb.free {
                assert_rel_close(
                    pc.z_value,
                    pb.z_value,
                    1e-8,
                    1e-8,
                    &format!("ULS Robust(c={c:.0e}) z"),
                );
            }
        }
    }

    // Uls Expected & Observed match exact un-equilibrated ULS scaling (z(c*X) = c^2 * z(X),
    // zero discontinuous power-of-two jump across d_obs thresholds).
    for se_kind in [SemSeKind::Expected, SemSeKind::Observed] {
        let cfg = SemConfig {
            estimator: SemEstimator::Uls,
            se_kind,
            ..SemConfig::default()
        };
        let uls_b = SemModel::fit(&spec, x_base.as_ref(), &cols, &cfg)?;
        for c in [10.0_f64, 1.0e4_f64] {
            let x_c = Mat::from_fn(n, 4, |i, j| x_base[(i, j)] * c);
            let uls_c = SemModel::fit(&spec, x_c.as_ref(), &cols, &cfg)?;
            for (pc, pb) in uls_c.params.iter().zip(uls_b.params.iter()) {
                if pb.free {
                    assert_rel_close(
                        pc.z_value / (c * c),
                        pb.z_value,
                        1e-6,
                        1e-6,
                        &format!("ULS {se_kind:?}(c={c:.0e}) z/c^2"),
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn f3_underdispersed_nb2_zinb_and_hurdle_reject_boundary_cleanly() -> SoResult<()> {
    // Strictly underdispersed count dataset (Var(y|x) << E[y|x]) where true NB2 MLE hits alpha -> 0+.
    let n = 80usize;
    let mut x = Mat::<f64>::zeros(n, 2);
    let mut z = Mat::<f64>::zeros(n, 1);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let xi = ((i as f64) - 39.5) / 20.0;
        x[(i, 0)] = 1.0;
        x[(i, 1)] = xi;
        z[(i, 0)] = 1.0;
        // Interior structural zeros (~25% spread evenly across x so gamma is strictly identified)
        // paired with strictly underdispersed positive counts (Var(y+|x) << E[y+|x]) so alpha -> 0+.
        let yi = if i % 4 == 0 {
            0.0
        } else if i < 28 {
            2.0
        } else if i < 56 {
            3.0
        } else {
            4.0
        };
        y.push(yi);
    }

    let cfg = DiscreteConfig::default();

    // Pure underdispersed positive counts for NegBinModel (no zero inflation).
    let y_nb: Vec<f64> = (0..n)
        .map(|i| {
            if i < 20 {
                1.0
            } else if i < 45 {
                2.0
            } else if i < 65 {
                3.0
            } else {
                4.0
            }
        })
        .collect();
    let err_nb = NegBinModel::fit(x.as_ref(), &y_nb, &cfg).err();
    assert!(
        matches!(err_nb, Some(SoError::NumericalInstability(_))),
        "expected NumericalInstability for boundary-Poisson NegBinModel, got {err_nb:?}"
    );

    let err_zinb =
        ZeroInflatedModel::fit(x.as_ref(), z.as_ref(), &y, ZeroInflatedKind::Zinb, &cfg).err();
    assert!(
        matches!(err_zinb, Some(SoError::NumericalInstability(_))),
        "expected NumericalInstability for boundary-Poisson ZINB, got {err_zinb:?}"
    );

    let err_hurdle = HurdleModel::fit(x.as_ref(), z.as_ref(), &y, HurdleKind::NegBin, &cfg).err();
    assert!(
        matches!(err_hurdle, Some(SoError::NumericalInstability(_))),
        "expected NumericalInstability for boundary-Poisson Hurdle(NegBin), got {err_hurdle:?}"
    );
    Ok(())
}

#[test]
fn f4_noncentral_chi2_and_f_large_nc_accuracy_and_speed() -> SoResult<()> {
    let t0 = std::time::Instant::now();

    // 1. Live audit counterexample: df = 2, nc = 1e11, z = -1.0 -> Phi(-1) = 0.1586552539...
    let df = 2.0_f64;
    let nc = 1.0e11_f64;
    let sigma = (2.0 * df + 4.0 * nc).sqrt();
    let x_m1 = df + nc - sigma;
    let c_m1 = nchisq_cdf(x_m1, df, nc);
    let s_m1 = nchisq_sf(x_m1, df, nc);
    let phi_m1 = norm_cdf(-1.0);
    // Exact Edgeworth correction at z = -1 is O(gamma_1) = O(1e-5); never the truncated 0.15098!
    assert_rel_close(c_m1, phi_m1, 2e-5, 2e-5, "nchisq(df=2, nc=1e11, z=-1)");
    assert_rel_close(c_m1 + s_m1, 1.0, 1e-14, 1e-14, "nchisq cdf + sf");

    // 2. Continuity across the nc = 1e8 seam (Poisson-Gamma mixture vs Lugannani-Rice).
    for &z in &[-3.0_f64, -1.0, 0.0, 1.0, 3.0] {
        let nc_lo = 9.999_99e7_f64;
        let nc_hi = 1.000_001e8_f64;
        let x_lo = 5.0 + nc_lo + z * (10.0 + 4.0 * nc_lo).sqrt();
        let x_hi = 5.0 + nc_hi + z * (10.0 + 4.0 * nc_hi).sqrt();
        assert_rel_close(
            nchisq_cdf(x_hi, 5.0, nc_hi),
            nchisq_cdf(x_lo, 5.0, nc_lo),
            1e-8,
            1e-11,
            &format!("nchisq seam z={z}"),
        );
    }

    // 3. Extreme nc up to 1e50 for both nchisq and ncf.
    for &nc_big in &[1.0e8_f64, 1.0e11, 1.0e15, 1.0e50] {
        let x_med = 3.0 + nc_big;
        let c = nchisq_cdf(x_med, 3.0, nc_big);
        let s = nchisq_sf(x_med, 3.0, nc_big);
        assert_rel_close(
            c,
            0.5,
            1e-3,
            1e-3,
            &format!("nchisq median nc={nc_big:.0e}"),
        );
        assert_rel_close(c + s, 1.0, 1e-14, 1e-14, "nchisq big cdf+sf");

        // NoncentralF: at x = nc_big / df1, Y_g threshold is y_mid = df2 / 2.
        let df1 = 3.0_f64;
        let df2 = 10.0_f64;
        let x_f = (df1 + nc_big) / df1;
        let fc = ncf_cdf(x_f, df1, df2, nc_big);
        let fs = ncf_sf(x_f, df1, df2, nc_big);
        assert_rel_close(fc + fs, 1.0, 1e-14, 1e-14, "ncf big cdf+sf");
        if nc_big >= 1.0e15 {
            // Asymptotic exact limit as nc -> inf: P(F <= x) = Q(df2/2, df2*(df1+nc)/(2*df1*x)).
            let y_lim = 0.5 * df2;
            assert_rel_close(
                fc,
                gammaincc(0.5 * df2, y_lim),
                1e-11,
                1e-12,
                &format!("ncf Gamma limit cdf nc={nc_big:.0e}"),
            );
            assert_rel_close(
                fs,
                gammainc(0.5 * df2, y_lim),
                1e-11,
                1e-12,
                &format!("ncf Gamma limit sf nc={nc_big:.0e}"),
            );
        }
    }

    // NoncentralF continuity across nc = 1e8 seam at matched scaled quantile x = (df1 + nc) / df1,
    // plus exact analytical second-order Gamma-conditioning oracle at nc = 1e8:
    // Q(5, 5) + 0.5 * 25 * Q''(5) * Var(U / mu_U) with Q''(5) = g_5(5)/5 = (5^4 e^-5 / 24)/5.
    let nc_lo = 9.999_99e7_f64;
    let nc_hi = 1.000_001e8_f64;
    let x_f_lo = (3.0 + nc_lo) / 3.0;
    let x_f_hi = (3.0 + nc_hi) / 3.0;
    let g5_at_5 = 625.0 * (-5.0_f64).exp() / 24.0;
    let q_pp = g5_at_5 / 5.0;
    let var_rel_u = (6.0 + 4.0 * nc_hi) / (3.0 + nc_hi).powi(2);
    let exact_ncf_1e8 = gammaincc(5.0, 5.0) + 0.5 * 25.0 * q_pp * var_rel_u;
    assert_rel_close(
        ncf_cdf(x_f_hi, 3.0, 10.0, nc_hi),
        exact_ncf_1e8,
        1e-12,
        1e-12,
        "ncf(nc=1e8) exact analytical oracle",
    );
    assert_rel_close(
        ncf_cdf(x_f_hi, 3.0, 10.0, nc_hi),
        ncf_cdf(x_f_lo, 3.0, 10.0, nc_lo),
        1e-8,
        1e-8,
        "ncf seam cdf",
    );
    assert_rel_close(
        ncf_sf(x_f_hi, 3.0, 10.0, nc_hi),
        ncf_sf(x_f_lo, 3.0, 10.0, nc_lo),
        1e-8,
        1e-8,
        "ncf seam sf",
    );

    let elapsed_ms = t0.elapsed().as_millis();
    assert!(
        elapsed_ms < 250,
        "large-nc noncentral chi2/F evaluations took too long ({elapsed_ms} ms)"
    );
    Ok(())
}

#[test]
fn f5_generalized_gamma_small_d_large_p_exact_moments() -> SoResult<()> {
    let d = 0.01_f64;
    let p = 100.0_f64;
    let gg = GeneralizedGamma::new(1.0, d, p)?;

    // Exact closed-form raw moments m_k = Gamma((d + k) / p) / Gamma(d / p) (CV^2 ~ 100, zero cancellation).
    let lg0 = lgamma(d / p);
    let m1 = (lgamma((d + 1.0) / p) - lg0).exp();
    let m2 = (lgamma((d + 2.0) / p) - lg0).exp();
    let m3 = (lgamma((d + 3.0) / p) - lg0).exp();
    let m4 = (lgamma((d + 4.0) / p) - lg0).exp();
    let var_ref = m2 - m1 * m1;
    let mu3 = m3 - 3.0 * m1 * m2 + 2.0 * m1.powi(3);
    let mu4 = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1.powi(4);
    let skew_ref = mu3 / var_ref.powf(1.5);
    let ekurt_ref = mu4 / (var_ref * var_ref) - 3.0;

    assert_rel_close(
        gg.variance().unwrap(),
        var_ref,
        1e-12,
        1e-15,
        "GG(0.01, 100) var",
    );
    assert_rel_close(
        gg.skewness().unwrap(),
        skew_ref,
        1e-12,
        1e-12,
        "GG(0.01, 100) skew",
    );
    assert_rel_close(
        gg.excess_kurtosis().unwrap(),
        ekurt_ref,
        1e-12,
        1e-12,
        "GG(0.01, 100) ekurt",
    );
    Ok(())
}

#[test]
fn f6_natural_spline_subnormal_span_and_extrapolation() -> SoResult<()> {
    let x_base: Vec<f64> = (0..25).map(|i| (i as f64) * 0.2).collect();
    let x_test = [-0.5_f64, 0.0, 1.3, 4.8, 5.5];
    let scale = 1.0e-315_f64;
    let x_sub: Vec<f64> = x_base.iter().map(|&v| v * scale).collect();
    let x_test_sub: Vec<f64> = x_test.iter().map(|&v| v * scale).collect();

    let ns_base = NaturalSplineBasis::fit(&x_base, 4, false)?;
    let ns_sub = NaturalSplineBasis::fit(&x_sub, 4, false)?;
    let b_base = ns_base.eval(&x_test)?;
    let b_sub = ns_sub.eval(&x_test_sub)?;

    // Span = 4.8e-315 is subnormal (~30 bits mantissa, ~1e-9 ULP resolution); basis must stay
    // 100% finite and match unit-scale basis to full subnormal input precision (< 1e-8).
    for i in 0..x_test.len() {
        for j in 0..ns_base.df() {
            assert_rel_close(
                b_sub[(i, j)],
                b_base[(i, j)],
                1e-8,
                1e-8,
                &format!("NS subnormal basis[{i},{j}]"),
            );
        }
    }
    Ok(())
}

#[test]
fn f7_anderson_darling_logistic_and_gumbel_near_f64_max() -> SoResult<()> {
    let x_big = [
        -1.2e308_f64,
        -0.5e308,
        0.1e308,
        0.7e308,
        0.9e308,
        1.1e308,
        1.2e308,
        1.25e308,
    ];
    let x_small: Vec<f64> = x_big.iter().map(|&v| v * 1.0e-300).collect();

    for dist in [
        AdDistribution::Logistic,
        AdDistribution::GumbelRight,
        AdDistribution::GumbelLeft,
    ] {
        let res_big = anderson_darling_test(&x_big, dist)?;
        let res_small = anderson_darling_test(&x_small, dist)?;
        assert_rel_close(
            res_big.statistic,
            res_small.statistic,
            1e-12,
            1e-12,
            &format!("AD({dist:?}) f64::MAX stat"),
        );
        assert_rel_close(
            res_big.p_value,
            res_small.p_value,
            1e-12,
            1e-12,
            &format!("AD({dist:?}) f64::MAX p_value"),
        );
    }
    Ok(())
}

// ============================================================================
// Phase C Round 2 Audit Regressions (R2-1, R2-2, R2-3)
// ============================================================================

#[test]
fn r2_1_glm_zero_weight_extreme_covariates_gamma_and_poisson() -> SoResult<()> {
    // 1. Gamma (canonical inverse link): dead zero-weight rows carry covariates that push
    //    linear predictor eta_i <= 0, which must NEVER poison init or step-halving is_valid_eta.
    let x_act_g = [-0.6_f64, -0.4, -0.2, -0.05, 0.1, 0.25, 0.4, 0.6];
    let y_act_g = [2.6_f64, 2.2, 1.9, 1.65, 1.4, 1.25, 1.05, 0.9];
    let x_pad_g = [
        -0.6_f64, -0.4, -0.2, -0.05, 0.1, 0.25, 0.4, 0.6, 3.5, -3.5, 2.5, -2.5,
    ];
    let y_pad_g = [
        2.6_f64, 2.2, 1.9, 1.65, 1.4, 1.25, 1.05, 0.9, 1.0, 1.0, 1.0, 1.0,
    ];
    let w_pad_g = [
        1.0_f64, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
    ];

    let xg_act = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { x_act_g[i] });
    let xg_pad = Mat::from_fn(12, 2, |i, j| if j == 0 { 1.0 } else { x_pad_g[i] });

    let cfg_g_act = GlmConfig::new(GlmFamily::Gamma);
    let mut cfg_g_pad = GlmConfig::new(GlmFamily::Gamma);
    cfg_g_pad.prior_weights = Some(w_pad_g.to_vec());

    let fit_g_act = GlmModel::fit(xg_act.as_ref(), &y_act_g, &cfg_g_act, None)?;
    let fit_g_pad = GlmModel::fit(xg_pad.as_ref(), &y_pad_g, &cfg_g_pad, None)?;

    assert_rel_close(
        fit_g_pad.df_resid,
        fit_g_act.df_resid,
        0.0,
        1e-12,
        "Gamma df_resid",
    );
    assert_rel_close(
        fit_g_pad.deviance,
        fit_g_act.deviance,
        1e-12,
        1e-12,
        "Gamma deviance",
    );
    assert_rel_close(
        fit_g_pad.null_deviance,
        fit_g_act.null_deviance,
        1e-12,
        1e-12,
        "Gamma null_deviance",
    );
    assert_rel_close(
        fit_g_pad.scale,
        fit_g_act.scale,
        1e-12,
        1e-12,
        "Gamma scale",
    );
    assert_rel_close(
        fit_g_pad.log_likelihood,
        fit_g_act.log_likelihood,
        1e-12,
        1e-12,
        "Gamma log_likelihood",
    );
    for j in 0..2 {
        assert_rel_close(
            fit_g_pad.coefficients[j],
            fit_g_act.coefficients[j],
            1e-12,
            1e-12,
            &format!("Gamma coef[{j}]"),
        );
        assert_rel_close(
            fit_g_pad.std_errors[j],
            fit_g_act.std_errors[j],
            1e-12,
            1e-12,
            &format!("Gamma SE[{j}]"),
        );
    }

    // 2. Poisson (log link): dead zero-weight rows carry x_i = +-1e6 (eta_i > 709).
    let xp_act = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { x_act_g[i] });
    let yp_act = [1.0_f64, 2.0, 2.0, 3.0, 4.0, 5.0, 7.0, 9.0];
    let xp_pad = Mat::from_fn(12, 2, |i, j| {
        if j == 0 {
            1.0
        } else if i < 8 {
            x_act_g[i]
        } else if i % 2 == 0 {
            1.0e6
        } else {
            -1.0e6
        }
    });
    let yp_pad = [
        1.0_f64, 2.0, 2.0, 3.0, 4.0, 5.0, 7.0, 9.0, 5.0, 5.0, 5.0, 5.0,
    ];
    let cfg_p_act = GlmConfig::new(GlmFamily::Poisson);
    let mut cfg_p_pad = GlmConfig::new(GlmFamily::Poisson);
    cfg_p_pad.prior_weights = Some(w_pad_g.to_vec());

    let fit_p_act = GlmModel::fit(xp_act.as_ref(), &yp_act, &cfg_p_act, None)?;
    let fit_p_pad = GlmModel::fit(xp_pad.as_ref(), &yp_pad, &cfg_p_pad, None)?;
    for j in 0..2 {
        assert_rel_close(
            fit_p_pad.coefficients[j],
            fit_p_act.coefficients[j],
            1e-12,
            1e-12,
            &format!("Poisson extreme-x dead-row coef[{j}]"),
        );
        assert_rel_close(
            fit_p_pad.std_errors[j],
            fit_p_act.std_errors[j],
            1e-12,
            1e-12,
            &format!("Poisson extreme-x dead-row SE[{j}]"),
        );
    }
    Ok(())
}

#[test]
fn r2_2_ncf_huge_df2_gamma_spike_and_nchisq_extreme_x_and_df() -> SoResult<()> {
    let t0 = std::time::Instant::now();

    // 1. NoncentralF with df2 >> nc >= 1e8: approaches nchisq_cdf(df1 * x, df1, nc) ~ 0.50001995.
    let x_f = (2.0 + 1.0e8) / 2.0;
    let ref_nchisq = nchisq_cdf(2.0 * x_f, 2.0, 1.0e8);
    let cdf_1e14 = ncf_cdf(x_f, 2.0, 1.0e14, 1.0e8);
    let sf_1e14 = ncf_sf(x_f, 2.0, 1.0e14, 1.0e8);
    assert_rel_close(
        cdf_1e14,
        ref_nchisq,
        1e-6,
        1e-6,
        "ncf(df2=1e14, nc=1e8) cdf",
    );
    assert_rel_close(
        cdf_1e14 + sf_1e14,
        1.0,
        1e-14,
        1e-14,
        "ncf(df2=1e14) cdf+sf",
    );

    let cdf_1e18 = ncf_cdf(x_f, 2.0, 1.0e18, 1.0e8);
    assert_rel_close(
        cdf_1e18,
        ref_nchisq,
        1e-7,
        1e-7,
        "ncf(df2=1e18, nc=1e8) cdf",
    );

    // 2. Noncentral chi-squared at huge x = 1e305, 1e308 with moderate (df, nc): never NaN.
    for &x_huge in &[1.0e305_f64, 1.0e308_f64] {
        assert_eq!(nchisq_cdf(x_huge, 2.0, 10.0), 1.0);
        assert_eq!(nchisq_sf(x_huge, 2.0, 10.0), 0.0);
    }

    // 3. Huge df = 1e160 with small nc = 10.0: instant O(1) Lugannani-Rice evaluation (no stall).
    let c_df = nchisq_cdf(1.0e160, 1.0e160, 10.0);
    let s_df = nchisq_sf(1.0e160, 1.0e160, 10.0);
    assert_rel_close(c_df, 0.5, 1e-12, 1e-12, "nchisq(df=1e160, nc=10) cdf");
    assert_rel_close(
        c_df + s_df,
        1.0,
        1e-14,
        1e-14,
        "nchisq(df=1e160, nc=10) cdf+sf",
    );

    // Seam continuity at df + nc = 1e8 when df dominates (nc = 10).
    let c_lo = nchisq_cdf(9.999_99e7 + 10.0, 9.999_99e7, 10.0);
    let c_hi = nchisq_cdf(1.000_001e8 + 10.0, 1.000_001e8, 10.0);
    assert_rel_close(c_hi, c_lo, 1e-10, 1e-11, "nchisq high-df seam");

    assert!(
        t0.elapsed().as_millis() < 250,
        "R2-2 large-df/df2 noncentral evaluations took too long"
    );
    Ok(())
}

#[test]
fn r2_3_normality_gof_tests_near_f64_max_and_subnormal() -> SoResult<()> {
    let x_asym = [-1.25e308_f64, 1.1e308, 1.2e308, 1.25e308, 1.3e308];
    let x_ref: Vec<f64> = x_asym.iter().map(|&v| v * 1.0e-308).collect();
    let x_sub: Vec<f64> = x_ref.iter().map(|&v| v * 1.0e-314).collect();

    // 1. Anderson-Darling (Normal) near +-f64::MAX and on subnormal scale.
    let ad_ref = anderson_darling_test(&x_ref, AdDistribution::Normal)?;
    let ad_big = anderson_darling_test(&x_asym, AdDistribution::Normal)?;
    let ad_sub = anderson_darling_test(&x_sub, AdDistribution::Normal)?;
    assert_rel_close(
        ad_big.statistic,
        ad_ref.statistic,
        1e-12,
        1e-12,
        "AD(Normal) max stat",
    );
    assert_rel_close(
        ad_big.p_value,
        ad_ref.p_value,
        1e-12,
        1e-12,
        "AD(Normal) max p",
    );
    assert_rel_close(
        ad_sub.statistic,
        ad_ref.statistic,
        1e-8,
        1e-8,
        "AD(Normal) sub stat",
    );
    assert_rel_close(
        ad_sub.p_value,
        ad_ref.p_value,
        1e-8,
        1e-8,
        "AD(Normal) sub p",
    );

    // 2. Shapiro-Wilk near +-f64::MAX and on subnormal scale.
    let sw_ref = shapiro_wilk(&x_ref)?;
    let sw_big = shapiro_wilk(&x_asym)?;
    let sw_sub = shapiro_wilk(&x_sub)?;
    assert_rel_close(
        sw_big.statistic,
        sw_ref.statistic,
        1e-12,
        1e-12,
        "SW max stat",
    );
    assert_rel_close(sw_big.p_value, sw_ref.p_value, 1e-12, 1e-12, "SW max p");
    assert_rel_close(
        sw_sub.statistic,
        sw_ref.statistic,
        1e-8,
        1e-8,
        "SW sub stat",
    );
    assert_rel_close(sw_sub.p_value, sw_ref.p_value, 1e-8, 1e-8, "SW sub p");

    // 3. Lilliefors (Normal) on tiled 10-element sample near +-f64::MAX and subnormal scale.
    let tile = |s: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(s.len() * 2);
        out.extend_from_slice(s);
        out.extend_from_slice(s);
        out
    };
    let l_ref = lilliefors_test(&tile(&x_ref), LillieforsDist::Normal)?;
    let l_big = lilliefors_test(&tile(&x_asym), LillieforsDist::Normal)?;
    let l_sub = lilliefors_test(&tile(&x_sub), LillieforsDist::Normal)?;
    assert_rel_close(
        l_big.statistic,
        l_ref.statistic,
        1e-12,
        1e-12,
        "Lilliefors max stat",
    );
    assert_rel_close(
        l_big.p_value,
        l_ref.p_value,
        1e-12,
        1e-12,
        "Lilliefors max p",
    );
    assert_rel_close(
        l_sub.statistic,
        l_ref.statistic,
        1e-8,
        1e-8,
        "Lilliefors sub stat",
    );
    assert_rel_close(l_sub.p_value, l_ref.p_value, 1e-8, 1e-8, "Lilliefors sub p");
    Ok(())
}

// ============================================================================
// Phase C Round 3 Audit Regression (R3-1)
// ============================================================================

#[test]
fn r3_1_noncentral_f_huge_df2_and_large_nc_log_pdf_entropy() -> SoResult<()> {
    let t0 = std::time::Instant::now();

    // 1. Regime 1 (df2 >= 1e15 * (df1 + nc)): df2 = 1e50, 1e200 -> exact nchisq limit ~ 0.50001995.
    let x_f = (2.0 + 1.0e8) / 2.0;
    let ref_nchisq = nchisq_cdf(2.0 * x_f, 2.0, 1.0e8);
    for &df2 in &[1.0e50_f64, 1.0e200_f64] {
        let cdf = ncf_cdf(x_f, 2.0, df2, 1.0e8);
        let sf = ncf_sf(x_f, 2.0, df2, 1.0e8);
        assert_rel_close(
            cdf,
            ref_nchisq,
            1e-12,
            1e-12,
            &format!("ncf(df2={df2:.0e}) cdf"),
        );
        assert_rel_close(
            cdf + sf,
            1.0,
            1e-14,
            1e-14,
            &format!("ncf(df2={df2:.0e}) cdf+sf"),
        );
    }

    // 2. Regime 2 (df2 >= 1e12, matched extreme scales): (1e50, 1e50, 1e50) at mean x = 2.0.
    let cdf_50 = ncf_cdf(2.0, 1.0e50, 1.0e50, 1.0e50);
    let sf_50 = ncf_sf(2.0, 1.0e50, 1.0e50, 1.0e50);
    assert_rel_close(cdf_50, 0.5, 1e-12, 1e-12, "ncf(1e50, 1e50, 1e50) median");
    assert_rel_close(
        cdf_50 + sf_50,
        1.0,
        1e-14,
        1e-14,
        "ncf(1e50, 1e50, 1e50) cdf+sf",
    );

    // Regime 2 continuity across df2 = 1e12 boundary (joint saddlepoint vs Gamma quadrature).
    let cdf_12_lo = ncf_cdf(x_f, 2.0, 9.999e11, 1.0e8);
    let cdf_12_hi = ncf_cdf(x_f, 2.0, 1.001e12, 1.0e8);
    assert_rel_close(cdf_12_hi, cdf_12_lo, 1e-8, 1e-9, "ncf df2=1e12 seam");

    // 3. Cancellation-free ncf_log_pdf vs central finite difference of ncf_cdf across all 3 regimes.
    let check_fd_density = |x: f64, df1: f64, df2: f64, nc: f64, h: f64, tol: f64, label: &str| {
        let fd_pdf = (ncf_cdf(x + h, df1, df2, nc) - ncf_cdf(x - h, df1, df2, nc)) / (2.0 * h);
        let log_p = ncf_log_pdf(x, df1, df2, nc);
        assert!(
            log_p.is_finite(),
            "{label}: log_pdf is non-finite ({log_p})"
        );
        assert_rel_close(log_p.exp(), fd_pdf, tol, 0.0, label);
    };
    // Moderate large nc = 1e5 & 1e7 (Poisson-Beta mixture, cancellation-free).
    check_fd_density(
        (2.0 + 1e5) / 2.0,
        2.0,
        10.0,
        1e5,
        2.0,
        1e-7,
        "ncf_log_pdf nc=1e5",
    );
    check_fd_density(
        (2.0 + 1e7) / 2.0,
        2.0,
        10.0,
        1e7,
        1e3,
        1e-6,
        "ncf_log_pdf nc=1e7",
    );
    // Regime 3 (df2 = 10 < 1e12, nc = 1e8).
    check_fd_density(x_f, 2.0, 10.0, 1e8, 1e4, 1e-6, "ncf_log_pdf Regime 3");
    // Regime 2 (df2 = 1e13, nc = 1e8).
    check_fd_density(x_f, 2.0, 1e13, 1e8, 1e1, 1e-6, "ncf_log_pdf Regime 2");
    // Regime 1 (df2 = 1e50, nc = 1e8).
    check_fd_density(x_f, 2.0, 1e50, 1e8, 1e1, 1e-6, "ncf_log_pdf Regime 1");

    // 4. Fast NoncentralF::entropy() at nc = 1e8 (previously took 3,000 ms, now < 5 ms).
    let ncf_dist = NoncentralF::new(2.0, 10.0, 1.0e8)?;
    let ent = ncf_dist.entropy();
    assert!(
        ent.is_finite(),
        "NoncentralF(2, 10, 1e8) entropy must be finite, got {ent}"
    );
    assert_rel_close(
        ncf_dist.log_pdf(x_f),
        ncf_log_pdf(x_f, 2.0, 10.0, 1.0e8),
        0.0,
        1e-15,
        "NoncentralF::log_pdf delegates to so_special::ncf_log_pdf",
    );

    let elapsed_ms = t0.elapsed().as_millis();
    assert!(
        elapsed_ms < 500,
        "R3-1 NoncentralF large-df2/log_pdf/entropy took too long ({elapsed_ms} ms)"
    );
    Ok(())
}
