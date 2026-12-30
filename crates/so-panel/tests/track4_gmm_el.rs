//! Integration tests for Track 4 Slice 4A (`so-panel`):
//! - `NonlinearGmmModel` (`OneStep`, `TwoStep`, `Iterated`, `Cue`; `Hc0`, `Cluster`, `NeweyWest`;
//!   Hansen $J$-test, Difference-in-Sargan $C$-test, AutoInfer 2.0 `to_estimate_vec`)
//! - Owen (2001) Empirical Likelihood (`empirical_likelihood_mean`, `empirical_likelihood_mean_1d`,
//!   `empirical_likelihood_estimating_eq`, `el_mean_ci`, Bartlett correction & singular-cov guard)

use so_autodiff::Dual;
use so_core::{ConfigBuilder, SoResult, SoRng};
use so_infer::{InferenceVcov, Sample};
use so_linalg::{CholeskySolver, Mat, col_ref_from_slice, dot};
use so_panel::{
    AdGmmMoments, ElConfig, GmmMomentCov, GmmWeighting, NonlinearGmmConfig, NonlinearGmmModel,
    el_mean_ci, empirical_likelihood_estimating_eq, empirical_likelihood_mean,
    empirical_likelihood_mean_1d,
};

// ============================================================================
// 1. NonlinearGmmModel Tests
// ============================================================================

/// Generate nonlinear exponential IV data:
/// y_i = exp(theta0 + theta1 * x_i) + eps_i, with endogenous x_i correlated with eps_i
/// and 4 valid instruments z = [1, z1, z2, z3] (overidentified: q = 4, p = 2).
fn make_nonlinear_iv_data(n: usize, seed: u64, invalid_z3: bool) -> (Mat<f64>, [f64; 2]) {
    let mut rng = SoRng::seed(seed);
    let true_theta = [0.5_f64, 0.75];
    let mut data = Mat::<f64>::zeros(n, 5); // [y, x, z1, z2, z3]
    for i in 0..n {
        let z1 = rng.standard_normal();
        let z2 = rng.standard_normal();
        let z3 = rng.standard_normal();
        let eps = 0.4 * rng.standard_normal();
        let u_x = 0.5 * eps + 0.5 * rng.standard_normal();
        let x = 0.6 * z1 - 0.5 * z2 + 0.4 * z3 + u_x;
        let y = (true_theta[0] + true_theta[1] * x).exp()
            + eps
            + if invalid_z3 { 0.8 * z3 } else { 0.0 };
        data[(i, 0)] = y;
        data[(i, 1)] = x;
        data[(i, 2)] = z1;
        data[(i, 3)] = z2;
        data[(i, 4)] = z3;
    }
    (data, true_theta)
}

#[test]
fn nonlinear_gmm_all_weightings_j_test_c_test_and_autoinfer() -> SoResult<()> {
    let n = 400usize;
    let (data, true_theta) = make_nonlinear_iv_data(n, 5001, false);
    let moments = AdGmmMoments::new(4, |row: &[f64], th: &[Dual], out: &mut [Dual]| {
        let y = Dual::constant(row[0]);
        let x = Dual::constant(row[1]);
        let resid = y - (th[0] + th[1] * x).exp();
        out[0] = resid;
        out[1] = resid * row[2];
        out[2] = resid * row[3];
        out[3] = resid * row[4];
    });

    let names = vec!["theta0".to_owned(), "theta1".to_owned()];

    // 1. OneStep, TwoStep, Iterated, and CUE all recover true_theta closely
    let fit_1s = NonlinearGmmModel::fit(
        data.as_ref(),
        &moments,
        &[0.1, 0.2],
        &NonlinearGmmConfig::builder()
            .with_weighting(GmmWeighting::OneStep)
            .build()?,
        Some(&names),
    )?;
    let fit_2s = NonlinearGmmModel::fit(
        data.as_ref(),
        &moments,
        &[0.1, 0.2],
        &NonlinearGmmConfig::builder()
            .with_weighting(GmmWeighting::TwoStep)
            .build()?,
        Some(&names),
    )?;
    let fit_it = NonlinearGmmModel::fit(
        data.as_ref(),
        &moments,
        &[0.1, 0.2],
        &NonlinearGmmConfig::builder()
            .with_weighting(GmmWeighting::Iterated {
                max_iter: 30,
                tol: 1e-8,
            })
            .build()?,
        Some(&names),
    )?;
    let fit_cue = NonlinearGmmModel::fit(
        data.as_ref(),
        &moments,
        &[0.1, 0.2],
        &NonlinearGmmConfig::builder()
            .with_weighting(GmmWeighting::Cue)
            .build()?,
        Some(&names),
    )?;

    for (label, fit) in [
        ("OneStep", &fit_1s),
        ("TwoStep", &fit_2s),
        ("Iterated", &fit_it),
        ("Cue", &fit_cue),
    ] {
        assert!(fit.converged, "{label} did not converge");
        assert!(
            (fit.params[0] - true_theta[0]).abs() < 0.15,
            "{label} theta0={}",
            fit.params[0]
        );
        assert!(
            (fit.params[1] - true_theta[1]).abs() < 0.15,
            "{label} theta1={}",
            fit.params[1]
        );
        assert!(fit.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));
        let jt = fit.j_test.as_ref();
        assert!(jt.is_some_and(|j| j.df == Some(2.0) && j.p_value > 0.01));
    }

    // CUE objective Q_CUE(theta_cue) must be <= Q_CUE(theta_2s) = gbar_2s^T S(theta_2s)^{-1} gbar_2s
    let chol_s2 = CholeskySolver::factor(fit_2s.moment_cov.as_ref())?;
    let u_2s = chol_s2.solve(col_ref_from_slice(&fit_2s.mean_moments))?;
    let q_cue_at_2s = dot(&fit_2s.mean_moments, u_2s.as_slice())?;
    assert!(
        fit_cue.objective_value <= q_cue_at_2s + 1e-8,
        "Q_CUE(cue)={} > Q_CUE(2s)={}",
        fit_cue.objective_value,
        q_cue_at_2s
    );

    // Difference-in-Sargan C-test: valid z3 should not reject; invalid z3 MUST strongly reject
    let c_valid = fit_2s.c_test(data.as_ref(), &moments, &[3])?;
    assert!(c_valid.statistic >= 0.0);
    assert_eq!(c_valid.df, Some(1.0));
    assert!(c_valid.p_value > 0.01);

    let (data_bad, _) = make_nonlinear_iv_data(n, 5002, true);
    let fit_bad = NonlinearGmmModel::fit(
        data_bad.as_ref(),
        &moments,
        &[0.1, 0.2],
        &NonlinearGmmConfig::default(),
        Some(&names),
    )?;
    let c_bad = fit_bad.c_test(data_bad.as_ref(), &moments, &[3])?;
    assert!(
        c_bad.statistic > 10.0 && c_bad.p_value < 0.005,
        "invalid instrument C-test failed to reject: stat={}, p={}",
        c_bad.statistic,
        c_bad.p_value
    );

    // AutoInfer 2.0 unit contributions match HC0 sandwich covariance on OneStep
    let ids: Vec<i64> = (0..n as i64).collect();
    let sample = Sample::new(&ids, None)?;
    let est = fit_1s.to_estimate_vec(&sample)?;
    let v_hc0 = est.vcov(InferenceVcov::Hc0)?;
    for r in 0..2 {
        for c in 0..2 {
            let diff = (v_hc0[(r, c)] - fit_1s.vcov[(r, c)]).abs();
            assert!(
                diff < 1e-10,
                "NonlinearGmm OneStep VCOV vs to_estimate_vec diff={diff:.3e}"
            );
        }
    }
    Ok(())
}

#[test]
fn nonlinear_gmm_cue_cluster_and_newey_west_cov() -> SoResult<()> {
    let n = 300usize;
    let (data, true_theta) = make_nonlinear_iv_data(n, 5003, false);
    let moments = AdGmmMoments::new(4, |row: &[f64], th: &[Dual], out: &mut [Dual]| {
        let resid = Dual::constant(row[0]) - (th[0] + th[1] * Dual::constant(row[1])).exp();
        out[0] = resid;
        out[1] = resid * row[2];
        out[2] = resid * row[3];
        out[3] = resid * row[4];
    });

    // Cluster CUE
    let clusters: Vec<usize> = (0..n).map(|i| i / 10).collect();
    let cfg_cl = NonlinearGmmConfig::builder()
        .with_weighting(GmmWeighting::Cue)
        .with_moment_cov(GmmMomentCov::Cluster { clusters })
        .with_centered_moment_cov(true)
        .build()?;
    let fit_cl = NonlinearGmmModel::fit(data.as_ref(), &moments, &[0.2, 0.3], &cfg_cl, None)?;
    assert!(fit_cl.converged);
    assert!((fit_cl.params[0] - true_theta[0]).abs() < 0.2);
    assert!((fit_cl.params[1] - true_theta[1]).abs() < 0.2);

    // Newey-West HAC CUE (automatic Andrews bandwidth)
    let cfg_nw = NonlinearGmmConfig::builder()
        .with_weighting(GmmWeighting::Cue)
        .with_moment_cov(GmmMomentCov::NeweyWest { bandwidth: None })
        .build()?;
    let fit_nw = NonlinearGmmModel::fit(data.as_ref(), &moments, &[0.2, 0.3], &cfg_nw, None)?;
    assert!(fit_nw.converged);
    assert!(fit_nw.newey_west_lags.is_some());
    assert!((fit_nw.params[1] - true_theta[1]).abs() < 0.2);
    Ok(())
}

// ============================================================================
// 2. Owen (2001) Empirical Likelihood Tests
// ============================================================================

#[test]
fn empirical_likelihood_1d_and_multivariate_hull_bartlett_and_ci() -> SoResult<()> {
    let mut rng = SoRng::seed(5004);
    let n = 80usize;
    let x1d: Vec<f64> = (0..n).map(|_| 2.5 + 1.2 * rng.standard_normal()).collect();
    let x_bar: f64 = x1d.iter().sum::<f64>() / (n as f64);

    // At sample mean: -2 ln R == 0, uniform weights
    let res_at_mean = empirical_likelihood_mean_1d(&x1d, x_bar, &ElConfig::default())?;
    assert!(res_at_mean.in_convex_hull);
    assert!(res_at_mean.neg_two_log_r < 1e-12);
    assert!((res_at_mean.p_value - 1.0).abs() < 1e-12);
    for &p in &res_at_mean.weights {
        assert!((p - 1.0 / (n as f64)).abs() < 1e-12);
    }

    // Outside convex hull -> +inf, p = 0
    let x_max = x1d.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let res_out = empirical_likelihood_mean_1d(&x1d, x_max + 1.0, &ElConfig::default())?;
    assert!(!res_out.in_convex_hull);
    assert!(res_out.neg_two_log_r.is_infinite());
    assert_eq!(res_out.p_value, 0.0);

    // Exact 1D profile EL confidence interval (unadjusted & Bartlett)
    let ci = el_mean_ci(&x1d, 0.05, false)?;
    assert!(ci.contains(x_bar));
    let x_min = x1d.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(ci.lower > x_min && ci.upper < x_max);
    // At endpoints, -2 ln R(endpoint) MUST equal chi2_{1, 0.95} = 3.841458820694124
    let r_lo = empirical_likelihood_mean_1d(&x1d, ci.lower, &ElConfig::default())?;
    let r_hi = empirical_likelihood_mean_1d(&x1d, ci.upper, &ElConfig::default())?;
    assert!((r_lo.neg_two_log_r - 3.841_458_820_694_124).abs() < 1e-6);
    assert!((r_hi.neg_two_log_r - 3.841_458_820_694_124).abs() < 1e-6);

    let ci_b = el_mean_ci(&x1d, 0.05, true)?;
    assert!(ci_b.contains(x_bar));
    assert!(ci_b.lower > x_min && ci_b.upper < x_max);

    // Multivariate 2D EL inside and outside hull (triggering Phase-I LP)
    let x2d = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
    let cfg_b = ElConfig::builder().with_bartlett(true).build()?;
    let res_2d_in = empirical_likelihood_mean(x2d.as_ref(), &[0.0, 0.0], &cfg_b)?;
    assert!(res_2d_in.in_convex_hull);
    assert!(res_2d_in.moment_residual < 1e-9);
    assert!(res_2d_in.bartlett_factor.is_some());
    assert!(res_2d_in.neg_two_log_r_bartlett.is_some());

    let res_2d_out = empirical_likelihood_mean(x2d.as_ref(), &[10.0, 10.0], &cfg_b)?;
    assert!(!res_2d_out.in_convex_hull);
    assert!(res_2d_out.neg_two_log_r.is_infinite());
    assert_eq!(res_2d_out.p_value, 0.0);

    // #295 #3 guard: singular moment covariance in Bartlett correction falls back to a = 0.0
    let g_collinear = Mat::from_fn(n, 2, |i, _| x1d[i] - x_bar + 0.05);
    let res_sing = empirical_likelihood_estimating_eq(g_collinear.as_ref(), &cfg_b)?;
    assert!(res_sing.in_convex_hull);
    assert_eq!(res_sing.bartlett_factor, Some(0.0));
    Ok(())
}
