//! Integration tests for HDFE numerical invariants (Bugs H1/H2), `u32` compact groups,
//! `PreparedFeOls`, `FeOlsModel::fit_multi`, `reghdfe`/`fixest` edge-case preconditions,
//! column-equilibrated `OlsModel::fit` (Bug R1), hybrid `RollingOls` (Gap R2, F1–F6),
//! and Givens-QR `RecursiveLs` (Bug R3).

use statoxide::core::{MissingPolicy, SoError};
use statoxide::prelude::*;

#[test]
fn umbrella_hdfe_scale_equivariance_and_subnormal_weight_guard() {
    let mut rng = SoRng::seed(314159);
    let n = 48usize;
    let firms: Vec<usize> = (0..n).map(|i| i / 4).collect();
    let years: Vec<usize> = (0..n).map(|i| i % 4).collect();
    let u_t = [-2.5, 0.5, -1.0, 3.0];

    let mut xv = Vec::with_capacity(n);
    let mut yv = Vec::with_capacity(n);
    for i in 0..n {
        let u_f = -1.5 + 3.0 * (firms[i] as f64) / 11.0;
        let xi = 0.7 * u_t[years[i]] + 0.4 * rng.standard_normal();
        let yi = -1.75 * xi + u_f + 3.5 * u_t[years[i]] + 0.15 * rng.standard_normal();
        xv.push(xi);
        yv.push(yi);
    }

    let cfg = FeOlsConfig {
        hdfe_tol: 1e-12,
        ..FeOlsConfig::default()
    };
    let x1 = Mat::from_fn(n, 1, |i, _| xv[i]);
    let base = FeOlsModel::fit(&yv, x1.as_ref(), &[&firms, &years], &cfg).expect("base fit");

    for &alpha in &[1e-15_f64, 1e-12, 1.0, 1e12] {
        let xs = Mat::from_fn(n, 1, |i, _| alpha * xv[i]);
        let ys: Vec<f64> = yv.iter().map(|&v| alpha * v).collect();
        let fit = FeOlsModel::fit(&ys, xs.as_ref(), &[&firms, &years], &cfg).expect("scaled fit");
        assert!((fit.coefficients[0] - base.coefficients[0]).abs() <= 1e-11);
        assert!((fit.std_errors[0] - base.std_errors[0]).abs() <= 1e-11);
        assert!(
            (fit.t_values[0] - base.t_values[0]).abs() <= 1e-11 * base.t_values[0].abs().max(1.0)
        );
    }

    // Bug H2 subnormal weight guard via umbrella prelude.
    let g = [0usize, 0, 1, 1];
    let w_sub = [1e-315_f64, 1e-315, 1.0, 1.0];
    let err = HdfeSpec::new(&[&g])
        .unwrap()
        .with_weights(&w_sub)
        .unwrap()
        .prepare()
        .unwrap_err();
    assert!(matches!(err, SoError::NumericalInstability(_)));
}

#[test]
fn umbrella_prepared_fe_ols_multi_outcome_and_precondition_enforcement() {
    // Canonical 11-row 2-way panel verifying PreparedFeOls & fit_multi through statoxide::prelude.
    let firms = [0usize, 0, 1, 1, 1, 2, 2, 3, 3, 0, 0];
    let years = [0usize, 1, 0, 1, 2, 2, 3, 3, 2, 0, 1];
    let x_vals = [1.0, 2.0, 0.5, 15.0, 4.0, -1.0, 2.0, 1.5, -0.5, 0.0, 1.0];
    let y1 = [2.0, 4.1, 1.2, 31.0, 8.5, -1.5, 3.8, 3.1, -0.9, 0.2, 2.1];
    let y2 = [1.0, 2.3, 0.8, 14.5, 3.7, -0.8, 2.4, 1.1, -0.2, 0.5, 1.4];
    let x = Mat::from_fn(11, 1, |i, _| x_vals[i]);

    let cfg = FeOlsConfig {
        vcov: PanelVcovSpec::OneWayCluster {
            clusters: firms.to_vec(),
            small_sample_correction: true,
        },
        hdfe_tol: 1e-12,
        ..FeOlsConfig::default()
    };

    let prepared: PreparedFeOls =
        FeOlsModel::prepare(x.as_ref(), &[&firms, &years], &cfg).expect("prepare");
    let multi = FeOlsModel::fit_multi(
        &[&y1, &y2],
        x.as_ref(),
        &[&firms, &years],
        &cfg,
        MissingPolicy::Raise,
    )
    .expect("fit_multi");

    for (k, yk) in [&y1[..], &y2[..]].iter().enumerate() {
        let direct = FeOlsModel::fit(yk, x.as_ref(), &[&firms, &years], &cfg).expect("direct");
        let via_prep = prepared.fit_outcome(yk, None).expect("via_prep");
        assert!((via_prep.coefficients[0] - direct.coefficients[0]).abs() <= 1e-12);
        assert!((via_prep.std_errors[0] - direct.std_errors[0]).abs() <= 1e-12);
        assert!((multi[k].coefficients[0] - direct.coefficients[0]).abs() <= 1e-12);
        assert!((multi[k].std_errors[0] - direct.std_errors[0]).abs() <= 1e-12);
    }

    // C1c cascade via MissingPolicy::Omit vs strict rejection via PreparedFeOls.
    let mut y2_nan = y2;
    y2_nan[7] = f64::NAN;
    assert!(matches!(
        prepared.fit_outcome(&y2_nan, None),
        Err(SoError::NonFiniteInput { index: 7, .. })
    ));
    let omit_fits = FeOlsModel::fit_multi(
        &[&y1, &y2_nan],
        x.as_ref(),
        &[&firms, &years],
        &cfg,
        MissingPolicy::Omit,
    )
    .expect("omit cascade");
    assert_eq!(omit_fits[0].n_obs, 6);
    assert_eq!(omit_fits[0].n_singletons_dropped, 4);
    assert_eq!(omit_fits[0].absorbed_dof, 3);
    assert_eq!(omit_fits[0].active_mask, omit_fits[1].active_mask);
}

#[test]
fn umbrella_rolling_ols_and_recursive_ls_bugs_r1_r2_r3_and_config() {
    // 1. Bug R1 via statoxide::prelude::OlsModel & RollingOls (both W < 4p and W > W*(p)).
    let mut rng = SoRng::seed(101);
    let n = 60usize;
    let z1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let z2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x_r1 = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => 1e16 * z1[i],
        _ => z2[i],
    });
    let y_r1: Vec<f64> = (0..n).map(|i| 3.0 + 1.5 * z1[i] - 2.0 * z2[i]).collect();

    let ols_short = OlsModel::fit(
        x_r1.as_ref().subrows(0, 10).expect("rows"),
        &y_r1[..10],
        None,
    )
    .expect("OlsModel short fit");
    assert_eq!(ols_short.rank, 3);
    assert!((ols_short.coefficients[0] - 3.0).abs() <= 1e-12);
    assert!((ols_short.coefficients[1] - 1.5e-16).abs() / 1.5e-16 <= 1e-12);
    assert!((ols_short.coefficients[2] + 2.0).abs() <= 1e-12);

    for &w in &[10usize, 40usize] {
        let roll: RollingOlsResult = RollingOls::fit(x_r1.as_ref(), &y_r1, w).expect("rolling fit");
        assert_eq!(roll.rank.len(), n - w + 1);
        assert_eq!(roll.n_obs.len(), n - w + 1);
        for s in 0..(n - w + 1) {
            assert_eq!(roll.rank[s], 3);
            assert_eq!(roll.n_obs[s], w);
            assert!((roll.params[(s, 0)] - 3.0).abs() <= 1e-12);
            assert!((roll.params[(s, 1)] - 1.5e-16).abs() / 1.5e-16 <= 1e-12);
            assert!((roll.params[(s, 2)] + 2.0).abs() <= 1e-12);
        }
    }

    // 2. Contract Gap R2 + MissingPolicy::Omit + WLS weights via RollingOlsConfig.
    let mut y_miss = y_r1.clone();
    y_miss[5] = f64::NAN;
    let mut weights = vec![1.5; n];
    weights[8] = 0.0;
    let cfg = RollingOlsConfig {
        missing_policy: MissingPolicy::Omit,
        weights: Some(weights),
        min_n_obs: None,
    };
    let roll_cfg =
        RollingOls::fit_with_config(x_r1.as_ref(), &y_miss, 40, &cfg).expect("rolling config");
    assert_eq!(roll_cfg.n_obs[0], 38);
    assert_eq!(roll_cfg.rank[0], 3);
    assert!(roll_cfg.sigma[0].is_finite());

    // 3. Bug R3: Givens-QR RecursiveLs succeeds on ill-conditioned spike without crash.
    let mut x_r3 = Mat::from_fn(
        30,
        2,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    x_r3[(10, 0)] = 1e9;
    x_r3[(10, 1)] = 1e9 + 1.0;
    x_r3[(11, 0)] = 1e9;
    x_r3[(11, 1)] = 1e9 - 1.0;
    let y_r3: Vec<f64> = (0..30)
        .map(|i| 2.0 * x_r3[(i, 0)] - 1.5 * x_r3[(i, 1)] + (-1.0 + 2.0 * (i as f64) / 29.0))
        .collect();
    let rls: RecursiveLsResult = RecursiveLs::fit(x_r3.as_ref(), &y_r3).expect("givens RLS");
    assert_eq!(rls.start_index, 2);
    assert!(rls.recursive_residuals.iter().all(|v| v.is_finite()));
    assert!(rls.cusum.iter().all(|v| v.is_finite()));
}
