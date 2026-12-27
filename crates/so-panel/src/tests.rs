use so_core::{HacKernel, MissingPolicy, OwnedColumn, SoError, SoRng, Table, TabularFit, Weights};
use so_linalg::{
    ColPivQrSolver, HdfeSpec, Mat, Par, col_ref_from_slice, get_global_parallelism,
    mat_ref_col_major, mat_ref_row_major, mat_to_row_major, set_global_parallelism,
};
use so_reg::{GlmFamily, GlmLink, OlsModel, WlsModel, nb2_loglik_and_derivs};

use crate::{
    AugSynthConfig, AugmentedSynth, BetweenModel, BorusyakConfig, BorusyakImputation,
    CallawaySantAnna, CallawaySantAnnaConfig, ControlGroup, DidAggregation, DidEstMethod,
    DynamicPanelConfig, DynamicPanelGmm, DynamicPanelMethod, EventStudy, EventStudyConfig,
    FamaMacBeth, FamaMacBethConfig, FamaMacBethSeMethod, FeGlmConfig, FeGlmModel, FeNegBinModel,
    FeOlsConfig, FeOlsFit, FeOlsModel, FePoissonModel, FirstDifferenceModel, HonestDidMethod,
    HonestDidSensitivity, IvConfig, IvEstimator, IvModel, PanelLinearConfig, PanelVcovSpec,
    PooledOlsModel, PreparedFeOls, RandomEffectsConfig, RandomEffectsModel, RddConfig, RddKernel,
    RddModel, ReVarianceMethod, SdidConfig, SdidSeMethod, SeparationCheck, SunAbraham,
    SunAbrahamConfig, SurConfig, SurModel, SynthConfig, SyntheticControl, SyntheticDid,
    SystemEquation, ThreeSlsModel, hausman_test, pesaran_cd_test, rdd_density_test,
};

// ============================================================================
// 1. Panel HDFE, Random Effects, FD/Between/Pooled, Hausman, Pesaran CD, GMM
// ============================================================================

#[test]
fn fe_ols_two_way_hdfe_matches_full_dummy_ols_and_formula() {
    let mut rng = SoRng::seed(101);
    let n_firms = 12usize;
    let n_years = 6usize;

    let mut firms = Vec::new();
    let mut years = Vec::new();
    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    let mut y = Vec::new();

    let firm_fe: Vec<f64> = (0..n_firms).map(|i| 0.7 * (i as f64) - 2.0).collect();
    let year_fe: Vec<f64> = (0..n_years).map(|t| -0.5 * (t as f64) + 1.0).collect();

    for (f, &alpha_f) in firm_fe.iter().enumerate() {
        for (t, &gamma_t) in year_fe.iter().enumerate() {
            // Make slightly unbalanced without creating singletons.
            if f == 0 && t == 0 {
                continue;
            }
            let v1 = 0.4 * alpha_f + rng.standard_normal();
            let v2 = -0.3 * gamma_t + rng.standard_normal();
            let eps = 0.5 * rng.standard_normal();
            firms.push(f);
            years.push(t);
            x1.push(v1);
            x2.push(v2);
            y.push(2.5 * v1 - 1.3 * v2 + alpha_f + gamma_t + eps);
        }
    }
    // Append a singleton firm to verify Correia singleton pruning.
    let n_non_sing = y.len();
    firms.push(999);
    years.push(0);
    x1.push(10.0);
    x2.push(-10.0);
    y.push(100.0);

    let n_all = y.len();
    let x_mat = Mat::from_fn(n_all, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });

    let fe_fit = FeOlsModel::fit(
        &y,
        x_mat.as_ref(),
        &[&firms, &years],
        &FeOlsConfig::default(),
    )
    .expect("FeOlsModel fit");
    assert_eq!(fe_fit.n_singletons_dropped, 1);
    assert_eq!(fe_fit.n_obs, n_non_sing);
    assert_eq!(fe_fit.absorbed_dof, n_firms + n_years - 1);

    // Build explicit full-dummy design on non-singleton rows: [x1, x2, firm_0..11, year_1..5].
    let p_dummy = 2 + n_firms + (n_years - 1);
    let mut x_dummy = Mat::<f64>::zeros(n_non_sing, p_dummy);
    for i in 0..n_non_sing {
        x_dummy[(i, 0)] = x1[i];
        x_dummy[(i, 1)] = x2[i];
        x_dummy[(i, 2 + firms[i])] = 1.0;
        if years[i] > 0 {
            x_dummy[(i, 2 + n_firms + years[i] - 1)] = 1.0;
        }
    }
    let ols_dummy =
        OlsModel::fit(x_dummy.as_ref(), &y[..n_non_sing], None).expect("explicit dummy OLS");

    for j in 0..2 {
        assert!(
            (fe_fit.coefficients[j] - ols_dummy.coefficients[j]).abs() < 1e-10,
            "beta[{j}]: fe={} vs dummy={}",
            fe_fit.coefficients[j],
            ols_dummy.coefficients[j]
        );
        assert!(
            (fe_fit.std_errors[j] - ols_dummy.std_errors[j]).abs() < 1e-10,
            "se[{j}]: fe={} vs dummy={}",
            fe_fit.std_errors[j],
            ols_dummy.std_errors[j]
        );
    }
    assert!((fe_fit.rss - ols_dummy.rss).abs() < 1e-10);
    assert!((fe_fit.df_resid - ols_dummy.df_resid).abs() < 1e-10);
    assert!(fe_fit.within_r2 > 0.9);
    assert!(fe_fit.overall_r2 > fe_fit.within_r2);

    // Formula interface y ~ x1 + x2 | firm + year matches direct fit.
    let table = Table::from_columns([
        ("y", OwnedColumn::F64(y.clone())),
        ("x1", OwnedColumn::F64(x1.clone())),
        ("x2", OwnedColumn::F64(x2.clone())),
        (
            "firm",
            OwnedColumn::I64(firms.iter().map(|&v| v as i64).collect()),
        ),
        (
            "year",
            OwnedColumn::I64(years.iter().map(|&v| v as i64).collect()),
        ),
    ])
    .expect("build table");
    let tview = table.as_view();
    let fe_form =
        FeOlsModel::fit_formula("y ~ x1 + x2 | firm + year", &tview, &FeOlsConfig::default())
            .expect("fit_formula");
    for j in 0..2 {
        assert!((fe_form.coefficients[j] - fe_fit.coefficients[j]).abs() < 1e-10);
    }

    // One-way cluster, multi-way cluster, and Driscoll-Kraay covariances all succeed cleanly.
    let cl_cfg = FeOlsConfig {
        vcov: PanelVcovSpec::OneWayCluster {
            clusters: firms.clone(),
            small_sample_correction: true,
        },
        ..FeOlsConfig::default()
    };
    let cl_fit =
        FeOlsModel::fit(&y, x_mat.as_ref(), &[&firms, &years], &cl_cfg).expect("clustered feols");
    assert!(cl_fit.std_errors[0] > 0.0 && cl_fit.std_errors[1] > 0.0);

    let dk_cfg = FeOlsConfig {
        vcov: PanelVcovSpec::DriscollKraay {
            time_ids: years.clone(),
            lags: Some(2),
        },
        ..FeOlsConfig::default()
    };
    let dk_fit = FeOlsModel::fit(&y, x_mat.as_ref(), &[&firms, &years], &dk_cfg).expect("DK feols");
    assert!(dk_fit.std_errors[0] > 0.0);
    assert!(dk_fit.summary().to_string().contains("HDFE Panel OLS"));
}

#[test]
fn random_effects_swamy_arora_and_hausman_specification() {
    let mut rng = SoRng::seed(202);
    let n_ent = 40usize;
    let t_per = 6usize;
    let n = n_ent * t_per;

    // Case A: Random effect alpha_i independent of X (RE consistent & efficient).
    let mut entity_ids = Vec::with_capacity(n);
    let mut x_vals = Vec::with_capacity(n);
    let mut y_exog = Vec::with_capacity(n);
    let mut y_endog = Vec::with_capacity(n);

    for i in 0..n_ent {
        let alpha = 2.0 * rng.standard_normal();
        for _ in 0..t_per {
            let x = rng.standard_normal();
            let u = 0.8 * rng.standard_normal();
            entity_ids.push(i);
            x_vals.push(x);
            y_exog.push(1.0 + 1.5 * x + alpha + u);
            // Correlated random effect: alpha correlates strongly with x_endog_corr = x + 0.8*alpha.
            y_endog.push(1.0 + 1.5 * (x + 0.8 * alpha) + alpha + u);
        }
    }

    let x_re = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x_vals[i] });
    let x_fe = Mat::from_fn(n, 1, |i, _| x_vals[i]);

    let re_sa = RandomEffectsModel::fit(
        &y_exog,
        x_re.as_ref(),
        &entity_ids,
        &RandomEffectsConfig::default(),
    )
    .expect("RE Swamy-Arora");
    assert!((re_sa.coefficients[1] - 1.5).abs() < 0.15);
    assert!(re_sa.sigma_alpha2 > 1.5);
    assert!(re_sa.sigma_u2 > 0.3);
    assert!(re_sa.theta_mean > 0.5 && re_sa.theta_mean < 1.0);
    assert!((re_sa.theta_min - re_sa.theta_max).abs() < 1e-12); // balanced panel

    // Verify Wallace-Hussain and Nerlove variance components run and agree closely on slopes.
    for method in [ReVarianceMethod::WallaceHussain, ReVarianceMethod::Nerlove] {
        let cfg = RandomEffectsConfig {
            method,
            ..RandomEffectsConfig::default()
        };
        let fit = RandomEffectsModel::fit(&y_exog, x_re.as_ref(), &entity_ids, &cfg)
            .expect("RE alt method");
        assert!((fit.coefficients[1] - re_sa.coefficients[1]).abs() < 0.05);
    }

    // Hausman test under valid RE: should NOT reject.
    let fe_exog = FeOlsModel::fit(
        &y_exog,
        x_fe.as_ref(),
        &[&entity_ids],
        &FeOlsConfig::default(),
    )
    .expect("FE exog");
    let re_v1 = Mat::from_fn(1, 1, |_, _| re_sa.vcov[(1, 1)]);
    let h_valid = hausman_test(
        &fe_exog.coefficients,
        fe_exog.vcov.as_ref(),
        &[re_sa.coefficients[1]],
        re_v1.as_ref(),
    )
    .expect("Hausman valid");
    assert!(h_valid.p_value > 0.05, "valid RE p={}", h_valid.p_value);

    // Hausman test when alpha_i correlates with X: MUST strongly reject RE!
    let mut rng2 = SoRng::seed(202);
    let mut x_corr = Vec::with_capacity(n);
    for _ in 0..n_ent {
        let alpha = 2.0 * rng2.standard_normal();
        for _ in 0..t_per {
            let x = rng2.standard_normal();
            let _ = rng2.standard_normal();
            x_corr.push(x + 0.8 * alpha);
        }
    }
    let x_re_c = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x_corr[i] });
    let x_fe_c = Mat::from_fn(n, 1, |i, _| x_corr[i]);
    let re_bad = RandomEffectsModel::fit(
        &y_endog,
        x_re_c.as_ref(),
        &entity_ids,
        &RandomEffectsConfig::default(),
    )
    .expect("RE endog");
    let fe_bad = FeOlsModel::fit(
        &y_endog,
        x_fe_c.as_ref(),
        &[&entity_ids],
        &FeOlsConfig::default(),
    )
    .expect("FE endog");
    let re_bad_v1 = Mat::from_fn(1, 1, |_, _| re_bad.vcov[(1, 1)]);
    let h_bad = hausman_test(
        &fe_bad.coefficients,
        fe_bad.vcov.as_ref(),
        &[re_bad.coefficients[1]],
        re_bad_v1.as_ref(),
    )
    .expect("Hausman correlated");
    assert!(h_bad.p_value < 1e-4, "correlated RE p={}", h_bad.p_value);
}

#[test]
fn first_difference_between_pooled_and_pesaran_cd() {
    let mut rng = SoRng::seed(303);
    let n_ent = 25usize;
    let t_per = 10usize;
    let n = n_ent * t_per;

    let mut entity_ids = Vec::with_capacity(n);
    let mut time_ids = Vec::with_capacity(n);
    let mut x_vals = Vec::with_capacity(n);
    let mut y_vals = Vec::with_capacity(n);
    let mut res_indep = Vec::with_capacity(n);
    let mut res_dep = Vec::with_capacity(n);

    let common_factor: Vec<f64> = (0..t_per).map(|_| 1.5 * rng.standard_normal()).collect();

    for i in 0..n_ent {
        let alpha = 3.0 * rng.standard_normal();
        for (t, &ft) in common_factor.iter().enumerate() {
            let x = rng.standard_normal();
            let e = 0.5 * rng.standard_normal();
            entity_ids.push(i);
            time_ids.push(t);
            x_vals.push(x);
            y_vals.push(alpha + 2.0 * x + e);
            res_indep.push(e);
            res_dep.push(ft + 0.5 * e);
        }
    }

    let x_fd = Mat::from_fn(n, 1, |i, _| x_vals[i]);
    let fd = FirstDifferenceModel::fit(
        &y_vals,
        x_fd.as_ref(),
        &entity_ids,
        &time_ids,
        &PanelLinearConfig::default(),
    )
    .expect("FD fit");
    assert!((fd.coefficients[0] - 2.0).abs() < 0.12);

    let x_int = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x_vals[i] });
    let btw = BetweenModel::fit(
        &y_vals,
        x_int.as_ref(),
        &entity_ids,
        &PanelLinearConfig::default(),
    )
    .expect("Between fit");
    assert_eq!(btw.n_obs, n_ent);

    let pool = PooledOlsModel::fit(&y_vals, x_int.as_ref(), &PanelLinearConfig::default())
        .expect("Pooled");
    assert_eq!(pool.n_obs, n);

    let cd_indep = pesaran_cd_test(&res_indep, &entity_ids, &time_ids).expect("CD indep");
    assert!(
        cd_indep.statistic.abs() < 3.0,
        "CD indep={}",
        cd_indep.statistic
    );

    let cd_dep = pesaran_cd_test(&res_dep, &entity_ids, &time_ids).expect("CD dep");
    assert!(cd_dep.p_value < 1e-6, "CD dep p={}", cd_dep.p_value);
}

#[test]
fn dynamic_panel_arellano_bond_and_blundell_bond_recovery() {
    let mut rng = SoRng::seed(404);
    let n_ent = 140usize;
    let t_burn = 10usize;
    let t_obs = 7usize;
    let true_rho = 0.6_f64;
    let true_beta = 1.2_f64;

    let mut y = Vec::with_capacity(n_ent * t_obs);
    let mut x = Vec::with_capacity(n_ent * t_obs);
    let mut entity_ids = Vec::with_capacity(n_ent * t_obs);
    let mut time_ids = Vec::with_capacity(n_ent * t_obs);

    for i in 0..n_ent {
        let alpha = 1.0 + 0.8 * rng.standard_normal();
        let mut y_prev = alpha / (1.0 - true_rho);
        for t in 0..(t_burn + t_obs) {
            let xt = rng.standard_normal();
            let eps = 0.6 * rng.standard_normal();
            let yt = true_rho * y_prev + true_beta * xt + alpha + eps;
            if t >= t_burn {
                y.push(yt);
                x.push(xt);
                entity_ids.push(i);
                time_ids.push(t - t_burn);
            }
            y_prev = yt;
        }
    }

    let x_mat = Mat::from_fn(y.len(), 1, |i, _| x[i]);

    // Arellano-Bond 2-step Difference GMM with Windmeijer correction.
    let ab_cfg = DynamicPanelConfig {
        method: DynamicPanelMethod::Difference,
        two_step: true,
        windmeijer: true,
        collapse: false,
        ..DynamicPanelConfig::default()
    };
    let ab = DynamicPanelGmm::fit(&y, Some(x_mat.as_ref()), &entity_ids, &time_ids, &ab_cfg)
        .expect("Arellano-Bond fit");
    assert!(
        (ab.coefficients[0] - true_rho).abs() < 0.12,
        "AB rho={}",
        ab.coefficients[0]
    );
    assert!(
        (ab.coefficients[1] - true_beta).abs() < 0.12,
        "AB beta={}",
        ab.coefficients[1]
    );
    // Windmeijer variance should generally inflate naive 2-step SEs.
    assert!(ab.std_errors[0] >= ab.vcov_naive[(0, 0)].sqrt() * 0.99);
    let j = ab.hansen_j.as_ref().expect("Hansen J present");
    assert!(j.p_value > 0.05, "Hansen J p={}", j.p_value);
    let ar1 = ab.ar1_test.as_ref().expect("AR(1) present");
    assert!(ar1.statistic < -1.96, "AR(1) z={}", ar1.statistic);
    let ar2 = ab.ar2_test.as_ref().expect("AR(2) present");
    assert!(ar2.p_value > 0.05, "AR(2) p={}", ar2.p_value);

    // Blundell-Bond System GMM with collapsed instruments.
    let bb_cfg = DynamicPanelConfig {
        method: DynamicPanelMethod::System,
        two_step: true,
        windmeijer: true,
        collapse: true,
        ..DynamicPanelConfig::default()
    };
    let bb = DynamicPanelGmm::fit(&y, Some(x_mat.as_ref()), &entity_ids, &time_ids, &bb_cfg)
        .expect("Blundell-Bond fit");
    assert!(
        (bb.coefficients[0] - true_rho).abs() < 0.12,
        "BB rho={}",
        bb.coefficients[0]
    );
    assert!(
        (bb.coefficients[1] - true_beta).abs() < 0.12,
        "BB beta={}",
        bb.coefficients[1]
    );
}

// ============================================================================
// 2. Instrumental Variables (2SLS, LIML, Fuller, GMM, CUE, HDFE, Weak-IV AR)
// ============================================================================

#[test]
fn iv_estimators_diagnostics_and_formula_hdfe() {
    let mut rng = SoRng::seed(505);
    let n = 400usize;
    let true_beta_exog = 1.0;
    let true_beta_endog = 2.0;

    let mut y = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n);
    let mut endog = Vec::with_capacity(n);
    let mut z1 = Vec::with_capacity(n);
    let mut z2 = Vec::with_capacity(n);
    let mut fe = Vec::with_capacity(n);

    let fe_vals = [-1.5, -0.5, 0.2, 0.8, 1.4, -0.2, 0.5, 1.1];
    for i in 0..n {
        let g = i % fe_vals.len();
        let x1_i = rng.standard_normal();
        let z1_i = rng.standard_normal();
        let z2_i = rng.standard_normal();
        let u_i = rng.standard_normal();
        let v_i = 0.7 * u_i + 0.5 * rng.standard_normal();
        let end_i = 0.6 * z1_i + 0.5 * z2_i + 0.3 * x1_i + 0.4 * fe_vals[g] + v_i;
        let y_i = fe_vals[g] + true_beta_exog * x1_i + true_beta_endog * end_i + u_i;

        fe.push(g);
        x1.push(x1_i);
        endog.push(end_i);
        z1.push(z1_i);
        z2.push(z2_i);
        y.push(y_i);
    }

    let x_exog = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x1[i] });
    let x_endog = Mat::from_fn(n, 1, |i, _| endog[i]);
    let z_excl = Mat::from_fn(n, 2, |i, j| if j == 0 { z1[i] } else { z2[i] });

    for est in [
        IvEstimator::TwoSls,
        IvEstimator::Liml,
        IvEstimator::Fuller(1.0),
        IvEstimator::Gmm { steps: 2 },
        IvEstimator::Cue,
    ] {
        let cfg = IvConfig {
            estimator: est,
            vcov: PanelVcovSpec::HC1,
            ..IvConfig::default()
        };
        let fit = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cfg,
        )
        .expect("IV fit");
        assert!(
            (fit.coefficients[2] - true_beta_endog).abs() < 0.25,
            "{est:?} beta_endog={}",
            fit.coefficients[2]
        );
        assert!(fit.diagnostics.cragg_donald_f > 50.0);
        assert!(fit.diagnostics.kleibergen_paap_rk_f > 40.0);
        let ov = fit.diagnostics.overid_test.as_ref().expect("overid test");
        assert!(ov.p_value > 0.05, "{est:?} overid p={}", ov.p_value);
        assert!(
            fit.diagnostics.endogeneity_test.p_value < 1e-4,
            "{est:?} endog p={}",
            fit.diagnostics.endogeneity_test.p_value
        );
        let ar_ci = fit.diagnostics.anderson_rubin_ci.expect("bounded AR CI");
        assert!(ar_ci.contains(true_beta_endog));
    }

    // Just-identified LIML == 2SLS identically (kappa == 1.0).
    let z_just = Mat::from_fn(n, 1, |i, _| z1[i]);
    let fit_2sls_j = IvModel::fit(
        &y,
        Some(x_exog.as_ref()),
        x_endog.as_ref(),
        z_just.as_ref(),
        &IvConfig::default(),
    )
    .expect("just-id 2SLS");
    let fit_liml_j = IvModel::fit(
        &y,
        Some(x_exog.as_ref()),
        x_endog.as_ref(),
        z_just.as_ref(),
        &IvConfig {
            estimator: IvEstimator::Liml,
            ..IvConfig::default()
        },
    )
    .expect("just-id LIML");
    assert!((fit_liml_j.kappa.expect("kappa") - 1.0).abs() < 1e-10);
    for j in 0..3 {
        assert!((fit_liml_j.coefficients[j] - fit_2sls_j.coefficients[j]).abs() < 1e-9);
    }

    // HDFE IV via fit_formula vs direct IvModel::fit.
    let table = Table::from_columns([
        ("y", OwnedColumn::F64(y.clone())),
        ("x1", OwnedColumn::F64(x1.clone())),
        ("endog", OwnedColumn::F64(endog.clone())),
        ("z1", OwnedColumn::F64(z1.clone())),
        ("z2", OwnedColumn::F64(z2.clone())),
        (
            "fe",
            OwnedColumn::I64(fe.iter().map(|&v| v as i64).collect()),
        ),
    ])
    .expect("IV table");
    let tview = table.as_view();
    let fit_form = IvModel::fit_formula(
        "y ~ x1 | fe | (endog ~ z1 + z2)",
        &tview,
        &IvConfig::default(),
    )
    .expect("IV fit_formula");
    let x1_only = Mat::from_fn(n, 1, |i, _| x1[i]);
    let fit_direct = IvModel::fit(
        &y,
        Some(x1_only.as_ref()),
        x_endog.as_ref(),
        z_excl.as_ref(),
        &IvConfig {
            fe_groups: Some(vec![fe]),
            ..IvConfig::default()
        },
    )
    .expect("IV direct HDFE");
    for j in 0..2 {
        assert!((fit_form.coefficients[j] - fit_direct.coefficients[j]).abs() < 1e-10);
    }
}

#[test]
fn iv_weak_instrument_anderson_rubin_detects_unbounded_set() {
    let mut rng = SoRng::seed(606);
    let n = 200usize;
    let mut y = Vec::with_capacity(n);
    let mut endog = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    for _ in 0..n {
        let zi = rng.standard_normal();
        let u = rng.standard_normal();
        // Pure noise instrument (zero relevance).
        let x = 0.001 * zi + 0.8 * u + 0.6 * rng.standard_normal();
        y.push(1.5 * x + u);
        endog.push(x);
        z.push(zi);
    }
    let x_exog = Mat::from_fn(n, 1, |_, _| 1.0);
    let x_endog = Mat::from_fn(n, 1, |i, _| endog[i]);
    let z_excl = Mat::from_fn(n, 1, |i, _| z[i]);
    let fit = IvModel::fit(
        &y,
        Some(x_exog.as_ref()),
        x_endog.as_ref(),
        z_excl.as_ref(),
        &IvConfig::default(),
    )
    .expect("weak IV fit");
    assert!(fit.diagnostics.cragg_donald_f < 3.0);
    assert!(fit.diagnostics.anderson_rubin_ci_unbounded);
    assert!(fit.diagnostics.anderson_rubin_ci.is_none());
}

// ============================================================================
// 3. Systems (SUR, 3SLS, Fama–MacBeth + Shanken + GRS)
// ============================================================================

#[test]
fn sur_three_sls_and_fama_macbeth_shanken_grs() {
    let mut rng = SoRng::seed(707);
    let n = 250usize;

    // SUR with strongly correlated errors (rho = 0.85).
    let mut y1 = Vec::with_capacity(n);
    let mut y2 = Vec::with_capacity(n);
    let mut x1 = Mat::<f64>::zeros(n, 2);
    let mut x2 = Mat::<f64>::zeros(n, 2);
    for i in 0..n {
        let a = rng.standard_normal();
        let b = rng.standard_normal();
        let e1 = rng.standard_normal();
        let e2 = 0.85 * e1 + (1.0 - 0.85_f64 * 0.85).sqrt() * rng.standard_normal();
        x1[(i, 0)] = 1.0;
        x1[(i, 1)] = a;
        x2[(i, 0)] = 1.0;
        x2[(i, 1)] = b;
        y1.push(1.0 + 2.0 * a + e1);
        y2.push(-0.5 + 3.0 * b + e2);
    }
    let eqs = [
        SystemEquation::new("eq1", &y1, x1.as_ref()),
        SystemEquation::new("eq2", &y2, x2.as_ref()),
    ];
    let sur = SurModel::fit(
        &eqs,
        &SurConfig {
            iterated: true,
            ..SurConfig::default()
        },
    )
    .expect("SUR fit");
    assert!(sur.converged);
    assert!((sur.equations[0].coefficients[1] - 2.0).abs() < 0.15);
    assert!((sur.equations[1].coefficients[1] - 3.0).abs() < 0.15);
    assert!(sur.breusch_pagan_lm.p_value < 1e-6);
    // SUR slope SE must be strictly tighter than equation-by-equation OLS under strong rho = 0.85.
    let ols1 = OlsModel::fit(x1.as_ref(), &y1, None).expect("OLS eq1");
    assert!(sur.equations[0].std_errors[1] < ols1.std_errors[1]);

    // 3SLS simultaneous system.
    let mut z_sys = Mat::<f64>::zeros(n, 3);
    let mut end1 = Vec::with_capacity(n);
    let mut end2 = Vec::with_capacity(n);
    let mut y3_1 = Vec::with_capacity(n);
    let mut y3_2 = Vec::with_capacity(n);
    for i in 0..n {
        let z1 = rng.standard_normal();
        let z2 = rng.standard_normal();
        let u1 = rng.standard_normal();
        let u2 = 0.6 * u1 + 0.8 * rng.standard_normal();
        let e1 = 0.8 * z1 + 0.3 * z2 + 0.5 * u1 + 0.4 * rng.standard_normal();
        let e2 = 0.3 * z1 + 0.8 * z2 + 0.5 * u2 + 0.4 * rng.standard_normal();
        z_sys[(i, 0)] = 1.0;
        z_sys[(i, 1)] = z1;
        z_sys[(i, 2)] = z2;
        end1.push(e1);
        end2.push(e2);
        y3_1.push(1.0 + 1.8 * e1 + u1);
        y3_2.push(-0.5 + 2.2 * e2 + u2);
    }
    let x3_1 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { end1[i] });
    let x3_2 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { end2[i] });
    let eqs_3sls = [
        SystemEquation::new("s1", &y3_1, x3_1.as_ref()),
        SystemEquation::new("s2", &y3_2, x3_2.as_ref()),
    ];
    let tsls =
        ThreeSlsModel::fit(&eqs_3sls, z_sys.as_ref(), &SurConfig::default()).expect("3SLS fit");
    assert!((tsls.equations[0].coefficients[1] - 1.8).abs() < 0.25);
    assert!((tsls.equations[1].coefficients[1] - 2.2).abs() < 0.25);

    // Fama-MacBeth + Shanken + GRS on 1-factor CAPM.
    let t_len = 180usize;
    let n_assets = 12usize;
    let true_betas: Vec<f64> = (0..n_assets).map(|i| 0.5 + 0.12 * (i as f64)).collect();
    let true_lambda = 0.08_f64;
    let mut factors = Mat::<f64>::zeros(t_len, 1);
    let mut returns_capm = Mat::<f64>::zeros(t_len, n_assets);
    let mut returns_mispriced = Mat::<f64>::zeros(t_len, n_assets);
    let time_ids: Vec<usize> = (0..t_len).collect();

    for t in 0..t_len {
        let f_t = true_lambda + 0.05 * rng.standard_normal();
        factors[(t, 0)] = f_t;
        for (i, &bi) in true_betas.iter().enumerate() {
            let eps = 0.03 * rng.standard_normal();
            returns_capm[(t, i)] = bi * f_t + eps;
            let alpha_i = if i.is_multiple_of(2) { 0.02 } else { -0.02 };
            returns_mispriced[(t, i)] = alpha_i + bi * f_t + eps;
        }
    }

    let fm = FamaMacBeth::fit(
        returns_capm.as_ref(),
        factors.as_ref(),
        &time_ids,
        &FamaMacBethConfig {
            se_method: FamaMacBethSeMethod::Shanken,
            ..FamaMacBethConfig::default()
        },
    )
    .expect("FamaMacBeth fit");
    assert!((fm.risk_premia[1] - true_lambda).abs() < 0.03);
    assert!(fm.shanken_factor > 0.0);
    let grs_ok = fm.grs_test.as_ref().expect("GRS present");
    assert!(grs_ok.p_value > 0.05, "valid CAPM GRS p={}", grs_ok.p_value);

    let fm_bad = FamaMacBeth::fit(
        returns_mispriced.as_ref(),
        factors.as_ref(),
        &time_ids,
        &FamaMacBethConfig::default(),
    )
    .expect("FamaMacBeth mispriced");
    let grs_bad = fm_bad.grs_test.as_ref().expect("GRS mispriced");
    assert!(
        grs_bad.p_value < 1e-4,
        "mispriced GRS p={}",
        grs_bad.p_value
    );
}

// ============================================================================
// 4. Staggered DiD (Callaway–Sant'Anna, Sun–Abraham, Borusyak, EventStudy, HonestDiD)
// ============================================================================

#[test]
fn staggered_did_cs_sa_borusyak_event_study_and_honest_did() {
    let mut rng = SoRng::seed(808);
    let n_units = 90usize; // 30 cohort g=3, 30 cohort g=5, 30 never-treated
    let n_times = 7usize; // t = 0..6

    let mut y = Vec::with_capacity(n_units * n_times);
    let mut unit_id = Vec::with_capacity(n_units * n_times);
    let mut time_id = Vec::with_capacity(n_units * n_times);
    let mut first_treat = Vec::with_capacity(n_units * n_times);
    let mut cov_vals = Vec::with_capacity(n_units * n_times);

    for u in 0..n_units {
        let ft = if u < 30 {
            Some(3usize)
        } else if u < 60 {
            Some(5usize)
        } else {
            None
        };
        let x_u = rng.standard_normal() + if ft.is_some() { 0.4 } else { -0.4 };
        let alpha_u = 1.0 + 0.5 * x_u + 0.5 * rng.standard_normal();
        for t in 0..n_times {
            // Conditional parallel trends depending on x_u.
            let time_fe = 0.4 * (t as f64) + 0.3 * (t as f64) * x_u;
            let treat_eff = match ft {
                Some(3) if t >= 3 => 2.0,
                Some(5) if t >= 5 => 4.0,
                _ => 0.0,
            };
            let eps = 0.4 * rng.standard_normal();
            y.push(alpha_u + time_fe + treat_eff + eps);
            unit_id.push(u);
            time_id.push(t);
            first_treat.push(ft);
            cov_vals.push(x_u);
        }
    }

    let cov_mat = Mat::from_fn(y.len(), 1, |i, _| cov_vals[i]);

    // Callaway-Sant'Anna OR, IPW, and DoublyRobust with covariates.
    for method in [
        DidEstMethod::OutcomeRegression,
        DidEstMethod::IpWeighting,
        DidEstMethod::DoublyRobust,
    ] {
        let cfg = CallawaySantAnnaConfig {
            control_group: ControlGroup::NeverTreated,
            method,
            n_boot: 199,
            seed: 42,
            ..CallawaySantAnnaConfig::default()
        };
        let cs = CallawaySantAnna::fit(
            &y,
            &unit_id,
            &time_id,
            &first_treat,
            Some(cov_mat.as_ref()),
            &cfg,
        )
        .expect("Callaway-Sant'Anna fit");
        assert!(cs.crit_val >= 1.95);
        let grp = cs.aggregate(DidAggregation::Group).expect("Group agg");
        assert_eq!(grp.entries.len(), 2);
        assert!(
            (grp.entries[0].att - 2.0).abs() < 0.35,
            "{method:?} g=3 att={}",
            grp.entries[0].att
        );
        assert!(
            (grp.entries[1].att - 4.0).abs() < 0.35,
            "{method:?} g=5 att={}",
            grp.entries[1].att
        );
        let dyn_agg = cs.aggregate(DidAggregation::Dynamic).expect("Dynamic agg");
        assert!(!dyn_agg.entries.is_empty());
        let simple = cs.aggregate(DidAggregation::Simple).expect("Simple agg");
        assert!(simple.overall_att > 2.2 && simple.overall_att < 3.2);
        let cal = cs
            .aggregate(DidAggregation::Calendar)
            .expect("Calendar agg");
        assert!(!cal.entries.is_empty());
    }

    // Parallel trends without covariate trend for Sun-Abraham, Borusyak, and EventStudy.
    let mut y_pt = Vec::with_capacity(n_units * n_times);
    for u in 0..n_units {
        let ft = if u < 30 {
            Some(3usize)
        } else if u < 60 {
            Some(5usize)
        } else {
            None
        };
        let alpha_u = 0.1 * (u as f64);
        for t in 0..n_times {
            let time_fe = 0.5 * (t as f64);
            let eff = match ft {
                Some(3) if t >= 3 => 2.0,
                Some(5) if t >= 5 => 4.0,
                _ => 0.0,
            };
            let eps = 0.3 * rng.standard_normal();
            y_pt.push(alpha_u + time_fe + eff + eps);
        }
    }

    let sa = SunAbraham::fit(
        &y_pt,
        &unit_id,
        &time_id,
        &first_treat,
        &SunAbrahamConfig::default(),
    )
    .expect("SunAbraham fit");
    // Overall post-treatment average across e=0..3 blends g=3 (2.0) and g=5 (4.0).
    assert!(sa.overall_att > 2.0 && sa.overall_att < 3.2);
    if let Some(ref pt) = sa.pretrend_test {
        assert!(pt.p_value > 0.05, "SA pretrend p={}", pt.p_value);
    }

    let bjs = BorusyakImputation::fit(
        &y_pt,
        &unit_id,
        &time_id,
        &first_treat,
        &BorusyakConfig::default(),
    )
    .expect("BorusyakImputation fit");
    // True observation-weighted ATT: (30*4*2.0 + 30*2*4.0) / (30*4 + 30*2) = 480 / 180 = 2.6667.
    assert!(
        (bjs.overall_att - (8.0 / 3.0)).abs() < 0.25,
        "BJS overall_att={}",
        bjs.overall_att
    );
    assert!(bjs.overall_se > 0.0);
    assert_eq!(bjs.n_treated_unidentified, 0);

    let es = EventStudy::fit(
        &y_pt,
        &unit_id,
        &time_id,
        &first_treat,
        &EventStudyConfig::default(),
    )
    .expect("EventStudy fit");
    assert!(es.pretrend_test.is_some());

    // HonestDiD sensitivity bounds (RM & SD).
    let beta_hat = [0.05, -0.04, 1.5, 1.8]; // 2 pre, 2 post
    let vcov_es = Mat::from_fn(4, 4, |i, j| if i == j { 0.04 } else { 0.0 });
    let l_vec = [1.0, 0.0];

    let rm0 = HonestDidSensitivity::compute(
        &beta_hat,
        vcov_es.as_ref(),
        2,
        &l_vec,
        HonestDidMethod::RelativeMagnitudes { m_bar: 0.0 },
        0.05,
    )
    .expect("HonestDiD RM(0)");
    assert!((rm0.identified_set_lower - 1.5).abs() < 1e-10);
    assert!((rm0.identified_set_upper - 1.5).abs() < 1e-10);

    let rm1 = HonestDidSensitivity::compute(
        &beta_hat,
        vcov_es.as_ref(),
        2,
        &l_vec,
        HonestDidMethod::RelativeMagnitudes { m_bar: 1.0 },
        0.05,
    )
    .expect("HonestDiD RM(1)");
    assert!(rm1.identified_set_lower < rm0.identified_set_lower);
    assert!(rm1.identified_set_upper > rm0.identified_set_upper);
    assert!(rm1.breakdown_m.expect("RM breakdown") > 1.0);

    let sd = HonestDidSensitivity::compute(
        &beta_hat,
        vcov_es.as_ref(),
        2,
        &l_vec,
        HonestDidMethod::Smoothness { m: 0.1 },
        0.05,
    )
    .expect("HonestDiD SD(0.1)");
    assert!(sd.identified_set_upper >= sd.identified_set_lower);
    assert!(sd.breakdown_m.expect("SD breakdown") > 0.1);
}

// ============================================================================
// 5. Synthetic Control, SDID, and Augmented SCM
// ============================================================================

#[test]
fn synth_control_sdid_and_augmented_scm_recovery() {
    let mut rng = SoRng::seed(909);
    let n_units = 10usize;
    let t_pre = 12usize;
    let t_post = 6usize;
    let t_total = t_pre + t_post;

    // Donors follow diverse latent factor trajectories; unit 0 is 0.6 * unit 1 + 0.4 * unit 2 + ATT.
    let f1: Vec<f64> = (0..t_total)
        .map(|t| (0.3 * (t as f64)).sin() * 3.0)
        .collect();
    let f2: Vec<f64> = (0..t_total).map(|t| 0.25 * (t as f64)).collect();
    let mut y_panel = Mat::<f64>::zeros(n_units, t_total);

    for u in 1..n_units {
        let load1 = ((u as f64) - 4.0) * 0.5;
        let load2 = 1.0 + 0.3 * (u as f64);
        for t in 0..t_total {
            y_panel[(u, t)] = load1 * f1[t] + load2 * f2[t] + 0.05 * rng.standard_normal();
        }
    }
    let true_att = 3.5;
    for t in 0..t_total {
        let base = 0.6 * y_panel[(1, t)] + 0.4 * y_panel[(2, t)];
        y_panel[(0, t)] = base + if t >= t_pre { true_att } else { 0.0 };
    }

    let scm = SyntheticControl::fit(y_panel.as_ref(), 0, t_pre, &SynthConfig::default())
        .expect("SCM fit");
    assert!((scm.att - true_att).abs() < 0.05, "SCM att={}", scm.att);
    assert!(scm.pre_rmspe < 0.05);
    assert!((scm.weights.iter().sum::<f64>() - 1.0).abs() < 1e-10);
    assert!(scm.weights.iter().all(|&w| w >= -1e-12));
    assert!(
        scm.placebo_p_value.expect("placebo p") <= 0.15,
        "placebo p={:?}",
        scm.placebo_p_value
    );

    // SDID with 2 treated units (test Placebo, Jackknife, and Bootstrap SEs).
    let mut y_sdid = y_panel.clone();
    for t in 0..t_total {
        let base_9 = 0.5 * y_panel[(1, t)] + 0.5 * y_panel[(3, t)] + 2.0; // constant level shift!
        y_sdid[(9, t)] = base_9 + if t >= t_pre { true_att } else { 0.0 };
    }
    for se_method in [
        SdidSeMethod::Placebo,
        SdidSeMethod::Jackknife,
        SdidSeMethod::Bootstrap,
    ] {
        let cfg = SdidConfig {
            se_method,
            n_reps: 50,
            seed: 42,
            ..SdidConfig::default()
        };
        let sdid = SyntheticDid::fit(y_sdid.as_ref(), &[0, 9], t_pre, &cfg).expect("SDID fit");
        assert!(
            (sdid.att - true_att).abs() < 0.25,
            "SDID({se_method:?}) att={}",
            sdid.att
        );
        assert!((sdid.unit_weights.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        assert!((sdid.time_weights.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        assert!(sdid.std_error >= 0.0 && sdid.std_error.is_finite());
    }

    // Augmented SCM when treated unit lies outside the convex hull of donors (1.4*u1 - 0.4*u2).
    let mut y_hull = y_panel.clone();
    for t in 0..t_total {
        let base = 1.4 * y_panel[(1, t)] - 0.4 * y_panel[(2, t)];
        y_hull[(0, t)] = base + if t >= t_pre { true_att } else { 0.0 };
    }
    let ascm =
        AugmentedSynth::fit(y_hull.as_ref(), 0, t_pre, &AugSynthConfig::default()).expect("ASCM");
    assert!((ascm.ascm_weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    assert!(ascm.l2_imbalance_ascm < ascm.l2_imbalance_scm);
    assert!((ascm.att - true_att).abs() < 0.25, "ASCM att={}", ascm.att);
}

// ============================================================================
// 6. Regression Discontinuity (Sharp, Fuzzy, CCT Robust CI, Density Test)
// ============================================================================

#[test]
fn rdd_sharp_fuzzy_and_cjm_density_manipulation_test() {
    let mut rng = SoRng::seed(1010);
    let n = 800usize;
    let cutoff = 0.0_f64;
    let true_tau = 3.0_f64;

    let mut r_var = Vec::with_capacity(n);
    let mut y_sharp = Vec::with_capacity(n);
    let mut d_fuzzy = Vec::with_capacity(n);
    let mut y_fuzzy = Vec::with_capacity(n);

    for _ in 0..n {
        let x = rng.uniform(-2.0, 2.0).expect("uniform x");
        let eps = 0.6 * rng.standard_normal();
        let m_x = 1.0 + 0.8 * x + 0.4 * x * x;
        let above = if x >= cutoff { 1.0 } else { 0.0 };

        // Sharp outcome.
        y_sharp.push(m_x + true_tau * above + eps);

        // Fuzzy compliance: P(D=1 | x < 0) = 0.2, P(D=1 | x >= 0) = 0.7 => jump = 0.5, LATE = 4.0.
        let p_treat = if x >= cutoff { 0.7 } else { 0.2 };
        let d_i = if rng.next_f64() < p_treat { 1.0 } else { 0.0 };
        y_fuzzy.push(m_x + 4.0 * d_i + eps);

        r_var.push(x);
        d_fuzzy.push(d_i);
    }

    // Sharp RDD: local linear (p=1) and local quadratic (p=2), Triangular & Epanechnikov kernels.
    for (p, kernel) in [(1, RddKernel::Triangular), (2, RddKernel::Epanechnikov)] {
        let cfg = RddConfig {
            poly_order: p,
            kernel,
            ..RddConfig::default()
        };
        let fit = RddModel::fit(&y_sharp, &r_var, None, cutoff, &cfg).expect("Sharp RDD fit");
        assert!(
            (fit.tau_bias_corrected - true_tau).abs() < 0.45,
            "Sharp RDD(p={p}, {kernel:?}) tau_bc={}",
            fit.tau_bias_corrected
        );
        assert!(
            fit.ci_robust.contains(true_tau),
            "Sharp RDD robust CI {:?} missed {true_tau}",
            fit.ci_robust
        );
        assert!(fit.se_robust > 0.0 && fit.se_conventional > 0.0);
        assert!(
            fit.summary()
                .to_string()
                .contains("Regression Discontinuity")
        );
    }

    // Fuzzy RDD (LATE = 4.0, first-stage jump = 0.5).
    let fuzzy = RddModel::fit(
        &y_fuzzy,
        &r_var,
        Some(&d_fuzzy),
        cutoff,
        &RddConfig::default(),
    )
    .expect("Fuzzy RDD fit");
    assert!(fuzzy.is_fuzzy);
    let fs_jump = fuzzy.first_stage_jump.expect("first-stage jump");
    assert!((fs_jump - 0.5).abs() < 0.15, "fs_jump={fs_jump}");
    assert!(
        (fuzzy.tau_bias_corrected - 4.0).abs() < 0.8,
        "Fuzzy tau_bc={}",
        fuzzy.tau_bias_corrected
    );
    assert!(fuzzy.ci_robust.contains(4.0));

    // CJM (2020) density test: no manipulation (uniform on [-2, 2]).
    let dens_ok = rdd_density_test(&r_var, cutoff).expect("CJM smooth density");
    assert!(
        (dens_ok.density_left - 0.25).abs() < 0.12,
        "f_left={}",
        dens_ok.density_left
    );
    assert!(
        (dens_ok.density_right - 0.25).abs() < 0.12,
        "f_right={}",
        dens_ok.density_right
    );
    assert!(
        dens_ok.p_value > 0.05,
        "smooth density p={}",
        dens_ok.p_value
    );

    // CJM (2020) density test: clear sorting manipulation right of cutoff (3x density jump).
    let mut r_manip = Vec::with_capacity(1200);
    for _ in 0..300 {
        r_manip.push(rng.uniform(-2.0, 0.0).expect("left draw"));
    }
    for _ in 0..900 {
        r_manip.push(rng.uniform(0.0, 2.0).expect("right draw"));
    }
    let dens_bad = rdd_density_test(&r_manip, cutoff).expect("CJM manipulated density");
    assert!(dens_bad.density_right > dens_bad.density_left);
    assert!(
        dens_bad.p_value < 1e-3,
        "manipulated density p={}",
        dens_bad.p_value
    );
}

// ============================================================================
// 8. HDFE Bug H1/H2, PreparedFeOls Preconditions (C1a-C4), & Multi-Outcome Parity
// ============================================================================

/// Exact small-sample dummy-variable OLS/WLS oracle with iterative Correia singleton pruning.
fn exact_dummy_fe_oracle(
    y: &[f64],
    x: &Mat<f64>,
    fe_groups: &[&[usize]],
    weights: Option<&[f64]>,
    drop_singletons: bool,
) -> (Vec<f64>, Vec<f64>, usize, usize, usize) {
    let n = y.len();
    let p = x.ncols();
    let mut active: Vec<bool> = match weights {
        Some(w) => w.iter().map(|&wi| wi > 0.0).collect(),
        None => vec![true; n],
    };

    if drop_singletons {
        loop {
            let mut dropped = 0usize;
            for &grp in fe_groups {
                let mut counts = std::collections::BTreeMap::<usize, usize>::new();
                for (i, &g) in grp.iter().enumerate() {
                    if active[i] {
                        *counts.entry(g).or_insert(0) += 1;
                    }
                }
                for (i, &g) in grp.iter().enumerate() {
                    if active[i] && counts[&g] <= 1 {
                        active[i] = false;
                        dropped += 1;
                    }
                }
            }
            if dropped == 0 {
                break;
            }
        }
    }

    let act_idx: Vec<usize> = active
        .iter()
        .enumerate()
        .filter_map(|(i, &a)| a.then_some(i))
        .collect();
    let n_act = act_idx.len();
    let n_sing = match weights {
        Some(w) => active
            .iter()
            .zip(w.iter())
            .filter(|&(&a, &wi)| !a && wi > 0.0)
            .count(),
        None => n - n_act,
    };

    let mut d_cols: Vec<Vec<f64>> = Vec::new();
    for &grp in fe_groups {
        let mut levels: Vec<usize> = act_idx.iter().map(|&i| grp[i]).collect();
        levels.sort_unstable();
        levels.dedup();
        for lvl in levels {
            d_cols.push(
                act_idx
                    .iter()
                    .map(|&i| if grp[i] == lvl { 1.0 } else { 0.0 })
                    .collect(),
            );
        }
    }

    let sw: Vec<f64> = match weights {
        Some(w) => act_idx.iter().map(|&i| w[i].sqrt()).collect(),
        None => vec![1.0; n_act],
    };
    let d_w = Mat::from_fn(n_act, d_cols.len(), |r, c| sw[r] * d_cols[c][r]);
    let qr_d = ColPivQrSolver::factor(d_w.as_ref(), Some(1e-12)).expect("dummy QR");
    let absorbed_dof = qr_d.rank();

    // Residualize X and y against D via dummy QR (exact weighted FWL projection).
    let d_raw = Mat::from_fn(n_act, d_cols.len(), |r, c| d_cols[c][r]);
    let residualize = |col: &[f64]| -> Vec<f64> {
        let col_w: Vec<f64> = col.iter().zip(sw.iter()).map(|(&v, &s)| s * v).collect();
        let gamma = qr_d.solve_ls(col_ref_from_slice(&col_w)).expect("proj ls");
        (0..n_act)
            .map(|r| {
                let mut fit = 0.0_f64;
                for c in 0..d_cols.len() {
                    fit += d_raw[(r, c)] * gamma[c];
                }
                col[r] - fit
            })
            .collect()
    };

    let y_act: Vec<f64> = act_idx.iter().map(|&i| y[i]).collect();
    let y_til = residualize(&y_act);
    let mut x_til_cols = Vec::with_capacity(p);
    for j in 0..p {
        let xj: Vec<f64> = act_idx.iter().map(|&i| x[(i, j)]).collect();
        x_til_cols.push(residualize(&xj));
    }
    let x_til_w = Mat::from_fn(n_act, p, |r, c| sw[r] * x_til_cols[c][r]);
    let y_til_w: Vec<f64> = y_til.iter().zip(sw.iter()).map(|(&v, &s)| s * v).collect();
    let qr_x = ColPivQrSolver::factor(x_til_w.as_ref(), None).expect("x_tilde QR");
    let beta_col = qr_x
        .solve_ls(col_ref_from_slice(&y_til_w))
        .expect("beta ls");
    let beta: Vec<f64> = (0..p).map(|j| beta_col[j]).collect();
    let xtx_inv = qr_x.xtx_pinv().expect("xtx_pinv");

    let mut rss = 0.0_f64;
    for r in 0..n_act {
        let mut fit = 0.0_f64;
        for j in 0..p {
            fit += x_til_cols[j][r] * beta[j];
        }
        let e = y_til[r] - fit;
        let wi = weights.map_or(1.0, |w| w[act_idx[r]]);
        rss += wi * e * e;
    }
    let df_resid = (n_act - qr_x.rank() - absorbed_dof) as f64;
    let sig2 = rss / df_resid;
    let se: Vec<f64> = (0..p).map(|j| (sig2 * xtx_inv[(j, j)]).sqrt()).collect();

    (beta, se, n_act, n_sing, absorbed_dof)
}

fn assert_feols_fit_close(got: &FeOlsFit, expected: &FeOlsFit, tol: f64, ctx: &str) {
    assert_eq!(got.n_obs_input, expected.n_obs_input, "{ctx}: n_obs_input");
    assert_eq!(got.n_obs, expected.n_obs, "{ctx}: n_obs");
    assert_eq!(
        got.n_singletons_dropped, expected.n_singletons_dropped,
        "{ctx}: n_singletons_dropped"
    );
    assert_eq!(got.active_mask, expected.active_mask, "{ctx}: active_mask");
    assert_eq!(got.rank, expected.rank, "{ctx}: rank");
    assert_eq!(
        got.absorbed_dof, expected.absorbed_dof,
        "{ctx}: absorbed_dof"
    );
    assert_eq!(
        got.connected_components, expected.connected_components,
        "{ctx}: connected_components"
    );
    assert_eq!(got.vcov_kind, expected.vcov_kind, "{ctx}: vcov_kind");
    assert!(
        (got.df_resid - expected.df_resid).abs() <= tol,
        "{ctx}: df_resid"
    );
    assert!((got.df_t - expected.df_t).abs() <= tol, "{ctx}: df_t");
    for j in 0..expected.coefficients.len() {
        let b_scale = expected.coefficients[j].abs().max(1.0);
        assert!(
            (got.coefficients[j] - expected.coefficients[j]).abs() <= tol * b_scale,
            "{ctx}: coef[{j}] got={} exp={}",
            got.coefficients[j],
            expected.coefficients[j]
        );
        let se_scale = expected.std_errors[j].abs().max(1.0);
        assert!(
            (got.std_errors[j] - expected.std_errors[j]).abs() <= tol * se_scale,
            "{ctx}: se[{j}] got={} exp={}",
            got.std_errors[j],
            expected.std_errors[j]
        );
        let t_scale = expected.t_values[j].abs().max(1.0);
        assert!(
            (got.t_values[j] - expected.t_values[j]).abs() <= tol * t_scale,
            "{ctx}: t[{j}] got={} exp={}",
            got.t_values[j],
            expected.t_values[j]
        );
        assert!(
            (got.p_values[j] - expected.p_values[j]).abs() <= tol,
            "{ctx}: p[{j}] got={} exp={}",
            got.p_values[j],
            expected.p_values[j]
        );
        for k in 0..expected.coefficients.len() {
            let v_scale = expected.vcov[(j, k)].abs().max(1.0);
            assert!(
                (got.vcov[(j, k)] - expected.vcov[(j, k)]).abs() <= tol * v_scale,
                "{ctx}: vcov[{j},{k}] got={} exp={}",
                got.vcov[(j, k)],
                expected.vcov[(j, k)]
            );
        }
    }
    let rss_scale = expected.rss.abs().max(1.0);
    assert!(
        (got.rss - expected.rss).abs() <= tol * rss_scale,
        "{ctx}: rss got={} exp={}",
        got.rss,
        expected.rss
    );
    let sig_scale = expected.sigma.abs().max(1.0);
    assert!(
        (got.sigma - expected.sigma).abs() <= tol * sig_scale,
        "{ctx}: sigma got={} exp={}",
        got.sigma,
        expected.sigma
    );
    assert!(
        (got.within_r2 - expected.within_r2).abs() <= tol,
        "{ctx}: within_r2"
    );
    assert!(
        (got.adj_within_r2 - expected.adj_within_r2).abs() <= tol,
        "{ctx}: adj_within_r2"
    );
    assert!(
        (got.overall_r2 - expected.overall_r2).abs() <= tol,
        "{ctx}: overall_r2"
    );
    let f_scale = expected.f_statistic.abs().max(1.0);
    assert!(
        (got.f_statistic - expected.f_statistic).abs() <= tol * f_scale,
        "{ctx}: f_statistic"
    );
}

#[test]
fn test_bug_h1_hdfe_scale_equivariance() {
    let mut rng = SoRng::seed(42);
    let n = 40usize;
    let firms: Vec<usize> = (0..n).map(|i| i / 4).collect();
    let years: Vec<usize> = (0..n).map(|i| i % 4).collect();
    let u_t = [-3.0, 1.0, -1.0, 3.0];

    let mut x_vec = Vec::with_capacity(n);
    let mut y_vec = Vec::with_capacity(n);
    for i in 0..n {
        let u_f = -2.0 + 4.0 * (firms[i] as f64) / 9.0;
        let t_eff = u_t[years[i]];
        let xi = 0.8 * t_eff + 0.3 * rng.standard_normal();
        let yi = 2.5 * xi + u_f + 4.0 * t_eff + 0.1 * rng.standard_normal();
        x_vec.push(xi);
        y_vec.push(yi);
    }
    let x_base = Mat::from_fn(n, 1, |i, _| x_vec[i]);
    let cfg = FeOlsConfig {
        hdfe_tol: 1e-12,
        ..FeOlsConfig::default()
    };

    let (oracle_b, oracle_se, _, _, _) =
        exact_dummy_fe_oracle(&y_vec, &x_base, &[&firms, &years], None, true);
    let base_fit =
        FeOlsModel::fit(&y_vec, x_base.as_ref(), &[&firms, &years], &cfg).expect("base FeOls fit");
    assert!((base_fit.coefficients[0] - oracle_b[0]).abs() <= 1e-11);
    assert!((base_fit.std_errors[0] - oracle_se[0]).abs() <= 1e-11);

    let prepared_base =
        FeOlsModel::prepare(x_base.as_ref(), &[&firms, &years], &cfg).expect("prepare base");

    for &alpha in &[1e-15_f64, 1e-12, 1.0, 1e12] {
        // 1. Joint scaling (X, y) -> alpha * (X, y): coefficients, std_errors, and t_values invariant.
        let x_s = Mat::from_fn(n, 1, |i, _| alpha * x_vec[i]);
        let y_s: Vec<f64> = y_vec.iter().map(|&v| alpha * v).collect();
        let fit_joint =
            FeOlsModel::fit(&y_s, x_s.as_ref(), &[&firms, &years], &cfg).expect("joint scaled fit");
        assert!(
            (fit_joint.coefficients[0] - base_fit.coefficients[0]).abs() <= 1e-11,
            "joint alpha={alpha:e}: beta={} vs {}",
            fit_joint.coefficients[0],
            base_fit.coefficients[0]
        );
        assert!(
            (fit_joint.std_errors[0] - base_fit.std_errors[0]).abs() <= 1e-11,
            "joint alpha={alpha:e}: se={} vs {}",
            fit_joint.std_errors[0],
            base_fit.std_errors[0]
        );
        assert!(
            (fit_joint.t_values[0] - base_fit.t_values[0]).abs()
                <= 1e-11 * base_fit.t_values[0].abs().max(1.0),
            "joint alpha={alpha:e}: t={} vs {}",
            fit_joint.t_values[0],
            base_fit.t_values[0]
        );

        // 2. Outcome-only scaling (X, y) -> (X, alpha * y): coef & SE scale by |alpha|, t_values invariant.
        let fit_y = prepared_base
            .fit_outcome(&y_s, None)
            .expect("outcome-scaled prepared fit");
        let b_rel = (fit_y.coefficients[0] - alpha * base_fit.coefficients[0]).abs()
            / (alpha.abs() * base_fit.coefficients[0].abs());
        let se_rel = (fit_y.std_errors[0] - alpha.abs() * base_fit.std_errors[0]).abs()
            / (alpha.abs() * base_fit.std_errors[0].abs());
        let t_rel =
            (fit_y.t_values[0] - base_fit.t_values[0]).abs() / base_fit.t_values[0].abs().max(1.0);
        assert!(
            b_rel <= 1e-11,
            "outcome alpha={alpha:e}: coef rel_err={b_rel:.3e}"
        );
        assert!(
            se_rel <= 1e-11,
            "outcome alpha={alpha:e}: se rel_err={se_rel:.3e}"
        );
        assert!(
            t_rel <= 1e-11,
            "outcome alpha={alpha:e}: t rel_err={t_rel:.3e}"
        );
    }
}

#[test]
fn test_bug_h2_hdfe_subnormal_weight_guard() {
    let g = [0usize, 0, 1, 1];
    let x = Mat::from_fn(4, 1, |i, _| [1.0, 2.0, 3.0, 5.0][i]);
    let y = [1.0, 2.2, 2.9, 5.1];
    let cfg_sub = FeOlsConfig {
        weights: Weights::Analytic(vec![1e-315, 1e-315, 1.0, 1.0]),
        ..FeOlsConfig::default()
    };
    let err = FeOlsModel::fit(&y, x.as_ref(), &[&g], &cfg_sub).unwrap_err();
    assert!(matches!(err, SoError::NumericalInstability(_)));

    // Proportional subnormal rescaling via PreparedFeOls::fit_outcome_with_config is also guarded.
    let prepared = FeOlsModel::prepare(x.as_ref(), &[&g], &FeOlsConfig::default()).expect("prep");
    let cfg_all_sub = FeOlsConfig {
        weights: Weights::Analytic(vec![1e-315; 4]),
        ..FeOlsConfig::default()
    };
    let err_prop = prepared
        .fit_outcome_with_config(&y, &cfg_all_sub)
        .unwrap_err();
    assert!(matches!(err_prop, SoError::NumericalInstability(_)));
}

#[test]
fn test_hdfe_prepared_preconditions_c1_to_c4() {
    // Canonical 11-row 2-way panel exposing C1a, C1b, C1c, C2, and C3.
    let firms = [0usize, 0, 1, 1, 1, 2, 2, 3, 3, 0, 0];
    let years = [0usize, 1, 0, 1, 2, 2, 3, 3, 2, 0, 1];
    let x_vals = [1.0, 2.0, 0.5, 15.0, 4.0, -1.0, 2.0, 1.5, -0.5, 0.0, 1.0];
    let y1 = [2.0, 4.1, 1.2, 31.0, 8.5, -1.5, 3.8, 3.1, -0.9, 0.2, 2.1];
    let x = Mat::from_fn(11, 1, |i, _| x_vals[i]);
    let cfg = FeOlsConfig {
        hdfe_tol: 1e-12,
        ..FeOlsConfig::default()
    };

    let prepared_full: PreparedFeOls =
        FeOlsModel::prepare(x.as_ref(), &[&firms, &years], &cfg).expect("prepare full");
    assert_eq!(prepared_full.n_obs_input(), 11);
    assert_eq!(prepared_full.n_obs(), 11);
    assert_eq!(prepared_full.n_singletons_dropped(), 0);
    assert_eq!(prepared_full.connected_components(), 1);
    assert_eq!(prepared_full.absorbed_dof(), 7);
    assert_eq!(prepared_full.rank(), 1);
    assert_eq!(prepared_full.n_features(), 1);
    assert_eq!(prepared_full.hdfe_tol(), 1e-12);
    assert_eq!(prepared_full.x_demean_iterations().len(), 1);

    // C1a: NaN on bipartite bridge row 4 splits components 1 -> 2 and drops absorbed_dof 7 -> 6.
    let mut y_c1a = y1;
    y_c1a[4] = f64::NAN;
    assert!(matches!(
        prepared_full.fit_outcome(&y_c1a, None),
        Err(SoError::NonFiniteInput { index: 4, .. })
    ));
    assert!(matches!(
        FeOlsModel::fit_multi(
            &[&y1, &y_c1a],
            x.as_ref(),
            &[&firms, &years],
            &cfg,
            MissingPolicy::Raise
        ),
        Err(SoError::NonFiniteInput { index: 4, .. })
    ));
    let fits_c1a = FeOlsModel::fit_multi(
        &[&y1, &y_c1a],
        x.as_ref(),
        &[&firms, &years],
        &cfg,
        MissingPolicy::Omit,
    )
    .expect("C1a common-sample fit_multi");
    assert_eq!(fits_c1a[1].n_obs_input, 11);
    assert_eq!(fits_c1a[1].n_obs, 10);
    assert_eq!(fits_c1a[1].connected_components, 2);
    assert_eq!(fits_c1a[1].absorbed_dof, 6);
    assert!(!fits_c1a[1].active_mask[4]);
    let keep_c1a: Vec<usize> = (0..11).filter(|&i| i != 4).collect();
    let x_c1a = Mat::from_fn(10, 1, |r, _| x_vals[keep_c1a[r]]);
    let y_c1a_sub: Vec<f64> = keep_c1a.iter().map(|&i| y1[i]).collect();
    let f_c1a: Vec<usize> = keep_c1a.iter().map(|&i| firms[i]).collect();
    let t_c1a: Vec<usize> = keep_c1a.iter().map(|&i| years[i]).collect();
    let (b_c1a, se_c1a, n_c1a, _, dof_c1a) =
        exact_dummy_fe_oracle(&y_c1a_sub, &x_c1a, &[&f_c1a, &t_c1a], None, true);
    assert_eq!(n_c1a, 10);
    assert_eq!(dof_c1a, 6);
    assert!((fits_c1a[1].coefficients[0] - b_c1a[0]).abs() <= 1e-12);
    assert!((fits_c1a[1].std_errors[0] - se_c1a[0]).abs() <= 1e-12);

    // C1b: NaN on interior cycle row 3 (0 singletons dropped) — slicing X_tilde would inflate
    // Gram by +40.50 and bias beta from 1.78 to 0.0533; PreparedFeOls rejects loudly and
    // fit_multi(Omit) recovers exact 1.78!
    let mut y_c1b = y1;
    y_c1b[3] = f64::NAN;
    assert!(matches!(
        prepared_full.fit_outcome(&y_c1b, None),
        Err(SoError::NonFiniteInput { index: 3, .. })
    ));
    let fits_c1b = FeOlsModel::fit_multi(
        &[&y1, &y_c1b],
        x.as_ref(),
        &[&firms, &years],
        &cfg,
        MissingPolicy::Omit,
    )
    .expect("C1b common-sample fit_multi");
    assert_eq!(fits_c1b[1].n_obs, 10);
    assert_eq!(fits_c1b[1].n_singletons_dropped, 0);
    assert_eq!(fits_c1b[1].absorbed_dof, 7);
    let keep_c1b: Vec<usize> = (0..11).filter(|&i| i != 3).collect();
    let x_c1b = Mat::from_fn(10, 1, |r, _| x_vals[keep_c1b[r]]);
    let y_c1b_sub: Vec<f64> = keep_c1b.iter().map(|&i| y1[i]).collect();
    let f_c1b: Vec<usize> = keep_c1b.iter().map(|&i| firms[i]).collect();
    let t_c1b: Vec<usize> = keep_c1b.iter().map(|&i| years[i]).collect();
    let (b_c1b, se_c1b, _, _, _) =
        exact_dummy_fe_oracle(&y_c1b_sub, &x_c1b, &[&f_c1b, &t_c1b], None, true);
    assert!((b_c1b[0] - 1.78).abs() < 1e-6);
    assert!((fits_c1b[1].coefficients[0] - b_c1b[0]).abs() <= 1e-12);
    assert!((fits_c1b[1].std_errors[0] - se_c1b[0]).abs() <= 1e-12);

    // Explicitly prove stale-X_tilde slicing produces the +40.50 Gram inflation & 0.0533 bias.
    let hdfe_full = HdfeSpec::new(&[&firms, &years])
        .unwrap()
        .with_tol(1e-12)
        .unwrap()
        .demean_columns(&[&x_vals])
        .unwrap();
    let hdfe_sub = HdfeSpec::new(&[&f_c1b, &t_c1b])
        .unwrap()
        .with_tol(1e-12)
        .unwrap()
        .demean_columns(&[x_c1b.try_as_col_major_slice().unwrap(), &y_c1b_sub])
        .unwrap();
    let x_stale: Vec<f64> = keep_c1b.iter().map(|&i| hdfe_full.demeaned[0][i]).collect();
    let x_true = &hdfe_sub.demeaned[0];
    let y_true = &hdfe_sub.demeaned[1];
    let gram_stale: f64 = x_stale.iter().map(|&v| v * v).sum();
    let gram_true: f64 = x_true.iter().map(|&v| v * v).sum();
    let gram_inflation = gram_stale - gram_true;
    let beta_stale = x_stale
        .iter()
        .zip(y_true.iter())
        .map(|(&a, &b)| a * b)
        .sum::<f64>()
        / gram_stale;
    assert!((gram_inflation - 40.5).abs() < 1e-6);
    assert!((beta_stale - 0.053_293_413).abs() < 1e-4);

    // C1c: Single NaN on row 7 triggers 4-round Correia singleton cascade (10 -> 6 rows, dof 7 -> 3).
    let mut y_c1c = y1;
    y_c1c[7] = f64::NAN;
    assert!(matches!(
        prepared_full.fit_outcome(&y_c1c, None),
        Err(SoError::NonFiniteInput { index: 7, .. })
    ));
    let fits_c1c = FeOlsModel::fit_multi(
        &[&y1, &y_c1c],
        x.as_ref(),
        &[&firms, &years],
        &cfg,
        MissingPolicy::Omit,
    )
    .expect("C1c common-sample fit_multi");
    assert_eq!(fits_c1c[1].n_obs_input, 11);
    assert_eq!(fits_c1c[1].n_obs, 6);
    assert_eq!(fits_c1c[1].n_singletons_dropped, 4);
    assert_eq!(fits_c1c[1].absorbed_dof, 3);
    let keep_c1c: Vec<usize> = (0..11).filter(|&i| i != 7).collect();
    let x_c1c = Mat::from_fn(10, 1, |r, _| x_vals[keep_c1c[r]]);
    let y_c1c_sub: Vec<f64> = keep_c1c.iter().map(|&i| y1[i]).collect();
    let f_c1c: Vec<usize> = keep_c1c.iter().map(|&i| firms[i]).collect();
    let t_c1c: Vec<usize> = keep_c1c.iter().map(|&i| years[i]).collect();
    let (b_c1c, se_c1c, n_c1c, sing_c1c, dof_c1c) =
        exact_dummy_fe_oracle(&y_c1c_sub, &x_c1c, &[&f_c1c, &t_c1c], None, true);
    assert_eq!((n_c1c, sing_c1c, dof_c1c), (6, 4, 3));
    assert!((fits_c1c[1].coefficients[0] - b_c1c[0]).abs() <= 1e-12);
    assert!((fits_c1c[1].std_errors[0] - se_c1c[0]).abs() <= 1e-12);

    // ±Inf is never treated as missing even under MissingPolicy::Omit; Propagate is rejected.
    let mut y_inf = y1;
    y_inf[2] = f64::INFINITY;
    assert!(matches!(
        FeOlsModel::fit_multi(
            &[&y1, &y_inf],
            x.as_ref(),
            &[&firms, &years],
            &cfg,
            MissingPolicy::Omit
        ),
        Err(SoError::NonFiniteInput { index: 2, .. })
    ));
    assert!(matches!(
        FeOlsModel::fit_multi(
            &[&y1],
            x.as_ref(),
            &[&firms, &years],
            &cfg,
            MissingPolicy::Propagate
        ),
        Err(SoError::InvalidInput(_))
    ));

    // C2: Non-proportional weights rejected; proportional 7.5 * w_b accepted and exact to <= 1e-12.
    let w_a = vec![1.0_f64; 11];
    let mut w_b = vec![1.0_f64; 11];
    w_b[3] = 20.0;
    let w_c: Vec<f64> = w_b.iter().map(|&v| 7.5 * v).collect();

    let cfg_wa = FeOlsConfig {
        weights: Weights::Analytic(w_a),
        ..cfg.clone()
    };
    let cfg_wb = FeOlsConfig {
        weights: Weights::Analytic(w_b.clone()),
        ..cfg.clone()
    };
    let cfg_wc = FeOlsConfig {
        weights: Weights::Analytic(w_c),
        ..cfg.clone()
    };
    let prep_wa = FeOlsModel::prepare(x.as_ref(), &[&firms, &years], &cfg_wa).expect("prep wa");
    assert!(matches!(
        prep_wa.fit_outcome_with_config(&y1, &cfg_wb),
        Err(SoError::InvalidInput(_))
    ));

    let prep_wb = FeOlsModel::prepare(x.as_ref(), &[&firms, &years], &cfg_wb).expect("prep wb");
    let fit_wc_via_prep = prep_wb
        .fit_outcome_with_config(&y1, &cfg_wc)
        .expect("proportional 7.5*w_b");
    let fit_wc_direct =
        FeOlsModel::fit(&y1, x.as_ref(), &[&firms, &years], &cfg_wc).expect("direct 7.5*w_b");
    let (b_wb, se_wb, _, _, _) =
        exact_dummy_fe_oracle(&y1, &x, &[&firms, &years], Some(&w_b), true);
    assert_feols_fit_close(
        &fit_wc_via_prep,
        &fit_wc_direct,
        1e-12,
        "C2 proportional 7.5w",
    );
    assert!((fit_wc_via_prep.coefficients[0] - b_wb[0]).abs() <= 1e-12);
    assert!((fit_wc_via_prep.std_errors[0] - se_wb[0]).abs() <= 1e-12);
    assert!((b_wb[0] - 2.055_387).abs() < 1e-4);

    // C3: Zero weight w[7] = 0.0 rejected on all-ones prepared; fresh prepare triggers 4-round cascade.
    let mut w_c3 = vec![1.0_f64; 11];
    w_c3[7] = 0.0;
    let cfg_c3 = FeOlsConfig {
        weights: Weights::Analytic(w_c3.clone()),
        ..cfg.clone()
    };
    assert!(matches!(
        prep_wa.fit_outcome_with_config(&y1, &cfg_c3),
        Err(SoError::InvalidInput(_))
    ));
    let fit_c3 = FeOlsModel::prepare(x.as_ref(), &[&firms, &years], &cfg_c3)
        .expect("prep C3")
        .fit_outcome(&y1, None)
        .expect("fit C3");
    assert_eq!(fit_c3.n_obs_input, 11);
    assert_eq!(fit_c3.n_obs, 6);
    assert_eq!(fit_c3.n_singletons_dropped, 4);
    assert_eq!(fit_c3.absorbed_dof, 3);
    let (b_c3, se_c3, _, _, _) =
        exact_dummy_fe_oracle(&y1, &x, &[&firms, &years], Some(&w_c3), true);
    assert!((fit_c3.coefficients[0] - b_c3[0]).abs() <= 1e-12);
    assert!((fit_c3.std_errors[0] - se_c3[0]).abs() <= 1e-12);

    // drop_singletons mismatch (P2) is also rejected.
    let cfg_no_drop = FeOlsConfig {
        drop_singletons: false,
        ..cfg.clone()
    };
    assert!(matches!(
        prepared_full.fit_outcome_with_config(&y1, &cfg_no_drop),
        Err(SoError::InvalidInput(_))
    ));

    // C4: hdfe_tol mismatch (P5): loose cache (1e-1) rejected for strict query (1e-12),
    // while strict cache (1e-12) is validly reused for looser query (1e-1).
    let mut rng_c4 = SoRng::seed(2026);
    let n_c4 = 400usize;
    let f_c4: Vec<usize> = (0..n_c4).map(|i| i % 40).collect();
    let t_c4: Vec<usize> = (0..n_c4).map(|i| (i + i / 40) % 20).collect();
    let fe1: Vec<f64> = (0..40).map(|i| -50.0 + 100.0 * (i as f64) / 39.0).collect();
    let fe2: Vec<f64> = (0..20).map(|t| (t as f64).cos() * 40.0).collect();
    let x_c4_vec: Vec<f64> = (0..n_c4)
        .map(|i| fe1[f_c4[i]] + fe2[t_c4[i]] + 0.5 * rng_c4.standard_normal())
        .collect();
    let y_c4: Vec<f64> = (0..n_c4)
        .map(|i| {
            1.5 * x_c4_vec[i] + 2.0 * fe1[f_c4[i]] - 1.5 * fe2[t_c4[i]]
                + 0.2 * rng_c4.standard_normal()
        })
        .collect();
    let x_c4 = Mat::from_fn(n_c4, 1, |i, _| x_c4_vec[i]);

    let cfg_loose = FeOlsConfig {
        hdfe_tol: 1e-1,
        ..FeOlsConfig::default()
    };
    let cfg_strict = FeOlsConfig {
        hdfe_tol: 1e-12,
        ..FeOlsConfig::default()
    };
    let prep_loose =
        FeOlsModel::prepare(x_c4.as_ref(), &[&f_c4, &t_c4], &cfg_loose).expect("loose");
    assert!(matches!(
        prep_loose.fit_outcome_with_config(&y_c4, &cfg_strict),
        Err(SoError::InvalidInput(_))
    ));
    let prep_strict =
        FeOlsModel::prepare(x_c4.as_ref(), &[&f_c4, &t_c4], &cfg_strict).expect("strict");
    let fit_strict_direct =
        FeOlsModel::fit(&y_c4, x_c4.as_ref(), &[&f_c4, &t_c4], &cfg_strict).expect("direct strict");
    let fit_strict_for_loose = prep_strict
        .fit_outcome_with_config(&y_c4, &cfg_loose)
        .expect("monotone tol reuse");
    assert_feols_fit_close(
        &fit_strict_for_loose,
        &fit_strict_direct,
        1e-12,
        "C4 monotone tol",
    );
}

#[test]
fn test_prepared_fe_ols_and_fit_multi_all_vcov_variants_and_dummy_parity() {
    let mut rng = SoRng::seed(909);
    let n_firms = 14usize;
    let n_years = 6usize;

    let mut firms = Vec::new();
    let mut years = Vec::new();
    let mut states = Vec::new();
    let mut x1 = Vec::new();
    let mut x2 = Vec::new();
    let mut y1 = Vec::new();
    let mut y2 = Vec::new();
    let mut y3 = Vec::new();
    let mut weights = Vec::new();

    for f in 0..n_firms {
        let state = if f == 0 { usize::MAX } else { f / 2 }; // exercises usize::MAX cluster label!
        let alpha_f = 0.6 * (f as f64) - 2.0;
        for t in 0..n_years {
            if f == 0 && t == 0 {
                continue;
            }
            let gamma_t = -0.4 * (t as f64) + 1.0;
            let v1 = 0.3 * alpha_f + rng.standard_normal();
            let v2 = -0.25 * gamma_t + rng.standard_normal();
            firms.push(f);
            years.push(t);
            states.push(state);
            x1.push(v1);
            x2.push(v2);
            y1.push(2.1 * v1 - 1.4 * v2 + alpha_f + gamma_t + 0.4 * rng.standard_normal());
            y2.push(-0.8 * v1 + 3.2 * v2 + 0.5 * alpha_f - gamma_t + 0.6 * rng.standard_normal());
            y3.push(
                0.5 * v1 + 0.7 * v2 + 1.5 * alpha_f + 0.3 * gamma_t + 0.3 * rng.standard_normal(),
            );
            weights.push(0.5 + ((f + t) % 4) as f64 * 0.5);
        }
    }
    // Append a singleton observation to verify active-mask & VCOV subsetting parity.
    firms.push(999);
    years.push(0);
    states.push(999);
    x1.push(5.0);
    x2.push(-3.0);
    y1.push(50.0);
    y2.push(-40.0);
    y3.push(20.0);
    weights.push(1.0);

    let n = y1.len();
    let x = Mat::from_fn(n, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });
    let ys: [&[f64]; 3] = [&y1, &y2, &y3];

    let vcov_specs = vec![
        ("Homoskedastic", PanelVcovSpec::Homoskedastic),
        ("HC0", PanelVcovSpec::HC0),
        ("HC1", PanelVcovSpec::HC1),
        (
            "Hac",
            PanelVcovSpec::Hac {
                kernel: HacKernel::Bartlett,
                lags: Some(2),
            },
        ),
        (
            "OneWayCluster(nested_firm)",
            PanelVcovSpec::OneWayCluster {
                clusters: firms.clone(),
                small_sample_correction: true,
            },
        ),
        (
            "OneWayCluster(nested_state_with_usize_max)",
            PanelVcovSpec::OneWayCluster {
                clusters: states.clone(),
                small_sample_correction: true,
            },
        ),
        (
            "TwoWayCluster(firm,year)",
            PanelVcovSpec::MultiWayCluster {
                clusters: vec![firms.clone(), years.clone()],
                small_sample_correction: true,
                clip_psd: true,
            },
        ),
        (
            "DriscollKraay",
            PanelVcovSpec::DriscollKraay {
                time_ids: years.clone(),
                lags: Some(2),
            },
        ),
    ];

    for use_weights in [false, true] {
        let base_cfg = FeOlsConfig {
            weights: if use_weights {
                Weights::Analytic(weights.clone())
            } else {
                Weights::Uniform
            },
            hdfe_tol: 1e-12,
            ..FeOlsConfig::default()
        };
        let prepared =
            FeOlsModel::prepare(x.as_ref(), &[&firms, &years], &base_cfg).expect("prepare");

        // Verify PreparedFeOls(Some(vcov)) and fit_multi match independent FeOlsModel::fit
        // to <= 1e-12 across every PanelVcovSpec variant!
        for (label, vcov) in &vcov_specs {
            let cfg = FeOlsConfig {
                vcov: vcov.clone(),
                ..base_cfg.clone()
            };
            let multi_fits = FeOlsModel::fit_multi(
                &ys,
                x.as_ref(),
                &[&firms, &years],
                &cfg,
                MissingPolicy::Raise,
            )
            .expect("fit_multi");
            assert_eq!(multi_fits.len(), 3);

            for (k, &yk) in ys.iter().enumerate() {
                let direct = FeOlsModel::fit(yk, x.as_ref(), &[&firms, &years], &cfg)
                    .expect("direct FeOlsModel::fit");
                let via_prep = prepared
                    .fit_outcome(yk, Some(vcov))
                    .expect("prepared fit_outcome");
                let ctx = format!("{label} weighted={use_weights} y[{k}]");
                assert_feols_fit_close(&via_prep, &direct, 1e-12, &format!("prep {ctx}"));
                assert_feols_fit_close(&multi_fits[k], &direct, 1e-12, &format!("multi {ctx}"));

                if *label == "Homoskedastic" {
                    let (b_orc, se_orc, _, _, _) = exact_dummy_fe_oracle(
                        yk,
                        &x,
                        &[&firms, &years],
                        base_cfg.weights.as_slice(),
                        true,
                    );
                    for j in 0..2 {
                        assert!((direct.coefficients[j] - b_orc[j]).abs() <= 1e-11);
                        assert!((direct.std_errors[j] - se_orc[j]).abs() <= 1e-11);
                    }
                }
            }
        }
    }

    // Unabsorbed (fe_groups = &[]) path matches WlsModel / OlsModel and PreparedFeOls cleanly.
    let x_const = Mat::from_fn(n - 1, 3, |i, j| match j {
        0 => 1.0,
        1 => x1[i],
        _ => x2[i],
    });
    let w_sub = &weights[..n - 1];
    let y1_sub = &y1[..n - 1];
    let y2_sub = &y2[..n - 1];
    let wls_cfg = FeOlsConfig {
        weights: Weights::Analytic(w_sub.to_vec()),
        ..FeOlsConfig::default()
    };
    let unabs_fits = FeOlsModel::fit_multi(
        &[y1_sub, y2_sub],
        x_const.as_ref(),
        &[],
        &wls_cfg,
        MissingPolicy::Raise,
    )
    .expect("unabsorbed fit_multi");
    let wls_ref = WlsModel::fit(x_const.as_ref(), y1_sub, w_sub, None).expect("WlsModel ref");
    for j in 0..3 {
        assert!((unabs_fits[0].coefficients[j] - wls_ref.coefficients[j]).abs() <= 1e-12);
        assert!((unabs_fits[0].std_errors[j] - wls_ref.std_errors[j]).abs() <= 1e-12);
    }
}

#[test]
fn test_fe_ols_proportional_weight_scale_invariance_extreme_c() {
    let mut rng = SoRng::seed(202612);
    let n = 40usize;
    let firms: Vec<usize> = (0..n).map(|i| i / 4).collect();
    let years: Vec<usize> = (0..n).map(|i| i % 4).collect();
    let u_t = [-3.0, 1.0, -1.0, 3.0];

    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut w_base = Vec::with_capacity(n);
    for i in 0..n {
        let u_f = -2.0 + 4.0 * (firms[i] as f64) / 9.0;
        let t_eff = u_t[years[i]];
        let v1 = 0.6 * t_eff + 0.4 * rng.standard_normal();
        let v2 = -0.4 * u_f + 0.5 * rng.standard_normal();
        x1.push(v1);
        x2.push(v2);
        y.push(2.2 * v1 - 1.1 * v2 + u_f + 3.0 * t_eff + 0.25 * rng.standard_normal());
        w_base.push(0.5 + ((i * 5) % 7) as f64 * 0.3);
    }
    let x = Mat::from_fn(n, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });

    let vcov_cases = [
        ("Homoskedastic", PanelVcovSpec::Homoskedastic),
        ("HC0", PanelVcovSpec::HC0),
        (
            "OneWayCluster",
            PanelVcovSpec::OneWayCluster {
                clusters: firms.clone(),
                small_sample_correction: true,
            },
        ),
    ];

    for (vcov_name, vcov) in &vcov_cases {
        let cfg_base = FeOlsConfig {
            vcov: vcov.clone(),
            weights: Weights::Analytic(w_base.clone()),
            hdfe_tol: 1e-12,
            ..FeOlsConfig::default()
        };
        let base_fit =
            FeOlsModel::fit(&y, x.as_ref(), &[&firms, &years], &cfg_base).expect("base fit");
        let prep_base =
            FeOlsModel::prepare(x.as_ref(), &[&firms, &years], &cfg_base).expect("prep base");

        for &c in &[1e-200_f64, 1e-165, 1.0, 1e160, 1e200] {
            let wc: Vec<f64> = w_base.iter().map(|&wi| c * wi).collect();
            let cfg_c = FeOlsConfig {
                weights: Weights::Analytic(wc),
                ..cfg_base.clone()
            };
            let direct_c = FeOlsModel::fit(&y, x.as_ref(), &[&firms, &years], &cfg_c)
                .unwrap_or_else(|e| panic!("direct {vcov_name} c={c:e} failed: {e}"));
            let via_prep_c = prep_base
                .fit_outcome_with_config(&y, &cfg_c)
                .unwrap_or_else(|e| panic!("prep {vcov_name} c={c:e} failed: {e}"));

            // Invariant quantities match baseline c=1 and direct == prepared to <= 1e-11.
            for (tag, fit) in [("direct", &direct_c), ("via_prep", &via_prep_c)] {
                for j in 0..2 {
                    assert!(
                        (fit.coefficients[j] - base_fit.coefficients[j]).abs()
                            <= 1e-11 * base_fit.coefficients[j].abs().max(1.0),
                        "{tag} {vcov_name} c={c:e} coef[{j}]: {} vs {}",
                        fit.coefficients[j],
                        base_fit.coefficients[j]
                    );
                    assert!(
                        (fit.std_errors[j] - base_fit.std_errors[j]).abs()
                            <= 1e-11 * base_fit.std_errors[j].abs().max(1.0),
                        "{tag} {vcov_name} c={c:e} se[{j}]: {} vs {}",
                        fit.std_errors[j],
                        base_fit.std_errors[j]
                    );
                    assert!(
                        (fit.t_values[j] - base_fit.t_values[j]).abs()
                            <= 1e-11 * base_fit.t_values[j].abs().max(1.0),
                        "{tag} {vcov_name} c={c:e} t[{j}]: {} vs {}",
                        fit.t_values[j],
                        base_fit.t_values[j]
                    );
                }
                assert!(
                    (fit.within_r2 - base_fit.within_r2).abs() <= 1e-11,
                    "{tag} {vcov_name} c={c:e} within_r2"
                );
                assert!(
                    (fit.overall_r2 - base_fit.overall_r2).abs() <= 1e-11,
                    "{tag} {vcov_name} c={c:e} overall_r2"
                );
                let exp_rss = c * base_fit.rss;
                let exp_sigma = c.sqrt() * base_fit.sigma;
                assert!(
                    (fit.rss - exp_rss).abs() <= 1e-11 * exp_rss.abs().max(f64::MIN_POSITIVE),
                    "{tag} {vcov_name} c={c:e} rss: {} vs {exp_rss}",
                    fit.rss
                );
                assert!(
                    (fit.sigma - exp_sigma).abs() <= 1e-11 * exp_sigma.abs().max(f64::MIN_POSITIVE),
                    "{tag} {vcov_name} c={c:e} sigma: {} vs {exp_sigma}",
                    fit.sigma
                );
            }
        }
    }

    // Cross-extreme reuse: prepared at c=1e-200 queried at c=1e200 (and vice versa)
    // does not overflow intermediate c_B / c_A ratio!
    let cfg_lo = FeOlsConfig {
        weights: Weights::Analytic(w_base.iter().map(|&w| 1e-200 * w).collect()),
        hdfe_tol: 1e-12,
        ..FeOlsConfig::default()
    };
    let cfg_hi = FeOlsConfig {
        weights: Weights::Analytic(w_base.iter().map(|&w| 1e200 * w).collect()),
        hdfe_tol: 1e-12,
        ..FeOlsConfig::default()
    };
    let prep_lo = FeOlsModel::prepare(x.as_ref(), &[&firms, &years], &cfg_lo).expect("prep_lo");
    let prep_hi = FeOlsModel::prepare(x.as_ref(), &[&firms, &years], &cfg_hi).expect("prep_hi");
    let fit_lo_to_hi = prep_lo
        .fit_outcome_with_config(&y, &cfg_hi)
        .expect("lo -> hi");
    let fit_hi_to_lo = prep_hi
        .fit_outcome_with_config(&y, &cfg_lo)
        .expect("hi -> lo");
    let direct_hi = FeOlsModel::fit(&y, x.as_ref(), &[&firms, &years], &cfg_hi).expect("direct_hi");
    let direct_lo = FeOlsModel::fit(&y, x.as_ref(), &[&firms, &years], &cfg_lo).expect("direct_lo");
    assert_feols_fit_close(&fit_lo_to_hi, &direct_hi, 1e-11, "lo -> hi");
    assert_feols_fit_close(&fit_hi_to_lo, &direct_lo, 1e-11, "hi -> lo");
}

#[test]
fn test_unabsorbed_fe_ols_weight_guards_and_active_constant_column() {
    // Minor polish 2.1: Unabsorbed (fe_groups = &[]) enforces identical subnormal/overflow
    // active weight-sum reciprocal guards in prepare, fit, and fit_outcome_with_config.
    let x_small = Mat::from_fn(4, 2, |i, j| if j == 0 { 1.0 } else { (i + 1) as f64 });
    let y_small = [1.0, 2.2, 2.9, 4.1];

    let cfg_sub = FeOlsConfig {
        weights: Weights::Analytic(vec![1e-315; 4]),
        ..FeOlsConfig::default()
    };
    assert!(matches!(
        FeOlsModel::fit(&y_small, x_small.as_ref(), &[], &cfg_sub),
        Err(SoError::NumericalInstability(_))
    ));

    let cfg_ov = FeOlsConfig {
        weights: Weights::Analytic(vec![1e308; 4]),
        ..FeOlsConfig::default()
    };
    assert!(matches!(
        FeOlsModel::fit(&y_small, x_small.as_ref(), &[], &cfg_ov),
        Err(SoError::NumericalInstability(_))
    ));

    let prep_unw =
        FeOlsModel::prepare(x_small.as_ref(), &[], &FeOlsConfig::default()).expect("prep");
    assert!(matches!(
        prep_unw.fit_outcome_with_config(&y_small, &cfg_sub),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        prep_unw.fit_outcome_with_config(&y_small, &cfg_ov),
        Err(SoError::NumericalInstability(_))
    ));

    // Extreme normal proportional weights work cleanly on Unabsorbed too.
    let cfg_1e200 = FeOlsConfig {
        weights: Weights::Analytic(vec![1e200; 4]),
        ..FeOlsConfig::default()
    };
    let fit_unw = prep_unw.fit_outcome(&y_small, None).expect("unw");
    let fit_1e200 =
        FeOlsModel::fit(&y_small, x_small.as_ref(), &[], &cfg_1e200).expect("unabs 1e200");
    for j in 0..2 {
        assert!((fit_1e200.coefficients[j] - fit_unw.coefficients[j]).abs() <= 1e-12);
        assert!((fit_1e200.std_errors[j] - fit_unw.std_errors[j]).abs() <= 1e-12);
    }

    // Minor polish 2.2: Dead w[0] == 0.0 row must NOT spoof active-sample constant-column detection.
    // Row 0 has x[(0, 0)] = 999.0 with w[0] = 0.0; active rows 1..6 all have exact intercept 1.0.
    let x_dead = Mat::from_fn(6, 2, |i, j| match (i, j) {
        (0, 0) => 999.0,
        (_, 0) => 1.0,
        (0, 1) => -50.0,
        (_, 1) => i as f64,
        _ => 0.0,
    });
    let y_dead = [1000.0, 2.1, 3.9, 6.2, 7.8, 10.1];
    let w_dead = [0.0, 1.0, 2.0, 1.5, 0.5, 1.0];
    let cfg_dead = FeOlsConfig {
        weights: Weights::Analytic(w_dead.to_vec()),
        ..FeOlsConfig::default()
    };
    let fit_dead = FeOlsModel::fit(&y_dead, x_dead.as_ref(), &[], &cfg_dead).expect("dead row fit");

    let x_act = Mat::from_fn(5, 2, |i, j| x_dead[(i + 1, j)]);
    let y_act = &y_dead[1..];
    let w_act = &w_dead[1..];
    let cfg_act = FeOlsConfig {
        weights: Weights::Analytic(w_act.to_vec()),
        ..FeOlsConfig::default()
    };
    let fit_act = FeOlsModel::fit(y_act, x_act.as_ref(), &[], &cfg_act).expect("active-only fit");

    assert!((fit_dead.within_r2 - fit_act.within_r2).abs() <= 1e-12);
    assert!((fit_dead.adj_within_r2 - fit_act.adj_within_r2).abs() <= 1e-12);
    assert!((fit_dead.overall_r2 - fit_act.overall_r2).abs() <= 1e-12);
    assert!((fit_dead.f_statistic - fit_act.f_statistic).abs() <= 1e-11);
    assert!((fit_dead.f_p_value - fit_act.f_p_value).abs() <= 1e-12);
}

#[test]
fn hausman_retains_original_positive_eigenspace() {
    // Difference [-1, 2; 2, -1] has eigenvalues 1 and -3 even though both
    // diagonals are negative. The retained direction is (1,1)/sqrt(2).
    let fe = Mat::from_fn(2, 2, |_, _| 2.0);
    let re = Mat::from_fn(2, 2, |i, j| if i == j { 3.0 } else { 0.0 });
    let h = hausman_test(&[2.0, 1.0], fe.as_ref(), &[0.0, 0.0], re.as_ref()).unwrap();
    assert!((h.statistic - 4.5).abs() < 1e-12);
    // A rank-one difference uu' has pseudoinverse uu' / ||u||^4.
    let u = [1.0, 4.0];
    let rank_one = Mat::from_fn(2, 2, |i, j| re[(i, j)] + u[i] * u[j]);
    let h = hausman_test(&[1.0, 0.0], rank_one.as_ref(), &[0.0, 0.0], re.as_ref()).unwrap();
    assert!((h.statistic - 1.0 / 289.0).abs() < 1e-14);
    let eye = Mat::identity(2, 2);
    let zero = Mat::zeros(2, 2);
    assert!(matches!(
        hausman_test(
            &[f64::MAX, 0.0],
            eye.as_ref(),
            &[-f64::MAX, 0.0],
            zero.as_ref()
        ),
        Err(SoError::NumericalInstability(_))
    ));
}

/// Independent dense spectral pseudoinverse reference for BJS (2024) imputation ATT & SEs
/// using exact minimum-norm `(D_0^T D_0)^+ b` via `SymEigSolver::psd_pinv_with_rank`.
fn dense_bjs_reference(
    y: &[f64],
    unit_id: &[usize],
    time_id: &[usize],
    first_treat: &[Option<usize>],
) -> (f64, f64, Vec<(isize, f64)>) {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    let unique_times: Vec<usize> = time_id
        .iter()
        .copied()
        .collect::<BTreeSet<usize>>()
        .into_iter()
        .collect();
    let time_to_idx: BTreeMap<usize, usize> = unique_times
        .iter()
        .enumerate()
        .map(|(i, &t)| (t, i))
        .collect();

    let mut u0_rows = Vec::new();
    let mut t1_rows = Vec::new();
    for (i, (&t, &ft)) in time_id.iter().zip(first_treat.iter()).enumerate() {
        if ft.is_some_and(|g| t >= g) {
            t1_rows.push(i);
        } else {
            u0_rows.push(i);
        }
    }
    let n0 = u0_rows.len();
    let y0: Vec<f64> = u0_rows.iter().map(|&r| y[r]).collect();
    let u0_raw: Vec<usize> = u0_rows.iter().map(|&r| unit_id[r]).collect();
    let t0_raw: Vec<usize> = u0_rows.iter().map(|&r| time_id[r]).collect();

    let mut u0_map = BTreeMap::new();
    let mut u0_c = Vec::with_capacity(n0);
    for &u in &u0_raw {
        let next = u0_map.len();
        u0_c.push(*u0_map.entry(u).or_insert(next));
    }
    let mut t0_map = BTreeMap::new();
    let mut t0_c = Vec::with_capacity(n0);
    for &t in &t0_raw {
        let next = t0_map.len();
        t0_c.push(*t0_map.entry(t).or_insert(next));
    }
    let nu = u0_map.len();
    let nt = t0_map.len();
    let dim = nu + nt;

    // Dense incidence D_0 and Laplacian L = D_0^T D_0.
    let mut d0 = Mat::<f64>::zeros(n0, dim);
    for r in 0..n0 {
        d0[(r, u0_c[r])] = 1.0;
        d0[(r, nu + t0_c[r])] = 1.0;
    }
    let lap = so_linalg::gram_xtx(d0.as_ref()).expect("gram");
    let eig = so_linalg::SymEigSolver::factor(lap.as_ref()).expect("eig");
    let (lap_pinv, _) = eig.psd_pinv_with_rank(1e-12).expect("pinv");

    // Dense minimum-norm FE fit: theta = L^+ D_0^T y_0.
    let d0ty = so_linalg::mat_vec_mul(d0.as_ref().transpose(), &y0).expect("d0ty");
    let fe_theta = so_linalg::mat_vec_mul(lap_pinv.as_ref(), &d0ty).expect("fe");
    let f0 = so_linalg::mat_vec_mul(d0.as_ref(), &fe_theta).expect("f0");
    let eps0: Vec<f64> = y0.iter().zip(f0.iter()).map(|(&a, &b)| a - b).collect();

    // Connected components of Omega_0 via BFS.
    let mut adj_u = vec![Vec::new(); nu];
    let mut adj_t = vec![Vec::new(); nt];
    for r in 0..n0 {
        adj_u[u0_c[r]].push(t0_c[r]);
        adj_t[t0_c[r]].push(u0_c[r]);
    }
    let mut u_comp = vec![usize::MAX; nu];
    let mut t_comp = vec![usize::MAX; nt];
    let mut cid = 0usize;
    let mut q = VecDeque::new();
    for ts in 0..nt {
        if t_comp[ts] != usize::MAX {
            continue;
        }
        t_comp[ts] = cid;
        q.push_back((false, ts));
        while let Some((is_u, node)) = q.pop_front() {
            if is_u {
                for &tn in &adj_u[node] {
                    if t_comp[tn] == usize::MAX {
                        t_comp[tn] = cid;
                        q.push_back((false, tn));
                    }
                }
            } else {
                for &un in &adj_t[node] {
                    if u_comp[un] == usize::MAX {
                        u_comp[un] = cid;
                        q.push_back((true, un));
                    }
                }
            }
        }
        cid += 1;
    }

    let mut id_cells = Vec::new();
    for &row in &t1_rows {
        let Some(&uc) = u0_map.get(&unit_id[row]) else {
            continue;
        };
        let Some(&tc) = t0_map.get(&time_id[row]) else {
            continue;
        };
        if u_comp[uc] != t_comp[tc] {
            continue;
        }
        let tau = y[row] - (fe_theta[uc] + fe_theta[nu + tc]);
        let g = first_treat[row].unwrap_or(time_id[row]);
        let ev = (time_to_idx[&time_id[row]] as isize) - (time_to_idx[&g] as isize);
        id_cells.push((uc, tc, unit_id[row], g, time_id[row], ev, tau));
    }
    let n1 = id_cells.len();
    let overall_att = id_cells.iter().map(|c| c.6).sum::<f64>() / (n1 as f64);

    let mut gt_sums: BTreeMap<(usize, usize), (f64, usize)> = BTreeMap::new();
    for c in &id_cells {
        let e = gt_sums.entry((c.3, c.4)).or_insert((0.0, 0));
        e.0 += c.6;
        e.1 += 1;
    }
    let treated_eps: Vec<f64> = id_cells
        .iter()
        .map(|c| {
            let (s, cnt) = gt_sums[&(c.3, c.4)];
            if cnt >= 2 {
                c.6 - s / (cnt as f64)
            } else {
                c.6 - overall_att
            }
        })
        .collect();

    let se_for = |w1: &[f64]| -> f64 {
        let mut b = vec![0.0_f64; dim];
        for (c, &wi) in id_cells.iter().zip(w1.iter()) {
            b[c.0] -= wi;
            b[nu + c.1] -= wi;
        }
        let x = so_linalg::mat_vec_mul(lap_pinv.as_ref(), &b).expect("pinv solve");
        let mut unit_score: BTreeMap<usize, f64> = BTreeMap::new();
        for ((c, &wi), &te) in id_cells.iter().zip(w1.iter()).zip(treated_eps.iter()) {
            *unit_score.entry(c.2).or_insert(0.0) += wi * te;
        }
        for r in 0..n0 {
            let v_r = x[u0_c[r]] + x[nu + t0_c[r]];
            *unit_score.entry(u0_raw[r]).or_insert(0.0) += v_r * eps0[r];
        }
        unit_score.values().map(|&s| s * s).sum::<f64>().sqrt()
    };

    let w_all = vec![1.0 / (n1 as f64); n1];
    let overall_se = se_for(&w_all);

    let mut by_event: BTreeMap<isize, Vec<usize>> = BTreeMap::new();
    for (idx, c) in id_cells.iter().enumerate() {
        if c.5 >= 0 {
            by_event.entry(c.5).or_default().push(idx);
        }
    }
    let dyn_ses: Vec<(isize, f64)> = by_event
        .into_iter()
        .map(|(e, idxs)| {
            let mut w = vec![0.0_f64; n1];
            let wt = 1.0 / (idxs.len() as f64);
            for i in idxs {
                w[i] = wt;
            }
            (e, se_for(&w))
        })
        .collect();

    (overall_att, overall_se, dyn_ses)
}

#[test]
fn bjs_cg_matches_dense_minimum_norm_pseudoinverse() {
    let mut rng = SoRng::seed(2026);
    let mut y = Vec::new();
    let mut unit_id = Vec::new();
    let mut time_id = Vec::new();
    let mut first_treat = Vec::new();

    for u in 0..12usize {
        let alpha = 0.6 * (u as f64) - 2.5;
        let g = match u {
            0..=3 => None,
            4..=7 => Some(3usize),
            _ => Some(4usize),
        };
        for t in 0..6usize {
            // Make slightly unbalanced while keeping full connectivity.
            if (u == 1 && t == 5) || (u == 6 && t == 0) {
                continue;
            }
            let lambda = -0.4 * (t as f64) + 1.2;
            let tau = match g {
                Some(g0) if t >= g0 => 2.0 + 0.5 * ((t - g0) as f64),
                _ => 0.0,
            };
            let eps = 0.35 * rng.standard_normal();
            y.push(alpha + lambda + tau + eps);
            unit_id.push(u);
            time_id.push(t);
            first_treat.push(g);
        }
    }

    let cfg = BorusyakConfig {
        hdfe_tol: 1e-12,
        hdfe_max_iter: 10_000,
        alpha: 0.05,
    };
    let fit = BorusyakImputation::fit(&y, &unit_id, &time_id, &first_treat, &cfg)
        .expect("BJS fit should succeed");
    let (ref_att, ref_se, ref_dyn) = dense_bjs_reference(&y, &unit_id, &time_id, &first_treat);

    assert!(
        (fit.overall_att - ref_att).abs() <= 1e-10 * ref_att.abs().max(1.0),
        "ATT mismatch: got={} vs ref={}",
        fit.overall_att,
        ref_att
    );
    assert!(
        (fit.overall_se - ref_se).abs() <= 1e-10 * ref_se.abs().max(1.0),
        "SE mismatch: got={} vs ref={}",
        fit.overall_se,
        ref_se
    );
    assert_eq!(fit.dynamic_estimates.len(), ref_dyn.len());
    for (est, &(e_ref, se_ref)) in fit.dynamic_estimates.iter().zip(ref_dyn.iter()) {
        assert_eq!(est.event_time, e_ref);
        assert!(
            (est.std_error - se_ref).abs() <= 1e-10 * se_ref.abs().max(1.0),
            "Dynamic SE mismatch at e={e_ref}: got={} vs ref={se_ref}",
            est.std_error
        );
    }
}

#[test]
fn bjs_disconnected_three_components_and_permutation_invariance() {
    let mut rng = SoRng::seed(777);
    let mut y = Vec::new();
    let mut unit_id = Vec::new();
    let mut time_id = Vec::new();
    let mut first_treat = Vec::new();

    // K = 3 strictly disconnected untreated bipartite components, each with identified treated cells.
    for comp in 0..3usize {
        let u_base = comp * 4;
        let t_base = comp * 10;
        for du in 0..4usize {
            let u = u_base + du;
            let alpha = (comp as f64) * 3.0 + 0.5 * (du as f64);
            let g = if du >= 2 { Some(t_base + 2) } else { None };
            for dt in 0..4usize {
                let t = t_base + dt;
                let lambda = -0.3 * (dt as f64) + (comp as f64);
                let tau = if g.is_some_and(|g0| t >= g0) {
                    1.5 + 0.4 * (comp as f64) + 0.25 * (dt.saturating_sub(2) as f64)
                } else {
                    0.0
                };
                let eps = 0.25 * rng.standard_normal();
                y.push(alpha + lambda + tau + eps);
                unit_id.push(u);
                time_id.push(t);
                first_treat.push(g);
            }
        }
    }

    let cfg = BorusyakConfig {
        hdfe_tol: 1e-12,
        hdfe_max_iter: 10_000,
        alpha: 0.05,
    };
    let fit = BorusyakImputation::fit(&y, &unit_id, &time_id, &first_treat, &cfg)
        .expect("K=3 disconnected untreated components must converge cleanly");
    assert_eq!(fit.n_treated_unidentified, 0);

    let (ref_att, ref_se, ref_dyn) = dense_bjs_reference(&y, &unit_id, &time_id, &first_treat);
    assert!((fit.overall_att - ref_att).abs() <= 1e-10 * ref_att.abs().max(1.0));
    assert!((fit.overall_se - ref_se).abs() <= 1e-10 * ref_se.abs().max(1.0));
    for (est, &(_, se_ref)) in fit.dynamic_estimates.iter().zip(ref_dyn.iter()) {
        assert!((est.std_error - se_ref).abs() <= 1e-10 * se_ref.abs().max(1.0));
    }

    // Permute unit IDs, swap component period blocks (preserving within-component order), and reverse rows.
    let unit_perm = [7, 2, 11, 0, 9, 4, 1, 10, 6, 3, 8, 5];
    let comp_time_remap = [20usize, 0, 10];
    let remap_time = |t: usize| -> usize { comp_time_remap[t / 10] + (t % 10) };

    let n = y.len();
    let perm_rows: Vec<usize> = (0..n).rev().collect();
    let y_p: Vec<f64> = perm_rows.iter().map(|&r| y[r]).collect();
    let u_p: Vec<usize> = perm_rows.iter().map(|&r| unit_perm[unit_id[r]]).collect();
    let t_p: Vec<usize> = perm_rows.iter().map(|&r| remap_time(time_id[r])).collect();
    let g_p: Vec<Option<usize>> = perm_rows
        .iter()
        .map(|&r| first_treat[r].map(remap_time))
        .collect();

    let fit_p = BorusyakImputation::fit(&y_p, &u_p, &t_p, &g_p, &cfg)
        .expect("permuted K=3 panel must succeed");
    assert!(
        (fit_p.overall_att - fit.overall_att).abs() <= 1e-11 * fit.overall_att.abs().max(1.0),
        "permutation ATT drift: {} vs {}",
        fit_p.overall_att,
        fit.overall_att
    );
    assert!(
        (fit_p.overall_se - fit.overall_se).abs() <= 1e-11 * fit.overall_se.abs().max(1.0),
        "permutation SE drift: {} vs {}",
        fit_p.overall_se,
        fit.overall_se
    );
}

#[test]
fn bjs_cross_component_bridge_excluded_and_all_unidentified_errors() {
    let mut y = Vec::new();
    let mut unit_id = Vec::new();
    let mut time_id = Vec::new();
    let mut first_treat = Vec::new();

    // Two strictly disconnected untreated components:
    // Comp 0: units 0..3, periods 0..3 (unit 2 treated at t=2).
    // Comp 1: units 3..6, periods 10..13 (unit 5 treated at t=12).
    for (u_base, t_base) in [(0usize, 0usize), (3usize, 10usize)] {
        for du in 0..3usize {
            let u = u_base + du;
            let g = if du == 2 { Some(t_base + 2) } else { None };
            for dt in 0..3usize {
                let t = t_base + dt;
                let tau = if g.is_some_and(|g0| t >= g0) {
                    2.5
                } else {
                    0.0
                };
                y.push(0.5 * (u as f64) + 0.3 * (t as f64) + tau + 0.05 * ((du + dt) as f64));
                unit_id.push(u);
                time_id.push(t);
                first_treat.push(g);
            }
        }
    }

    let cfg = BorusyakConfig::default();
    let base_fit =
        BorusyakImputation::fit(&y, &unit_id, &time_id, &first_treat, &cfg).expect("base fit");
    assert_eq!(base_fit.n_treated_identified, 2);
    assert_eq!(base_fit.n_treated_unidentified, 0);

    // Add a treated cell bridging Comp 0 unit (u=0) and Comp 1 period (t=12): u_comp[u] != t_comp[t].
    let mut y_b = y.clone();
    let mut u_b = unit_id.clone();
    let mut t_b = time_id.clone();
    let mut g_b = first_treat.clone();
    y_b.push(999.0);
    u_b.push(0);
    t_b.push(12);
    g_b.push(Some(12));

    let bridge_fit =
        BorusyakImputation::fit(&y_b, &u_b, &t_b, &g_b, &cfg).expect("bridge excluded");
    assert_eq!(bridge_fit.n_treated_identified, 2);
    assert_eq!(bridge_fit.n_treated_unidentified, 1);
    assert!((bridge_fit.overall_att - base_fit.overall_att).abs() <= 1e-12);
    assert!((bridge_fit.overall_se - base_fit.overall_se).abs() <= 1e-12);

    // When the ONLY treated observation bridges two disconnected untreated components -> InsufficientObservations.
    let mut y_only = Vec::new();
    let mut u_only = Vec::new();
    let mut t_only = Vec::new();
    let mut g_only = Vec::new();
    for (u_base, t_base) in [(0usize, 0usize), (3usize, 10usize)] {
        for du in 0..2usize {
            for dt in 0..2usize {
                y_only.push((du + dt) as f64);
                u_only.push(u_base + du);
                t_only.push(t_base + dt);
                g_only.push(None);
            }
        }
    }
    // Single cross-component treated cell.
    y_only.push(5.0);
    u_only.push(0);
    t_only.push(10);
    g_only.push(Some(10));

    assert!(matches!(
        BorusyakImputation::fit(&y_only, &u_only, &t_only, &g_only, &cfg),
        Err(SoError::InsufficientObservations { .. })
    ));
}

#[test]
fn bjs_cg_max_iter_one_on_long_path_returns_convergence_failure() {
    // 30-unit x 30-period untreated bipartite path graph (59 edges, 60 vertices).
    // Setting untreated y = 0 lets HDFE demean converge immediately so the convergence
    // failure is guaranteed to originate from the BJS Laplacian CG solve itself.
    let m = 30usize;
    let mut y = Vec::new();
    let mut unit_id = Vec::new();
    let mut time_id = Vec::new();
    let mut first_treat = Vec::new();

    for u in 0..m {
        y.push(0.0);
        unit_id.push(u);
        time_id.push(u);
        first_treat.push(None);
        if u + 1 < m {
            y.push(0.0);
            unit_id.push(u);
            time_id.push(u + 1);
            first_treat.push(None);
        }
    }
    // Identified treated cell linking the two opposite ends of the 60-vertex path.
    y.push(3.0);
    unit_id.push(0);
    time_id.push(m - 1);
    first_treat.push(Some(m - 1));

    let cfg_fail = BorusyakConfig {
        hdfe_tol: 1e-10,
        hdfe_max_iter: 1,
        alpha: 0.05,
    };
    assert!(matches!(
        BorusyakImputation::fit(&y, &unit_id, &time_id, &first_treat, &cfg_fail),
        Err(SoError::ConvergenceFailure { .. })
    ));

    let cfg_ok = BorusyakConfig {
        hdfe_tol: 1e-10,
        hdfe_max_iter: 10_000,
        alpha: 0.05,
    };
    let fit = BorusyakImputation::fit(&y, &unit_id, &time_id, &first_treat, &cfg_ok)
        .expect("path graph must converge with sufficient iterations");
    assert!((fit.overall_att - 3.0).abs() <= 1e-12);
}

#[test]
fn noiseless_tiny_scale_panel_iv_and_rdd_do_not_underflow_error() {
    let mut rng = SoRng::seed(4242);
    let n = 520usize; // >= 512 to exercise blocked dot/l2_norm subnormal threshold
    let scale = 1e-155_f64;

    // 1. Noiseless FeOlsModel (unweighted and weighted) at 1e-155 scale -> ~1e-171 rounding residuals.
    let mut firms = Vec::with_capacity(n);
    let mut years = Vec::with_capacity(n);
    let mut x_vec = Vec::with_capacity(n);
    let mut y_fe = Vec::with_capacity(n);
    let mut w_fe = Vec::with_capacity(n);
    for i in 0..n {
        let f = i / 10;
        let t = i % 10;
        let xv = rng.standard_normal();
        firms.push(f);
        years.push(t);
        x_vec.push(xv);
        y_fe.push(scale * (2.5 * xv + 0.3 * (f as f64) - 0.2 * (t as f64)));
        w_fe.push(1.0 + 0.1 * ((i % 5) as f64));
    }
    let x_fe = Mat::from_fn(n, 1, |i, _| x_vec[i]);
    let fit_unw = FeOlsModel::fit(
        &y_fe,
        x_fe.as_ref(),
        &[&firms, &years],
        &FeOlsConfig::default(),
    )
    .expect("noiseless 1e-155 unweighted FeOls must not fail with NumericalInstability");
    assert!((fit_unw.coefficients[0] / scale - 2.5).abs() <= 1e-10);

    let cfg_w = FeOlsConfig {
        weights: Weights::Analytic(w_fe),
        ..FeOlsConfig::default()
    };
    let fit_w = FeOlsModel::fit(&y_fe, x_fe.as_ref(), &[&firms, &years], &cfg_w)
        .expect("noiseless 1e-155 weighted FeOls must not fail with NumericalInstability");
    assert!((fit_w.coefficients[0] / scale - 2.5).abs() <= 1e-10);

    // 2. Noiseless IvModel (2SLS & LIML) at n = 520 and 1e-155 outcome scale.
    let x_exog = Mat::from_fn(n, 1, |_, _| 1.0);
    let z_excl = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            ((i % 17) as f64) - 8.0
        } else {
            (((i * 3) % 19) as f64) - 9.0
        }
    });
    let x_endog = Mat::from_fn(n, 1, |i, _| {
        0.7 * z_excl[(i, 0)] - 0.4 * z_excl[(i, 1)] + 0.2 * rng.standard_normal()
    });
    let y_iv: Vec<f64> = (0..n)
        .map(|i| scale * (1.2 + 3.0 * x_endog[(i, 0)]))
        .collect();
    for est in [IvEstimator::TwoSls, IvEstimator::Liml] {
        let iv_fit = IvModel::fit(
            &y_iv,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &IvConfig {
                estimator: est,
                ..IvConfig::default()
            },
        )
        .expect("noiseless 1e-155 IV must not fail with NumericalInstability");
        assert!((iv_fit.coefficients[1] / scale - 3.0).abs() <= 1e-10);
    }

    // 3. Noiseless Sharp RDD at 1e-155 outcome scale.
    let n_rdd = 120usize;
    let r_var: Vec<f64> = (0..n_rdd)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((n_rdd - 1) as f64))
        .collect();
    let y_rdd: Vec<f64> = r_var
        .iter()
        .map(|&r| scale * (1.0 + 0.5 * r + if r >= 0.0 { 2.0 } else { 0.0 }))
        .collect();
    let rdd_fit = RddModel::fit(&y_rdd, &r_var, None, 0.0, &RddConfig::default())
        .expect("noiseless 1e-155 RDD must not fail with NumericalInstability");
    assert!((rdd_fit.tau_conventional / scale - 2.0).abs() <= 1e-10);
}

#[test]
fn subnormal_active_weights_preserve_exact_mantissa_ratios() {
    // Subnormal weights with non-power-of-two w_max = 1.5e-309 (< f64::MIN_POSITIVE) and
    // finite reciprocal sum (sum_w ~ 4e-308, 1/sum_w ~ 2.5e307) must be scaled by an exact
    // power of two (`exact_pow2_scale(w_max) = 2^-1026`) so mantissa ratios match dyadic-scaled
    // normal weights bit-for-bit (0 ULP).
    let n = 32usize;
    let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { (i as f64) - 15.5 });
    let y: Vec<f64> = (0..n)
        .map(|i| 1.2 + 0.7 * (i as f64) + (((i * 7) % 5) as f64) * 0.15)
        .collect();
    let w_sub: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 1.5e-309 } else { 1.0e-309 })
        .collect();
    assert!(w_sub.iter().all(|&w| w > 0.0 && w < f64::MIN_POSITIVE));
    let w_norm: Vec<f64> = w_sub
        .iter()
        .map(|&w| so_linalg::scale_by_pow2_exp(w, 1026))
        .collect();

    let fit_sub = FeOlsModel::fit(
        &y,
        x.as_ref(),
        &[],
        &FeOlsConfig {
            weights: Weights::Analytic(w_sub),
            ..FeOlsConfig::default()
        },
    )
    .expect("subnormal weighted FeOls fit");
    let fit_norm = FeOlsModel::fit(
        &y,
        x.as_ref(),
        &[],
        &FeOlsConfig {
            weights: Weights::Analytic(w_norm),
            ..FeOlsConfig::default()
        },
    )
    .expect("dyadic-scaled normal weighted FeOls fit");

    for j in 0..2 {
        assert_eq!(
            fit_sub.coefficients[j].to_bits(),
            fit_norm.coefficients[j].to_bits(),
            "subnormal weight mantissa drift at coef {j}: {} vs {}",
            fit_sub.coefficients[j],
            fit_norm.coefficients[j]
        );
    }
}

#[test]
fn adr005_fe_ols_frequency_replication_and_compressed_singleton_rule() {
    use so_core::{MissingPolicy, WeightKind, Weights};
    use so_linalg::{mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

    // Group 0: 2 rows with fw=[2, 1] (sum=3)
    // Group 1: 2 rows with fw=[1, 2] (sum=3)
    // Group 2: 1 compressed row with fw=[3] (NOT a singleton under Frequency!)
    // Group 3: 1 row with fw=[1] (TRUE singleton -> dropped!)
    // Group 4: 1 row with fw=[0] (zero weight -> excluded!)
    let fe = vec![0usize, 0, 1, 1, 2, 3, 4];
    let cl = vec![0usize, 0, 1, 1, 2, 3, 99];
    let x_vals = [1.0, 2.5, -0.5, 1.8, 0.7, 10.0, 100.0];
    let x = Mat::from_fn(7, 1, |i, _| x_vals[i]);
    let y = vec![2.3, 4.9, 1.2, 5.1, 3.8, -50.0, 999.0];
    let fw = vec![2.0, 1.0, 1.0, 2.0, 3.0, 1.0, 0.0];

    // Expanded dataset matching fw (Group 2 expands to 3 identical rows -> NOT singleton; Group 3 has 1 row -> singleton).
    let mut fe_exp = Vec::new();
    let mut cl_exp = Vec::new();
    let mut x_exp_v = Vec::new();
    let mut y_exp = Vec::new();
    for i in 0..7 {
        for _ in 0..(fw[i] as usize) {
            fe_exp.push(fe[i]);
            cl_exp.push(cl[i]);
            x_exp_v.push(x_vals[i]);
            y_exp.push(y[i]);
        }
    }
    let x_exp = Mat::from_fn(y_exp.len(), 1, |i, _| x_exp_v[i]);

    for (vcov_f, vcov_e) in [
        (PanelVcovSpec::Homoskedastic, PanelVcovSpec::Homoskedastic),
        (PanelVcovSpec::HC0, PanelVcovSpec::HC0),
        (PanelVcovSpec::HC1, PanelVcovSpec::HC1),
        (
            PanelVcovSpec::OneWayCluster {
                clusters: cl.clone(),
                small_sample_correction: true,
            },
            PanelVcovSpec::OneWayCluster {
                clusters: cl_exp.clone(),
                small_sample_correction: true,
            },
        ),
    ] {
        let fit_f = FeOlsModel::fit(
            &y,
            x.as_ref(),
            &[&fe],
            &FeOlsConfig {
                vcov: vcov_f,
                weights: Weights::frequency(fw.clone()).expect("fw"),
                missing: MissingPolicy::Raise,
                drop_singletons: true,
                ..FeOlsConfig::default()
            },
        )
        .expect("compressed freq FeOls fit");
        let fit_e = FeOlsModel::fit(
            &y_exp,
            x_exp.as_ref(),
            &[&fe_exp],
            &FeOlsConfig {
                vcov: vcov_e,
                drop_singletons: true,
                ..FeOlsConfig::default()
            },
        )
        .expect("expanded FeOls fit");

        assert_eq!(fit_f.weight_kind, WeightKind::Frequency);
        assert_eq!(fit_f.n_singletons_dropped, 1);
        assert_eq!(fit_e.n_singletons_dropped, 1);
        // Active rows in compressed: rows 0..=4 (5 rows, N_f = 9, absorbed_dof = 3, rank = 1, df_resid = 5).
        assert_eq!(fit_f.n_obs, 5);
        assert!((fit_f.n_eff - 9.0).abs() <= 1e-14);
        assert_eq!(fit_f.absorbed_dof, 3);
        assert!((fit_f.df_resid - fit_e.df_resid).abs() <= 1e-14);
        assert!((fit_f.coefficients[0] - fit_e.coefficients[0]).abs() <= 1e-12);
        assert!(
            (fit_f.std_errors[0] - fit_e.std_errors[0]).abs() <= 1e-12,
            "FeOls freq SE mismatch ({}): {} vs {}",
            fit_f.vcov_kind,
            fit_f.std_errors[0],
            fit_e.std_errors[0]
        );
    }

    // Unabsorbed (fe_groups = &[], absorbed_dof == 0) preserves Frequency replication identity for HC2/HC3/HC4.
    let x_unabs = Mat::from_fn(7, 2, |i, j| if j == 0 { 1.0 } else { x_vals[i] });
    let x_unabs_exp = Mat::from_fn(y_exp.len(), 2, |i, j| if j == 0 { 1.0 } else { x_exp_v[i] });
    for hc_spec in [PanelVcovSpec::HC2, PanelVcovSpec::HC3, PanelVcovSpec::HC4] {
        let fit_uf = FeOlsModel::fit(
            &y,
            x_unabs.as_ref(),
            &[],
            &FeOlsConfig {
                vcov: hc_spec.clone(),
                weights: Weights::frequency(fw.clone()).expect("fw"),
                ..FeOlsConfig::default()
            },
        )
        .expect("unabsorbed freq HC2..HC4 fit");
        let fit_ue = FeOlsModel::fit(
            &y_exp,
            x_unabs_exp.as_ref(),
            &[],
            &FeOlsConfig {
                vcov: hc_spec,
                ..FeOlsConfig::default()
            },
        )
        .expect("unabsorbed expanded HC2..HC4 fit");
        assert_eq!(fit_uf.absorbed_dof, 0);
        for j in 0..2 {
            assert!((fit_uf.coefficients[j] - fit_ue.coefficients[j]).abs() <= 1e-12);
            assert!((fit_uf.std_errors[j] - fit_ue.std_errors[j]).abs() <= 1e-12);
        }
    }

    // RowMajor == ColMajor parity for weighted FeOls.
    let x_row_buf = mat_to_row_major(x.as_ref());
    let x_row = mat_ref_row_major(&x_row_buf, 7, 1).expect("row major");
    let x_col_buf: Vec<f64> = x_vals.to_vec();
    let x_col = mat_ref_col_major(&x_col_buf, 7, 1).expect("col major");
    let cfg_an = FeOlsConfig {
        weights: Weights::analytic(vec![0.5, 1.5, 2.0, 0.8, 1.2, 0.0, 0.0]).expect("aw"),
        ..FeOlsConfig::default()
    };
    let fit_rm = FeOlsModel::fit(&y, x_row, &[&fe], &cfg_an).expect("row major FeOls");
    let fit_cm = FeOlsModel::fit(&y, x_col, &[&fe], &cfg_an).expect("col major FeOls");
    assert!((fit_rm.coefficients[0] - fit_cm.coefficients[0]).abs() <= 1e-13);
    assert!((fit_rm.std_errors[0] - fit_cm.std_errors[0]).abs() <= 1e-13);
}

#[test]
fn adr005_fe_ols_and_iv_scale_invariance_missing_and_refusals() {
    use so_core::{HacKernel, MissingPolicy, Table, Weights};

    let mut rng = SoRng::seed(4242);
    let n = 40usize;
    let fe: Vec<usize> = (0..n).map(|i| i % 8).collect();
    let cl: Vec<usize> = (0..n).map(|i| i % 8).collect();
    let x_exog = Mat::from_fn(n, 1, |_, _| rng.standard_normal());
    let z_excl = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
    let mut x_endog = Mat::<f64>::zeros(n, 1);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let u = rng.standard_normal();
        let d = 0.5 * x_exog[(i, 0)] + 0.8 * z_excl[(i, 0)] - 0.6 * z_excl[(i, 1)]
            + 0.5 * u
            + 0.5 * rng.standard_normal();
        x_endog[(i, 0)] = d;
        y.push(0.4 * (fe[i] as f64) + 1.2 * x_exog[(i, 0)] + 2.0 * d + u);
    }
    let aw: Vec<f64> = (0..n)
        .map(|i| {
            if i == n - 1 {
                0.0
            } else {
                0.5 + ((i % 5) as f64) * 0.4
            }
        })
        .collect();
    let fw: Vec<f64> = (0..n)
        .map(|i| {
            if i == n - 1 {
                0.0
            } else {
                (1 + (i % 3)) as f64
            }
        })
        .collect();

    // 1. IV 2SLS & Fuller Frequency row-replication identity with HDFE + HC0/HC1/Cluster
    //    (and unabsorbed HC3 where absorbed_dof == 0; absorbed-FE HC2..HC4 are refused per ADR-007).
    let mut y_e = Vec::new();
    let mut xe_rows = Vec::new();
    let mut xd_rows = Vec::new();
    let mut ze_rows = Vec::new();
    let mut fe_e = Vec::new();
    let mut cl_e = Vec::new();
    for i in 0..n {
        for _ in 0..(fw[i] as usize) {
            y_e.push(y[i]);
            xe_rows.push(x_exog[(i, 0)]);
            xd_rows.push(x_endog[(i, 0)]);
            ze_rows.push([z_excl[(i, 0)], z_excl[(i, 1)]]);
            fe_e.push(fe[i]);
            cl_e.push(cl[i]);
        }
    }
    let m = y_e.len();
    let xe_m = Mat::from_fn(m, 1, |i, _| xe_rows[i]);
    let xd_m = Mat::from_fn(m, 1, |i, _| xd_rows[i]);
    let ze_m = Mat::from_fn(m, 2, |i, j| ze_rows[i][j]);

    for (est, vcov_f, vcov_e, use_fe) in [
        (
            IvEstimator::TwoSls,
            PanelVcovSpec::Homoskedastic,
            PanelVcovSpec::Homoskedastic,
            true,
        ),
        (
            IvEstimator::TwoSls,
            PanelVcovSpec::HC0,
            PanelVcovSpec::HC0,
            true,
        ),
        (
            IvEstimator::TwoSls,
            PanelVcovSpec::HC1,
            PanelVcovSpec::HC1,
            true,
        ),
        (
            IvEstimator::TwoSls,
            PanelVcovSpec::HC3,
            PanelVcovSpec::HC3,
            false,
        ),
        (
            IvEstimator::Fuller(1.0),
            PanelVcovSpec::OneWayCluster {
                clusters: cl.clone(),
                small_sample_correction: true,
            },
            PanelVcovSpec::OneWayCluster {
                clusters: cl_e.clone(),
                small_sample_correction: true,
            },
            true,
        ),
    ] {
        let fit_f = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &IvConfig {
                estimator: est,
                vcov: vcov_f,
                weights: Weights::frequency(fw.clone()).expect("fw"),
                fe_groups: use_fe.then(|| vec![fe.clone()]),
                ..IvConfig::default()
            },
        )
        .expect("freq IV fit");
        let fit_e = IvModel::fit(
            &y_e,
            Some(xe_m.as_ref()),
            xd_m.as_ref(),
            ze_m.as_ref(),
            &IvConfig {
                estimator: est,
                vcov: vcov_e,
                fe_groups: use_fe.then(|| vec![fe_e.clone()]),
                ..IvConfig::default()
            },
        )
        .expect("expanded IV fit");
        for j in 0..2 {
            assert!((fit_f.coefficients[j] - fit_e.coefficients[j]).abs() <= 1e-11);
            assert!((fit_f.std_errors[j] - fit_e.std_errors[j]).abs() <= 1e-11);
        }
        assert!((fit_f.df_resid - fit_e.df_resid).abs() <= 1e-12);
    }

    // 2. IV Analytic positive-scale invariance (7.5, 1e120, dyadic 0-ULP 8.0).
    let base_iv = IvModel::fit(
        &y,
        Some(x_exog.as_ref()),
        x_endog.as_ref(),
        z_excl.as_ref(),
        &IvConfig {
            weights: Weights::analytic(aw.clone()).expect("aw"),
            fe_groups: Some(vec![fe.clone()]),
            ..IvConfig::default()
        },
    )
    .expect("base analytic IV");
    for &c in &[7.5_f64, 1e120_f64, 8.0_f64] {
        let sc_iv = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &IvConfig {
                weights: Weights::analytic(aw.iter().map(|&v| v * c).collect()).expect("aw_s"),
                fe_groups: Some(vec![fe.clone()]),
                ..IvConfig::default()
            },
        )
        .expect("scaled analytic IV");
        for j in 0..2 {
            if c == 8.0 {
                assert_eq!(
                    sc_iv.coefficients[j].to_bits(),
                    base_iv.coefficients[j].to_bits()
                );
                assert_eq!(
                    sc_iv.std_errors[j].to_bits(),
                    base_iv.std_errors[j].to_bits()
                );
            } else {
                assert!((sc_iv.coefficients[j] - base_iv.coefficients[j]).abs() <= 1e-12);
                assert!((sc_iv.std_errors[j] - base_iv.std_errors[j]).abs() <= 1e-12);
            }
        }
    }

    // 3. Sampling refusals & allowed paths on FeOls & IV.
    let w_samp = Weights::sampling(aw.clone()).expect("pw");
    assert!(matches!(
        FeOlsModel::fit(
            &y,
            x_exog.as_ref(),
            &[&fe],
            &FeOlsConfig {
                vcov: PanelVcovSpec::Homoskedastic,
                weights: w_samp.clone(),
                ..FeOlsConfig::default()
            },
        ),
        Err(SoError::InvalidInput(_))
    ));
    for bad_vcov in [
        PanelVcovSpec::HC2,
        PanelVcovSpec::HC3,
        PanelVcovSpec::HC4,
        PanelVcovSpec::Hac {
            kernel: HacKernel::Bartlett,
            lags: Some(1),
        },
    ] {
        assert!(matches!(
            FeOlsModel::fit(
                &y,
                x_exog.as_ref(),
                &[&fe],
                &FeOlsConfig {
                    vcov: bad_vcov.clone(),
                    weights: w_samp.clone(),
                    ..FeOlsConfig::default()
                },
            ),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            IvModel::fit(
                &y,
                Some(x_exog.as_ref()),
                x_endog.as_ref(),
                z_excl.as_ref(),
                &IvConfig {
                    vcov: bad_vcov,
                    weights: w_samp.clone(),
                    ..IvConfig::default()
                },
            ),
            Err(SoError::UnsupportedOperation(_))
        ));
    }
    let fe_samp_hc1 = FeOlsModel::fit(
        &y,
        x_exog.as_ref(),
        &[&fe],
        &FeOlsConfig {
            vcov: PanelVcovSpec::HC1,
            weights: w_samp.clone(),
            ..FeOlsConfig::default()
        },
    )
    .expect("FeOls sampling HC1");
    assert!(fe_samp_hc1.diagnostics().log_likelihood.is_none());

    // 4. Formula MissingPolicy::Omit + weights + I64 FE column under `.` expansion + Propagate/Inf refusals.
    let mut y_nan = y.clone();
    y_nan[5] = f64::NAN;
    let tbl = Table::from_columns([
        ("y".to_owned(), so_core::OwnedColumn::F64(y_nan)),
        (
            "x1".to_owned(),
            so_core::OwnedColumn::F64((0..n).map(|i| x_exog[(i, 0)]).collect()),
        ),
        (
            "fe".to_owned(),
            so_core::OwnedColumn::I64(fe.iter().map(|&g| g as i64).collect()),
        ),
    ])
    .expect("table");
    let fe_f = FeOlsModel::fit_formula(
        "y ~ . | fe",
        &tbl.as_view(),
        &FeOlsConfig {
            weights: Weights::analytic(aw.clone()).expect("aw"),
            missing: MissingPolicy::Omit,
            ..FeOlsConfig::default()
        },
    )
    .expect("FeOls fit_formula with . | fe and Omit");
    assert_eq!(fe_f.n_obs, n - 2); // 1 NaN + 1 zero-weight row

    assert!(matches!(
        FeOlsModel::fit_formula(
            "y ~ x1 | fe",
            &tbl.as_view(),
            &FeOlsConfig {
                missing: MissingPolicy::Propagate,
                ..FeOlsConfig::default()
            },
        ),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn adr005_round2_audit_regressions() {
    use crate::{c_statistic, endogeneity_c_statistic};
    use so_core::{HacKernel, MissingPolicy, OwnedColumn, Table, Weights};
    use so_infer::Sample;

    // S1(a,b,c) + S2(a,b,c): 12-row overidentified IV with intercept & fw=[2,3,1,4,2,5,1,3,2,4,0,3] (N_f=30).
    let mut rng = SoRng::seed(20261227);
    let n = 12usize;
    let fw = vec![2.0, 3.0, 1.0, 4.0, 2.0, 5.0, 1.0, 3.0, 2.0, 4.0, 0.0, 3.0];
    let aw = vec![0.6, 1.4, 0.8, 2.2, 1.1, 1.9, 0.7, 1.3, 0.9, 1.6, 0.0, 1.5];
    let cl: Vec<usize> = vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 99, 3];
    let tid: Vec<usize> = vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 99, 1];
    let x_exog = Mat::from_fn(
        n,
        2,
        |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
    );
    let z_excl = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
    let mut x_endog = Mat::<f64>::zeros(n, 1);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let u = rng.standard_normal();
        let d = 0.5 + 0.4 * x_exog[(i, 1)] + 0.9 * z_excl[(i, 0)] - 0.7 * z_excl[(i, 1)]
            + 0.6 * u
            + 0.3 * rng.standard_normal();
        x_endog[(i, 0)] = d;
        y.push(1.5 + 0.8 * x_exog[(i, 1)] + 2.2 * d + u);
    }

    let mut y_e = Vec::new();
    let mut xe_e_rows = Vec::new();
    let mut xd_e_rows = Vec::new();
    let mut ze_e_rows = Vec::new();
    let mut cl_e = Vec::new();
    let mut tid_e = Vec::new();
    for i in 0..n {
        for _ in 0..(fw[i] as usize) {
            y_e.push(y[i]);
            xe_e_rows.push([x_exog[(i, 0)], x_exog[(i, 1)]]);
            xd_e_rows.push(x_endog[(i, 0)]);
            ze_e_rows.push([z_excl[(i, 0)], z_excl[(i, 1)]]);
            cl_e.push(cl[i]);
            tid_e.push(tid[i]);
        }
    }
    let m = y_e.len();
    let xe_e = Mat::from_fn(m, 2, |i, j| xe_e_rows[i][j]);
    let xd_e = Mat::from_fn(m, 1, |i, _| xd_e_rows[i]);
    let ze_e = Mat::from_fn(m, 2, |i, j| ze_e_rows[i][j]);

    // S1(a,b,c): Verify r_squared, first_stage_f, cragg_donald_f, kleibergen_paap_rk_f,
    // anderson_rubin_test, overid_test (Sargan & Hansen J), centered_j_test, wu_hausman_test
    // across Homoskedastic, HC1, OneWayCluster, and DriscollKraay.
    for (vcov_f, vcov_e) in [
        (PanelVcovSpec::Homoskedastic, PanelVcovSpec::Homoskedastic),
        (PanelVcovSpec::HC1, PanelVcovSpec::HC1),
        (
            PanelVcovSpec::OneWayCluster {
                clusters: cl.clone(),
                small_sample_correction: true,
            },
            PanelVcovSpec::OneWayCluster {
                clusters: cl_e.clone(),
                small_sample_correction: true,
            },
        ),
        (
            PanelVcovSpec::DriscollKraay {
                time_ids: tid.clone(),
                lags: Some(1),
            },
            PanelVcovSpec::DriscollKraay {
                time_ids: tid_e.clone(),
                lags: Some(1),
            },
        ),
    ] {
        let fit_f = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &IvConfig {
                vcov: vcov_f,
                weights: Weights::frequency(fw.clone()).expect("fw"),
                ..IvConfig::default()
            },
        )
        .expect("freq 2SLS");
        let fit_e = IvModel::fit(
            &y_e,
            Some(xe_e.as_ref()),
            xd_e.as_ref(),
            ze_e.as_ref(),
            &IvConfig {
                vcov: vcov_e,
                ..IvConfig::default()
            },
        )
        .expect("exp 2SLS");

        assert!(
            (fit_f.r_squared - fit_e.r_squared).abs() <= 1e-11,
            "S1(a) IV freq R^2 mismatch: {} vs {}",
            fit_f.r_squared,
            fit_e.r_squared
        );
        assert!(
            (fit_f.diagnostics.first_stage_f[0] - fit_e.diagnostics.first_stage_f[0]).abs()
                <= 1e-10
        );
        assert!(
            (fit_f.diagnostics.cragg_donald_f - fit_e.diagnostics.cragg_donald_f).abs() <= 1e-10
        );
        assert!(
            (fit_f.diagnostics.kleibergen_paap_rk_f - fit_e.diagnostics.kleibergen_paap_rk_f).abs()
                <= 1e-10
        );
        assert!(
            (fit_f.diagnostics.anderson_rubin_test.statistic
                - fit_e.diagnostics.anderson_rubin_test.statistic)
                .abs()
                <= 1e-10
                    * fit_e
                        .diagnostics
                        .anderson_rubin_test
                        .statistic
                        .abs()
                        .max(1.0),
            "AR mismatch ({}): {} vs {}",
            fit_f.vcov_kind,
            fit_f.diagnostics.anderson_rubin_test.statistic,
            fit_e.diagnostics.anderson_rubin_test.statistic
        );
        assert!(
            (fit_f.diagnostics.overid_test.as_ref().unwrap().statistic
                - fit_e.diagnostics.overid_test.as_ref().unwrap().statistic)
                .abs()
                <= 1e-10
        );
        assert!(
            (fit_f
                .diagnostics
                .centered_j_test
                .as_ref()
                .unwrap()
                .statistic
                - fit_e
                    .diagnostics
                    .centered_j_test
                    .as_ref()
                    .unwrap()
                    .statistic)
                .abs()
                <= 1e-10,
            "S1(c) centered_j mismatch ({}): {} vs {}",
            fit_f.vcov_kind,
            fit_f
                .diagnostics
                .centered_j_test
                .as_ref()
                .unwrap()
                .statistic,
            fit_e
                .diagnostics
                .centered_j_test
                .as_ref()
                .unwrap()
                .statistic
        );
        assert!(
            (fit_f.diagnostics.endogeneity_test.statistic
                - fit_e.diagnostics.endogeneity_test.statistic)
                .abs()
                <= 1e-10
        );
    }

    // S1(a) Analytic weighted centered R^2 verification.
    let fit_a = IvModel::fit(
        &y,
        Some(x_exog.as_ref()),
        x_endog.as_ref(),
        z_excl.as_ref(),
        &IvConfig {
            weights: Weights::analytic(aw.clone()).expect("aw"),
            ..IvConfig::default()
        },
    )
    .expect("analytic 2SLS");
    let active_aw: Vec<f64> = aw.iter().copied().filter(|&w| w > 0.0).collect();
    let active_y: Vec<f64> = aw
        .iter()
        .zip(y.iter())
        .filter_map(|(&w, &yi)| (w > 0.0).then_some(yi))
        .collect();
    let w_sum: f64 = active_aw.iter().sum();
    let y_bar_w: f64 = active_aw
        .iter()
        .zip(active_y.iter())
        .map(|(&w, &yi)| w * yi)
        .sum::<f64>()
        / w_sum;
    let tss_w: f64 = active_aw
        .iter()
        .zip(active_y.iter())
        .map(|(&w, &yi)| w * (yi - y_bar_w).powi(2))
        .sum();
    let rss_w: f64 = (0..n)
        .filter(|&i| aw[i] > 0.0)
        .map(|i| {
            let yhat = fit_a.coefficients[0] * x_exog[(i, 0)]
                + fit_a.coefficients[1] * x_exog[(i, 1)]
                + fit_a.coefficients[2] * x_endog[(i, 0)];
            aw[i] * (y[i] - yhat).powi(2)
        })
        .sum();
    let expected_r2_w = 1.0 - rss_w / tss_w;
    assert!(
        (fit_a.r_squared - expected_r2_w).abs() <= 1e-12,
        "Analytic IV R^2 mismatch: {} vs {}",
        fit_a.r_squared,
        expected_r2_w
    );

    // S2(a): CUE under Frequency (Homoskedastic & OneWayCluster) matches row-expanded CUE.
    for (vcov_f, vcov_e) in [
        (PanelVcovSpec::Homoskedastic, PanelVcovSpec::Homoskedastic),
        (
            PanelVcovSpec::OneWayCluster {
                clusters: cl.clone(),
                small_sample_correction: true,
            },
            PanelVcovSpec::OneWayCluster {
                clusters: cl_e.clone(),
                small_sample_correction: true,
            },
        ),
    ] {
        let cue_f = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &IvConfig {
                estimator: IvEstimator::Cue,
                vcov: vcov_f,
                weights: Weights::frequency(fw.clone()).expect("fw"),
                ..IvConfig::default()
            },
        )
        .expect("freq CUE");
        let cue_e = IvModel::fit(
            &y_e,
            Some(xe_e.as_ref()),
            xd_e.as_ref(),
            ze_e.as_ref(),
            &IvConfig {
                estimator: IvEstimator::Cue,
                vcov: vcov_e,
                ..IvConfig::default()
            },
        )
        .expect("exp CUE");
        for j in 0..3 {
            assert!(
                (cue_f.coefficients[j] - cue_e.coefficients[j]).abs() <= 1e-6,
                "S2(a) CUE coef mismatch at {j}: {} vs {}",
                cue_f.coefficients[j],
                cue_e.coefficients[j]
            );
            assert!((cue_f.std_errors[j] - cue_e.std_errors[j]).abs() <= 1e-6);
        }
    }

    // S2(b): JIVE & UJIVE under Frequency (both small_sample=true & false) match row-expanded.
    for est in [IvEstimator::Jive, IvEstimator::Ujive] {
        for small_sample in [true, false] {
            let jf = IvModel::fit(
                &y,
                Some(x_exog.as_ref()),
                x_endog.as_ref(),
                z_excl.as_ref(),
                &IvConfig {
                    estimator: est,
                    weights: Weights::frequency(fw.clone()).expect("fw"),
                    small_sample,
                    ..IvConfig::default()
                },
            )
            .expect("freq JIVE/UJIVE");
            let je = IvModel::fit(
                &y_e,
                Some(xe_e.as_ref()),
                xd_e.as_ref(),
                ze_e.as_ref(),
                &IvConfig {
                    estimator: est,
                    small_sample,
                    ..IvConfig::default()
                },
            )
            .expect("exp JIVE/UJIVE");
            for j in 0..3 {
                assert!(
                    (jf.coefficients[j] - je.coefficients[j]).abs() <= 1e-11,
                    "S2(b) {est:?} coef mismatch at {j}: {} vs {}",
                    jf.coefficients[j],
                    je.coefficients[j]
                );
                assert!((jf.std_errors[j] - je.std_errors[j]).abs() <= 1e-11);
            }
        }
    }

    // S2(c): c_statistic & endogeneity_c_statistic match row-expanded Frequency, support Omit,
    // and enforce Sampling/HAC refusals.
    let c_f = c_statistic(
        &y,
        Some(x_exog.as_ref()),
        x_endog.as_ref(),
        z_excl.as_ref(),
        &[1],
        &IvConfig {
            vcov: PanelVcovSpec::HC1,
            weights: Weights::frequency(fw.clone()).expect("fw"),
            ..IvConfig::default()
        },
    )
    .expect("freq c_stat");
    let c_e = c_statistic(
        &y_e,
        Some(xe_e.as_ref()),
        xd_e.as_ref(),
        ze_e.as_ref(),
        &[1],
        &IvConfig {
            vcov: PanelVcovSpec::HC1,
            ..IvConfig::default()
        },
    )
    .expect("exp c_stat");
    assert!((c_f.statistic - c_e.statistic).abs() <= 1e-10);

    let ec_f = endogeneity_c_statistic(
        &y,
        Some(x_exog.as_ref()),
        x_endog.as_ref(),
        z_excl.as_ref(),
        None,
        &IvConfig {
            vcov: PanelVcovSpec::HC1,
            weights: Weights::frequency(fw.clone()).expect("fw"),
            ..IvConfig::default()
        },
    )
    .expect("freq endog c_stat");
    let ec_e = endogeneity_c_statistic(
        &y_e,
        Some(xe_e.as_ref()),
        xd_e.as_ref(),
        ze_e.as_ref(),
        None,
        &IvConfig {
            vcov: PanelVcovSpec::HC1,
            ..IvConfig::default()
        },
    )
    .expect("exp endog c_stat");
    assert!((ec_f.statistic - ec_e.statistic).abs() <= 1e-10);

    // c_statistic Omit + Sampling refusal + interior HAC refusal.
    let mut y_nan = y.clone();
    y_nan[2] = f64::NAN;
    assert!(
        c_statistic(
            &y_nan,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &[1],
            &IvConfig {
                vcov: PanelVcovSpec::HC1,
                weights: Weights::analytic(aw.clone()).expect("aw"),
                missing: MissingPolicy::Omit,
                ..IvConfig::default()
            },
        )
        .is_ok()
    );
    assert!(matches!(
        c_statistic(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &[1],
            &IvConfig {
                vcov: PanelVcovSpec::Homoskedastic,
                weights: Weights::sampling(aw.clone()).expect("pw"),
                ..IvConfig::default()
            },
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        c_statistic(
            &y_nan,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &[1],
            &IvConfig {
                vcov: PanelVcovSpec::Hac {
                    kernel: HacKernel::Bartlett,
                    lags: Some(1),
                },
                missing: MissingPolicy::Omit,
                ..IvConfig::default()
            },
        ),
        Err(SoError::InvalidInput(_))
    ));

    // S3: PreparedFeOls::estimate_outcome rejects Weights::Frequency in so-infer.
    let fe_s3 = vec![0usize, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2];
    let x_s3 = Mat::from_fn(n, 1, |i, _| x_exog[(i, 1)]);
    let prep_freq = FeOlsModel::prepare(
        x_s3.as_ref(),
        &[&fe_s3],
        &FeOlsConfig {
            weights: Weights::frequency(fw.clone()).expect("fw"),
            ..FeOlsConfig::default()
        },
    )
    .expect("prepare freq");
    let unit_ids: Vec<i64> = (0..n).map(|i| i as i64).collect();
    let sample = Sample::new(&unit_ids, None).expect("sample");
    let rows = sample.rows();
    assert!(matches!(
        prep_freq.estimate_outcome(&rows, &y, None, 0),
        Err(SoError::InvalidInput(_))
    ));

    // S4: FeOlsModel::fit_multi omits NaN in config.weights under MissingPolicy::Omit.
    let mut w_nan = aw.clone();
    w_nan[1] = f64::NAN;
    let y2: Vec<f64> = y.iter().map(|&v| v * 0.5 + 1.0).collect();
    let multi_omit = FeOlsModel::fit_multi(
        &[&y, &y2],
        x_s3.as_ref(),
        &[&fe_s3],
        &FeOlsConfig {
            weights: Weights::Analytic(w_nan),
            ..FeOlsConfig::default()
        },
        MissingPolicy::Omit,
    )
    .expect("fit_multi Omit NaN weights");
    assert_eq!(multi_omit.len(), 2);
    assert_eq!(multi_omit[0].n_obs_input, n);
    assert_eq!(multi_omit[0].n_obs, n - 2); // 1 NaN weight + 1 zero weight

    // S7(b): IvModel::fit_formula rejects lossy I64 regressor > 2^53.
    let tbl_i64 = Table::from_columns([
        ("y".to_owned(), OwnedColumn::F64(y.clone())),
        (
            "big_x".to_owned(),
            OwnedColumn::I64(vec![(1_i64 << 53) + 1; n]),
        ),
        (
            "d".to_owned(),
            OwnedColumn::F64((0..n).map(|i| x_endog[(i, 0)]).collect()),
        ),
        (
            "z1".to_owned(),
            OwnedColumn::F64((0..n).map(|i| z_excl[(i, 0)]).collect()),
        ),
        (
            "z2".to_owned(),
            OwnedColumn::F64((0..n).map(|i| z_excl[(i, 1)]).collect()),
        ),
    ])
    .expect("table");
    assert!(matches!(
        IvModel::fit_formula(
            "y ~ big_x | (d ~ z1 + z2)",
            &tbl_i64.as_view(),
            &IvConfig::default(),
        ),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn adr007_absorbed_fe_hc2_hc3_hc4_refusal_and_unabsorbed_allow() {
    use so_core::{MissingPolicy, OwnedColumn, Table};

    let mut rng = SoRng::seed(7007);
    let n = 48usize;
    let firms: Vec<usize> = (0..n).map(|i| i / 6).collect();
    let years: Vec<usize> = (0..n).map(|i| i % 6).collect();
    let x1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let z1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let z2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let mut endog = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let u = rng.standard_normal();
        let d = 0.6 * x1[i] + 0.9 * z1[i] - 0.5 * z2[i] + 0.4 * u + 0.5 * rng.standard_normal();
        endog.push(d);
        y.push(0.5 * (firms[i] as f64) - 0.3 * (years[i] as f64) + 1.4 * x1[i] + 2.1 * d + u);
    }
    let x_mat = Mat::from_fn(n, 2, |i, j| if j == 0 { x1[i] } else { endog[i] });
    let x_exog = Mat::from_fn(n, 1, |i, _| x1[i]);
    let x_endog = Mat::from_fn(n, 1, |i, _| endog[i]);
    let z_excl = Mat::from_fn(n, 2, |i, j| if j == 0 { z1[i] } else { z2[i] });

    let tbl = Table::from_columns([
        ("y".to_owned(), OwnedColumn::F64(y.clone())),
        ("x1".to_owned(), OwnedColumn::F64(x1.clone())),
        ("d".to_owned(), OwnedColumn::F64(endog.clone())),
        ("z1".to_owned(), OwnedColumn::F64(z1.clone())),
        ("z2".to_owned(), OwnedColumn::F64(z2.clone())),
        (
            "firm".to_owned(),
            OwnedColumn::I64(firms.iter().map(|&f| f as i64).collect()),
        ),
        (
            "year".to_owned(),
            OwnedColumn::I64(years.iter().map(|&t| t as i64).collect()),
        ),
    ])
    .expect("table");

    // 1. Prepare and fit base absorbed-FE models with allowed HC1 covariance.
    let base_fit = FeOlsModel::fit(
        &y,
        x_mat.as_ref(),
        &[&firms, &years],
        &FeOlsConfig {
            vcov: PanelVcovSpec::HC1,
            ..FeOlsConfig::default()
        },
    )
    .expect("absorbed FE HC1 fit");
    assert!(base_fit.absorbed_dof > 0);
    let prepared = FeOlsModel::prepare(x_mat.as_ref(), &[&firms, &years], &FeOlsConfig::default())
        .expect("prepared FE");
    let mut fit_with_prep = base_fit.clone();
    fit_with_prep.attach_prepared(std::sync::Arc::new(prepared.clone()));

    // 2. ADR-007 N1: HC2/HC3/HC4 MUST return Err(SoError::UnsupportedOperation) across all
    //    absorbed-FE entry points (FeOlsModel, PreparedFeOls, FeOlsFit::with_vcov/recompute_vcov,
    //    and IvModel fit/fit_formula/c_statistic).
    for bad_hc in [PanelVcovSpec::HC2, PanelVcovSpec::HC3, PanelVcovSpec::HC4] {
        let fe_cfg = FeOlsConfig {
            vcov: bad_hc.clone(),
            ..FeOlsConfig::default()
        };
        assert!(matches!(
            FeOlsModel::fit(&y, x_mat.as_ref(), &[&firms, &years], &fe_cfg),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            FeOlsModel::prepare(x_mat.as_ref(), &[&firms, &years], &fe_cfg),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            FeOlsModel::fit_formula("y ~ x1 + d | firm + year", &tbl.as_view(), &fe_cfg),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            FeOlsModel::fit_multi(
                &[&y],
                x_mat.as_ref(),
                &[&firms, &years],
                &fe_cfg,
                MissingPolicy::Raise,
            ),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            prepared.fit_outcome(&y, Some(&bad_hc)),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            prepared.fit_outcome_with_config(&y, &fe_cfg),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            prepared.fit_outcomes(&[&y], Some(&bad_hc)),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            fit_with_prep.recompute_vcov(&bad_hc),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            fit_with_prep.with_vcov(&bad_hc),
            Err(SoError::UnsupportedOperation(_))
        ));

        let iv_cfg = IvConfig {
            vcov: bad_hc.clone(),
            fe_groups: Some(vec![firms.clone(), years.clone()]),
            ..IvConfig::default()
        };
        assert!(matches!(
            IvModel::fit(
                &y,
                Some(x_exog.as_ref()),
                x_endog.as_ref(),
                z_excl.as_ref(),
                &iv_cfg,
            ),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            IvModel::fit_formula(
                "y ~ x1 | firm + year | (d ~ z1 + z2)",
                &tbl.as_view(),
                &IvConfig {
                    vcov: bad_hc.clone(),
                    ..IvConfig::default()
                },
            ),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            IvModel::c_statistic(
                &y,
                Some(x_exog.as_ref()),
                x_endog.as_ref(),
                z_excl.as_ref(),
                &[1],
                &iv_cfg,
            ),
            Err(SoError::UnsupportedOperation(_))
        ));
    }

    // 3. Allowed covariances on absorbed FEs: HC0, HC1, and Clustered succeed on with_vcov too.
    for ok_vcov in [
        PanelVcovSpec::HC0,
        PanelVcovSpec::HC1,
        PanelVcovSpec::OneWayCluster {
            clusters: firms.clone(),
            small_sample_correction: true,
        },
    ] {
        let updated = fit_with_prep
            .with_vcov(&ok_vcov)
            .expect("allowed absorbed-FE vcov via with_vcov");
        assert!(updated.std_errors.iter().all(|s| s.is_finite() && *s > 0.0));
    }

    // 4. Unabsorbed (absorbed_dof == 0, fe_groups = &[]) continues to allow HC2/HC3/HC4 across
    //    FeOlsModel, FeOlsFit::with_vcov/recompute_vcov, and IvModel!
    let x_unabs = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => x1[i],
        _ => endog[i],
    });
    let mut unabs_fit = FeOlsModel::fit(&y, x_unabs.as_ref(), &[], &FeOlsConfig::default())
        .expect("unabsorbed base fit");
    assert_eq!(unabs_fit.absorbed_dof, 0);
    let unabs_prep =
        FeOlsModel::prepare(x_unabs.as_ref(), &[], &FeOlsConfig::default()).expect("unabs prep");
    unabs_fit.attach_prepared(std::sync::Arc::new(unabs_prep));

    for hc in [PanelVcovSpec::HC2, PanelVcovSpec::HC3, PanelVcovSpec::HC4] {
        let direct = FeOlsModel::fit(
            &y,
            x_unabs.as_ref(),
            &[],
            &FeOlsConfig {
                vcov: hc.clone(),
                ..FeOlsConfig::default()
            },
        )
        .expect("unabsorbed FeOls HC2..HC4");
        let switched = unabs_fit
            .with_vcov(&hc)
            .expect("unabsorbed with_vcov HC2..HC4");
        assert_eq!(direct.absorbed_dof, 0);
        for j in 0..3 {
            assert!((direct.std_errors[j] - switched.std_errors[j]).abs() <= 1e-13);
        }

        let iv_unabs = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &IvConfig {
                vcov: hc,
                fe_groups: None,
                ..IvConfig::default()
            },
        )
        .expect("unabsorbed IV HC2..HC4");
        assert_eq!(iv_unabs.absorbed_dof, 0);
        assert!(
            iv_unabs
                .std_errors
                .iter()
                .all(|s| s.is_finite() && *s > 0.0)
        );
    }
}

// ============================================================================
// ADR-007 §1 & §5: HDFE GLM / PPML / Negative Binomial & CGZ Separation Suite
// ============================================================================

fn assert_close_rtol(actual: f64, expected: f64, rtol: f64, atol: f64, label: &str) {
    let tol = atol + rtol * expected.abs();
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:.15} expected={expected:.15} diff={:.3e} tol={tol:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn feglm_fixture_a_ppml_separation_and_eim_vcov() {
    // ADR-007 §5.1 Fixture A: 2-Way PPML + Separation (N = 14, firm 3 all-zero separated).
    let firm: Vec<usize> = vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 1, 2, 3, 3];
    let year: Vec<usize> = vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1];
    let x1 = vec![
        0.5, -0.2, 1.1, -0.7, 0.4, 0.9, 1.3, -0.5, 0.2, -0.1, 0.8, -0.4, 2.0, -1.5,
    ];
    let x2 = vec![
        1.0, 0.3, -0.5, 0.2, 1.4, -0.8, -0.3, 0.7, 1.2, 0.6, -0.9, 0.5, 0.5, 0.5,
    ];
    let y = vec![
        2.0, 1.0, 5.0, 0.0, 3.0, 4.0, 6.0, 1.0, 2.0, 1.0, 2.0, 3.0, 0.0, 0.0,
    ];
    let n = y.len();
    let x = Mat::from_fn(n, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });

    let rtol = 1e-10;
    let atol = 1e-11;

    let fit = FePoissonModel::fit(&y, x.as_ref(), &[&firm, &year], &FeGlmConfig::default())
        .expect("Fixture A PPML fit");

    assert!(fit.converged);
    assert_eq!(fit.n_obs_input, 14);
    assert_eq!(fit.n_obs, 12);
    assert_eq!(fit.absorbed_dof, 5);
    assert_eq!(fit.rank, 2);
    assert!((fit.df_resid - 5.0).abs() < 1e-12);
    assert_eq!(fit.n_separated_dropped, 2);
    assert_eq!(fit.separated_rows, vec![12, 13]);
    assert_eq!(fit.n_singletons_dropped, 0);
    assert_eq!(fit.aliased, vec![false, false]);

    let exp_beta = [1.099729028611996, 0.142066513255790];
    let exp_se_iid = [0.454007463739631, 0.324879659546578];
    let exp_se_hc0 = [0.279327255123001, 0.176908398240350];
    let exp_se_hc1 = [0.432731921524677, 0.274065311861720];
    let exp_se_crv1 = [0.495013068282381, 0.382514609565597];

    // Exact full-dummy machine-precision reference (max grad < 1e-15) matches to 14+ digits;
    // ADR-007 §5.1 R glm(..., epsilon=1e-8) fixture matches beta/dev/ll/HC0 to 1e-10 and
    // se_iid/HC1/CRV1 to ~2e-9.
    let exact_se_iid = [0.454007464666614, 0.324879659677194];
    let exact_se_hc1 = [0.432731922893286, 0.274065312075642];
    let exact_se_crv1 = [0.495013069744495, 0.382514609946109];

    for j in 0..2 {
        assert_close_rtol(fit.coefficients[j], exp_beta[j], rtol, atol, "PPML beta");
        assert_close_rtol(
            fit.std_errors[j],
            exp_se_iid[j],
            5e-9,
            1e-10,
            "PPML se_iid (R glm)",
        );
        assert_close_rtol(
            fit.std_errors[j],
            exact_se_iid[j],
            1e-12,
            1e-13,
            "PPML se_iid (exact)",
        );
    }
    assert_close_rtol(fit.deviance, 2.961170632661381, rtol, atol, "PPML deviance");
    assert_close_rtol(
        fit.log_likelihood,
        -16.594861944220007,
        rtol,
        atol,
        "PPML log_likelihood",
    );
    assert!(fit.mcfadden_r2 > 0.0 && fit.mcfadden_r2 < 1.0);
    assert!(fit.within_pseudo_r2 > 0.0 && fit.within_pseudo_r2 < 1.0);
    assert!(fit.squared_cor > 0.5 && fit.squared_cor <= 1.0);
    assert_eq!(fit.fe_fitted.len(), 12);
    // Verify eta = X*beta + fe_fitted on active rows.
    for i in 0..12 {
        let recon = x1[i] * fit.coefficients[0] + x2[i] * fit.coefficients[1] + fit.fe_fitted[i];
        assert!((recon - fit.eta[i]).abs() < 1e-13);
    }

    // Direct fit AND refit-free .with_vcov() / .recompute_vcov() for HC0, HC1, CRV1(firm).
    let fit_hc0 = fit.with_vcov(&PanelVcovSpec::HC0).expect("with_vcov HC0");
    let fit_hc1 = fit.with_vcov(&PanelVcovSpec::HC1).expect("with_vcov HC1");
    let crv1_spec = PanelVcovSpec::OneWayCluster {
        clusters: firm.clone(),
        small_sample_correction: true,
    };
    let fit_crv1 = fit.with_vcov(&crv1_spec).expect("with_vcov CRV1");
    let direct_crv1 = FePoissonModel::fit(
        &y,
        x.as_ref(),
        &[&firm, &year],
        &FeGlmConfig::default().with_vcov(crv1_spec),
    )
    .expect("direct CRV1 fit");
    // Also test active-length cluster vector on .recompute_vcov().
    let active_firm: Vec<usize> = firm[..12].to_vec();
    let (v_crv1_act, _) = fit
        .recompute_vcov(&PanelVcovSpec::OneWayCluster {
            clusters: active_firm,
            small_sample_correction: true,
        })
        .expect("recompute_vcov active clusters");

    for j in 0..2 {
        assert_close_rtol(fit_hc0.std_errors[j], exp_se_hc0[j], rtol, atol, "PPML HC0");
        assert_close_rtol(
            fit_hc1.std_errors[j],
            exp_se_hc1[j],
            5e-9,
            1e-10,
            "PPML HC1 (R glm)",
        );
        assert_close_rtol(
            fit_hc1.std_errors[j],
            exact_se_hc1[j],
            1e-12,
            1e-13,
            "PPML HC1 (exact)",
        );
        assert_close_rtol(
            fit_crv1.std_errors[j],
            exp_se_crv1[j],
            5e-9,
            1e-10,
            "PPML CRV1 (R glm)",
        );
        assert_close_rtol(
            fit_crv1.std_errors[j],
            exact_se_crv1[j],
            1e-12,
            1e-13,
            "PPML CRV1 (exact)",
        );
        assert_close_rtol(
            direct_crv1.std_errors[j],
            exact_se_crv1[j],
            1e-12,
            1e-13,
            "PPML direct CRV1",
        );
        assert!((v_crv1_act[(j, j)].sqrt() - fit_crv1.std_errors[j]).abs() < 1e-14);
    }

    // Formula entry point + TabularFit + SummaryTable + Wald test.
    let firm_i64: Vec<i64> = firm.iter().map(|&v| v as i64).collect();
    let year_i64: Vec<i64> = year.iter().map(|&v| v as i64).collect();
    let table = Table::from_columns([
        ("y", OwnedColumn::F64(y.clone())),
        ("x1", OwnedColumn::F64(x1.clone())),
        ("x2", OwnedColumn::F64(x2.clone())),
        ("firm", OwnedColumn::I64(firm_i64)),
        ("year", OwnedColumn::I64(year_i64)),
    ])
    .expect("build Fixture A table");
    let view = table.as_view();
    let formula_fit =
        FePoissonModel::fit_formula("y ~ x1 + x2 | firm + year", &view, &FeGlmConfig::default())
            .expect("PPML fit_formula");
    for j in 0..2 {
        assert!((formula_fit.coefficients[j] - fit.coefficients[j]).abs() < 1e-13);
        assert!((formula_fit.std_errors[j] - fit.std_errors[j]).abs() < 1e-13);
    }
    assert_eq!(formula_fit.model_label(), "FE-Poisson");
    assert_eq!(formula_fit.outcome_name().as_deref(), Some("y"));
    assert_eq!(formula_fit.absorbed_fixed_effects().len(), 2);
    assert_eq!(formula_fit.summary().rows.len(), 2);
    let r_mat = Mat::identity(2, 2);
    let wt = formula_fit
        .wald_test(r_mat.as_ref(), &[0.0, 0.0])
        .expect("wald test");
    assert!(wt.statistic.is_finite() && wt.statistic > 0.0);

    // PPML accepts non-negative real y >= 0 and rejects y < 0.
    let y_real: Vec<f64> = y.iter().map(|&v| v * 1.375).collect();
    let real_fit = FePoissonModel::fit(
        &y_real,
        x.as_ref(),
        &[&firm, &year],
        &FeGlmConfig::default(),
    )
    .expect("PPML non-negative real y");
    for j in 0..2 {
        // Scaling y -> 1.375 * y shifts FE intercepts by ln(1.375), leaving slopes invariant!
        assert_close_rtol(
            real_fit.coefficients[j],
            exp_beta[j],
            1e-10,
            1e-11,
            "PPML real y",
        );
    }
    let mut y_neg = y;
    y_neg[0] = -0.1;
    assert!(matches!(
        FePoissonModel::fit(&y_neg, x.as_ref(), &[&firm, &year], &FeGlmConfig::default()),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn feglm_fixture_b_logit_probit_and_negbin() {
    // ADR-007 §5.1 Fixture B: N = 24, firm = repeat(0..4, 6), year = tile(0..6, 4).
    let mut firm = Vec::with_capacity(24);
    let mut year = Vec::with_capacity(24);
    for f in 0..4usize {
        for t in 0..6usize {
            firm.push(f);
            year.push(t);
        }
    }
    let x1 = vec![
        0.8, -0.5, 1.2, -0.3, 0.4, -0.9, -1.1, 0.6, -0.2, 0.9, 0.3, -0.4, 0.5, 1.3, -0.8, 0.1,
        -0.6, 0.7, -0.4, 0.2, 0.7, -1.0, 1.1, -0.3,
    ];
    let x2 = vec![
        -0.3, 0.9, 0.2, -0.7, 1.0, -0.4, 0.6, -0.4, 1.1, -0.5, 0.1, 0.8, -0.9, 0.4, 0.8, -0.2, 0.5,
        -0.6, 1.2, -0.6, -0.1, 0.7, -0.8, 0.3,
    ];
    let y_bin = vec![
        1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 1.0, 1.0, 1.0, 0.0,
    ];
    let y_nb = vec![
        14.0, 0.0, 28.0, 9.0, 1.0, 0.0, 0.0, 19.0, 1.0, 2.0, 22.0, 0.0, 8.0, 35.0, 0.0, 0.0, 11.0,
        1.0, 1.0, 0.0, 25.0, 6.0, 17.0, 0.0,
    ];
    let x = Mat::from_fn(24, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });

    // 1. 2-Way Logit (year == 5 all-zero separated -> n_act = 20).
    let logit_cfg = FeGlmConfig::new(GlmFamily::Binomial).with_link(GlmLink::Logit);
    let logit_fit =
        FeGlmModel::fit(&y_bin, x.as_ref(), &[&firm, &year], &logit_cfg).expect("Fixture B Logit");
    assert_eq!(logit_fit.n_obs, 20);
    assert_eq!(logit_fit.n_separated_dropped, 4);
    assert_eq!(logit_fit.separated_rows, vec![5, 11, 17, 23]);
    let exp_logit_beta = [0.591559787515954, -1.203596266872954];
    let exp_logit_iid = [0.932526318662671, 1.065991650073793];
    let exp_logit_hc0 = [0.918774564250271, 1.096911472066094];
    let exp_logit_crv1 = [0.827325607009339, 1.626783327133961];
    let logit_hc0 = logit_fit.with_vcov(&PanelVcovSpec::HC0).expect("Logit HC0");
    let logit_crv1 = logit_fit
        .with_vcov(&PanelVcovSpec::OneWayCluster {
            clusters: firm.clone(),
            small_sample_correction: true,
        })
        .expect("Logit CRV1");
    for j in 0..2 {
        assert_close_rtol(
            logit_fit.coefficients[j],
            exp_logit_beta[j],
            1e-9,
            1e-10,
            "Logit beta",
        );
        assert_close_rtol(
            logit_fit.std_errors[j],
            exp_logit_iid[j],
            1e-9,
            1e-10,
            "Logit iid",
        );
        assert_close_rtol(
            logit_hc0.std_errors[j],
            exp_logit_hc0[j],
            1e-9,
            1e-10,
            "Logit HC0",
        );
        assert_close_rtol(
            logit_crv1.std_errors[j],
            exp_logit_crv1[j],
            1e-9,
            1e-10,
            "Logit CRV1",
        );
    }
    assert_close_rtol(
        logit_fit.deviance,
        21.764_374_818_806_68,
        1e-9,
        1e-10,
        "Logit dev",
    );
    assert_close_rtol(
        logit_fit.log_likelihood,
        -10.882_187_409_403_34,
        1e-9,
        1e-10,
        "Logit ll",
    );

    // 2. 2-Way Probit.
    let probit_cfg = FeGlmConfig::new(GlmFamily::Binomial).with_link(GlmLink::Probit);
    let probit_fit = FeGlmModel::fit(&y_bin, x.as_ref(), &[&firm, &year], &probit_cfg)
        .expect("Fixture B Probit");
    assert_eq!(probit_fit.n_obs, 20);
    let exp_probit_beta = [0.360418746305325, -0.738182686298960];
    let exp_probit_hc0 = [0.562618318272313, 0.646499984422225];
    let exp_probit_crv1 = [0.531822737031876, 0.938136963708398];
    let probit_hc0 = probit_fit
        .with_vcov(&PanelVcovSpec::HC0)
        .expect("Probit HC0");
    let probit_crv1 = probit_fit
        .with_vcov(&PanelVcovSpec::OneWayCluster {
            clusters: firm.clone(),
            small_sample_correction: true,
        })
        .expect("Probit CRV1");
    let exact_probit_beta = [0.360418746458855, -0.738182686887237];
    let exact_probit_hc0 = [0.562618310403560, 0.646499990679482];
    for j in 0..2 {
        assert_close_rtol(
            probit_fit.coefficients[j],
            exp_probit_beta[j],
            1e-8,
            1e-9,
            "Probit beta (R glm)",
        );
        assert_close_rtol(
            probit_fit.coefficients[j],
            exact_probit_beta[j],
            1e-10,
            1e-11,
            "Probit beta (exact)",
        );
        assert_close_rtol(
            probit_hc0.std_errors[j],
            exp_probit_hc0[j],
            2e-8,
            1e-9,
            "Probit HC0 (R glm)",
        );
        assert_close_rtol(
            probit_hc0.std_errors[j],
            exact_probit_hc0[j],
            1e-10,
            1e-11,
            "Probit HC0 (exact)",
        );
        assert_close_rtol(
            probit_crv1.std_errors[j],
            exp_probit_crv1[j],
            2e-8,
            1e-9,
            "Probit CRV1",
        );
    }
    assert_close_rtol(
        probit_fit.deviance,
        21.657_121_962_880_62,
        1e-9,
        1e-10,
        "Probit dev",
    );
    assert_close_rtol(
        probit_fit.log_likelihood,
        -10.828560981440312,
        1e-9,
        1e-10,
        "Probit ll",
    );

    // 3. 2-Way NB2 (FeNegBinModel vs R MASS::glm.nb, rtol = 1e-7).
    let nb_fit = FeNegBinModel::fit(&y_nb, x.as_ref(), &[&firm, &year], &FeGlmConfig::default())
        .expect("Fixture B NB2");
    assert!(!nb_fit.poisson_boundary);
    assert!(
        nb_fit
            .theta_std_error
            .is_some_and(|s| s.is_finite() && s > 0.0)
    );
    let exp_nb_beta = [1.285136474369478, -0.422790923182396];
    let exp_nb_iid = [0.487582863687971, 0.532925998636098];
    for j in 0..2 {
        assert_close_rtol(
            nb_fit.glm.coefficients[j],
            exp_nb_beta[j],
            1e-7,
            1e-8,
            "NB2 beta",
        );
        assert_close_rtol(
            nb_fit.glm.std_errors[j],
            exp_nb_iid[j],
            1e-7,
            1e-8,
            "NB2 se_iid",
        );
    }
    assert_close_rtol(nb_fit.theta, 0.878890913864794, 1e-7, 1e-8, "NB2 theta");
    assert_close_rtol(nb_fit.alpha, 1.137797631338168, 1e-7, 1e-8, "NB2 alpha");
    assert_close_rtol(
        nb_fit.glm.log_likelihood,
        -61.658485595860576,
        1e-7,
        1e-8,
        "NB2 ll",
    );

    // Formula entry point + TabularFit for FeNegBinModel.
    let firm_i64: Vec<i64> = firm.iter().map(|&v| v as i64).collect();
    let year_i64: Vec<i64> = year.iter().map(|&v| v as i64).collect();
    let table = Table::from_columns([
        ("y", OwnedColumn::F64(y_nb)),
        ("x1", OwnedColumn::F64(x1)),
        ("x2", OwnedColumn::F64(x2)),
        ("firm", OwnedColumn::I64(firm_i64)),
        ("year", OwnedColumn::I64(year_i64)),
    ])
    .expect("NB2 table");
    let nb_formula = FeNegBinModel::fit_formula(
        "y ~ x1 + x2 | firm + year",
        &table.as_view(),
        &FeGlmConfig::default(),
    )
    .expect("NB2 fit_formula");
    assert!((nb_formula.theta - nb_fit.theta).abs() < 1e-12);
    assert_eq!(nb_formula.model_label(), "FE-NegBin");
    assert!(
        nb_formula
            .extra_gof_metrics()
            .iter()
            .any(|(k, _)| k == "Theta")
    );
    let nb_hc0 = nb_formula
        .with_vcov(&PanelVcovSpec::HC0)
        .expect("NB2 with_vcov HC0");
    assert!(
        nb_hc0
            .glm
            .std_errors
            .iter()
            .all(|&s| s.is_finite() && s > 0.0)
    );
}

#[test]
fn feglm_invariance_i1_analytic_sampling_weight_scaling() {
    // ADR-007 §5.2 I1: 8.0x (0-ULP) and 7.5x (<= 1e-12) invariance across Analytic & Sampling.
    let mut firm = Vec::with_capacity(24);
    let mut year = Vec::with_capacity(24);
    for f in 0..4usize {
        for t in 0..6usize {
            firm.push(f);
            year.push(t);
        }
    }
    let x1 = vec![
        0.8, -0.5, 1.2, -0.3, 0.4, -0.9, -1.1, 0.6, -0.2, 0.9, 0.3, -0.4, 0.5, 1.3, -0.8, 0.1,
        -0.6, 0.7, -0.4, 0.2, 0.7, -1.0, 1.1, -0.3,
    ];
    let x2 = vec![
        -0.3, 0.9, 0.2, -0.7, 1.0, -0.4, 0.6, -0.4, 1.1, -0.5, 0.1, 0.8, -0.9, 0.4, 0.8, -0.2, 0.5,
        -0.6, 1.2, -0.6, -0.1, 0.7, -0.8, 0.3,
    ];
    let y_bin = vec![
        1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 1.0, 1.0, 1.0, 0.0,
    ];
    let y_nb = vec![
        14.0, 0.0, 28.0, 9.0, 1.0, 0.0, 0.0, 19.0, 1.0, 2.0, 22.0, 0.0, 8.0, 35.0, 0.0, 0.0, 11.0,
        1.0, 1.0, 0.0, 25.0, 6.0, 17.0, 0.0,
    ];
    let x = Mat::from_fn(24, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });
    let w_base: Vec<f64> = (0..24)
        .map(|i| 0.5 + 0.37 * ((i % 5) as f64) + 0.11 * ((i / 6) as f64))
        .collect();
    let w_8x: Vec<f64> = w_base.iter().map(|&v| 8.0 * v).collect();
    let w_75x: Vec<f64> = w_base.iter().map(|&v| 7.5 * v).collect();

    for is_sampling in [false, true] {
        let mk_w = |v: Vec<f64>| {
            if is_sampling {
                Weights::Sampling(v)
            } else {
                Weights::Analytic(v)
            }
        };

        // FePoissonModel (HC1)
        let cfg1 = FeGlmConfig::default()
            .with_vcov(PanelVcovSpec::HC1)
            .with_weights(mk_w(w_base.clone()));
        let cfg8 = FeGlmConfig::default()
            .with_vcov(PanelVcovSpec::HC1)
            .with_weights(mk_w(w_8x.clone()));
        let cfg75 = FeGlmConfig::default()
            .with_vcov(PanelVcovSpec::HC1)
            .with_weights(mk_w(w_75x.clone()));
        let f1 = FePoissonModel::fit(&y_nb, x.as_ref(), &[&firm, &year], &cfg1).expect("pois w1");
        let f8 = FePoissonModel::fit(&y_nb, x.as_ref(), &[&firm, &year], &cfg8).expect("pois w8");
        let f75 =
            FePoissonModel::fit(&y_nb, x.as_ref(), &[&firm, &year], &cfg75).expect("pois w75");

        for j in 0..2 {
            assert_eq!(f1.coefficients[j].to_bits(), f8.coefficients[j].to_bits());
            assert_eq!(f1.std_errors[j].to_bits(), f8.std_errors[j].to_bits());
            assert!((f1.coefficients[j] - f75.coefficients[j]).abs() <= 1e-12);
            assert!((f1.std_errors[j] - f75.std_errors[j]).abs() <= 1e-12);
        }
        for i in 0..f1.mu.len() {
            assert_eq!(f1.mu[i].to_bits(), f8.mu[i].to_bits());
            assert!((f1.mu[i] - f75.mu[i]).abs() <= 1e-11);
        }
        assert_eq!(f1.within_pseudo_r2.to_bits(), f8.within_pseudo_r2.to_bits());
        assert!((f1.within_pseudo_r2 - f75.within_pseudo_r2).abs() <= 1e-12);

        // FeGlmModel (Binomial + Logit, HC0)
        let l1 = FeGlmModel::fit(
            &y_bin,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::new(GlmFamily::Binomial)
                .with_vcov(PanelVcovSpec::HC0)
                .with_weights(mk_w(w_base.clone())),
        )
        .expect("logit w1");
        let l8 = FeGlmModel::fit(
            &y_bin,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::new(GlmFamily::Binomial)
                .with_vcov(PanelVcovSpec::HC0)
                .with_weights(mk_w(w_8x.clone())),
        )
        .expect("logit w8");
        let l75 = FeGlmModel::fit(
            &y_bin,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::new(GlmFamily::Binomial)
                .with_vcov(PanelVcovSpec::HC0)
                .with_weights(mk_w(w_75x.clone())),
        )
        .expect("logit w75");
        for j in 0..2 {
            assert_eq!(l1.coefficients[j].to_bits(), l8.coefficients[j].to_bits());
            assert_eq!(l1.std_errors[j].to_bits(), l8.std_errors[j].to_bits());
            assert!((l1.coefficients[j] - l75.coefficients[j]).abs() <= 1e-12);
            assert!((l1.std_errors[j] - l75.std_errors[j]).abs() <= 1e-12);
        }
        assert_eq!(l1.within_pseudo_r2.to_bits(), l8.within_pseudo_r2.to_bits());
        assert!((l1.within_pseudo_r2 - l75.within_pseudo_r2).abs() <= 1e-12);

        // FeNegBinModel (HC0, theta_std_error == None)
        let nb1 = FeNegBinModel::fit(
            &y_nb,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::default()
                .with_vcov(PanelVcovSpec::HC0)
                .with_weights(mk_w(w_base.clone())),
        )
        .expect("nb w1");
        let nb8 = FeNegBinModel::fit(
            &y_nb,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::default()
                .with_vcov(PanelVcovSpec::HC0)
                .with_weights(mk_w(w_8x.clone())),
        )
        .expect("nb w8");
        let nb75 = FeNegBinModel::fit(
            &y_nb,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::default()
                .with_vcov(PanelVcovSpec::HC0)
                .with_weights(mk_w(w_75x.clone())),
        )
        .expect("nb w75");
        assert!(nb1.theta_std_error.is_none());
        assert!(nb8.theta_std_error.is_none());
        assert!(nb75.theta_std_error.is_none());
        assert_eq!(nb1.alpha.to_bits(), nb8.alpha.to_bits());
        assert!((nb1.alpha - nb75.alpha).abs() <= 1e-10);
        for j in 0..2 {
            assert_eq!(
                nb1.glm.coefficients[j].to_bits(),
                nb8.glm.coefficients[j].to_bits()
            );
            assert_eq!(
                nb1.glm.std_errors[j].to_bits(),
                nb8.glm.std_errors[j].to_bits()
            );
            assert!((nb1.glm.coefficients[j] - nb75.glm.coefficients[j]).abs() <= 1e-10);
            assert!((nb1.glm.std_errors[j] - nb75.glm.std_errors[j]).abs() <= 1e-10);
        }
        assert_eq!(
            nb1.glm.within_pseudo_r2.to_bits(),
            nb8.glm.within_pseudo_r2.to_bits()
        );
        assert!((nb1.glm.within_pseudo_r2 - nb75.glm.within_pseudo_r2).abs() <= 1e-10);
    }

    // Analytic + QuasiPoisson (estimated dispersion) allows Homoskedastic and is scale-invariant.
    let q1 = FeGlmModel::fit(
        &y_nb,
        x.as_ref(),
        &[&firm, &year],
        &FeGlmConfig::new(GlmFamily::QuasiPoisson).with_weights(Weights::Analytic(w_base)),
    )
    .expect("QuasiPoisson analytic w1");
    let q8 = FeGlmModel::fit(
        &y_nb,
        x.as_ref(),
        &[&firm, &year],
        &FeGlmConfig::new(GlmFamily::QuasiPoisson).with_weights(Weights::Analytic(w_8x)),
    )
    .expect("QuasiPoisson analytic w8");
    let q75 = FeGlmModel::fit(
        &y_nb,
        x.as_ref(),
        &[&firm, &year],
        &FeGlmConfig::new(GlmFamily::QuasiPoisson).with_weights(Weights::Analytic(w_75x)),
    )
    .expect("QuasiPoisson analytic w75");
    assert!(!q1.is_fixed_dispersion && q1.df_t.is_some());
    for j in 0..2 {
        assert_eq!(q1.std_errors[j].to_bits(), q8.std_errors[j].to_bits());
        assert!((q1.std_errors[j] - q75.std_errors[j]).abs() <= 1e-12);
    }
}

#[test]
fn feglm_invariance_i2_frequency_weight_row_replication() {
    // ADR-007 §5.2 I2: integer Weights::Frequency (incl. w_i = 0 dead rows & singleton semantics)
    // matches physically expanded unit-row dataset across Homoskedastic, HC0, HC1, Clustered.
    let mut firm = Vec::new();
    let mut year = Vec::new();
    for f in 0..4usize {
        for t in 0..5usize {
            firm.push(f);
            year.push(t);
        }
    }
    // Add one singleton row (firm 9, w = 1), one dead row (firm 8, w = 0), and one compressed
    // non-singleton row (firm 7, year 0, w = 2).
    firm.extend_from_slice(&[9, 8, 7]);
    year.extend_from_slice(&[0, 1, 0]);
    let n = firm.len();

    let mut rng = SoRng::seed(777);
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut y_cnt = Vec::with_capacity(n);
    let mut y_bin = Vec::with_capacity(n);
    let mut fw = Vec::with_capacity(n);

    for i in 0..n {
        let a = rng.standard_normal();
        let b = rng.standard_normal();
        x1.push(a);
        x2.push(b);
        let cnt = ((1.2 + 0.5 * a - 0.3 * b + 0.4 * (firm[i] % 4) as f64)
            .exp()
            .round())
        .clamp(0.0, 40.0);
        y_cnt.push(if i == 22 { 3.0 } else { cnt });
        y_bin.push(if (firm[i] + year[i]).is_multiple_of(2) {
            1.0
        } else {
            0.0
        });
        let wi = if i == 20 {
            1.0 // singleton firm 9
        } else if i == 21 {
            0.0 // dead row
        } else if i == 22 {
            2.0 // compressed non-singleton firm 7
        } else if i == 3 {
            0.0 // interior dead row
        } else {
            ((i % 3) + 1) as f64
        };
        fw.push(wi);
    }
    // Ensure firm 7 has both 0 and 1 for binary check by keeping firm 7 only in count/NB,
    // or use a second row for firm 7 in binary so firm 7 isn't separated. Let's keep fw[22]=2
    // and y_bin[22]=0.0 -> firm 7 is all-0 separated in BOTH compressed and expanded!

    let x_comp = Mat::from_fn(n, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });

    // Physically expand unit rows.
    let mut exp_firm = Vec::new();
    let mut exp_year = Vec::new();
    let mut exp_x1 = Vec::new();
    let mut exp_x2 = Vec::new();
    let mut exp_ycnt = Vec::new();
    let mut exp_ybin = Vec::new();
    for i in 0..n {
        let rep = fw[i] as usize;
        for _ in 0..rep {
            exp_firm.push(firm[i]);
            exp_year.push(year[i]);
            exp_x1.push(x1[i]);
            exp_x2.push(x2[i]);
            exp_ycnt.push(y_cnt[i]);
            exp_ybin.push(y_bin[i]);
        }
    }
    let m = exp_firm.len();
    let x_exp = Mat::from_fn(m, 2, |i, j| if j == 0 { exp_x1[i] } else { exp_x2[i] });

    // 1. FePoissonModel
    let p_comp = FePoissonModel::fit(
        &y_cnt,
        x_comp.as_ref(),
        &[&firm, &year],
        &FeGlmConfig::default().with_weights(Weights::Frequency(fw.clone())),
    )
    .expect("compressed PPML");
    let p_exp = FePoissonModel::fit(
        &exp_ycnt,
        x_exp.as_ref(),
        &[&exp_firm, &exp_year],
        &FeGlmConfig::default(),
    )
    .expect("expanded PPML");

    assert_eq!(p_comp.n_singletons_dropped, p_exp.n_singletons_dropped);
    assert_eq!(p_comp.absorbed_dof, p_exp.absorbed_dof);
    assert!((p_comp.n_eff - p_exp.n_eff).abs() < 1e-12);
    assert!((p_comp.df_resid - p_exp.df_resid).abs() < 1e-12);
    assert!((p_comp.deviance - p_exp.deviance).abs() <= 1e-11);
    assert!((p_comp.log_likelihood - p_exp.log_likelihood).abs() <= 1e-11);

    let vcovs_comp = [
        PanelVcovSpec::Homoskedastic,
        PanelVcovSpec::HC0,
        PanelVcovSpec::HC1,
        PanelVcovSpec::OneWayCluster {
            clusters: firm.clone(),
            small_sample_correction: true,
        },
    ];
    let vcovs_exp = [
        PanelVcovSpec::Homoskedastic,
        PanelVcovSpec::HC0,
        PanelVcovSpec::HC1,
        PanelVcovSpec::OneWayCluster {
            clusters: exp_firm.clone(),
            small_sample_correction: true,
        },
    ];
    for (vc_c, vc_e) in vcovs_comp.iter().zip(vcovs_exp.iter()) {
        let fc = p_comp.with_vcov(vc_c).expect("comp vcov");
        let fe = p_exp.with_vcov(vc_e).expect("exp vcov");
        for j in 0..2 {
            assert!((fc.coefficients[j] - fe.coefficients[j]).abs() <= 1e-12);
            assert!((fc.std_errors[j] - fe.std_errors[j]).abs() <= 1e-12);
        }
    }

    // 2. FeGlmModel (Binomial + Logit)
    let b_comp = FeGlmModel::fit(
        &y_bin,
        x_comp.as_ref(),
        &[&firm, &year],
        &FeGlmConfig::new(GlmFamily::Binomial).with_weights(Weights::Frequency(fw.clone())),
    )
    .expect("compressed Logit");
    let b_exp = FeGlmModel::fit(
        &exp_ybin,
        x_exp.as_ref(),
        &[&exp_firm, &exp_year],
        &FeGlmConfig::new(GlmFamily::Binomial),
    )
    .expect("expanded Logit");
    assert_eq!(b_comp.absorbed_dof, b_exp.absorbed_dof);
    assert!((b_comp.deviance - b_exp.deviance).abs() <= 1e-11);
    assert!((b_comp.log_likelihood - b_exp.log_likelihood).abs() <= 1e-11);
    for (vc_c, vc_e) in vcovs_comp.iter().zip(vcovs_exp.iter()) {
        let fc = b_comp.with_vcov(vc_c).expect("comp logit vcov");
        let fe = b_exp.with_vcov(vc_e).expect("exp logit vcov");
        for j in 0..2 {
            assert!((fc.coefficients[j] - fe.coefficients[j]).abs() <= 1e-11);
            assert!((fc.std_errors[j] - fe.std_errors[j]).abs() <= 1e-11);
        }
    }

    // 3. FeNegBinModel (inject overdispersion so interior NB2 MLE is active)
    let mut y_nb_c = y_cnt.clone();
    y_nb_c[0] = 0.0;
    y_nb_c[1] = 32.0;
    y_nb_c[5] = 0.0;
    y_nb_c[6] = 28.0;
    let mut y_nb_e = Vec::new();
    for i in 0..n {
        for _ in 0..(fw[i] as usize) {
            y_nb_e.push(y_nb_c[i]);
        }
    }
    let nb_comp = FeNegBinModel::fit(
        &y_nb_c,
        x_comp.as_ref(),
        &[&firm, &year],
        &FeGlmConfig::default().with_weights(Weights::Frequency(fw)),
    )
    .expect("compressed NB2");
    let nb_exp = FeNegBinModel::fit(
        &y_nb_e,
        x_exp.as_ref(),
        &[&exp_firm, &exp_year],
        &FeGlmConfig::default(),
    )
    .expect("expanded NB2");
    assert!(!nb_comp.poisson_boundary && !nb_exp.poisson_boundary);
    assert!((nb_comp.theta - nb_exp.theta).abs() <= 1e-10);
    assert!(
        (nb_comp.theta_std_error.expect("comp theta_se")
            - nb_exp.theta_std_error.expect("exp theta_se"))
        .abs()
            <= 1e-10
    );
    for (vc_c, vc_e) in vcovs_comp.iter().zip(vcovs_exp.iter()) {
        let fc = nb_comp.with_vcov(vc_c).expect("comp nb vcov");
        let fe = nb_exp.with_vcov(vc_e).expect("exp nb vcov");
        for j in 0..2 {
            assert!((fc.glm.coefficients[j] - fe.glm.coefficients[j]).abs() <= 1e-10);
            assert!((fc.glm.std_errors[j] - fe.glm.std_errors[j]).abs() <= 1e-10);
        }
    }
}

#[test]
fn feglm_row_major_col_major_and_1t_4t_determinism() {
    let mut firm = Vec::with_capacity(24);
    let mut year = Vec::with_capacity(24);
    for f in 0..4usize {
        for t in 0..6usize {
            firm.push(f);
            year.push(t);
        }
    }
    let x1 = vec![
        0.8, -0.5, 1.2, -0.3, 0.4, -0.9, -1.1, 0.6, -0.2, 0.9, 0.3, -0.4, 0.5, 1.3, -0.8, 0.1,
        -0.6, 0.7, -0.4, 0.2, 0.7, -1.0, 1.1, -0.3,
    ];
    let x2 = vec![
        -0.3, 0.9, 0.2, -0.7, 1.0, -0.4, 0.6, -0.4, 1.1, -0.5, 0.1, 0.8, -0.9, 0.4, 0.8, -0.2, 0.5,
        -0.6, 1.2, -0.6, -0.1, 0.7, -0.8, 0.3,
    ];
    let y_nb = vec![
        14.0, 0.0, 28.0, 9.0, 1.0, 0.0, 0.0, 19.0, 1.0, 2.0, 22.0, 0.0, 8.0, 35.0, 0.0, 0.0, 11.0,
        1.0, 1.0, 0.0, 25.0, 6.0, 17.0, 0.0,
    ];
    let x_mat = Mat::from_fn(24, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });
    let x_row_buf = mat_to_row_major(x_mat.as_ref());
    let mut x_col_buf = Vec::with_capacity(48);
    for j in 0..2 {
        for i in 0..24 {
            x_col_buf.push(x_mat[(i, j)]);
        }
    }
    let x_row = mat_ref_row_major(&x_row_buf, 24, 2).expect("row major");
    let x_col = mat_ref_col_major(&x_col_buf, 24, 2).expect("col major");

    let p_row = FePoissonModel::fit(&y_nb, x_row, &[&firm, &year], &FeGlmConfig::default())
        .expect("pois row");
    let p_col = FePoissonModel::fit(&y_nb, x_col, &[&firm, &year], &FeGlmConfig::default())
        .expect("pois col");
    for j in 0..2 {
        assert_eq!(
            p_row.coefficients[j].to_bits(),
            p_col.coefficients[j].to_bits()
        );
        assert_eq!(p_row.std_errors[j].to_bits(), p_col.std_errors[j].to_bits());
    }

    let nb_row =
        FeNegBinModel::fit(&y_nb, x_row, &[&firm, &year], &FeGlmConfig::default()).expect("nb row");
    let nb_col =
        FeNegBinModel::fit(&y_nb, x_col, &[&firm, &year], &FeGlmConfig::default()).expect("nb col");
    assert_eq!(nb_row.theta.to_bits(), nb_col.theta.to_bits());
    for j in 0..2 {
        assert_eq!(
            nb_row.glm.coefficients[j].to_bits(),
            nb_col.glm.coefficients[j].to_bits()
        );
    }

    // 1T == 4T determinism on a larger multi-column panel.
    let (nf, nt, p) = (80usize, 15usize, 6usize);
    let n = nf * nt;
    let mut rng = SoRng::seed(909);
    let mut f_big = Vec::with_capacity(n);
    let mut t_big = Vec::with_capacity(n);
    let mut x_big = Mat::<f64>::zeros(n, p);
    let mut y_big = Vec::with_capacity(n);
    for f in 0..nf {
        for t in 0..nt {
            let row = f * nt + t;
            f_big.push(f);
            t_big.push(t);
            let mut eta = 0.2 * ((f % 5) as f64) - 0.1 * ((t % 4) as f64);
            for j in 0..p {
                let v = rng.standard_normal();
                x_big[(row, j)] = v;
                eta += if j.is_multiple_of(2) { 0.2 } else { -0.15 } * v;
            }
            y_big.push((eta.clamp(-2.0, 2.0).exp() * (0.5 + rng.next_f64())).round());
        }
    }
    let prev_par = get_global_parallelism();
    set_global_parallelism(Par::Seq);
    let fit_1t = FePoissonModel::fit(
        &y_big,
        x_big.as_ref(),
        &[&f_big, &t_big],
        &FeGlmConfig::default(),
    )
    .expect("1T PPML");
    set_global_parallelism(Par::Threads(4));
    let fit_4t = FePoissonModel::fit(
        &y_big,
        x_big.as_ref(),
        &[&f_big, &t_big],
        &FeGlmConfig::default(),
    )
    .expect("4T PPML");
    set_global_parallelism(prev_par);
    for j in 0..p {
        assert!((fit_1t.coefficients[j] - fit_4t.coefficients[j]).abs() <= 1e-13);
        assert!((fit_1t.std_errors[j] - fit_4t.std_errors[j]).abs() <= 1e-13);
    }
}

#[test]
fn feglm_negative_refusals_n1_n2_n3_n4_n5_n8_and_hac() {
    // Shared base 2-way panel (4 firms x 6 years = 24 rows).
    let mut firm = Vec::with_capacity(24);
    let mut year = Vec::with_capacity(24);
    for f in 0..4usize {
        for t in 0..6usize {
            firm.push(f);
            year.push(t);
        }
    }
    let x1 = vec![
        0.8, -0.5, 1.2, -0.3, 0.4, -0.9, -1.1, 0.6, -0.2, 0.9, 0.3, -0.4, 0.5, 1.3, -0.8, 0.1,
        -0.6, 0.7, -0.4, 0.2, 0.7, -1.0, 1.1, -0.3,
    ];
    let x2 = vec![
        -0.3, 0.9, 0.2, -0.7, 1.0, -0.4, 0.6, -0.4, 1.1, -0.5, 0.1, 0.8, -0.9, 0.4, 0.8, -0.2, 0.5,
        -0.6, 1.2, -0.6, -0.1, 0.7, -0.8, 0.3,
    ];
    let y_cnt = vec![
        14.0, 0.0, 28.0, 9.0, 1.0, 0.0, 0.0, 19.0, 1.0, 2.0, 22.0, 0.0, 8.0, 35.0, 0.0, 0.0, 11.0,
        1.0, 1.0, 0.0, 25.0, 6.0, 17.0, 0.0,
    ];
    let x = Mat::from_fn(24, 2, |i, j| if j == 0 { x1[i] } else { x2[i] });

    // N1: absorbed_dof > 0 + HC2/HC3/HC4 -> UnsupportedOperation across FeGlm, FePoisson, FeNegBin
    // and .with_vcov() / .recompute_vcov(), while absorbed_dof == 0 succeeds!
    let base_pois =
        FePoissonModel::fit(&y_cnt, x.as_ref(), &[&firm, &year], &FeGlmConfig::default())
            .expect("base pois");
    let base_nb = FeNegBinModel::fit(&y_cnt, x.as_ref(), &[&firm, &year], &FeGlmConfig::default())
        .expect("base nb");
    for hc in [PanelVcovSpec::HC2, PanelVcovSpec::HC3, PanelVcovSpec::HC4] {
        assert!(matches!(
            FePoissonModel::fit(
                &y_cnt,
                x.as_ref(),
                &[&firm, &year],
                &FeGlmConfig::default().with_vcov(hc.clone())
            ),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            FeNegBinModel::fit(
                &y_cnt,
                x.as_ref(),
                &[&firm, &year],
                &FeGlmConfig::default().with_vcov(hc.clone())
            ),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            base_pois.with_vcov(&hc),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            base_nb.with_vcov(&hc),
            Err(SoError::UnsupportedOperation(_))
        ));
    }
    // Unabsorbed (absorbed_dof == 0) allows HC2/HC3/HC4!
    let x_unabs = Mat::from_fn(24, 2, |i, j| if j == 0 { 1.0 } else { x1[i] });
    for hc in [PanelVcovSpec::HC2, PanelVcovSpec::HC3, PanelVcovSpec::HC4] {
        let ufit = FePoissonModel::fit(
            &y_cnt,
            x_unabs.as_ref(),
            &[],
            &FeGlmConfig::default().with_vcov(hc),
        )
        .expect("unabsorbed HC2..HC4");
        assert_eq!(ufit.absorbed_dof, 0);
        assert!(ufit.std_errors.iter().all(|&s| s.is_finite() && s > 0.0));
    }

    // N2: CGZ continuous separator df_cgz (z = [0..0, 1, 1], y = [>0, ..., >0, 0, 0] — no FE is all-zero).
    let firm_cgz = vec![0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2];
    let year_cgz = vec![0, 1, 0, 1, 0, 1, 2, 2, 2, 0, 1, 2];
    let x_cgz_col = vec![
        0.4, -0.3, 0.9, -0.5, 0.2, 0.7, -0.8, 0.6, -0.1, 0.3, -0.4, 0.8,
    ];
    let z_ind = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    let z_cont = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 2.7];
    let y_cgz = vec![3.0, 2.0, 5.0, 1.0, 4.0, 2.0, 6.0, 3.0, 1.0, 2.0, 0.0, 0.0];
    for z_sep in [&z_ind, &z_cont] {
        let x_cgz = Mat::from_fn(12, 2, |i, j| if j == 0 { x_cgz_col[i] } else { z_sep[i] });
        let cgz_fit = FePoissonModel::fit(
            &y_cgz,
            x_cgz.as_ref(),
            &[&firm_cgz, &year_cgz],
            &FeGlmConfig::default().with_separation_check(SeparationCheck::FeAndReLu),
        )
        .expect("CGZ ReLU fit");
        assert_eq!(cgz_fit.n_separated_dropped, 2);
        assert_eq!(cgz_fit.separated_rows, vec![10, 11]);
        assert_eq!(cgz_fit.n_obs, 10);
        assert_eq!(cgz_fit.aliased, vec![false, true]);
        assert_eq!(cgz_fit.coefficients[1], 0.0);
        assert_eq!(cgz_fit.std_errors[1], 0.0);
        assert!(cgz_fit.coefficients[0].is_finite() && cgz_fit.std_errors[0] > 0.0);
    }

    // N3: Slope-separated binary FeGlmModel(Binomial, Logit) with no FE separation -> NumericalInstability.
    let f_sep = vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
    let x_sep = Mat::from_fn(12, 1, |i, _| match i % 4 {
        0 => -2.0,
        1 => -1.0,
        2 => 1.0,
        _ => 2.0,
    });
    let y_sep = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0];
    let sep_res = FeGlmModel::fit(
        &y_sep,
        x_sep.as_ref(),
        &[&f_sep],
        &FeGlmConfig::new(GlmFamily::Binomial).with_link(GlmLink::Logit),
    );
    assert!(
        matches!(sep_res, Err(SoError::NumericalInstability(_))),
        "expected NumericalInstability on slope-separated Logit, got {sep_res:?}"
    );

    // N4: Underdispersed / equidispersed count data (S_0 <= 0) -> poisson_boundary = true, zero NaNs.
    let y_under: Vec<f64> = (0..24)
        .map(|i| if (i % 3) == 0 { 4.0 } else { 5.0 })
        .collect();
    let nb_under = FeNegBinModel::fit(
        &y_under,
        x.as_ref(),
        &[&firm, &year],
        &FeGlmConfig::default(),
    )
    .expect("underdispersed NB2 boundary");
    let pois_under = FePoissonModel::fit(
        &y_under,
        x.as_ref(),
        &[&firm, &year],
        &FeGlmConfig::default(),
    )
    .expect("underdispersed PPML");
    assert!(nb_under.poisson_boundary);
    assert_eq!(nb_under.alpha, 0.0);
    assert!(nb_under.theta.is_infinite() && nb_under.theta.is_sign_positive());
    assert!(nb_under.theta_std_error.is_none());
    assert!(nb_under.glm.log_likelihood.is_finite());
    for j in 0..2 {
        assert!((nb_under.glm.coefficients[j] - pois_under.coefficients[j]).abs() < 1e-13);
        assert!((nb_under.glm.std_errors[j] - pois_under.std_errors[j]).abs() < 1e-13);
    }

    // N5: Sampling + Homoskedastic and Analytic + fixed-dispersion + Homoskedastic -> InvalidInput.
    let w_pos: Vec<f64> = (0..24).map(|i| 1.0 + 0.1 * (i as f64)).collect();
    assert!(matches!(
        FePoissonModel::fit(
            &y_cnt,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::default().with_weights(Weights::Sampling(w_pos.clone()))
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        FePoissonModel::fit(
            &y_cnt,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::default().with_weights(Weights::Analytic(w_pos.clone()))
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        FeNegBinModel::fit(
            &y_cnt,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::default().with_weights(Weights::Analytic(w_pos.clone()))
        ),
        Err(SoError::InvalidInput(_))
    ));
    // Also refused via .with_vcov(Homoskedastic) after fitting with HC0!
    let an_hc0 = FePoissonModel::fit(
        &y_cnt,
        x.as_ref(),
        &[&firm, &year],
        &FeGlmConfig::default()
            .with_vcov(PanelVcovSpec::HC0)
            .with_weights(Weights::Analytic(w_pos.clone())),
    )
    .expect("Analytic HC0");
    assert!(matches!(
        an_hc0.with_vcov(&PanelVcovSpec::Homoskedastic),
        Err(SoError::InvalidInput(_))
    ));

    // N8: ±Inf under Omit -> NonFiniteInput; Propagate -> InvalidInput; NaN under Omit succeeds.
    assert!(matches!(
        FePoissonModel::fit(
            &y_cnt,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::default().with_missing(MissingPolicy::Propagate)
        ),
        Err(SoError::InvalidInput(_))
    ));
    let mut y_inf = y_cnt.clone();
    y_inf[3] = f64::INFINITY;
    assert!(matches!(
        FePoissonModel::fit(
            &y_inf,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::default().with_missing(MissingPolicy::Omit)
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
    let mut off_inf = vec![0.0; 24];
    off_inf[4] = f64::NEG_INFINITY;
    assert!(matches!(
        FePoissonModel::fit(
            &y_cnt,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::default()
                .with_offset(off_inf)
                .with_missing(MissingPolicy::Omit)
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
    let mut w_inf = w_pos.clone();
    w_inf[2] = f64::INFINITY;
    assert!(matches!(
        FePoissonModel::fit(
            &y_cnt,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::default()
                .with_vcov(PanelVcovSpec::HC0)
                .with_weights(Weights::Analytic(w_inf))
                .with_missing(MissingPolicy::Omit)
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
    // NaN under Omit drops row cleanly and remaps n_obs_input / n_obs_retained / active_mask.
    let mut y_nan = y_cnt.clone();
    y_nan[5] = f64::NAN;
    let omit_fit = FePoissonModel::fit(
        &y_nan,
        x.as_ref(),
        &[&firm, &year],
        &FeGlmConfig::default().with_missing(MissingPolicy::Omit),
    )
    .expect("Omit NaN");
    assert_eq!(omit_fit.n_obs_input, 24);
    assert_eq!(omit_fit.n_obs_retained, 23);
    assert!(!omit_fit.active_mask[5]);
    assert!(omit_fit.has_interior_omission);

    // HAC mandatory refusals: Frequency, Sampling, zero-weight, interior NaN omission, interior separation drop.
    let hac_spec = PanelVcovSpec::Hac {
        kernel: HacKernel::Bartlett,
        lags: Some(2),
    };
    assert!(matches!(
        omit_fit.with_vcov(&hac_spec),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        FePoissonModel::fit(
            &y_cnt,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::default()
                .with_vcov(hac_spec.clone())
                .with_weights(Weights::Frequency(vec![2.0; 24]))
        ),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        FePoissonModel::fit(
            &y_cnt,
            x.as_ref(),
            &[&firm, &year],
            &FeGlmConfig::default()
                .with_vcov(hac_spec.clone())
                .with_weights(Weights::Sampling(w_pos))
        ),
        Err(SoError::UnsupportedOperation(_))
    ));
    // Interior separation drop (year == 5 on rows [5, 11, 17, 23] in Fixture B Logit) refuses HAC!
    let y_bin = vec![
        1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 1.0, 1.0, 1.0, 0.0,
    ];
    let b_fit = FeGlmModel::fit(
        &y_bin,
        x.as_ref(),
        &[&firm, &year],
        &FeGlmConfig::new(GlmFamily::Binomial),
    )
    .expect("logit for HAC check");
    assert!(matches!(
        b_fit.with_vcov(&hac_spec),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn nb2_shared_helper_matches_finite_differences_across_regimes() {
    let y = [0.0, 1.0, 3.0, 12.0, 0.0, 25.0];
    let mu = [0.4, 1.2, 2.8, 9.5, 0.7, 18.0];
    let w = [1.0, 2.0, 1.5, 0.5, 3.0, 1.0];

    for phi in [-18.0, -5.0, 0.25, 2.5] {
        let ev = nb2_loglik_and_derivs(&y, &mu, Some(&w), phi, true).expect("nb2 eval");
        let h = 1e-5;
        let ev_p = nb2_loglik_and_derivs(&y, &mu, Some(&w), phi + h, true).expect("nb2 +h");
        let ev_m = nb2_loglik_and_derivs(&y, &mu, Some(&w), phi - h, true).expect("nb2 -h");
        let fd1 = (ev_p.delta_ll - ev_m.delta_ll) / (2.0 * h);
        let fd2 = (ev_p.d_ll_dphi - ev_m.d_ll_dphi) / (2.0 * h);
        let scale1 = ev.d_ll_dphi.abs().max(1.0);
        let scale2 = ev.d2_ll_dphi2.abs().max(1.0);
        assert!(
            (ev.d_ll_dphi - fd1).abs() <= 1e-6 * scale1,
            "phi={phi}: grad={} fd={fd1}",
            ev.d_ll_dphi
        );
        assert!(
            (ev.d2_ll_dphi2 - fd2).abs() <= 1e-6 * scale2,
            "phi={phi}: hess={} fd={fd2}",
            ev.d2_ll_dphi2
        );
    }
}

#[test]
fn feglm_phase_c_round1_regressions_s1_to_s4() {
    // S1: All-FE-absorbed slope design (r = 0) on an unbalanced 2-way panel must return
    // Err(SoError::SingularMatrix) rather than inverting ~1e-12 CG residual noise.
    let mut firm_s1 = Vec::new();
    let mut year_s1 = Vec::new();
    let mut x_s1 = Vec::new();
    let mut y_s1 = Vec::new();
    let firm_vals = [1.5_f64, -0.7, 2.3];
    let year_vals = [-0.4_f64, 0.8, 1.2, -1.1];
    for f in 0..3usize {
        for t in 0..4usize {
            if f == 2 && t == 3 {
                continue; // unbalanced 2-way panel (N = 11)
            }
            firm_s1.push(f);
            year_s1.push(t);
            x_s1.push(firm_vals[f] + 2.0 * year_vals[t]);
            y_s1.push(((f + 1) * (t + 2)) as f64);
        }
    }
    let x_s1_mat = Mat::from_fn(x_s1.len(), 1, |i, _| x_s1[i]);
    assert!(
        matches!(
            FePoissonModel::fit(
                &y_s1,
                x_s1_mat.as_ref(),
                &[&firm_s1, &year_s1],
                &FeGlmConfig::default()
            ),
            Err(SoError::SingularMatrix(_))
        ),
        "S1: all-FE-absorbed slope design on unbalanced 2-way panel must return SingularMatrix"
    );

    // S2a: Interior-support Gaussian GLM with large |eta| ~ 100 and duplicate collinear column
    // X = [x1, x1] must succeed with aliased = [false, true] (no false separation trigger).
    let firm_s2: Vec<usize> = (0..12).map(|i| i % 3).collect();
    let x1_s2: Vec<f64> = (0..12)
        .map(|i| ((i as f64) * 0.63).sin() + 0.1 * (i as f64))
        .collect();
    let y_gauss: Vec<f64> = (0..12)
        .map(|i| 100.0 + 2.0 * x1_s2[i] + 3.0 * (firm_s2[i] as f64))
        .collect();
    let x_dup = Mat::from_fn(12, 2, |i, _| x1_s2[i]);
    let gauss_fit = FeGlmModel::fit(
        &y_gauss,
        x_dup.as_ref(),
        &[&firm_s2],
        &FeGlmConfig::new(GlmFamily::Gaussian).with_link(GlmLink::Identity),
    )
    .expect("S2a: Gaussian GLM with |eta| > 30 and duplicate column must succeed");
    assert_eq!(gauss_fit.rank, 1);
    assert_eq!(gauss_fit.aliased, vec![false, true]);
    assert!((gauss_fit.coefficients[0] - 2.0).abs() < 1e-10);
    assert_eq!(gauss_fit.coefficients[1], 0.0);
    assert_eq!(gauss_fit.std_errors[1], 0.0);

    // S2b: Gamma GLM with canonical Inverse link on small positive y ~ 1e-5 (eta ~ 1e5 > 30)
    // must converge cleanly without false separation rejection or 1e-2 initial_mu distortion.
    let y_gamma: Vec<f64> = (0..12)
        .map(|i| 1.0 / (8.0e4 + 1.5e4 * (firm_s2[i] as f64) + 1.2e4 * x1_s2[i]))
        .collect();
    let x_g1 = Mat::from_fn(12, 1, |i, _| x1_s2[i]);
    let gamma_fit = FeGlmModel::fit(
        &y_gamma,
        x_g1.as_ref(),
        &[&firm_s2],
        &FeGlmConfig::new(GlmFamily::Gamma).with_link(GlmLink::Inverse),
    )
    .expect("S2b: Gamma Inverse-link GLM on small y ~ 1e-5 must converge cleanly");
    assert!(gamma_fit.converged);
    assert!((gamma_fit.coefficients[0] - 1.2e4).abs() / 1.2e4 < 1e-6);

    // S3: Stage 2 CGZ ReLU separation must remain invariant under extreme heterogeneous positive
    // weights (w = 1e-12 on y > 0 vs w = 1.0 on y = 0) with a non-separated interior zero.
    let firm_cgz = vec![0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2];
    let year_cgz = vec![0, 1, 0, 1, 0, 1, 2, 2, 2, 0, 1, 2];
    let x_cgz_col = vec![
        0.4, -0.3, 0.9, -0.5, 0.2, 0.7, -0.8, 0.6, -0.1, 0.3, -0.4, 0.8,
    ];
    let z_ind = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    let y_cgz = vec![3.0, 2.0, 5.0, 0.0, 4.0, 2.0, 6.0, 3.0, 1.0, 2.0, 0.0, 0.0];
    let w_het: Vec<f64> = y_cgz
        .iter()
        .map(|&yi| if yi > 0.0 { 1e-12 } else { 1.0 })
        .collect();
    let x_cgz = Mat::from_fn(12, 2, |i, j| if j == 0 { x_cgz_col[i] } else { z_ind[i] });
    let het_fit = FePoissonModel::fit(
        &y_cgz,
        x_cgz.as_ref(),
        &[&firm_cgz, &year_cgz],
        &FeGlmConfig::default()
            .with_vcov(PanelVcovSpec::HC0)
            .with_weights(Weights::Analytic(w_het)),
    )
    .expect("S3: CGZ ReLU under 1e-12 vs 1.0 positive weights");
    assert_eq!(het_fit.n_separated_dropped, 2);
    assert_eq!(het_fit.separated_rows, vec![10, 11]);
    assert_eq!(het_fit.aliased, vec![false, true]);

    // S4: Small-rate 1-way FePoissonModel (y ~ 2e-5 < 1e-4) must match redundant 2-way FE-null
    // deviance and log-likelihood without 1e-4 clamping distortion.
    let firm_s4: Vec<usize> = (0..12).map(|i| i % 3).collect();
    let const_fe: Vec<usize> = vec![0; 12];
    let y_small = vec![
        1.0e-5, 2.0e-5, 3.0e-5, 1.5e-5, 2.5e-5, 2.0e-5, 1.2e-5, 2.8e-5, 2.2e-5, 1.8e-5, 2.4e-5,
        2.6e-5,
    ];
    let x_s4 = Mat::from_fn(12, 1, |i, _| ((i as f64) * 1.13).cos());
    let fit_1way = FePoissonModel::fit(
        &y_small,
        x_s4.as_ref(),
        &[&firm_s4],
        &FeGlmConfig::default(),
    )
    .expect("S4 1-way small-rate PPML");
    let fit_2way_red = FePoissonModel::fit(
        &y_small,
        x_s4.as_ref(),
        &[&firm_s4, &const_fe],
        &FeGlmConfig::default(),
    )
    .expect("S4 redundant 2-way small-rate PPML");
    assert!(
        (fit_1way.fe_null_deviance - fit_2way_red.fe_null_deviance).abs() <= 1e-12,
        "S4: 1-way vs redundant 2-way fe_null_deviance mismatch: {} vs {}",
        fit_1way.fe_null_deviance,
        fit_2way_red.fe_null_deviance
    );
    assert!(
        (fit_1way.ll_fe_null - fit_2way_red.ll_fe_null).abs() <= 1e-12,
        "S4: 1-way vs redundant 2-way ll_fe_null mismatch: {} vs {}",
        fit_1way.ll_fe_null,
        fit_2way_red.ll_fe_null
    );
    assert!(
        (fit_1way.within_pseudo_r2 - fit_2way_red.within_pseudo_r2).abs() <= 1e-10,
        "S4: 1-way vs redundant 2-way within_pseudo_r2 mismatch: {} vs {}",
        fit_1way.within_pseudo_r2,
        fit_2way_red.within_pseudo_r2
    );
    assert!(fit_1way.fe_null_deviance >= fit_1way.deviance - 1e-14);
}

#[test]
fn adr007_fixture_b_varying_slopes_and_feglm_slopes() {
    let mut firm = Vec::with_capacity(24);
    let mut year = Vec::with_capacity(24);
    let mut year_num = Vec::with_capacity(24);
    for f in 0..4i64 {
        for t in 0..6i64 {
            firm.push(f);
            year.push(t);
            year_num.push(t as f64);
        }
    }
    let x1 = vec![
        0.8, -0.5, 1.2, -0.3, 0.4, -0.9, -1.1, 0.6, -0.2, 0.9, 0.3, -0.4, 0.5, 1.3, -0.8, 0.1,
        -0.6, 0.7, -0.4, 0.2, 0.7, -1.0, 1.1, -0.3,
    ];
    let x2 = vec![
        -0.3, 0.9, 0.2, -0.7, 1.0, -0.4, 0.6, -0.4, 1.1, -0.5, 0.1, 0.8, -0.9, 0.4, 0.8, -0.2, 0.5,
        -0.6, 1.2, -0.6, -0.1, 0.7, -0.8, 0.3,
    ];
    let y_nb = vec![
        14.0, 0.0, 28.0, 9.0, 1.0, 0.0, 0.0, 19.0, 1.0, 2.0, 22.0, 0.0, 8.0, 35.0, 0.0, 0.0, 11.0,
        1.0, 1.0, 0.0, 25.0, 6.0, 17.0, 0.0,
    ];
    let z = vec![
        1.0, -0.5, 0.8, -1.2, 0.4, -0.3, -0.7, 1.3, 0.2, -0.9, 0.6, 0.5, 0.5, -1.1, 1.4, -0.3, 0.2,
        -0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let tbl = Table::from_columns([
        ("y_nb", OwnedColumn::F64(y_nb)),
        ("x1", OwnedColumn::F64(x1)),
        ("x2", OwnedColumn::F64(x2)),
        ("z", OwnedColumn::F64(z)),
        ("firm", OwnedColumn::I64(firm)),
        ("year", OwnedColumn::I64(year)),
        ("year_num", OwnedColumn::F64(year_num)),
    ])
    .expect("fixture B table");

    // Fixture B1: y_nb ~ x1 + x2 | firm[z] (firm 3 all-zero z -> 0 slope DoF for firm 3).
    let fit1 = FeOlsModel::fit_formula(
        "y_nb ~ x1 + x2 | firm[z]",
        &tbl.as_view(),
        &FeOlsConfig::default(),
    )
    .expect("Fixture B firm[z]");
    assert_eq!(fit1.absorbed_dof, 7);
    assert!((fit1.df_resid - 15.0).abs() < 1e-12);
    assert!((fit1.coefficients[0] - 10.316_630_276_002_010).abs() < 1e-10);
    assert!((fit1.coefficients[1] - 2.342_393_930_585_009).abs() < 1e-10);
    assert!((fit1.std_errors[0] - 4.172_108_252_349_777).abs() < 1e-10);
    assert!((fit1.std_errors[1] - 3.759_027_335_446_767).abs() < 1e-10);

    // Fixture B2: y_nb ~ x1 | firm[year_num] + year (cross-FE collinearity -> absorbed_dof = 12).
    let fit2 = FeOlsModel::fit_formula(
        "y_nb ~ x1 | firm[year_num] + year",
        &tbl.as_view(),
        &FeOlsConfig::default(),
    )
    .expect("Fixture B firm[year_num] + year");
    assert_eq!(fit2.absorbed_dof, 12);
    assert!((fit2.df_resid - 11.0).abs() < 1e-12);
    assert!((fit2.std_errors[0] - 3.296_673_374_770_370).abs() < 1e-10);

    // Varying slopes wired into FePoissonModel, FeGlmModel, FeNegBinModel!
    let pois_s = FePoissonModel::fit_formula(
        "y_nb ~ x1 + x2 | firm[z]",
        &tbl.as_view(),
        &FeGlmConfig::default(),
    )
    .expect("FePoissonModel firm[z]");
    assert!(pois_s.converged);
    assert_eq!(pois_s.absorbed_dof, 7);
    assert!(pois_s.coefficients.iter().all(|c| c.is_finite()));

    let nb_s = FeNegBinModel::fit_formula(
        "y_nb ~ x1 + x2 | firm[z]",
        &tbl.as_view(),
        &FeGlmConfig::default(),
    )
    .expect("FeNegBinModel firm[z]");
    assert!(nb_s.glm.converged);
    assert_eq!(nb_s.glm.absorbed_dof, 7);
}

#[test]
fn adr007_fixture_c_sunab_15_digit_and_refit_free_vcov() {
    let cohorts = [0i64, 0, 2, 2, 3, 3];
    let mut unit = Vec::with_capacity(30);
    let mut period = Vec::with_capacity(30);
    let mut cohort = Vec::with_capacity(30);
    let mut unit_us = Vec::with_capacity(30);
    for (u, &g) in cohorts.iter().enumerate() {
        for t in 0..5i64 {
            unit.push(u as i64);
            unit_us.push(u);
            period.push(t);
            cohort.push(g);
        }
    }
    let y_sa = vec![
        1.0, 1.5, 2.1, 2.4, 3.0, 0.8, 1.2, 1.9, 2.5, 2.8, 1.2, 1.6, 4.2, 5.1, 5.9, 0.9, 1.4, 3.8,
        4.7, 5.4, 1.1, 1.7, 2.2, 5.3, 6.2, 1.3, 1.5, 2.4, 5.0, 6.0,
    ];
    let tbl = Table::from_columns([
        ("y_sa", OwnedColumn::F64(y_sa)),
        ("unit", OwnedColumn::I64(unit)),
        ("period", OwnedColumn::I64(period)),
        ("cohort", OwnedColumn::I64(cohort)),
    ])
    .expect("fixture C table");

    let crv1 = PanelVcovSpec::OneWayCluster {
        clusters: unit_us,
        small_sample_correction: true,
    };
    let fit_crv = FeOlsModel::fit_formula(
        "y_sa ~ sunab(cohort, period, ref_p = -1, ref_c = 0) | unit + period",
        &tbl.as_view(),
        &FeOlsConfig {
            vcov: crv1.clone(),
            ..FeOlsConfig::default()
        },
    )
    .expect("Fixture C sunab CRV1");

    let expected_est = [0.0, -0.025, 2.125, 2.6, 2.6];
    let expected_se = [
        0.0,
        0.104_283_268_073_071,
        0.169_666_628_144_377,
        0.151_754_445_617_602,
        0.159_963_231_069_260,
    ];
    assert_eq!(fit_crv.coefficients.len(), 5);
    assert_eq!(
        fit_crv.col_names,
        vec![
            "period::-3",
            "period::-2",
            "period::0",
            "period::1",
            "period::2"
        ]
    );
    for (j, (&e, &s)) in expected_est.iter().zip(expected_se.iter()).enumerate() {
        assert!(
            (fit_crv.coefficients[j] - e).abs() < 1e-11,
            "sunab est[{j}]: got {}, expected {e}",
            fit_crv.coefficients[j]
        );
        if s == 0.0 {
            assert!(
                fit_crv.vcov[(j, j)].abs() < 1e-15 && fit_crv.std_errors[j] < 1e-8,
                "sunab zero-var[{j}]: var={}, se={}",
                fit_crv.vcov[(j, j)],
                fit_crv.std_errors[j]
            );
        } else {
            assert!(
                (fit_crv.std_errors[j] - s).abs() < 1e-11,
                "sunab se[{j}]: got {}, expected {s}",
                fit_crv.std_errors[j]
            );
        }
    }

    // Refit-free `.with_vcov()` reproduces exact 15-digit Fixture C CRV1 SEs!
    let fit_iid = FeOlsModel::fit_formula(
        "y_sa ~ sunab(cohort, period, ref_p = -1, ref_c = 0) | unit + period",
        &tbl.as_view(),
        &FeOlsConfig::default(),
    )
    .expect("Fixture C sunab IID");
    let fit_re = fit_iid
        .with_vcov(&crv1)
        .expect("refit-free sunab with_vcov");
    for j in 0..5 {
        assert!((fit_re.coefficients[j] - fit_crv.coefficients[j]).abs() < 1e-14);
        assert!((fit_re.std_errors[j] - fit_crv.std_errors[j]).abs() < 1e-14);
    }
}

#[test]
fn adr007_fixest_multi_i4_bit_identity_and_etable() {
    use crate::{MultiSplitMode, feols_multi};
    use so_core::TableFormat;

    let mut rng = SoRng::seed(2026);
    let n = 120usize;
    let mut f1 = Vec::with_capacity(n);
    let mut f2 = Vec::with_capacity(n);
    let mut grp = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut x3 = Vec::with_capacity(n);
    let mut y1 = Vec::with_capacity(n);
    let mut y2 = Vec::with_capacity(n);
    for i in 0..n {
        let a = (i % 10) as i64;
        let b = (i / 10 % 6) as i64;
        let g = (i % 2) as i64;
        f1.push(a);
        f2.push(b);
        grp.push(g);
        let v1 = rng.standard_normal();
        let v2 = rng.standard_normal();
        let v3 = rng.standard_normal();
        x1.push(v1);
        x2.push(v2);
        x3.push(v3);
        y1.push(
            0.4 * (a as f64) - 0.3 * (b as f64) + 1.5 * v1 - 0.7 * v2
                + 0.5 * v3
                + 0.3 * rng.standard_normal(),
        );
        y2.push(
            -0.2 * (a as f64) + 0.6 * (b as f64) - 0.9 * v1 + 1.1 * v2 - 0.4 * v3
                + 0.3 * rng.standard_normal(),
        );
    }
    // Inject ragged per-column NaNs for MissingPolicy::Omit bucket-identity test!
    y2[3] = f64::NAN;
    x2[7] = f64::NAN;
    x3[11] = f64::NAN;
    x3[65] = f64::NAN;

    let tbl = Table::from_columns([
        ("y1", OwnedColumn::F64(y1)),
        ("y2", OwnedColumn::F64(y2)),
        ("x1", OwnedColumn::F64(x1)),
        ("x2", OwnedColumn::F64(x2)),
        ("x3", OwnedColumn::F64(x3)),
        ("f1", OwnedColumn::I64(f1)),
        ("f2", OwnedColumn::I64(f2)),
        ("grp", OwnedColumn::I64(grp)),
    ])
    .expect("multi table");

    let cfg = FeOlsConfig {
        missing: MissingPolicy::Omit,
        vcov: PanelVcovSpec::HC1,
        ..FeOlsConfig::default()
    };
    let multi = feols_multi(
        "y1 + y2 ~ x1 + sw0(x2, x3) | csw0(f1, f2)",
        &tbl.as_view(),
        &cfg,
        &MultiSplitMode::FSplit("grp".to_owned()),
    )
    .expect("feols_multi");

    // 3 splits (Full sample, grp==0, grp==1) * 3 FE branches * 2 LHS * 3 RHS = 54 models.
    assert_eq!(multi.len(), 54);
    let md = multi
        .etable(TableFormat::Markdown)
        .expect("etable markdown");
    assert!(md.contains("Full sample"));

    // Verify exact < 1e-14 parity with standalone FeOlsModel::fit_formula on full-sample slice (first 18 models).
    for idx in 0..18 {
        let standalone = FeOlsModel::fit_formula(&multi.formulas[idx], &tbl.as_view(), &cfg)
            .expect("standalone fit");
        let mf = &multi.fits[idx];
        assert_eq!(mf.n_obs, standalone.n_obs);
        assert_eq!(mf.absorbed_dof, standalone.absorbed_dof);
        for (&a, &b) in mf.coefficients.iter().zip(standalone.coefficients.iter()) {
            assert!(
                (a - b).abs() < 1e-14,
                "model {idx} coef mismatch: {a} vs {b}"
            );
        }
        for (&a, &b) in mf.std_errors.iter().zip(standalone.std_errors.iter()) {
            assert!((a - b).abs() < 1e-14, "model {idx} se mismatch: {a} vs {b}");
        }
    }
}

#[test]
fn adr007_feglm_fenegbin_single_index_predictor_and_hypothesis_target() {
    use so_infer::{
        HypothesisOptions, PostOptions, PredictScale, SlopeKind, avg_slopes, hypotheses,
    };

    let mut firm = Vec::with_capacity(24);
    let mut year = Vec::with_capacity(24);
    for f in 0..4i64 {
        for t in 0..6i64 {
            firm.push(f);
            year.push(t);
        }
    }
    let x1 = vec![
        0.8, -0.5, 1.2, -0.3, 0.4, -0.9, -1.1, 0.6, -0.2, 0.9, 0.3, -0.4, 0.5, 1.3, -0.8, 0.1,
        -0.6, 0.7, -0.4, 0.2, 0.7, -1.0, 1.1, -0.3,
    ];
    let x2 = vec![
        -0.3, 0.9, 0.2, -0.7, 1.0, -0.4, 0.6, -0.4, 1.1, -0.5, 0.1, 0.8, -0.9, 0.4, 0.8, -0.2, 0.5,
        -0.6, 1.2, -0.6, -0.1, 0.7, -0.8, 0.3,
    ];
    let y_nb = vec![
        14.0, 0.0, 28.0, 9.0, 1.0, 0.0, 0.0, 19.0, 1.0, 2.0, 22.0, 0.0, 8.0, 35.0, 0.0, 0.0, 11.0,
        1.0, 1.0, 0.0, 25.0, 6.0, 17.0, 0.0,
    ];
    let tbl = Table::from_columns([
        ("y_nb", OwnedColumn::F64(y_nb)),
        ("x1", OwnedColumn::F64(x1)),
        ("x2", OwnedColumn::F64(x2)),
        ("firm", OwnedColumn::I64(firm)),
        ("year", OwnedColumn::I64(year)),
    ])
    .expect("post table");

    let pois = FePoissonModel::fit_formula(
        "y_nb ~ x1 + x2 | firm + year",
        &tbl.as_view(),
        &FeGlmConfig::default(),
    )
    .expect("pois formula");
    let nb = FeNegBinModel::fit_formula(
        "y_nb ~ x1 + x2 | firm + year",
        &tbl.as_view(),
        &FeGlmConfig::default(),
    )
    .expect("nb formula");

    // ADR-006 §3: absorbed_dof > 0 MUST refuse PredictScale::Response!
    let resp_opts = PostOptions {
        scale: PredictScale::Response,
        ..PostOptions::default()
    };
    assert!(matches!(
        avg_slopes(&pois, &tbl.as_view(), "x1", SlopeKind::DyDx, &resp_opts),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        avg_slopes(&nb, &tbl.as_view(), "x1", SlopeKind::DyDx, &resp_opts),
        Err(SoError::UnsupportedOperation(_))
    ));

    // PredictScale::Link succeeds and exact slope equals beta_x1!
    let link_opts = PostOptions {
        scale: PredictScale::Link,
        ..PostOptions::default()
    };
    let s_pois = avg_slopes(&pois, &tbl.as_view(), "x1", SlopeKind::DyDx, &link_opts)
        .expect("pois link slope");
    assert!((s_pois.rows[0].estimate - pois.coefficients[0]).abs() < 1e-12);
    let s_nb =
        avg_slopes(&nb, &tbl.as_view(), "x1", SlopeKind::DyDx, &link_opts).expect("nb link slope");
    assert!((s_nb.rows[0].estimate - nb.glm.coefficients[0]).abs() < 1e-12);

    // HypothesisTarget works on both FeGlmFit and FeNegBinFit!
    let h_pois =
        hypotheses(&pois, &["x1 - x2 = 0"], &HypothesisOptions::default()).expect("hyp pois");
    assert!(
        (h_pois.rows[0].estimate - (pois.coefficients[0] - pois.coefficients[1])).abs() < 1e-12
    );
    let h_nb = hypotheses(&nb, &["x1 = 0"], &HypothesisOptions::default()).expect("hyp nb");
    assert!((h_nb.rows[0].estimate - nb.glm.coefficients[0]).abs() < 1e-12);

    // Unabsorbed (absorbed_dof == 0) permits PredictScale::Response!
    let pois_no_fe =
        FePoissonModel::fit_formula("y_nb ~ x1 + x2", &tbl.as_view(), &FeGlmConfig::default())
            .expect("pois no fe");
    let s_resp = avg_slopes(
        &pois_no_fe,
        &tbl.as_view(),
        "x1",
        SlopeKind::DyDx,
        &resp_opts,
    )
    .expect("pois resp slope");
    assert!(s_resp.rows[0].estimate.is_finite() && s_resp.rows[0].std_error > 0.0);
}

#[test]
fn adr007_phase_c_r1_s1_varying_slope_null_deviance_cluster_ssc_and_loco_cr0() {
    use so_infer::{InferenceRequest, InferenceVcov, Sample};

    // S1a: 1-way fe_null_deviance & within_pseudo_r2 honor fe[z] and fe[[z]].
    let mut rng = SoRng::seed(12345);
    let n_f = 4usize;
    let n_t = 6usize;
    let n = n_f * n_t;
    let mut firm = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    let mut x_tiny = Vec::with_capacity(n);
    let mut y_vz = Vec::with_capacity(n);
    let mut y_so = Vec::with_capacity(n);
    for f in 0..n_f {
        for t in 0..n_t {
            let zv = -1.0 + 2.0 * (t as f64) / ((n_t - 1) as f64);
            firm.push(f as i64);
            z.push(zv);
            x_tiny.push(1e-8 * rng.standard_normal());
            let eta = 0.5 + 0.4 * (f as f64) + 0.6 * ((f as f64) - 1.5) * zv;
            y_vz.push(eta.exp().round());
            y_so.push((1.5 * (f as f64)).exp().round());
        }
    }
    let tbl_vz = Table::from_columns([
        ("y", OwnedColumn::F64(y_vz)),
        ("x_tiny", OwnedColumn::F64(x_tiny.clone())),
        ("firm", OwnedColumn::I64(firm.clone())),
        ("z", OwnedColumn::F64(z.clone())),
    ])
    .expect("tbl_vz");
    let fit_vz = FePoissonModel::fit_formula(
        "y ~ x_tiny | firm[z]",
        &tbl_vz.as_view(),
        &FeGlmConfig::default(),
    )
    .expect("fit_vz");
    // Independent full-dummy FE-only GLM (`y ~ 0 + C(firm) + C(firm):z`) oracle:
    let fit_vz_null_ref = FePoissonModel::fit_formula(
        "y ~ 0 + C(firm) + C(firm):z",
        &tbl_vz.as_view(),
        &FeGlmConfig::default(),
    )
    .expect("fit_vz_null_ref");
    assert!(
        (fit_vz.fe_null_deviance - fit_vz_null_ref.deviance).abs() < 1e-8,
        "1-way firm[z] fe_null_deviance ({}) must match exact FE-only MLE deviance ({})",
        fit_vz.fe_null_deviance,
        fit_vz_null_ref.deviance
    );
    let expected_r2_vz = 1.0 - fit_vz.log_likelihood / fit_vz_null_ref.log_likelihood;
    assert!(
        (fit_vz.within_pseudo_r2 - expected_r2_vz).abs() < 1e-8,
        "1-way firm[z] within_pseudo_r2 ({}) must match exact FE-only oracle ({expected_r2_vz})",
        fit_vz.within_pseudo_r2
    );

    let tbl_so = Table::from_columns([
        ("y", OwnedColumn::F64(y_so)),
        ("x_tiny", OwnedColumn::F64(x_tiny)),
        ("firm", OwnedColumn::I64(firm.clone())),
        ("z", OwnedColumn::F64(z.clone())),
    ])
    .expect("tbl_so");
    let fit_so = FePoissonModel::fit_formula(
        "y ~ 0 + x_tiny | firm[[z]]",
        &tbl_so.as_view(),
        &FeGlmConfig::default(),
    )
    .expect("fit_so");
    let fit_so_null_ref = FePoissonModel::fit_formula(
        "y ~ 0 + C(firm):z",
        &tbl_so.as_view(),
        &FeGlmConfig::default(),
    )
    .expect("fit_so_null_ref");
    assert!(
        (fit_so.fe_null_deviance - fit_so_null_ref.deviance).abs() < 1e-6,
        "1-way slope-only firm[[z]] fe_null_deviance ({}) must match exact slope-only MLE deviance ({})",
        fit_so.fe_null_deviance,
        fit_so_null_ref.deviance
    );
    assert!(
        fit_so.within_pseudo_r2 >= -1e-6,
        "1-way slope-only within_pseudo_r2 must not be negative, got {}",
        fit_so.within_pseudo_r2
    );

    // S1b: Cluster SSC retains within-cluster varying-slope DoF in FeOls and FeGlm.
    let firm_u: Vec<usize> = firm.iter().map(|&v| v as usize).collect();
    let x1: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7).sin()).collect();
    let y_lin: Vec<f64> = (0..n)
        .map(|i| {
            0.5 * (firm[i] as f64)
                + (0.3 * (firm[i] as f64) - 0.2) * z[i]
                + 1.4 * x1[i]
                + 0.2 * rng.standard_normal()
        })
        .collect();
    let tbl_ssc = Table::from_columns([
        ("y", OwnedColumn::F64(y_lin)),
        ("x1", OwnedColumn::F64(x1.clone())),
        ("firm", OwnedColumn::I64(firm.clone())),
        ("z", OwnedColumn::F64(z.clone())),
    ])
    .expect("tbl_ssc");
    let cl_vcov = PanelVcovSpec::OneWayCluster {
        clusters: firm_u.clone(),
        small_sample_correction: true,
    };
    let ols_adj = FeOlsModel::fit_formula(
        "y ~ x1 | firm[z]",
        &tbl_ssc.as_view(),
        &FeOlsConfig {
            vcov: cl_vcov.clone(),
            nested_fe_dof_adjust: true,
            ..FeOlsConfig::default()
        },
    )
    .expect("ols_adj");
    let ols_noadj = FeOlsModel::fit_formula(
        "y ~ x1 | firm[z]",
        &tbl_ssc.as_view(),
        &FeOlsConfig {
            vcov: cl_vcov.clone(),
            nested_fe_dof_adjust: false,
            ..FeOlsConfig::default()
        },
    )
    .expect("ols_noadj");
    // N=24, rank=1, K_int=4, K_slope=4 -> df_adj=19, df_noadj=15 -> var_ratio = 15/19.
    let var_ratio = (ols_adj.std_errors[0] / ols_noadj.std_errors[0]).powi(2);
    assert!(
        (var_ratio - 15.0 / 19.0).abs() < 1e-12,
        "expected CRV1 variance ratio 15/19, got {var_ratio}"
    );
    // Slope-only firm[[z]]: zero intercepts nested in clusters -> adj == noadj identically.
    let ols_so_adj = FeOlsModel::fit_formula(
        "y ~ 0 + x1 | firm[[z]]",
        &tbl_ssc.as_view(),
        &FeOlsConfig {
            vcov: cl_vcov.clone(),
            nested_fe_dof_adjust: true,
            ..FeOlsConfig::default()
        },
    )
    .expect("ols_so_adj");
    let ols_so_noadj = FeOlsModel::fit_formula(
        "y ~ 0 + x1 | firm[[z]]",
        &tbl_ssc.as_view(),
        &FeOlsConfig {
            vcov: cl_vcov.clone(),
            nested_fe_dof_adjust: false,
            ..FeOlsConfig::default()
        },
    )
    .expect("ols_so_noadj");
    assert!((ols_so_adj.std_errors[0] - ols_so_noadj.std_errors[0]).abs() < 1e-13);

    // FePoisson cluster SSC with firm[z] clustered by firm:
    let y_cnt: Vec<f64> = (0..n)
        .map(|i| {
            (0.8 + 0.3 * (firm[i] as f64) + 0.4 * z[i] + 0.5 * x1[i])
                .exp()
                .round()
        })
        .collect();
    let tbl_pois = Table::from_columns([
        ("y", OwnedColumn::F64(y_cnt)),
        ("x1", OwnedColumn::F64(x1)),
        ("firm", OwnedColumn::I64(firm)),
        ("z", OwnedColumn::F64(z)),
    ])
    .expect("tbl_pois");
    let pois_adj = FePoissonModel::fit_formula(
        "y ~ x1 | firm[z]",
        &tbl_pois.as_view(),
        &FeGlmConfig {
            vcov: cl_vcov.clone(),
            nested_fe_dof_adjust: true,
            ..FeGlmConfig::default()
        },
    )
    .expect("pois_adj");
    let pois_noadj = FePoissonModel::fit_formula(
        "y ~ x1 | firm[z]",
        &tbl_pois.as_view(),
        &FeGlmConfig {
            vcov: cl_vcov,
            nested_fe_dof_adjust: false,
            ..FeGlmConfig::default()
        },
    )
    .expect("pois_noadj");
    let p_ratio = (pois_adj.std_errors[0] / pois_noadj.std_errors[0]).powi(2);
    assert!(
        (p_ratio - 15.0 / 19.0).abs() < 1e-12,
        "expected FePoisson CRV1 variance ratio 15/19, got {p_ratio}"
    );

    // S1c: LOCO CR0 detects single-cluster regressor under crossed varying slope `year[z]`.
    let n_cl = 6usize;
    let n_yr = 4usize;
    let n_loco = n_cl * n_yr;
    let mut unit_id = Vec::with_capacity(n_loco);
    let mut cl_id = Vec::with_capacity(n_loco);
    let mut yr_id = Vec::with_capacity(n_loco);
    let mut z_loco = Vec::with_capacity(n_loco);
    let mut x_loco = Vec::with_capacity(n_loco);
    let mut y_loco = Vec::with_capacity(n_loco);
    for c in 0..n_cl {
        for t in 0..n_yr {
            let idx = (c * n_yr + t) as i64;
            unit_id.push(idx);
            cl_id.push(c as i64);
            yr_id.push(t as i64);
            let zv = 0.3 * (c as f64) - 0.5 * (t as f64) + ((idx as f64) * 1.1).cos();
            // On all clusters c > 0, x == z (lies inside col(year[z])); only cluster c == 0 identifies x!
            let xv = if c == 0 {
                zv + 2.0 * ((t as f64) - 1.5)
            } else {
                zv
            };
            z_loco.push(zv);
            x_loco.push(xv);
            y_loco.push(0.5 * (t as f64) + 0.7 * zv + 1.5 * xv + 0.1 * rng.standard_normal());
        }
    }
    let tbl_loco = Table::from_columns([
        ("unit", OwnedColumn::I64(unit_id.clone())),
        ("year", OwnedColumn::I64(yr_id)),
        ("z", OwnedColumn::F64(z_loco)),
        ("x", OwnedColumn::F64(x_loco)),
        ("y", OwnedColumn::F64(y_loco)),
    ])
    .expect("tbl_loco");
    let sample = Sample::new(&unit_id, Some(&cl_id)).expect("sample");
    let rows = sample.rows();
    let est = FeOlsModel::estimate_formula(
        &rows,
        "y ~ x | year[z]",
        &tbl_loco.as_view(),
        "unit",
        "x",
        &FeOlsConfig::default(),
    )
    .expect("estimate_formula with crossed year[z]");
    assert!(
        matches!(
            est.infer(&InferenceRequest::new(InferenceVcov::Cr0)),
            Err(SoError::InsufficientObservations { .. })
        ),
        "LOCO CR0 must reject single-cluster identification under crossed year[z]"
    );
}

#[test]
fn adr007_phase_c_r1_s2_sunab_identifiability_and_post_guards() {
    use so_infer::{
        HypothesisOptions, HypothesisTarget, PostOptions, PredictScale, Sample, SlopeKind,
        hypotheses, predictions, slopes,
    };

    // Fixture C staggered panel
    let units = [0i64, 1, 2, 3, 4, 5];
    let cohorts = [0i64, 0, 2, 2, 3, 3];
    let periods = [0i64, 1, 2, 3, 4];
    let n = units.len() * periods.len();
    let mut unit_col = Vec::with_capacity(n);
    let mut cohort_col = Vec::with_capacity(n);
    let mut period_col = Vec::with_capacity(n);
    let mut period_f = Vec::with_capacity(n);
    let mut x1 = Vec::with_capacity(n);
    let mut y_sa = Vec::with_capacity(n);
    for (u_idx, (&u, &g)) in units.iter().zip(cohorts.iter()).enumerate() {
        for &t in &periods {
            unit_col.push(u);
            cohort_col.push(g);
            period_col.push(t);
            period_f.push(t as f64);
            let idx = (u_idx * periods.len() + (t as usize)) as f64;
            x1.push(idx.sin());
            let treat = if g > 0 && t >= g {
                2.0 + 0.5 * ((t - g) as f64)
            } else {
                0.0
            };
            y_sa.push(0.5 * (u as f64) + 0.3 * (t as f64) + treat + 0.05 * idx.cos());
        }
    }
    let tbl_sa = Table::from_columns([
        ("y_sa", OwnedColumn::F64(y_sa)),
        ("unit", OwnedColumn::I64(unit_col.clone())),
        ("cohort", OwnedColumn::I64(cohort_col)),
        ("period", OwnedColumn::I64(period_col)),
        ("period_f", OwnedColumn::F64(period_f)),
        ("x1", OwnedColumn::F64(x1.clone())),
        ("x_dup", OwnedColumn::F64(x1)),
    ])
    .expect("tbl_sa");

    // S2a: Collinear stage-1 sunab cells under unit[period_f] + period -> SingularMatrix.
    assert!(matches!(
        FeOlsModel::fit_formula(
            "y_sa ~ sunab(cohort, period, ref_p = -1, ref_c = 0) | unit[period_f] + period",
            &tbl_sa.as_view(),
            &FeOlsConfig::default(),
        ),
        Err(SoError::SingularMatrix(_))
    ));

    // S2b: Aliased control alongside full-rank sunab -> is_full_rank() == false & hypotheses refused.
    let fit_sa_dup = FeOlsModel::fit_formula(
        "y_sa ~ sunab(cohort, period, ref_p = -1, ref_c = 0) + x1 + x_dup | unit + period",
        &tbl_sa.as_view(),
        &FeOlsConfig::default(),
    )
    .expect("fit_sa_dup");
    assert!(!fit_sa_dup.is_full_rank());
    assert!(
        hypotheses(
            &fit_sa_dup,
            &["x1 - x_dup = 0"],
            &HypothesisOptions::default()
        )
        .is_err()
    );

    // S2c: SingleIndexPredictor and estimate_formula refuse sunab with UnsupportedOperation.
    let fit_sa = FeOlsModel::fit_formula(
        "y_sa ~ sunab(cohort, period, ref_p = -1, ref_c = 0) | unit + period",
        &tbl_sa.as_view(),
        &FeOlsConfig::default(),
    )
    .expect("fit_sa");
    assert!(fit_sa.is_full_rank());
    let link_opts = PostOptions {
        scale: PredictScale::Link,
        ..PostOptions::default()
    };
    assert!(matches!(
        predictions(&fit_sa, &tbl_sa.as_view(), &link_opts),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        slopes(
            &fit_sa,
            &tbl_sa.as_view(),
            "period",
            SlopeKind::DyDx,
            &link_opts
        ),
        Err(SoError::UnsupportedOperation(_))
    ));

    let row_ids: Vec<i64> = (0..n as i64).collect();
    let sample = Sample::new(&row_ids, None).expect("sample");
    let rows = sample.rows();
    let tbl_est = Table::from_columns([
        ("row_id", OwnedColumn::I64(row_ids)),
        ("y_sa", OwnedColumn::F64(vec![1.0; n])),
        ("unit", OwnedColumn::I64(unit_col)),
        ("cohort", OwnedColumn::I64(vec![0; n])),
        ("period", OwnedColumn::I64(vec![0; n])),
    ])
    .expect("tbl_est");
    // Using tbl_sa directly with unique row_id:
    let mut cols_est = vec![("row_id", OwnedColumn::I64((0..n as i64).collect()))];
    for name in ["y_sa", "unit", "cohort", "period"] {
        let col = tbl_sa.as_view().column(name).expect("col");
        let owned = match col {
            so_core::ColumnView::F64(s) => OwnedColumn::F64(s.to_vec()),
            so_core::ColumnView::I64(s) => OwnedColumn::I64(s.to_vec()),
            _ => unreachable!(),
        };
        cols_est.push((name, owned));
    }
    let _ = tbl_est;
    let tbl_sa_est = Table::from_columns(cols_est).expect("tbl_sa_est");
    assert!(matches!(
        FeOlsModel::estimate_formula(
            &rows,
            "y_sa ~ sunab(cohort, period, ref_p = -1, ref_c = 0) | unit + period",
            &tbl_sa_est.as_view(),
            "row_id",
            "period::0",
            &FeOlsConfig::default(),
        ),
        Err(SoError::UnsupportedOperation(_))
    ));

    // S2c: slopes() wrt variable entering absorbed firm[z] refuses on FeOls, FeGlm, FeNegBin.
    let n_vs = 24usize;
    let firm: Vec<i64> = (0..n_vs).map(|i| (i / 6) as i64).collect();
    let z: Vec<f64> = (0..n_vs)
        .map(|i| -1.0 + 2.0 * ((i % 6) as f64) / 5.0)
        .collect();
    let xv: Vec<f64> = (0..n_vs).map(|i| ((i as f64) * 0.9).sin()).collect();
    let yv: Vec<f64> = (0..n_vs)
        .map(|i| {
            (1.0 + 0.3 * (firm[i] as f64) + 0.4 * z[i] + 0.5 * xv[i] + 0.2 * z[i] * z[i])
                .exp()
                .round()
        })
        .collect();
    let tbl_vs = Table::from_columns([
        ("y", OwnedColumn::F64(yv)),
        ("x", OwnedColumn::F64(xv)),
        ("z", OwnedColumn::F64(z)),
        ("firm", OwnedColumn::I64(firm)),
    ])
    .expect("tbl_vs");
    let f_ols = FeOlsModel::fit_formula(
        "y ~ x + I(z^2) | firm[z]",
        &tbl_vs.as_view(),
        &FeOlsConfig::default(),
    )
    .expect("f_ols");
    let f_pois = FePoissonModel::fit_formula(
        "y ~ x + I(z^2) | firm[z]",
        &tbl_vs.as_view(),
        &FeGlmConfig::default(),
    )
    .expect("f_pois");
    let f_nb = FeNegBinModel::fit_formula(
        "y ~ x + I(z^2) | firm[z]",
        &tbl_vs.as_view(),
        &FeGlmConfig::default(),
    )
    .expect("f_nb");
    assert!(matches!(
        slopes(&f_ols, &tbl_vs.as_view(), "z", SlopeKind::DyDx, &link_opts),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        slopes(&f_pois, &tbl_vs.as_view(), "z", SlopeKind::DyDx, &link_opts),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        slopes(&f_nb, &tbl_vs.as_view(), "z", SlopeKind::DyDx, &link_opts),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(slopes(&f_ols, &tbl_vs.as_view(), "x", SlopeKind::DyDx, &link_opts).is_ok());
}

#[test]
fn adr007_phase_c_r1_s3_multi_split_missing_hac_and_parse_multi_offset() {
    use crate::{MultiSplitMode, feols_multi, fepois_multi};
    use so_core::HacKernel;
    use so_formula::Formula;

    // S3a: MissingPolicy::Raise rejects NaN in F64 split column and code < 0 in Categorical split column.
    let n = 10usize;
    let y: Vec<f64> = (0..n).map(|i| 1.0 + 0.5 * (i as f64)).collect();
    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7).sin()).collect();
    let grp_f = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, f64::NAN, f64::NAN];
    let grp_cat_codes = vec![0i32, 0, 0, 0, 1, 1, 1, 1, -1, -1];
    let tbl_nan = Table::from_columns([
        ("y", OwnedColumn::F64(y)),
        ("x", OwnedColumn::F64(x)),
        ("grp_f", OwnedColumn::F64(grp_f)),
        (
            "grp_cat",
            OwnedColumn::Categorical {
                codes: grp_cat_codes,
                levels: vec!["a".to_owned(), "b".to_owned()],
            },
        ),
    ])
    .expect("tbl_nan");
    let cfg_raise = FeOlsConfig {
        missing: MissingPolicy::Raise,
        ..FeOlsConfig::default()
    };
    for mode in [
        MultiSplitMode::Split("grp_f".to_owned()),
        MultiSplitMode::FSplit("grp_f".to_owned()),
        MultiSplitMode::Split("grp_cat".to_owned()),
        MultiSplitMode::FSplit("grp_cat".to_owned()),
    ] {
        assert!(matches!(
            feols_multi("y ~ x", &tbl_nan.as_view(), &cfg_raise, &mode),
            Err(SoError::NonFiniteInput { .. })
        ));
    }

    // S3b: HAC rejected on interleaved / non-contiguous split slices for both feols_multi and fepois_multi.
    let n_int = 20usize;
    let tbl_int = Table::from_columns([
        (
            "y",
            OwnedColumn::F64((0..n_int).map(|i| 1.0 + (i as f64).sin()).collect()),
        ),
        (
            "y_cnt",
            OwnedColumn::F64((0..n_int).map(|i| ((i % 5) + 1) as f64).collect()),
        ),
        (
            "x",
            OwnedColumn::F64((0..n_int).map(|i| (i as f64 * 0.4).cos()).collect()),
        ),
        (
            "grp",
            OwnedColumn::I64((0..n_int).map(|i| (i % 2) as i64).collect()),
        ),
    ])
    .expect("tbl_int");
    let hac_spec = PanelVcovSpec::Hac {
        kernel: HacKernel::Bartlett,
        lags: Some(2),
    };
    assert!(matches!(
        feols_multi(
            "y ~ x",
            &tbl_int.as_view(),
            &FeOlsConfig {
                vcov: hac_spec.clone(),
                ..FeOlsConfig::default()
            },
            &MultiSplitMode::Split("grp".to_owned()),
        ),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        fepois_multi(
            "y_cnt ~ x",
            &tbl_int.as_view(),
            &FeGlmConfig {
                vcov: hac_spec,
                ..FeGlmConfig::default()
            },
            &MultiSplitMode::Split("grp".to_owned()),
        ),
        Err(SoError::InvalidInput(_))
    ));

    // S3c: parse_multi preserves offset(...) and random_effects in expanded raw formula strings.
    let multi_off = Formula::parse_multi("y ~ x1 + sw0(x2) + offset(off) | f").expect("multi_off");
    let raw_strs: Vec<&str> = multi_off
        .specs
        .iter()
        .map(|s| s.formula.raw.as_str())
        .collect();
    assert_eq!(
        raw_strs,
        vec!["y ~ x1 + offset(off) | f", "y ~ x1 + x2 + offset(off) | f"]
    );
    for spec in &multi_off.specs {
        let reparsed = Formula::parse(&spec.formula.raw).expect("reparse expanded offset formula");
        assert_eq!(reparsed.offsets, spec.formula.offsets);
    }

    let multi_re = Formula::parse_multi("y ~ x1 + sw0(x2) + (1 | grp)").expect("multi_re");
    for spec in &multi_re.specs {
        assert!(spec.formula.raw.contains("(1 | grp)"));
        let reparsed = Formula::parse(&spec.formula.raw).expect("reparse expanded RE formula");
        assert_eq!(reparsed.random_effects, spec.formula.random_effects);
    }
}

#[test]
fn adr007_phase_c_r2_s1_nan_weights_omit_and_s2_comparisons_absorbed_fe() {
    use crate::{MultiSplitMode, feols_multi, fepois_multi};
    use so_core::Weights;
    use so_infer::{
        ContrastKind, PostOptions, PredictScale, VariableShift, avg_comparisons, comparisons,
    };

    // R2-S1: NaN in weights under MissingPolicy::Omit in unsplit & split feols_multi / fepois_multi.
    let n = 24usize;
    let firm: Vec<i64> = (0..n).map(|i| (i / 6) as i64).collect();
    let grp: Vec<i64> = (0..n).map(|i| if i < 12 { 0 } else { 1 }).collect();
    let z: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * ((i % 6) as f64) / 5.0)
        .collect();
    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.85).sin()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            (0.9 + 0.25 * (firm[i] as f64) + 0.35 * z[i] + 0.6 * x[i] + 0.2 * z[i] * z[i])
                .exp()
                .round()
        })
        .collect();
    let mut w_nan: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * ((i % 4) as f64)).collect();
    w_nan[1] = f64::NAN;
    w_nan[14] = f64::NAN;

    let tbl = Table::from_columns([
        ("y", OwnedColumn::F64(y)),
        ("x", OwnedColumn::F64(x)),
        ("z", OwnedColumn::F64(z)),
        ("firm", OwnedColumn::I64(firm)),
        ("grp", OwnedColumn::I64(grp)),
    ])
    .expect("r2 tbl");

    let ols_cfg = FeOlsConfig {
        vcov: PanelVcovSpec::HC1,
        weights: Weights::Analytic(w_nan.clone()),
        missing: MissingPolicy::Omit,
        ..FeOlsConfig::default()
    };
    let m_unsplit = feols_multi(
        "y ~ x | firm",
        &tbl.as_view(),
        &ols_cfg,
        &MultiSplitMode::None,
    )
    .expect("unsplit feols_multi with NaN weights under Omit");
    let s_ols = FeOlsModel::fit_formula("y ~ x | firm", &tbl.as_view(), &ols_cfg)
        .expect("standalone FeOls with NaN weights under Omit");
    assert_eq!(m_unsplit.fits[0].n_obs, s_ols.n_obs);
    assert!((m_unsplit.fits[0].coefficients[0] - s_ols.coefficients[0]).abs() < 1e-14);
    assert!((m_unsplit.fits[0].std_errors[0] - s_ols.std_errors[0]).abs() < 1e-14);

    // Split feols_multi & fepois_multi with NaN weights under Omit succeed on both splits.
    let m_ols_split = feols_multi(
        "y ~ x | firm",
        &tbl.as_view(),
        &ols_cfg,
        &MultiSplitMode::FSplit("grp".to_owned()),
    )
    .expect("fsplit feols_multi with NaN weights under Omit");
    assert_eq!(m_ols_split.len(), 3);
    assert_eq!(m_ols_split.fits[0].n_obs, n - 2);
    assert_eq!(m_ols_split.fits[1].n_obs, 11);
    assert_eq!(m_ols_split.fits[2].n_obs, 11);

    let pois_cfg = FeGlmConfig {
        vcov: PanelVcovSpec::HC1,
        weights: Weights::Analytic(w_nan.clone()),
        missing: MissingPolicy::Omit,
        ..FeGlmConfig::default()
    };
    let m_pois_split = fepois_multi(
        "y ~ x | firm",
        &tbl.as_view(),
        &pois_cfg,
        &MultiSplitMode::Split("grp".to_owned()),
    )
    .expect("split fepois_multi with NaN weights under Omit");
    assert_eq!(m_pois_split.len(), 2);
    assert_eq!(m_pois_split.fits[0].n_obs, 11);
    assert_eq!(m_pois_split.fits[1].n_obs, 11);

    // MissingPolicy::Raise rejects NaN weights; negative/±Inf weights still rejected under Omit.
    assert!(matches!(
        feols_multi(
            "y ~ x | firm",
            &tbl.as_view(),
            &FeOlsConfig {
                missing: MissingPolicy::Raise,
                ..ols_cfg.clone()
            },
            &MultiSplitMode::None,
        ),
        Err(SoError::NonFiniteInput { .. })
    ));
    let mut w_neg = w_nan;
    w_neg[2] = -0.5;
    assert!(matches!(
        feols_multi(
            "y ~ x | firm",
            &tbl.as_view(),
            &FeOlsConfig {
                weights: Weights::Analytic(w_neg),
                ..ols_cfg
            },
            &MultiSplitMode::Split("grp".to_owned()),
        ),
        Err(SoError::InvalidInput(_))
    ));

    // R2-S2: comparisons() and avg_comparisons() wrt variable entering absorbed firm[z] refuse.
    let f_ols = FeOlsModel::fit_formula(
        "y ~ x + I(z^2) | firm[z]",
        &tbl.as_view(),
        &FeOlsConfig::default(),
    )
    .expect("f_ols");
    let f_pois = FePoissonModel::fit_formula(
        "y ~ x + I(z^2) | firm[z]",
        &tbl.as_view(),
        &FeGlmConfig::default(),
    )
    .expect("f_pois");
    let f_nb = FeNegBinModel::fit_formula(
        "y ~ x + I(z^2) | firm[z]",
        &tbl.as_view(),
        &FeGlmConfig::default(),
    )
    .expect("f_nb");
    let link_opts = PostOptions {
        scale: PredictScale::Link,
        ..PostOptions::default()
    };
    let shift = VariableShift::Unit;
    assert!(matches!(
        comparisons(
            &f_ols,
            &tbl.as_view(),
            "z",
            &shift,
            &ContrastKind::Difference,
            &link_opts
        ),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        avg_comparisons(
            &f_ols,
            &tbl.as_view(),
            "z",
            &shift,
            &ContrastKind::Difference,
            &link_opts
        ),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        comparisons(
            &f_pois,
            &tbl.as_view(),
            "z",
            &shift,
            &ContrastKind::Difference,
            &link_opts
        ),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        avg_comparisons(
            &f_pois,
            &tbl.as_view(),
            "z",
            &shift,
            &ContrastKind::Difference,
            &link_opts
        ),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        comparisons(
            &f_nb,
            &tbl.as_view(),
            "z",
            &shift,
            &ContrastKind::Difference,
            &link_opts
        ),
        Err(SoError::UnsupportedOperation(_))
    ));
    assert!(matches!(
        avg_comparisons(
            &f_nb,
            &tbl.as_view(),
            "z",
            &shift,
            &ContrastKind::Difference,
            &link_opts
        ),
        Err(SoError::UnsupportedOperation(_))
    ));
    // Non-absorbed focal variable `x` still succeeds on PredictScale::Link.
    let cmp_x = avg_comparisons(
        &f_ols,
        &tbl.as_view(),
        "x",
        &shift,
        &ContrastKind::Difference,
        &link_opts,
    )
    .expect("avg_comparisons wrt x");
    assert!((cmp_x.rows[0].estimate - f_ols.coefficients[0]).abs() < 1e-12);
}
