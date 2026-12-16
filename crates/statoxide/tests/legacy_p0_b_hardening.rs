//! Comprehensive numerical hardening regression suite covering all 13 P0 fixes
//! across `so-survival`, `so-learners`, `so-tsa`, `so-panel`, `so-causal`, and `so-bayes`.

#![allow(
    clippy::panic_in_result_fn,
    reason = "integration tests use ? for fixture construction and assert! for invariants"
)]

use std::f64::consts::PI;

use statoxide::bayes::{
    AdviConfig, AdviMode, InferenceData, LaplaceConfig, LogDensity, MassMatrixKind, ModelBuilder,
    NutsConfig, PathfinderConfig, SmcConfig, SmcKernel, SmcTarget, fit_advi, fit_laplace,
    fit_pathfinder, sample_nuts, sample_smc, savage_dickey_bf,
};
use statoxide::causal::{
    CausalEstimand, DmlConfig, DmlPliv, DmlPlr, DmlSensitivityConfig, MatchingConfig,
    MatchingEstimator, MatchingMetric, MultiplierBootMethod, NonParamDml, NonParamDmlConfig,
    PlrScore, RLearner, SparseLinearDml, SparseLinearDmlConfig, dml_sensitivity_bounds,
    dummy_outcome_refuter, gates_test, multiplier_bootstrap, placebo_treatment_refuter,
};
use statoxide::core::{SoError, SoResult, SoRng};
use statoxide::learners::{
    DecisionTreeRegressor, ElasticNetLearner, ForestConfig, GbdtConfig, GrfCausalForest, GrfConfig,
    GrfIvForest, GrfRegressionForest, HistGbdtRegressor, RandomForestRegressor, RidgeLearner,
    TreeConfig,
};
use statoxide::linalg::{ColPivQrSolver, Mat};
use statoxide::panel::{
    AugSynthConfig, AugmentedSynth, BetweenModel, CallawaySantAnna, CallawaySantAnnaConfig,
    DidEstMethod, DynamicPanelConfig, DynamicPanelGmm, FeOlsConfig, FeOlsModel,
    FirstDifferenceModel, IvConfig, IvEstimator, IvModel, PanelLinearConfig, PanelVcovSpec,
    PooledOlsModel, RandomEffectsConfig, RandomEffectsModel, RddConfig, RddKernel, RddModel,
    ReVarianceMethod, SdidConfig, SdidSeMethod, SurConfig, SurModel, SyntheticDid, SystemEquation,
    ThreeSlsModel, c_statistic, hausman_test, rdd_density_test,
};
use statoxide::survival::{
    AftConfig, AftFamily, AftModel, CoxConfig, CoxPhModel, CoxTimeVarying, FineGrayConfig,
    FineGrayModel, RoystonParmarConfig, RoystonParmarModel, RoystonParmarScale,
};
use statoxide::tsa::{
    ArimaConfig, ArimaModel, ArimaOrder, DccConfig, DccGarch, DfmConfig, DynamicFactorModel,
    EtsConfig, EtsError, EtsModel, EtsSeasonal, EtsSpec, EtsTrend, GarchConfig, GarchModel,
    InnovationDist, JohansenDetOrder, MarkovSwitchingConfig, MarkovSwitchingModel, MeanSpec,
    SeasonalOrder, SvarIdent, SvarModel, UcConfig, UcLevel, UnobservedComponentsModel, VarModel,
    VarTrend, VecmModel, VolForecastMethod, VolSpec, johansen_test,
};

fn flat_param_draws(idata: &InferenceData, idx: usize) -> Vec<f64> {
    idata
        .draws
        .iter()
        .flat_map(|chain| chain.iter().map(move |row| row[idx]))
        .collect()
}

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

// ============================================================================
// B01: so-survival strict SPD Fisher inversion, separation, & empty bins
// ============================================================================

#[test]
fn b01_survival_separation_collinearity_and_empty_piecewise_bin() -> SoResult<()> {
    // 1. 2D monotone partial separation: x1 == 1 only on censored longest survivors.
    let n_sep = 24usize;
    let durations_sep: Vec<f64> = (1..=n_sep).map(|i| i as f64).collect();
    let events_sep: Vec<bool> = (0..n_sep).map(|i| i < n_sep - 4).collect();
    let x_sep = Mat::from_fn(n_sep, 2, |i, j| {
        if j == 0 {
            if i >= n_sep - 4 { 1.0 } else { 0.0 }
        } else {
            ((i as f64) * 0.37).sin()
        }
    });

    let err_cox_sep = CoxPhModel::fit(
        x_sep.as_ref(),
        &durations_sep,
        &events_sep,
        &CoxConfig::default(),
    )
    .expect_err("monotone partial separation must fail in CoxPhModel");
    assert!(
        matches!(err_cox_sep, SoError::NumericalInstability(_)),
        "expected NumericalInstability on Cox separation, got {err_cox_sep:?}"
    );

    // Fine-Gray separation on target cause = 1 (all cause-1 events have x1 == 0).
    let event_types_sep: Vec<usize> = (0..n_sep)
        .map(|i| {
            if i >= n_sep - 4 {
                0
            } else if i % 4 == 0 {
                2
            } else {
                1
            }
        })
        .collect();
    let err_fg_sep = FineGrayModel::fit(
        x_sep.as_ref(),
        &durations_sep,
        &event_types_sep,
        1,
        &FineGrayConfig::default(),
    )
    .expect_err("monotone separation must fail in FineGrayModel");
    assert!(
        matches!(err_fg_sep, SoError::NumericalInstability(_)),
        "expected NumericalInstability on Fine-Gray separation, got {err_fg_sep:?}"
    );

    // 2. Exact collinear covariates x2 = 2 * x1 must fail with SingularMatrix across all models.
    let mut rng = SoRng::seed(101);
    let n_col = 40usize;
    let x_col = Mat::from_fn(n_col, 2, |i, j| {
        let base = (i as f64 - 20.0) / 10.0;
        if j == 0 { base } else { 2.0 * base }
    });
    let durations_col: Vec<f64> = (0..n_col)
        .map(|i| 0.5 + (i as f64) * 0.2 + 0.1 * rng.next_f64())
        .collect();
    let events_col: Vec<bool> = (0..n_col).map(|i| i % 5 != 0).collect();
    let etypes_col: Vec<usize> = (0..n_col)
        .map(|i| {
            if i % 5 == 0 {
                0
            } else if i % 4 == 0 {
                2
            } else {
                1
            }
        })
        .collect();

    assert!(matches!(
        CoxPhModel::fit(
            x_col.as_ref(),
            &durations_col,
            &events_col,
            &CoxConfig::default()
        ),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        FineGrayModel::fit(
            x_col.as_ref(),
            &durations_col,
            &etypes_col,
            1,
            &FineGrayConfig::default()
        ),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        AftModel::fit(
            x_col.as_ref(),
            &durations_col,
            &events_col,
            AftFamily::Weibull,
            &AftConfig::default()
        ),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        RoystonParmarModel::fit(
            x_col.as_ref(),
            &durations_col,
            &events_col,
            2,
            RoystonParmarScale::Hazard,
            &RoystonParmarConfig::default()
        ),
        Err(SoError::SingularMatrix(_))
    ));

    // 3. PiecewiseExponential with an empty event interval must reject with SingularMatrix.
    let x_ok = Mat::from_fn(n_col, 1, |i, _| (i as f64 - 20.0) / 10.0);
    let dur_gap: Vec<f64> = (0..n_col)
        .map(|i| {
            if i < n_col / 2 {
                1.0 + (i as f64) * 0.05
            } else {
                10.0 + ((i - n_col / 2) as f64) * 0.1
            }
        })
        .collect();
    let ev_all = vec![true; n_col];
    let err_pw = AftModel::fit(
        x_ok.as_ref(),
        &dur_gap,
        &ev_all,
        AftFamily::PiecewiseExponential {
            knots: vec![3.0, 8.0],
        },
        &AftConfig::default(),
    )
    .expect_err("empty piecewise interval [3.0, 8.0) must fail with SingularMatrix");
    assert!(
        matches!(err_pw, SoError::SingularMatrix(_)),
        "expected SingularMatrix on empty piecewise bin, got {err_pw:?}"
    );

    // 4. Complete 1D monotone separation (x_ok strictly ordered with durations_col) must reject
    //    loudly with NumericalInstability (never NonFiniteInput on HR CI overflow).
    let err_1d_sep = CoxPhModel::fit(
        x_ok.as_ref(),
        &durations_col,
        &events_col,
        &CoxConfig::default(),
    )
    .expect_err("1D complete monotone separation must fail in CoxPhModel");
    assert!(
        matches!(err_1d_sep, SoError::NumericalInstability(_)),
        "expected NumericalInstability on 1D monotone separation, got {err_1d_sep:?}"
    );

    // 5. Positive control: genuinely non-separated Cox & Weibull AFT succeed cleanly with positive SEs.
    let x_pos = Mat::from_fn(n_col, 1, |_, _| rng.standard_normal());
    let durations_pos: Vec<f64> = (0..n_col)
        .map(|i| {
            let rate = (0.4 * x_pos[(i, 0)]).exp();
            (-rng.next_f64_open01().ln()) / rate
        })
        .collect();
    let cox_ok = CoxPhModel::fit(
        x_pos.as_ref(),
        &durations_pos,
        &events_col,
        &CoxConfig::default(),
    )?;
    assert!(cox_ok.std_errors[0] > 0.0 && cox_ok.std_errors[0].is_finite());
    let aft_ok = AftModel::fit(
        x_pos.as_ref(),
        &durations_pos,
        &events_col,
        AftFamily::Weibull,
        &AftConfig::default(),
    )?;
    assert!(aft_ok.std_errors[0] > 0.0 && aft_ok.std_errors[0].is_finite());
    Ok(())
}

// ============================================================================
// B02: so-learners root-scale-relative thresholds
// ============================================================================

#[test]
fn b02_learners_extreme_small_scale_equivariance() -> SoResult<()> {
    let mut rng = SoRng::seed(202);
    let n = 160usize;
    let p = 3usize;
    let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
    let y: Vec<f64> = (0..n)
        .map(|i| {
            2.0 * x[(i, 0)] + if x[(i, 1)] > 0.0 { 1.5 } else { -1.5 } + 0.3 * rng.standard_normal()
        })
        .collect();
    let scale = 1e-9_f64;
    let y_s: Vec<f64> = y.iter().map(|&v| v * scale).collect();

    // 1. DecisionTreeRegressor
    let t_cfg = TreeConfig {
        max_depth: 5,
        min_samples_split: 6,
        min_samples_leaf: 3,
        ..TreeConfig::default()
    };
    let dt1 = DecisionTreeRegressor::fit(x.as_ref(), &y, None, &t_cfg, 7)?;
    let dt2 = DecisionTreeRegressor::fit(x.as_ref(), &y_s, None, &t_cfg, 7)?;
    let p1 = dt1.predict(x.as_ref())?;
    let p2 = dt2.predict(x.as_ref())?;
    assert!(dt2.n_leaves() > 1, "scaled CART must not collapse to root");
    for (i, (&a, &b)) in p1.iter().zip(p2.iter()).enumerate() {
        assert_rel_close(b, a * scale, 1e-11, 0.0, &format!("CART pred[{i}]"));
    }

    // 2. RandomForestRegressor
    let rf_cfg = ForestConfig {
        n_trees: 16,
        max_depth: 5,
        seed: 11,
        ..ForestConfig::default()
    };
    let rf1 = RandomForestRegressor::fit(x.as_ref(), &y, None, &rf_cfg)?;
    let rf2 = RandomForestRegressor::fit(x.as_ref(), &y_s, None, &rf_cfg)?;
    let rp1 = rf1.predict(x.as_ref())?;
    let rp2 = rf2.predict(x.as_ref())?;
    for (i, (&a, &b)) in rp1.iter().zip(rp2.iter()).enumerate() {
        assert_rel_close(b, a * scale, 1e-11, 0.0, &format!("RF pred[{i}]"));
    }

    // 3. HistGbdtRegressor
    let gb_cfg = GbdtConfig {
        n_estimators: 25,
        learning_rate: 0.1,
        max_leaves: 8,
        max_depth: 4,
        reg_lambda: 1.0,
        seed: 13,
        ..GbdtConfig::default()
    };
    let gb1 = HistGbdtRegressor::fit(x.as_ref(), &y, None, &gb_cfg)?;
    let gb2 = HistGbdtRegressor::fit(x.as_ref(), &y_s, None, &gb_cfg)?;
    let gp1 = gb1.predict(x.as_ref())?;
    let gp2 = gb2.predict(x.as_ref())?;
    for (i, (&a, &b)) in gp1.iter().zip(gp2.iter()).enumerate() {
        assert_rel_close(b, a * scale, 1e-11, 0.0, &format!("GBDT pred[{i}]"));
    }

    // 4. GRF Regression, Causal, and IV forests
    let grf_cfg = GrfConfig {
        n_trees: 24,
        min_node_size: 4,
        honesty: true,
        seed: 19,
        ..GrfConfig::default()
    };
    let gr1 = GrfRegressionForest::fit(x.as_ref(), &y, &grf_cfg)?;
    let gr2 = GrfRegressionForest::fit(x.as_ref(), &y_s, &grf_cfg)?;
    let grp1 = gr1.predict(x.as_ref())?;
    let grp2 = gr2.predict(x.as_ref())?;
    for (i, (&a, &b)) in grp1.iter().zip(grp2.iter()).enumerate() {
        assert_rel_close(b, a * scale, 1e-11, 0.0, &format!("GRF-Reg pred[{i}]"));
    }

    let z_tilde: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let w_tilde: Vec<f64> = (0..n)
        .map(|i| 0.8 * z_tilde[i] + 0.5 * rng.standard_normal())
        .collect();
    let y_tilde: Vec<f64> = (0..n)
        .map(|i| {
            let tau = if x[(i, 0)] > 0.0 { 2.0 } else { 0.5 };
            tau * w_tilde[i] + 0.2 * rng.standard_normal()
        })
        .collect();
    let w_tilde_s: Vec<f64> = w_tilde.iter().map(|&v| v * scale).collect();
    let y_tilde_s: Vec<f64> = y_tilde.iter().map(|&v| v * scale).collect();
    let z_tilde_s: Vec<f64> = z_tilde.iter().map(|&v| v * scale).collect();

    let cf1 = GrfCausalForest::fit_orthogonalized(x.as_ref(), &y_tilde, &w_tilde, &grf_cfg)?;
    let cf2 = GrfCausalForest::fit_orthogonalized(x.as_ref(), &y_tilde_s, &w_tilde_s, &grf_cfg)?;
    let cp1 = cf1.predict(x.as_ref())?;
    let cp2 = cf2.predict(x.as_ref())?;
    for (i, (&a, &b)) in cp1.iter().zip(cp2.iter()).enumerate() {
        assert_rel_close(b, a, 1e-11, 1e-12, &format!("GRF-Causal pred[{i}]"));
    }

    let iv1 = GrfIvForest::fit_orthogonalized(x.as_ref(), &y_tilde, &w_tilde, &z_tilde, &grf_cfg)?;
    let iv2 =
        GrfIvForest::fit_orthogonalized(x.as_ref(), &y_tilde_s, &w_tilde_s, &z_tilde_s, &grf_cfg)?;
    let ip1 = iv1.predict(x.as_ref())?;
    let ip2 = iv2.predict(x.as_ref())?;
    for (i, (&a, &b)) in ip1.iter().zip(ip2.iter()).enumerate() {
        assert_rel_close(b, a, 1e-10, 1e-11, &format!("GRF-IV pred[{i}]"));
    }

    // Constant w_tilde must fail with SingularMatrix even at large constant offset.
    let w_const = vec![100.0_f64; n];
    assert!(matches!(
        GrfCausalForest::fit_orthogonalized(x.as_ref(), &y_tilde, &w_const, &grf_cfg),
        Err(SoError::SingularMatrix(_))
    ));

    // 5. ElasticNetLearner (unweighted and weighted): pure L1 Lasso auto-CV is strictly
    //    y-scale equivariant (whereas mixed ElasticNet L2 term is quadratic in beta and
    //    dimensionless in lambda); also verify mixed alpha=0.5 does not collapse at 1e-9.
    let lasso = ElasticNetLearner {
        alpha: 1.0,
        n_folds: 4,
        ..ElasticNetLearner::default()
    };
    let w_obs = vec![1.0_f64; n];
    let en1 = lasso.fit_model(x.as_ref(), &y, None, 23)?;
    let en2 = lasso.fit_model(x.as_ref(), &y_s, None, 23)?;
    let enw1 = lasso.fit_model(x.as_ref(), &y, Some(&w_obs), 23)?;
    let enw2 = lasso.fit_model(x.as_ref(), &y_s, Some(&w_obs), 23)?;
    let ep1 = en1.predict(x.as_ref())?;
    let ep2 = en2.predict(x.as_ref())?;
    let ewp1 = enw1.predict(x.as_ref())?;
    let ewp2 = enw2.predict(x.as_ref())?;
    for i in 0..n {
        assert_rel_close(ep2[i], ep1[i] * scale, 1e-8, 1e-16, "Lasso unw");
        assert_rel_close(ewp2[i], ewp1[i] * scale, 1e-8, 1e-16, "Lasso w");
    }
    let en_mix = ElasticNetLearner {
        alpha: 0.5,
        n_folds: 4,
        ..ElasticNetLearner::default()
    };
    let enm_s = en_mix.fit_model(x.as_ref(), &y_s, Some(&w_obs), 23)?;
    assert!(
        enm_s.result.coef.iter().any(|&c| c.abs() > 1e-12),
        "mixed ElasticNet on 1e-9 target must not collapse to zero via lam_max floor"
    );
    Ok(())
}

// ============================================================================
// B03: so-tsa UnobservedComponents, MarkovSwitching, DynamicFactorModel
// ============================================================================

#[test]
fn b03_tsa_statespace_uc_markov_and_dfm_equilibration() -> SoResult<()> {
    let mut rng = SoRng::seed(303);
    let t_len = 90usize;

    // 1. UnobservedComponentsModel (LocalLinearTrend)
    let mut lvl = 1.0_f64;
    let mut slope = 0.05_f64;
    let mut y_uc = Vec::with_capacity(t_len);
    for _ in 0..t_len {
        lvl += slope + 0.15 * rng.standard_normal();
        slope += 0.02 * rng.standard_normal();
        y_uc.push(lvl + 0.3 * rng.standard_normal());
    }
    let uc_cfg = UcConfig {
        level: UcLevel::LocalLinearTrend,
        ..UcConfig::default()
    };
    let uc_base = UnobservedComponentsModel::fit(&y_uc, &uc_cfg)?;
    let fc_base = uc_base.forecast(4)?;
    for s in [1e-8_f64, 1e8_f64] {
        let y_s: Vec<f64> = y_uc.iter().map(|&v| v * s).collect();
        let uc_s = UnobservedComponentsModel::fit(&y_s, &uc_cfg)?;
        let fc_s = uc_s.forecast(4)?;
        let expected_ll = uc_base.log_likelihood - (t_len as f64) * s.ln();
        assert_rel_close(uc_s.log_likelihood, expected_ll, 1e-5, 1e-4, "UC ll");
        assert_rel_close(
            uc_s.sigma2_irregular,
            uc_base.sigma2_irregular * s * s,
            1e-3,
            1e-12 * s * s,
            "UC sigma2_irr",
        );
        assert_rel_close(uc_s.level[50], uc_base.level[50] * s, 1e-4, 0.0, "UC level");
        assert_rel_close(
            fc_s.mean[(0, 0)],
            fc_base.mean[(0, 0)] * s,
            1e-4,
            0.0,
            "UC forecast",
        );
    }

    // 2. MarkovSwitchingModel (2-regime AR(1) with switching variance)
    let n_ms = 140usize;
    let mut state = 0usize;
    let mut y_ms = vec![0.0_f64; n_ms];
    for t in 1..n_ms {
        let u = rng.next_f64();
        if state == 0 && u > 0.9 {
            state = 1;
        } else if state == 1 && u > 0.88 {
            state = 0;
        }
        let mu = if state == 0 { -1.5 } else { 2.0 };
        let sd = if state == 0 { 0.4 } else { 0.9 };
        y_ms[t] = mu + 0.3 * y_ms[t - 1] + sd * rng.standard_normal();
    }
    let ms_cfg = MarkovSwitchingConfig::default();
    let ms_base = MarkovSwitchingModel::fit(&y_ms, None, 2, 1, true, &ms_cfg)?;
    for s in [1e-8_f64, 1e8_f64] {
        let y_s: Vec<f64> = y_ms.iter().map(|&v| v * s).collect();
        let ms_s = MarkovSwitchingModel::fit(&y_s, None, 2, 1, true, &ms_cfg)?;
        let expected_ll = ms_base.log_likelihood - (ms_base.n_obs as f64) * s.ln();
        assert_rel_close(ms_s.log_likelihood, expected_ll, 1e-5, 1e-4, "MS ll");
        for k in 0..2 {
            assert_rel_close(
                ms_s.regime_coefs[k][0],
                ms_base.regime_coefs[k][0] * s,
                1e-4,
                0.0,
                "MS intercept",
            );
            assert_rel_close(
                ms_s.regime_coefs[k][1],
                ms_base.regime_coefs[k][1],
                1e-4,
                1e-4,
                "MS AR1",
            );
            assert_rel_close(
                ms_s.regime_variances[k],
                ms_base.regime_variances[k] * s * s,
                1e-4,
                0.0,
                "MS var",
            );
        }
    }

    // 3. DynamicFactorModel (uniform and mixed-scale column equilibration)
    let mut f = vec![0.0_f64; t_len];
    for t in 1..t_len {
        f[t] = 0.7 * f[t - 1] + rng.standard_normal();
    }
    let true_lam = [1.0, 0.8, -0.6, 1.2];
    let y_dfm = Mat::from_fn(t_len, 4, |t, j| {
        true_lam[j] * f[t] + 0.35 * rng.standard_normal()
    });
    let dfm_cfg = DfmConfig {
        n_factors: 1,
        factor_order: 1,
        max_iter: 40,
        tol: 1e-7,
    };
    let dfm_base = DynamicFactorModel::fit(y_dfm.as_ref(), &dfm_cfg)?;
    let scales = [1e8_f64, 1e-8, 1.0, 1e-4];
    let y_dfm_mixed = Mat::from_fn(t_len, 4, |t, j| y_dfm[(t, j)] * scales[j]);
    let dfm_mixed = DynamicFactorModel::fit(y_dfm_mixed.as_ref(), &dfm_cfg)?;
    let log_jac: f64 = scales.iter().map(|&s| (t_len as f64) * s.ln()).sum();
    assert_rel_close(
        dfm_mixed.log_likelihood,
        dfm_base.log_likelihood - log_jac,
        1e-5,
        1e-3,
        "DFM mixed-scale ll",
    );
    assert_rel_close(
        dfm_mixed.factor_ar[0][(0, 0)],
        dfm_base.factor_ar[0][(0, 0)],
        1e-4,
        1e-4,
        "DFM mixed-scale phi",
    );
    for (j, &sj) in scales.iter().enumerate() {
        assert_rel_close(
            dfm_mixed.loadings[(j, 0)].abs(),
            dfm_base.loadings[(j, 0)].abs() * sj,
            1e-3,
            0.0,
            "DFM mixed-scale loading",
        );
        assert_rel_close(
            dfm_mixed.obs_noise_var[j],
            dfm_base.obs_noise_var[j] * sj * sj,
            1e-3,
            0.0,
            "DFM mixed-scale noise var",
        );
    }
    Ok(())
}

// ============================================================================
// B04: so-tsa ARIMA, ETS (additive & multiplicative), & GARCH/EGARCH
// ============================================================================

#[test]
fn b04_tsa_arima_ets_and_garch_equilibration() -> SoResult<()> {
    let mut rng = SoRng::seed(404);
    let n = 140usize;

    // 1. ARIMA(1, 0, 1) with exog
    let exog = Mat::from_fn(n, 1, |_, _| rng.standard_normal());
    let mut eps = vec![0.0_f64; n];
    let mut y_ar = vec![0.0_f64; n];
    for t in 0..n {
        eps[t] = 0.5 * rng.standard_normal();
        let ar = if t > 0 { 0.6 * y_ar[t - 1] } else { 0.0 };
        let ma = if t > 0 { 0.3 * eps[t - 1] } else { 0.0 };
        y_ar[t] = 1.2 + 0.8 * exog[(t, 0)] + ar + eps[t] + ma;
    }
    let ar_order = ArimaOrder { p: 1, d: 0, q: 1 };
    let seas_none = SeasonalOrder::none();
    let ar_cfg = ArimaConfig::default();
    let ar_base = ArimaModel::fit(&y_ar, ar_order, seas_none, Some(exog.as_ref()), &ar_cfg)?;
    for (sy, sx) in [(1e-7_f64, 1e4_f64), (1e7_f64, 1e-4_f64)] {
        let ys: Vec<f64> = y_ar.iter().map(|&v| v * sy).collect();
        let xs = Mat::from_fn(n, 1, |i, j| exog[(i, j)] * sx);
        let ar_s = ArimaModel::fit(&ys, ar_order, seas_none, Some(xs.as_ref()), &ar_cfg)?;
        assert_rel_close(
            ar_s.log_likelihood,
            ar_base.log_likelihood - (n as f64) * sy.ln(),
            1e-5,
            1e-4,
            "ARIMA ll",
        );
        assert_rel_close(
            ar_s.ar_coefs[0],
            ar_base.ar_coefs[0],
            1e-4,
            1e-4,
            "ARIMA ar1",
        );
        assert_rel_close(
            ar_s.ma_coefs[0],
            ar_base.ma_coefs[0],
            1e-4,
            1e-4,
            "ARIMA ma1",
        );
        assert_rel_close(
            ar_s.exog_coefs[0],
            ar_base.exog_coefs[0] * (sy / sx),
            1e-4,
            0.0,
            "ARIMA exog",
        );
        assert_rel_close(
            ar_s.sigma2,
            ar_base.sigma2 * sy * sy,
            1e-4,
            0.0,
            "ARIMA sigma2",
        );
        for k in 0..ar_base.z_values.len() {
            assert_rel_close(
                ar_s.z_values[k],
                ar_base.z_values[k],
                1e-3,
                1e-3,
                "ARIMA z_value",
            );
        }
    }

    // 2. ETS: both (A, A, A) and (M, A, M)
    let n_ets = 48usize;
    let seas_pat = [0.85, 1.05, 1.2, 0.9];
    let y_ets: Vec<f64> = (0..n_ets)
        .map(|t| (10.0 + 0.3 * (t as f64)) * seas_pat[t % 4] * (1.0 + 0.02 * rng.standard_normal()))
        .collect();
    for (err_t, seas_t) in [
        (EtsError::Additive, EtsSeasonal::Additive),
        (EtsError::Multiplicative, EtsSeasonal::Multiplicative),
    ] {
        let spec = EtsSpec {
            error: err_t,
            trend: EtsTrend::Additive,
            seasonal: seas_t,
            period: Some(4),
        };
        let base = EtsModel::fit(&y_ets, spec, &EtsConfig::default())?;
        for s in [1e-7_f64, 1e7_f64] {
            let ys: Vec<f64> = y_ets.iter().map(|&v| v * s).collect();
            let fit_s = EtsModel::fit(&ys, spec, &EtsConfig::default())?;
            assert_rel_close(
                fit_s.log_likelihood,
                base.log_likelihood - (n_ets as f64) * s.ln(),
                1e-5,
                1e-4,
                "ETS ll",
            );
            assert_rel_close(fit_s.alpha, base.alpha, 1e-4, 1e-4, "ETS alpha");
            let expected_s2 = match err_t {
                EtsError::Additive => base.sigma2 * s * s,
                EtsError::Multiplicative => base.sigma2,
            };
            assert_rel_close(fit_s.sigma2, expected_s2, 1e-4, 0.0, "ETS sigma2");
            let fc_base = base.forecast(4, 0.05)?;
            let fc_s = fit_s.forecast(4, 0.05)?;
            assert_rel_close(fc_s.mean[0], fc_base.mean[0] * s, 1e-4, 0.0, "ETS forecast");
        }
    }

    // 3. GARCH(1,1), GJR-GARCH(1,1,1), and EGARCH(1,1,1)
    let n_g = 300usize;
    let mut h = 1.0_f64;
    let mut r = vec![0.0_f64; n_g];
    for slot in &mut r {
        let z = rng.standard_normal();
        let e = h.sqrt() * z;
        *slot = 0.05 + e;
        h = 0.08 + 0.12 * e * e + 0.78 * h;
    }
    for vol in [
        VolSpec::Garch { p: 1, q: 1 },
        VolSpec::GjrGarch { p: 1, o: 1, q: 1 },
        VolSpec::Egarch { p: 1, o: 1, q: 1 },
    ] {
        let g_cfg = GarchConfig {
            mean: MeanSpec::Constant,
            vol,
            dist: InnovationDist::Normal,
            max_iter: 250,
        };
        let g_base = GarchModel::fit(&r, &g_cfg)?;
        for s in [1e-7_f64, 1e7_f64] {
            let rs: Vec<f64> = r.iter().map(|&v| v * s).collect();
            let g_s = GarchModel::fit(&rs, &g_cfg)?;
            assert_rel_close(
                g_s.log_likelihood,
                g_base.log_likelihood - (n_g as f64) * s.ln(),
                1e-5,
                1e-4,
                "GARCH ll",
            );
            assert_rel_close(
                g_s.conditional_volatility[n_g - 1],
                g_base.conditional_volatility[n_g - 1] * s,
                1e-4,
                0.0,
                "GARCH cond_vol",
            );
            match vol {
                VolSpec::Egarch { .. } => {
                    let beta = g_base.vol_params[3];
                    assert_rel_close(g_s.vol_params[3], beta, 1e-4, 1e-4, "EGARCH beta");
                    let expected_omega = g_base.vol_params[0] + 2.0 * s.ln() * (1.0 - beta);
                    assert_rel_close(
                        g_s.vol_params[0],
                        expected_omega,
                        1e-4,
                        1e-4,
                        "EGARCH omega shift",
                    );
                    // Verify delta-method Jacobian on EGARCH omega variance:
                    // Var(omega_s) = Var(omega_0 - 2 ln(s) beta).
                    let k = 2.0 * s.ln();
                    let v00 = g_base.vcov_robust[(1, 1)];
                    let v0b = g_base.vcov_robust[(1, 4)];
                    let vbb = g_base.vcov_robust[(4, 4)];
                    let expected_se = (v00 - 2.0 * k * v0b + k * k * vbb).max(0.0).sqrt();
                    assert_rel_close(
                        g_s.robust_std_errors[1],
                        expected_se,
                        1e-3,
                        1e-4,
                        "EGARCH omega robust SE Jacobian",
                    );
                }
                _ => {
                    assert_rel_close(
                        g_s.vol_params[0],
                        g_base.vol_params[0] * s * s,
                        1e-4,
                        0.0,
                        "GARCH omega",
                    );
                    assert_rel_close(
                        g_s.robust_std_errors[1],
                        g_base.robust_std_errors[1] * s * s,
                        1e-3,
                        0.0,
                        "GARCH omega robust SE",
                    );
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// B05: so-tsa VAR, SVAR, Johansen, & VECM strict rank & SPD covariance
// ============================================================================

#[test]
fn b05_tsa_var_svar_johansen_vecm_rank_and_spd_hardening() -> SoResult<()> {
    let mut rng = SoRng::seed(505);
    let t_len = 120usize;

    // 1. Exact collinear series Y = [y1, 2 * y1] must fail with SingularMatrix.
    let mut y1 = vec![0.0_f64; t_len];
    for t in 1..t_len {
        y1[t] = 0.85 * y1[t - 1] + rng.standard_normal();
    }
    let y_col = Mat::from_fn(t_len, 2, |t, j| if j == 0 { y1[t] } else { 2.0 * y1[t] });
    assert!(matches!(
        VarModel::fit(y_col.as_ref(), 2, VarTrend::Const),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        SvarModel::fit(y_col.as_ref(), 2, VarTrend::Const, SvarIdent::Cholesky),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        johansen_test(y_col.as_ref(), 2, JohansenDetOrder::Const),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        VecmModel::fit(y_col.as_ref(), 2, 1, JohansenDetOrder::Const),
        Err(SoError::SingularMatrix(_))
    ));

    // 2. Full-rank cointegrated system scaled by diag(1e8, 1e-8) matches unscaled exactly.
    let mut rw = vec![0.0_f64; t_len];
    let mut spread = vec![0.0_f64; t_len];
    for t in 1..t_len {
        rw[t] = rw[t - 1] + rng.standard_normal();
        spread[t] = 0.4 * spread[t - 1] + 0.5 * rng.standard_normal();
    }
    let y_base = Mat::from_fn(t_len, 2, |t, j| {
        if j == 0 {
            rw[t]
        } else {
            1.5 * rw[t] + spread[t]
        }
    });
    let scales = [1e8_f64, 1e-8_f64];
    let y_scaled = Mat::from_fn(t_len, 2, |t, j| y_base[(t, j)] * scales[j]);

    let var_base = VarModel::fit(y_base.as_ref(), 2, VarTrend::Const)?;
    let var_scaled = VarModel::fit(y_scaled.as_ref(), 2, VarTrend::Const)?;
    let log_jac_var = (var_base.n_obs as f64) * (scales[0].ln() + scales[1].ln());
    assert_rel_close(
        var_scaled.log_likelihood,
        var_base.log_likelihood - log_jac_var,
        1e-10,
        1e-8,
        "VAR extreme mixed-scale ll",
    );

    let svar_base = SvarModel::fit(y_base.as_ref(), 2, VarTrend::Const, SvarIdent::Cholesky)?;
    let svar_scaled = SvarModel::fit(y_scaled.as_ref(), 2, VarTrend::Const, SvarIdent::Cholesky)?;
    assert_rel_close(
        svar_scaled.impact_mat[(0, 0)],
        svar_base.impact_mat[(0, 0)] * scales[0],
        1e-10,
        0.0,
        "SVAR Cholesky impact[0,0]",
    );
    assert_rel_close(
        svar_scaled.impact_mat[(1, 1)],
        svar_base.impact_mat[(1, 1)] * scales[1],
        1e-10,
        0.0,
        "SVAR Cholesky impact[1,1]",
    );

    let joh_base = johansen_test(y_base.as_ref(), 2, JohansenDetOrder::Const)?;
    let joh_scaled = johansen_test(y_scaled.as_ref(), 2, JohansenDetOrder::Const)?;
    for r in 0..2 {
        assert_rel_close(
            joh_scaled.eigenvalues[r],
            joh_base.eigenvalues[r],
            1e-10,
            1e-12,
            "Johansen eigenvalue",
        );
        assert_rel_close(
            joh_scaled.trace_stats[r],
            joh_base.trace_stats[r],
            1e-10,
            1e-10,
            "Johansen trace stat",
        );
        assert_rel_close(
            joh_scaled.max_eig_stats[r],
            joh_base.max_eig_stats[r],
            1e-10,
            1e-10,
            "Johansen max-eig stat",
        );
    }

    let vecm_base = VecmModel::fit(y_base.as_ref(), 2, 1, JohansenDetOrder::Const)?;
    let vecm_scaled = VecmModel::fit(y_scaled.as_ref(), 2, 1, JohansenDetOrder::Const)?;
    assert_rel_close(
        vecm_scaled.log_likelihood,
        vecm_base.log_likelihood - log_jac_var,
        1e-10,
        1e-8,
        "VECM extreme mixed-scale ll",
    );
    Ok(())
}

// ============================================================================
// B06: so-panel strict full-rank linear/system/IV estimators & SPD inversion
// ============================================================================

#[test]
fn b06_panel_strict_full_rank_and_spd_inversion() -> SoResult<()> {
    let mut rng = SoRng::seed(606);
    let n_ent = 30usize;
    let t_per = 4usize;
    let n = n_ent * t_per;

    let mut entity_ids = Vec::with_capacity(n);
    let mut time_ids = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut x_tv = Vec::with_capacity(n);
    let mut x_ti = Vec::with_capacity(n);
    for i in 0..n_ent {
        let ti_val = (i as f64) * 0.5;
        for t in 0..t_per {
            entity_ids.push(i);
            time_ids.push(t);
            let xv = rng.standard_normal();
            x_tv.push(xv);
            x_ti.push(ti_val);
            y.push(1.0 + 2.0 * xv + 0.5 * ti_val + 0.4 * rng.standard_normal());
        }
    }

    // 1. Time-invariant column in FirstDifferenceModel must fail with SingularMatrix.
    let x_fd_bad = Mat::from_fn(n, 2, |i, j| if j == 0 { x_tv[i] } else { x_ti[i] });
    assert!(matches!(
        FirstDifferenceModel::fit(
            &y,
            x_fd_bad.as_ref(),
            &entity_ids,
            &time_ids,
            &PanelLinearConfig::default()
        ),
        Err(SoError::SingularMatrix(_))
    ));

    // 2. Duplicate regressor in PooledOls, BetweenModel, RandomEffectsModel -> SingularMatrix.
    let x_dup = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => x_tv[i],
        _ => 2.0 * x_tv[i],
    });
    assert!(matches!(
        PooledOlsModel::fit(&y, x_dup.as_ref(), &PanelLinearConfig::default()),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        BetweenModel::fit(
            &y,
            x_dup.as_ref(),
            &entity_ids,
            &PanelLinearConfig::default()
        ),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        RandomEffectsModel::fit(
            &y,
            x_dup.as_ref(),
            &entity_ids,
            &RandomEffectsConfig::default()
        ),
        Err(SoError::SingularMatrix(_))
    ));

    // 3. FeOlsModel preserves backward-compatible aliased QR behavior on collinear X.
    let x_fe_col = Mat::from_fn(n, 2, |i, j| if j == 0 { x_tv[i] } else { 2.0 * x_tv[i] });
    let fe_fit = FeOlsModel::fit(
        &y,
        x_fe_col.as_ref(),
        &[&entity_ids],
        &FeOlsConfig::default(),
    )?;
    assert_eq!(fe_fit.rank, 1);

    // 4. Duplicate identical equation in SurModel (singular Sigma) -> SingularMatrix.
    let x_sur = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x_tv[i] });
    let dup_eqs = [
        SystemEquation::new("eq1", &y, x_sur.as_ref()),
        SystemEquation::new("eq2", &y, x_sur.as_ref()),
    ];
    assert!(matches!(
        SurModel::fit(&dup_eqs, &SurConfig::default()),
        Err(SoError::SingularMatrix(_))
    ));

    // 5. Orthogonal zero-first-stage instrument in IvModel & ThreeSlsModel -> SingularMatrix.
    let z_zero = Mat::from_fn(n, 2, |_, _| 0.0_f64);
    let x_endog = Mat::from_fn(n, 1, |i, _| x_tv[i]);
    let x_exog = Mat::from_fn(n, 1, |_, _| 1.0_f64);
    for est in [
        IvEstimator::TwoSls,
        IvEstimator::Liml,
        IvEstimator::Fuller(1.0),
        IvEstimator::Jive,
        IvEstimator::Ujive,
        IvEstimator::Gmm { steps: 2 },
        IvEstimator::Cue,
    ] {
        let cfg = IvConfig {
            estimator: est,
            ..IvConfig::default()
        };
        assert!(
            matches!(
                IvModel::fit(
                    &y,
                    Some(x_exog.as_ref()),
                    x_endog.as_ref(),
                    z_zero.as_ref(),
                    &cfg
                ),
                Err(SoError::SingularMatrix(_))
            ),
            "IvModel({est:?}) must reject zero instrument matrix"
        );
    }

    // 6. Scale equivariance at 1e-10 for SUR, 3SLS, and IV estimators.
    let z1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let z2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let u_err: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let endog_v: Vec<f64> = (0..n)
        .map(|i| 0.7 * z1[i] - 0.5 * z2[i] + 0.5 * u_err[i] + 0.3 * rng.standard_normal())
        .collect();
    let y1_v: Vec<f64> = (0..n)
        .map(|i| 1.0 + 1.8 * endog_v[i] + 0.6 * u_err[i] + 0.4 * rng.standard_normal())
        .collect();
    let y2_v: Vec<f64> = (0..n)
        .map(|i| -0.5 + 0.9 * z1[i] + 0.4 * u_err[i] + 0.5 * rng.standard_normal())
        .collect();

    let s = 1e-10_f64;
    let y1_s: Vec<f64> = y1_v.iter().map(|&v| v * s).collect();
    let y2_s: Vec<f64> = y2_v.iter().map(|&v| v * s).collect();
    let x_end_base = Mat::from_fn(n, 1, |i, _| endog_v[i]);
    let x_end_s = Mat::from_fn(n, 1, |i, _| endog_v[i] * s);
    let z_excl_base = Mat::from_fn(n, 2, |i, j| if j == 0 { z1[i] } else { z2[i] });
    let z_excl_s = Mat::from_fn(n, 2, |i, j| z_excl_base[(i, j)] * s);

    for est in [
        IvEstimator::TwoSls,
        IvEstimator::Liml,
        IvEstimator::Jive,
        IvEstimator::Gmm { steps: 2 },
        IvEstimator::Cue,
    ] {
        let cfg = IvConfig {
            estimator: est,
            ..IvConfig::default()
        };
        let fit_b = IvModel::fit(
            &y1_v,
            Some(x_exog.as_ref()),
            x_end_base.as_ref(),
            z_excl_base.as_ref(),
            &cfg,
        )?;
        let fit_s = IvModel::fit(
            &y1_s,
            Some(x_exog.as_ref()),
            x_end_s.as_ref(),
            z_excl_s.as_ref(),
            &cfg,
        )?;
        assert_rel_close(
            fit_s.coefficients[1],
            fit_b.coefficients[1],
            1e-7,
            1e-8,
            &format!("IV({est:?}) slope"),
        );
        assert_rel_close(
            fit_s.std_errors[1],
            fit_b.std_errors[1],
            1e-7,
            1e-8,
            &format!("IV({est:?}) slope SE"),
        );
    }

    let x_s1 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { z1[i] });
    let x_s2 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { z2[i] });
    let sur_b = SurModel::fit(
        &[
            SystemEquation::new("e1", &y1_v, x_s1.as_ref()),
            SystemEquation::new("e2", &y2_v, x_s2.as_ref()),
        ],
        &SurConfig::default(),
    )?;
    let sur_s = SurModel::fit(
        &[
            SystemEquation::new("e1", &y1_s, x_s1.as_ref()),
            SystemEquation::new("e2", &y2_s, x_s2.as_ref()),
        ],
        &SurConfig::default(),
    )?;
    for k in 0..sur_b.coefficients.len() {
        assert_rel_close(
            sur_s.coefficients[k],
            sur_b.coefficients[k] * s,
            1e-9,
            0.0,
            "SUR coef",
        );
    }

    let x_3sls_1 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { endog_v[i] });
    let x_3sls_1s = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { endog_v[i] * s });
    let z_sys = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => z1[i],
        _ => z2[i],
    });
    let tsls_b = ThreeSlsModel::fit(
        &[
            SystemEquation::new("e1", &y1_v, x_3sls_1.as_ref()),
            SystemEquation::new("e2", &y2_v, x_s1.as_ref()),
        ],
        z_sys.as_ref(),
        &SurConfig::default(),
    )?;
    let tsls_s = ThreeSlsModel::fit(
        &[
            SystemEquation::new("e1", &y1_s, x_3sls_1s.as_ref()),
            SystemEquation::new("e2", &y2_s, x_s1.as_ref()),
        ],
        z_sys.as_ref(),
        &SurConfig::default(),
    )?;
    assert_rel_close(
        tsls_s.coefficients[1],
        tsls_b.coefficients[1],
        1e-9,
        0.0,
        "3SLS endog slope",
    );
    Ok(())
}

// ============================================================================
// B07: so-panel RddModel & rdd_density_test scale equilibration & heaping
// ============================================================================

#[test]
fn b07_panel_rdd_scale_equilibration_and_discrete_heaping() -> SoResult<()> {
    let mut rng = SoRng::seed(707);
    let n = 400usize;
    let cutoff = 1.5_f64;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut d_fuzz = Vec::with_capacity(n);
    for _ in 0..n {
        let rv = cutoff + (2.0 * rng.next_f64() - 1.0);
        let xc = rv - cutoff;
        let treat_prob = if xc >= 0.0 { 0.85 } else { 0.15 };
        let di = if rng.next_f64() < treat_prob {
            1.0
        } else {
            0.0
        };
        let yi = 2.0 + 1.5 * xc - 0.5 * xc * xc + 3.0 * di + 0.4 * rng.standard_normal();
        x.push(rv);
        y.push(yi);
        d_fuzz.push(di);
    }

    let cfg = RddConfig {
        poly_order: 1,
        kernel: RddKernel::Triangular,
        ..RddConfig::default()
    };
    let sx = 1e8_f64;
    let sy = 1e-8_f64;
    let sd = 1e-6_f64;
    let x_s: Vec<f64> = x.iter().map(|&v| v * sx).collect();
    let y_s: Vec<f64> = y.iter().map(|&v| v * sy).collect();
    let d_s: Vec<f64> = d_fuzz.iter().map(|&v| v * sd).collect();

    // Sharp RDD equivariance
    let sharp_b = RddModel::fit(&y, &x, None, cutoff, &cfg)?;
    let sharp_s = RddModel::fit(&y_s, &x_s, None, cutoff * sx, &cfg)?;
    assert_rel_close(
        sharp_s.bandwidth,
        sharp_b.bandwidth * sx,
        1e-10,
        0.0,
        "Sharp RDD h",
    );
    assert_rel_close(
        sharp_s.tau_conventional,
        sharp_b.tau_conventional * sy,
        1e-10,
        0.0,
        "Sharp RDD tau_conv",
    );
    assert_rel_close(
        sharp_s.tau_bias_corrected,
        sharp_b.tau_bias_corrected * sy,
        1e-10,
        0.0,
        "Sharp RDD tau_bc",
    );
    assert_rel_close(
        sharp_s.z_robust,
        sharp_b.z_robust,
        1e-10,
        1e-10,
        "Sharp RDD z_robust",
    );

    // Fuzzy RDD equivariance
    let fuzz_b = RddModel::fit(&y, &x, Some(&d_fuzz), cutoff, &cfg)?;
    let fuzz_s = RddModel::fit(&y_s, &x_s, Some(&d_s), cutoff * sx, &cfg)?;
    assert_rel_close(
        fuzz_s.tau_bias_corrected,
        fuzz_b.tau_bias_corrected * (sy / sd),
        1e-10,
        0.0,
        "Fuzzy RDD tau_bc",
    );
    assert_rel_close(
        fuzz_s.z_robust,
        fuzz_b.z_robust,
        1e-10,
        1e-10,
        "Fuzzy RDD z_robust",
    );

    // CJM density test equivariance
    let dens_b = rdd_density_test(&x, cutoff)?;
    let dens_s = rdd_density_test(&x_s, cutoff * sx)?;
    assert_rel_close(
        dens_s.density_left,
        dens_b.density_left / sx,
        1e-10,
        0.0,
        "CJM density_left",
    );
    assert_rel_close(
        dens_s.bandwidth_left,
        dens_b.bandwidth_left * sx,
        1e-10,
        0.0,
        "CJM bw_left",
    );
    assert_rel_close(
        dens_s.t_statistic,
        dens_b.t_statistic,
        1e-10,
        1e-10,
        "CJM t_stat",
    );

    // Discrete heaped running variable (only 2 distinct values per side) with poly_order = 2 must fail.
    let mut x_heap = Vec::new();
    let mut y_heap = Vec::new();
    for i in 0..80 {
        let xv = match i % 4 {
            0 => -2.0,
            1 => -1.0,
            2 => 1.0,
            _ => 2.0,
        };
        x_heap.push(xv);
        y_heap.push(xv + if xv >= 0.0 { 2.0 } else { 0.0 });
    }
    let heap_cfg = RddConfig {
        poly_order: 2,
        bias_poly_order: Some(3),
        ..RddConfig::default()
    };
    let err_heap = RddModel::fit(&y_heap, &x_heap, None, 0.0, &heap_cfg)
        .expect_err("heaped discrete running variable must fail with SingularMatrix");
    assert!(
        matches!(err_heap, SoError::SingularMatrix(_)),
        "expected SingularMatrix on heaped RDD, got {err_heap:?}"
    );
    Ok(())
}

// ============================================================================
// B08: so-panel AugmentedSynth, SyntheticDid, & arellano_bond_ar_test
// ============================================================================

#[test]
fn b08_panel_synth_sdid_and_arellano_bond_scale_equivariance() -> SoResult<()> {
    let mut rng = SoRng::seed(808);
    let n_units = 10usize;
    let n_periods = 14usize;
    let treat_time = 9usize;

    let y_panel = Mat::from_fn(n_units, n_periods, |u, t| {
        let trend = 0.4 * (t as f64) + ((t as f64) * 0.7).sin();
        let unit_eff = (u as f64) * 0.8;
        let treat_eff = if u >= n_units - 2 && t >= treat_time {
            3.5
        } else {
            0.0
        };
        unit_eff + (1.0 + 0.1 * (u as f64)) * trend + treat_eff + 0.15 * rng.standard_normal()
    });

    // 1. AugmentedSynth scale equivariance + zero-deviation donor rejection
    let ascm_b = AugmentedSynth::fit(
        y_panel.as_ref(),
        n_units - 1,
        treat_time,
        &AugSynthConfig::default(),
    )?;
    for s in [1e-10_f64, 1e10_f64] {
        let ys = Mat::from_fn(n_units, n_periods, |u, t| y_panel[(u, t)] * s);
        let ascm_s = AugmentedSynth::fit(
            ys.as_ref(),
            n_units - 1,
            treat_time,
            &AugSynthConfig::default(),
        )?;
        assert_rel_close(ascm_s.att, ascm_b.att * s, 1e-8, 0.0, "ASCM att");
        assert_rel_close(
            ascm_s.lambda,
            ascm_b.lambda * s * s,
            1e-8,
            0.0,
            "ASCM lambda",
        );
        for (wa, wb) in ascm_s.ascm_weights.iter().zip(ascm_b.ascm_weights.iter()) {
            assert_rel_close(*wa, *wb, 1e-7, 1e-8, "ASCM weight");
        }
    }
    let y_const_donors = Mat::from_fn(5, 10, |u, t| if u == 4 { 2.0 + t as f64 } else { 1.0 });
    assert!(matches!(
        AugmentedSynth::fit(y_const_donors.as_ref(), 4, 6, &AugSynthConfig::default()),
        Err(SoError::SingularMatrix(_))
    ));

    // 2. SyntheticDid scale equivariance (Placebo & Jackknife)
    for se_method in [SdidSeMethod::Placebo, SdidSeMethod::Jackknife] {
        let sdid_cfg = SdidConfig {
            se_method,
            n_reps: 24,
            seed: 99,
            ..SdidConfig::default()
        };
        let sdid_b = SyntheticDid::fit(
            y_panel.as_ref(),
            &[n_units - 2, n_units - 1],
            treat_time,
            &sdid_cfg,
        )?;
        for s in [1e-10_f64, 1e10_f64, 2.0_f64.powi(-34)] {
            let ys = Mat::from_fn(n_units, n_periods, |u, t| y_panel[(u, t)] * s);
            let sdid_s = SyntheticDid::fit(
                ys.as_ref(),
                &[n_units - 2, n_units - 1],
                treat_time,
                &sdid_cfg,
            )?;
            let rtol_se = if (s - 2.0_f64.powi(-34)).abs() == 0.0 {
                1e-12
            } else {
                1e-6
            };
            assert_rel_close(sdid_s.att, sdid_b.att * s, 1e-8, 0.0, "SDID att");
            assert_rel_close(
                sdid_s.std_error,
                sdid_b.std_error * s,
                rtol_se,
                0.0,
                "SDID se",
            );
            assert_rel_close(sdid_s.z_value, sdid_b.z_value, rtol_se, 1e-8, "SDID z");
            assert_rel_close(sdid_s.p_value, sdid_b.p_value, rtol_se, 1e-8, "SDID p");
        }
    }

    // 3. DynamicPanelGmm + arellano_bond_ar_test scale equivariance
    let n_ent = 60usize;
    let t_obs = 6usize;
    let mut y_dp = Vec::with_capacity(n_ent * t_obs);
    let mut x_dp = Vec::with_capacity(n_ent * t_obs);
    let mut e_ids = Vec::with_capacity(n_ent * t_obs);
    let mut t_ids = Vec::with_capacity(n_ent * t_obs);
    for i in 0..n_ent {
        let alpha_i = rng.standard_normal();
        let mut y_prev = alpha_i + rng.standard_normal();
        for t in 0..t_obs {
            let xv = rng.standard_normal();
            let yt = 0.55 * y_prev + 1.2 * xv + alpha_i + 0.5 * rng.standard_normal();
            y_dp.push(yt);
            x_dp.push(xv);
            e_ids.push(i);
            t_ids.push(t);
            y_prev = yt;
        }
    }
    let x_mat = Mat::from_fn(n_ent * t_obs, 1, |i, _| x_dp[i]);
    let dp_cfg = DynamicPanelConfig::default();
    let dp_b = DynamicPanelGmm::fit(&y_dp, Some(x_mat.as_ref()), &e_ids, &t_ids, &dp_cfg)?;
    let ar1_b = dp_b.ar1_test.as_ref().expect("base AR(1) test present");
    let ar2_b = dp_b.ar2_test.as_ref().expect("base AR(2) test present");
    for s in [1e-10_f64, 1e10_f64] {
        let y_s: Vec<f64> = y_dp.iter().map(|&v| v * s).collect();
        let x_s = Mat::from_fn(n_ent * t_obs, 1, |i, _| x_dp[i] * s);
        let dp_s = DynamicPanelGmm::fit(&y_s, Some(x_s.as_ref()), &e_ids, &t_ids, &dp_cfg)?;
        let ar1_s = dp_s.ar1_test.as_ref().expect("scaled AR(1) test present");
        let ar2_s = dp_s.ar2_test.as_ref().expect("scaled AR(2) test present");
        assert_rel_close(ar1_s.statistic, ar1_b.statistic, 1e-8, 1e-8, "AB AR(1) z");
        assert_rel_close(ar2_s.statistic, ar2_b.statistic, 1e-8, 1e-8, "AB AR(2) z");
        assert_rel_close(ar1_s.p_value, ar1_b.p_value, 1e-8, 1e-8, "AB AR(1) p");
        assert_rel_close(ar2_s.p_value, ar2_b.p_value, 1e-8, 1e-8, "AB AR(2) p");
    }
    Ok(())
}

// ============================================================================
// B09: so-causal DML scale-free Jacobian & treatment-residual thresholds
// ============================================================================

#[test]
fn b09_causal_dml_scale_free_jacobian_and_treatment_residuals() -> SoResult<()> {
    let mut rng = SoRng::seed(909);
    let n = 180usize;
    let x = Mat::from_fn(n, 3, |_, _| rng.standard_normal());
    let z: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let d1: Vec<f64> = (0..n)
        .map(|i| 0.5 * x[(i, 0)] + 0.8 * z[i] + 0.6 * rng.standard_normal())
        .collect();
    let d2: Vec<f64> = (0..n)
        .map(|i| -0.4 * x[(i, 1)] + 0.7 * rng.standard_normal())
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            1.5 * d1[i] - 0.8 * d2[i]
                + 0.7 * x[(i, 0)]
                + 0.5 * x[(i, 2)]
                + 0.4 * rng.standard_normal()
        })
        .collect();

    let s = 1e-9_f64;
    let d1_s: Vec<f64> = d1.iter().map(|&v| v * s).collect();
    let d2_s: Vec<f64> = d2.iter().map(|&v| v * s).collect();
    let z_s: Vec<f64> = z.iter().map(|&v| v * s).collect();
    let y_s: Vec<f64> = y.iter().map(|&v| v * s).collect();

    let learner = RidgeLearner {
        lambda: Some(0.1),
        ..RidgeLearner::default()
    };
    let dml_cfg = DmlConfig {
        n_folds: 4,
        n_rep: 1,
        seed: 55,
        ..DmlConfig::default()
    };

    // 1. DmlPlr single & multi-treatment at 1e-9 scale
    let plr_b = DmlPlr::fit_single(
        &y,
        &d1,
        x.as_ref(),
        &learner,
        &learner,
        PlrScore::PartiallingOut,
        &dml_cfg,
    )?;
    let plr_s = DmlPlr::fit_single(
        &y_s,
        &d1_s,
        x.as_ref(),
        &learner,
        &learner,
        PlrScore::PartiallingOut,
        &dml_cfg,
    )?;
    assert_rel_close(plr_s.coef[0], plr_b.coef[0], 1e-9, 1e-10, "DmlPlr coef");
    assert_rel_close(
        plr_s.t_stat[0],
        plr_b.t_stat[0],
        1e-9,
        1e-10,
        "DmlPlr t_stat",
    );

    // Multiplier bootstrap & sensitivity bounds on 1e-9 scaled scores
    let mb_b = multiplier_bootstrap(
        &plr_b.coef,
        &plr_b.psi,
        &plr_b.psi_a,
        200,
        MultiplierBootMethod::Rademacher,
        0.05,
        77,
    )?;
    let mb_s = multiplier_bootstrap(
        &plr_s.coef,
        &plr_s.psi,
        &plr_s.psi_a,
        200,
        MultiplierBootMethod::Rademacher,
        0.05,
        77,
    )?;
    assert_rel_close(mb_s.t_stats[0], mb_b.t_stats[0], 1e-9, 1e-10, "MB t_stat");
    assert_rel_close(
        mb_s.critical_value,
        mb_b.critical_value,
        1e-9,
        1e-10,
        "MB crit",
    );

    let sens_b = dml_sensitivity_bounds(
        plr_b.coef[0],
        &plr_b.psi[0],
        &plr_b.psi_a[0],
        &plr_b.sensitivity_elements.as_ref().expect("base sens")[0],
        &DmlSensitivityConfig::default(),
    )?;
    let sens_s = dml_sensitivity_bounds(
        plr_s.coef[0],
        &plr_s.psi[0],
        &plr_s.psi_a[0],
        &plr_s.sensitivity_elements.as_ref().expect("scaled sens")[0],
        &DmlSensitivityConfig::default(),
    )?;
    assert_rel_close(sens_s.rv, sens_b.rv, 1e-8, 1e-10, "DML sensitivity RV");

    // Multi-treatment DmlPlr
    let d_mat = Mat::from_fn(n, 2, |i, j| if j == 0 { d1[i] } else { d2[i] });
    let d_mat_s = Mat::from_fn(n, 2, |i, j| if j == 0 { d1_s[i] } else { d2_s[i] });
    let mpl_b = DmlPlr::fit(
        &y,
        d_mat.as_ref(),
        x.as_ref(),
        &learner,
        &learner,
        PlrScore::PartiallingOut,
        &dml_cfg,
    )?;
    let mpl_s = DmlPlr::fit(
        &y_s,
        d_mat_s.as_ref(),
        x.as_ref(),
        &learner,
        &learner,
        PlrScore::PartiallingOut,
        &dml_cfg,
    )?;
    for k in 0..2 {
        assert_rel_close(mpl_s.coef[k], mpl_b.coef[k], 1e-9, 1e-10, "Multi PLR coef");
        assert_rel_close(
            mpl_s.t_stat[k],
            mpl_b.t_stat[k],
            1e-9,
            1e-10,
            "Multi PLR t_stat",
        );
    }

    // 2. DmlPliv at 1e-9 scale
    let pliv_b = DmlPliv::fit(
        &y,
        &d1,
        &z,
        x.as_ref(),
        &learner,
        &learner,
        &learner,
        &dml_cfg,
    )?;
    let pliv_s = DmlPliv::fit(
        &y_s,
        &d1_s,
        &z_s,
        x.as_ref(),
        &learner,
        &learner,
        &learner,
        &dml_cfg,
    )?;
    assert_rel_close(pliv_s.coef[0], pliv_b.coef[0], 1e-9, 1e-10, "DmlPliv coef");
    assert_rel_close(
        pliv_s.t_stat[0],
        pliv_b.t_stat[0],
        1e-9,
        1e-10,
        "DmlPliv t_stat",
    );

    // 3. NonParamDml & RLearner at 1e-9 scale
    let np_cfg = NonParamDmlConfig {
        n_folds: 4,
        min_t_tilde_tol: 1e-4,
        seed: 55,
    };
    let np_b = NonParamDml::fit(
        &y,
        &d1,
        x.as_ref(),
        None,
        &learner,
        &learner,
        &learner,
        &np_cfg,
    )?;
    let np_s = NonParamDml::fit(
        &y_s,
        &d1_s,
        x.as_ref(),
        None,
        &learner,
        &learner,
        &learner,
        &np_cfg,
    )?;
    assert_rel_close(np_s.ate(), np_b.ate(), 1e-9, 1e-10, "NonParamDml ATE");

    let rl_b = RLearner::fit(&y, &d1, x.as_ref(), &learner, &learner, &learner, 4, 55)?;
    let rl_s = RLearner::fit(&y_s, &d1_s, x.as_ref(), &learner, &learner, &learner, 4, 55)?;
    assert_rel_close(rl_s.ate(), rl_b.ate(), 1e-9, 1e-10, "RLearner ATE");

    // 4. Genuine zero treatment variation must reject cleanly.
    let d_zero = vec![0.0_f64; n];
    assert!(matches!(
        DmlPlr::fit_single(
            &y,
            &d_zero,
            x.as_ref(),
            &learner,
            &learner,
            PlrScore::PartiallingOut,
            &dml_cfg
        ),
        Err(SoError::SingularMatrix(_))
    ));
    assert!(matches!(
        NonParamDml::fit(
            &y,
            &d_zero,
            x.as_ref(),
            None,
            &learner,
            &learner,
            &learner,
            &np_cfg
        ),
        Err(SoError::InvalidInput(_))
    ));
    Ok(())
}

// ============================================================================
// B10: so-causal Mahalanobis matching, gates_test, & refutation invariance
// ============================================================================

#[test]
fn b10_causal_mahalanobis_gates_and_refutation_invariance() -> SoResult<()> {
    let mut rng = SoRng::seed(1010);
    let n = 120usize;
    let x = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
    let treat: Vec<f64> = (0..n)
        .map(|i| {
            let p = 1.0 / (1.0 + (-0.5 * x[(i, 0)] + 0.3 * x[(i, 1)]).exp());
            if rng.next_f64() < p { 1.0 } else { 0.0 }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 2.5 * treat[i] + x[(i, 0)] - 0.7 * x[(i, 1)] + 0.5 * rng.standard_normal())
        .collect();

    // 1. Mahalanobis & StandardizedEuclidean matching under extreme anisotropic scaling
    let x_scaled = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            x[(i, 0)] * 1e8
        } else {
            x[(i, 1)] * 1e-8
        }
    });
    for metric in [
        MatchingMetric::Mahalanobis,
        MatchingMetric::StandardizedEuclidean,
    ] {
        let m_cfg = MatchingConfig {
            estimand: CausalEstimand::Att,
            n_neighbors: 3,
            metric,
            bias_adjustment: true,
            ..MatchingConfig::default()
        };
        let mb = MatchingEstimator::fit(&y, &treat, x.as_ref(), &m_cfg)?;
        let ms = MatchingEstimator::fit(&y, &treat, x_scaled.as_ref(), &m_cfg)?;
        assert_rel_close(ms.estimate, mb.estimate, 1e-11, 1e-12, "Matching est");
        assert_rel_close(ms.std_error, mb.std_error, 1e-11, 1e-12, "Matching se");
        assert_rel_close(ms.p_value, mb.p_value, 1e-11, 1e-12, "Matching p");
    }

    // 2. gates_test under 1e-10 outcome scaling
    let cate_hat: Vec<f64> = (0..n).map(|i| x[(i, 0)] + 0.5 * x[(i, 1)]).collect();
    let dr_scores: Vec<f64> = (0..n)
        .map(|i| 1.0 + 1.5 * cate_hat[i] + 0.8 * rng.standard_normal())
        .collect();
    let dr_small: Vec<f64> = dr_scores.iter().map(|&v| v * 1e-10).collect();
    let gb = gates_test(&dr_scores, &cate_hat, 4, 0.05)?;
    let gs = gates_test(&dr_small, &cate_hat, 4, 0.05)?;
    assert_rel_close(
        gs.omnibus_wald_stat,
        gb.omnibus_wald_stat,
        1e-11,
        1e-12,
        "GATES wald",
    );
    assert_rel_close(
        gs.omnibus_p_value,
        gb.omnibus_p_value,
        1e-11,
        1e-12,
        "GATES omnibus p",
    );
    assert_rel_close(
        gs.top_minus_bottom_p_value,
        gb.top_minus_bottom_p_value,
        1e-11,
        1e-12,
        "GATES TMB p",
    );

    // 3. dummy_outcome_refuter & placebo_treatment_refuter under 1e9 and 1e-9 outcome scaling
    let diff_in_means = |yy: &[f64], tt: &[f64], _xx: statoxide::linalg::MatRef<'_, f64>| {
        let mut s1 = 0.0;
        let mut n1 = 0.0;
        let mut s0 = 0.0;
        let mut n0 = 0.0;
        for (&yi, &ti) in yy.iter().zip(tt.iter()) {
            if ti > 0.5 {
                s1 += yi;
                n1 += 1.0;
            } else {
                s0 += yi;
                n0 += 1.0;
            }
        }
        Ok(s1 / n1 - s0 / n0)
    };
    let dum_b = dummy_outcome_refuter(&y, &treat, x.as_ref(), diff_in_means, 24, 0.05, 17)?;
    let plc_b = placebo_treatment_refuter(&y, &treat, x.as_ref(), diff_in_means, 24, 0.05, 17)?;
    for s in [1e9_f64, 1e-9_f64] {
        let ys: Vec<f64> = y.iter().map(|&v| v * s).collect();
        let dum_s = dummy_outcome_refuter(&ys, &treat, x.as_ref(), diff_in_means, 24, 0.05, 17)?;
        let plc_s =
            placebo_treatment_refuter(&ys, &treat, x.as_ref(), diff_in_means, 24, 0.05, 17)?;
        assert_rel_close(
            dum_s.std_error,
            dum_b.std_error * s,
            1e-11,
            0.0,
            "dummy refuter SE",
        );
        assert_rel_close(dum_s.p_value, dum_b.p_value, 1e-11, 1e-12, "dummy p");
        assert_rel_close(
            plc_s.std_error,
            plc_b.std_error * s,
            1e-11,
            0.0,
            "placebo refuter SE",
        );
        assert_rel_close(plc_s.p_value, plc_b.p_value, 1e-11, 1e-12, "placebo p");
    }
    Ok(())
}

// ============================================================================
// B11: so-bayes fit_laplace convergence, strict SPD curvature & precision sampling
// ============================================================================

struct DiagGaussianTarget {
    mean: Vec<f64>,
    std: Vec<f64>,
}

impl LogDensity for DiagGaussianTarget {
    fn dim(&self) -> usize {
        self.mean.len()
    }

    fn logp_and_grad(&self, z: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let mut lp = 0.0_f64;
        for i in 0..self.mean.len() {
            let s = self.std[i];
            let inv_s = 1.0 / s;
            let u = (z[i] - self.mean[i]) * inv_s;
            lp += -0.5 * (2.0 * PI).ln() - s.ln() - 0.5 * u * u;
            grad[i] = -u * inv_s;
        }
        Ok(lp)
    }

    fn hessian(&self, _z: &[f64]) -> SoResult<Mat<f64>> {
        let d = self.mean.len();
        Ok(Mat::from_fn(d, d, |i, j| {
            if i == j {
                -1.0 / (self.std[i] * self.std[i])
            } else {
                0.0
            }
        }))
    }
}

struct FlatRidgeTarget;

impl LogDensity for FlatRidgeTarget {
    fn dim(&self) -> usize {
        2
    }

    fn logp_and_grad(&self, z: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let s = z[0] + z[1];
        grad[0] = -s;
        grad[1] = -s;
        Ok(-0.5 * s * s)
    }
}

struct ConvexSaddleTarget;

impl LogDensity for ConvexSaddleTarget {
    fn dim(&self) -> usize {
        1
    }

    fn logp_and_grad(&self, z: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        grad[0] = z[0];
        Ok(0.5 * z[0] * z[0])
    }
}

#[test]
fn b11_bayes_laplace_convergence_spd_and_multiscale_precision() -> SoResult<()> {
    // 1. Flat ridge (singular precision) -> NumericalInstability
    let err_ridge = fit_laplace(
        &FlatRidgeTarget,
        &LaplaceConfig {
            init: Some(vec![0.5, -0.5]),
            n_draws: 50,
            ..LaplaceConfig::default()
        },
    )
    .expect_err("flat ridge must fail in fit_laplace");
    assert!(
        matches!(err_ridge, SoError::NumericalInstability(_)),
        "expected NumericalInstability on flat ridge, got {err_ridge:?}"
    );

    // 2. Stationary saddle / convex target at z = 0 -> NumericalInstability
    let err_saddle = fit_laplace(
        &ConvexSaddleTarget,
        &LaplaceConfig {
            init: Some(vec![0.0]),
            n_draws: 50,
            ..LaplaceConfig::default()
        },
    )
    .expect_err("convex saddle must fail in fit_laplace");
    assert!(
        matches!(err_saddle, SoError::NumericalInstability(_)),
        "expected NumericalInstability on saddle, got {err_saddle:?}"
    );

    // 3. Unconverged MAP (max_iter = 1 on steep non-quadratic target far from mode) -> ConvergenceFailure
    struct QuarticTarget;
    impl LogDensity for QuarticTarget {
        fn dim(&self) -> usize {
            1
        }
        fn logp_and_grad(&self, z: &[f64], grad: &mut [f64]) -> SoResult<f64> {
            let x = z[0] - 50.0;
            grad[0] = -x - 0.1 * x * x * x;
            Ok(-0.5 * x * x - 0.025 * x.powi(4))
        }
    }
    let err_conv = fit_laplace(
        &QuarticTarget,
        &LaplaceConfig {
            max_iter: 1,
            grad_tol: 1e-12,
            init: Some(vec![0.0]),
            n_draws: 50,
            ..LaplaceConfig::default()
        },
    )
    .expect_err("max_iter = 1 far from mode must return ConvergenceFailure");
    assert!(
        matches!(err_conv, SoError::ConvergenceFailure { .. }),
        "expected ConvergenceFailure, got {err_conv:?}"
    );

    // 4. Multiscale Gaussian N([3, -2], diag(1e8, 1e-8)): exact cov, exact log_Z = 0, & precision draws!
    let target = DiagGaussianTarget {
        mean: vec![3.0, -2.0],
        std: vec![1e4, 1e-4],
    };
    let lap = fit_laplace(
        &target,
        &LaplaceConfig {
            init: Some(vec![3.0, -2.0]),
            n_draws: 2000,
            seed: 42,
            ..LaplaceConfig::default()
        },
    )?;
    assert!(lap.converged);
    assert_rel_close(lap.cov_row_major[0], 1e8, 1e-12, 0.0, "Laplace cov[0,0]");
    assert_rel_close(lap.cov_row_major[3], 1e-8, 1e-12, 0.0, "Laplace cov[1,1]");
    assert_rel_close(lap.std_unconstrained[0], 1e4, 1e-12, 0.0, "Laplace sd[0]");
    assert_rel_close(lap.std_unconstrained[1], 1e-4, 1e-12, 0.0, "Laplace sd[1]");
    assert_rel_close(
        lap.log_marginal_likelihood,
        0.0,
        1e-10,
        1e-10,
        "Laplace exact normalized log_Z",
    );

    // Empirical SD of precision-backsolve draws matches true [1e4, 1e-4] within 5 * MCSE (~8%).
    let d0 = flat_param_draws(&lap.draws, 0);
    let d1 = flat_param_draws(&lap.draws, 1);
    let emp_sd = |v: &[f64]| -> f64 {
        let m = v.iter().sum::<f64>() / (v.len() as f64);
        (v.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / ((v.len() - 1) as f64)).sqrt()
    };
    assert_rel_close(emp_sd(&d0), 1e4, 0.08, 0.0, "Laplace draw sd[0]");
    assert_rel_close(emp_sd(&d1), 1e-4, 0.08, 0.0, "Laplace draw sd[1]");
    Ok(())
}

// ============================================================================
// B12: so-bayes scale-safe ADVI, Pathfinder, SMC, & NUTS metric adaptation
// ============================================================================

struct ScaledNormalSmcTarget {
    prior_sd: f64,
    lik_sd: f64,
    obs: f64,
}

impl SmcTarget for ScaledNormalSmcTarget {
    fn dim(&self) -> usize {
        1
    }
    fn param_names(&self) -> Vec<String> {
        vec!["theta".to_owned()]
    }
    fn constrain(&self, z: &[f64]) -> SoResult<Vec<f64>> {
        Ok(z.to_vec())
    }
    fn sample_prior_unconstrained(&self, rng: &mut SoRng) -> SoResult<Vec<f64>> {
        Ok(vec![self.prior_sd * rng.standard_normal()])
    }
    fn eval_prior_and_lik(&self, z: &[f64]) -> SoResult<(f64, f64)> {
        let lp = -0.5 * (2.0 * PI).ln() - self.prior_sd.ln() - 0.5 * (z[0] / self.prior_sd).powi(2);
        let ll = -0.5 * (2.0 * PI).ln()
            - self.lik_sd.ln()
            - 0.5 * ((self.obs - z[0]) / self.lik_sd).powi(2);
        Ok((lp, ll))
    }
    fn eval_prior_and_lik_grad(
        &self,
        z: &[f64],
        prior_grad: &mut [f64],
        lik_grad: &mut [f64],
    ) -> SoResult<(f64, f64)> {
        prior_grad[0] = -z[0] / (self.prior_sd * self.prior_sd);
        lik_grad[0] = (self.obs - z[0]) / (self.lik_sd * self.lik_sd);
        self.eval_prior_and_lik(z)
    }
}

#[test]
fn b12_bayes_advi_pathfinder_smc_and_nuts_extreme_scales() -> SoResult<()> {
    for sigma in [1e-9_f64, 1e6_f64] {
        let target = DiagGaussianTarget {
            mean: vec![0.0, 0.0],
            std: vec![sigma, sigma],
        };

        // 1. ADVI (MeanField) recovers true SD at 1e-9 and 1e6 without log-SD clamp collapse.
        let advi = fit_advi(
            &target,
            &AdviConfig {
                mode: AdviMode::MeanField,
                max_iter: 2500,
                learning_rate: 0.06,
                mc_samples: 8,
                tol: 1e-5,
                n_draws: 200,
                init: Some(vec![0.0, 0.0]),
                seed: 42,
                ..AdviConfig::default()
            },
        )?;
        assert_rel_close(
            advi.std[0],
            sigma,
            0.08,
            0.0,
            &format!("ADVI sd[{sigma:e}]"),
        );
        assert_rel_close(
            advi.std[1],
            sigma,
            0.08,
            0.0,
            &format!("ADVI sd1[{sigma:e}]"),
        );

        // 2. Pathfinder recovers true SD at 1e-9 and 1e6 without [1e-7, 1e5] gamma clamp.
        let pf = fit_pathfinder(
            &target,
            &PathfinderConfig {
                n_paths: 4,
                max_iter: 80,
                draws_per_path: 400,
                n_draws: 1000,
                init: Some(vec![0.5 * sigma, -0.5 * sigma]),
                init_radius: 0.25 * sigma,
                seed: 42,
                ..PathfinderConfig::default()
            },
        )?;
        assert_rel_close(
            pf.std[0],
            sigma,
            0.08,
            0.0,
            &format!("Pathfinder sd[{sigma:e}]"),
        );

        // 3. SMC recovers exact conjugate posterior SD & log_Z at 1e-9 and 1e6.
        let prior_sd = 2.0 * sigma;
        let lik_sd = sigma;
        let obs = 1.5 * sigma;
        let smc_target = ScaledNormalSmcTarget {
            prior_sd,
            lik_sd,
            obs,
        };
        let post_var = 1.0 / (1.0 / (prior_sd * prior_sd) + 1.0 / (lik_sd * lik_sd));
        let post_sd = post_var.sqrt();
        let marg_sd = (prior_sd * prior_sd + lik_sd * lik_sd).sqrt();
        let exact_log_z = -0.5 * (2.0 * PI).ln() - marg_sd.ln() - 0.5 * (obs / marg_sd).powi(2);

        let smc = sample_smc(
            &smc_target,
            &SmcConfig {
                n_chains: 2,
                n_particles: 400,
                n_rejuvenation_steps: 4,
                kernel: SmcKernel::RandomWalkMh,
                seed: 42,
                ..SmcConfig::default()
            },
        )?;
        let draws_smc = flat_param_draws(&smc.draws, 0);
        let m_smc = draws_smc.iter().sum::<f64>() / (draws_smc.len() as f64);
        let sd_smc = (draws_smc.iter().map(|&v| (v - m_smc).powi(2)).sum::<f64>()
            / ((draws_smc.len() - 1) as f64))
            .sqrt();
        assert_rel_close(
            sd_smc,
            post_sd,
            0.12,
            0.0,
            &format!("SMC post_sd[{sigma:e}]"),
        );
        assert_rel_close(
            smc.log_marginal_likelihood,
            exact_log_z,
            0.05,
            0.25,
            &format!("SMC log_Z[{sigma:e}]"),
        );
    }

    // 4. NUTS dense metric adaptation on 2D Gaussian at sigma = 1e-9 (no 1e-10 floor).
    let target_tiny = DiagGaussianTarget {
        mean: vec![0.0, 0.0],
        std: vec![1e-9, 1e-9],
    };
    let nuts = sample_nuts(
        &target_tiny,
        &NutsConfig {
            n_chains: 2,
            n_warmup: 300,
            n_draws: 300,
            mass_matrix: MassMatrixKind::Dense,
            init: Some(vec![0.0, 0.0]),
            init_radius: 1e-9,
            seed: 42,
            ..NutsConfig::default()
        },
    )?;
    let d0 = flat_param_draws(&nuts, 0);
    let m0 = d0.iter().sum::<f64>() / (d0.len() as f64);
    let sd0 = (d0.iter().map(|&v| (v - m0).powi(2)).sum::<f64>() / ((d0.len() - 1) as f64)).sqrt();
    assert_rel_close(sd0, 1e-9, 0.15, 0.0, "NUTS dense sigma=1e-9 sd");
    Ok(())
}

// ============================================================================
// B13: so-bayes savage_dickey_bf scale invariance & zero-variance rejection
// ============================================================================

#[test]
fn b13_bayes_savage_dickey_scale_invariance_and_zero_var_rejection() -> SoResult<()> {
    let mut rng = SoRng::seed(1313);
    let draws: Vec<f64> = (0..600)
        .map(|_| 0.4 + 0.5 * rng.standard_normal())
        .collect();
    let prior_at_null = 0.25_f64;
    let null_value = 0.0_f64;

    let base = savage_dickey_bf(&draws, prior_at_null, null_value)?;
    for c in [1e-12_f64, 1e12_f64] {
        let scaled_draws: Vec<f64> = draws.iter().map(|&v| v * c).collect();
        let res = savage_dickey_bf(&scaled_draws, prior_at_null / c, null_value * c)?;
        assert_rel_close(res.bf_01, base.bf_01, 1e-12, 0.0, "SD bf_01");
        assert_rel_close(res.bf_10, base.bf_10, 1e-12, 0.0, "SD bf_10");
        assert_rel_close(res.log_bf_10, base.log_bf_10, 1e-12, 1e-12, "SD log_bf_10");
        assert_rel_close(
            res.bandwidth,
            base.bandwidth * c,
            1e-12,
            0.0,
            "SD bandwidth",
        );
    }

    // Constant posterior draws must fail loudly with NumericalInstability.
    let zero_draws = vec![0.0_f64; 500];
    let const_draws = vec![100.0_f64; 500];
    assert!(matches!(
        savage_dickey_bf(&zero_draws, 0.5, 0.0),
        Err(SoError::NumericalInstability(_))
    ));
    assert!(matches!(
        savage_dickey_bf(&const_draws, 0.5, 100.0),
        Err(SoError::NumericalInstability(_))
    ));
    Ok(())
}

// ============================================================================
// Round-2 Adversarial Audit Regressions (F1-F7)
// ============================================================================

#[test]
fn f1_survival_shifted_and_mixed_scale_covariates() -> SoResult<()> {
    let mut rng = SoRng::seed(4101);

    // 1. Valid shifted 1e12 + N(0, 1) at n = 3000 must pass check_design_full_rank and match unshifted AFT.
    let n_big = 3000usize;
    let z_raw: Vec<f64> = (0..n_big).map(|_| rng.standard_normal()).collect();
    let x_base_big = Mat::from_fn(n_big, 1, |i, _| z_raw[i]);
    let x_shift_big = Mat::from_fn(n_big, 1, |i, _| z_raw[i] + 1e12);
    let t_big: Vec<f64> = (0..n_big)
        .map(|_| -rng.next_f64_open01().ln() + 0.1)
        .collect();
    let ev_big = vec![true; n_big];
    let aft_b0 = AftModel::fit(
        x_base_big.as_ref(),
        &t_big,
        &ev_big,
        AftFamily::Weibull,
        &AftConfig::default(),
    )?;
    let aft_s0 = AftModel::fit(
        x_shift_big.as_ref(),
        &t_big,
        &ev_big,
        AftFamily::Weibull,
        &AftConfig::default(),
    )?;
    assert_rel_close(
        aft_s0.coefficients[0],
        aft_b0.coefficients[0],
        1e-3,
        1e-5,
        "AFT 1e12+z slope",
    );
    assert_rel_close(aft_s0.scale, aft_b0.scale, 1e-3, 1e-5, "AFT 1e12+z scale");

    // 2. CoxPh, CoxTimeVarying, FineGray, AFT (Weibull + PiecewiseExp), & RoystonParmar
    //    under x * 1e-8, mixed [1e-8, 1e8], and 1e6 + x.
    let n = 80usize;
    let x = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
    let durations: Vec<f64> = (0..n)
        .map(|i| {
            let rate = (-0.5 * x[(i, 0)] + 0.3 * x[(i, 1)]).exp();
            (-rng.next_f64_open01().ln()) / rate + 0.05
        })
        .collect();
    let events: Vec<bool> = (0..n).map(|_| rng.next_f64() > 0.2).collect();
    let etypes: Vec<usize> = (0..n)
        .map(|i| {
            if !events[i] {
                0
            } else if i % 4 == 0 {
                2
            } else {
                1
            }
        })
        .collect();
    let starts = vec![0.0_f64; n];

    let x_tiny = Mat::from_fn(n, 2, |i, j| x[(i, j)] * 1e-8);
    let x_mixed = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            x[(i, j)] * 1e-8
        } else {
            x[(i, j)] * 1e8
        }
    });
    let x_shift = Mat::from_fn(n, 2, |i, j| x[(i, j)] + 1e6);

    let cox_b = CoxPhModel::fit(x.as_ref(), &durations, &events, &CoxConfig::default())?;
    let cox_t = CoxPhModel::fit(x_tiny.as_ref(), &durations, &events, &CoxConfig::default())?;
    let cox_m = CoxPhModel::fit(x_mixed.as_ref(), &durations, &events, &CoxConfig::default())?;
    for j in 0..2 {
        assert_rel_close(
            cox_t.coefficients[j] * 1e-8,
            cox_b.coefficients[j],
            1e-9,
            1e-10,
            "CoxPh tiny coef",
        );
        assert_rel_close(
            cox_t.std_errors[j] * 1e-8,
            cox_b.std_errors[j],
            1e-9,
            1e-10,
            "CoxPh tiny se",
        );
    }
    assert_rel_close(
        cox_m.coefficients[0] * 1e-8,
        cox_b.coefficients[0],
        1e-9,
        1e-10,
        "CoxPh mixed coef[0]",
    );
    assert_rel_close(
        cox_m.coefficients[1] * 1e8,
        cox_b.coefficients[1],
        1e-9,
        1e-10,
        "CoxPh mixed coef[1]",
    );

    let ag_b = CoxTimeVarying::fit(
        x.as_ref(),
        &starts,
        &durations,
        &events,
        None,
        &CoxConfig::default(),
    )?;
    let ag_m = CoxTimeVarying::fit(
        x_mixed.as_ref(),
        &starts,
        &durations,
        &events,
        None,
        &CoxConfig::default(),
    )?;
    assert_rel_close(
        ag_m.coefficients[0] * 1e-8,
        ag_b.coefficients[0],
        1e-9,
        1e-10,
        "CoxTV mixed coef[0]",
    );
    assert_rel_close(
        ag_m.coefficients[1] * 1e8,
        ag_b.coefficients[1],
        1e-9,
        1e-10,
        "CoxTV mixed coef[1]",
    );

    let fg_b = FineGrayModel::fit(
        x.as_ref(),
        &durations,
        &etypes,
        1,
        &FineGrayConfig::default(),
    )?;
    let fg_m = FineGrayModel::fit(
        x_mixed.as_ref(),
        &durations,
        &etypes,
        1,
        &FineGrayConfig::default(),
    )?;
    assert_rel_close(
        fg_m.coefficients[0] * 1e-8,
        fg_b.coefficients[0],
        1e-9,
        1e-10,
        "FineGray mixed coef[0]",
    );
    assert_rel_close(
        fg_m.coefficients[1] * 1e8,
        fg_b.coefficients[1],
        1e-9,
        1e-10,
        "FineGray mixed coef[1]",
    );

    let aft_b = AftModel::fit(
        x.as_ref(),
        &durations,
        &events,
        AftFamily::Weibull,
        &AftConfig::default(),
    )?;
    let aft_m = AftModel::fit(
        x_mixed.as_ref(),
        &durations,
        &events,
        AftFamily::Weibull,
        &AftConfig::default(),
    )?;
    let aft_sh = AftModel::fit(
        x_shift.as_ref(),
        &durations,
        &events,
        AftFamily::Weibull,
        &AftConfig::default(),
    )?;
    assert_rel_close(
        aft_m.coefficients[0] * 1e-8,
        aft_b.coefficients[0],
        1e-7,
        1e-8,
        "AFT mixed coef[0]",
    );
    assert_rel_close(
        aft_m.coefficients[1] * 1e8,
        aft_b.coefficients[1],
        1e-7,
        1e-8,
        "AFT mixed coef[1]",
    );
    assert_rel_close(
        aft_sh.coefficients[0],
        aft_b.coefficients[0],
        1e-6,
        1e-7,
        "AFT 1e6+x coef[0]",
    );
    assert_rel_close(
        aft_sh.log_likelihood,
        aft_b.log_likelihood,
        1e-7,
        1e-7,
        "AFT 1e6+x ll",
    );

    let rp_b = RoystonParmarModel::fit(
        x.as_ref(),
        &durations,
        &events,
        2,
        RoystonParmarScale::Hazard,
        &RoystonParmarConfig::default(),
    )?;
    let rp_m = RoystonParmarModel::fit(
        x_mixed.as_ref(),
        &durations,
        &events,
        2,
        RoystonParmarScale::Hazard,
        &RoystonParmarConfig::default(),
    )?;
    let rp_sh = RoystonParmarModel::fit(
        x_shift.as_ref(),
        &durations,
        &events,
        2,
        RoystonParmarScale::Hazard,
        &RoystonParmarConfig::default(),
    )?;
    assert_rel_close(
        rp_m.coefficients[0] * 1e-8,
        rp_b.coefficients[0],
        1e-6,
        1e-7,
        "RP mixed coef[0]",
    );
    assert_rel_close(
        rp_m.coefficients[1] * 1e8,
        rp_b.coefficients[1],
        1e-6,
        1e-7,
        "RP mixed coef[1]",
    );
    assert_rel_close(
        rp_sh.coefficients[0],
        rp_b.coefficients[0],
        1e-6,
        1e-7,
        "RP 1e6+x coef[0]",
    );
    Ok(())
}

#[test]
fn f2_elasticnet_auto_cv_large_and_small_target_scales() -> SoResult<()> {
    let mut rng = SoRng::seed(4202);
    let n = 120usize;
    let raw = Mat::from_fn(n, 3, |_, _| rng.standard_normal());
    let x_col = Mat::from_fn(n, 3, |i, j| match j {
        0 | 1 => raw[(i, 0)],
        _ => raw[(i, 1)],
    });
    let y: Vec<f64> = (0..n)
        .map(|i| 1.5 * raw[(i, 0)] - 0.8 * raw[(i, 1)] + 0.2 * rng.standard_normal())
        .collect();

    let learner = ElasticNetLearner {
        alpha: 0.5,
        n_folds: 5,
        ..ElasticNetLearner::default()
    };
    let fit_base = learner.fit_model(x_col.as_ref(), &y, None, 17)?;
    let pred_base = fit_base.predict(x_col.as_ref())?;

    for s in [1e-10_f64, 1e10_f64, 2.0_f64.powi(34)] {
        let y_s: Vec<f64> = y.iter().map(|&v| v * s).collect();
        let fit_s = learner.fit_model(x_col.as_ref(), &y_s, None, 17)?;
        let pred_s = fit_s.predict(x_col.as_ref())?;
        let max_diff = pred_base
            .iter()
            .zip(pred_s.iter())
            .map(|(&a, &b)| (b / s - a).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-2,
            "ElasticNet auto-CV scale={s:e} max_diff={max_diff:.3e} (must not collapse to mean)"
        );
        if (s - 2.0_f64.powi(34)).abs() == 0.0 {
            assert!(
                max_diff < 1e-11,
                "ElasticNet auto-CV power-of-two exact equivariance diff={max_diff:.3e}"
            );
        }
    }
    Ok(())
}

#[test]
fn f3_arima_forecast_terminal_state_scale_equivariance() -> SoResult<()> {
    let mut rng = SoRng::seed(4303);
    let n = 120usize;
    let e: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let mut y = vec![0.0_f64; n];
    for t in 1..n {
        y[t] = 2.0 + 0.75 * (y[t - 1] - 2.0) + e[t] + 0.45 * e[t - 1];
    }

    let order = ArimaOrder::new(1, 0, 1);
    let cfg = ArimaConfig::default();
    let fit_b = ArimaModel::fit(&y, order, SeasonalOrder::none(), None, &cfg)?;
    let fc_b = fit_b.forecast(4, None, 0.05)?;

    for s in [10.0_f64, 1e-8_f64, 1e8_f64] {
        let y_s: Vec<f64> = y.iter().map(|&v| v * s).collect();
        let fit_s = ArimaModel::fit(&y_s, order, SeasonalOrder::none(), None, &cfg)?;
        let fc_s = fit_s.forecast(4, None, 0.05)?;
        for h in 0..4 {
            assert_rel_close(
                fc_s.mean[h] / s,
                fc_b.mean[h],
                1e-6,
                1e-6,
                &format!("ARIMA forecast mean[{h}] at s={s:e}"),
            );
            assert_rel_close(
                fc_s.std_errors[h] / s,
                fc_b.std_errors[h],
                1e-6,
                1e-6,
                &format!("ARIMA forecast se[{h}] at s={s:e}"),
            );
        }
    }
    Ok(())
}

#[test]
fn f4_garch_forecast_extreme_scales_and_dcc_collinearity() -> SoResult<()> {
    let mut rng = SoRng::seed(4404);
    let n = 300usize;
    let mut r = vec![0.0_f64; n];
    let mut h = vec![1.0_f64; n];
    for t in 1..n {
        h[t] = 0.1 + 0.15 * r[t - 1] * r[t - 1] + 0.75 * h[t - 1];
        r[t] = 0.05 + h[t].sqrt() * rng.standard_normal();
    }

    for vol in [
        VolSpec::GjrGarch { p: 1, o: 1, q: 1 },
        VolSpec::Egarch { p: 1, o: 1, q: 1 },
    ] {
        let cfg = GarchConfig {
            mean: MeanSpec::Constant,
            vol,
            dist: InnovationDist::Normal,
            ..GarchConfig::default()
        };
        let fit_b = GarchModel::fit(&r, &cfg)?;
        let fc_b = fit_b.forecast(4, VolForecastMethod::Analytic)?;

        for s in [1e-10_f64, 1e8_f64] {
            let r_s: Vec<f64> = r.iter().map(|&v| v * s).collect();
            let fit_s = GarchModel::fit(&r_s, &cfg)?;
            let fc_s = fit_s.forecast(4, VolForecastMethod::Analytic)?;
            for step in 0..4 {
                assert_rel_close(
                    fc_s.volatility[step] / s,
                    fc_b.volatility[step],
                    1e-3,
                    1e-4,
                    &format!("GARCH forecast vol[{step}] at s={s:e}"),
                );
            }
        }
    }

    // Collinear asset returns [r, 2*r] must be rejected with SingularMatrix in DccGarch::fit.
    let r_col = Mat::from_fn(n, 2, |t, j| if j == 0 { r[t] } else { 2.0 * r[t] });
    let err_dcc = DccGarch::fit(r_col.as_ref(), &DccConfig::default())
        .expect_err("collinear [r, 2*r] must fail in DccGarch::fit");
    assert!(
        matches!(err_dcc, SoError::SingularMatrix(_)),
        "expected SingularMatrix on collinear DCC returns, got {err_dcc:?}"
    );
    Ok(())
}

#[test]
fn f5_iv_zero_first_stage_mixed_exog_and_small_scale_cue_sargan() -> SoResult<()> {
    let mut rng = SoRng::seed(4505);
    let n = 100usize;

    // 1. Orthogonal instruments (X_endog _|_ Z) must fail with SingularMatrix across all IV estimators + 3SLS.
    let z_all = Mat::from_fn(
        n,
        3,
        |_, j| {
            if j == 0 { 1.0 } else { rng.standard_normal() }
        },
    );
    let qr_z = ColPivQrSolver::factor(z_all.as_ref(), None)?;
    let raw: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let coef_raw = qr_z.solve_ls(statoxide::linalg::col_ref_from_slice(&raw))?;
    let x_orth = Mat::from_fn(n, 1, |i, _| {
        let mut proj = 0.0_f64;
        for j in 0..3 {
            proj += z_all[(i, j)] * coef_raw[j];
        }
        raw[i] - proj
    });
    let x_const = Mat::from_fn(n, 1, |_, _| 1.0);
    let z_excl_orth = Mat::from_fn(n, 2, |i, j| z_all[(i, j + 1)]);
    let y_orth: Vec<f64> = (0..n).map(|_| 1.0 + rng.standard_normal()).collect();

    for est in [
        IvEstimator::TwoSls,
        IvEstimator::Liml,
        IvEstimator::Gmm { steps: 2 },
        IvEstimator::Cue,
        IvEstimator::Jive,
        IvEstimator::Ujive,
    ] {
        let cfg = IvConfig {
            estimator: est,
            ..IvConfig::default()
        };
        let err = IvModel::fit(
            &y_orth,
            Some(x_const.as_ref()),
            x_orth.as_ref(),
            z_excl_orth.as_ref(),
            &cfg,
        )
        .expect_err("zero first-stage X_endog _|_ Z must fail");
        assert!(
            matches!(err, SoError::SingularMatrix(_)),
            "expected SingularMatrix for {est:?} on X_endog _|_ Z, got {err:?}"
        );
    }

    let x_3sls = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x_orth[(i, 0)] });
    let err_3sls = ThreeSlsModel::fit(
        &[SystemEquation {
            name: "eq1".to_owned(),
            y: &y_orth,
            x: x_3sls.as_ref(),
            col_names: None,
        }],
        z_all.as_ref(),
        &SurConfig::default(),
    )
    .expect_err("3SLS with X_endog _|_ Z must fail");
    assert!(
        matches!(err_3sls, SoError::SingularMatrix(_)),
        "expected SingularMatrix for 3SLS on X_endog _|_ Z, got {err_3sls:?}"
    );

    // 2. Mixed-scale exogenous controls [1.0, 1e-15 * ctrl] in LIML, UJIVE, and CUE.
    let ctrl: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let z1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let z2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let u_err: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x_endog = Mat::from_fn(n, 1, |i, _| {
        0.9 * z1[i] - 0.6 * z2[i] + 0.5 * ctrl[i] + 0.6 * u_err[i] + 0.4 * rng.standard_normal()
    });
    let y_iv: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * x_endog[(i, 0)] - 1.5 * ctrl[i] + u_err[i])
        .collect();
    let x_exog_base = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { ctrl[i] });
    let x_exog_mixed = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { 1e-15 * ctrl[i] });
    let z_excl = Mat::from_fn(n, 2, |i, j| if j == 0 { z1[i] } else { z2[i] });

    for est in [IvEstimator::Liml, IvEstimator::Ujive, IvEstimator::Cue] {
        let cfg = IvConfig {
            estimator: est,
            ..IvConfig::default()
        };
        let fb = IvModel::fit(
            &y_iv,
            Some(x_exog_base.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cfg,
        )?;
        let fm = IvModel::fit(
            &y_iv,
            Some(x_exog_mixed.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cfg,
        )?;
        assert_rel_close(
            fm.coefficients[2],
            fb.coefficients[2],
            1e-8,
            1e-9,
            &format!("{est:?} mixed-exog endogenous coef"),
        );
    }

    // 3. Uniform tiny scale (y, X, Z) * 1e-14 preserves Sargan overid stat & CUE coef.
    let s = 1e-14_f64;
    let y_s: Vec<f64> = y_iv.iter().map(|&v| v * s).collect();
    let xe_s = Mat::from_fn(n, 2, |i, j| x_exog_base[(i, j)] * s);
    let xn_s = Mat::from_fn(n, 1, |i, j| x_endog[(i, j)] * s);
    let ze_s = Mat::from_fn(n, 2, |i, j| z_excl[(i, j)] * s);

    let tsls_b = IvModel::fit(
        &y_iv,
        Some(x_exog_base.as_ref()),
        x_endog.as_ref(),
        z_excl.as_ref(),
        &IvConfig::default(),
    )?;
    let tsls_s = IvModel::fit(
        &y_s,
        Some(xe_s.as_ref()),
        xn_s.as_ref(),
        ze_s.as_ref(),
        &IvConfig::default(),
    )?;
    let sargan_b = tsls_b
        .diagnostics
        .overid_test
        .as_ref()
        .expect("Sargan test present")
        .statistic;
    let sargan_s = tsls_s
        .diagnostics
        .overid_test
        .as_ref()
        .expect("Sargan test present")
        .statistic;
    assert_rel_close(sargan_s, sargan_b, 1e-10, 1e-10, "Sargan 1e-14");

    let cue_cfg = IvConfig {
        estimator: IvEstimator::Cue,
        ..IvConfig::default()
    };
    let cue_b = IvModel::fit(
        &y_iv,
        Some(x_exog_base.as_ref()),
        x_endog.as_ref(),
        z_excl.as_ref(),
        &cue_cfg,
    )?;
    let cue_s = IvModel::fit(
        &y_s,
        Some(xe_s.as_ref()),
        xn_s.as_ref(),
        ze_s.as_ref(),
        &cue_cfg,
    )?;
    assert_rel_close(
        cue_s.coefficients[2],
        cue_b.coefficients[2],
        1e-7,
        1e-8,
        "CUE 1e-14 coef",
    );
    Ok(())
}

#[test]
fn f6_sparse_linear_dml_extreme_scale() -> SoResult<()> {
    let mut rng = SoRng::seed(4606);
    let n = 120usize;
    let x = Mat::from_fn(n, 3, |_, _| rng.standard_normal());
    let d: Vec<f64> = (0..n)
        .map(|i| 0.5 * x[(i, 0)] + rng.standard_normal())
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| (2.0 + 1.0 * x[(i, 0)]) * d[i] + 0.8 * x[(i, 1)] + 0.3 * rng.standard_normal())
        .collect();

    let model_y = RidgeLearner::default();
    let model_t = RidgeLearner::default();
    let cfg = SparseLinearDmlConfig {
        seed: 7,
        ..SparseLinearDmlConfig::default()
    };
    let base = SparseLinearDml::fit(&y, &d, x.as_ref(), None, &model_y, &model_t, &cfg)?;

    for s in [1e-15_f64, 1e-10_f64] {
        let y_s: Vec<f64> = y.iter().map(|&v| v * s).collect();
        let d_s: Vec<f64> = d.iter().map(|&v| v * s).collect();
        let scaled = SparseLinearDml::fit(&y_s, &d_s, x.as_ref(), None, &model_y, &model_t, &cfg)?;
        assert_rel_close(
            scaled.intercept,
            base.intercept,
            1e-4,
            1e-4,
            &format!("SparseLinearDml intercept s={s:e}"),
        );
        assert_rel_close(
            scaled.coef[0],
            base.coef[0],
            1e-4,
            1e-4,
            &format!("SparseLinearDml coef[0] s={s:e}"),
        );
        assert_rel_close(
            scaled.std_errors[0],
            base.std_errors[0],
            1e-4,
            1e-4,
            &format!("SparseLinearDml se[0] s={s:e}"),
        );
    }
    Ok(())
}

#[test]
fn f7_bayes_steep_laplace_fullrank_advi_and_smc_tempering() -> SoResult<()> {
    // 1. Exact P0-11 steep 1D linear regression: X = [1e8..5e8], y = [1..5], sigma = 0.1, prior N(0,1).
    //    Exact posterior: prec = 1 + 55e16 / 0.01 = 5.5e19 + 1, mean = 1e-8, SD = 1.34839972e-10.
    let mut mb = ModelBuilder::new();
    let b = mb.normal_vec("b", 1, 0.0, 1.0)?;
    let x_steep = Mat::from_fn(5, 1, |i, _| ((i + 1) as f64) * 1e8);
    let y_steep = [1.0, 2.0, 3.0, 4.0, 5.0];
    mb.observe_linear_normal("y", x_steep.as_ref(), b.vars(), None, 0.1, &y_steep)?;
    let model_steep = mb.compile()?;

    let true_prec: f64 = 1.0 + 55.0 * 1e16 / 0.01;
    let true_mean = (55.0 * 1e8 / 0.01) / true_prec;
    let true_sd = true_prec.recip().sqrt();

    for init in [None, Some(vec![1e-8])] {
        let lap = fit_laplace(
            &model_steep,
            &LaplaceConfig {
                init,
                n_draws: 200,
                seed: 42,
                ..LaplaceConfig::default()
            },
        )?;
        assert_rel_close(
            lap.mode_unconstrained[0],
            true_mean,
            1e-9,
            0.0,
            "Laplace steep mean",
        );
        assert_rel_close(
            lap.std_unconstrained[0],
            true_sd,
            1e-9,
            0.0,
            "Laplace steep sd",
        );
    }

    // 2. SMC on steep regression must adapt delta_beta ~ 1e-19 without 1-particle collapse.
    let smc = sample_smc(
        &model_steep,
        &SmcConfig {
            n_chains: 1,
            n_particles: 400,
            n_rejuvenation_steps: 5,
            kernel: SmcKernel::RandomWalkMh,
            seed: 42,
            ..SmcConfig::default()
        },
    )?;
    let d_smc = flat_param_draws(&smc.draws, 0);
    let m_smc = d_smc.iter().sum::<f64>() / (d_smc.len() as f64);
    let sd_smc = (d_smc.iter().map(|&v| (v - m_smc).powi(2)).sum::<f64>()
        / ((d_smc.len() - 1) as f64))
        .sqrt();
    assert_rel_close(m_smc, true_mean, 0.05, 0.0, "SMC steep posterior mean");
    assert_rel_close(sd_smc, true_sd, 0.35, 0.0, "SMC steep posterior sd");

    // 3. FullRank ADVI on 2D isotropic tight Gaussian N(0, 1e-8^2 * I_2).
    let tight_2d = DiagGaussianTarget {
        mean: vec![0.0, 0.0],
        std: vec![1e-8, 1e-8],
    };
    let advi_fr = fit_advi(
        &tight_2d,
        &AdviConfig {
            mode: AdviMode::FullRank,
            max_iter: 4000,
            learning_rate: 0.1,
            mc_samples: 8,
            tol: 1e-5,
            n_draws: 200,
            init: Some(vec![0.0, 0.0]),
            seed: 42,
            ..AdviConfig::default()
        },
    )?;
    assert_rel_close(advi_fr.std[0], 1e-8, 0.15, 0.0, "ADVI FullRank tight sd[0]");
    assert_rel_close(advi_fr.std[1], 1e-8, 0.15, 0.0, "ADVI FullRank tight sd[1]");
    Ok(())
}

// ============================================================================
// Round-3 Adversarial Audit Regressions (R2-F1, R2-F2)
// ============================================================================

#[test]
fn r2_f1_piecewise_exponential_shift_sign_and_exp_overflow() -> SoResult<()> {
    let mut rng = SoRng::seed(5101);
    let n = 100usize;
    let x = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
    let durations: Vec<f64> = (0..n)
        .map(|i| {
            let rate = (0.4 * x[(i, 0)] - 0.3 * x[(i, 1)]).exp();
            (-rng.next_f64_open01().ln()) / rate + 0.05
        })
        .collect();
    let events: Vec<bool> = (0..n).map(|_| rng.next_f64() > 0.15).collect();
    let knots = vec![0.8, 2.0];
    let family = AftFamily::PiecewiseExponential {
        knots: knots.clone(),
    };

    let fit_base = AftModel::fit(
        x.as_ref(),
        &durations,
        &events,
        family.clone(),
        &AftConfig::default(),
    )?;
    let query_times = [0.5, 1.5, 3.0];
    let surv_base = fit_base.predict_survival_function(x.as_ref(), &query_times)?;
    let med_base = fit_base.predict_median(x.as_ref())?;
    let exp_base = fit_base.predict_expectation(x.as_ref())?;

    for shift in [3.0_f64, 1e10_f64] {
        let x_sh = Mat::from_fn(n, 2, |i, j| x[(i, j)] + shift);
        let fit_sh = AftModel::fit(
            x_sh.as_ref(),
            &durations,
            &events,
            family.clone(),
            &AftConfig::default(),
        )?;
        let tol = if shift > 1e6 { 1e-4 } else { 1e-8 };
        for j in 0..2 {
            assert_rel_close(
                fit_sh.coefficients[j],
                fit_base.coefficients[j],
                tol,
                tol,
                &format!("PiecewiseExp shift={shift:e} coef[{j}]"),
            );
        }
        let surv_sh = fit_sh.predict_survival_function(x_sh.as_ref(), &query_times)?;
        let med_sh = fit_sh.predict_median(x_sh.as_ref())?;
        let exp_sh = fit_sh.predict_expectation(x_sh.as_ref())?;
        for i in 0..10 {
            for k in 0..query_times.len() {
                assert_rel_close(
                    surv_sh[(i, k)],
                    surv_base[(i, k)],
                    tol,
                    tol,
                    &format!("PiecewiseExp shift={shift:e} surv[{i},{k}]"),
                );
            }
            assert_rel_close(
                med_sh[i],
                med_base[i],
                tol,
                tol,
                &format!("PiecewiseExp shift={shift:e} median[{i}]"),
            );
            assert_rel_close(
                exp_sh[i].expect("finite expectation"),
                exp_base[i].expect("finite expectation"),
                tol,
                tol,
                &format!("PiecewiseExp shift={shift:e} expectation[{i}]"),
            );
        }
    }
    Ok(())
}

#[test]
fn r2_f2_iv_mixed_scale_kp_rk_hansen_j_and_c_statistic() -> SoResult<()> {
    let mut rng = SoRng::seed(5202);
    let n = 140usize;
    let z1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let z2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let z3: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let z4: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let u: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();

    let x_exog = Mat::from_fn(n, 1, |_, _| 1.0);
    let x_endog_base = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            0.8 * z1[i] + 0.4 * z2[i] - 0.3 * z3[i] + 0.5 * u[i] + 0.4 * rng.standard_normal()
        } else {
            -0.5 * z2[i] + 0.9 * z3[i] + 0.4 * z4[i] - 0.4 * u[i] + 0.4 * rng.standard_normal()
        }
    });
    let z_excl_base = Mat::from_fn(n, 4, |i, j| match j {
        0 => z1[i],
        1 => z2[i],
        2 => z3[i],
        _ => z4[i],
    });
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 1.5 * x_endog_base[(i, 0)] - 0.8 * x_endog_base[(i, 1)] + u[i])
        .collect();

    // Mixed scales: x_endog = [1e-12, 1e12], z_excl[:, 3] scaled by 1e12.
    let x_endog_mixed = Mat::from_fn(n, 2, |i, j| {
        x_endog_base[(i, j)] * if j == 0 { 1e-12 } else { 1e12 }
    });
    let z_excl_mixed = Mat::from_fn(n, 4, |i, j| {
        z_excl_base[(i, j)] * if j == 3 { 1e12 } else { 1.0 }
    });

    let gmm_cfg = IvConfig {
        estimator: IvEstimator::Gmm { steps: 2 },
        vcov: PanelVcovSpec::HC1,
        ..IvConfig::default()
    };
    let fit_b = IvModel::fit(
        &y,
        Some(x_exog.as_ref()),
        x_endog_base.as_ref(),
        z_excl_base.as_ref(),
        &gmm_cfg,
    )?;
    let fit_m = IvModel::fit(
        &y,
        Some(x_exog.as_ref()),
        x_endog_mixed.as_ref(),
        z_excl_mixed.as_ref(),
        &gmm_cfg,
    )?;

    assert!(
        fit_b.diagnostics.kleibergen_paap_rk_f > 5.0,
        "base KP rk F should be strongly positive, got {}",
        fit_b.diagnostics.kleibergen_paap_rk_f
    );
    assert_rel_close(
        fit_m.diagnostics.kleibergen_paap_rk_f,
        fit_b.diagnostics.kleibergen_paap_rk_f,
        1e-9,
        1e-9,
        "Kleibergen-Paap rk F mixed [1e-12, 1e12]",
    );
    let j_b = fit_b
        .diagnostics
        .overid_test
        .as_ref()
        .expect("Hansen J present")
        .statistic;
    let j_m = fit_m
        .diagnostics
        .overid_test
        .as_ref()
        .expect("Hansen J present")
        .statistic;
    assert_rel_close(j_m, j_b, 1e-9, 1e-9, "Hansen J mixed 1e12 instrument");

    let cj_b = fit_b
        .diagnostics
        .centered_j_test
        .as_ref()
        .expect("Centered Hansen J present")
        .statistic;
    let cj_m = fit_m
        .diagnostics
        .centered_j_test
        .as_ref()
        .expect("Centered Hansen J present")
        .statistic;
    assert_rel_close(
        cj_m,
        cj_b,
        1e-9,
        1e-9,
        "Centered Hansen J mixed 1e12 instrument",
    );

    let c_b = c_statistic(
        &y,
        Some(x_exog.as_ref()),
        x_endog_base.as_ref(),
        z_excl_base.as_ref(),
        &[3],
        &gmm_cfg,
    )?;
    let c_m = c_statistic(
        &y,
        Some(x_exog.as_ref()),
        x_endog_mixed.as_ref(),
        z_excl_mixed.as_ref(),
        &[3],
        &gmm_cfg,
    )?;
    assert_rel_close(
        c_m.statistic,
        c_b.statistic,
        1e-9,
        1e-9,
        "GMM C-statistic mixed 1e12 instrument",
    );
    Ok(())
}

// ============================================================================
// Round-4 Adversarial Audit Regressions (R3-F1, R3-F2)
// ============================================================================

#[test]
fn r3_f1_anderson_rubin_ci_hc1_small_slope_scale() -> SoResult<()> {
    let mut rng = SoRng::seed(6101);
    let n = 160usize;
    let c1: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let c2: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let x_exog = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => c1[i],
        _ => c2[i],
    });
    let z = Mat::from_fn(n, 4, |_, _| rng.standard_normal());
    let u: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
    let e1: Vec<f64> = (0..n)
        .map(|i| {
            0.8 * z[(i, 0)] + 0.4 * z[(i, 1)] - 0.3 * z[(i, 2)]
                + 0.3 * c1[i]
                + 0.55 * u[i]
                + 0.35 * rng.standard_normal()
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.2 + 0.5 * c1[i] - 0.4 * c2[i] + 1.5 * e1[i] + u[i])
        .collect();

    let x_endog_b = Mat::from_fn(n, 1, |i, _| e1[i]);
    let cfg = IvConfig {
        vcov: PanelVcovSpec::HC1,
        ..IvConfig::default()
    };
    let fit_b = IvModel::fit(
        &y,
        Some(x_exog.as_ref()),
        x_endog_b.as_ref(),
        z.as_ref(),
        &cfg,
    )?;
    let ci_b = fit_b
        .diagnostics
        .anderson_rubin_ci
        .expect("bounded base HC1 AR CI");
    assert!(ci_b.upper > ci_b.lower);

    // Scale y by 1e-6 and x_endog by 1e5 -> slope scale 1e-11 (previously collapsed to [center, center]).
    let y_s: Vec<f64> = y.iter().map(|&v| v * 1e-6).collect();
    let x_endog_s = Mat::from_fn(n, 1, |i, _| e1[i] * 1e5);
    let fit_s = IvModel::fit(
        &y_s,
        Some(x_exog.as_ref()),
        x_endog_s.as_ref(),
        z.as_ref(),
        &cfg,
    )?;
    let ci_s = fit_s
        .diagnostics
        .anderson_rubin_ci
        .expect("bounded small-slope HC1 AR CI");
    assert!(
        ci_s.upper > ci_s.lower,
        "HC1 AR CI at |beta| ~ 1e-11 must not collapse to zero width"
    );
    assert_rel_close(ci_s.lower, ci_b.lower * 1e-11, 1e-8, 0.0, "HC1 AR CI lower");
    assert_rel_close(ci_s.upper, ci_b.upper * 1e-11, 1e-8, 0.0, "HC1 AR CI upper");
    Ok(())
}

#[test]
fn r3_f2_fe_ols_random_effects_hausman_and_cs_did_mixed_scales() -> SoResult<()> {
    let mut rng = SoRng::seed(6202);
    let n_ent = 18usize;
    let t_per = 7usize;
    let n = n_ent * t_per;
    let ent_ids: Vec<usize> = (0..n).map(|i| i / t_per).collect();
    let xp = Mat::from_fn(n, 2, |_, _| rng.standard_normal());
    let ent_alpha: Vec<f64> = (0..n_ent)
        .map(|e| rng.standard_normal() + 0.8 * xp[(e * t_per, 0)])
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            1.5 * xp[(i, 0)] - 0.9 * xp[(i, 1)]
                + ent_alpha[ent_ids[i]]
                + 0.4 * rng.standard_normal()
        })
        .collect();

    let s = [1e-10_f64, 1e10_f64];
    let xp_m = Mat::from_fn(n, 2, |i, j| xp[(i, j)] * s[j]);

    // 1. FeOlsModel::prepare & fit keep full rank = 2 under mixed [1e-10, 1e10] scales.
    let prep_m = FeOlsModel::prepare(xp_m.as_ref(), &[&ent_ids], &FeOlsConfig::default())?;
    assert_eq!(
        prep_m.rank(),
        2,
        "FeOlsModel must retain full rank 2 on [1e-10, 1e10]"
    );
    let fe_b = FeOlsModel::fit(&y, xp.as_ref(), &[&ent_ids], &FeOlsConfig::default())?;
    let fe_m = prep_m.fit_outcome(&y, None)?;
    for j in 0..2 {
        assert_rel_close(
            fe_m.coefficients[j] * s[j],
            fe_b.coefficients[j],
            1e-11,
            1e-12,
            &format!("FeOls mixed coef[{j}]"),
        );
        assert_rel_close(
            fe_m.std_errors[j] * s[j],
            fe_b.std_errors[j],
            1e-11,
            1e-12,
            &format!("FeOls mixed se[{j}]"),
        );
    }

    // 2. RandomEffectsModel (all 3 variance-component methods) + hausman_test(fe, re).
    let x_re_b = Mat::from_fn(n, 3, |i, j| if j == 0 { 1.0 } else { xp[(i, j - 1)] });
    let x_re_m = Mat::from_fn(n, 3, |i, j| if j == 0 { 1.0 } else { xp_m[(i, j - 1)] });
    for method in [
        ReVarianceMethod::SwamyArora,
        ReVarianceMethod::WallaceHussain,
        ReVarianceMethod::Nerlove,
    ] {
        let re_cfg = RandomEffectsConfig {
            method,
            ..RandomEffectsConfig::default()
        };
        let re_b = RandomEffectsModel::fit(&y, x_re_b.as_ref(), &ent_ids, &re_cfg)?;
        let re_m = RandomEffectsModel::fit(&y, x_re_m.as_ref(), &ent_ids, &re_cfg)?;
        assert_rel_close(
            re_m.coefficients[0],
            re_b.coefficients[0],
            1e-10,
            1e-11,
            &format!("RE {method:?} intercept"),
        );
        for j in 0..2 {
            assert_rel_close(
                re_m.coefficients[1 + j] * s[j],
                re_b.coefficients[1 + j],
                1e-10,
                1e-11,
                &format!("RE {method:?} slope[{j}]"),
            );
        }
        let re_vcov_b = Mat::from_fn(2, 2, |a, b| re_b.vcov[(a + 1, b + 1)]);
        let re_vcov_m = Mat::from_fn(2, 2, |a, b| re_m.vcov[(a + 1, b + 1)]);
        let h_b = hausman_test(
            &fe_b.coefficients,
            fe_b.vcov.as_ref(),
            &re_b.coefficients[1..],
            re_vcov_b.as_ref(),
        );
        let h_m = hausman_test(
            &fe_m.coefficients,
            fe_m.vcov.as_ref(),
            &re_m.coefficients[1..],
            re_vcov_m.as_ref(),
        );
        if method == ReVarianceMethod::SwamyArora {
            let hb = h_b?;
            let hm = h_m?;
            assert_rel_close(
                hm.statistic,
                hb.statistic,
                1e-9,
                1e-9,
                "Hausman SwamyArora mixed scale",
            );
        } else {
            match (h_b, h_m) {
                (Ok(hb), Ok(hm)) => assert_rel_close(
                    hm.statistic,
                    hb.statistic,
                    1e-9,
                    1e-9,
                    &format!("Hausman {method:?} mixed scale"),
                ),
                (Err(SoError::SingularMatrix(_)), Err(SoError::SingularMatrix(_))) => {}
                (rb, rm) => panic!("Hausman {method:?} mismatch: base={rb:?}, mixed={rm:?}"),
            }
        }
    }

    // 3. CallawaySantAnna outcome regression with mixed-scale covariates [1e-10, 1e10].
    let n_u = 40usize;
    let n_t = 4usize;
    let mut y_cs = Vec::with_capacity(n_u * n_t);
    let mut u_cs = Vec::with_capacity(n_u * n_t);
    let mut t_cs = Vec::with_capacity(n_u * n_t);
    let mut g_cs = Vec::with_capacity(n_u * n_t);
    let x_u: Vec<(f64, f64)> = (0..n_u)
        .map(|_| (rng.standard_normal(), rng.standard_normal()))
        .collect();
    for (u, &(x0, x1)) in x_u.iter().enumerate() {
        let g = if u < 14 {
            Some(2usize)
        } else if u < 26 {
            Some(3usize)
        } else {
            None
        };
        for t in 0..n_t {
            let treat = g.is_some_and(|gt| t >= gt);
            let val = 0.5 * (t as f64) + 0.7 * x0 * (t as f64) - 0.4 * x1 * (t as f64)
                + if treat { 2.0 } else { 0.0 }
                + 0.2 * rng.standard_normal();
            y_cs.push(val);
            u_cs.push(u);
            t_cs.push(t);
            g_cs.push(g);
        }
    }
    let cov_b = Mat::from_fn(n_u * n_t, 2, |row, j| {
        if j == 0 {
            x_u[u_cs[row]].0
        } else {
            x_u[u_cs[row]].1
        }
    });
    let cov_m = Mat::from_fn(n_u * n_t, 2, |row, j| cov_b[(row, j)] * s[j]);
    let cs_cfg = CallawaySantAnnaConfig {
        method: DidEstMethod::OutcomeRegression,
        n_boot: 50,
        seed: 19,
        ..CallawaySantAnnaConfig::default()
    };
    let cs_b = CallawaySantAnna::fit(&y_cs, &u_cs, &t_cs, &g_cs, Some(cov_b.as_ref()), &cs_cfg)?;
    let cs_m = CallawaySantAnna::fit(&y_cs, &u_cs, &t_cs, &g_cs, Some(cov_m.as_ref()), &cs_cfg)?;
    for (cb, cm) in cs_b.cells.iter().zip(cs_m.cells.iter()) {
        assert_rel_close(cm.att, cb.att, 1e-10, 1e-11, "CallawaySantAnna OR ATT");
        assert_rel_close(
            cm.std_error,
            cb.std_error,
            1e-10,
            1e-11,
            "CallawaySantAnna OR SE",
        );
    }
    Ok(())
}
