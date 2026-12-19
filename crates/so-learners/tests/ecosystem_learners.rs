#![forbid(unsafe_code)]
#![allow(
    unused_crate_dependencies,
    reason = "integration test targets do not use every crate dependency"
)]

use std::f64::consts::PI;

use so_core::{SoError, SoRng};
use so_learners::{
    DecisionTreeClassifier, DecisionTreeRegressor, ElasticNetLearner, ForestConfig, GbdtConfig,
    GbdtLoss, HistGbdtRegressor, PenalizedLogitLearner, RandomForestRegressor, RidgeLearner,
    SplineBasisKind, SplineGamLearner, TreeConfig, TreeCriterion,
};
use so_linalg::Mat;
use so_special::expit;

#[test]
fn bugfix_1_cart_zero_gain_split_solves_exact_2d_xor() {
    // Symmetric 2D XOR: every single root axis-aligned split yields exactly 0 impurity decrease.
    // A depth-2 CART tree must fall back to the most balanced zero-gain split and achieve 100% accuracy.
    let base = [
        (-1.0_f64, -1.0_f64, 0.0_f64),
        (-1.0, 1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 0.0),
    ];
    let n = base.len() * 4;
    let mut x = Mat::<f64>::zeros(n, 2);
    let mut y = vec![0.0_f64; n];
    for rep in 0..4 {
        for (k, &(x0, x1, label)) in base.iter().enumerate() {
            let row = rep * 4 + k;
            x[(row, 0)] = x0;
            x[(row, 1)] = x1;
            y[row] = label;
        }
    }

    let cfg = TreeConfig {
        criterion: TreeCriterion::Gini,
        max_depth: 3,
        min_samples_split: 2,
        min_samples_leaf: 1,
        min_impurity_decrease: 0.0,
        ..TreeConfig::default()
    };
    let tree = DecisionTreeClassifier::fit(x.as_ref(), &y, None, &cfg, 42).expect("XOR tree fit");
    let probs = tree.predict_proba(x.as_ref()).expect("XOR predict_proba");

    for (i, (&p, &yi)) in probs.iter().zip(y.iter()).enumerate() {
        let pred = if p >= 0.5 { 1.0 } else { 0.0 };
        assert_eq!(pred, yi, "XOR misclassified at row {i}: prob={p}, y={yi}");
    }
}

#[test]
fn bugfix_2_zero_weight_observations_are_filtered_in_cart_and_random_forest() {
    // 40 clean observations following y = 2 * x + 1, plus 10 extreme poisoned rows with weight = 0.0.
    let n_clean = 40usize;
    let n_poison = 10usize;
    let n = n_clean + n_poison;
    let mut x = Mat::<f64>::zeros(n, 2);
    let mut y = vec![0.0_f64; n];
    let mut w = vec![1.0_f64; n];

    for i in 0..n_clean {
        let xi = -2.0 + 4.0 * (i as f64) / ((n_clean - 1) as f64);
        x[(i, 0)] = xi;
        x[(i, 1)] = (xi * 0.5).cos();
        y[i] = 2.0 * xi + 1.0;
        w[i] = 1.0;
    }
    for i in n_clean..n {
        x[(i, 0)] = 0.0;
        x[(i, 1)] = 0.0;
        y[i] = 1.0e9;
        w[i] = 0.0;
    }

    let mut x_query = Mat::<f64>::zeros(3, 2);
    x_query[(0, 0)] = -1.5;
    x_query[(1, 0)] = 0.0;
    x_query[(2, 0)] = 1.5;

    let tree_cfg = TreeConfig {
        max_depth: 6,
        honest_split_fraction: Some(0.5),
        ..TreeConfig::default()
    };
    let tree = DecisionTreeRegressor::fit(x.as_ref(), &y, Some(&w), &tree_cfg, 11)
        .expect("weighted CART fit");
    let tree_preds = tree.predict(x_query.as_ref()).expect("CART predict");
    for &p in &tree_preds {
        assert!(
            p.abs() < 10.0,
            "zero-weight outlier leaked into CART prediction: {p}"
        );
    }

    let rf_cfg = ForestConfig {
        n_trees: 30,
        max_depth: 6,
        min_samples_leaf: 2,
        honesty: true,
        sample_fraction: 0.8,
        seed: 19,
        ..ForestConfig::default()
    };
    let rf =
        RandomForestRegressor::fit(x.as_ref(), &y, Some(&w), &rf_cfg).expect("weighted RF fit");
    let rf_preds = rf.predict(x_query.as_ref()).expect("RF predict");
    for &p in &rf_preds {
        assert!(
            p.abs() < 10.0,
            "zero-weight outlier leaked into RF prediction: {p}"
        );
    }

    // All-zero weights must fail cleanly with InvalidInput
    let zero_w = vec![0.0_f64; n];
    assert!(matches!(
        DecisionTreeRegressor::fit(x.as_ref(), &y, Some(&zero_w), &TreeConfig::default(), 7),
        Err(SoError::InvalidInput(_))
    ));
    assert!(matches!(
        RandomForestRegressor::fit(x.as_ref(), &y, Some(&zero_w), &rf_cfg),
        Err(SoError::InvalidInput(_))
    ));
}

#[test]
fn bugfix_3_gbdt_early_stopping_truncates_at_zero_and_restores_importances() {
    // With learning_rate = 3.0 and reg_lambda = 0.0, every boosting round overshoots residuals
    // by 3x so validation MSE increases monotonically from iter 0 onward: best_iteration must be 0,
    // n_trees must truncate to 0, and feature_importances must be restored to all zeros.
    let n = 100usize;
    let mut x = Mat::<f64>::zeros(n, 2);
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let v = -2.0 + 4.0 * (i as f64) / ((n - 1) as f64);
        x[(i, 0)] = v;
        x[(i, 1)] = (v * 2.0).sin();
        y[i] = 2.0 * v;
    }

    let cfg = GbdtConfig {
        loss: GbdtLoss::Squared,
        n_estimators: 20,
        learning_rate: 3.0,
        max_depth: 3,
        max_leaves: 8,
        min_child_samples: 2,
        reg_lambda: 0.0,
        early_stopping_rounds: Some(2),
        validation_fraction: 0.25,
        seed: 7,
        ..GbdtConfig::default()
    };
    let model = HistGbdtRegressor::fit(x.as_ref(), &y, None, &cfg).expect("GBDT fit");
    assert_eq!(model.best_iteration(), 0);
    assert_eq!(model.n_trees(), 0);
    assert!(
        model.feature_importances().iter().all(|&imp| imp == 0.0),
        "best_iteration == 0 must restore zero gain importances, got {:?}",
        model.feature_importances()
    );
    // The budget expires before patience, so rollback must happen at finalization.
    let short = GbdtConfig {
        n_estimators: 1,
        ..cfg
    };
    let exhausted = HistGbdtRegressor::fit(x.as_ref(), &y, None, &short).expect("short GBDT fit");
    assert_eq!(exhausted.n_trees(), 0);
    assert_eq!(exhausted.feature_importances(), &[0.0, 0.0]);
    assert_eq!(
        exhausted.predict(x.as_ref()).unwrap(),
        model.predict(x.as_ref()).unwrap()
    );
}

#[test]
fn linear_penalized_and_spline_gam_nuisance_learners_recover_signals() {
    let n = 180usize;
    let p = 5usize;
    let mut rng = SoRng::seed(31415);
    let mut x = Mat::<f64>::zeros(n, p);
    let mut y_lin = vec![0.0_f64; n];
    let mut y_bin = vec![0.0_f64; n];
    for i in 0..n {
        for j in 0..p {
            x[(i, j)] = rng.standard_normal();
        }
        let lin = 1.0 + 2.5 * x[(i, 0)] - 1.8 * x[(i, 1)];
        y_lin[i] = lin + 0.3 * rng.standard_normal();
        let prob = expit(2.2 * x[(i, 0)] - 1.6 * x[(i, 1)]);
        y_bin[i] = if rng.next_f64() < prob { 1.0 } else { 0.0 };
    }

    // 1. RidgeLearner (analytic GCV)
    let ridge = RidgeLearner::default()
        .fit_model(x.as_ref(), &y_lin, None)
        .expect("Ridge fit");
    let ridge_preds = ridge.predict(x.as_ref()).expect("Ridge predict");
    let mse_ridge: f64 = ridge_preds
        .iter()
        .zip(y_lin.iter())
        .map(|(&p, &y)| (p - y) * (p - y))
        .sum::<f64>()
        / (n as f64);
    assert!(mse_ridge < 0.25, "Ridge MSE too high: {mse_ridge}");

    // 2. ElasticNetLearner (Lasso alpha = 1.0 via CV)
    let en = ElasticNetLearner {
        alpha: 1.0,
        n_folds: 4,
        ..ElasticNetLearner::default()
    }
    .fit_model(x.as_ref(), &y_lin, None, 42)
    .expect("ElasticNet fit");
    let en_preds = en.predict(x.as_ref()).expect("ElasticNet predict");
    let mse_en: f64 = en_preds
        .iter()
        .zip(y_lin.iter())
        .map(|(&p, &y)| (p - y) * (p - y))
        .sum::<f64>()
        / (n as f64);
    assert!(mse_en < 0.25, "ElasticNet MSE too high: {mse_en}");
    assert!(en.result.coef[0] > 2.0 && en.result.coef[1] < -1.3);

    // 3. PenalizedLogitLearner (L2 CV logistic classifier)
    let logit = PenalizedLogitLearner {
        alpha: 0.0,
        n_folds: 4,
        ..PenalizedLogitLearner::default()
    }
    .fit_model(x.as_ref(), &y_bin, None, 42)
    .expect("PenalizedLogit fit");
    let logit_probs = logit.predict_proba(x.as_ref()).expect("predict_proba");
    let acc_logit = logit_probs
        .iter()
        .zip(y_bin.iter())
        .filter(|&(&pr, &yi)| ((pr >= 0.5) as u8 as f64 - yi).abs() < 0.5)
        .count() as f64
        / (n as f64);
    assert!(
        acc_logit > 0.80,
        "PenalizedLogit accuracy too low: {acc_logit}"
    );

    // 4. SplineGamLearner (both BSpline regressor and NaturalSpline classifier on nonlinear sin wave)
    let n_gam = 160usize;
    let mut x_gam = Mat::<f64>::zeros(n_gam, 1);
    let mut y_gam = vec![0.0_f64; n_gam];
    let mut y_gam_bin = vec![0.0_f64; n_gam];
    for i in 0..n_gam {
        let u = -PI + 2.0 * PI * (i as f64) / ((n_gam - 1) as f64);
        x_gam[(i, 0)] = u;
        let f = 2.0 * u.sin();
        y_gam[i] = f + 0.15 * rng.standard_normal();
        y_gam_bin[i] = if rng.next_f64() < expit(2.5 * u.sin()) {
            1.0
        } else {
            0.0
        };
    }

    let gam_reg = SplineGamLearner {
        basis_kind: SplineBasisKind::BSpline,
        n_basis: 8,
        ..SplineGamLearner::default()
    }
    .fit_regressor(x_gam.as_ref(), &y_gam, None)
    .expect("SplineGam regressor");
    let gam_preds = gam_reg.predict(x_gam.as_ref()).expect("GAM predict");
    let mse_gam: f64 = gam_preds
        .iter()
        .zip(y_gam.iter())
        .map(|(&p, &y)| (p - y) * (p - y))
        .sum::<f64>()
        / (n_gam as f64);
    assert!(
        mse_gam < 0.15,
        "SplineGam regressor MSE too high: {mse_gam}"
    );

    let gam_cls = SplineGamLearner {
        basis_kind: SplineBasisKind::NaturalSpline,
        n_basis: 6,
        ..SplineGamLearner::default()
    }
    .fit_classifier(x_gam.as_ref(), &y_gam_bin, None, 42)
    .expect("SplineGam classifier");
    let gam_probs = gam_cls
        .predict_proba(x_gam.as_ref())
        .expect("GAM predict_proba");
    let acc_gam = gam_probs
        .iter()
        .zip(y_gam_bin.iter())
        .filter(|&(&pr, &yi)| ((pr >= 0.5) as u8 as f64 - yi).abs() < 0.5)
        .count() as f64
        / (n_gam as f64);
    assert!(
        acc_gam > 0.75,
        "SplineGam classifier accuracy too low: {acc_gam}"
    );
}
